# TODO and unimplemented reference register

Last updated: 2026-12-22. This file is the working register for the RDNA2/HIP
engine in this tree. It separates what shipped and was verified from papers,
model families and product surfaces that are still missing, partially
implemented, or deliberately rejected.

## 1. Implemented and verified in this pass

### Gemma 4 text family (GGUF `gemma4`)

- **Runtime** (`src/rdna2/runtime/gguf_runtime.cpp`):
  - `init_gemma4`, `gemma4_forward_chunk`, `gemma4_logits_rows`, startup
    report, context-state budget estimate, routing profile/cache
    configuration and reset-state coverage.
  - Per-layer head geometry from `gemma4.attention.head_count_kv` (array or
    scalar), `key_length` / `key_length_swa`, `sliding_window_pattern`, and
    RoPE frequencies (`rope.freq_base` / `rope.freq_base_swa`, optional
    `rope_freqs.weight` proportional scaling). Dense (`enable_moe_block=false`)
    and MoE geometries both accepted.
  - Sliding-window ring KV caches (`round_up(window + chunk, 256)` rows) and
    linear full-attention KV caches; BF16 default, opt-in INT8, generic
    ROT2/ROT4/ROT8, K4V8/K8V4, NVFP4, FlagRot, FlagRot-QW, SAW-INT4, QJL,
    KVLinC and KVLinC-QJL device KV (KVLINC modes allocate flat caches for
    sliding layers too, with the window applied by the attention kernel);
    `NINFER_RDNA2_KV_HOST=1` moves full-layer BF16 KV to pageable host memory
    while sliding rings stay in VRAM (quantized + KV_HOST is rejected
    explicitly).
  - Attention: K=V full layers derive V from K, Q/K/V per-head RMS norms
    (unweighted V), proportional RoPE, GQA attention (prefill tiled kernel /
    fixed decode kernel). The runtime fuses Q/K/V head norms + Q/K RoPE in new
    `gemma4_qkv_norm_rope_f32` (one sin/cos table per token block in shared
    memory; Q/K stay in registers between norm and rotation).
  - MLP/MoE: GeGLU dense MLP, softmax top-k routed MoE with per-expert output
    scales and combined `ffn_gate_up_exps.weight`, sandwich norms, per-layer
    output scale, tied output head and logit soft cap. New
    `gemma4_post_norms_f32` fuses post-FFN dense/moe RMSNorm pair, add+RMSNorm
    and layer-scale residual update into one launch (falls back to the three
    individual ops for non-multiple-of-256 widths).
  - Ops added in this pass: `rmsnorm_kernel_fixed<ITERS>` /
    `rmsnorm_heads_kernel_fixed<R>`, fixed-width `attention_gqa_kernel_fixed<D>`,
    fused `rmsnorm_scale_cols_f32`, `rmsnorm_add_inplace_f32`,
    `add_rmsnorm_f32`, `rmsnorm_pair_f32`, `add_scale_inplace_f32`,
    `rope_qk_f32`, `gemma4_post_norms_f32`, `gemma4_qkv_norm_rope_f32`, and
    templated `route_topk_kernel<kMaxLocal>`. Decode Q5_K/Q6_K `decode256` /
    `load_x8` / `load_x8_padded` use lane-owned contiguous values with one
    scale block per lane and branchless 6-bit scale/min extraction.
  - A8/DOT4 opt-in path: dense `matmul_i8_tiled64_kernel<Type,TOKS>` with
    64x64 (256 threads) and new Q5_K 64x128 (512 threads, two row-group/token
    mapping) prefill tiles; grouped MoE i8 decode/grouped kernels and tiled
    prefill kernels for IQ2_XS gate/up (GeGLU) and IQ4_NL down; IQ3_XXS still
    uses the fallback `grouped_moe_gate_up_geglu_r2_kernel`.
- **Tokenizers** (`src/rdna2/text/gguf_tokenizer.{h,cpp}`):
  - `tokenizer.ggml.model=gemma4`: U+2581 space escaping, newline chunks,
    merge-rank BPE, `<0xXX>` byte fallback, control/added-token matching and
    decoding, `<bos>`/`<eos>`/`<pad>`/`<unk>` handling.
- **Verification**:
  - Synthetic 4-layer MoE (sliding+full, Q8_0, 4 experts top-2): greedy
    `12 12 26 26` matches independent FP64 reference; first top-1
    `2.8380` vs `2.839584` (BF16 KV); synthetic dense `12 12 12 12`;
    chunked prefill matches; `test_families` PASS. `test_gguf_formats`
    includes `gemma4 fused norm/scale/rope ops PASS`, now also checking
    `gemma4_post_norms_f32` and `gemma4_qkv_norm_rope_f32` against the
    unfused sequences for D=256/512 and widths 1024/2816.
  - Real `E:\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf` (declared 262,144):
    final warm prefill 614 tokens **1,533 tok/s** (0.4005 s; runs 1533.13/
    1532.45/1532.38 s, cold-start first run 0.667 s / 920.3; earlier pass
    0.4058 s / 1,513; `MAX_CONTEXT=2048`, `CHUNK=1024`, `DOT4=1`), output
    `1509`; warm decode `Hello`/9 output tokens **~127.8 tool / ~113.6
    decode-steps tok/s** median across 8 warm runs (range 127.2-128.2 tool;
    70.2-70.7 ms per 8 steps), output ids `9259 236888 2088 740 564 1601 611
    3124 236881`; all changes preserved these ids. Final traced decode:
    8.066 ms/step device, 635 kernels/step (dense Q5_K multirow 2.770 ms +
    decode 1.102 ms, MoE gate/up 1.028 ms, MoE down 0.893 ms, dense gate/up
    fused 0.770 ms, Q8_0 0.578 ms, F32 router 0.133 ms, route_topk 0.131 ms,
    post_norms 0.116 ms, attention 0.107 ms, qkv_norm_rope 0.102 ms, rest
    ~0.35 ms). Retained decode optimizations since section 9: fused A/B/C
    (`gemma4_post_norms` next-layer attn-norm precompute, `rmsnorm_add_then_norm`,
    `rmsnorm_quantize_i8` MoE prequant; opt-out `NO_FUSE_A/B/C`), IQ3_XXS i8
    fast path, IQ2_XS precomputed mask table, RPW=2 grouped gate/up (2 rows/
    warp), shape-specific `matmul_decode_multirow_kernel` dispatch (Q5_K
    k=2816 rows=4096 RW2 / rows>=16384 RW3; Q6_K k=2816 rows=2048 RW2 /
    k=8192 rows=2816 RW3), and K-quant x-staging removal (E1). Rejected:
    IQ2_XS paired-block prefetch and sign-mask arithmetic, multirow global
    dispatch / RW3-4 / per-warp 2-3 row variants, NWARPS 4/16/32, RPW 3/4
    grouped gate/up, dense gate/up RPW2, matmul_decode preload removal, and
    128-thread Block256 decode.
  - 1,215-token chunked prompt (`CHUNK=1024`): device KV 1.079 s / 1,126
    tok/s, host KV at 262,144 1.116 s / 1,088 tok/s, both output
    `1509 5724`.
  - All 13 KV modes (`off`, `rot2`, `rot4`, `rot8`, `k4v8`, `k8v4`, `nvfp4`,
    `flagrot`, `flagrot-qw`, `saw-int4`, `qjl`, `kvlinc`, `kvlinc-qjl`) plus
    `KV_INT8=1` load/generate `9259` at 4096; at 262,144 INT8/ROT2/ROT4/NVFP4/QJL
    also load/generate `9259` (KV bytes 2.92 GB INT8, 0.90 GB ROT2, 1.63 GB
    ROT4/NVFP4, 1.82 GB QJL).
  - `KV_HOST=1`: 614-token prompt at 262,144 = 0.4131 s / **1,486 tok/s**
    (warm rerun), at 1,048,576 override = 0.4137 s / **1,484 tok/s**, both
    output `1509`; earlier-pass host values 0.4182 s / 1,468 and 0.4189 s /
    1,466; explicit `HOST_CACHE_MIB=16000/30000/40000` at 1M report configured
    `host_cache_budget_cfg_mib=0/9520/19520` after the 20,480 MiB host-KV
    reserve (weights fit VRAM; host cache slots=0).
  - Real `D:\gemma-4-26B_q4_0-it.gguf` and `D:\gemma-4-31B_q4_0-it.gguf`
    load/answer `9259` at declared 262,144 with `KV_HOST=1`; 26B at 262,144 on
    a 1,215-token prompt outputs `1509 5724` (prefill 17.42 s, wall 20.0 s);
    31B short prompt outputs `9259` (prefill 3.88 s, wall 30.4 s, weights
    streamed). Both also tested at 4096 / 1024 earlier.
- **Pending / gaps**: real-model Assistant MTP drafter, DFlash/DSpark
  drafters, vision tower, Gemma 4 E2B/E4B/12B unified architecture; host-KV is
  BF16-only and long-context host-KV decode re-streams history per token;
  KVLINC needs flat caches; 31B long prompts stream dense weights per forward
  pass; performance goal >2500 prefill / >140 decode steps not reached
  (current 1,533 prefill / ~127.8 tool, ~113.6 steps decode; 400 ms warm
  prefill includes dense i8 ~149 ms: Q5_K ~95, Q6_K ~38, Q8_0 ~18; MoE
  gate/up ~128 ms tiled IQ2_XS + one IQ3_XXS layer now on i8 tiled path;
  MoE down ~66 ms; attention ~28 ms; other ~22 ms; decode device 8.066 ms/
  step + launch gaps/host ~0.7-0.9 ms: dense Q5_K/Q6_K 3.872, dense gate/up
  0.770, MoE gate/up 1.028, MoE down 0.893, Q8_0 0.579, rest ~0.92). MoE
  gate/up remains ~240-272 GB/s vs 379 GB/s raw VRAM read and 635 launches/
  step remain overhead; `NINFER_RDNA2_MOE_K` lossy top-k cap applies here;
  default off/lossless.

### Flint text family (GGUF `flint`)

- **Runtime** (`src/rdna2/runtime/gguf_runtime.cpp`):
  - `init_flint`, `flint_forward_chunk`, `flint_logits_rows`, startup report,
    context-state budget estimate, routing profile/cache configuration and
    reset-state coverage.
  - GQA attention with per-head QK RMS norms, per-head learned attention
    sinks (`attn_sinks.weight`), optional sliding-window mask
    (`sliding_window_pattern`) and independent no-RoPE/RoPE layers
    (`rope_pattern`, NeoX RoPE on `schema` d/2 pairs when enabled).
  - Leading dense SwiGLU blocks (`leading_dense_block_count`) followed by
    sigmoid top-k routed MoE (separate `ffn_gate_exps.weight`,
    `ffn_up_exps.weight`, `ffn_down_exps.weight` banks, normalized top-k
    weights, no per-expert scale because converter requires scale 1.0) plus
    always-on shared SwiGLU expert. BF16/F32 router supported.
  - Final RMS norm and untied `output.weight` (fallback to tied token table
    only if absent).
- **Tokenizer**: `tokenizer.ggml.pre=flint` split pattern added
  (`kFlintSplitPattern`, `BpeSplit::Flint`; digit-3 grouping, CJK runs,
  O200k-style words/punctuation/spaces).
- **Ops**: `attention_gqa_sink_f32` native 32-lane kernel over BF16 K/V caches
  with one sink logit per query head in the softmax denominator (no value row),
  supporting causal full attention and ring/cache-rows sliding windows.
- **Verification**:
  - Synthetic 3-layer (1 dense full no-rope, 1 MoE sliding + RoPE, 1 MoE full
    no-rope, 4 experts top-2, Q8_0, BF16 router, sliding window 4): greedy
    `29 29 29 29` matches independent FP64 reference; top-5 matches; chunked
    prefill matches; `test_families` PASS.
  - Real `E:\flint-q4_1.gguf` (24.96 GB, declared 262,144) loads and
    generates `150006` (`Hello`, 1 output) at 2,048, 8,192, 16,384, 32,768,
    65,536, 131,072 and declared **262,144** context. At 262,144:
    `kv_bytes=7,571,243,008`, workspace `32,401,408`,
    `vram_weight_cache_mib=4108` (auto cache shrinks to fit 12 GB), warm
    prefill 0.676 s (~4.4 tok/s, weights streamed/OS cache warm), wall 2.36 s.
    At 2,048: `kv_bytes=113,770,496`, cache 10,196 MiB, cold prefill 1.37 s,
    2 output tokens 0.35 s.
- **Pending / gaps**: real `Flint-UD-Q4_K_XL` not separately present;
  tool-call/typed-decision output parsing, KV quantization/paging/host-backed
  KV, context lookup drafting, serving.

### Hy4-Flash text family (GGUF `hy_v4_flash`)

- **Runtime** (`src/rdna2/runtime/gguf_runtime.cpp`, `src/rdna2/ops/hy4_kernels.h`,
  `src/rdna2/ops/hy4_ops.hip`):
  - `init_hy4`, `hy4_forward_chunk`, `hy4_logits_rows`, startup report,
    context-state budget estimate (BF16 latent KV + pooled/tail indexer and
    score/pick workspace growth), routing profile/cache configuration and
    reset-state coverage.
  - 4-stream identity hyper-connections: unweighted flat RMS + learned
    pre/post sigmoid gates (`hc_*_fn.weight`, base/scale, epsilon/magnitude),
    weighted collapse into attention/FFN inputs, residual post update, and a
    learned output-stream collapse (`output_hc_fn/base/scale`) before the final
    RMSNorm and untied head.
  - Hybrid absorbed gated MLA: `q_a` (RMS norm) + `q_b` with interleaved
    partial RoPE on the last `rope_dim` dims, per-head `k_b` absorption of
    `q_nope` (batched `mla_absorb_wk_f32` when `attn_k_b` is pinned, scalar
    per-head fallback otherwise), `kv_a_mqa` latent + `kv_a_norm` + RoPE `k_pe`
    stored in a BF16 single cache `[kv_lora_rank + qk_rope_head_dim]` per
    position, learned per-head attention sinks, absorbed-value attention
    (`V = kv latent`), per-head `v_b` projection (batched `mla_v_batched_f32`
    when pinned, scalar fallback), sigmoid output gate, `attn_output` +
    sandwich RMSNorm. Sliding-window layers use a ring cache of
    `round_up(window + chunk, 256)` rows capped at `max_context`; sparse layers
    store flat full-context latent rows in VRAM, or in pageable host memory
    with `NINFER_RDNA2_KV_HOST=1`.
  - Host-backed Hy4 sparse KV (`NINFER_RDNA2_KV_HOST=1`): sparse-layer BF16
    latent rows live in pageable host memory (`hy4_host_kv_bytes`; ~13.5 GiB
    for 12 sparse layers at real 1M geometry), SWA layers keep VRAM rings.
    Each sparse layer/chunk converts new rows on device, appends them to the
    host store, stages only early causal rows + unique selected complete
    `kpool` blocks + per-token tail rows into a reusable device staging cache,
    rewrites picks to staged block bases, and runs
    `mla_attention_staged_f32`. Automatic VRAM reserve excludes sparse KV and
    includes staging buffers; configured host-cache budget subtracts
    `hy4_host_kv_bytes` (reported as `host_cache_budget_cfg_mib`). This path
    syncs once per sparse layer per chunk; async overlapped staging remains
    pending.
  - Compressed k-pool indexer on sparse layers: `idx_q_b` from normalized
    `q_a` with partial RoPE, RMSNormed `idx_k`, compressor value/gate
    projections, per-dim kpool softmax pooling with `comp_ape`, compressor
    RMSNorm + interleaved partial RoPE at `block*kpool`, persistent per-block
    pooled F32 cache, per-token kpool tail ring, ReLU dot + per-head weight
    scores (pooled row loaded once per warp and reused across indexer heads),
    radix top-`n_picks` block selection (stable lower-index ties), and
    sparse attention over selected complete blocks plus the query's incomplete
    tail (`kpool_select_tail`).
  - Engram blocks on the configured layers: GGUF token-map 2/3-gram hash row
    ids, `per_layer_token_embd.weight` Q4_0/IQ4_NL/Q8_0 table lookup via
    `lookup_rows_dequant`, per-head lookup RMSNorm, `engram_kv` projection +
    bias, RMS key/value gate and `pre_gamma`/`hc_scale` residual update,
    invalid-token gating; token history is retained across chunks.
  - FFN: leading dense SwiGLU layers, then latent MoE layers with sigmoid
    router scores sorted by score+`exp_probs_b.bias` (top-k renormalized and
    scaled by `expert_weights_scale`), `ffn_routed_down` -> latent
    clamped-SwiGLU experts (`swiglu_clamped_f32`, per-layer
    `swiglu_clamp_exp`) -> `ffn_routed_up` + always-on shared SwiGLU expert,
    then sandwich RMSNorm + iHC post. Optional `NINFER_RDNA2_MOE_K` override
    applies here and to all routed MoE families.
  - Tensor-shape acceptance covers 3D per-head/expert tensors and flattened 2D
    equivalents; vectors may be F32/BF16/F16. Engram table may live in a
    split shard; `hy_v4_flash` is single-sequence and context-memory limited
    by BF16 KV + F32 pooled cache growth.
- **Verification (RX 6700 XT, `smoke` binary; synthetic `hy4_tiny.gguf`,
  3 layers = 2 sparse + 1 SWA, H=256, 4 experts top-2, 4 Engram columns,
  window 16, indexer kpool=4 top-k=8, Q8_0 matrices/BF16 head, Engram Q4_0
  table, SPM test tokenizer, vs independent FP64 reference
  `infer-all-RDNA/tools/reference/hy4_flash.py` and a BF16-KV-rounded copy of it)**:
  - Prompt `ab` (ids [3,4]): greedy `3 407 335 493` matches FP64 reference;
    first top-5 `3(1.0182) 414(0.8865) 345(0.7943) 303(0.7897) 407(0.7575)`
    vs FP64 `3(1.014727) 414(0.885703) 345(0.795216) 303(0.793302)
    407(0.753315)`.
  - Prompt `ababab`: output `329 393 401 369` for both `CHUNK=2` and
    `CHUNK=8`; with BF16-rounded KV the reference top-5 at the sparse-selected
    position is exactly `369(0.7983) 114(0.7891) 319(0.7753) 311(0.7685)
    151(0.7647)` (FP64 reference differs because the small top margins flip;
    BF16 parity identifies cache rounding as the cause).
  - 24-token prompt (`ab` ×12) crossing the 16-token SWA window: greedy
    `355 96 122`; top-5 `355(0.8648) 206(0.7958) 445(0.7628) 211(0.7437)
    181(0.7036)` vs BF16 reference `355(0.8632) 206(0.7917) 445(0.7567)
    211(0.7467) ...`.
  - `max_context=4096`, `CHUNK=8`, `RUNS=2`: both runs give `3 407`;
    automatic VRAM reserve reports `10222 MiB` (2 MiB context growth reserved).
  - Declared 1,048,576 context (`max_context=1048576`, 32-token prompt,
    `CHUNK=8`, 4 outputs), normal vs `NINFER_RDNA2_KV_HOST=1`: both output
    `303 398 430 101` with identical top-5 logits (`diff_count=0`); normal
    `kv_bytes=402,702,336`, auto cache 10,728 MiB; host `kv_bytes=49,152`,
    `workspace_bytes=159,770,848`, `hy4_host_kv_bytes=402,653,184`, auto cache
    11,112 MiB (384 MiB VRAM freed). Host mode `hy4_host_calls` exercised
    block/tail staging. Explicit host-cache budgets with FORCE_HOST_CACHE and
    384 MiB synthetic host KV: auto/16000/30000/40000 MiB report configured
    budgets 30336/15616/29616/39616 MiB (slot cap 8 because synthetic expert
    set fits all 8 experts).
  - Pinned batched MLA path counters on 3 layers × 2 forwards:
    `hy4_q_fast=6 hy4_v_fast=6`, slow fallbacks 0.
  - Permanent oracle checks added to `ninfer_rdna2_test_families.exe`
    (16 checks: iHC gates/collapse/post, clamped SwiGLU, Engram lookup/apply,
    MLA ring-window, sparse-pick and host-staged attention, batched Q8 V
    projection, indexer tail latest-token write, pool+RoPE, scores, top-k
    select); all PASS, max_abs <= 3.19e-7 for non-batched oracles, batched Q8 V
    2.415e-05, exact 0 tail latest checks.
- **Not yet verified against real Hy4-Flash weights**: no Hy4 GGUF on E:/C:;
  the recommended `Hy4-flash-dondon-Q2_K_M` + Engram release is ~56 GB + 36 GB
  and downloads are slow. Real tokenizer pre-tokenizer metadata/dialect,
  full-model load/prefill/decode/score, real BF16 output head, and large
  context behavior remain pending. No quantized or paged KV codecs for Hy4
  (host-backed BF16 only); host staging syncs per sparse layer per chunk;
  indexer selection is a portable radix kernel; unpinned MLA projections use
  scalar per-head linear launches; no serving, multi-sequence/speculative
  drafting, or tensor parallelism.

### Inkling2 LooM opt-in loop-invariant memory (paper arXiv:2611.06835v1)

- **Paper**: LooM: Loop-Invariant Memory for Causal Encoder–Decoder Language
  Models, [HTML](https://arxiv.org/html/2611.06835v1).
- **Runtime** (`src/rdna2/runtime/gguf_runtime.cpp`): opt-in
  `NINFER_RDNA2_INK_LOOM=1` implements LooM's publish-once KV sharing for
  looped `inkling2_loop` (Inkling2: 24 layers, 48 visits, loop 6..18 x3).
  Each `InklingVisit` gets `kv_owner` (cache-owning visit) and `kv_write`
  (whether the visit still computes K/V into that cache); only cache-owning
  visits allocate K/V caches. On read-only visits the forward skips K/V
  projections, K/V convolutions, `kv_finalize_*`, and K/V history commits,
  computes only the Q path (plus the single control/norm when messages are
  active), runs attention against the owner visit's cache/ring, and retains
  attention output/post-conv/FFN and DSpark taps. `estimate_context_state`
  counts each layer once when LooM is active, `reset_state` skips shared
  visits, and startup reports `ink_loom=1`.
  - `NINFER_RDNA2_INK_LOOM_MODE` selects the cache-grouping research
    variants (3 loop passes; `write` = pass still writes the shared cache,
    last writer wins): `publish` (default; paper semantics, groups
    `[0,0,0]`, only pass 0 writes), `pair_first` (`[0,0,1]`), `pair_last`
    (`[0,1,1]`), `pair_outer` (`[0,1,0]`), `overwrite` (`[0,0,0]`, all
    write), `mid` (`[0,0,0]`, passes 0-1 write, pass 2 reads).
  - `NINFER_RDNA2_INK_LOOM_LAYERS` filters `all` (default), `swa`, `full`
    or a comma list of core layer ids (e.g. `11,17`).
- **Kernel oracle** (`test_inkling2_loom_publish_once` in
  `tests/rdna2/test_gguf_formats.cpp`): for `f16_full`, `f16_sliding` and
  `rot4_full`, verifies owner K/V bytes untouched by the shared pass
  (`untouched=1`), shared-cache copy output bit-exact (`copy_diff=0`), and
  output changes when the owner cache is overwritten (`alt_diff=1.53`,
  `0.667`, `1.77` at magnitude `1.46`, `0.519`, `1.02`; PASS).
- **Real e2e** (`E:\Inkling-2-Mini-UD-Q2_K_XL.gguf`, High performance):
  - 1K BF16 cat prompt 48 tokens: default `kv_bytes=242,221,056`, prefill
    1.02922 s / 22.35 tok/s, decode 3.09975 s / 15.49 tok/s; LooM
    `ink_loom=1 kv_bytes=141,557,760`, prefill 0.994663 s / 23.12 tok/s,
    decode 2.87736 s / 16.68 tok/s. Text coherent but ids diverge from
    default after ~12 tokens (48/48 ids differ on this prompt): the existing
    checkpoint was trained with per-visit KV, so publish-once sharing is
    **approximate, not lossless**, on it.
  - 262K BF16: default `kv_bytes=8,809,086,976`, cache 3,078 MiB, prefill
    1.43222 s / 16.06 tok/s, decode 0.222363 s / 17.99 tok/s, ids `200001
    200008 371 150409` (`The user`); LooM `kv_bytes=4,424,990,720`, cache
    7,163 MiB, prefill 1.24395 s / 18.49 tok/s, decode 0.190369 s / 21.01
    tok/s, same ids/text.
  - 1M ROT4: default `kv_bytes=9,754,705,920`, cache 2,038 MiB, host cache
    budget 7,529 MiB, prefill 1.37253 s / 16.76 tok/s, decode 0.268737 s /
    14.88 tok/s; LooM `kv_bytes=4,897,800,192`, cache 6,643 MiB, prefill
    1.25128 s / 18.38 tok/s, decode 0.203615 s / 19.64 tok/s; both ids
    `200001 200008 371 150409` (`The user`).
  - Chunked prompt (192 tokens, `CHUNK=64`, 1K BF16): default prefill
    3.10421 s / 61.85 tok/s, decode 0.505954 s (text `The user has pasted
    a`); LooM prefill 2.68909 s / 71.40 tok/s, decode 0.471178 s (text `The
    user is asking me to`; coherent divergence, cross-chunk persistence
    works).
  - LooM + DSpark `MTP_TOKENS=1` 1K BF16: `ink_ds_active=1`,
    `ink_ds_vram_mib=525`, `kv_bytes=141,557,760`, 16 tokens decode 0.749924
    s / 21.34 tok/s, ids match LooM without DSpark first 16.
  - LooM 1K ROT4: `kv_bytes=69,206,016`, 16 tokens decode 0.938749 s /
    17.04 tok/s, ids match LooM BF16 first 16.
- **NLL research pass (2026-12-22; 85-token prose prompt, `MAX_CONTEXT` 1024
  and 262,144, `CHUNK=64`, BF16 KV unless noted, 84 scored positions via
  `score_tokens(first_target=1)`; new `NINFER_RDNA2_SCORE_ONLY=1` smoke mode
  prints `mean_nll`/`sum_nll`)**:
  | Configuration | mean NLL | Delta vs default | KV at 1K / 262K |
  |---|---:|---:|---:|
  | default | 2.35785 | - | 242 MB / 8.81 GB |
  | ROT4 KV, no LooM | 2.38984 | +0.032 | 97.5 MB / 2.51 GB |
  | LooM `mid` | 2.48388 | +0.126 | 141.6 MB / 4.42 GB |
  | LooM `pair_first` | 2.50279 | +0.145 | 191.9 MB / 6.62 GB |
  | LooM `pair_last` | 2.52114 | +0.163 | 191.9 MB |
  | LooM `overwrite` | 2.81818 | +0.460 | 141.6 MB |
  | LooM `pair_outer` | 2.87366 | +0.516 | 191.9 MB |
  | LooM `publish` | 3.03709 | +0.679 | 141.6 MB / 4.42 GB |
  | LooM `publish`, SWA core layers only | 2.82171 | +0.464 | 158.3 MB |
  | LooM `publish`, full core layers only | 2.58334 | +0.225 | 225.4 MB |
  | LooM `publish`, ROT4 | 3.05432 | +0.696 | - |
  | LooM `publish`, single layer (per-layer sweep 6..17) | 2.37731 (layer 15) to 2.54328 (layer 11) | +0.019 to +0.185 | - |

  All NLL values are identical at 1K and 262K context (sharing does not
  depend on context length); memory scales as expected. `mid` and `publish`
  produced the same greedy ids as default on a short `Hello`/8-token
  generation while NLL still shows degradation, so matching ids is not
  evidence of losslessness. **Conclusion**: the quality loss is inherent to
  sharing KV across passes on a checkpoint trained with per-visit KV, not a
  kernel bug; the paper's fix is training with Random-Depth over
  publish-once paths (§3.3) plus static path search (§3.4), which an
  inference engine cannot reproduce. On this checkpoint KV quantization
  (ROT4: +0.032 NLL, 2.5 GB at 262K) dominates every LooM variant on both
  quality and memory, so LooM is kept opt-in for looped checkpoints trained
  with publish-once semantics, not as a memory strategy for this one.
- **Scope / gaps**: cache sharing only (`publish` plus approximation modes).
  Not implemented: LooM random-depth/static path search and skipped-layer
  publication reuse, learned planner, grouped memory design, SWA
  replay-based prefill optimization. No LooM-trained checkpoint exists
  locally, so real LooM quality/perplexity cannot be measured; default
  remains off to preserve as-stored per-visit KV semantics.

## 2. Papers and references not implemented (or only partially implemented)

Status key: **NI** = not implemented; **P** = partial (some runtime piece
exists, listed gap remains); **R** = rejected or not applicable under the
as-stored/lossless-default contract; **EV** = evaluated only, no runtime code.

### 2.1 Quantization, ternary weights and low-bit GEMM

| Paper / reference | Link | Proposal | Status / remaining gap |
|---|---|---|---|
| The Era of 1-bit LLMs | [2402.17764](https://arxiv.org/abs/2402.17764) | Ternary BitNet training recipe | **P**: ternary PTQ1_0/PQ2_0/TQ artifact decode exists; training/int8-activation recipe not implemented |
| BitNet b1.58 2B4T Technical Report | [2504.12285](https://arxiv.org/abs/2504.12285) | Native ternary 2B model recipe | **NI**: only inference over published BitNet GGUFs; no training/activation recipe |
| bitnet.cpp | [2502.11880](https://arxiv.org/abs/2502.11880) | Ternary LUT GEMM, I2_S | **P**: PTQ1_0 LUT decode implemented; bitnet.cpp I2_S kernel/routes not |
| T-MAC | [2407.00088](https://arxiv.org/abs/2407.00088) | CPU LUT-centric low-bit mpGEMM | **NI**: no CPU T-MAC/AVX2 LUT kernel in RDNA2 tree |
| TEAL | [2408.14690](https://arxiv.org/abs/2408.14690) | Training-free activation sparsity | **R**: magnitude top-p selection is lossy; expert weights are read in whole-expert groups (skipping channels saves no I/O) and the dense path is VRAM-resident, where RDNA2 pays gathers more than it saves ALU |
| LUT-GEMM | [2206.09557](https://arxiv.org/abs/2206.09557) | Weight-only LUT GEMM | **R**: LUT lookups mapped onto tensor-core matmuls; RDNA2 has none, and our dot4 path already does packed integer dots without per-element float dequantization |
| MARLIN | [2408.11743](https://arxiv.org/abs/2408.11743) | Async weight-only low-bit GEMV/GEMM | **R**: tensor-core MMA with register-level dequant has no RDNA2 analog; the transferable pipelining idea measured neutral (263.3 vs 262.8 tok/s) and was reverted |
| QuIP# | [2402.04396](https://arxiv.org/abs/2402.04396) | Hadamard incoherence/lattice codebooks | **R**: codebook weights and fine-tuning are conversion-side; the Hadamard incoherence is what our ROT codecs already apply on KV - no runtime headroom |
| QuaRot | [2404.00456](https://arxiv.org/abs/2404.00456) | Hadamard rotations for 4-bit inference | **P/R**: the KV-cache rotation is our ROT4 codec (Hadamard at store/read, measured best 4-bit); weight/activation rotations are conversion-side (artifacts arrive rotated) |
| SpinQuant | [2405.16406](https://arxiv.org/abs/2405.16406) | Learned rotations | **NI** |
| FlatQuant | [2410.09426](https://arxiv.org/abs/2410.09426) | Learnable affine transforms | **NI** |
| Massive Activations in LLMs | [2402.17762](https://arxiv.org/abs/2402.17762) | Outlier/attention-sink analysis | **EV/NI**: informed A16 range tests; no runtime method |
| SmoothQuant | [2211.10438](https://arxiv.org/abs/2211.10438) | Per-channel activation smoothing | **R**: needs calibration activations (alpha search) that we do not collect; it improves A8 accuracy, not speed, and our A8 route already adapts with per-slice FP32 scales (the measured best prefill config) |
| Pretraining LLMs with NVFP4 | [2509.25149](https://arxiv.org/abs/2509.25149) | NVFP4 training format | **P**: NVFP4 decode (E2M1/E4M3) implemented for weights/KV; training method not |

### 2.2 Attention, KV cache and long context

| Paper / reference | Link | Proposal | Status / remaining gap |
|---|---|---|---|
| FlashAttention | [2205.14135](https://arxiv.org/abs/2205.14135) | IO-aware tiled online-softmax attention | **P**: native tiled prefill/decode GQA attention exists; training/backward and full original feature set not |
| FlashAttention-2 | [2307.08691](https://arxiv.org/abs/2307.08691) | Better work partitioning | **P**: some tiling/occupancy work; not full FA2 split/partition schedule |
| GQA | [2305.13245](https://arxiv.org/abs/2305.13245) | Grouped-query KV sharing | Implemented in native kernels (not remaining); listed for provenance |
| FlashDecoding++ | [2311.01282](https://arxiv.org/abs/2311.01282) | Split-KV decode blocks + softmax schedules | **P**: multi-CTA split-KV with merge implemented for the ROT formats (`attention_gqa_rot_split_kernel` + `attention_gqa_rot_split_finalize_kernel`, optional `split_state`/`split_chunks` on `attention_gqa_rot_f32`, wired for Gemma4 with a runtime workspace and `NINFER_RDNA2_NO_SPLIT_KV` toggle). Oracle `kv_rot4 split_kv max_abs=1.49e-08 PASS`; 31K-context Gemma4 decode 32.28/32.29 -> 46.04/46.24 tok/s (+42.8%), identical ids. Remaining: split variants for KIVI/Inkling2/other cache formats and the softmax schedule variants BF16 default path split (`attention_gqa_bf16_split_kernel`, oracle `kv_bf16 split_kv max_abs=2.42e-08 PASS`): 31K decode 36.03/35.67 -> 47.61/54.84 tok/s across two pairs, identical ids KIVI packed split variant (`attention_gqa_kivi_split_kernel`, oracle `kivi split_kv max_abs=1.86e-08 PASS`): 31K decode 25.01 -> 47.16 tok/s, identical ids Inkling2 ROT split (`attention_rot_split_kernel` + finalize, `ink_split_state` workspace, `NINFER_RDNA2_NO_SPLIT_KV`): oracle `inkling2_split k4 v4 / k8 v8 chunks=4 diff=4.66e-08 / 5.22e-08 PASS`; 8K-context Inkling-2-Mini decode 9.22 -> 15.12 tok/s (+64%), identical ids. Inkling2 F16 default split (`attention_split_kernel` + finalize on `attention_f32`): oracle `f16 chunks=4 diff=2.24e-07 PASS`; 8K decode 9.22 -> 15.18 tok/s (+64.6%), identical ids. llama.cpp's HIP FA uses the same split+reduce structure while its CPU FA does not split |
| PagedAttention / vLLM | [2309.06180](https://arxiv.org/abs/2309.06180) | Block-paged KV and sharing | **P**: 4 KiB paged/slab/evict pools for Laguna/Qwen4(ROT); no prefix sharing/continuous batching; new families not paged. Multi-sequence scaling measured on Qwen3.8-Flash-Next (`bench_multi_seq_engine`, 3 sequences, 8 new tokens, 1024 ctx): 1.48 tok/s aggregate vs 4.47 tok/s running the sequences sequentially - the multi-seq path is 3x slower, it does not amortize expert reads across sequences |
| KIVI | [2402.02750](https://arxiv.org/abs/2402.02750) | Asymmetric per-channel K / per-token V 2-bit KV | **P**: implemented for both attention families. Generic ROT path (`NINFER_RDNA2_KV_ROT_MODE=kivi`, sentinels K=130/V=131; packed-cache `attention_gqa_kivi_kernel`, ring rows for sliding-window layers) and Inkling2 (`kv_prepare_kivi` + `kv_store_kivi` + `inkling2::attention_rot_f32` 130/131). Oracles: generic `kivi_kv ... attn=0 packed=2.88e-07 PASS` (packed vs independent host softmax), Inkling2 `inkling2_kivi_kv full max_abs=0.139 / sliding 0.3218 PASS` vs BF16, suite 283/0. Real models: Gemma4 and Qwen3.5 generate the same ids as BF16 KV (`818 5279 529 7001 563 5213 50429 84750` / `760 6511 ... 279`), Gemma4 KV 346 MB -> 101 MB at 4096, prefix restore ids match; Inkling2 NLL 1.17402 vs 1.16982 default MXFP8 and 1.16466 rot8 (34 scored tokens). Remaining combinations reject kivi explicitly: KV_HOST, paged KV K2V1 1-bit V tier (`NINFER_RDNA2_KV_ROT_MODE=kivi-k2v1`, V sentinel 132, generic + Inkling2): oracle `v1=0 packed_v1=3.85e-07 PASS`, Gemma4 ids match BF16, Inkling2 NLL 1.2625 vs 1.17402 (2-bit V) and 1.16982 (default MXFP8) QSA sparse selection (qwen4exp) now supports kivi in `qsa_sparse_attention_rot_f32`: oracle `qsa_kivi / qsa_kivi_v1 max_abs=0 PASS` against the dense KIVI kernel (host-softmax verified). E2E A/B at pruning context (Qwen3.8-Flash-Next REAP-320, `NINFER_RDNA2_QSA_BUDGET_BLOCKS=64`, 1024 prompt, 256 decode): prefill 111.9 vs 35.5 tok/s (kivi 3.2x faster - smaller cache), decode 6.79 vs 22.9 tok/s (kivi 3.4x slower - packed reads cost more ALU per byte), ids diverge after 4 tokens (the baseline degenerates into a prompt loop with this synthetic seed, so greedy ids give no quality verdict) KV_HOST (host-backed KV) now supports kivi via `kv_kivi_store_host`/`kv_kivi_stage_host` (ring range copies in `kivi_layout.cuh` offsets): oracle `kv_host_kivi 130/131 & 130/132 cache_bytes kdiff=0 vdiff=0 streamed host parity max_abs=0 slice_abs=0 PASS`; K2-Horizon e2e (512 prompt, 16 decode) prefill 140.1 vs 152.2 tok/s and decode 6.41 vs 9.16 tok/s for rot8 (ids differ - 2-bit V is lossy). Remaining KIVI combination: none at the ops level - paged KV is wired (`kv_store_paged_kivi_f32` + KIVI branches in `attention_gqa_paged_rot_kernel` and `qsa_sparse_attention_paged_rot_kernel`, per-layer window/group-scale side buffers): oracle `qwen4_paged_kivi tpp=10 max_abs=0 PASS`; Qwen3.8-Flash-Next paged warm A/B: decode 25.1/24.9 vs rot4 34.7/34.0 tok/s (1.37x slower), prefill 149 vs 162 tok/s. The earlier 2.5x gap was first-touch cost - traced device ops, host time, idle time, syncs and the store (0.006 ms/call) all measure equal within 2%, so the residual is the packed-read ALU |
| KVQuant | [2401.18079](https://arxiv.org/abs/2401.18079) | Per-channel/pre-RoPE low-bit KV, outlier isolation | **R**: per-channel K is our KIVI codec (measured 3.4x slower on QSA, 1.37x paged vs ROT4); non-uniform types need calibration; pre-RoPE K storage is a large layout change whose upside exists only below 4 bits, where the measured quality gate already diverges at token 220 |
| QServe | [2405.04532](https://arxiv.org/abs/2405.04532) | W4A8KV4, progressive group quantization | **R**: W4A8 tensor-core GEMM is the core contribution (no RDNA2 analog); A8 and KV4 already exist here (ROT4 measured best), per-channel K is our KIVI codec, group sizes are conversion-side |
| RotateKV | [2501.16383](https://arxiv.org/abs/2501.16383) | Adaptive outlier-aware rotations | **R**: selective Hadamard is our FlagRot codec; pre-RoPE storage is the layout change assessed for KVQuant; sink-aware protection is lossy selection; 2-bit needs calibration and ROT4 stays the measured best 4-bit |
| PolarQuant | [2502.02617](https://arxiv.org/abs/2502.02617) | Polar-transformed KV quantization | **R**: rotation-based KV codec whose decode needs per-element polar reconstruction; RDNA2 measured extra attention ALU costs more than saved bytes (KIVI 3.4x slower on QSA vs ROT4) |
| SageAttention / SageAttention2 | [2410.02367](https://arxiv.org/abs/2410.02367), [2411.10958](https://arxiv.org/abs/2411.10958) | Attention-specific quantized Q/K smoothing | **R**: the smoothing lesson is embodied in our A8 per-slice scaling; the INT8/FP8 MMA gains need tensor cores gfx1031 lacks, and attention-side quantization ALU has measured costlier than saved bytes here |
| InfiniGen | [2406.19707](https://arxiv.org/abs/2406.19707) | Dynamic essential-KV prefetch/selection | **R**: lossy KV selection cannot be the exact default; our KV is GPU-resident (expert weights are the bottleneck) and the rehearsal predictor is the prefetch class measured exhausted here |
| SnapKV | [2404.14469](https://arxiv.org/abs/2404.14469) | Observation-window KV compression | **R**: lossy clustered KV eviction cannot be the exact default; our KV is GPU-resident and small beside the expert weights, which are the measured bottleneck |
| MFlashKV | [2612.09588](https://arxiv.org/abs/2612.09588) | SSD-backed sparse KV lookahead on Linux RDMA/NVMe | **R/EV**: Windows/WDDM/gfx1031 does not provide Linux XIO/RDMA; only paged-pool concepts reused |
| FlagRot (ROT/HAV/FlagRot-QW codec reference) | [2611.03992](https://arxiv.org/abs/2611.03992) | Selective per-32 Hadamard flags in scale sign bits | **P**: fixed Hadamard ROT4/NVFP4/FlagRot codecs exist flat; adaptive FlagRot selection/quality gate on Qwen4 not implemented; paged FlagRot rejected |
| TurboQuant / QJL codec reference | ICLR 2026 / KVLinC refs | Polar + 1-bit QJL residual estimate | **P**: flat QJL/KVLinC-QJL codecs implemented; paged variants rejected; no fused 3-bit TQ codec |
| Paged INT8 / NVFP4 / FlagRot / QJL / SAW / KVLinC | internal codec extension | Paged non-ROT KV | **R/NI**: paged KV only supports ROT 2/4/8 and hybrids; INT8/NVFP4/FlagRot/QJL/SAW/KVLinC paged paths remain rejected |
| LooM: Loop-Invariant Memory for Causal Encoder–Decoder Language Models | [2611.06835v1](https://arxiv.org/html/2611.06835v1) | Publish loop-invariant KV once per layer; later loop passes reuse it (plus path search/planner/SWA replay in paper) | **P**: opt-in `NINFER_RDNA2_INK_LOOM=1` KV sharing in `inkling2_loop` with `kv_owner`/`kv_write`, owner-only caches, skipped K/V ops/history on read-only passes, `INK_LOOM_MODE` variants (`publish` paper default, `pair_first`, `pair_last`, `pair_outer`, `overwrite`, `mid`) and `INK_LOOM_LAYERS` filters; kernel oracle and real e2e (1K/262K/1M, chunked, DSpark) verified. NLL pass: `publish` +0.679, best `mid` +0.126, ROT4 KV +0.032 with less memory - approximate on the per-visit-KV checkpoint (not lossless), default off; docs TODO section 1. Remaining NI: random-depth/static path search, skipped-layer publication reuse, learned planner, grouped memory, SWA replay prefill |
| Multi-vector/decoupled KV codecs beyond as-stored | internal | — | See `KV_LINCS`/`MTP_AND_CACHE` notes; only stored GGUF blocks accepted |

### 2.3 GDN / linear attention recurrence

| Paper / reference | Link | Proposal | Status / remaining gap |
|---|---|---|---|
| Gated Linear Attention (GLA) | [2312.06635](https://arxiv.org/abs/2312.06635) | Chunkwise parallel gated linear attention | **P**: the chunked form is implemented for GDN (exact, oracle-verified) and measured 240-245 vs 265 tok/s; the serial scan stays the default |
| Mamba-2 / SSD | [2405.21060](https://arxiv.org/abs/2405.21060) | SSD block/chunk algorithm | **P**: the SSD chunk decomposition (intra-chunk + low-rank state term) is exactly our chunked GDN kernel (host oracle 1.11e-16, GPU oracle PASS, exact in-runtime but measured 8% slower than the serial scan; SSD's speedup itself is tensor-core matmuls RDNA2 lacks) |
| Parallelizing Linear Transformers with Delta Rule | [2406.06484](https://arxiv.org/abs/2406.06484) | WY/chunkwise DeltaNet | **P**: the WY chunk form is implemented for GDN (host algebra oracle 1.11e-16, GPU oracle PASS) and measured slower; the token-sequential fused path stays the default |
| Gated Delta Networks | [2412.06464](https://arxiv.org/abs/2412.06464) | GDN recurrence and chunkwise form | **P**: exact recurrence/state update implemented; chunkwise parallel training/prefill algorithm not |
| Persistent-State Dataflow Accelerator for Linear Attention | [2603.05931](https://arxiv.org/abs/2603.05931) | FPGA persistent-state decode | **R/NI**: different hardware; kernel motivation only |
| FlashQLA | [2611.32039](https://arxiv.org/abs/2611.32039) | Context-parallel GDN boundaries | **R**: context parallelism splits a sequence across GPUs; our multi-GPU mode is pipeline stages over whole layers, and its single-GPU gains are over FLA's chunk form, which our measured serial GDN already beats |
| SPARE | [2611.07552](https://arxiv.org/abs/2611.07552) | PCA recurrent-state compression | **R/NI**: state truncation changes semantics; no profile |
| SpecLA | [2607.16673](https://arxiv.org/abs/2607.16673) | Stateful speculative verification for linear attention | **P**: per-token factors kept (`q4_hist_qkvz`/`q4_hist_ba`) and the accepted-path commit is factorized (`q4_gdn_tree_commit_f32`, oracle 1.01e-06); the serial replay stays the default since the tree path measured at parity |
| Twig | [2608.01651](https://arxiv.org/abs/2608.01651) | Tree speculative decoding for hybrid models | **P**: tree verify/commit implemented (`q4_gdn_tree_verify_f32`/`q4_gdn_tree_commit_f32`, oracle-verified; QSA ancestor masks on flat/grouped/int8 paths, chain BITWISE, branching host-ref PASS) and wired with a parent array; measured at parity (48.3 vs 49.7 tok/s) so it stays opt-in |

### 2.4 MoE inference, expert caching and CPU-GPU/disk streaming

| Paper / reference | Link | Proposal | Status / remaining gap |
|---|---|---|---|
| Switch Transformers | [2101.03961](https://arxiv.org/abs/2101.03961) | Top-k routed MoE | Architectural reference (routed/shared expert math supported); not a runtime feature |
| DeepSeekMoE | [2401.06066](https://arxiv.org/abs/2401.06066) | Fine-grained routed + shared experts | Supported model-math reference; not a distinct runtime algorithm |
| Sparsely-Gated MoE (Shazeer et al.) | [1701.06538](https://arxiv.org/abs/1701.06538) | Noisy top-k gating + load balancing | Architectural reference (top-k routed and shared expert math supported); training-side noisy gating/balancing not implemented |
| Conditional Memory via Scalable Lookup (Engram) | [2601.07372](https://arxiv.org/abs/2601.07372) | O(1) N-gram lookup as a complementary sparsity axis | **P**: Engram lookup implemented for `hy_v4_flash` (2/3-gram hash token map, per-layer table lookup, RMS key/value gate, residual update) and n-gram/PLE tables for Qwen4; remaining: deadline-based table tiers, learned MoE/Engram allocation (training-side) |
| Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (SlackTier) | [2611.13413](https://arxiv.org/abs/2611.13413) | Tier Engram tables by per-layer prefetch deadline; issue all lookups at step start; split a small GPU row cache across layers | **NI/EV**: Engram/PLE rows are read per layer on demand through the weight cache; no step-start batched lookup issue, per-layer deadline model or split GPU row cache. Measured on Qwen3.8-Flash-Next decode (`NINFER_RDNA2_SECTION_TIMER=1`): the whole PLE section (table lookup included) is 0.07 ms/token of ~90, so the tiering has no headroom on this workload |
| DeepSeek-V3 Technical Report | [2412.19437](https://arxiv.org/abs/2412.19437) | MLA, auxiliary-loss-free routing, MTP | **P**: latent MLA/compressed KV and MTP companion paths for DeepSeek4/41; no DeepSeek-V3 model runtime, no auxiliary-free balancing training |
| Pre-gated MoE | [2308.12066](https://arxiv.org/abs/2308.12066) | Move next-block gating into current block | **R/NI**: requires model retraining/weight changes |
| PowerInfer | [2312.12456](https://arxiv.org/abs/2312.12456) | Hot/cold neuron CPU-GPU split | **P**: AVX2 host expert dots + routed SwiGLU kernel exist in `src/rdna2/ops/ggml_host.h`; no hot/cold split or runtime CPU share |
| Fast Inference of MoE with Offloading | [2312.17238](https://arxiv.org/abs/2312.17238) | LRU expert cache + speculative prefetch | **P**: heat-decayed expert cache and prefetch ring exist; no learned/LRU-only policy or speculative prefetch default |
| MoE-Infinity | [2401.14361](https://arxiv.org/abs/2401.14361) | Request-level activation expert prefetch | **P**: `prefetch_active_experts` issues async expert prefetch at 9 call sites (Inkling2/Qwen3.5/Gemma4/K2/DeepSeek/Flint paths); cross-request activation prefetch and its scheduler not |
| Fiddler | [2402.07033](https://arxiv.org/abs/2402.07033) | CPU/GPU per-expert orchestration + CPU kernels | **P**: AVX2 host dots + routed SwiGLU in `src/rdna2/ops/ggml_host.h` (Q4_K/Q5_K/Q6_K 5.4x/4.7x/10.2x, MXFP4 109x over scalar - 4.97 vs 0.045 G MAC/s, oracles PASS); CPU share wired end to end in the Qwen3.5 MoE path (`NINFER_RDNA2_CPU_SHARE`, route partition + worker pool + H2D merge, ids identical). 2 GiB VRAM cache A/B: GPU-only 20.43 tok/s vs share 10/25/50 = 18.40/18.00/16.52 tok/s - still not competitive on this RX 6700 XT + Zen 3 (the PCIe MXFP4 copy is cheaper than host dots), opt-in only; the AVX2 MXFP4 dot lifted the share from 1.03 tok/s |
| KTransformers | DOI 10.1145/3731569.3764843 | AMX CPU experts, async scheduling, Expert Deferral | **P**: AVX2 host expert dots + CPU expert share exist (see Fiddler); the reference kt-kernel stack uses AMX/AVX512/AVX2 CPU experts with NUMA-aware scheduling and a 3-layer GPU-CPU-Disk prefix cache over ROCm/CUDA; AMX, their scheduler and Expert Deferral (rejected as lossy) not |
| TwinCore | [2612.28716](https://arxiv.org/abs/2612.28716) | Native-exact heterogeneous CPU-GPU serving: AVX2 lanes mirroring Tensor Core arithmetic, one shared host/GPU weight layout, eligibility gate, in-place GPU recovery | **P**: CPU expert share exists with the host tier in the GPU slot layout (5.4x AVX2 Q4_K dots, MXFP4 109x, opt-in - measured 16.5-18.4 vs 20.43 tok/s GPU-only); bit-for-bit CPU/GPU equality, the eligibility gate and in-place recovery not |
| Not All Models Suit Expert Offloading | [2505.16056](https://arxiv.org/abs/2505.16056) | Local routing consistency (SRP/SCH metrics); cache ~2x active experts suffices | **EV/P**: heat-decayed expert cache and routing profile exist (host cache +13% measured); SRP/SCH measurement not implemented, cache sizing still heuristic |
| How Flexible Is MoE Routing? | [2612.28906](https://arxiv.org/abs/2612.28906) | Feasibility/complexity of route changes under TV tolerance; memory floor for replicated experts | **EV**: theory preprint, no runtime method adopted; a TV-tolerance filter is a candidate for conservative route prediction |
| ExpertFlow | [2410.17954](https://arxiv.org/abs/2410.17954) | Learned routing predictor, token reorder | **NI** |
| AdapMoE | [2408.10284](https://arxiv.org/abs/2408.10284) | Sensitivity-based gating | **R/NI**: changes output semantics |
| HOBBIT | [2411.01433](https://arxiv.org/abs/2411.01433) | Mixed-precision cache-miss substitution | **R/NI**: requires alternate precision representations; as-stored contract forbids default |
| DAOP | [2501.10375](https://arxiv.org/abs/2501.10375) | Scenario-aware CPU precomputation | **NI** |
| In-depth Analysis on Caching/Pre-fetching in MoE | [2511.05814](https://arxiv.org/abs/2511.05814) | LFU vs LRU trace study | **P**: decayed-heat cache exists; trace replay/learned policy harness not |
| SpecMD | [2602.03921](https://arxiv.org/abs/2602.03921) | Least-Stale eviction | **P/!**: Least-Stale (LRU) eviction implemented as `NINFER_RDNA2_EXPERT_POLICY=lru`; measured 29.56/29.54 vs 29.65/29.74 tok/s for the heat policy on Qwen3.8-Flash-Next (decode 64) - no change, heat stays the default |
| FlashMoE | [2601.17063](https://arxiv.org/abs/2601.17063) | ML/adaptive SSD replacement | **NI** |
| Specter / MoE-SpeQ | [2511.14102](https://arxiv.org/abs/2511.14102) | Quantized draft lookahead for expert movement | **NI**: no lookahead expert buffer; Qwen4 MTP default off |
| Bevy | [2611.04794](https://arxiv.org/abs/2611.04794) | Concurrent-request runahead/prefetch | **NI**: runtime is single-request except limited Laguna/Qwen4 multi-seq paths |
| FreeToken | [2608.16157](https://arxiv.org/abs/2608.16157) | Adaptive CPU/GPU/cache mapping | **EV/NI**: Basalt-style cost idea referenced; no adaptive placement controller |
| ZipMoE | [2601.21198](https://arxiv.org/abs/2601.21198) | Lossless compression + cache affinity | **R/NI**: repacking/compression outside direct GGUF-as-stored contract |
| APRO-MoE | [2612.16084](https://arxiv.org/abs/2612.16084) | Base precision + SSD refinement bytes | **R/NI**: nested representations not supported |
| Edge0 | [2609.18063](https://arxiv.org/abs/2609.18063) | Trained prerouter / SSD streaming | **R/NI**: model-release-specific head; Edge0 model family also missing |
| Capacity-Law Serving of a 235B MoE | [2612.15529](https://arxiv.org/abs/2612.15529) | Trace/union-demand bounds for SSD | **EV**: informs cache sizing/expectations; no runtime implementation |
| Dynamic Expert Quantization | [2511.15015](https://arxiv.org/abs/2511.15015) | Runtime per-expert bit allocation | **R/NI**: requires multiple stored precisions |
| EAQuant | [2506.13329](https://arxiv.org/abs/2506.13329) | Conversion-side MoE PTQ | **NI** (conversion tooling not part of RDNA2 runtime) |
| MoTE | [2506.14435](https://arxiv.org/abs/2506.14435) | Ternary routed experts | **NI** (conversion-side) |
| ProQuant | [2610.30779](https://arxiv.org/abs/2610.30779) | Prune/prioritize mixed precision | **NI** (conversion-side) |
| MoE-Gen | [2503.09716](https://arxiv.org/abs/2503.09716) | Token accumulation/batching | **NI**: single-request streaming runtime |
| Static Batching of Irregular Workloads on GPUs | [2501.16103](https://arxiv.org/abs/2501.16103) | Device-built grouped task tables | **P**: `moe_build_device_jobs_f32` device job table exists for DeepSeek2-style grouped routing and now Inkling2 (grouped gate/up/down/reduce over Q2_0 and NVFP4 block-64 expert weights, oracle-verified); not universal across all runtimes |
| GC-MoE | [2611.04222](https://arxiv.org/abs/2611.04222) | CUDA Green Contexts expert-parallel dispatch | **R**: CUDA-only/Blackwell/Hopper FP8-FP4, no RDNA2 analog |
| HybriMoE | [2504.05897](https://arxiv.org/abs/2504.05897) | Hybrid CPU-GPU MoE scheduling/cache | **NI**: no CPU expert scheduler |
| PreScope / LayerScope | [2509.23638](https://arxiv.org/abs/2509.23638) | Predictive MoE scheduling | **NI** |
| SSD-LLaMA | [2609.18110](https://arxiv.org/abs/2609.18110) | SSD-native trillion-param MoE | **NI/EV**: Linux/SSD architecture; not ported |
| PagedMoE | [2611.03173](https://arxiv.org/abs/2611.03173) | Cross-precision expert caching | **R/NI**: multiple precisions not stored |
| CECAR | [2611.20119](https://arxiv.org/abs/2611.20119) | Cache/expert co-aware routing | **NI** |
| OD-MoE | [2512.03927](https://arxiv.org/abs/2512.03927) | Offloading/decoding MoE scheduling | **NI** |
| PACER | [2612.02987](https://arxiv.org/abs/2612.02987) | HBF-hardware MoE | **R/NI**: HBF memory not present |
| ExpertFetch | [2612.27039](https://arxiv.org/abs/2612.27039) | On-chip L2 caching unit simulation | **NI** |
| Tideway | [2611.14848](https://arxiv.org/abs/2611.14848) | 3-tier expert storage, heat/pin policies | **P**: 3-tier VRAM/RAM/disk store, heat quotas, pinned host slabs, per-layer host quotas exist; cross-request dedup pools, variable per-phase tensor layouts/repacking not |
| Speculating Experts | [2603.19289](https://arxiv.org/abs/2603.19289) | Cross-layer route predictor + async VRAM prefetch | **Opt-in/disabled**: `NINFER_RDNA2_VRAM_PREFETCH=1` implemented; measured regression (28.58 vs 32.56 tool tok/s warm) and default off |
| MoEpic | [2509.08342](https://arxiv.org/abs/2509.08342) | Vertical expert split / device staging | **EV/NI**: vertical split deferred; host/ReBAR direct read measured same 27.1 GB/s as DMA, PCIe-bound |
| Seppia | [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) | 3-tier cache + spec verification + codecs | **P**: cache/heat/pin and DFlash/MTP opt-in capabilities exist; remaining DFlash2/Suffix drafter for Qwen4/Inkling2, CUDA Mega-Graph, W4A8/int8 KV default, host-pinned PLE table not ported |
| Strata | [Niko1221/Strata](https://github.com/Niko1221/Strata) | n-gram hash, expert cache, CPU miss share | **P**: n-gram/context lookup and heat cache exist; CPU miss-share/AVX2 pool and Strata server not ported |
| Basalt | [jesdga95/basalt](https://github.com/jesdga95/basalt) | 3-tier cache, per-layer quotas, pinned slabs, prefetch, WDDM lessons | **P**: per-layer VRAM/host quotas, decayed heat, protected pins, lazy pinned 16-slot host slabs, overlapped-read prefetch ring, WDDM lessons implemented; CPU expert share/AVX2 kernels, IOCP/direct-read tuning, cross-request borrowing/dedup, `.basalt` format and route-tail skip not |
| LookAtMyQuant | [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant), [Qwen4-35B-A3B 3.5-10.6GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB) | KL-measured trellis quantization compiler + flash-split runtime (hot weights resident, cold experts via `os.pread` LRU), two-tier K2V1 KV, prompt prefix cache, paged continuous batching (2.4 MoE inference, expert caching and CPU-GPU/disk streaming) | **P/EV**: heat-decayed expert cache with disk streaming, host-backed/paged KV, streaming n-gram/PLE tables, exact multi-entry prefix cache and split-KV decode reductions now exist. README review (2026-12-22): their runtime keeps sliding-window KV as small FP16 rings, global KV at q8_0/q4_0, and moves cells past a VRAM limit to pinned host memory (we have rings + host KV); K2V1 is a 2-bit K / 1-bit V tier (our KIVI is 2/2 - a 1-bit V mode is the concrete gap); they fuse chunked Gated DeltaNet prefill kernels (16-37% prefill on Qwen3.8-27B; our GDN is token-sequential) and split long-span attention decoding 32/64-way (our split-KV is up to 8-way on the ROT/BF16 paths); Turbo4 does 4-bit speculative decoding with dynamic beam trees and exact suffix lookup (we have linear chains only); hot-bucket PLE pinning, 16-way parallel table reads and paged continuous batching not ported. Trellis formats (`rtr1-4`, `lm4-8`) and packed HF checkpoints are conversion-side / not GGUF as-stored, so the model itself is EV methods-only |
| DeepSeek-V4.1-Flash report | [2609.19969](https://arxiv.org/abs/2609.19969) | Compressed latent/indexer KV, SWA bounded replay, DSpark, mHC | **P**: cross-layer KV/index reuse, compressed caches, SWA bounded replay (`NINFER_RDNA2_DS41_REPLAY=1`) implemented; full DSpark Markov/multi-stage drafter, Single-Pass mHC, encoder SWA replay, prefix cache of replay state, overlapped Engram reads not |
- **Veltra public reference** (`MrRetslav/veltra-public`, CPU engine): opt-in lossy MoE top-k cap added as
  `NINFER_RDNA2_MOE_K` (renormalized top-k; default off). Method map: APEX
  router-mass renormalization (`rc3_nrm`) NI (lossy), screened output head NI,
  EAGLE-3 drafter + Q4 tree verification NI (MTP/DSpark/DFlash verification
  exists), hybrid prefix state snapshots now P (Gemma4/Qwen3.5/Qwen4/Inkling2
  prefix cache), CPU AVX2 expert pool NI, continuous batching NI, int8 KV and
  chunked DeltaNet prefill already exist. Their measured non-wins (sub-4-bit
  requantization, router-threshold pruning) match ours.
  CPU-only benchmarks (docs/BENCHMARKS.md, Ryzen 9 3900, 8-12 threads):
  Qwen3.6-35B-A3B pp512 155.69 / decode 44.74 tok/s (top-8 + MTP) against
  llama.cpp 98.24 / 12.44; Qwen3-30B-A3B decode 19.5/18.6/17.3 tok/s default at
  8 threads; Qwen4 19.98 tok/s at 9 threads. Implication for us: RDNA2
  Qwen3.5-35B-A3B decode at 4K is ~18.4 tok/s, barely above a 9-12-thread CPU
  engine, so expert delivery rather than math is the bottleneck. The shared CPU
  routed-SwiGLU kernels for the exact Qwen3.5 geometry (h2048_i512_e256_k8
  q4_q6/q4_q5) already exist under src/ops/moe/routed_swiglu/cpu, so the CPU
  expert share is the highest-value MoE port.
  Measured own CPU ceiling (`probe_cpu`, Ryzen 5 5600X 6C/12T, DDR4): RAM
  streaming 29.0/39.1/40.1/35.8 GB/s at 1/2/4/12 threads; AVX2 K-quant dots
  6.15/12.5/24.9/29.5 GMAC/s. That gives ~10 tok/s for a 3B-active model
  (MAC-bound) and ~5 tok/s for Qwen3.8-Flash-Next (8.1 GB/token, bandwidth-bound)
  - Veltra's 20.2/38.5 sits 2-4x above us on the same class mainly because
  their benchmark runs 9 pinned threads on a 12-core 3900 while we have 6
  physical cores: 20.2 tok/s on A3B needs ~53-60 GMAC/s, i.e. ~6 GMAC/s per
  thread, matching our measured 6.15 single-thread. Per-core the AVX2 dots
  already match; with 6 cores our CPU would be MAC-bound at ~37 GMAC/s (~12
  tok/s for A3B) while their 9 threads are DRAM-bound at ~30 GB/s. The GPU path
  (37.3) stays ahead of all of it.
  MTP on Qwen3.8-Flash-Next measured neutral within run noise (38.33/38.43 tok/s
  at 2/3 draft tokens vs 35.8-38.5 plain), consistent with the head cost per
  draft token.
  Cross-engine check on the same model class (measured 2026-12-23): our GPU engine
  on Qwen3.5-35B-A3B does 37.3 tok/s decode / 264 tok/s prefill, against Veltra's
  CPU Qwen4-35B-A3B 20.2 plain and 38.5 with EAGLE-3 speculation - so plain GPU
  decode already beats plain CPU decode 1.85x, and their speculative 38.5 only
  matches it. The transferable Veltra win is therefore the tree/batched
  speculative verifier (1.9x over their bandwidth bound), not CPU execution:
  CPU-only for our 8.1 GB/token active set would be ~5 tok/s from RAM bandwidth
  alone. Sub-4-bit requantization also became compute-bound and lost acceptance
  on their Zen 2, matching our -RQ caution.

### 2.5 Speculative decoding and drafting

| Paper / reference | Link | Proposal | Status / remaining gap |
|---|---|---|---|
| Fast Inference from Transformers via Speculative Decoding | [2211.17192](https://arxiv.org/abs/2211.17192) | Draft-then-verify lossless acceptance | **P**: target verification of MTP/DSpark/DFlash drafts implemented; sampled rejection-sampling path not universal |
| Medusa | [2401.10774](https://arxiv.org/abs/2401.10774) | Multiple decoding heads | **R**: needs trained head artifacts that do not exist for our models; the tree-verify half is implemented (ancestor masks, GDN tree commit) |
| EAGLE-3 | [2503.01840](https://arxiv.org/abs/2503.01840) | Feature-level drafting head | **R**: multi-layer feature conditioning is what our DFlash2 taps do; EAGLE needs a trained head artifact that does not exist for our models, and companion-drafter loading/gating (MTP/DFlash2/DSpark) is implemented |
| Multi-token Prediction | [2404.19737](https://arxiv.org/abs/2404.19737) | MTP objective | **P**: MTP heads supported when artifact carries them (Qwen35/4/DeepSeek4 preview); no MTP training/conversion-side producer |
| REST | [2311.08252](https://arxiv.org/abs/2311.08252) | Retrieval-based suffix drafting | **P**: context lookup/multi-token drafts exist; the external corpus datastore (suffix array + Trie) is the only new piece and needs a corpus file - read, verdict R/P, no implementation |
| SSSD | [2411.05894](https://arxiv.org/abs/2411.05894) | N-gram speculative decoding | **P**: context lookup exists; hardware-adaptive depth/tree policy not |
| Cacheback | [2511.21699](https://arxiv.org/abs/2511.21699) | LRU n-gram cache drafts | **R**: our exact full-history lookup is a superset of the LRU n-gram cache; its tree growth is the tree shape measured slower here, and the frozen corpus table is cold-start-only (needs offline corpus data) |
| Goose | [2604.02047](https://arxiv.org/abs/2604.02047) | Anisotropic speculation trees | **R**: tree verify/commit exists (Twig, QSA ancestor masks); spine-tree mode implemented (`NINFER_RDNA2_LOOKUP_SPINE=<depth>`) and measured slower than the chain (17.03/16.77 vs 17.82/18.02 tok/s at lookup 7, ids identical) |
| Speculative Decoding: Performance or Illusion? | [2601.11580](https://arxiv.org/abs/2601.11580) | Workload acceptance/verification study | **EV**: used for opt-in/default-off discipline; no code |
| STAND | [2506.04708](https://arxiv.org/abs/2506.04708) | Stochastic adaptive n-gram drafting | **R**: coupled verify already makes any draft distribution lossless; deterministic lookup acceptance is already high where locality exists, adaptive width measured neutral, tree shapes measured slower |
| DSpine drafter (Tencent) | [WaveCut/Qwen3.8-27B-DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all) | Standalone drafter artifact | **NI** in RDNA2 tree |
| DMTP drafter / Qwen4 DFlash2 / Gemma4 DFlash-DSpark | artifact references | Companion drafters for Qwen4/Gemma4 | **NI**: Qwen4 embedded MTP only; no Qwen4 DFlash2/DMTP, no Gemma4 assistant/DFlash/DSpark |

### 2.6 Systems, scheduling and measurement papers

| Paper / reference | Link | Proposal | Status / remaining gap |
|---|---|---|---|
| FlexGen | [2303.06865](https://arxiv.org/abs/2303.06865) | Cost-model placement/batching/offload | **P**: 3-tier weight/KV offload exists; offline placement search and batching not |
| LLM in a flash | [2312.11514](https://arxiv.org/abs/2312.11514) | Flash-backed inference, large aligned reads | **P**: whole-expert grouped reads and bounded staging exist; no window/skip activation (lossy), IOCP/O_DIRECT tuning not complete |
| Sarathi-Serve | [2403.02310](https://arxiv.org/abs/2403.02310) | Chunked prefill + stall-free batching | **P**: `prefill_chunk` exists and its default is now the qwen4exp cap (1024): Qwen3.8-Flash-Next 2048-token prefill 59.6 -> 199.0 tok/s (3.3x), decode unchanged; mixed prefill/decode serving scheduler not |
| SGLang / RadixAttention | [2312.07104](https://arxiv.org/abs/2312.07104) | Radix prefix cache | **P**: multi-entry exact prefix cache (`NINFER_RDNA2_PREFIX_CACHE`, 4 LRU entries, longest full-prefix match) for Gemma4/Qwen3.5/Qwen4/Inkling2 with measured 40-671x full-hit and 4.6-21.7x partial-hit prefill reuse; radix node sharing/dedup of stored state and a serving scheduler not (opaque state snapshots are per entry) |
| Dissecting CPU-GPU Unified Physical Memory on AMD MI300A | [2508.12743](https://arxiv.org/abs/2508.12743) | MI300A UPM/coherence study | **R/EV**: APU/CDNA, not gfx1031 |
| Microbenchmark-Driven Analytical Performance Modeling | [2605.04178](https://arxiv.org/abs/2605.04178) | Calibrated analytical roofline | **EV/NI**: probes exist; analytical model not adopted |
| Stream-K | [2301.03598](https://arxiv.org/abs/2301.03598) | Work-balanced GEMM decomposition | **R**: measured ceiling too small - well-filled 64x128 launches are inner-loop bound (1948.8 of 2195.5 ms) and under-filled ones already use split-K (full-chunk extension rejected at ~2%); the cross-CTA fixup adds another reduction-order variant on top of the measured split-K batch variance |
| Taming Bitwise Behavior in GPU Kernels with Tensor Core | [2609.11356](https://arxiv.org/abs/2609.11356) | Reduction-order invariance checks | **P**: fixed-order routes/oracle tests exist; no static bitwise checker |
| God Does Not Play Dice: Batch Invariance | [2610.36623](https://arxiv.org/abs/2610.36623) | Batch-invariance kernel audit | **P**: `test_batch_invariance` audits GQA attention (BF16/ROT4/KIVI), the KIVI store under two chunkings, RMSNorm rows, dense Q4_K matmul and grouped MoE gate/up (cross-expert independence) at 64 tokens: ROT4, KIVI store, RMSNorm, matmul and grouped MoE bitwise; BF16 attention 1.79e-07 (prefill/tile kernel switch at batch >= 8); KIVI attention 0.373 (2-bit window/finalize boundary depends on total stored rows - inherent to the residual window); GDN multi-token vs per-token is covered by `qwen4 gdn_conv/gdn_recurrent multi-token` PASS |
| ROCm Compute Profiler RDNA Roofline | [docs](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/roofline.html) | Cache/traffic measurement caveats | Methodology reference only |
| AMD Instinct LLM inference benchmark | [2603.10031](https://arxiv.org/abs/2603.10031) | MI325X architecture-aware benchmark | **R/EV**: datacenter CDNA findings not authoritative for gfx1031 |

### 2.7 JEPA / representation-learning papers (reviewed, not applicable as engine code)

| Paper / reference | Link | Status / reason |
|---|---|---|
| INTACT | [2607.26056v2](https://arxiv.org/abs/2607.26056) | **NI/R**: PyTorch training/control code; only direct-vs-guarded verification gating inspired the opt-in DS4 MTP min-prob/accept gate |
| SADL | [2611.21596](https://arxiv.org/abs/2611.21596) | **NI/R**: training-side regularizer |
| LeJEPA | [2511.08544](https://arxiv.org/abs/2511.08544) | **NI/R**: representation training method (SIGReg) |
| LeWorldModel | [2603.19312](https://arxiv.org/abs/2603.19312) | **NI/R**: pixel JEPA world-model training |
| V-JEPA 2 | [2506.09985](https://arxiv.org/abs/2506.09985) | **NI/R**: video SSL / robot planner, unrelated to token inference |
| Platonic representations | [2610.39302](https://arxiv.org/abs/2610.39302) | **NI/R**: representation theory |
| LeVJEPA scaling laws | [2612.06223](https://arxiv.org/abs/2612.06223) | **NI/R**: video JEPA scaling laws |
| Chen, Why JEPA and LeJEPA Can Fail | [2612.26987](https://arxiv.org/abs/2612.26987) | **EV**: reinforces target argmax as only acceptance oracle |
| 360°-JEPA | [2612.22573](https://arxiv.org/abs/2612.22573) | **NI/R**: panoramic video representation training |

## 3. Pending model support

### 3.1 Missing model families

| Family | Reference | Pending items |
|---|---|---|
| **Gemma 4** (`Gemma4ForCausalLM` text) | `infer-all-RDNA/docs/gemma4.md`, `tools/reference/gemma4.py` | **Text engine implemented and real-artifact verified** (26B-A4B UD-Q2_K_XL and Q4_0, 31B Q4_0 at declared 262,144; full KV mode matrix, host KV up to 1M override, fused ops; final 1,533 prefill / ~127.8 tool (~113.6 steps) decode on 26B Q2_K_XL). Pending: companion **Gemma 4 Assistant MTP** drafter; DFlash/DSpark drafters for 31B; **vision tower** (27-layer ViT + projection + media tokens); Gemma 4 E2B/E4B/12B `gemma4_unified` (per-layer input embeddings, shared KV layers, audio/vision unified, 12B geometry); value-only full-KV layout; quantized/host-backed KV combinations; chat/tool-call output parsing, serving, multi-sequence/prefix cache, tensor/pipeline parallelism; performance targets |
| **Flint** (`FlintForCausalLM`, 39.8B MoE, 49 layers) | `infer-all-RDNA/docs/flint.md`, `src/models/flint` | **Text engine + `flint` BPE pre-tokenizer implemented and real `E:\flint-q4_1.gguf` verified at contexts through declared 262,144** (`Hello` -> `150006`, KV 7.57 GB at 262K). Pending: real `Flint-UD-Q4_K_XL.gguf` (23.4 GB) artifact; tokenizer exactness/generated text quality; chat/tool-call output parsing (GLM-4.7 style, typed decisions), reasoning/template edge cases; KV dtype/host-backed KV; context lookup drafting; serving/multi-seq/prefix cache; tensor/pipeline parallelism |
| **Hy4-Flash** (`HYV4FlashForCausalLM`, 125B total / 13B active, 42 layers) | `infer-all-RDNA/docs/hy4-flash.md`, `src/models/hy4_flash` | **Text GGUF engine now implemented (synthetic verified)** in `hy_v4_flash`: 4-stream iHC + output collapse, hybrid absorbed gated MLA with sinks (SWA ring + sparse), compressed k-pool indexer, leading dense + latent clamped-SwiGLU MoE + shared expert, Engram hash/table/gate, BF16 latent KV with opt-in host-backed sparse KV (`NINFER_RDNA2_KV_HOST=1`), batched pinned MLA and optimized indexer scoring. Pending: real `Hy4-flash-dondon-Q2_K_M` (56 GB) + Engram table (36 GB) load/prefill/decode/score and real tokenizer/dialect validation; quantized/paged KV codecs and async overlapped host staging (current sparse host path syncs per layer/chunk); Engram table residency tiers; GPU-optimized unpinned projections and faster/async indexer selection; context cache/prefix reuse; fixed-budget Latent MoE overlays; serving/TP/pipeline; real artifact absent on E:/C: |
| **Dense Qwen4** (`Qwen4ForCausalLM`) | `infer-all-RDNA/docs/qwen4-dense.md`, `src/models/qwen4_exp` | Same GDN + sparse-QSA blocks as Qwen4exp with SwiGLU MLP in every layer and MTP dense MLP, no MoE, no PLE/ngram table; geometries 2560/5120 hidden, hc rank 320/640, 24Q/2 or 4KV ×256, GDN 16 key/48 value heads ×128, indexer 4×128, intermediate multiple of 256; source is safetensors conversion path, no public checkpoint (synthetic only); real artifact absent |
| **Edge0-145B / Edge0-120B** (latent MoE `Qwen4Exp` variant) | `infer-all-RDNA/docs/edge0.md`, `tools/convert/edge0.py` | 8-group latent experts (width 1792 for 145B, 1280 for 120B) between group encoders/decoders; Q8_0/Q4_0 encoder/decoder matrices; NVFP4 or Q3_K/IQ4_NL experts with per-expert FP32 multipliers or per-layer column scales; n-gram table FP8/IQ4_NL; MTP block; vision tower; converted `.ninfer` packs not readable in RDNA2 tree (GGUF only), release folders absent |
| **Dexter-1 0.8B** (`DexterPolicy`, Steelman Labs VLA) | `infer-all-RDNA/docs/dexter.md`, `src/models/dexter` | Action-model forward pass (mouse cursor rows/buttons, no text generation); BF16 and INT8 per-64 weights/activations with INT8-row activation rounding; image/patch embedding, vision tower, cursor history; prefix reuse of cached image embeddings/KV/recurrent state bit-for-bit; `ActionEngine` route (`include/ninfer/action.h`); WebSocket protocol version 106 msgpack + `POST /v1/step` HTTP JSON/msgpack + session endpoints; no artifact on disk, no serving/vision stack in RDNA2 tree |
| **GLM-5.3-Flash** (`GLM5Next` upstream catalog) | upstream README/model catalog | Model architecture/runtime not implemented in RDNA2 tree and artifact absent locally; add as explicit family after reference implementation exists in `ninfer-all-RDNA`/artifacts available |
| **Qwen3.8-27B / Qwen3.6-27B dense catalog entries** | `docs/models.md` | `Qwen3.8-27B` dense (groupwise-int/nvfp4) reports in reference catalog; RDNA2 tree has not verified a 27B dense artifact (only 2B `qwen35` dense path verified); requires real artifact + geometry check, DSpine/DFlash2/MTP drafting, vision if present |

### 3.2 Pending per-model items for models already loading in RDNA2

- **Qwen3.8-Flash-Next (`qwen4exp`)**: real MTP/DFlash2 companion attach and quality/perf validation on 1M artifact; MTP default remains off; no `qwen4` latest looped variants; prefix caching; vision tower absent; serving absent; paged KV only ROT (INT8/NVFP4/FlagRot/QJL/SAW/KVLinC paged rejected); CPU expert share absent.
- **Qwen4-35B-A3B (`qwen4exp`)**: MTP drafting remains slower than plain decode on this card (default off); no Qwen4 DFlash2/DMTP companions; Qwen4 sparse QSA supports all flat codecs and ROT-paged, but paged INT8/NVFP4/FlagRot/QJL/SAW/KVLinC remain rejected; vision absent; multi-sequence path limited (no continuous batching/serving); real loop adapter support absent.
- **Qwen3.5-35B / Tiel-Coder / Ornith (Qwen35-MoE)**: MTP companion/embedded nextn loads, but gains are modest and k>=2 often slower; Ornith DFlash2 companion loads opt-in but is slower than off for short prompts; full-layer MTP head streaming for larger embedded heads not implemented; vision absent; no serving.
- **Qwen3-Coder-53B / K2-Horizon / Laguna / Inkling2 / DeepSeek-V4 / DeepSeek-V4.1 / GLM-4.7 / DeepSeek-Coder-V2**: KV modes remain opt-in and paged coverage is limited; host-backed KV streaming works only `k2-horizon`/`qwen3moe`; Inkling2 DSpark host-KV at 1M is ~4 GiB extra host RAM and long-active-context draft attention is PCIe-bound; Inkling2 LooM opt-in (`INK_LOOM=1`, modes `publish`/`mid`/`pair_*`/`overwrite`, per-layer filter) reduces unique layer caches but is approximate on the existing per-visit-KV checkpoint (NLL +0.126 best `mid`, +0.679 `publish`; ROT4 KV quantization is better on both quality and memory) and lacks path search/planner/SWA replay; DeepSeek-V4 preview MTP only first draft accepted and neutral/slower; DS4.1 replay is opt-in approximate at boundary; vision towers/vision/model-specific tool-call dialects/serving/TP/pipeline all absent in RDNA2 tree.
- **TQ1/TQ2 artifacts** (`E:/qwen-tq1*.gguf`, `qwen-tq2-fixed.gguf`): codec kernels pass oracle tests, but those on-disk artifacts are misquantized or missing tokenizer metadata (`diagnose-6700xt.m` §2.5); fix artifacts or regenerate, do not weaken loader.
- **All models**: `.ninfer` v3/v4 artifacts, HTTP/OpenAI/Anthropic/WebSocket serving, structured output, tool-calling output parsers, vision/video, tensor parallelism, pipeline stages, distributed multi-GPU, and CPU expert share remain missing.

### 3.3 Pending per-model items for models not yet implemented

- **Gemma 4 26B-A4B / 31B** (text validated on real 26B Q2_K_XL/Q4_0 and 31B Q4_0 GGUFs at declared 262,144, KV quant matrix and host KV tested; final 26B Q2_K_XL 1,533 prefill / ~127.8 tool decode): pending Google Assistant MTP (`gemma4-assistant` GGUF) drafter; Gemma 4 DFlash/DSpark drafters; vision mmproj tower (`gemma4v`, 16 heads × 72, patch 16, pooling, soft tokens); tool-call dialect `<|tool_call>call:NAME{...}<tool_call|>` response parsing; thinking channel; quantized KV + host KV combinations; long-context host-KV decode speed; TP expert/weight split; performance targets.
- **Gemma 4 E2B / E4B / 12B (`gemma4_unified`)**: per-layer input embeddings (`hidden_size_per_layer_input`, `embedding_length_per_layer_input`, per-layer token tables, per-layer projection/norm/scales), shared-KV layers (`num_kv_shared_layers`, `kv_shared_layer_index`), `Gemma4UnifiedForConditionalGeneration` config and audio/vision unified components; not supported by reference NInfer converter either (`tools/convert/gemma4.py` refuses per-layer embeddings/shared KV), so this is a separate expansion.
- **Flint** (real `E:\flint-q4_1.gguf` validated through declared 262,144): exact `flint` pre-tokenizer conformance on whitespace/punctuation edge cases; GLM-style `<tool_call>` parser, typed decisions, reasoning closing; KV dtype/paging/host-backed KV; DSpine/context lookup; multi-seq/serving/TP; real `Flint-UD-Q4_K_XL` artifact.
- **Hy4-Flash** (text added): real artifact validation (tokenizer metadata/dialect, real load/prefill/decode/score); quantized/paged KV codecs (host-backed BF16 exists); async overlapped host staging; Engram table residency modes (`disk`/`ram`/`ram-hot` separate table); prefix cache/context reuse; packed/grouped unpinned MLA projections and faster indexer selection; fixed-budget Latent MoE; serving/multi-seq/TP; real Engram token map hash checks.
- **Dense Qwen4**: everything in §3.1, including dense-MLP MTP block, no-PLE config validation, `qwen4_dense` synthetic checkpoints; no public weights.
- **Edge0**: everything in §3.1, including 8-group latent expert/encoder/decoder loading, per-layer column scaling, FP8 n-gram table, vision, MTP, and `.ninfer`/pack conversion or a GGUF artifact pipeline.
- **Dexter-1**: everything in §3.1, including action protocol server and bit-exact cached prefix state reuse.
- **DSpine / DMTP / Qwen4 DFlash2 / Gemma 4 drafters**: companion artifact loaders, inference kernels and acceptance gates not implemented in RDNA2 tree.

## 4. Pending platform / optimization work

### 4.1 Performance and architecture backlog

- **Runtime requantization switch (`-RQ`/`--requant`/`requant_bits`)**: opt-in lossy re-encode of pinned dense tensors into a smaller stored format at load time (codec matrix in `src/rdna2/ops/ggml_requant.h`: F32/F16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K decode, F16/Q8_0/Q4_0 encode; virtual-tensor resolution in `linear()`; enabled at the qwen4 dense pin sites). Measured on Qwen3.8-Flash-Next (2 repeats): prefill 122.8 -> 143.1 tok/s (+16.5%), decode 35.5 -> 37.2 tok/s (+4.9%, within run noise), ids identical. Full chunk (2048-token prompt, warm): baseline 269.8 -> 327.7 tok/s with -RQ 4 + MOE_K=6 (+21%). `-RQ 2` (Q2_0) is rejected until its encoder exists. **Expert-tensor requantization is now wired** (WeightCache `LayerConfig::tgt`): equal-byte conversions (Q4_K or IQ4_NL -> Q4_0, all 144 B per 256 values) are re-encoded in place during staging and the MoE kernels launch with the target type, so the slot layout is unchanged; measured on Qwen3.8 (64-token prompt, 32 decode, 2 repeats, 4 runs): prefill **121.2/122.2 vs 105.2/104.8 tok/s (+15.6-16.6%)**, decode 32.8-33.0 vs 33.5-33.6 (within noise), generated ids identical in all four runs. Byte-shrinking expert targets (Q2_K/Q3_K) are prepared but gated: the cache now separates stored bytes (`sbpe`, file reads) from the slot layout (`bpe`/`off`, kernel-visible) and stages the conversion through a read buffer, but nine runtime expert-slice sites (gguf_runtime.cpp:7265/7589/9309/10691/12146/16457/17079/21919/23155) still derive slices from the stored tensor sizes - they must all switch to `expert_slice_bytes()` first, or a partial conversion would over-read the slot. A first attempt that kept the stored slot layout (converted bytes at the slice start, padding after) failed at runtime with out-of-range route ids for every shrinking target (`-RQ 2/3/4`), even though the host codec probe measures the pairs as plausible (Q4_K->Q2_K rms_rel 0.157, Q4_K->Q3_K 0.19). Per-slice bisect: gate-only and up-only run clean (~114 tok/s), but gate+up together and down alone fail. A direct kernel oracle (`test_fused_gate_up_oracle`: fused gate/up+silu vs matmul_f32 + host silu on the same weights) then showed fused **Q2_K is exact at k=256 (max_abs=2.82e-07 PASS)** - so the fused Q2_K path itself is fine and the earlier inference was too broad - while the **Q6_K control differs (max_abs=0.00983)**, which needs its own investigation. Multi-block rows are not the cause either: at k=1024 (4 blocks) fused Q2_K is still exact (**1.23e-06 PASS**) while Q6_K differs more with k (**0.0392 FAIL** - a separate pre-existing fused-Q6_K discrepancy worth its own entry). The down oracle (`test_fused_down_oracle`) was hardened - semantics verified against the kernel source (`out[token_ids[t]*out_stride + row] += weights[t]*sum`), bounded block scales, magnitude-relative criterion - and it now **PASSES bitwise** (Q2_K max_abs=0, Q4_K control max_abs=0, distinct destination rows per token). The earlier "down-path divergence" (0.966 / 55.6) was a harness bug: duplicate token ids made the kernel's non-atomic `+=` race, last write wins - the fused down kernel itself is exact. The minimal-repro clue (2-token call returning exactly 0 with one token zeroed) is explained by the same race. The shrinking-requant runtime failure (`qwen4 route id out of range` with -RQ 2/3/4 masks) is a separate, still unexplained issue, so shrinking requant stays gated. Mask bisect (2026-12-23): `NO_FUSED_MOE=1` with mask 3 or 4 runs clean (75.5 / 74.9 tok/s prefill), suggesting the fused MoE path, but forcing the non-fused path for equal-byte conversion regressed `-RQ 4` (exit 1), so the bisect is contradictory and the fault is not yet localized. After restoring the equal-byte gate: BASE 105.6, `-RQ 4` 123.9 tok/s prefill (exit 0). Further isolation: with equal-byte conversion `NO_FUSED_MOE=1` runs clean (63.1 tok/s, ids match), so the non-fused path handles converted slices; but disabling grouped+fused *and* un-gating shrinking still fails for `-RQ 2/3/4` - the failure follows the shrinking conversion itself (plausibly a mixed stored type where even `-RQ 4` shrinks some slice), not just a fused-kernel guard. Reverted to the equal-byte gate and re-verified `-RQ 4` at 123.1 tok/s (exit 0). The mixed-type hypothesis is **confirmed**: the stored expert types are heterogeneous per layer (measured in the MOE_DEBUG dump: Q6_K=14, IQ4_NL=20, Q8_0=8, Q4_K and other IQ formats, differing layer by layer), so with `-RQ 4` only decodable equal-byte slices (Q4_K->Q4_0) actually convert - IQ4_NL has no decoder in `ggml_requant.h` and the Q6_K slices would shrink, which is exactly the un-gated path that fails. A full converted-slot-layout attempt (shrink_allowed for qwen4exp only, `expert_slice_bytes` at all 11 Qwen4 slice sites, host-tier fill converting stored->slot layout with a thread-local buffer, grouped/fused disabled only for shrunk layers) still fails at runtime for `-RQ 2/3/4`, so more stored-size assumptions remain unconverted somewhere in the expert path; it was reverted and the equal-byte feature re-verified (`-RQ 4` 123.5 tok/s, exit 0). One real missing consumer was found and fixed: `linear()` derived the kernel type and row width from the STORED tensor, so converted expert slots read through it were decoded with the wrong format; it now resolves the converted type and row width for expert tensors, and the non-fused path with converted experts produces **full id equality** with the baseline (earlier checks compared only a 36-char prefix). Equal-byte `-RQ 4` re-verified: **121.5 vs 104.8 tok/s prefill (+15.9%)**, ids equal. Shrinking conversions stay disabled until every consumer is found (under the un-gate, even `-RQ 4` fails because the mixed stored types shrink the Q6_K slices). Retried once more with the padding layout plus host-fill conversion (thread-local read buffer so prefetch workers are safe): still fails for `-RQ 2/3/4`, reverted. Four independent fixes have been tried - `linear()` type/width (kept, verified), converted slot layout, fused/grouped guards, host-fill conversion - and none localizes the remaining consumer; equal-byte `-RQ 4` re-verified at 123.8 tok/s. Minimal isolation: rows=1, k=256, tokens=1 is exact (`got=-0.134256 ref=-0.134256`), while tokens=2 diverges (`got=0.0286136 ref=-0.105643`) with plain Q2_K weights and no requantization involved - so this is a **pre-existing multi-token fused-down issue**, independent of the requant feature, and out of scope for this track. A further probe (token 1's activations zeroed) returns **exactly 0** for the 2-token call while token 0 alone is -0.134256, i.e. the NT-tiled path loses both contributions entirely - consistent with a bug in the `NT`-tiled reduction of `fused_down_scatter_kernel`, not in the per-token math. Shrinking requant stays gated; fixing that kernel is its own task. After re-gating, `-RQ 4` runs clean again: **123.7 prefill tok/s, exit 0, ids matching** (equal-byte Q4_K->Q4_0 conversion active). Codec oracle: `test_requant_codecs` in `test_gguf_formats` (K-quant decoders match the dot references, all pairs within measured RMS bounds).
- **Dense GGUF GEMM split-K for under-filled grids**: `matmul_f32` gained optional `splitk_scratch`/`splitk_floats`; when the tile grid (rows/64 x tokens/32) leaves most CUs idle, the tile4s GEMM launches a K-split z dimension and `matmul_splitk_reduce_kernel` sums the partials in fixed ascending order (deterministic and batch-invariant, unlike atomic float adds). Runtime scratch `gemm_split_ws` (8 MiB, accounted in the qwen4 workspace). Measured on Qwen3.8-Flash-Next (RX 6700 XT, 32-token prompt, 8 decode, median of 5): **prefill 80.6 -> 121.0 tok/s (1.50x)**, decode 36.2 -> 35.8 unchanged within noise (decode uses the decode kernels); the worst shape Q5_K 320x10240 went **3.0 -> 20.4 GB/s per launch (5.9x)**, Q8_0 640x2560 8.5 -> 31.8, F16 128x2560 2.5 -> 17.7, F32 320x2560 22.7 -> 107; shapes whose grid already fills the card are flat and F32 4x10240 gained nothing (x staging dominates at 4 rows). Greedy ids identical to the pre-split run. Oracle: `test_splitk_matmul` (split vs unsplit within 1e-3 for q8_0/q4_k/q5_k/q6_k, q8_0 against an independent double-precision host oracle 2.74e-05, one-float scratch guard bitwise). **Batch-invariance finding (2026-12-23, God Does Not Play Dice 2610.36623)**: `test_batch_invariance` now audits the dense matmul at narrow and wide token counts - `matmul_q4k` (nr=4) is BITWISE but `matmul_q4k_t64` (nr=64) DIFFERS by 3.66e-4. The cause is kernel selection, not split-K: at k=512 split-K never engages (`k >= 1024` gate, ggml_ops.hip:2759), but `launch_matmul_type` dispatches tokens==1 to dedicated decode kernels and wider batches to the tiled prefill kernels (ggml_ops.hip:2849+), whose reduction orders differ. This is the existing decode/prefill split documented, now measured: bitwise equality across batch sizes holds at nr=4 but not at nr=64 for q4_k. Making the reduction orders identical would constrain the optimized decode kernels; current choice is to keep both fast paths and document the 3.66e-4 variance. Also note `attn_kivi` audits DIFFERS at 0.373 (pre-existing, larger). Next: the same split for the full-chunk 64x128/8x128 tile kernels, which serve long prompts - **measured 2026-12-23 and rejected**: in the clean 2048-token prefill trace the under-filled tile64x128 launches (40-79 blocks) total only 246.7 ms of that kernel's 2195.5 ms (a 4-way split could save ~100-120 ms, ~2% of prefill; the scratch for 40+ blocks x 4 splits x 8192 floats would also exceed the 8 MiB workspace at the top of the range) and tile8_128's under-filled launches total 9.4 ms. The well-filled 64x128 launches (1948.8 ms) are not helped by split-K at all - their limit is the inner loop, not grid fill.
- **Next-layer expert prefetch and copy-stream overlap (ExpertFlow-style)**: `prefetch_vram_experts` already issues H2D on a dedicated prefetch stream with a per-layer event waited only in `acquire_expert_slice`, but the only call site is the decode-only predictor (`tokens == 1`). Measured 2026-12-23 on Qwen3.8-Flash-Next warm 2048-token prefill: (a) whole-layer next-layer prefetch gated on `resident_batch_limit(l+1) >= E` never fires - auto cache 4,727 MiB over 48 layers is ~98 MiB/layer against a ~1.3 GB layer, so a layer cannot be resident; 266.7/254.4 vs 257.2 tok/s off, no effect, reverted. (b) Half-arena active-expert prefetch (`pf = min(E, quota/2)` = 12 of 320 experts, hottest-first from the current layer's routing) measured 266.4/266.6 vs 269.4 tok/s off - no gain (only ~4% of a layer's bytes prefetchable), reverted; ids identical (`9419,11`). (c) `NINFER_RDNA2_COPY_STREAM=1` measured 276.7 vs 269.6 prefill (+2.6%, within noise) but 26.2 vs 34.7 decode (event overhead on small copies) - not adopted. Conclusion: prefetch *depth* is not the limiter at these arena sizes; overlap must come from expert-granular double buffering (2 slots, not an arena) or from removing the per-layer route sync, not from next-layer arena prefetch. (d) Active-expert measurement (`MOE_DEBUG`, 1024-token chunk, 96 layer lines): a layer activates only **54-229 experts (median 147 of 320)** - routing is skewed, so expert traffic is already proportional to the active set, not to E. (e) Early prefetch-plan publication (publish `l+1`'s host-read plan at the end of `l`'s MoE, predicted by `l`'s hottest active set and corrected on demand; kill switch `NINFER_RDNA2_NO_EARLY_PREFETCH`): measured **265.5/266.2 vs 261.9 tok/s** - +1.5%, at the noise edge but both ON runs beat OFF, ids identical (`9419,11`); kept ON as default. (f) Long-run counters (Qwen3.8, 256-token prompt + 256-token decode, 8K ctx, `NINFER_BENCH_REPORT=1`): VRAM expert cache 367,799 hits / 16,414 uploads (95.7%), host tier 9,754 hits / 6,660 misses (59.4% - the short run's 13.6% was mostly cold start), 39.2 GB uploaded, but **route syncs 12,240 costing 8,931 ms plus 1,432 ms dispatch in a 20.1 s run (44-51%)** - one sync per layer per token at ~0.73 ms each. This is now the single largest measured cost in the engine; the fix is pipelining/removing the per-layer route readback (device-side grouping where the routed set fits the arena, or one-layer-deep host pipelining), not more prefetch. (g) Routing-stability prefetch (publish `l+1`'s host-read plan from token n's routes right after `l`'s plan is consumed, `NINFER_RDNA2_NO_EARLY_PREFETCH` kill switch): measured decode **19.2 vs 24.5 tok/s** with prefetch launches exploding **6,660 -> 77,715** (only 3,183 consumed) - the per-layer publication churns superseded generations and re-queues the same experts; reverted. This is the fourth prefetch-policy variant to fail measurement, consistent with Bevy's finding that once a cache exists, scheduling beats prediction. (i) Prefetch worker count (4 vs 8 vs 12 threads, the only parallel read path): measured neutral - cold order 27.50/28.73/28.84 tok/s looked monotone, but the warm repeat in reverse order gave 32.75/32.93/32.95 tok/s (0.6% spread), so the knob was removed again. (h) Shared-expert-ahead decoupling (run the routing-independent shared expert between the route readback issue and its consumption, so the GPU is busy during the host wait): measured 264.5 vs 265.0 tok/s on 2048-token prefill, ids identical (`9419,11`) - no gain, because the queue was already busy during the wait; reverted. (i) Copy-scoped event wait instead of full stream sync at the route readback: measured identical (EVENT 32.99/32.99 vs STREAMSYNC 32.95/32.94 tok/s, route_sync_ms 13.08-13.10 s in all four runs), reverted - the event is recorded after all prior work, so it waits exactly as long. Together (a)-(i) establish that the route-sync wait is not hideable with in-layer work. (j) Hot-route coverage measured (`route_coverage` report field): only **89.09%** of routed (layer, expert) pairs fall inside the pinned protected set (437,064/490,560), so a pinned-hot-set device path with late-miss correction would have to correct ~11% of routes per token - more expensive than the readback it removes - and the pin budget is VRAM-bound (the card is already full). Device-side routing for Qwen3.8 is therefore blocked by measured coverage, not only by design. The DECODE-ONLY split is decisive: `route_coverage_dec` = **228,784/490,560 = 46.64%** on a 64-prompt/512-decode run, so a delayed-miss device path would have to correct more than half of all routes - non-viable regardless of rollback machinery. (The VRAM cache hit rate of 95.7% coexists because the cache holds far more than the pinned protected subset.) Only restructuring the layer dependency remains.
- **Full-text paper deep dive (6 themes, 2026-12-23)**: reports in `%TEMP%\paper_deep\*.md` (self-contained subagents read every paper in full, not abstracts). Verdicts: (1) *linear attention / GDN*: tree verification is **not** blocked - Twig solves every node exactly from one pre-tree state via `O = D_P Q S_pre + C (I+G)^{-1} D_beta (V - D_P K S_pre)` with ancestor-masked, depth-bounded nilpotent `G` (finite Neumann series of on-chip matmuls, no per-branch state, no rollback), and the accepted path commits with one matmul replacing the `q4_conv_snap`/`q4_rec_snap` replay in `qwen4_restore_verified_state`; **implemented as `q4_gdn_tree_verify_f32`** (`src/rdna2/ops/qwen4_ops.hip`, launch wrapper `gdn_tree_verify_f32`, declared in `qwen4_kernels.h`) reusing the serial kernel's 512-thread state layout, and oracle-verified against the serial GDN kernel on a chain tree: `gdn_tree_verify chain max_abs=1.25e-06 state_diff=0 PASS` - the pre-tree state is provably untouched. **Runtime verify-loop wiring done** (`qwen4_forward_chunk` GDN block uses the tree kernel when `q4_record_state` and 2 <= T <= 8, kill switch `NINFER_RDNA2_NO_TWIG_VERIFY`; the existing `qwen4_restore_verified_state` replay remains the commit), and **decode A/B on Qwen3.8 measured** (64-token prompt / 128 decode, lookup 4, warm): TWIG **52.75/53.45** vs SERIAL **48.03** tok/s (+10-11%), ids identical in all three runs. The first wiring attempt exposed a real numerical hazard on live data (P_i/P_j underflow -> NaN routes); path ratios are now computed in log space (`exp(logP_i - logP_j)`). The accepted-path commit kernel `q4_gdn_tree_commit_f32` is implemented and oracle-verified (commit max_abs=1.01e-06 against the serial kernel's state after the same tokens; the per-node contribution carries `P_A/P_t` - the first version missed that factor and measured max_abs=1.53, caught by the oracle); the commit is wired into `qwen4_restore_verified_state` (per-layer factor buffers, accepted-node list, rec snapshot skipped when the tree ran; full-acceptance rounds also commit because the tree never advanced the state), and the decode A/B measured **TWIG 48.31/48.41/48.3/47.6 vs SERIAL 49.77/49.62/49.7/48.0 tok/s** - parity, ~2.5% behind, ids identical. The earlier +10-11% Twig reading was measured before full-acceptance rounds were committed and is superseded (it skipped the restore work on fully accepted rounds). Twig verify is therefore opt-in (`NINFER_RDNA2_TWIG_VERIFY=1`), the serial replay stays the default, and the tree pays off only once branching drafts raise accepted tokens per pass. Branching drafts needed one more piece: the **QSA sparse-attention layers (12 of 48) had no ancestor mask**. That is now implemented as `qsa_sparse_attention_bf16_tree_f32` (`qwen4_ops.hip`, flat BF16 path; positions inside the verify batch are visible only to descendants, prefix positions always visible) and chain-verified: a chain parent array reproduces the causal kernel **BITWISE** (`qsa_tree chain vs causal max_abs=0`). The parent plumbing is now routed end to end (chain parent array through GDN tree verify + QSA tree attention in the verify forward, `q4_verify_parent`): measured generated ids **identical to the serial path** (47.6 vs 49.5 tok/s with `TWIG_VERIFY=1`). The branching drafter is implemented (`NINFER_RDNA2_LOOKUP_TREE=1`: root + up to two depth-1 followers + one grandchild under each, parent array fed to both tree kernels, path-based acceptance and accepted-path commit via `q4_twig_path`) and is exact - generated ids identical to the chain - but measured **slower: 36.9 vs 49.4 tok/s** (Twig chain 47.6) on the copy-heavy workload, because the chain accepts ~4 tokens in a row while a 2-deep tree caps at depth 2. Tree upside is limited to uncertain continuations, matching the speculative reader's low-double-digit ceiling; SpecLA buffers the same token factors `q4_hist_qkvz`/`q4_hist_ba` already hold; chunkwise (WY/UT) GDN prefill is a real parallel win but `gdn_recurrent_norm` measured only **5.6% of 2048-token prefill** (772.6 ms of 13,834 ms device); the WY/UT algebra was validated on the host for a ZERO initial state - a CPU reference (`test_gdn_chunk_reference`) reproduces the token-serial gated delta rule to **1.11e-16** - but that oracle is incomplete: with a nonzero initial state (the real case) the state term does not match (standalone sweep: 0.05-0.14 across trials, and a transition residual `K^T Z != I - M/Gamma_C` of 0.11-0.35). The GPU `gdn_chunk_prefill_kernel` is written and runs but fails its oracle (`out max_abs=3.14 state max_abs=1.48`). The S0=0 identity only constrains T and U, not W; the S0-side formula needs a proper derivation before the kernel can be fixed. A numeric sweep of six candidate Z scalings (1, dec_t, 1/dec_t, Gamma_t, 1/Gamma_t, Gamma_C/Gamma_t) closes none of them, so the mismatch is in T or in the serial-transition reference itself, not a simple Gamma convention. **Resolved**: the transition WY uses the UNDECAYED A while the delta correction uses the Gamma-scaled A (two T solves), and `P_t = u_t/Gamma_t - w_t S0`; the host sweep validates state AND output at ~1e-16 with a nonzero S0. The GPU `gdn_chunk_prefill_kernel` was rebuilt from this formula and **passes its oracle against gdn_recurrent_norm_f32** (`out max_abs=1.79e-06 state max_abs=1.07e-06 PASS`, 20 rows = one 16-chunk + tail; two kernel bugs found on the way: the padded-LDS Q index and the pair loops missing pairs when count > 128). The real-model failure was localized with an in-runtime diagnostic (`NINFER_RDNA2_CHUNK_DIAG`, runs the chunk kernel from the same pre-state into scratch buffers and prints per-layer `q4_gated` max_abs): several layers differed by 0.02-0.28 while others matched at ~1e-7 - the signature of `Gamma_t` UNDERFLOW, where `U_t/Gamma_t` explodes for strong-decay layers and `Gamma_C x huge` cancels badly. The underflow-safe formulation (keep `U` and `W S0` separate and apply all Gamma ratios as `exp(lG_i - lG_j)`) makes every layer match at ~1e-6 (layer 0: 0.163 -> 3.58e-07; layer 6: 0.283 -> 4.77e-07). The chunk branch now runs in the real model (`NINFER_RDNA2_CHUNK_GDN=1`) with **identical generated ids**, but measures **240.4 vs 264.3/264.6 tok/s prefill (-9%)**, so it stays opt-in and the serial kernel remains the measured default. The chunk-size optimization was measured: C=8 (LDS ~26 KB, two blocks per CU, 8x cheaper T solve) gives **243.6/244.0 vs serial 265.1/265.2 tok/s**, no better than C=16 (240.4) with identical ids - the chunk form stays ~8% slower at both sizes. Tracing one 2048-token prefill attributes the whole deficit to the GDN op itself (serial 372.3 ms vs chunk 1,037.3 ms device; every other op identical to the tenth of a ms). Two targeted optimizations followed: the output phase now computes all rows with two barriers per chunk instead of two per row, and it is spread over all 512 threads instead of 128 - measured 245.05/245.21 vs serial 265.46/265.15 tok/s (-7.6%, from -8.2%), ids identical. The remainder is intrinsic to the mapping (pair loops use 144 of 512 threads, the T solve is serial) and GDN is 5.3% of prefill, so further tuning has diminishing returns. (2) *speculative*: Twig/SpecLA tree is the cheapest first step, Cacheback chain and STAND n-grams raise acceptance without trained heads, SSSD width tuning was implemented and measured neutral (47.4 vs 48.5 tok/s, spec counters identical - 50 batches / 250 verified / 240 accepted, because ~96% acceptance keeps the width at its cap) and reverted; a static width SWEEP (Qwen3.8, 64-token prompt, 128 decode, warm) is monotone to the cap: plain 34.0, n=4 46.5, n=5 50.6, n=6 54.0, **n=7 57.8 tok/s (+70% over plain, generated ids identical to plain at every width at that horizon)**, which supersedes the earlier n=2/4-only reading. At a 512-token horizon n=7 measures 28.7 vs 23.5 plain (+22%, acceptance falls with context) and the generated ids eventually DIVERGE from plain - speculation is lossless by algorithm, but the verify batch runs the prefill-style kernels whose reduction order differs from single-token decode (the measured batch variance), so an argmax eventually flips; lookup n=4 warm measured 41.2-48.5 tok/s across runs (240/250 accepted) vs ~36-38 plain; Cacheback-style follower vote measured neutral (49.07 vs 49.65 tok/s, identical ids and spec counters - the newest match is already optimal on this workload) and reverted. Per-position acceptance counters now print under `NINFER_RDNA2_SPEC_POS_LOG`: on the copy-heavy prompt r0-r3 measured 25/25 each (100% at every depth - why width tuning cannot engage there); the counters exist to show the decay curve on free-form text. Realistic ceiling here is low-double-digit %, not the papers' 2-6x; Medusa/EAGLE-3 need heads that do not exist for Qwen3.8. (3) *quantization*: no paper gives a lossless byte reduction on stored GGUF weights; implement-now lossless compute items are MARLIN staging and LUT-GEMM bank-conflict/occupancy A/B - MARLIN register-level software pipelining of the block-256 tile4s staging loop was implemented and measured **263.3 vs 262.8 tok/s** on 2048-token Qwen3.8 prefill (ids identical `9419,11`), within noise and reverted: the staging loop is not the limiter at this tile; T-MAC's exact LUT for the AVX2 host tier (scoped and deferred: measured baseline `q4_k avx2` = **7.09 GMAC/s** single-thread against a 128 GMAC/s FMA peak and ~53 GMAC/s bandwidth bound, so headroom exists, but the exact LUT needs tables built per activation and shared across rows with 2-16 KB per k-block, and the CPU share it serves is measured neutral (37.33/36.31/37.28 tok/s at share 0/50/100) - not ported now, baseline and harness kept for a future attempt); rotations/calibration schemes are artifact-side or lossy. (4) *MoE streaming*: PreScope async I/O decoupling first, ExpertFlow cross-layer predictor second, FlashMoE host replacement third; new mechanisms worth trying: routing-stability prefetch and SlackTier per-layer deadline scheduling. (5) *GEMM/systems*: Stream-K does not beat the measured split-K rejection (ceiling is the same under-filled tail); no scheduling paper fixes the idle chain (all assume an async engine); split-K is deterministic but not proven batch-invariant (`NUM_SPLITS` varies with token count, ggml_ops.hip:2761-2766) - the existing nr=4 matmul_q4k audit is BITWISE, extend to token counts where the split count differs; note `attn_kivi` already audits DIFFERS (max_abs 0.373). (6) *KV/attention*: FlashDecoding++ fixed-phi asynchronized partial softmax was assessed against the actual split-KV kernel (`attention_gqa_rot_split_kernel` ggml_ops.hip:6124) and **not adopted**: the exact fallback form only removes the `scaled > m` compare and the rare rescale (~1 op of ~34 per KV row, since the cheap `expf(scaled-m)` path already exists), while the paper's real win - the asynchronized finalize merge with one shared phi - needs a calibrated per-head phi from offline statistics; an underestimate overflows `exp` and an overestimate underflows all weights to zero (`l = 0`), neither detectable at runtime, so it cannot be exact without calibration data, which the exactness contract rejects. Split-KV decode itself already exists and measured +42.8% Gemma4 31K, +64% Inkling2 8K; FlagRot adaptive per-piece selection is the best effort/value on paper (codec in-tree: `nvfp4_store_flagrot_qw`, `flagrot-qw` mode - 4-bit KV KL down 44-67% at identical bytes), but the quality gate measured on Qwen3.8 (64-token prompt, 256 decode, first divergence from the BF16 ids) shows **no advantage**: bf16 reference, rot4 diverges at token 220 (32.9 tok/s), flagrot at 220 (30.8), flagrot-qw at 220 (30.8) - identical divergence point, and ROT4 is the fastest. At 32 tokens every mode (even 4-bit) still matched BF16 exactly, so the gate needed the longer run. Measured-best 4-bit KV stays ROT4; adaptive FlagRot remains available but unproven; KIVI/KVQuant/RotateKV/PolarQuant trade decode ALU for KV bytes and RDNA2 already pays more ALU than it saves (KIVI 3.4x slower decode on QSA, 1.37x paged vs ROT4), the 2-bit frontier needs calibration + new packed codecs (sequential); SageAttention/QServe need tensor cores gfx1031 lacks (only their mean-smoothing lessons transfer); PagedAttention/RadixAttention map to the existing paged pools and the 4-entry exact prefix cache (radix sharing is the serving-side extension); FlashAttention/2 are already embodied in the LDS-tiled prefill and split-KV decode kernels (verified in the grouped QSA kernel Qwen3.8 uses: online max with per-position rescale and a single final reciprocal, qwen4_ops.hip:4179-4224, one warp per query row so KV-side warp partitioning is the right split; logsumexp-only storage is a backward-pass optimization and this engine is inference-only); InfiniGen/MFlashKV/LooM are not applicable (lossy selection, RDMA/SSD-pool dependence, training-dependent sharing - LooM measured +0.126..+0.679 NLL here vs ROT4's +0.032). No QSA paper exists - QSA is the engine's own sparse indexer.
- **Packed-math profile** (Qwen3.8, 2048-token prefill, dot4+i8, traced): device total **4,778 ms** (from 13,834 plain) - `linear.ggml` 1,949.5 ms (40.8%), `moe_gate_up_silu` 1,428.5 (29.9%), `qsa_attention` 437.7 (9.2%), `gdn_recurrent_norm` 385.2 (8.1%), `moe_down_scatter` 366.0 (7.7%). Packed math cut MoE down 1,050->366 and dense 5,687->1,950, but **QSA attention and GDN recurrent are unchanged FP32** and are now 17.3% together, alongside the ~1 s of non-device idle. Assessment of the two packed-math targets: GDN's state is a running least-squares memory where i8 would be lossy in a way the delta rule does not tolerate (and the exact parallel alternative, the chunk kernel, measured 2.8x slower, so the current mapping is efficient); QSA's i8 QK dot only makes sense with int8 KV (already supported) and would mean rewriting `qsa_sparse_attention_int8_f32`, which today dequantizes per element, into a `v_dot4` kernel with sparse block selection - a large new kernel with no oracle yet. Both are therefore recorded as unprofitable-now rather than implemented.
- **Packed-i8 and requant stacking A/B** (Qwen3.8, 2048-token prefill, warm, base 264.3 tok/s): dot4 + forced MoE i8 **355.3 (+34.4%)**, `-RQ 4` 267.4 (+1.2%), dot4+i8 with `-RQ 4` 327.3 (+23.8%) - the levers do **not** stack, dot4+i8 is the best measured prefill configuration, and generated ids matched the base run in all four (including the A8 path). Both stay opt-in because A8 activations and requantization are lossy in general.
- **Eliminate per-layer MoE routing readback stalls**: Inkling2's MoE now runs device-side end to end (`moe_group_routes_f32`/`moe_build_device_jobs_f32` + grouped gate/up/down/reduce; no route D2H on the device path; warm prefill 226.8 tok/s, decode 32.9 tok/s, ids match the host path), with the host loop kept as fallback when a layer's experts are not fully VRAM-resident. Qwen/Qwen3.5/DeepSeek/K2/Laguna/DeepSeek4 paths still copy route ids/weights D2H and synchronize each layer (or equivalent); the same device route/job pattern is the next port. This is the largest structural decode gap on Qwen3.8-Flash-Next (measured ~8.8 ms/step idle). Full-chunk prefill evidence 2026-12-23 (2048-token prompt, clean single-run trace): device span 9.97 s = 5.61 s kernels + **4.36 s idle**, and **99.4% of the idle (4.33 s) sits immediately before `qwen4.moe_gate_up_silu` kernels** (647 launches, max gap 63.3 ms); `qsa_attention` has ~0 gap. Host submit cost is only 331 ms total, so it is not launch overhead - it is the per-layer `stream.synchronize()` after the route D2H (gguf_runtime.cpp:16562-16566) plus the just-in-time expert loads that follow it on the main stream. Isolation runs: `--host-mib 24000` idle 4.24 s (no change), `NINFER_RDNA2_COPY_STREAM=1` idle 3.76 s but kernel time rose enough that the total span got worse; neither knob fixes it. The fix is the Inkling2 device-side route/job pattern, or prefetching the next layer's expert set on the copy stream while the current layer computes (all experts are active in prefill, so the routing need not be known in advance).
- **CPU expert compute share on AVX2** (Fiddler/KTransformers/Basalt/Veltra ideas): AVX2 host Q4_K/Q5_K/Q6_K dots and a routed SwiGLU kernel exist in `src/rdna2/ops/ggml_host.h` (oracle-verified, 5.5x over scalar) and the Qwen3.5 MoE path has an opt-in share (`NINFER_RDNA2_CPU_SHARE`, ids identical to GPU-only). Measured on the RX 6700 XT + Zen 3 with MXFP4 experts: 1.03 vs 20.43 tok/s at share 50 (2 GiB VRAM cache) - the PCIe copy it replaces is far cheaper than scalar host dots, so it stays opt-in. Re-measured 2026-12-23 on Qwen3.5-35B-A3B (Q4_K experts, default caches): share 0/50/100 = 37.33/36.31/37.28 tok/s, ids identical - neutral at best, since the GPU is bandwidth-bound and 10 CPU threads add at most ~30 GMAC/s to a ~140 GMAC/s pipeline. Needed to use idle CPU bandwidth alongside GPU/PCIe for host/disk expert misses on machines with a stronger CPU relative to the bus.
- **Disk/IO path**: use Windows overlapped I/O with IOCP/queue-depth>1, aligned direct/cached read policy, and buffer reuse instead of one `CreateEvent`/blocking `ReadFile` per extent in `MappedFile::read_at`; evaluate large-page pinning and slab sizing; preserve WDDM-safe fences. DirectStorage 1.3.0 and 1.4.0-preview1 (latest, `dstorage/ds14`) evaluated with `probe_ds` (SATA SSD model shard): its I/O bypasses the OS page cache, so it stays at raw-disk speed (0.29 GB/s vs 14.4 GB/s cached for the same extents), and even with `ForceFileBuffering` it reaches 7.7 vs 13.9 GB/s for plain cached reads - rejected. Queue depth still matters on cold reads (4 overlapped threads 18.5 vs 8.95 GB/s in `probe_io`), so overlapped/IOCP reads that keep OS-cache buffering are the remaining lever. **Measured 2026-12-23 and closed**: `MappedFile::read_at` already uses OVERLAPPED reads with a per-op event on a shared handle, and `probe_io` on the Qwen3.8 artifact measures `overlapped_shared_cold` **1.63 / 18.36 / 23.49 GB/s** at 1/2/4 concurrent readers (vs `sync_single_handle_warm` 13.97/12.50/11.53), so the queue-depth win is already realized by the 4 prefetch workers - and raising that count measured neutral on the model (32.75/32.93/32.95 tok/s at 4/8/12). A full IOCP restructure would only remove the per-op `CreateEvent` (microseconds against multi-MB reads) and cannot beat the measured thread scaling; removing the events outright would be unsafe with concurrent ops on one handle.
- **Lossy opt-in MoE top-k reduction** (Veltra `--moe-k`): implemented as
  `NINFER_RDNA2_MOE_K` for Qwen4exp, Qwen35-MoE, Qwen3-MoE, Laguna, K2,
  DeepSeek2, DeepSeek4, DeepSeek4.1, Inkling2, Gemma4, Flint and Hy4-Flash
  (min(top-k, env), renormalized weights, default off/lossless; Qwen4-35B
  measured 52.86 -> 54.95 -> 56.52 tool tok/s at off/k=6/k=4 with output
  divergence at token 7/5). Qwen3.8-Flash-Next (32-token prompt, 2 repeats):
  decode 38.2 -> 41.7 -> 42.8 tok/s and prefill 115.9 -> 150.2 -> 161.2 at
  off/k=6/k=4, ids identical at k=6 and divergent at k=4. Combined with
  `-RQ 4`: prefill 175.0 tok/s (+51% over native; each knob alone 143.1/150.2)
  while decode 39.6 stays within run noise of the individual results. Remaining:
  perplexity/quality gates and top-k routing-bias interactions.
- **Screened output head** (Veltra `--screen-head`): 2-bit/4-bit candidate screen + exact int8/F32 re-rank not implemented.
- **Speculative drafting improvements**: adaptive draft depth/confidence gating; tree verification (`SpecLA`/`Twig`/`Goose`); smaller/faster standalone drafters (DSpine, EAGLE-3, DSpark full stages); current Qwen4 MTP/DFlash2/DS4 preview MTP often neutral/slower; Ornith DFlash2 slower on short prompts; default remains off. Qwen3.8-Flash-Next measured 2026-12-23: lookup drafting 2/4 tokens = 37.1/41.2 tok/s vs ~38 plain (lossless, ids identical - no multiplier on this prompt), MTP 2/3 = 38.33/38.43 (neutral); the draft cost per token is what has to fall before speculation pays.
- **Hybrid model prefix cache** (Qwen3.5/Qwen3.6/Qwen3.8/Qwen4/Inkling2/Flint/DeepSeek): snapshots of GDN conv/recurrent state + KV ring for repeated prompts/sessions (Veltra reports 10x prefill reduction on similar workloads). **Gemma4, Qwen3.5 and Inkling2 done, opt-in** (`NINFER_RDNA2_PREFIX_CACHE=1`): multi-entry (4, LRU) exact prompt prefix cache over the per-layer KV or conv/recurrent state buffers plus the next token; an entry is only restored when its full token prefix matches (`prefix_lookup`), since a snapshot is valid only at exactly its captured length. Full-hit warm prefill on the 613-737-token prompt: Gemma4 **0.965 s -> 0.0239 s (40x)**, Qwen3.5-35B-A3B **1.133 s -> 0.0174 s (65x)**, Inkling2 **3.252 s -> 0.0279 s (~117x)**, Qwen4-35B-A3B **9.192 s -> 0.0137 s (~671x; cold run vs warm run in one process, weight-warming not separated)**, ids identical to cold runs. Partial-prefix regression (`NINFER_RDNA2_PREFIX_TEST=1` in `test_smoke`, raw prompt, hit asserted): Qwen3.5 **1.081 s -> 0.0498 s (21.7x)** and Inkling2 **0.4155 s -> 0.0908 s (4.6x)**, ids identical. An earlier version restored at the token LCP instead of the entry length and produced wrong ids on Qwen3.5 (`4639 11316 369 264` vs `4639 43117 279 11088`); fixed. Remaining: other state families, and a radix tree over shared prefixes.
- **KV paged/quantized coverage**: add paged INT8, NVFP4, FlagRot/FlagRot-QW, QJL, SAW, KVLinC (`tpp` layouts, page store/load kernels, estimators, tests); add KV codecs for Gemma4/Flint/Hy4/Edge0/Dexter as their families land (Hy4 host-backed BF16 sparse KV now exists).
- **Prefill chunk caps raised across families** (`chunk_capacity` clamps in `init_*`; output ids verified identical at each chunk size on the `Hello`/8-token prompt): Qwen3.5-35B **283.9 -> 500.9 -> 589.0 tok/s** (614-token prompt, warm, chunk 64/512/1024), K2-Horizon **111.5 -> 219.0 -> 264.1**, Flint **132.1 -> 221.8 -> 250.0**; Laguna, DeepSeek-V4-Flash, DeepSeek-V4.1-Flash and synthetic Hy4 verified at chunk 512 (ids match chunk 64) and stay at 512; Gemma 4 already 1024. Inkling2 detail below.
- **Inkling2 prefill chunk cap raised 64 -> 1024** (`chunk_capacity` clamp in `init_inkling2`; `arch_chunk_cap` estimate kept separate): same 737-token prompt, warm prefill **102.0 -> 162.9 -> 175.0 -> 194.4 tok/s** at effective chunk 64/256/512/1024 on RX 6700 XT, output ids identical at chunk 64 vs 1024 (`Hello`/8: `200001 200008 371 150409 150239 150330 196980 32269`), 262K context loads and runs (`kv_bytes=8,882,487,296`). RDNA2 reasoning: on a 12 GB card the MoE is weight-streaming bound, so larger chunks amortize each expert's weight read over more rows (4 rows/expert at chunk 64 vs 32 at 512). Still behind llama.cpp ROCm (865 tok/s pp512) because the Inkling2 MoE stays a host-driven per-expert loop with a route D2H sync per visit (traced 100-token prefill: device busy only 14% of wall, 97% of device time in two per-expert matmul kernels); next step is device-side grouped MoE.
- **Inkling2 MoE moved to the device grouped path** (`moe_group_routes_f32`/`moe_build_device_jobs_f32` + grouped gate/up/down/reduce through `run_grouped_moe_device`, all 128 experts preloaded per layer, host loop kept as fallback): warm prefill **194.4 -> 226.8 tok/s**, decode **18.7 -> 32.9 tok/s** on the same card, output ids identical to the host path (`Hello`/32 ids match). Required new grouped kernels for the artifact's block-64 expert types: Q2_0 (`IsBlock64`) and NVFP4 (`decode_nvfp4_value`), both oracle-verified against host FP64 dot products over the exactly dequantized stored weights (`grouped_moe_q2_0 gate 6.7e-08 down 1.6e-08`, `grouped_moe_nvfp4 gate 7.3e-4 down 1.6e-2`, full `test_gguf_formats` 280 PASS / 0 FAIL). Per-visit device MoE is still ~1.4 TFLOP/s effective; the remaining gap to llama.cpp is GEMM efficiency, not launches. NT sweep on the block-64 down path (same 737-token prompt): NT=8 baseline Q2_0 60.3 / NVFP4 74.4 ms per visit; **NT=16 accepted** (NVFP4 69.8 ms, warm prefill 226.8 -> 239.6 tok/s); **NT=32 rejected** (warm prefill 203.2 tok/s, Q2_0 72.2 / NVFP4 79.3 ms); **shared-scale decode rejected** (Q2_0 62.9 ms scalar / 74.5 ms float2 vs 60.7 baseline); **4-block register blocking rejected** (Q2_0 64.0 -> 74.9 ms); **decode GEMV down rejected** (8 rows/warp, ids match, decode 28.3 vs 32.7 tok/s). **int8/dot4 down re-evaluated and not implemented**: the i8 grouped path supports only 8 types (`ggml_i8_type_supported`); Q2_0 could be added exactly (uniform 2-bit codes) but NVFP4 cannot (non-linear E2M1 codebook, int8 dot would be approximate), so it would cover at most the Q2_0 layers, and DOT4 is already a measured non-win here (Inkling ~no change, K2 219 -> 133.8 tok/s). On Qwen3.8-Flash-Next at full chunk (2048-token prompt, warm, 2 repeats) DOT4=1 + FORCE_MOE_I8=1 is the opposite: prefill 269.8 -> 365.4 tok/s (+35%), ids identical on the measured decode; the i8 activation path is approximate, so it stays opt-in pending longer-generation id checks. -RQ 4 + MOE_K=6 on the same workload: 327.7 tok/s (+21%; the short-prompt gain was +51%, so the knobs lose relative value as context grows). Seven grouped-down variants measured against one accepted (NT=16): the kernel needs a ground-up MMQ-style implementation, not another micro-variant. Per-visit `MOE_DEBUG` times drift ~5% between sessions; only NT=16 reproduced a gain across runs. Hardware ceiling check: at ~13.1 TF FP32 peak, llama.cpp's 865 tok/s already implies ~5-6 TF, so 4x prefill (>21 TF) is above peak and unreachable for this model on this card; 2x decode (126 tok/s) remains plausible.
- **Inkling2 host grouped fallback** (`run_grouped_moe_layer` with the situ activation) for layers that are not fully VRAM-resident: batches only the active experts, pins each batch and streams the rest. At 262K context (`kv_bytes=8,966,373,376`): warm prefill **118.2 -> 161.6 tok/s (1.37x)**, same output id. At 1K with the device path forced off: **167.1 -> 204.3 tok/s**, ids identical to the device path. The device grouped path remains first choice when a layer fits.
- **Kernel/runtime optimization** (measured 2026-12-22 on Gemma 4 26B Q2_K_XL: final 1,533 tok/s warm prefill, ~127.8 tool / ~113.6 steps decode, 8-run range 127.2-128.2; traced 8.066 ms/step device, 635 kernels/step): dense Q5_K tile 64x128 added (Q6_K/Q8_0 still 64x64; their 64x128 variant measured slower), grouped MoE i8 tiled kernels exist for IQ2_XS/IQ3_XXS gate/up and IQ4_NL down (IQ3_XXS fast path now used), fused GEMM+GeGLU decode/grouped MoE paths, fused A/B/C (`gemma4_post_norms_f32` next-norm precompute, `rmsnorm_add_then_norm_f32`, `rmsnorm_quantize_i8_f32`), `gemma4_qkv_norm_rope_f32`, fixed-width RMSNorm/head-norm/attention/route-topk kernels, IQ2_XS precomputed mask table, RPW=2 grouped gate/up, shape-specific multirow decode dispatch, and K-quant x-staging removal (E1). Remaining bottlenecks: instruction-issue / LDS-latency limited dot4 inner loops and decode MoE gate/up bandwidth (~240-272 vs 379 GB/s raw; MoE gate/up 1.028 ms/step, down 0.893 ms; dense Q5/Q6 3.872 ms; dense gate/up 0.770 ms), attention ~28 ms prefill, 635 kernels/step decode launch gaps (~0.6-0.9 us/kernel plus amortized chain sync) and ~0.93 ms/step non-matmul decode; 512-thread row-half MoE tiles, launch_bounds/register-cap variants, multirow global/RW3-4/2-3 row-per-warp, NWARPS 4/16/32, RPW 3/4 and dense RPW2 variants were slower and reverted; Hy4-Flash async/overlapped host KV staging + batched unpinned MLA + faster indexer selection + fused Engram still pending (pinned batched absorption/V and pooled-row reuse implemented); graph replay/WDDM event reduction; quantize fusion into producers (30+30 quantize launches/step); zero per-chunk allocations; batch-invariance audit.
- **Host RAM dense support for >VRAM dense models** (e.g., Gemma 4 31B ~17.8 GB on 12 GB card): current dense fallback streams tiles through a small VRAM ring from `MappedFile`/OS cache; a host-resident dense tier or pinned subset would be needed to keep throughput practical.
- **Vision/media pipelines** for all families with vision components; prefix media cache; video; audio (Gemma 4 E-series unified).
- **Measurement/verification**: real-artifact Gemma 4 (26B Q2_K_XL/Q4_0, 31B Q4_0) and Flint load/benchmark/long-context tests completed (26B/31B at declared 262,144 host KV; Q2_K_XL up to 1,048,576 override; Flint through 262,144); benchmark-6700xt.m/diagnose-6700xt.m updated with measured numbers and rejected experiments; preserve PTQ1 gate `-6.73554707 -12.9865961`, `next_after_three=0`.

### 4.2 Product surfaces missing from RDNA2 tree

- `.ninfer` v3/v4 package reader and all `.ninfer`-only artifacts (official NInfer Qwen3.6/3.8/27B, Edge0 packs, Dexter packs, GLM-5.3-Flash, official Qwen4-35B-A3B, etc.). Only direct GGUF files load today.
- OpenAI/Anthropic-compatible HTTP serving, WebSocket Dexter protocol, streaming, tools/structured-output parsers, reasoning-channel handling, request scheduler/multi-sequence continuous batching, prefix/context cache.
- Tensor parallelism, expert parallelism across GPUs, pipeline stages, distributed multi-GPU/RDMA.
- CPU expert share and host-cache budget tuning beyond the measured 16/30/40 GiB tests; explicit `--expert-residency host|disk` policy surface (current RDNA2 runtime uses automatic VRAM/RAM/disk tiers with environment knobs).
- Loop adapters (`--loop-adapter` overlays for Qwen3.8/Qwen4/DeepSeek-V4.1) and their LoopCD-Hidden math.

## 5. Next implementation order

1. Remaining real-artifact verification: Hy4-Flash (weights + Engram table) on RX 6700 XT (Gemma 4 26B Q2_K_XL/Q4_0, 31B Q4_0 and Flint q4_1_real artifacts are now validated through declared context with outputs/NLL-compatible parity recorded in `benchmark-6700xt.m`/`diagnose-6700xt.m`/README; add logit/NLL scoring where reference files permit); verify real Flint UD-Q4_K_XL.
2. Gemma 4 remaining components with artifacts available: Assistant MTP drafter, vision tower, KV codecs/paged KV, tool-call/thinking parser. Flint: tool-call/typed-decision parser, KV codecs, real tokenizer conformance. Hy4-Flash: tokenizer dialect/large-context KV (BF16/paged/host-backed), batched MLA/indexer kernels, Engram residency tiers, prefix cache/serving.
3. Remove Qwen/Qwen3.5/DeepSeek per-layer route D2H sync via device routing/job tables and add optional host/disk CPU expert share (AVX2) with oracle gates.
4. Extend the opt-in MoE top-k cap to remaining models and add screened-head
   option with quality gates and Veltra-style prefix state snapshots for
   hybrid models.
5. Implement dense Qwen4 next (reuse Qwen4exp GDN/QSA blocks with dense SwiGLU MLP and no PLE, synthetic reference parity), then Edge0, Dexter-1 and the missing serving/vision/TP/platform surfaces. Hy4-Flash text runtime is now implemented and synthetic-verified; its real artifact/KV/serving work is in item 1/2 and §3.1.

## llama.cpp ROCm vs NInfer-RDNA2 (barebones pp32 / tg8, RX 6700 XT)

Measured 2026-12-23: `C:\Users\rr\Desktop\llamabins\rocm` (llama.cpp build 06a0bf671, `-ngl 99`) vs `ninfer_rdna2_bench_e2e` (32-token prompt, 8 decode, cold process). `pp32`/`tg8` are llama.cpp tokens/s; ours are prefill/decode tokens/s. Ratios are ours/llama.

| model | llama pp32 | llama tg8 | ours pp32 | ours tg8 | prefill ratio | decode ratio |
|---|---:|---:|---:|---:|---:|---:|
| `tinyllama-15M-stories-Q3_K_M.gguf` | 12288.31 | 1000.79 | 110 | 1857.8 | 1% | 186% |
| `Bitnet-SmolLM-135M.Q3_K_M.gguf` | - | - | 97.4 | 1566.5 | - | - |
| `Bitnet-SmolLM-135M.Q8_0.gguf` | - | - | 96 | 1507.2 | - | - |
| `Tiny-Moe.Q4_K_M.gguf` | 4340.04 | 636.43 | - | - | - | - |
| `Ternary-Bonsai-2-2B-PTQ1_0.gguf` | 29.62 | 13.08 | 741 | 346.8 | 2,502% | 2,651% |
| `bitnet-b1.58-2B-4T-TQ2_0.gguf` | 464.65 | 66.93 | 79.3 | 150 | 17% | 224% |
| `camne-1.5b-Q4_K_M.gguf` | 1866.09 | 223.28 | 90.5 | 170.8 | 5% | 76% |
| `caden-sql-1.5b-q4_k_m.gguf` | 1866.37 | 223.81 | 88.5 | 172.4 | 5% | 77% |
| `smolcode-coder-cpp-1.5b-q4_k_m.gguf` | 1833.58 | 225.84 | 89.1 | 179.2 | 5% | 79% |
| `MiniCPM5-2B-Q4_K_M.gguf` | 1312.60 | 162.70 | 85 | 136.6 | 6% | 84% |
| `qwen-tq1-tok.gguf` | 403.13 | 178.67 | 81.2 | 67.4 | 20% | 38% |
| `qwen-coder-3b-tq1-absmean.gguf` | 414.60 | 178.91 | 81.1 | 67.5 | 20% | 38% |
| `Ternary-Bonsai-2-27B-PQ2_0.gguf` | - | - | 9.9 | 4.1 | - | - |
| `Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-MTP-Q4_0.gguf` | 2.17 | 1.65 | 11.1 | 4.6 | 512% | 279% |
| `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 218.38 | 59.94 | 63.1 | 31.9 | 29% | 53% |
| `AH-Inkling-2-Mini-IQ2_M.gguf` | - | - | 36 | 13.9 | - | - |
| `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` | 222.51 | 60.27 | 70.1 | 40.9 | 32% | 68% |
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` | 634.35 | 133.15 | 76.7 | 107.1 | 12% | 80% |
| `gemma-4-26B_q4_0-it.gguf` | 304.74 | 44.48 | 21 | 20.7 | 7% | 47% |
| `gemma-4-31B_q4_0-it.gguf` | 82.32 | 3.83 | 7.4 | 0.5 | 9% | 13% |
| `Gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf` | 489.71 | 95.12 | 78.3 | 103.2 | 16% | 108% |
| `26B-A1.5B-Inkling-The-Deckard4-GLM-ps1-HERE2-Q4_K_M.gguf` | 247.66 | 40.93 | 17.5 | 34.8 | 7% | 85% |
| `GLM-4.7-Flash-Q4_K_M.gguf` | 185.36 | 30.92 | 13.9 | 19 | 7% | 61% |
| `Whittle-Next-27B-A3B-v4.4-Q5_K_M.gguf` | 169.03 | 23.75 | 11.7 | 18.1 | 7% | 76% |
| `Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf` | 244.68 | 29.30 | 19.8 | 23.9 | 8% | 82% |
| `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` | 201.92 | 19.99 | 18.2 | 18.4 | 9% | 92% |
| `Tiel-Coder-35B-A3B-MTP-APEX.gguf` | 183.80 | 18.74 | 15.9 | 19.8 | 9% | 106% |
| `K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf` | 107.61 | 17.42 | 14.3 | 14.2 | 13% | 82% |
| `Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf` | 67.78 | 11.19 | 5.1 | 9.5 | 8% | 85% |
| `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf` | 154.51 | 17.24 | 20 | 27.3 | 13% | 158% |
| `Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf` | 65.57 | 7.97 | 7.8 | 12.7 | 12% | 159% |
| `Ornith-1.5-122B-UD-IQ2_XXS.gguf` | 65.90 | 8.30 | 2.1 | 4.1 | 3% | 49% |
| `DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf` | 4.30 | 2.00 | 5.9 | 6.4 | 137% | 320% |

Read: prefill is 3-32% of llama.cpp nearly everywhere (median ~9%) - the idle/sync chain is the gap; decode is mixed (38-186% typical, above 100% on several large MoE models: Gemma 4 26B 108%, Tiel 106%, Qwen4-35B 158%, Qwen3.8 159%, DeepSeek-V4-Flash 320%).

## GEMM dispatch contract (determinism audit - 2609.11356 / 2610.36623)

The reduction order of every dense GEMM route is a function of (type, rows, tokens) through `launch_matmul_type` in `src/rdna2/ops/ggml_ops.hip`. This is the auditable descriptor the determinism papers argue for: changing any row is a contract change that must re-run `test_batch_invariance` and `test_splitk_matmul`.

| route | selected when (dense GEMM) | K block | split | reduce order | measured invariance |
|---|---|---|---|---|---|
| tile64x128 | block-256 type, tokens >= 128, blocks64 >= 40 | 128 | none | fixed tile order | not audited |
| tile8_128 | tokens >= 33 and (rows >= 2048 or blocks8 >= 24) | 128 | none | fixed tile order | not audited |
| tile4s | everything else | 128 (block-256) / 64 | optional split-K | ascending z | `matmul_q4k` nr=4 BITWISE, nr=64 DIFFERS 3.66e-4 (kernel selection), q8_0 vs double oracle 2.74e-05 |
| decode multirow | tokens == 1, Q5_K/Q6_K, specific shapes | per type | none | fixed | not audited |

Split-K (tile4s only) engages when scratch is present, `k >= 1024`, and `blocks = gx*gy < 40`: `split` = 8/4/2 by `blocks*8/4/2 <= 40`, halved while `ksteps < 2*split`, then dropped if the scratch cannot hold `split*blocks*2048` floats. The reduce is deterministic ascending z, but `split` depends on the token count, so results are reproducible per shape and NOT batch-invariant (the audit above measures this). Attention paths: `attention_gqa` BF16 differs 1.79e-07 at batch >= 8, KIVI attention 0.373 (residual window boundary) - both documented, non-default properties.
- **QSA int8-KV dot4 QK** (implemented and measured, reverted): the int8 QSA kernel's QK dot was converted to `V_DOT4_I32_I8` with contiguous 4-element lane groups and per-row q quantization (int8 x int8 int32 accumulation is exact; only q quantization is approximate). Measured on Qwen3.8 with `KV_INT8=1`, 2048-token prefill: generated ids identical (`9419,11`) but **233.2 vs 235.5 tok/s (-1%)** - the warp reduction and byte loads dominate, not the FMA count. Reverted to keep the FP32 path.
- **QSA ancestor mask for ROT/paged KV** (attempted, abandoned): the mask itself is a few lines in `qsa_sparse_attention_rot_kernel`, but wiring it through the rot launcher's seven template cases and the public wrapper produced multi-site churn for a path whose branching form already measures slower, so it was reverted; the flat-BF16 `qsa_sparse_attention_bf16_tree_f32` remains the only tree-masked QSA (chain-verified BITWISE).
- **Prefix-cache block sharing** (PagedAttention-style, implemented): snapshot storage is interned in 4 KiB content-keyed, refcounted blocks (`PromptPrefixSnapshot::data` holds block ids), so entries sharing a prompt prefix share the common blocks; the report exposes `prefix_blocks`/`prefix_block_bytes`. Verified: `PREFIX_CACHE=1` restore is bit-exact (generated ids equal to a plain run) and the counters read 30,355 blocks / 124,334,080 bytes at a 256-token prompt with repeats=2.
- **Grouped QSA ancestor mask** (implemented): `qsa_sparse_attention_bf16_grouped_tree_f32` gates the grouped kernel's shared KV staging with an ancestor validity flag (one token per block, so the mask is uniform); chain-verified **BITWISE** against the grouped causal kernel (`qsa_grouped_tree chain vs grouped max_abs=0`), alongside the flat variant. The branching lookup A/B with the grouped tree re-measured **34.9 vs 43.7 tok/s** (chain), generated ids equal - still exact but slower, since a depth-2 tree cannot beat a chain that accepts four tokens in a row.
- **FlashDecoding++ fixed-phi on the BF16 split-KV path** (assessed, not implemented): the kernel (`attention_gqa_bf16_split_kernel`, ggml_ops.hip:3908) has the same structure as the ROT split kernel already assessed - per-warp online softmax with the max branch (`if (scaled > m)` 3958), then a cross-split merge over `state_m`/`state_l`/`state_acc` (3984+). The exact fallback form removes only that compare and the rare rescale; the merge win needs one shared phi, which requires a calibrated per-head phi from offline statistics (an underestimate overflows exp, an overestimate underflows every weight to zero, neither detectable at runtime). Additionally Qwen3.8 uses the QSA attention, so this BF16 split kernel is not on its hot path. No code change.
- **SpecLA delayed state update** (assessed, not implemented): the accepted-path commit is one kernel over a ~2 MB state (32 heads x 128x128 x 4 B) - one read plus one write is ~16 us at 253 GB/s plus launch overhead - against ~4 ms per verify round, so fusing it into the next verify launch can recover well under 1% of verify time. The arithmetic is decisive without a measurement (an attempted trace did not isolate the op because the tree path was not active in that run). Not implemented: the complexity of exactly-once pending-commit semantics outweighs a sub-1% gain.
- **Edge0 repo cross-check** (Edge0-AI/Edge0, 2026-12-23): the 145B/120B models are the same Qwen3.8-Flash-Next family this line converts (512 experts K=10, latent 1792/1280), and most of its runtime ideas are already embodied here - disjoint VRAM/host expert sets, KV-resident cells with host streaming (`KV_HOST`), expert reads through the pack file (disk residency), phase-split pins (`--no-prefill-borrow`), and a cross-layer route predictor (ours is the online co-occurrence matrix, theirs is trained). External reference: 145B Q3_K on an RTX 5090 D 24 GB measures 121.2 tok/s decode / 3554.9 tok/s 16K prefill; bandwidth-normalized to this card (~5x less HBM) that is ~24 tok/s / ~710 tok/s, which brackets our measured 57.8 tok/s decode (lookup n=7) and 355.3 tok/s prefill (dot4+i8). Nothing new to implement from it.
- **BPW census from the tensor table** (`artifact_quant_summary` in the startup report, computed from stored types and extents): `bpw_total=4.070` over 131.6B params; routed experts **3.674 bpw / 34.67 GB**; other (attention/GDN/SSM/dense) **6.285 bpw / 2.72 GB**; embedding/head including the PLE n-gram table **4.493 bpw / 29.58 GB**. The nominal "4-bit" label hides a 1.7x span between the expert stream and the dense/attention weights. Active side (measured from the decode trace, separate): **4.30 GB of weight reads per token** - routed MoE ~1.0 GB, shared expert ~0.23 GB, GDN norm ~0.22 GB, dense/attention ~2.8 GB (65%).
- **Int8 QSA ancestor mask** (implemented): `qsa_sparse_attention_int8_f32` takes an optional parent array (runtime passes `q4_verify_parent` when a tree is active) and skips non-ancestor verify positions; chain-verified **BITWISE** against the causal kernel (`qsa_int8_tree chain vs causal max_abs=0`), with all other QSA codec oracles still passing. The flat BF16, grouped BF16 and int8 flat paths now all have tree masking.
- **Not All Models Suit Expert Offloading** (2505.16056, read in full): **EV/R** - defines Segment Routing Best Performance and Segment Cache Best Hit Rate to measure local routing consistency across 20 MoE LLMs, finds a trade-off between local routing consistency and local load balance, that shared experts can LOWER consistency, and that most models balance cache effectiveness at cache ~2x active experts. Our decode arena holds ~5x active experts (above their knee) and we do have one shared expert per layer, both of which their analysis says push toward lower consistency - consistent with our measured 3.4x multi-seq and prefetch results. The metrics are an offline cache-sizing tool; no code change.
- **TwinCore** (2612.28716, read in full): **R/EV** - CPU-GPU hybrid serving where the CPU expert kernel reproduces the GPU Tensor Core arithmetic BIT-FOR-BIT (AVX2 lane mapping, shared host weight layout, eligibility gate + in-place GPU recovery), reaching 2.10x over GPU staging at batch 16 on Qwen4-35B-A3B-FP8. The transferable idea is the bit-exact host kernel: our CPU share keeps ids identical but its AVX2 reduction order is not bitwise equal to the GPU dot4. With our PCIe staging already cheap the measured CPU share was neutral, so there is no measured headroom; the bit-exactness discipline is the lesson.
- **How Flexible Is Mixture-of-Experts Routing?** (2612.28906, read in full): **R** - theory of route-set feasibility and load balancing with a memory floor and an empirical "Certificate-Core Dilemma": under an output-tolerance constraint roughly 6.5-7.1 of 8 active experts are mandatory on OLMoE. That is consistent with our measured lossy top-k results (MOE_K=6 keeps ids, k=4 diverges). No implementation.
- **Shrink-requant instrumented hunt**: the `[rq-acq]` dump (temporary, reverted) shows the MoE consumers request the FULL stored slice (`bytes=1,344,000` for gate/up, 1,740,800 for down) while the converted slice is only 537,600 bytes - i.e. they read ~60% padding as if it were weights. That is exactly what the converted-slot-layout patch was meant to fix, and its failure means at least one consumer still derives its arguments from the stored tensor somewhere else.
- **Shrink-requant acquire inventory** (static audit): 35 `cache->acquire(` sites, 29 of them expert tensors. Every Qwen4 acquire passes `eoff * <slice>` and `static_cast<std::uint32_t>(<slice>)` from the same slice variables, so coverage depends entirely on converting the slice DEFINITIONS - and the earlier converted attempt only replaced the `w.*_exp_row_bytes` forms. The untouched meta-based definitions (e.g. `std::uint64_t(EF) * meta_of(tg.meta).row_bytes` in the MTP path, the combined-bank `gu_row_bytes`) are the remaining suspects; with the `[rq-acq]` dump showing stored-size requests (1,344,000 vs 537,600 converted), a conversion pass must cover all nine definition forms before the next A/B.
- **DFlash2 kernel extensions for the Qwen4 drafter** (implemented, oracle-verified): `dflash2::attention_f32` takes a `causal` flag (block row t sees block rows j <= t; the context term keeps the symmetric window) and runs group widths up to 8 (block = 32*group threads), and the selector gained a Q8_0 codebook variant (`selector_step_q8_0_f32`, 272 B rows). Oracles in `test_gguf_formats`: `dflash2_attention max_abs=5.96e-08 PASS`, `dflash2_attention_causal max_abs=5.96e-08 PASS`, `dflash2_selector_q8_0 id=3 PASS` (Q4_K/Q2_0 variants unchanged and passing). The Qwen4-35B-A3B DFlash2 companion GGUF (`E:\Qwen4-35B-A3B-DFlash2-Q8_0.gguf`, 395M drafter: 5 causal local layers, H 2048, FF 6144, 16/2 heads, block 8, window 2048, 5 taps, selector rank 256 top-16, Q8_0 matrices + codebooks) needs these; the runtime drafter port is the remaining work.
- **llmx** (github mxxm-t/llmx, checked): a from-scratch C++ inference runtime (CPU/Vulkan/ROCm/CUDA) supporting qwen4exp; its SPECULATIVE design record documents DFlash/DFlash2 beside qwen35 and qwen4exp - non-causal window plus a causal option, the dynamic 2-tap grouped conv around attention and MLP, the rank-256 conditional selector `(prev[i]*gate) . next[j] + logit[j]`, the hyper-connection attention-read tap for qwen4exp, and 40 MiB ring per sequence - independently matching the architecture we are porting from the product reference. Its measurements (Qwen4 DFlash2 K=7) are on other hardware; no code taken.
- **kvcached** (github ovg-project/kvcached, checked): elastic KV cache via GPU virtual-memory mapping (reserve virtual, back physical on demand), prefix caching, multi-model GPU sharing, sleep mode; vLLM/SGLang plugin, ROCm aware. **R/EV**: it targets multi-tenant serving and GPU multiplexing; our engine is single-owner and already has paged KV + exact prefix-cache block sharing. The demand-driven backing idea could matter only for multi-model serving, which is not this product.
- **openset-llm** (github opensetlabs/openset-llm, checked): CPU-only engine for PrismML ternary Bonsai models, a patch set on a llama.cpp fork with AVX-512 VNNI/VBMI ternary kernels, MTP speculation, fused attention, multi-request decode and agent-loop resume. **R/EV**: our CPU expert share is measured neutral and the ternary kernels are model-format specific (we run packed ggml dots on AVX2); the agent-loop resume is a serving-side prefix-cache feature we already have as exact prefix sharing.
- **Qwen4 DFlash2 drafter (implemented, measured slower)**: the `dflash2` companion of a qwen4exp text model now loads and drafts in the RDNA2 tree - `prepare_qwen4exp_dflash2` (geometry against the target, VRAM reservation), `load_qwen4exp_dflash2`, tap capture at block l+1's hyper-connection attention read, ring context inject, the causal 5-layer masked-block forward with dynamic grouped convs, the target head's top-16 and the rank-256 selector (Q8_0 codebook variant), wired into the spec loop beside the MTP drafter (`--mtp <dflash.gguf> --spec N`). Verified on `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M` + `Qwen4-35B-A3B-DFlash2-Q8_0` (24-token prompt, 16 decode, warm interleaved A/B): generated ids **identical to no-drafter** at spec 3 and 6 (the verify is lossless), decode **14.30 (spec 3) / 10.46 (spec 6) tok/s vs 27.01/28.69 baseline** - slower. Per-round acceptance was mixed (accepted 2, 5, 1, 2 of 6, ~40%): the drafter's 5-layer block forward plus the full-vocab head over 6 mask rows and the 7-row verify cost more than the ~2.5 accepted tokens save on this card, consistent with the published 12 GB-card caveat (MTP faster in most measurements there) and our Qwen4 MTP result. Opt-in; no default change. Known fidelity deviation: our tap captures the attention read after the PLE add to the streams, while the product's `attention_read` excludes PLE ("the PLE that block l+1 may add first is not in it") - acceptance-only, not output correctness; unquantified.
- **Shrink-requant resolved (all fill paths convert)**: the remaining mismatch was not in `acquire` - the stored-byte requests in the `[rq-acq]` dump are by design under the padding layout (the slot keeps stored offsets; converted bytes sit at each plane start). The unconverted consumers were the other fill paths into the kernel-visible tiers: the prefetch worker (host slots AND the VRAM ring), the direct host-tier fill, and the CPU-share plane sizes. All now go through one `read_plane_into` helper (per-worker thread-local scratch; the main path reuses `requant_in_`), and `host_expert_planes` reports converted plane bytes. The shrinking conversion is un-gated (`conv > sbpe` is the only rejection, never grow). Full-id A/B on Qwen3.8-Flash-Next (24-token prompt, 64 decode, warm): **-RQ 0 vs -RQ 4 share all 64 generated ids** (the Q6_K/Q8_0 expert slices now actually shrink to Q4_0); -RQ 2/3/6 also run to completion (no route-id failure) but diverge from the baseline, as expected for 2-3-bit experts. Performance at this workload is a regression, so it stays opt-in: prefill 2.35 vs 5.95 tok/s, decode 13.2 vs 17.9, and construction 66.5 vs 2.2 s (the host re-encode per expert fill). The default is unchanged (requant off).
- **Split-K batch invariance audited (DIFFERS, accepted)**: `test_batch_invariance` gained split-K-enabled dense matmuls (Q4_K, k=2048, 64 rows, 1 MiB scratch) at token counts where the z split count differs from the single-token reference - 160 tokens (5 blocks, split 8) and 192 tokens (6 blocks, split 4), selected by `launch_matmul_tile4s` from the grid shape. Measured **DIFFERS max_abs=1.01e-3** at both (the no-split nr=4 audit stays BITWISE, and the nr=64 kernel-selection case is 3.66e-4). The reduction order within a launch is fixed and deterministic, but the partial-sum grouping depends on the split count, so batch composition changes the last bits at ~1e-3. Accepted as a documented numerical property, not fixed: making the grouping split-independent would force the full split on every launch and give up the measured 1.50x short-prompt prefill gain. The audit now runs permanently in the suite.
- **Goose** (2604.02047, read): **R** - under a fixed verify budget the optimal tree is anisotropic when token sources differ in acceptance (n-gram matches ~6x the statistical predictions): a deep spine of reliable tokens with wide branches of alternatives at each node. Implemented for our lookup drafter as `NINFER_RDNA2_LOOKUP_SPINE=<depth>` (spine of the first followers, then the second follower as a sibling at each spine node while budget remains) and measured on Qwen3.8-Flash-Next (24-token prompt, 64 decode, lookup 7, interleaved): **spine 17.03/16.77 vs chain 17.82/18.02 tok/s**, generated ids identical (64/64). Slower ~5%: even with anisotropy the wider verify costs more than the rescued branches save, matching our balanced-tree result - on this card the chain is the best tree shape.
- **Cacheback** (2511.21699, read in full): **R** - LRU n-gram cache tables (leader -> followers, O(1) via hash maps + linked lists) generate a BFS draft tree capped by total draft length with chaining-reserved tokens for depth; a frozen corpus-initialized table beside the dynamic one is needed for cold start (1.86x dual vs 1.64x/1.28x). Our lookup drafter already scans the exact full history (strictly better recall than an LRU cache), its tree growth is the shape measured slower on this card (balanced, spine and chain all measured), and the draft cost is not our bottleneck - so only the frozen-table idea remains, which needs offline corpus data and helps only cold start. No implementation.
- **Stream-K** (2301.03598, read): **R** - work-centric decomposition: linearize the output-tile x k-step iteration space and give every CTA an equal contiguous share, fixing up partial tiles across CTAs; near-perfect utilization for ill-shaped GEMMs (up to 14x on tensor-core FP problems). Our measured shapes cap the gain: the well-filled 64x128 launches (1948.8 of 2195.5 ms of the kernel) are limited by the inner loop, not grid fill, and the under-filled launches already split-K (a 4-way extension measured a ~2% ceiling and was rejected). The fixup also introduces another reduction-order variant on top of the split-K batch variance just measured (1.01e-3). No implementation.
- **DFlash2 tap fidelity closed (not applicable)**: the product's `attention_read` excludes PLE, but the target has exactly one PLE layer (`qwen4exp.ple.layers=[1]` in both the Qwen4-35B-A3B and Qwen3.8 artifacts) and the capture layers are {21,25,29,33,37} (taps {20,24,28,32,36} plus one), so the captured read never contains PLE and the tap is already exact. A startup note now fires if a future artifact places its PLE layer on a capture layer. Acceptance on the synthetic prompt stays ~40%, so the drafter's measured speed verdict is unchanged.
- **STAND** (2506.04708, read): **R** - stochastic n-gram drafting that keeps the draft distribution (logit-based n-gram module, Gumbel-Top-K tree construction, entropy-adaptive length). Our acceptance is the coupled verify, which is lossless for ANY draft distribution, so stochastic drafts cannot improve correctness; they could only raise acceptance, and our deterministic lookup already accepts ~96% at shallow depth where locality exists. Adaptive width was measured neutral (SSSD variant, identical spec counters) and every tree shape measured slower than the chain on this card. No implementation.
- **KVQuant** (2401.18079, read): **R** - per-channel K, pre-RoPE K quantization, sensitivity-weighted non-uniform per-layer types and per-vector outlier isolation reach <0.1 ppl at 3-bit with 1.7x kernel speedup on tensor-core CUDA. On RDNA2 the ALU is the blocker, not the idea: our KIVI codec already does per-channel K and measured 3.4x slower decode on QSA (1.37x paged) against ROT4; the non-uniform types are calibration-side; and pre-RoPE K storage is a large cache-layout change whose quality upside only appears below 4 bits, where our measured gate (first divergence at token 220) already shows the frontier. ROT4 stays the measured-best 4-bit KV. No implementation.
- **REST** (2311.08252, read in full): **R/P** - a corpus datastore of context-continuation pairs, longest-suffix retrieval via a suffix array, a frequency-pruned Trie of continuations and tree-attention verify (1.62-2.36x on Vicuna/CodeLlama; retrieval 0.1-0.6 ms; 85% of matches are 2-9 tokens). Our lookup drafter already does the same exact longest-suffix retrieval over the running history plus multi-token and tree drafts, so the only new piece is the external corpus datastore - it needs a corpus file and raises acceptance only where the reply copies text absent from the prompt, which is unmeasured on our card (the drafter-side cost is negligible, the verify dominates). No implementation.
- **LUT-GEMM** (2206.09557, read): **R** - replaces weight dequantization with table lookups and maps them onto tensor-core matmuls, reaching 2.1x over OPTQ on OPT-175B 3-bit on an A100; group-wise quantization is already GGUF blocks with scales. RDNA2 has no tensor cores, and our dot4 path already performs packed integer dots without per-element float dequantization, so the LUT idea has no measured headroom here. No implementation.
- **MARLIN** (2408.11743, read): **R** - keeps batched (16-128 client) INT4 weight-only GEMM practically memory-bound with async memory access, task scheduling/pipelining and bespoke zero-point/scale support, on tensor-core MMA (up to 2.8x end-to-end in vLLM). gfx1031 has no MMA, our workload is single-request and expert-streaming-bound, and we already measured the one transferable idea - register-level software pipelining of the block-256 tile4s staging loop - at 263.3 vs 262.8 tok/s (neutral, reverted). No implementation.
- **QServe** (2405.04532, read): **R** - W4A8KV4 with progressive group quantization (less dequant overhead in the tensor-core W4A8 GEMM), SmoothAttention for KV4 quality, compute-aware weight reordering and fused memory-bound attention; 1.2-3.5x serving throughput vs TensorRT-LLM. Our A8 activation path (opt-in, +34% with dot4+i8 measured) and 4-bit KV (ROT4, measured best) already exist; SmoothAttention's per-channel K scaling is exactly our KIVI codec (quality-better but measured slower than ROT4); group sizes are GGUF conversion-side. The tensor-core W4A8 GEMM itself has no RDNA2 analog. No implementation.
- **Mamba-2 / SSD** (2405.21060, read): **P** - the semiseparable-matrix duality decomposes the chunk into an intra-chunk recurrence plus a low-rank inter-chunk state term, which is exactly the chunked GDN form we already implemented (two WY solves per chunk and a state carry; host algebra oracle 1.11e-16 with a nonzero initial state, GPU oracle out 1.79e-06 / state 1.07e-06, in-runtime exact but measured 240-245 vs 265 tok/s). SSD's 2-8x over the scan comes from tensor-core matmuls, which gfx1031 lacks; our remaining deficit is thread utilization in the T solve, already worked twice (-8.2% -> -7.6%). The serial scan stays the measured default. No implementation.
- **EAGLE-3** (2503.01840, read): **R** - a trained feature-level draft head that fuses several target-layer features (training-time test) and drafts token-level trees (up to 6.5x over plain decoding, 1.4x over EAGLE-2). The multi-layer feature conditioning is the same idea as our DFlash2 taps (five target layers' reads concatenated); EAGLE itself needs a trained head artifact that does not exist for our models, and the drafter loading, gating and lossless verify are already implemented for artifact-supplied companions (MTP, DFlash2, DSpark). No implementation.
- **Medusa** (2401.10774, read): **R** - several trained decoding heads over a frozen backbone with tree-attention verification and typical acceptance (2.2-3.6x). Our runtime already has the verification half for trees (QSA ancestor masks on three flat paths, GDN tree verify/commit, parent-array plumbing), and the missing half is trained head artifacts, which do not exist for our models; artifact-supplied MTP/DFlash2/DSpark companions are the supported drafting route. No implementation.
- **QuaRot** (2404.00456, read): **P/R** - computational-invariance Hadamard rotations of residual, FFN activations, attention and KV cache enable end-to-end 4-bit (0.47 ppl loss on LLaMA2-70B; lossless 6/8-bit without calibration). Our KV-cache ROT4 codec is exactly this rotation at store/read and is the measured best 4-bit KV; weight and activation rotations are conversion-side because our artifacts arrive rotated. No implementation.
- **GLA / DeltaNet chunk rows reconciled**: the chunkwise forms of GLA (2312.06635) and the WY/DeltaNet delta rule (2406.06484) are what our chunked GDN kernel implements (exact: host 1.11e-16 with a nonzero initial state, GPU oracle PASS; measured 240-245 vs 265 tok/s), so both rows moved from NI to P. The serial scan remains the measured default.
- **FlashQLA** (2611.32039, read): **R** - context parallelism for GDN: split the sequence across GPUs and pass decay-aware boundary states (Dual CP shares summary computation, Auto CP adapts the split); 1.7-3.1x single-GPU vs FLA and up to 4.8x forward on eight GPUs at 1M context. It targets sequence-level multi-GPU parallelism, while our multi-GPU mode is pipeline stages over whole layers, and its single-GPU gains are against FLA's chunk implementation - which our measured serial GDN already beats in our own chunk A/B. No implementation.
- **RotateKV** (2501.16383, read): **R** - 2-bit KV with outlier-aware channel-reordered FWHT, pre-RoPE grouped-head rotation and attention-sink-aware protection (<0.3 ppl on LLaMA-2-13B, 2.32x decode). Our FlagRot codec already provides selective Hadamard rotation, pre-RoPE K storage is the same layout change assessed under KVQuant, sink-aware protection is a lossy selection heuristic, and the 2-bit frontier needs calibration data. ROT4 stays the measured-best 4-bit KV. No implementation.
- **PolarQuant** (2502.02617, read): **R** - random preconditioning followed by a polar transform, quantizing angles whose distribution is analytically known, so no per-block scale/zero-point is stored (>4.2x KV compression at strong quality). It is another rotation-based KV codec, but its decode reconstructs Cartesian values from angles per element; on RDNA2 extra attention ALU has measured costlier than saved bytes (KIVI 3.4x slower on QSA, 1.37x paged vs ROT4), and a polar codec would be a new paged layout on the rejected list. ROT4 stays the measured-best 4-bit KV. No implementation.
- **SageAttention / SageAttention2** (2410.02367, 2411.10958, read): **R** - 8-bit attention with per-block/warp scales and mean-smoothing of Q/K/V, 2.1x over FlashAttention2 and 2.7x over xformers on tensor-core INT8/FP8 MMA. The smoothing lesson is already embodied in our A8 per-slice FP32 scaling, the MMA paths do not exist on gfx1031, and attention-side quantization ALU has measured costlier than the bytes it saves on this card (KIVI-family pattern). The FP32 oracle path remains the exact default. No implementation.
- **InfiniGen** (2406.19707, read): **R** - speculative essential-KV prefetch for offloading-based serving: a minimal rehearsal over the current layer's inputs and part of the next layer's query weight/key cache selects the KV rows to prefetch from host memory (up to 3x over prior KV management, but a lossy top-k selection). Our KV lives on the GPU (the bottleneck is expert weights), lossy selection cannot be the exact default, and the rehearsal predictor is the same prefetch-prediction class that measured exhausted here. No implementation.
- **SnapKV** (2404.14469, read): **R** - compresses the KV cache at the prompt's end from the attention of an observation window (clustered top positions per head), 3.6x generation speed and 8.2x memory efficiency at 16K. It is lossy eviction, so it cannot be the exact default; our KV is GPU-resident and small beside the 4.3 GB/token of expert weights that is the measured bottleneck. No implementation.
- **TEAL** (2408.14690, read): **R** - training-free magnitude-based activation sparsity (40-50% model-wide) with sparse kernels, 1.53-1.8x memory-bound decode on tensor-core GPUs. Two things block it here: the selection is lossy (top-p magnitude, not exact zeros), and its memory-traffic win does not transfer - our expert weights are read in whole-expert groups so skipping channels saves no I/O, while the dense path is VRAM-resident where extra gathers cost more than the saved ALU on RDNA2. No implementation.
- **FasterDecoding repos (REST/SnapKV/TEAL) checked**: REST's repo adds nothing beyond the read paper (suffix-array datastore); SnapKV and TEAL are registered above with R verdicts. No method in the three is both exact and profitable on this card.
- **SmoothQuant** (2211.10438, read): **R** - W8A8 by migrating activation outliers into the weights with a mathematically equivalent per-channel scale, chosen by calibration (an alpha grid over observed activations); up to 1.56x on tensor cores. Our A8 route already quantizes with per-slice FP32 scales and is the measured best prefill configuration (355.3 tok/s with dot4+i8); SmoothQuant would improve A8 accuracy, not speed, and needs calibration activations that this project does not collect. No implementation.
- **Long-context references checked (Awesome-LLM-Long-Context-Modeling, LongMem, LongRecipe, CLEX, MileBench)**: no runtime method to port. LongMem (2306.07174) is a trained memory-augmented model (side network + memory bank + joint attention) - the retrievable memory bank is a real idea but needs a trained side network no artifact provides; LongRecipe (2409.00509) and CLEX (2310.16450) are training recipes (position indices, annealing, merge; a learned RoPE projection), and our engine already reads rope scaling from artifacts where a family supports it; the Awesome list is a survey (EV) and MileBench (2404.18532) is a multimodal long-context benchmark (EV) - the RDNA2 qwen4exp path has no vision. CLEX's one inference note worth keeping: keys must be rotated with the same cos/sin applied at store time, which our KV store-then-rope order already guarantees.
- **QuIP#** (2402.04396, read): **R** - weight-only PTQ with randomized Hadamard incoherence, E8-lattice vector codebooks and fine-tuning (SOTA at <=4 bits). The codebook weight format and the fine-tuning are conversion-side, and the Hadamard incoherence is exactly what our ROT KV codecs already apply at store time. No runtime headroom. No implementation.
