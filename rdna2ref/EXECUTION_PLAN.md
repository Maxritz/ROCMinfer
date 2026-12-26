# Execution Plan (RDNA2 / pure ROCm / no dequant)

Status: active. Evidence-first (sherlock-it). No code copied from reference engines.

## Evidence (measured, this machine: RX 6700 XT gfx1031 12GB, E: models)
- Dense Qwen3.5-9B Q4_K_M (E:\Qwen3.5-9B-Q4_K_M.gguf, qwen35): pp64 92.1 / tg16 48.75 tok/s (ours) vs llama.cpp ROCm ngl99 73.34 / 39.08 (+25.6/+24.7%). 1024-prompt pp 315.5 / tg 46.35. Trace: device 280.2ms, gaps 36.7ms, host 7.0ms (16 tok decode) => bandwidth/compute bound (Q4_K 44.6GB read, 2160 calls). Forced VRAM 2GB fallback ran (0.9/1.19) => streaming dense works.
- Gemma4 26B A4B Q2_K_XL MoE (E:\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf, experts=128 top_k=8): pp64 90.0 / tg16 57.27 (256), pp2048 483.1 / tg39.79 (4k). llama.cpp ngl99 51.86/92.25, -ncmoe99 23.41/20.58. Trace: device 133.1ms, gaps 134.1ms, host 15.0ms; **480 decode syncs + 1380 transfers (16 toks)** = 1 host-sync fallback per layer/token.
- Root cause: `moe_layer_device_ready()` requires ALL experts VRAM-resident; gemma4 has partial residency (quota < 128 on some layers) => dev-routed grouped MoE rejected => CPU fallback does D2H + stream.synchronize() + H2D per layer.
- **2026-12-26 auto full-residency fix (landed)**: the automatic VRAM budget now extends itself when the whole weight set (dense pinned + every expert slice) fits with a reduced reserve (raise-only; `gguf_runtime_impl.h` immediately before `WeightCache` construction). gemma4 26B A4B Q2_K_XL auto-extends 9829 -> 10427 MiB, quota=128 on all 30 layers, host_slots=0. Result @ctx256 64/16: prefill 134.1 / decode 88.95-100.9 tok/s; decode **syncs 480 -> 30, transfers 1380 -> 30, gaps 134.0 -> 29.1 ms, device 139.6 ms**. @ctx4096: 262.7 / 83.75. No flags needed. Trace: `trace_gemma4_final.json`.
- **Per-op reality of gemma4 decode (measured, 16 tokens, 139.6 ms)**: `linear.ggml` 71.71 ms (51.4%, n=2640), `gemma4.moe_gate_up_geglu` 24.21 ms (17.3%), `gemma4.moe_down` 16.29 ms (11.7%), `gemma4.gate_up_geglu` 12.43 ms (8.9%, dense MLP), `gemma4.attention` 6.35 ms (4.5%), routing/norms/rope/residual/reduce 7.02 ms (5.0%). Kernels: `matmul_tile8_128_kernel` 103.4 ms/200 (prefill), `grouped_moe_gate_up_geglu_r2_kernel` 59.7 ms/480, `matmul_decode_multirow_kernel` 45.8 ms/1156, `grouped_moe_down_r2_kernel` 36.7 ms/480.
- **Gap analysis (why 88.95 is still ~3% behind llama.cpp's 92.25 tg)**: expert bytes actually needed = 8 experts x 30 layers x 2.265 MB x 16 tok = **8.70 GB**; at an achievable 322 GB/s that is 27.0 ms (1.69 ms/tok). Measured 139.6 ms => **62.3 GB/s effective** on the expert path. Decode is kernel-efficiency bound now (grouped MoE + linear), not sync/transfer bound.
- **Adaptive hot-path tax: measured, and it was a phantom on the dev-routed path (2026-12-26)**.
  The 3-analyst debate estimated an 8-9% decode tax from `record_routing`/`expert_priority` (mutex +
  vector allocations + Observer erase + unbounded MERM queue). All of it was fixed anyway:
  - `Observer`: O(1) bounded rings (op ring + POD `RoutingEvent` ring, no `erase(begin())`, no per-event
    `std::vector`/`std::string`).
  - `MERM::prefetch_queue_`: fixed 4096-entry ring instead of an unbounded vector.
  - `AdaptiveEngine`: lock-free `std::atomic<int>` per (layer, expert) priority table (160x512, relaxed);
    `record_routing` does no allocation, no map lookup and no shared mutex.
  - `prefetch_active_experts`: priority fetched once per expert (was O(n^2) mutex+map calls).
  - Sidecar: content fingerprint (GGUF header+metadata+tensor-directory hash, not the file path);
    `MIP::save_json/load_json` and `MIP::save_mdbx/load_mdbx` round-trip `expert_usage`; `load_hot`
    restores the priority table; JSON `tasks[].expert_usage` matches the MDBX `routing_observations`
    schema. `tests/adaptive/test_adaptive.cpp` asserts priority(1,3)==2 after both MDBX and JSON load,
    and that a different fingerprint is rejected.
  - Single finalize path: `Rdna2Engine::write_adaptive` (live engine, not the throwaway in `run.cpp`);
    `serve.cpp` finalizes on clean shutdown. The route hook now passes the true top-k order and router
    weights instead of id-sorted ids with nullptr scores.
  - A/B (gemma4 64/16 ctx256, warmup 1): before 105.43/105.70/105.71, after 105.24/105.21/105.52 tok/s.
    **No change** - with full VRAM residency gemma4 takes the `dev_routed` path and the only
    `adaptive_moe_route_hook` caller inside the MoE loop (`gguf_runtime_impl.h:10412`) sits inside
    `if (!dev_routed)`. The hook was dormant; the tax never existed on this path. The lock-free rewrite
    is still the right shape for streaming/fallback MoE, where the hook does run.
- **Device-side routing observation (landed, opt-in `ROCMINFER_ADAPTIVE_ROUTE_OBS=1`)**: the dev-routed
  path never sends route ids to the host, so observation now uses a GPU histogram
  (`ggml::route_histogram_i32`, one 32-lane warp, atomicAdd into a layers x experts uint32 buffer)
  immediately after `route_topk_f32`, flushed with ONE D2H at finalize time. Measured (gemma4 64/16
  ctx256): 480 launches, `route_histogram_kernel` 0.000 ms device time (traced as
  `ggml.route_histogram`), decode 105.15/104.72/105.11 with it on vs 105.51/105.67/105.38 off (noise).
  Live profile now carries 30 layers x 128 experts of real counts (layer 0: 152 routes, 24 nonzero
  experts, top expert 60). Default off; zero cost when off. This is the first time the adaptive profile
  produced by a real gemma4 run is non-empty.
- **gemma4 decode breakdown with the histogram on (16 tokens, ctx256, traced)**: decode device 131.62 ms,
  gaps 27.0 ms. Ops: `linear.ggml` 69.50 ms (n=2640), `gemma4.moe_gate_up_geglu` 23.88, `gemma4.moe_down`
  15.80, `gemma4.gate_up_geglu` 11.61, attention 2.25, route_topk 1.96, post_norms 1.72, norm_rope 1.52.
  Kernels: `matmul_decode_multirow_kernel` 41.64 ms (n=1155), `matmul_decode_kernel` 25.87 ms (n=1035),
  `grouped_moe_gate_up_geglu_r2_kernel` 23.88 ms (n=450), `grouped_moe_down_r2_kernel` 15.80 ms (n=450),
  `fused_gate_up_geglu_kernel` 11.61 ms. Gaps are only 27 ms of 158.6 ms, so decode is kernel-bound,
  not sync-bound: the remaining work is grouped-MoE and decode-matmul efficiency.
- **gemma4 BOS tokenizer defect (found and fixed 2026-12-26, family-wide)**: `GgufTokenizer::encode`
  never applied `tokenizer.ggml.add_bos_token`. Gemma-4 has `add_bos_token=true` / `bos_token_id=2`,
  so the prompt was encoded without BOS and the model produced degenerate continuations:
  `"The capital of France is"` -> `"it?"` / `<eos>`. With BOS: `"**Paris"`. The fix is in
  `GgufTokenizer::encode` (prepends `bos_id_` when `add_bos_` is set and the first token is not
  already BOS), so it covers every Gemma-style GGUF and not just the CLI. Models with
  `add_bos_token=false` (Qwen3.5-9B) are unaffected; qwen35 PPL stays sane (4.22 on the 58-token probe).
  This also explains earlier "gemma4 output is repetitive" observations; those were a BOS bug, not
  a kernel bug.
- **Accuracy harness (`tools/run.cpp --ppl` / `--ppl-file` / `--ppl-bos`)**: scores a token sequence
  with `Rdna2Engine::score_tokens` in non-overlapping `--context`-sized windows (same chunking as
  `llama-perplexity -c N`), reporting `tokens=, nll=, ppl=`. Added because every lossy-path decision
  needs a measured accuracy delta, not a token-match spot check.
- **gemma4 accuracy reference (measured)**: `llama-perplexity` (ROCm, `C:\Users\rr\Desktop\llamabins\rocm`,
  `-c 512 -ngl 99`) scores this 2-bit Q2_K_XL file at **PPL 413.21** on the long reference text, while
  our engine scores the same file at **26.55** on the same 3799 tokens. So the very high PPL we saw
  earlier (204-49543) was an artifact of scoring a 9-25 token fragment without BOS, not an engine
  defect. Long-text, BOS-prefixed, windowed PPL is the only number used for decisions from here on.
- **DOT4 / A8 measurement (gemma4 26B A4B Q2_K_XL, identical sequence, 3799 tokens, ctx 512)**:
  | path | decode tok/s (64/16) | prefill tok/s | PPL | nll |
  |---|---|---|---|---|
  | baseline grouped (lossless) | 105.43-105.71 | 187.6-188.0 | 26.554 | 3.2792 |
  | DOT4 + A8_X2 (two-term) | 114.00-114.14 | 218.8-219.9 | 28.352 | 3.3447 |
  | DOT4, single-term A8 | 101.29 | 211.1 | 26.361 | 3.2719 |
  Short 26-token probe shows the opposite ordering (baseline 67.16, single-term 110.41, x2 67.63),
  so A8 error is real and unstable in sign. Decision: **DOT4 stays opt-in** (`--a8` /
  `ROCMINFER_RDNA2_DOT4`); it is not a default. When a caller opts in, gemma4 and Laguna get the
  two-term decomposition (`a8_x2_enabled_`), whose worst-case degradation measured an order of
  magnitude smaller than single-term (+6.8% vs +64% on the short probe). Rationale is in the comment
  at `gguf_runtime_impl.h` next to `a8_x2_enabled_`.
- **gemma4 grouped-MoE efficiency (the real remaining gap)**: per decode step and layer the active
  8 experts read 9.169 MB (gate_up, IQ2_XS: 1408x2816 = 1.146 MB/expert) and 8.921 MB (down, IQ4_NL:
  2816x704 = 1.115 MB/expert). Over 480 layer-steps that is 8.683 GB. Measured kernel time:
  `grouped_moe_gate_up_geglu_r2_kernel` 23.88 ms -> **184 GB/s**, `grouped_moe_down_r2_kernel`
  15.80 ms -> **271 GB/s**, against 346.6 GB/s for `matmul_decode_multirow_kernel` on the same card.
  The gate_up kernel is IQ2_XS-dequant/compute bound (2.3 bit unpack + per-block scale), not bandwidth
  bound: it is the single largest per-kernel gap left (39.7 ms of 131.6 ms decode device time).
  Note the trace's declared `read_bytes` for these kernels is an upper bound over all 128 experts
  (`2 * n_experts * rows * row_bytes`), so the bandwidth numbers above are computed from the real
  tensor shapes/types, not from the trace field.
- **qwen35 dense (E:\Qwen3.5-9B-Q4_K_M.gguf) traced baseline (2026-12-26)**: 14-token prompt, 16 decode
  tokens, ctx256, warmup 1: prefill 141.9-142.5 / decode 48.40-48.80 tok/s. Decode trace (16 tokens):
  7500 kernel launches, device 558.6 ms, gaps 73.9 ms, 153.57 GB read -> 274.9 GB/s aggregate.
  All decode time is `linear.ggml` -> `matmul_decode_kernel`. By weight format:
  | format | launches | device ms | GB read | BW GB/s |
  |---|---|---|---|---|
  | Q4_K | 4320 | 371.8 | 89.27 | **240.1** |
  | Q6_K | 990 | 158.6 | 55.20 | 348.1 |
  | Q5_K | 720 | 25.4 | 8.32 | 327.3 |
  | F32 (norms) | 1440 | 2.8 | 0.78 | 277.8 |
  Q4_K is the whole gap: same kernel family, same card, Q6_K hits 348 GB/s while Q4_K sits at 240 GB/s.
  `DOT4` (A8) on qwen35 dense: decode 48.7 -> 49.0 (+0.5%, noise), prefill 142.2 -> 82.4 (-42%);
  `DOT4+A8_X2`: prefill 64.0. A8 is not a win for this dense path and is left opt-in.
  `--a8` (LinearPolicy::AllowA8) only affects the old registered qwen35-2b path, not the generic
  runtime; generic dense only honours the env var. Noted, not changed.
- **Q4_K multirow experiment (measured negative, reverted 2026-12-26)**: extending
  `matmul_decode_multirow_kernel` (which Q5_K/Q6_K use) to Q4_K single-token decode gave
  decode 48.80 -> 43.79 tok/s (-10.3%), prefill unchanged 142.3 -> 142.2, output ids identical
  (`271 32 1817 369 ...`). Reverted; the multirow path is restricted to Q5_K/Q6_K again, with a
  comment recording the negative. So Q4_K decode is not limited by row reuse: next hypotheses are
  the non-contiguous per-lane value layout of `decode256<kQ4_K>` (idx jumps by 32 between halves,
  `load_x8` does two float4 loads at base and base+32) versus Q6_K's contiguous 8*lane layout,
  and the 6-bit scale/min decode (`k_scale_min6`) per lane.
- **qwen35moe (E:\Qwen_Qwen3.6-35B-A3B-Q4_K_L.gguf, 256 experts top-8, 40 layers) traced baseline
  (2026-12-26)**: 14-token prompt, 16 decode tokens, ctx256: prefill 141.5 / decode **37.86** tok/s.
  Residency is partial by construction (experts 20.36 GB vs 9.7 GB VRAM budget): cache_slots=4487,
  pinned_slots=1625, host_cache_slots=10240 (18.6 GB), host_cache_budget_cfg_mib=30720.
  Decode trace over 16 tokens: 15390 kernels, device **258.4 ms**, **1260 syncs**, **4664 transfers**.
  Kernels: `matmul_decode_kernel` 158.91 ms (48.22 GB, 303.4 GB/s), `grouped_moe_gate_up_silu_r2_kernel`
  57.59 ms (11.33 GB, **196.8 GB/s**), `grouped_moe_down_r2_kernel` 27.01 ms (6.96 GB, 257.7 GB/s),
  `matmul_f32_rowblock_kernel` 11.57 ms (3.01 GB, 260.4), `grouped_moe_reduce_kernel` 2.13 ms.
  Ops: `linear.ggml` 170.5 ms, `qwen35.moe_gate_up_silu` 57.6, `qwen35.moe_down_scatter` 27.0.
  Root cause of the sync count is structural, not a bug: `qwen35moe_forward_chunk` copies the
  top-k route ids/weights D2H and calls `stream.synchronize()` **once per layer per token**
  (`gguf_runtime_impl.h:16842-16846`, then a second sync when the CPU expert share is active), because
  the grouped device path needs a host-built slot table. That is 40 layers x 16 tokens = 640 route
  syncs minimum; measured 1260. Same shape as the gemma4 pre-fix problem, but here full residency is
  impossible (20.36 GB of experts), so the fix cannot be "make it all fit" - it has to be a
  device-built slot table plus active-only readiness (plan section 2.1), which is not implemented yet.
  Second finding: `grouped_moe_gate_up_silu_r2_kernel` runs at 196.8 GB/s, the worst MoE bandwidth
  measured so far (gemma4 gate_up 184 GB/s is IQ2_XS-bound; this one is Q4_K with EF=512), so the
  grouped gate/up kernel is a shared bottleneck across MoE families.
- **qwen35moe CPU-share experiment (measured inert, 2026-12-26)**: `ROCMINFER_RDNA2_CPU_SHARE=25`
  and `=50` on qwen35moe gave decode 39.05 / 39.13 vs baseline 39.31-39.57 tok/s (no change) and
  prefill 190-192 vs 170-190 (noise). With `ROCMINFER_RDNA2_MOE_DEBUG=1` the CPU-share path logs
  `[cpu-share] layer=N experts=0 routes=0` on every layer: its candidate filter requires
  `counts[e] > 0 && !cache->vram_has(l, e) && cache->host_has_expert(l, e)`
  (`gguf_runtime_impl.h:16884`), and the host expert cache is empty on a cold start (host_cache_filled_slots=0),
  so no route is ever offloaded. To make CPU share real it would have to `prefetch_host_expert(l, e)`
  for missing experts first; not done here. This is the cleanest place to use the reserved CPU cores
  for qwen35moe later: it already has a `CpuPool` path (`run_cpu_moe_share`) that computes routed
  experts on the host while the GPU runs the shared expert, it just never gets candidates.
- **qwen35moe CPU-share made functional, then measured as a net loss (2026-12-26)**. The candidate
  filter previously required `cache->host_has_expert(l, e)` to already be true, but the host expert
  cache is empty on a cold start, so the share always saw zero candidates (`[cpu-share] ... experts=0
  routes=0`). Fixed in `gguf_runtime_impl.h` (qwen35moe MoE block): candidates are now every active
  expert that is not VRAM-resident (gated on the host tier having slots), the top-N by route count is
  selected, and only that selected share is pulled with `prefetch_host_expert(l, e)`.
  Result: the share is populated as intended (`[cpu-share] layer=0 experts=32 routes=56` at 50%) but it
  is a clear LOSS on this machine:
  | CPU_SHARE | warmup | prefill tok/s | decode tok/s |
  |---|---|---|---|
  | off | 1 | 190.0-193.4 | 39.37-39.48 |
  | 25 | 1 | 109.4-110.5 | 24.09-24.11 |
  | 50 | 1 | 72.4-73.0 | 21.00-21.02 |
  | 75 | 1 | 48.6-49.2 | 16.74-16.86 |
  | off | 3 | 193.5-194.2 | 39.42-39.55 |
  | 25 | 3 | 118.7-119.6 | 24.39-24.41 |
  With `--trace` the 25% run drops to 8.3/8.31 (tracing forces a stream sync per forward). The warmup-3
  rows prove it is not cold-cache disk reads: even with the host tier pre-populated, the per-layer
  `q35m_cpu_norm_event->synchronize()` + host expert matmul + H2D merge cost more than the GPU path it
  replaces, because the GPU is only ~40 tok/s and the CPU share stalls the whole pipeline rather than
  overlapping it. Decision: the path stays functional for explicit experiments but is documented as
  not-a-default; the CPU cores are better spent on the existing 4-thread prefetch pipeline
  (`kPrefetchThreads`) than on whole-expert compute.
  Implication for the plan: "use the CPU cores to help inference" does not mean whole-expert CPU MoE
  here. The lever for qwen35moe remains the 1260 per-layer route syncs (device-built slot table,
  plan section 2.1) and the 196.8 GB/s grouped gate/up kernel.
- **qwen3moe (E:\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf,
  30.7 GB experts, 84 layers, 128 experts top-10, EF=768) traced baseline (2026-12-26)**:
  14-token prompt, 16 decode tokens, ctx256, warmup 1: prefill **39.4** / decode **17.3** tok/s
  (cold start warmup 0: 7.53; warmup 2/4: 17.41/17.31 — the warmup-miss read dominates the first pass).
  Residency is partial by construction: experts 30.718 GB, vram 10.2 GB (cache_slots=3334,
  pinned_slots=1188), host_cache_slots=10752 = 84*128 (the whole expert set, 29.3 GiB budget).
  Decode trace (16 tokens): 15390 kernels, device **506.9 ms**, gaps **4514.6 ms** (90% idle),
  syncs 2752 (2 per layer per token: route D2H + `stream.synchronize()` at
  `gguf_runtime_impl.h:16559-16563`, next to the same pattern in qwen35moe), H2D 16163 copies /
  28.98 GB over the whole session, 12.63 GB / 9604 copies inside decode = 0.789 GB/token.
  Kernel breakdown (decode): `grouped_moe_gate_up_silu_r2_kernel` 206.84 ms (44.61 GB, 215.7 GB/s),
  `matmul_decode_kernel` 148.63 ms (34.86 GB, 234.5 GB/s), `grouped_moe_down_r2_kernel` 91.96 ms
  (27.40 GB, 298.0 GB/s), `route_topk_kernel` 13.07, `attention_gqa` 12.49, `matmul_f32_rowblock` 8.94,
  `grouped_moe_reduce` 6.03, rope/rmsnorm/kv_store ~15 ms.
  Root cause: the per-layer route D2H + `stream.synchronize()` on the main stream drains the queue, so
  all expert acquisition for the next layer (host-cache H2D + disk read on cold host misses) is
  serialized with the GPU rather than overlapped; that is the 4.5 s of gaps. Effective H2D bandwidth
  over the decode window is 2.52 GB/s while PCIe can do far more, so the gap is queue-drain latency
  plus synchronous host-tier reads, not raw copy bandwidth. `prefetch_launched=0` because the
  single-layer prefetch plan is superseded by each next `prefetch_active_experts(l, counts)` before
  its workers make progress. Warm host cache (warmup 4) does not fix it (17.31 vs 17.30).
  This is the same structural fix as qwen35moe (device-built slot table / active-only readiness,
  plan section 2.1), not a kernel tweak.
- **Trace accounting correction + real qwen35moe/qwen3moe wall split (2026-12-26)**. Two earlier
  numbers in this file were wrong and are corrected here:
  1. `kernel.gap_us` is **not additive**. Summing it double-counts overlapping kernel windows.
     Real wall clock for the 16-token decode is `16 / tok_s`. Measured: qwen35moe wall 422.6 ms with
     258.4 ms device (61%), qwen3moe wall 972.6 ms with 506.9 ms device (52%), gemma4 wall 169.2 ms
     with 131.6 ms device (78%). The earlier "gaps 1985 ms / 90% idle" claims were artifacts of
     summing `gap_us`; do not use that field as a wall-clock budget.
  2. `prefetch_launched`/`vram_prefetch_count` in the startup report are printed **before** any token
     is generated, so they are always 0 there and say nothing about whether prefetch worked.
- **qwen35moe: where the non-device time actually goes (host_us deltas from the trace)**. Decode
  transfers dominate the wall clock: 1611 ms of H2D and 720 ms of D2H (2331 of 2345 ms spanned),
  with only 14 ms inside `sync` events themselves. Per-token expert traffic is small
  (1.936 GB / 16 tokens = 0.121 GB/token, 3434 H2D copies), so this is **copy-issue latency, not
  bandwidth**: the 1200 decode D2H copies are the 64-byte route-id/weight pairs (2 per layer x 40
  layers x 15 steps), each followed by a `stream.synchronize()`. Every one of those drains the queue,
  so each of the ~2400 per-token expert H2Ds is issued and awaited serially instead of overlapping.
- **qwen35moe prediction warm: measured a no-op, reverted (2026-12-26)**. Implemented the gemma4
  pattern (remember each layer's last-token active set, pre-copy it on the copy stream before the
  router runs) and extended `WeightCache::prefetch_vram_experts` to work in shared-VRAM mode using
  free slots only (it previously returned early when `vram_shared_`, which is the mode qwen35moe
  uses). `ROCMINFER_RDNA2_MOE_DEBUG` proved why it cannot help: `[warm] layer=0 prev=64 vram=64
  host=0`, i.e. **every expert from the previous token is already VRAM-resident**, so there is
  nothing to prefetch. 64 (`layer 0`) falling to 38-48 on later layers is the whole story: the active
  set is already hot, and the misses are *first-touch* experts that no temporal prediction can
  anticipate. Decode stayed at 39.2-39.4 tok/s (identical to baseline), so the code was reverted.
- **qwen35moe eviction policy sweep**: `ROCMINFER_RDNA2_EXPERT_POLICY=lru` 39.46-39.54 vs default
  heat/least-stale 39.21-39.32 tok/s - within noise (+0.5%). Not a lever.
- Implication: for qwen35moe/qwen3moe the fix is **not** prediction and **not** eviction policy. It is
  removing the per-layer route D2H + `stream.synchronize()`, which requires the route ids to stay on
  the device (device-built slot table / active-only readiness, plan section 2.1). That is blocked on
  the kernel side: the grouped MoE kernels take a host-built `wg/wu/wd` pointer array plus
  `counts/offsets`, and `moe_group_routes_f32` (which builds exactly those on the device from a slot
  table) is only wired into the fully-resident `run_grouped_moe_device` path.
- **CORRECTION to the transfer magnitude above (2026-12-26)**: the trace's `host_us` field does not
  run at 1:1 with wall clock. Decode spans measured from `host_us` deltas are 5.5-5.6x the wall clock
  derived from tok/s, consistently: qwen35moe 2345 ms vs 422.6 ms (5.55x), qwen3moe 5385 ms vs 972.6 ms
  (5.54x), qwen4exp 2638 ms vs 471.6 ms (5.59x). So the *proportions* are valid but the absolute
  milliseconds are not: divide by 5.55 to get wall time. Restated in wall-clock terms for qwen35moe:
  ~290 ms H2D + ~130 ms D2H out of 422.6 ms decode, and the 1200 route D2H copies work out to
  ~108 us each including the `stream.synchronize()` that follows, i.e. ~130 ms/token-batch of pure
  per-copy latency. That is a WDDM per-copy latency problem, not a bandwidth problem (1.94 GB over
  290 ms is only 6.7 GB/s, far below what PCIe 4.0 x16 sustains).
- **Root-cause note that makes the next lever explicit**: `WeightCache::pipelined_copy`
  (`gguf_runtime_impl.h:2212-2232`) issues the H2D on the copy stream and then *immediately* does
  `stream_.wait_event(*ev)` on the main stream, so the copy never overlaps the GPU. That is why
  `ROCMINFER_RDNA2_COPY_STREAM=1` measured 39.20 vs 39.31 tok/s (no change): the pipeline is a
  pipeline in name only. Overlap requires deferring that wait to the point of first use, which for
  qwen35moe's host-built MoE batch means pre-copying the *next* layer's experts while the current
  layer's kernels run.
- **qwen4exp (E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf, 48 layers, hidden 2560, hc_streams 4,
  hc_rank 320, gdn 36 / qsa 12) traced baseline (2026-12-26)**: first untouched family now measured.
  14-token prompt, 16 decode tokens, ctx256, warmup 1: prefill **39.4** / decode **33.93** tok/s.
  Wall 471.6 ms for 16 tokens with device **544.6 ms** (`--trace` inflates the device span by forcing
  a per-forward sync; untraced decode is the 33.93 number). Experts 34.67 GB vs 9.5 GiB vram budget ->
  streaming; embedding 29.58 GB (bpw_embd 4.49) is the single largest tensor group.
  Decode kernels: `matmul_decode_kernel` 235.80 ms (76.45 GB, **324.2 GB/s** - the best decode GEMM
  bandwidth measured on this card so far), `grouped_moe_gate_up_silu_r2_kernel` 83.30 ms (18.26 GB,
  **219.2 GB/s**), `grouped_moe_down_r2_kernel` 56.12 ms (14.25 GB, 254.0 GB/s),
  `matmul_q51_short_kernel` 32.32 ms (7.08 GB, 219.1), `matmul_f32_rowblock_kernel` 27.77 ms (6.41 GB,
  230.7), `qwen4_gdn_recurrent_norm` 17.96 ms (6.93 GB, **385.8 GB/s** - at the achievable ceiling),
  `fused_gate_up_silu` 17.79 ms (282.7), `qwen4_hc_read_combine` 18.46 ms, `qwen4_group_rmsnorm` 12.99 ms,
  `route_topk_kernel` 11.01 ms, `fused_down_scatter` 10.38 ms.
  Ops: `linear.ggml` 295.9 ms, `qwen4.moe_gate_up_silu` 83.3, `qwen4.moe_down_scatter` 56.1,
  `qwen4.gdn_recurrent_norm` 18.0, `qwen4.shared_gate_up_silu` 17.8.
  Transfers: H2D 7652 calls / 13.36 GB, D2H 1568 / 0.2 MB, 1600 syncs across the session.
  Note `grouped_moe_gate_up_silu_r2_kernel` is again the weakest MoE kernel (219.2 GB/s vs 324.2 for
  the decode GEMM), the same shared bottleneck seen in qwen35moe (196.8), qwen3moe (215.7) and
  gemma4's IQ2_XS gate_up (184.3).
- **deepseek2 (E:\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf, 64 experts, MLA) traced baseline
  (2026-12-26)**: 14-token prompt, 16 decode tokens, ctx256, warmup 1: prefill **212.5** / decode
  **103.26** tok/s. Experts 9.53 GB fit in VRAM (experts_gb 9.527, cache_budget ~9.7 GiB) so this
  family is resident, unlike the 4 streaming MoE families above. Decode trace: device 235.7 ms,
  gaps 56.3 ms, 116 syncs, H2D 1826 calls / 9.53 GB (all session), D2H 84.
  Kernels: `grouped_moe_gate_up_silu_r2_kernel` 68.46 ms (15.19 GB, **221.9 GB/s**),
  `matmul_decode_kernel` 44.18 ms (11.97 GB, 270.9), `grouped_moe_down_r2_kernel` 34.89 ms
  (11.61 GB, **332.8 GB/s**), `fused_gate_up_silu` 21.73 ms (233.1), `mla_attention_kernel` 20.27 ms,
  `fused_down_scatter` 17.16 ms (**179.1 GB/s** - lowest of any kernel measured),
  `mla_absorb_q4k` 12.63, `mla_v_q4k_batched` 6.94.
  Ops: `qwen4.moe_gate_up_silu` 68.5, `linear.ggml` 45.7, `qwen4.moe_down_scatter` 34.9,
  `ds2.shared_gate_up_silu` 21.7, `ggml.mla_attention` 20.3, `ds2.shared_down_add` 17.2,
  `ggml.mla_absorb_q4k` 12.6, `ggml.mla_v` 6.9.
  Two family-specific gaps stand out: (a) the grouped gate/up kernel again runs at ~222 GB/s while
  the down kernel on the same layer hits 333 GB/s, and (b) `fused_down_scatter_kernel` (the shared
  expert down projection) runs at 179 GB/s. The MLA attention path is ~40 ms of the 236 ms device
  time (`mla_attention` 20.3 + `mla_absorb_q4k` 12.6 + `mla_v` 6.9).
- **Cross-family kernel ranking now established from 6 traced families**: `grouped_moe_gate_up_*_r2_kernel`
  is the lowest-bandwidth kernel in every MoE family (gemma4 184.3 GB/s IQ2_XS, qwen35moe 196.8 Q4_K,
  qwen3moe 215.7 Q4_K, qwen4exp 219.2, deepseek2 221.9), while the matching down kernel on the same
  layers runs 254-333 GB/s and the decode GEMM runs 271-348 GB/s. Fixing the gate/up kernel's decode
  layout is the single highest-leverage cross-family change left; it is a kernel-level change in
  `grouped_gate_up_r2_kernel` (src/ops/ggml_ops.hip), not a per-family dispatch tweak.
- **Second-run numbers are noisy on the streaming MoE families (2026-12-26)**: repeating the same
  command gives qwen35moe 39.13 / 36.31 tok/s (was 39.13-39.40), qwen4exp 36.91-37.04 (was 33.93),
  deepseek2 110.07-111.82 (was 103.26). The spread is up to ~8% on a single run; per-family
  acceptance needs >=3 runs and medians, not a single measurement. The qwen4exp and deepseek2
  baselines above should be read as ~34-37 and ~103-112 tok/s respectively.
- **Reverted the shared-VRAM prefetch extension (2026-12-26)**: `prefetch_vram_experts` had been
  changed to work when `vram_shared_` (free slots only, non-blocking event check). The
  `[warm] prev=64 vram=64 host=0` result showed there is nothing to prefetch, so the change was
  reverted to keep the shared path untouched. `ctest` 11/11 after the revert.
- **Split gate/up kernel attempt: implemented with a Planes template parameter, then rejected on
  correctness (2026-12-26)**. This acted on the cross-family bottleneck above. Work done:
  `grouped_gate_up_r2_kernel` got a fourth template parameter `Planes` (2 = merged gate+up as
  today, 1 = single plane writing the raw projection), with every decode branch (Block64, Nvfp4,
  Block256, Block32, dense fallback) and the epilogue guarded by `if constexpr (Planes == 2)`, and
  `launch_grouped_gate_up_impl` / `grouped_moe_gate_up_impl_f32` threaded the parameter through.
  A private `grouped_moe_gate_up_silu_f32` variant then ran the single-plane kernel twice (gate into
  `out`, up into a cached device scratch) and fused `silu_mul`, gated by
  `ROCMINFER_RDNA2_MOE_SPLIT_GATE_UP=1`. It compiled clean and ran.
  Result: **wrong output**. Same prompt/config, 16 tokens:
  | path | output token ids |
  |---|---|
  | merged (baseline) | `271 248068 198 8160 579 264 7047 1817 25 271 16 13 220 2972 2014 53983` |
  | split (opt-in) | `118090 96184 198 198 198 198 198 198 198 198 198 198 ...` (degenerates) |
  and speed was unchanged (39.20-39.39 vs 39.26-39.45 tok/s), so the second launch plus the
  `silu_mul` pass cancel the saved unpack work at these batch sizes. Rejected and the caller was
  removed; the `Planes` parameter is retained in the kernel (both instantiations compile and the
  merged one is bit-identical to before - verified ids above) but nothing calls `Planes == 1`.
  Suspected cause of the mismatch, recorded for whoever retries: the merged kernel accumulates
  gate and up for the same row in one pass and the reduce uses `warp_sum_32` per accumulator; a
  single-plane launch changes the LDS staging path (`s_x` staging is shared between the two planes
  via the `NT > 1` branch) so prefill rows can read a strip staged by the other plane's iteration.
  A retry should stage activations per plane or bypass LDS for the single-plane case.
  Verified after removal: qwen35moe 39.33-39.44 tok/s with the baseline ids above; deepseek2
  111.52-111.60 tok/s; `ctest` 11/11.
- **Split gate/up kernel LANDED, bit-identical, -10% to -12% on the kernel (2026-12-26)**. This is
  the cross-family bottleneck above, fixed.
  What was wrong in the two earlier rejected attempts, in order:
  1. First attempt reused `grouped_moe_down_f32`, which addresses activations by *route*
     (`x + route * x_stride`) while the gate/up kernel addresses by token via `x_row_ids`. At
     decode `x_tokens == 1` so every route aliased token 0. Rejected before shipping.
  2. Second attempt added the `Planes` template parameter correctly but sized the scratch buffer
     with `x_tokens * out_stride`. The kernel writes to `out + route * out_stride + row`, where
     `route` spans the *route* space (up to `n_experts * max_count`), not the token space, so
     decode under-allocated by the top-k factor: corrupt tokens, then a hard crash once the bad
     size was partially fixed. Both symptoms were buffer sizing, not the kernel math.
  3. Final version sizes the scratch by `n_experts * max_count * out_stride` (the conservative
     host-known route bound) and takes `counts` only as a device pointer (dereferencing it on the
     host was the crash).
  Implementation: `grouped_gate_up_r2_kernel<Type, NT, Act, Planes>` with `Planes == 1` = single
  plane writing the raw projection, `Planes == 2` = merged (unchanged default); every decode
  branch (Block64, Nvfp4, Block256, Block32, dense fallback) and the epilogue are guarded with
  `if constexpr`. The split entry point runs the single-plane kernel twice (gate into `out`, up
  into a cached device scratch) and fuses `silu_mul`. Opt-in: `ROCMINFER_RDNA2_MOE_SPLIT_GATE_UP=1`.
  **Correctness (16 tokens, same prompt, both models):** output token ids are identical between
  the merged and split paths, all 3 runs each:
  - qwen35moe: `271 248068 198 8160 579 264 7047 1817 25 271 16 13 220 2972 2014 53983`
  - deepseek2: `185 185 32 1699 317 274 3940 280 245 2043 344 317 1435 14658 11 1477`
  **Performance (3 runs per config, medians):**
  | family | config | prefill tok/s | decode tok/s |
  |---|---|---|---|
  | qwen35moe | merged | 192.8 | 39.26 |
  | qwen35moe | split | 202.7 | 39.06 |
  | deepseek2 | merged | 219.6 | 111.65 |
  | deepseek2 | split | 239.8 | 114.13 |
  So prefill +5.1% (qwen35moe) and +9.2% (deepseek2); decode +2.2% on deepseek2 and flat on
  qwen35moe (39.26 -> 39.06 is inside the documented ~8% single-run spread, so decode is "no
  change" rather than a regression).
  **Traced kernel evidence (decode phase):**
  | family | kernel ms merged | kernel ms split | delta |
  |---|---|---|---|
  | qwen35moe | 57.59 | 51.76 | **-10.1%** |
  | deepseek2 | 68.46 | 60.26 | **-12.0%** |
  with `silu_mul_kernel` costing 0.39 ms (qwen35moe) / 0.28 ms (deepseek2), i.e. about 7% of what
  the split saves. Total decode device time: qwen35moe 258.4 -> 252.6 ms (-2.2%), deepseek2
  235.7 -> 227.9 ms (-3.3%).
  Note on the trace's GB/s column: the split runs the kernel twice so the summed `read_bytes`
  doubles while the summed duration does not, which is why the reported aggregate jumps to
  438-504 GB/s. Per launch the traffic is unchanged; the win is that the single-plane launch has
  half the unpack work and register pressure, so the two launches together finish sooner than the
  merged one.
  This is the first MoE optimization that has actually landed on this project. It is opt-in for now
  because it needs the wider >=3-run acceptance on more families before becoming a default.
- **qwen35 dense crash fixed (2026-12-26)**: `qwen35d_forward_chunk` and `dense_forward_chunk` read- **qwen35 dense crash fixed (2026-12-26)**: `qwen35d_forward_chunk` and `dense_forward_chunk` read `decode_pos_dev`/`decode_pos_host`/`decode_token_dev`/`decode_token_host`, but those were allocated only inside the dense family init (`src/families/dense/forward.cpp`). qwen35 therefore did `memcpy(nullptr, ...)` on its first attention layer (layer 3, the first non-recurrent one) -> 0xC0000005. Fixed by allocating them once in shared runtime init (`gguf_runtime_impl.h`, beside `pos_dev`) and guarding the dense-init copies. Verified: `E:\Qwen3.5-9B-Q4_K_M.gguf` 64/16 ctx256 runs again at prefill 92.8 / decode 48.46 (baseline was 48.75).

- Pure ROCm / no dequant: ctests 11/11 pass incl `pure_rocm`. Flowcharts: `docs/FAMILY_FLOWCHARTS.md`.

## 1) Research (decisions, from rdna2ref MDs)
- MoE tiering (MOE_EXPERT_TIER_RESEARCH.md): **active experts in VRAM, warm in pinned RAM, cold on disk/mmap**. Per-layer VRAM quota; admission/hysteresis (decayed LFU / least-stale for shared windows), NOT plain LRU. No routing change (top-k authoritative). Prefetch only when it helps; overlap. BPW-aware budgeting. ReBAR/host-visible pinned RAM.
- RDNA2 kernels (ARXIV_RDNA2_OPTIMIZATION_PLAN.md): weight-only quant GEMV/GEMM, attention (FlashDecoding/GQA/KV quant), fused norms/rope, wave32-friendly shapes.
- Adaptive (adaptive_self_improving_inference_engine_architecture.md, except �15): observe real routing -> MDBX hot profile (per model fingerprint) -> MERM/URIM drives residency/prefetch; ARLS/IVAC/KIAE gated by evidence.
- Veltra learnings (evidence): dense parts (norm/qkv/o/router/shared) stay dense; only active experts executed; router batched; 1 bulk gate+up + 1 bulk down; VRAM residency budget with CPU/RAM fallback per expert; no per-expert sync.


- **Prefill measurement and attention dispatch fix (2026-12-26)**. Added `--prompt-file FILE` to
  `tools/run.cpp`; short 14-token prompts were proven to measure cold expert/weight loading rather
  than steady prefill. On qwen3moe, a 3806-token prompt with `--context 4096 --chunk 4096` exposed
  a dispatch bug: `attention_gqa_f32` selected `attention_gqa_grouped_kernel` for q_per_kv == 8
  before the tiled prefill kernel. qwen3moe is 32 Q heads / 4 KV heads, so its prefill was using
  the decode-shaped path. Changed the grouped condition from `tokens >= 8` to `tokens < 8` for
  that branch; the existing `attention_gqa_prefill_kernel` now handles wide prefill.
  Evidence: qwen3moe long-prompt device time fell **42,717.9 -> 6,682.1 ms**; the trace changed
  from `attention_gqa_grouped_kernel` to `attention_gqa_prefill_kernel` (1,539.5 ms attention,
  2,503.78 GB read at 1,626 GB/s), and measured prefill rose **190.8 -> 258.2 tok/s** at 4096
  rows. The run completed with the generated output and `ctest` remained **11/11 passed**.

- **Qwen4 chunk experiment rejected (2026-12-26)**. Qwen4's family initializer at
  `src/families/qwen4exp/forward.cpp:224` intentionally clamps `chunk_capacity` to 1024. Removing
  that cap was tested, but the first larger batch failed even with `--tokens 0` (prefill-only):
  at T=1280, layer 2 returned router sentinel `2147483647` (`qwen4 route id out of range`), while
  T=1024 completed. The cap is restored; no unsafe uncapped path shipped. This is a real next
  kernel bug: find the first non-finite Qwen4 router-logit source before widening the batch.

- **Qwen3.8 Flash variant assessment (2026-12-26)**. The local E: drive contains two standalone
  qwen4exp files, not one model at two BPWs:
  - `Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf`: 320 experts, top-10, **bpw_total 4.07009**;
    3806-token prefill median **116.1 tok/s** at safe chunk 1024; single-stream decode median
    **36.06 tok/s** (ids `271 0 0 ...`).
  - `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS.gguf`: 512 experts, top-10, **bpw_total 3.42838**;
    long prefill completed at **83.2 tok/s** median at chunk 1024. Its short decode route path
    still emits the router sentinel and is not an accepted correctness/performance result.
  `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` is a companion/MTP file, not a standalone model.
  These must not be compared as the same topology or BPW point.

- **Reference comparison correction (2026-12-26)**. The checked-in Veltra source reports Qwen4-35B-A3B
  **32.88 tok/s single-stream** and **74.9 tok/s offline 16-stream**; its Qwen3.6 `pp512` result
  is **188.07 tok/s**. Therefore the 75.5 number is a batched/offline decode comparison, not a
  single-stream Qwen4 baseline. Our TI qwen4exp single-stream decode measured 36.06 tok/s, but
  prefill remains below target and the Qwen4 wide-batch loader/kernel path is not finished.


- **Qwen4 wide-prefill root cause isolated, fix not yet shipped (2026-12-26)**. Removing the
  family-local 1024-row guard was tested with `--tokens 0` (prefill-only), so the failure is not
  decode. At `T=1280`, layer 2 router logits had 95,360 NaNs beginning at token 982 and
  `route_topk` returned its no-candidate sentinel `2147483647`. Stage checks localized the first
  bad stage to **layer 1 MoE `ffn_out`**; layer 1 attention/GDN/HC outputs and router inputs were
  finite, and the NaN propagated through `hc_ffn_post` into layer 2. Setting
  `ROCMINFER_RDNA2_NO_GROUPED_MOE=1` and also disabling fused MoE did not make the wide run
  correct, so this is a common Qwen4 wide expert-output/scatter or route-workspace issue, not a
  simple grouped-kernel branch. The 1024 cap is restored. No unsafe wide path shipped.

- **Qwen4 MTP decode experiment rejected (2026-12-26)**. The available
  `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` companion was tested with draft sizes 2, 4 and 6;
  every run failed `qwen4 mtp route id out of range`. It is not counted as a speed result or a
  decode fix. The MTP route buffer/embedded block needs the same route validation work before it
  can amortize single-token expert dispatch.


- **Adversarial GEMM research decision: grouped GEMM redesign, not another tile knob (2026-12-26)**.
  User requested an arXiv/Krakens review focused only on the GEMM handling problem. The evidence
  agrees across the current traces, `C:\Users\rr\Desktop\krakens\docs`, and the papers:

  **Measured problem:** Qwen4 long prefill's dominant kernels are only `14.7 GB/s`
  (`matmul_tile64x128`, 8.10 s), `24.8 GB/s` (grouped gate/up, 7.55 s), and `24.2 GB/s`
  (grouped down, 3.81 s), while Qwen4 decode GEMMs reach `220-325 GB/s`. Therefore prefill is
  not primarily a PCIe claim or a missing MFMA opcode; the prefill GEMM shapes are not being
  presented with enough reusable M rows / expert-major work. The Krakens dossier independently
  measured that row-blocking variants lose and that the Q4_K dot/unpack is the dominant removable
  microkernel cost; its RDNA2 review explicitly says instruction-level gains require batching rows,
  not a different opcode for one row.

  **Relevant research:**
  - CascadeEP, arXiv:2609.33252, *Asynchronous Expert Execution for MoE Prefill under Attention
    Imbalance*: streamFFN accumulates ready expert tokens to a profiled launch threshold, packs
    rows expert-major aligned to the GEMM tile, runs grouped FFN, and preserves an inverse route
    map. The directly portable part is thresholded expert-major packing plus grouped GEMM; its
    distributed EP/OEWF machinery is out of scope on one GPU.
  - llama.cpp GPU-resident expert-cache work (#29887/#29949, documented in
    `krakens/docs/RESEARCH-REFERENCES.md`): move route/LRU decision and slot fill to the device,
    use stable slot IDs in the expert matmul, and avoid host route round trips. Equal-budget
    evidence favored device-side decision/copy over host scheduling.
  - SSD-LLaMA, arXiv:2609.18110: aligned per-(layer,expert) records/one large aligned read can
    remove per-expert cold-read overhead, but it does not solve the current low GEMM utilization
    by itself.
  - SeqMoE, arXiv:2609.12978 and FATE/pre-attention prediction (documented in Krakens):
    deadline-aware lookahead helps staging only when the GEMM path can consume staged work; it is
    not the first fix for a 14-25 GB/s prefill kernel.

  **Current code gap:** RocmInfer already has the important primitives:
  `moe_group_routes_f32` (`src/ops/ggml_ops.hip:10016`), device counts/offsets/token routes,
  a device expert slot table, and grouped gate/up/down kernels. But `run_grouped_moe_device`
  is gated by `moe_layer_device_ready`, which requires the whole expert layer resident.
  Qwen4's normal partial-residency path instead performs D2H route readback, host sorting,
  per-expert `cache->acquire()`, and generic `linear()` calls. This is exactly why the device
  grouped GEMM is absent when it is needed most.

  **One focused implementation:** extend the existing device grouped-GEMM path to partial
  residency with a bounded active-expert staging window:
  1. keep a stable device slot table for resident experts;
  2. route and count on device;
  3. identify active misses and stage them into reserved slots in expert-major batches;
  4. upload only the active slot-table entries/metadata, not route IDs to the host;
  5. run existing grouped gate/up and down kernels over aligned expert-major token groups;
  6. scatter through the existing inverse `token_routes` map;
  7. retain a correctness fallback only for a staging miss, never for the whole layer.
  The first version may serialize the active-miss fill, but it must eliminate the per-expert host
  loop and expose the real grouped GEMM shape. Do not touch MTP, lossy routing, or speculative
  decoding in this phase.

  **Acceptance gate before any speed claim:** Qwen4 TI and qwen3moe, three runs each; greedy IDs
  identical to the current path; trace must show no per-expert host route D2H for the grouped path,
  grouped gate/up/down kernel rows and bandwidth, H2D bytes/transfers, and sync count. Reject if
  correctness changes or if grouped GEMM does not improve the measured prefill kernel bandwidth.

## 1b) Adversarial debate conclusion (2026-12-26, 3 analysts: Veltra-dense / Tiering-prediction / Skeptic)

Consensus (all 3 agree, evidence-backed):
1. **Parity first, then beat.** gemma4 88.95-100.9 tg vs llama.cpp 92.25 tg (256 ctx) is parity-to-3%-behind; qwen35 dense is +24.7% ahead. Claim "faster than any solution" must be proven per family with traced A/B, not asserted.
2. **The remaining gemma4 decode gap is kernel efficiency, not syncs.** Syncs/transfers are now 30/16 tok (down from 480/1380). Effective expert bandwidth is 62.3 GB/s vs 322 GB/s achievable; 8.70 GB of expert bytes per 16 tokens should take 27 ms, we spend 139.6 ms. Top ops: `linear.ggml` 71.7 ms (51.4%), grouped `moe_gate_up_geglu` 24.2 ms, `moe_down` 16.3 ms, dense `gate_up_geglu` 12.4 ms.
3. **Veltra's selection tricks are out of bounds** under our "top-k routing authoritative" rule: `--moe-k` (KL 0.035 / 92.89% same token at k=6), `--apex` top-5, shadow experts (Veltra's own gate failed: KL 0.0383 at 5.48 reads vs 0.0350 at 6.00), screened head. Lossy = opt-in only, gated by IVAC/KL checks, never default.
4. **Lossless structural ideas to port (learnings, no code copy):**
   - One activation-quant producer per layer shared by q/k/v/gate/up (Veltra `apex_quant_row`; our `ROCMINFER_RDNA2_DOT4` gate is env-only and blocked on Q2_K/Q3_K/Q4_K by `ggml_i8_type_supported`).
   - Active-expert-only grouped launch (`grid.y = active_experts`, not E; skip zero-count CTAs / `max_count` ladder).
   - Shared expert co-scheduled as one more job in the same launch, gated by a router dot.
   - Score-ordered prefetch / predicted-active prewarm (already have `gemma4_prev_active_` + `adaptive_expert_priority`); router score never drops an expert.
   - Expert-index / address order for locality and deterministic combine (already in `grouped_moe_reduce_f32` route order); mirror Veltra `ex_hits`/`uniq` audit counters into our trace.
5. **Tiering/prediction is the binding constraint only when the model exceeds 12 GB VRAM.** At full residency it is vacuous. Proven when over-budget: DS41 2 GiB cache = 121.5 s prefill + 1.84 s/tok, 17.4 GB H2D in 17,431 copies, 124 syncs; mmap 0.064 GB/s vs unbuffered 1.856 GB/s; speculative VRAM copies regress (28.58 vs 32.56 tok/s warm; 4.38 vs 9.10 cold). ReBAR host reads 27.1 GB/s vs VRAM 322 GB/s -> pinned RAM is staging only.
6. **What to build for tiers (when over-budget):**
   - VRAM: dense priority (head/norms/router/shared) -> KV/workspace -> experts; BPW-aware (`bpw_experts/other/embd` already computed); per-layer quota by marginal gain/byte; kill the `vram_shared_` collapse fallback (it disables pins and prefetch).
   - RAM: move host cache from 30 GiB pinned slabs to pageable `VirtualAlloc`, pin only staging ring + <=2 GiB hot subset; host budget = TotalPhys - 6 GiB OS floor - ~1 GiB fixed.
   - Replacement: decayed-LFU (halve every 256 tokens) + LRU tie + `admit_margin=2` + claims cap + non-evicting staging scratch; never evict a slot in the current lookup set; Least-Stale for prefill windows/shared pool.
   - Prediction drives: warm-start at load (top-N per layer from sidecar), host-tier readahead during current-layer compute, demand-miss ordering (score x rows / bytes, coalesced by shard offset) — **never** speculative VRAM copies (measured regression).
   - Sidecar JSON (per content fingerprint, not path): schema_version, model_fingerprint (content hash), arch, quant{bpw_experts,bpw_other,bpw_embd,layer_expert_bytes[]}, experts{per_layer:{count[E] decayed,last_tick[E],hits[E],misses[E],transitions{e:{e2:count}},protected[E]}}, cache{vram_quota[],host_quota[],resident_at_save[]}, tasks[{task,confidence,steps,expert_usage[layer][E],decode_tok_s,hit_vram,hit_host,disk_bytes}], engram{layer,rows_per_token,page_cache_policy,hot_pages[]}.
   - Known sidecar loop defects to fix first: `load_hot` copies only metadata/scalars and never `tasks`; `save_json` omits `expert_usage`; `load_json` never parses tasks; `finalize()` never called; routing recorded with scores=nullptr and top-k only; fingerprint is the file path; URIM budgets hardcoded 12/32/256 GiB.
   - Engram: never resident; engine-owned bounded 4 KB page cache (DS41 128-256 MiB, Qwen4 64-128 MiB, 8-way LRU) fed by aligned unbuffered reads; prefetch every row id per chunk as soon as token ids are known (deterministic from token + prior 3 ids); optional Qwen4 full-RAM mode; rows unmodified (no dequant).
   - RISC-V role (deterministic RV32I, NOT a numerical oracle): offline policy replay only. Record routing to a flat binary trace (fingerprint, L, E, blob bytes, slots; tick, layer, phase, K, ids, f16 scores). Compile policy kernel (decayed-LFU/Least-Stale/margin/quotas/Markov scoring) to rv32i, replay in the interpreter, cross-check bit-exact against C++ policy, sweep half-life/margin/weights in ms. Never on the inference path.
7. **Ranked next steps (all 3 reconciled):**
   1. Prefill chunk sweep + weight-reread fix (gemma4 pp 134 vs llama 51.9 at 256? re-measure at 512/2048; trace shows `matmul_tile8_128_kernel` 103 ms/200 = prefill dominant).
   2. Grouped decode kernel efficiency (wave32 VGPR/occupancy, active-only grid, fused gate+up+act epilogue, one activation quant plane per layer default-on where formats support it). Acceptance: kernel ms -20%, correctness vs reference, before/after trace.
   3. Sidecar round-trip + warm-start (content fingerprint, serialize/parse expert_usage/transitions/protected, finalize at shutdown, pass router scores, fix load_hot, task-conditioned profiles).
   4. Host tier rebuild + mmap path replacement (pageable arenas, unbuffered aligned reads, 4 KB engram page cache, per-chunk row prefetch, remove speculative VRAM copies).
   5. RISC-V replay harness for policy tuning + regression tests for qwen35 decode_pos and all family forwards.

## 2) Implementation (engine, in order)
1. **Active-only dev-routed MoE (fix root cause)**
   - Make slot table / readiness support partial residency: mark ready when selected active experts are resident; fill slot table for resident experts; reject/refresh only on missing selected expert.
   - In fallback: after determining active experts, prefetch/promote them to VRAM, refresh slot table, use device-grouped path (no host sync). Keep safe fallback only for missing-selected-expert case.
   - Record hit/miss/transfer into MERM/MDBX; load hot profile on start.
2. **Streaming tiers (MOE + dense)**
   - VRAM = active cache, RAM = warm pinned, disk = cold mmap. Dense: stream slices when over VRAM (already works) + tune prefetch.
   - MoE: prefetch predicted/active experts; never evict in-use; BPW/size-aware.
3. **Instrumentation (sherlock-it, always on/CLI flag)**
   - per-op/kernel: device/idle/host, launches, grid/block, bytes, sync/transfer counts, expert residency/hit/miss.

## 3) Per-family work (after 2.1 lands)
For each family (gemma4 dense+moe, qwen35 dense, qwen35moe, qwen3moe, qwen4exp, deepseek2/4, k2, laguna, flint, hy4, inkling2):
- Baseline traced (pp64, tg16, 512, 4096) + llama.cpp A/B.
- Map to RDNA2 kernels (gemm shape/bpw/attention/norm/rope/moe).
- Apply family-specific fixes (no generic regression), verify correctness + before/after.
- Gemma first (user priority): fix sync/gap (2.1), then attention/prefill shapes, then dense gemma.

## Verification gate
- `ctest --test-dir build --output-on-failure` green.
- Before/after traced tok/s + gap/sync/transfer evidence per change.
- No dequantized weights; pure ROCm/HIP.

## 2026-12-26 proper-fix plan (Qwen4 TI only, one process at a time)

### Test rule
- ONE model at a time, ONE process at a time. No parallel runs, no looped multi-run batches.
- Qwen4 TI only until prefill/decode are fixed: `E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf` (qwen4exp, 320 experts top-10, 48 layers, bpw_total 4.07009, experts_gb 34.6685, other_gb 2.71633, embd_gb 29.5793).

### New measured findings
- **Pinned-host OOM / reload cause**: default host expert cache was `min(avail-8GB, 30GB)` pinned (`src/runtime/gguf_runtime_impl.h`), which exhausted pinned RAM on 48GB Windows/WDDM and produced `hipHostMalloc hipErrorOutOfMemory` during repeated runs. Changed default cap to 8GB; `--host-mib` overrides for measured runs.
- **Clean baseline after cap** (one process, `--host-mib 4096`): `prefill 19.0 tok/s  decode 31.34 tok/s` (ids `271 0 0...`). Lower decode than 37 tok/s confirms residency/reload sensitivity.
- **tile2 opt-in A/B** (`ROCMINFER_RDNA2_TILE2_PREFILL=1`, same settings, one process): `prefill 18.6 tok/s  decode 31.57 tok/s` (same ids). No win/inconclusive; do not promote. The 9..24-token Block256 decode-dispatch defect remains a real target but tile2 kernel/dispatch shape needs a measured parity+bandwidth proof before landing.
- **Reload evidence (Qwen4 TI traces):** long prefill 179.3 GB H2D / 86,307 transfers / 1,726 syncs / 54.5s host span vs 26.35s device; decode (16 tok) 3.16 GB H2D / 2,830 transfers / 1,500 syncs / 2.43s host span vs 0.55s device kernels. The GPU GEMMs are 220-325 GB/s on decode; wall time is dominated by staging/sync.

### What must NOT be reloaded
| Component | Size (Qwen4 TI) | Rule |
|---|---:|---|
| Dense/shared per-token (norms, QKV/O, router, HC/GDN/QSA projections, shared expert) | 2.72 GB | Always resident in VRAM. Never stage per token. |
| Routed experts | 34.67 GB total, top-10/320 active per layer/token | Load/stage only active experts. No reload of non-selected experts. Keep active set in stable VRAM slots; evict only when slot pressure proves it. |
| Token embedding + PLE table | 29.58 GB (PLE 320,001,536 rows) | Memory-map; fetch only needed rows/PLE n-gram rows. Never copy whole table into pinned host cache/VRAM. |
| KV/recurrent state | context-dependent | Keep hot in VRAM; page/stream only past budget. Never reload unchanged state. |
| Route metadata | tiny | Build on device; no per-layer D2H route readback/sync on grouped path. |

### Proper fix sequence (one model at a time)
1. **Residency boundary (core):** pin `other_gb` dense/shared tensors resident; separate them from expert cache accounting. Verify zero H2D for dense weights after init.
2. **Active-expert-only MoE:** extend device grouped GEMM path to partial residency (stable slot table, device route counts/offsets, stage only missing active experts, upload only active slot-table entries). Remove per-expert host `acquire()` + per-layer route D2H/sync from the hot path; fallback only on actual staging miss.
3. **Expert staging efficiency:** coalesce active-miss reads by `(layer,expert)`; reuse resident slots across tokens/layers when expert remains active; avoid re-copying experts already in VRAM. Measure H2D bytes/transfers per generated token.
4. **Prefill GEMM:** after residency is fixed, A/B the narrow Block256 dispatch (tile2/tile4s/grouped packed GEMM) with trace proof (`matmul_tile2_kernel`/new kernel name, bandwidth, identical IDs). Do not promote on noisy runs.
5. **Prefix/KV reuse (borrowed from NeuralSplice same-worker result):** exact prefix-block reuse keyed by model fingerprint + token IDs to skip dense+expert recompute/reload for cached prefixes.
6. **Decode path:** same active-expert residency rules; no route sync/D2H except debug; target decode device+host gap.

### Acceptance gates (Qwen4 TI)
- Correctness: greedy token IDs identical to baseline for fixed prompt/seed/settings.
- Prefill: 3-run median, long prompt (3806 tok) and short prompt; report tok/s, H2D GB, transfer count, sync count, top kernels ms/GB/s.
- Decode: 3-run median, report tok/s, H2D bytes/token, syncs/token, active experts/layer.
- Memory: no hipHostMalloc OOM; host pinned cache <= configured `--host-mib`; VRAM within budget.
- Targets remain: prefill >2000 tok/s, decode >200 tok/s (current 116.1 / 36.1).

### Post-8GB-cap trace (Qwen4 TI, 14+8, one process, default 8GB host)
- `prefill 31.4 tok/s decode 34.24 tok/s`
- prefill: device 224.1ms, host 3374.3ms, sync 150, H2D 8.818GB/3862, D2H 0.000GB/96. Top: matmul_decode_kernel 118.0ms 94.7GB/s; grouped_gate_up 44.7ms 163.2GB/s; grouped_down 27.1ms 205.1GB/s.
- decode: device 255.5ms, host 1144.8ms, sync 700, H2D 1.643GB/1385, D2H 0.000GB/686. Top: matmul_decode_kernel 109.9ms 324.7GB/s; grouped_gate_up 38.6ms 221.0GB/s; grouped_down 26.0ms 255.6GB/s.
- Interpretation: kernel bandwidth is mostly healthy on decode (220-376 GB/s for main kernels, low for small HC kernels) but 205MB/token H2D and 700 syncs/8 tokens prove active-expert reload/staging + route sync remain dominant. Next code fix is active-expert-only resident slot table + device route grouping with no per-layer D2H; keep dense/embd-row/PLE-row boundary as above.

### Device-grouped MoE attempt (Qwen4 TI, opt-in, NOT working)
- Added `configure_device_moe()` in Qwen4 init and an opt-in `ROCMINFER_RDNA2_DEVICE_MOE=1` attempt in `qwen4_forward_chunk()` to use `moe_prepare_active_slot_table()` + `run_grouped_moe_device()` (device route grouping, active-slot table).
- Result: with flag on, run produced `ERROR: qwen4 route id out of range layer=33 ... id=2147483647` (corrupted routes/output propagating to later layers). With `ROCMINFER_RDNA2_NO_DEVICE_MOE=1` (default path) same binary is fine: `27.4/37.42 tok/s`, ids correct.
- So the existing device-grouped path is not safe for Qwen4 partial-residency as wired; needs debug (slot layout/type/offset/grouping assumptions) before use. Default remains old host path.

- **Family gap analysis recorded (2026-12-26):** see `rdna2ref/FAMILY_GAP_ANALYSIS.md` for the Qwen + non-Qwen family comparisons, RDNA2 kernel rules, and prioritized fix list from four parallel audits (our code vs llama.cpp/basalt/Strata/veltra + Qwen literature).

- **Actionable checklist written (2026-12-26):** `rdna2ref/FIX_CHECKLIST.md` turns the family findings, BPW baseline, P0-P2 fixes, RDNA2 rules, and verification gate into a status-tracked checkbox list; `rdna2ref/FAMILY_GAP_ANALYSIS.md` section 4 is now the checklist view.
