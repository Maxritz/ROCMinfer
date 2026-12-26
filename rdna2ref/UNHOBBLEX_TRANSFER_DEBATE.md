# UnhobbleX -> ROCmInfer RDNA2 transfer: three-agent debate and measured convergence

Sources reviewed: the flow/debate docs in this directory (`RDNA2_FIRST_INFERENCE_FLOW.md`,
`RDNA2_FUNCTION_TABLE.md`, `DEEP_TRACE_MAP.md`, `ARXIV_RDNA2_OPTIMIZATION_PLAN.md`,
`DEBATE_KERNEL_PERF.md`, `DEBATE_LEAN_MEMORY.md`, `DEBATE_SPEC_KV_ENGRAM.md`,
`EXTENSION_LEVERAGE_AND_INNOVATION.md`) and the public UnhobbleX repository clone
(`loader/par.c`, `loader/par_273_dyn.c`, `loader/par_273_coll.c`, `loader/par_273_nbr.c`,
`loader/mafia_query_cache.h`, `loader/par_ctl.h`, `playground/independent/parallel.h`,
`tools/UnhobbleX/Cores.cs`). Three independent agents proposed and cross-critiqued candidates;
the items below are the convergence after two passes and direct measurement on the RX 6700 XT
(gfx1031, Windows 11 WDDM).

## 1. UnhobbleX methods worth transferring

| UnhobbleX method | Source | Transfer to ROCmInfer |
|---|---|---|
| Spin-then-sleep work-stealing pool with caller participation | `par.c` worker pool, `par_273_dyn.c`, `parallel.h` | CPU prefetch/disk/CPU-share jobs: caller works too, short spin before sleep, ~80-150 us task floor to avoid wake cost, cost prediction and heaviest-first task order. Warm GPU-only decode gains ~0; cold/disk paths and future CPU expert share are the real targets. |
| Per-worker shadow of read-only state | shadow `ctx` copies, per-thread bounds caches in `par_273_coll.c` | Per-workgroup LDS mirrors of small read-only tables (`kIq2xxsGrid`/`kSignsIq2xs`, 2.2 KiB total) instead of divergent constant-cache reads every superblock. Measured win below. |
| Exact fast path + verification/fallback | SSE4.1/SSE helper paths checked bit-for-bit; query cache verifies every N hits and disables on mismatch | Keep lossless defaults; add opt-in A8/dot4 routes only with explicit int8/FP32 oracle tests and output/KLD validation; draft proposals are verified exactly by the target so draft-only lossy compute cannot change final output IDs. |
| Exact cache with full key and epoch | `mafia_query_cache.h` | Routing/expert residency uses per-layer profile priors and LFU heat; no stale general keyed result cache (hidden states change every token). Saved profile is the temporal-coherence analogue for expert working sets. |
| Conservative skip with proof | particle-triangle bounds tests, geometry cache | Only apply to provably zero-effect work (no lossy route-tail skip, no token/expert dropping). Not a major Laguna lever. |
| Cost telemetry and falsifiable phase experiments | `PCALL_*`, phase timing, wake latency/efficiency logs | Trace gaps must be decomposed into copy bytes, route sync, host planning and launch overhead before choosing a fix; probe copy/compute overlap before designing a pipeline. |

## 2. Measured state and implemented wins in this cycle

Workload: Laguna-S-2.1-PS-IQ2_XXS, chat prompt "Write a short story about a cat." (50 prompt tokens),
24 output tokens, `chunk64`, `ctx1024`, VRAM cache 11200 MiB total (10531 MiB target after DFlash
668 MiB reserve), host cache 28672 MiB, RX 6700 XT.

| Stage | Warm run 2 prefill | Warm run 2 decode | Notes |
|---|---|---|---|
| Earlier lossless baseline (no DOT4/DFlash) | ~1.43 s (34.9 tok/s) | ~1.19 s (20.2 tok/s) | long prompt; default profile |
| MoE IQ2_XXS A8 dot4 + block-32 decode dispatch, no DFlash | 0.855 s (58.4 tok/s) | 1.072 s (22.4 tok/s) | identical output IDs on this prompt |
| + DFlash n=3 | ~0.87-0.88 s (~57 tok/s) | ~0.96 s (~25.0 tok/s) | identical outputs, 8 verify batches/run |
| + dense Q8_0 A8 dot4 NROW2 + LDS IQ2 tables + decode-only profile reseed | **0.8648 s (57.8 tok/s)** | **0.8608 s (27.9 tok/s)** | fresh process with saved `decode_counts`; identical output IDs |

Latest trace (`laguna_final_trace.jsonl`, warm run 2):
- Prefill total 868.1 ms = 309.6 ms device + 558.5 ms gap. Device: dense Q8 i8 kernel 109.8 ms,
  IQ2 MoE gate/up 93.8 ms, down 77.8 ms, attention 5.2 ms, small F32/draft ops. Gap: 5713 expert
  H2D copies (2.433 MB each, ~13.9 GB / 28.2 GB/s = ~493 ms) plus route sync/meta overhead.
- Verify total 790.8 ms = 378.6 ms device + 412.3 ms gap over 8 verify batches. Device: dense Q8 i8
  150.1 ms, IQ2 gate/up 97.7 ms, down 83.0 ms, attention 14.5 ms, route 5.3 ms. Gap: 2795 H2D copies
  (~6.8 GB, ~241 ms) + fixed route sync/meta (~45 ms) + per-copy queue/setup residual.
- Draft total 70.4 ms device+gap: Q4_K/Q6_K 53.6 ms + target Q8 head 9.0 ms + attention 1.9 ms.
- Verify copies per batch run 2: `[654, 428, 315, 306, 178, 366, 206, 235, 107]` (last is K=2).

Implemented in this cycle (all verified by build + `test_gguf_formats`):
1. **MoE IQ2_XXS A8 dot4 grouped kernels** (opt-in `NINFER_RDNA2_DOT4=1`): IQ2 grid bytes ±{8,25,43}
   unpacked to int8 with bytewise sign masks and fed to `V_DOT4_I32_I8`; gate/up MoE 380->94 ms
   prefill and 175->98 ms verify; down 339->78 ms prefill and 165->83 ms verify. Output IDs matched
   the earlier lossless baseline on the test prompt. Qualification: int8 host oracle + grouped i8
   tests. Dense activation quantization is lossy; default remains lossless FP32 path unless opt-in.
2. **Block-32 dense path uses lane=K decode kernel for all token counts** (ceil NT width 1/2/4/8):
   removes the shuffle-bound Q8 tile kernel; Q8 multi-token/routed-row stays bitwise identical to
   single-token (test max_abs 0) and prefill dense 222->~174 ms before A8.
3. **Dense Q8_0 A8 dot4 kernel** (`matmul_q8_0_i8_kernel`, NROW=2, 64-bit packed loads, opt-in
   `NINFER_RDNA2_DOT4=1`): dense Q8 prefill 174->110 ms, verify 185->150 ms, draft head 13->9 ms;
   benchmarked against host int8 oracle max_abs 1.72e-5 on magnitude 225. Lossy vs FP32 route;
   default remains lossless.
4. **LDS mirror of IQ2 grid/sign tables** per workgroup in grouped i8 kernels (2.2 KiB LDS):
   gate/up verify 106.3->97.2 ms, prefill 100.0->93.7 ms; down 79.9->77.5 ms; lossless, outputs same.
5. **Decode-only expert profile prior + boundary reseed**: profile JSON now stores `decode_counts`
   alongside all-phase `counts`; at prefill/decode boundary `WeightCache::reseed_live_heat(8.0)` clears
   prompt-polluted heat and seeds from the saved decode-only profile. Warm verify H2D copies
   3569->2795 (-22%), verify gap 483.5->412.3 ms, wall decode 0.9305->0.8608 s (+7.5%), identical IDs.
6. **Streaming grouped MoE batch 16->64** (local `kStreamBatch=64`, capped by per-layer quota):
   verify gate/up launches 832->423; ~2% gain; profile-sensitive. Kept with metadata layout fixed to
   dynamic batch size.
7. **Shared-expert overlap A/B**: reordering shared expert before route wait moved gap from
   quantize_x to linear.ggml and net wall was neutral (verify 897.7 vs 894.7 ms; prefill 932.2 vs
   936.2 ms). Reverted as not worthwhile.

Rejected/negative results measured this cycle:
- **Q4_0 dense requant + dot4 + DFlash n=3**: slower (22.47 tok/s vs 25+), changed output IDs; Q4_0
  decode path slower than Q8_0 kernel despite half bytes (209.5 vs 195 ms verify dense), because
  nibble math is instruction-heavy and still lossy. Keep opt-in only, not recommended.
- **Draft Q4_K/Q6_K A8 dot4** via generic block-256 dense kernel: draft 53.6->82.9 ms (worse);
  x-quant layout/instruction overhead kills it. Reverted.
- **WDDM concurrent copy/compute overlap**: `probe_overlap.exe` two-stream kernel/kernel speedup
  0.81x (slower); `probe_h2d.exe` 536.9 MB H2D copy 19.2 ms vs concurrent with compute 20.6 ms vs
  same-stream 20.9 ms (compute 1.4-2.4 ms; essentially no overlap). Copy/compute overlap is not a
  viable lever on this WDDM system; do not build ping-pong pipelines on it.
- **Shared expert overlap** neutral (above). **Batch64** only ~2%, sensitive to profile/cache state.
- **Q8 tile lane rewrites / LDS row staging / direct mapped-host reads / direct router host writes**
  (earlier cycle, documented in EXTENSION doc) remain rejected.

## 3. Debated items, strongest case vs strongest objection, verdict

1. **Expert-cache retention/profile policy and per-layer quota allocation (GPU, lossless)** — Case:
   warm verify gap is dominated by H2D of ~2800-3600 experts/run; route-log replay shows LRU ~3572
   misses/run and decoded-profile reseed ~2795 (-22%); offline Belady lower bound ~1357, so routing
   predictability/retention has large headroom. Objection: Belady is unattainable offline; profile
   overfitting could hurt a different prompt/purpose; quota rebalancing non-convex and prefill copies
   dominate total copies. Verdict: **#1 validated lossless lever**; keep per-purpose profiles,
   separate decode counts, validate on multiple prompts; next test per-layer quota DP using measured
   route logs and decay/seed tuning.
2. **H2D copy/compute overlap across sub-batches (GPU)** — Case: prefill gap 558 ms vs device 310 ms
   and verify gap 412 ms vs device 379 ms; hiding copies behind MoE/shared compute would be the
   largest single win. Objection: WDDM probe shows concurrent H2D+compute is 20.6 vs 19.2 ms copy
   alone; single-stream ordering means own-layer attention/router must finish before routes/copies,
   and verify batch64 is one batch/layer. Verdict: **probe-gated and currently rejected** by
   `probe_h2d.exe`; do not implement ping-pong unless a different queue/API beats the probe.
3. **LDS staging of IQ2 grid/sign tables (GPU, lossless)** — Case: constant-cache divergent indexing
   in IQ2 dot4 inner loop; tiny 2.2 KiB tables fit in LDS with one block load. Objection: compiler may
   already cache/broadcast; barrier/occupancy cost. Verdict: **implemented and measured** ~9% gate/up
   win (106.3->97.2 ms verify), lossless; keep. Next related item: LDS staging of `xq/sx/sumq` in
   grouped MoE kernels (agent3 G2), unmeasured; test separately because x traffic is mostly L1/L2
   served and barriers per group may cancel gains.
4. **Dense Q8 multi-token/prefill kernel (GPU, lossless and opt-in A8)** — Case: Q8 dense is 150-196 ms
   verify and 110-174 ms prefill; block32 tile was shuffle-bound; A8 dot4 with NROW2 cuts kernel time.
   Objection: A8 quantizes activations (lossy; default must remain FP32), and dot4 does not reduce the
   ~7 weight passes at T=50 (~25.6 GB read). Verdict: **A8 opt-in implemented and qualified; lossless
   NT=16/32 kernel remains a candidate** to reduce prefill passes for dense Q8 (projected 110->80-90 ms
   but must check VGPR/spills and preserve FP32 reduction order).
5. **DFlash draft width/adaptive drafting (GPU, lossless outputs)** — Case: n=3 gave 25-27.9 tok/s vs
   n=1 ~22.4, n=2 ~24.3, n=4 ~21.1, n=5 ~19.2, n=6 ~19.7, n=7 ~20.5 on long prompt; draft costs 8 ms
   and verify ~101 ms/step, acceptance 44/68. Objection: acceptance is prompt-dependent; n=3 wins here
   but maybe not elsewhere; draft Q4_K/Q6_K is already 53.6 ms/8 steps (bandwidth/compute bound). Verdict:
   keep n=3 default for DFlash when enabled; add adaptive rule only if measured across prompts; draft
   B/activation quantization attempt was slower and reverted.
6. **Per-layer quota optimization via route replay (GPU, lossless)** — Case: quotas are 43-86 slots/layer
   from profile heuristic; DP using route log improved LRU decode misses only ~8% (7546->6940) while
   Belady/prior policy improved more. Objection: non-convex per-layer miss curves, objective must weight
   prefill (5713 copies) vs verify (2795 copies) both at same 86 us/copy; profile changes across prompts.
   Verdict: secondary to retention policy; can simulate DP with paired prefill+decode route logs and
   validate on several prompts before touching runtime allocation.
7. **CPU-side AVX2 expert compute share / spin-then-sleep pool (CPU, opt-in)** — Case: 6-core Zen3
   can compute whole missed experts from pinned host while GPU works; UnhobbleX pool provides
   caller-participation/cost prediction/spin thresholds; decode verify misses ~2800/run (~7.9/layer)
   avoid H2D. Objection: whole-expert split needs per-layer hidden state/compute in CPU, exact bitwise
   replication of quantize_x/sdot4/warp_sum/silu is hard (output determinism), per-layer norm/input
   transfer and sync overhead; H2D remains bottleneck for GPU-assigned experts; microbench ceiling not
   yet measured. Verdict: **defer until AVX2 IQ2_XXS microbench + bitwise parity probe**; if miss
   offload >=~10-25% and CPU expert cost <~127 us/expert-instance with H2D uncontended, revisit;
   otherwise record negative. The spin-then-sleep prefetch pool alone has ~zero warm gain (no disk
   reads warm); only useful for cold/disk/CPU-share.
8. **Device-side routing / all-hit fast path (GPU, lossless)** — Case: UnhobbleX-style remove per-layer
   host roundtrip; grouped kernel pointer table already exists for all-resident models. Objection:
   verify has ~7.9 misses/layer (all-hit layers rare), host must know expert IDs to DMA misses from
   host/disk, and routing depends on previous layer output; partial-resident device routing complex
   and WDDM host sync still needed on misses. Verdict: **not worth for 12 GB Laguna**; useful only where
   all experts fit VRAM (already `run_grouped_moe_device` path).
9. **KV compression/paging (ROT4/FlagRot/MFlashKV) (GPU, opt-in/lossy)** — Case: reduces KV traffic
   and footprint at long context. Objection: at ctx1024 Laguna KV is 201 MB and attention only 14.5 ms
   verify / 5.2 ms prefill; ROT4 upstream D256 needs H128 variant/quality; MFlashKV paging mainly
   helps multi-tenant long context. Verdict: **defer** until long-context workloads; keep F16/BF16
   default and validate losslessly/lossy profiles separately.
10. **Qwen4 MTP block 40 / DeepSeek4 DSpark / missing families (GPU, capability)** — Case: required
    product capabilities for other models. Objection: zero Laguna speed gain; schedule separately
    after Laguna optimizations; needs own tests/oracles. Verdict: **separate capability track**, not
    part of this hot-loop cycle.
11. **Shared-expert enqueue overlap / batch size / host bookkeeping (GPU/CPU)** — Case: hide route
    wait/meta behind shared compute or tune batch. Objection: measured neutral for shared overlap;
    batch64 ~2%; host bookkeeping small vs H2D. Verdict: **shared overlap reverted; batch64 kept low
    risk; do not spend more here**.
12. **Copy-loop / H2D throughput and WDDM event residual (GPU/CPU)** — Case: gap residual after pure
    bytes (~170 ms verify) could be per-copy submit/event overhead. Objection: need attribution before
    optimization; `probe_h2d` shows copy throughput 27.9 GB/s near ceiling. Verdict: add env-gated QPC
    host timers around route wait/planning/meta/copies to attribute the 170 ms; if per-copy overhead
    dominates, test larger expert bundles/contiguous multi-expert DMA (lossless) rather than more threads.
13. **Prefill chunk/route scratch modeling and long prompts (GPU, lossless)** — Case: >64-token prompts
    span chunks; route scratch/meta capacity limits (`kMoeMetaSlotBytes`, stack routes<=1024) may cap
    larger T; dynamic chunk/batch costs matter at 2K context. Objection: current prompt is 50 tokens;
    capacity changes need memory budget checks. Verdict: **defer until long-prompt benchmark**, then
    verify meta/scratch bounds and chunk cost model.

## 4. UnhobbleX methods not to copy

- RWX/trampoline binary patching/detours, inline x87 control-word replay, and 32-bit ABI hooks: not
  applicable to a portable C++/HIP inference engine.
- Floating-point reordering or approximation without oracle/quality gate; query memoization reused
  across changing state (inference hidden states change every token).
- Unbounded spinning or oversubscribing 6 physical cores/12 threads under WDDM: spin briefly, sleep,
  caller participates, cap threads to physical cores; avoid 4 MB stack reservation per worker for
  tiny copy jobs.
- Conservative skip of work assumed not to matter (route-tail skip, token/expert dropping, approximate
  KV) — rejected by the product's lossless-first contract.
- Overlay/window/game-specific hacks and per-task large shadow copies.

## 5. Next experiment queue (falsifiable)

1. **Host gap attribution**: env-gated aggregate QPC counters for route wait, grouping, meta upload,
   expert acquire/copy issue, kernel enqueue, plus trace breakdown; pass if it explains >=90% of the
   412 ms verify / 558 ms prefill gap within +/-15 ms.
2. **Cache policy/quota tuning with route replay + live A/B**: build replay harness on route logs for
   decay/seed/prior variants and per-layer quota DP weighting prefill+decode; live target: warm run2
   verify copies <=2600 and decode <=0.82 s with identical IDs; multi-prompt validation.
3. **LDS activation staging in grouped IQ2 dot4** (separate from table LDS): microbench gate/up/down
   with/without `xq/sx/sumq` shared staging; pass if >=15% kernel win with bitwise equal outputs;
   otherwise record negative.
4. **Lossless dense Q8 NROW/NT kernel for prefill**: test NT=16/32 (fewer weight passes) against A8
   NROW2 with FP32 oracle/original outputs; pass if prefill dense <=90 ms bitwise-compatible; reject
   if spills/occupancy regress.
5. **DFlash adaptive width + per-prompt sweep**: verify n=3 remains best across short/long prompts;
   add cheap confidence/adaptive rule only if >=5% decode win with identical IDs.
6. **Quality closure for A8 dense/MoE**: compare logits/KLD/perplexity/token IDs vs FP32 lossless on
   several prompts/purposes before any default change; keep `NINFER_RDNA2_DOT4` opt-in until then.
7. **Reserve**: AVX2 IQ2_XXS CPU expert microbench + bitwise parity vs GPU dot4; go/no-go for CPU
   share only if whole-missed-expert offload saves >=50 ms/run without H2D/GDP contention.
