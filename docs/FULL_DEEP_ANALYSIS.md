# RocmInfer full deep analysis — what else is messed up, and how the research makes it better

Companion to `docs/PREFILL_DECODE_DIAGNOSIS.md`. This is the engine-wide catalog beyond the
four chokepoints (P1–P4) already identified, plus a mapping of every researched article /
reference engine / ISA finding to a concrete improvement — with the WDDM and top-k-authoritative
caveats that gate each one.

Evidence: direct inspection of HEAD `4000fe4`, `FULL_CODE_REVIEW.MD` §4.5/§8, the attached
deep review (`RocmInfer_Max_Deep_Review.md`), and the design/research docs
(`MOE_STREAMING_REDESIGN.md`, `ENGINE_COMPARISON_DEBATE.md`, `KERNEL_OPTIMIZATION_DEBATE.md`,
`RDNA2_ISA_OPPORTUNITIES.md`, `Q8_DENSE_NT_EXPERIMENTS.md`).

---

## Part 0 — Important correction: the attached review's correctness findings are already fixed

The attached deep review (`RocmInfer_Max_Deep_Review.md`) was a **static review of an older
snapshot** (`RocmInfer-Max(2).zip`). `FULL_CODE_REVIEW.MD` §4.5 (dated 2026-12-28) documents
that **all four correctness defects and both test-integrity defects it raised are already fixed
in the current HEAD `4000fe4`**, verified by ctest + smoke IDs:

| Review finding | Status in HEAD `4000fe4` | Verification |
| --- | --- | --- |
| C1 Inkling2 pair-scale token-major indexing | **FIXED** — `grouped_gate_up_r2_kernel` indexes `pair_scale[expert]`; grouped callers pass expert-indexed `gu_scale_dev` | `test_grouped_moe_oracles` pair-scale PASS; Inkling2 smoke IDs `68014 3256` unchanged |
| C2 DeepSeek-V4.1 ignored per-layer SwiGLU clamps | **FIXED** — DS4.1/DS4 use `w.swiglu_limit`/`w.swiglu_limit_shexp`/`shared_ff` per layer | DS4 smoke IDs `10177 19995` unchanged |
| C3 IQ2_XS/IQ3_XXS grouped INT8 route truncation >48 | **FIXED** — tiled launch uses `LoopTiles=true` | counts 47/48/49/96/97 all PASS |
| C4 `non_causal` not propagated | **FIXED** — threaded through BF16 split/tile/fixed/generic kernels; fixed a second query-tile bug | `test_attention_oracles`: 6 non-causal + causal controls PASS |
| P0 Release-`assert` compiles away checks | **FIXED** — replaced with always-active `CHECK`; newly-executed test found a wrong `route_slot` expectation | `moe_streaming` PASS in Release |
| P1 `test_quant_coverage` static table | **FIXED** — rewritten to call production dispatch for every registered type | 39 types, failures=0 |
| P2 stale `_TILE2_PREFILL` test env | **FIXED** — test compares default vs `ROCMINFER_RDNA2_NO_TILE2_PREFILL=1` | oracles PASS |

So the correctness baseline is cleaner than the attached review implies. The remaining
correctness gaps are smaller (§1.2 below), and the real problem the user is hitting is
**performance + the unwired design**, not silent corruption.

---

## Part 1 — What else is messed up (the full catalog)

Beyond the four chokepoints in `PREFILL_DECODE_DIAGNOSIS.md` (P1 per-layer route sync, P2 MXFP4
scalar decode, P3 blocking acquire, P4 dense small-N underoccupancy), this is everything else
that is structurally wrong, verified by inspection.

### 1.1 The structural root cause: two parallel MoE implementations, the designed one is dead code

This is the single biggest problem and it's why "the design not being followed" is literally
true. `MOE_STREAMING_REDESIGN.md` §8 specifies an active-only, layer-major, non-blocking MoE
tier. Verified status at HEAD `4000fe4`:

| Design § | Component | File exists | Compiled | Referenced outside `src/moe/` |
| --- | --- | --- | --- | --- |
| 8.1 expert_layout | exact expert geometry | ✅ | ✅ | test only |
| 8.2 expert_store | disk tier, in-place reads | ✅ | ✅ | **0 files** |
| 8.3 expert_residency | bounded VRAM residency, active-set protection | ✅ | ✅ | test only |
| 8.4 prefill_stager | event-gated H2D ring, no global sync | ✅ | ✅ | **0 files** |
| 8.5 moe_group_plan | device CSR/window planner | ✅ | ✅ | test only |
| **8.6 moe_grouped_exec** | active-only grouped executor (replaces `run_grouped_moe_layer`) | ❌ | — | — |
| **8.7 moe_prefill_driver** | layer-major macro-chunk orchestration | ❌ | — | — |
| **8.8 tiered_weight_cache** | replaces ad-hoc `WeightCache` host/disk logic | ❌ | — | — |
| 8.9 moe_profile | routing profile, host-tier prefetch | ❌ | — | — |
| 8.10 moe_trace | per-layer/pass counters | ❌ | — | — |

CMake line 304 globs `src/moe/*.cpp` so the built components compile, but the runtime
(`gguf_runtime_impl.h`) **never includes any `src/moe/` header**. Instead it runs a completely
separate inline path: `WeightCache` + `run_grouped_moe_layer`/`run_grouped_moe_device`
(**61 references**). The designed scaffolding was written, unit-tested, and then bypassed.

**Consequence:** every MoE family goes through the legacy path with the per-layer D2H+sync
(P1) and blocking acquire (P3). Fixing this is not "tune a kernel" — it is "finish §8.6–8.8 and
wire them in, retire the legacy path."

### 1.2 Remaining correctness gaps (smaller than the review implied)

These remain open in `FULL_CODE_REVIEW.MD`:

- **O-01** (P0): no DF2-active >64-token runtime test for `qwen35moe` (the tap guard F-13 was
  fixed but never exercised at scale).
- **O-04**: DeepSeek4 per-layer clamp **synthetic GGUF fixture test** still missing (the fix is
  in, but only smoke-IDs verify it; a fixture with differing clamps across layers is not run).
- **O-24** (P1) — **RESOLVED (code) 2026-12-29**: dispatch now gates on the shape-aware
  predicates `ggml_i8_dense_type_supported(type, tokens, k)` /
  `ggml_i8_grouped_type_supported` (see `ggml_ops.hip`; the legacy union
  `ggml_i8_type_supported` is retained for classification/reporting only and its doc
  cites O-24). Verified at host level by the 2026-12-29 stub audit
  (`docs/STUB_DEBATE_2026-12-29.md`); the historical finding for reference:
  `ggml_i8_type_supported` returned true for **~36 types** while the A8 tiled64 kernel
  only implemented **Q4_K/Q5_K/Q6_K/Q8_0** (IQ types via the 4-token path; MXFP4/NVFP4/
  Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K/Q4_K_NATIVE and ROCmFPX types had no A8 tiled path), so
  activations were quantized to int8 and then silently fell back to A16. Remaining:
  GPU-side A/B of the gated paths (see artifacts/benchmarks).

### 1.3 Dispatch holes (the uneven path selection)

Confirmed from `FULL_CODE_REVIEW.MD` §3.4–3.5 and `launch_matmul_type` inspection
(`ggml_ops.hip`):

- **Block64/128 GEMM always routed to `launch_decode_range`** for every prompt size — no
  multi-token tile. Prefill hole for those formats.
- **Block32 has only one generic multi-token tile: `matmul_tile4s`**, which the dispatch matrix
  proves is bad (MXFP4 M=12 rows=512: tile4s 0.1684 ms vs default 0.0234 — **7× slower**).
- **Dense F32/F16/BF16 `tile64x128` padding waste** at non-multiple token counts.
- **Decode multirow too narrow**; Q4_K multirow extension regressed 48.8→43.8 tok/s and was
  reverted (do not retry blindly).
- **Attention prefill tiling missing for non-BF16/family KV** (§3.6): ROT/NVFP4/FlagRot/SAW/
  QJL/KVLinC/KIVI, INT8, paged, host-backed KV, Qwen4 QSA, Flint sink, Hy4 MLA — **no
  query-token-tiled generic prefill.** This is a major remaining prefill gap, but it is gated
  behind MoE/linear prefill (attention is <2% of the Qwen3.5-35B trace; larger for DeepSeek2
  MLA).

### 1.4 MoE family gaps (engine-wide, all families)

- **O-07** (P1): A8 activation quantization is **repeated for every projection sharing one
  norm** in qwen35, deepseek2, qwen4, gemma4, laguna, k2, flint, hy4, inkling2 — only dense
  prequantizes once. Each redundant `quantize_x_i8_kernel` launch wastes time and is a
  launch-batching victim (§1.6).
- **O-08** (P1): per-layer route D2H + `stream.synchronize()` remains in **10 families**
  (qwen35moe, qwen3moe, qwen4exp, gemma4, inkling2, k2, laguna, deepseek2, deepseek4/v41,
  flint) — this is P1 in the diagnosis.
- **O-09** (P1): **Flint and Hy4 do not configure grouped MoE at all** — they run per-expert
  `linear` loops, so A8 is disabled for their routed experts and they get no weight-reuse
  benefit. Neither `forward.cpp` calls `run_grouped_moe`.

### 1.5 Measurement gaps (the trace can't yet decompose the stall)

The trace was improved in §4.5 (host `SpanScope`, WeightCache spans, HIP-event timed
transfers, route-sync wait), but the review's Phase 1 is still incomplete. Current trace
captures:

- ✅ kernel device time, sync events, transfer bytes+duration, `cache.prefetch_wait`,
  `cache.read_expert`, `cache.read_staging`, `cache.load_expert`.
- ❌ host submit time, storage read start/end, CPU conversion/requant time, pinned alloc time,
  queue wait time — **not separated.** The 18 ms/token decode gap is visible but cannot be
  attributed to "route grouping" vs "acquire" vs "queue submit" vs "launch overhead."
- ❌ no dispatch-branch/reason in the trace (which kernel was selected, which policy rule, why).
- ❌ no per-forward shape histogram (DeepInferServing adds one; useful for mixed batches).

This matters because P1/P3 fixes need before/after attribution to prove the stall moved.

### 1.6 Environment/policy sprawl + hardcoded geometry

- **103 `getenv` in runtime, 40 in ops, ~90 distinct env var names**, mixing
  `ROCMINFER_RDNA2_` and legacy `NINFER_RDNA2_` prefixes. Some read at init, some at dispatch
  time (hot path). Makes policy state unknowable and A/B forcing fragile.
- **Hardcoded 40 CUs** in `ggml_ops.hip` (split-K threshold, and the `blocks64 >= 40`
  tile64x128 gate). On gfx1030 sibling parts (60/72/80 CUs) these are wrong; should derive
  from `DeviceFacts`. Also a few literal `40` in `matmul_tile4s`.

### 1.7 ISA opportunities confirmed unused (from `RDNA2_ISA_OPPORTUNITIES.md`)

| ISA feature | Measured | Current use | Gap |
| --- | ---: | --- | --- |
| `V_DOT2_F32_F16` (FP16 dot2→FP32) | 2.06× FMA | dense ternary kernels only | **never in grouped MoE or MXFP4 decode** — this is P2 |
| `V_DOT4_I32_I8` (INT8 dot4) | 4.39× FMA | A8 dense tiled64 + `dot4_rows_partial` (row-stationary, no LDS token tile) | **no tiled A8 grouped kernel**; A8 grouped is scalar/row-stationary |
| `V_DOT8_I32_I4` (INT4 dot8) | 8.59× FMA | unused | no A4 policy (lossy, needs explicit accept) |
| `V_PK_FMA_F16` (packed FP16) | 2.44× | sparse | epilogues/norm/softmax/V-accum (contract-gated) |
| `__launch_bounds__(N, MIN_WARPS)` 2nd param | occupancy cap | used in some tiled kernels | **grouped MoE uses only `__launch_bounds__(256)`** — NT=32 regressed from register pressure; the 2nd param is the experiment |
| Launch batching | 13.9× (1024×4-block vs 1×4096-block) | not applied | DeepSeek2 p333 ~20k kernels; small RMSNorm/rope/reduce are fuse candidates |

---

## Part 2 — How the researched articles / reference engines make it better (after the fixes)

This maps each researched source to a concrete, gated improvement. Every item respects the two
hard constraints from `MOE_STREAMING_REDESIGN.md`: **top-k routing is authoritative** (no
predicted execution), and **GGUF weights are the source of truth** (no dequant copies). The
WDDM caveat (concurrent copy/compute streams do not overlap on this stack, measured 20.8 vs
29.7 tok/s) gates every "overlap" claim.

### 2.1 The design doc itself — `MOE_STREAMING_REDESIGN.md` §7–8

- **§8.6 `moe_grouped_exec`** → active-only grouped executor: compact active expert list,
  expert-major CSR rows, weight-stationary tile pass, fused gate+up+SwiGLU epilogue, **no
  per-batch `stream.synchronize()`**. This is P1+P2 combined.
- **§8.7 `moe_prefill_driver`** → layer-major macro-chunk: hold `[T_macro, hidden]` residual,
  run attention in sub-chunks, route+group once for the full macro-chunk, **load each active
  expert once per macro-chunk** (not per sub-chunk), grouped gate/up/down for all its rows.
  This is the prefill version of P3.
- **§8.8 `tiered_weight_cache`** → VRAM hit / host hit / disk miss with per-slot events,
  active-set-epoch protection, ring-consumed experts admitted to host tier. This is P3.
- Acceptance gates (§9): greedy IDs identical, ctest green, 3-run medians lower wall + lower
  H2D/sync/idle, host RAM bounded.

### 2.2 Strata — device slab pointer table + two regimes

- **One device `slab_ptrs` table indexing every `(layer, expert)`** — kernels read whatever
  `slab_ptrs[slot]` points to; **no per-token re-layout of the weight.** §8.6 adopts a
  persistent device pointer table so the grouped kernel reads `w_ptrs[expert]` with zero host
  involvement.
- **Two regimes**: `N<=16` decode/MTP → fused/`moe_experts_fused` (one persistent kernel per
  token) or grouped; `N>=16` prefill → async VRAM staging ring, layer-0 staging starts during
  embed/PLE/HC. The **fused single-token decode kernel** is a new candidate (eliminates
  per-expert launch overhead at T=1).

### 2.3 llama.cpp — slot-map cache + direct-I/O multi-thread ring + CPU share

- **In-graph device slot-map lookup** for small ubatches — hits read cache, misses copied
  inside the graph. Our device-routed path (`run_grouped_moe_device`) is the analog; making it
  default (P1) gets us here.
- **Direct-I/O reader: 8 threads, `4*n_threads` pinned ring slots**, reads overlap uploads.
  This is the §8.4 `prefill_stager` pattern — already scaffolded, needs wiring (P3).
- **`--moe-cache-cpu-share`**: compute misses on CPU concurrently with GPU. §8.11. The
  FreeToken bandwidth-adaptive split (§2.6) tells us when it wins.

### 2.4 Edge0 — per-layer ExpertPool + predicted prefetch (not execution) + prefill temporary banks

- **Per-layer `ExpertPool` with fixed slots, LRU + group protection, `prepare()` resolves hits
  first then victim-selects.** This is `expert_residency` (§8.3) — already built, needs §8.8.
- **Predicted routing for prefetch only.** Edge0's trained pre-router *executes* predicted
  experts (changes output) — we **cannot** adopt that (top-k-authoritative). Prefetch-only use
  is §8.9 and is safe.
- **Prefill uses temporary full-layer banks, not the slot pool; double-bank next layer overlaps
  current.** §8.7 macro-chunk staging. **WDDM caveat:** "overlaps" means host read+H2D on the
  same stream ahead of compute, not a concurrent copy stream — measured not to overlap. The
  lever is **fewer bytes** (load once per macro-chunk), not concurrent streams.
- **Graph plans built once and reused for decode** — our per-layer launch is
  rebuild-every-call; a cached launch plan (pre-resolved pointer tables + grid) is a candidate
  for the launch-batching win (§1.7).

### 2.5 Veltra — weight-stationary K-quant prefill + CSR bucketing + read-once-per-chunk

- **Weight-stationary K-quant prefill for `T>=64`**: decode the weight once, reuse over many
  rows. The NT-large grouped MoE direction — but `Q8_DENSE_NT_EXPERIMENTS.md` and the
  NT=16/32 A/B (NT=8 566→580 tok/s, NT=32 482, regressed) show it's **not a free win** at the
  current register/LDS budget. The real unlock is P2 (half2 decode) which drops the per-value
  decode cost enough that larger NT becomes affordable.
- **CSR token bucketing per unique expert, each expert read once per chunk.** §8.5
  `moe_group_plan` + §8.6. The "read once per chunk" rule is the macro-chunk law in §8.7.
- **mmap in-place, no duplicate weight cache.** Matches the GGUF-is-source-of-truth constraint.

### 2.6 FreeToken (arXiv:2608.16157) — full-layer preload + shared LRU + bandwidth-adaptive CPU split

- **Full-layer double-buffered prefill loading** (load layer `l+1` complete expert set while
  GPU evaluates layer `l`). **Caveat: our `ROCMINFER_RDNA2_COPY_STREAM=1` was slower on WDDM**
  (20.8 vs 29.7). So this must use the **normal stream** (host read + H2D enqueued ahead of
  compute, stream-ordered) or be re-tested with new evidence. The win is "transfer-bound
  prefill instead of on-demand" — but only if reads actually overlap, which WDDM may deny.
- **One shared global LRU expert cache across all layers** (no per-layer static placement;
  cache follows the router's live working set). Our `WeightCache` uses **per-layer quotas /
  static profile pins**. `llru_policy` (§8.3, `arXiv:2509.02408` §4 rule:
  `R=floor((t-tau)/layers)`) is scaffolded but unwired. **§8.8 shared tier is where LLRU
  lands.** FreeToken reports it beat static/prefetch-updated placement at equal capacity.
- **Bandwidth-adaptive miss split `q* = m * B_PCIe / B_Host`.** With RX 6700 XT pinned H2D
  ~27.6 GB/s and Ryzen 5600X host ~40–50 GB/s, `q* ≈ 0.55–0.7` of misses go to PCIe, rest run
  on CPU. **Only worth it for DeepSeek4/V4.1** (disk-dominated at 1.6–2.2 tok/s). §8.11.
- **Fast bootstrap: build host pool in final layout before pinning** — avoids pin-then-overwrite.
- **Semantic-anchor recurrent-state checkpoints** — future serving feature.

### 2.7 LocalMaxxer — per-chat ranking + CPU expert compute + Turbo drafting

- **Per-layer GPU expert cache with per-chat ranking** — the ranking is a form of adaptive
  profile; our MDBX profile counts are the analog. The "per-chat" granularity is a refinement
  of §8.9.
- **Concurrent CPU expert computation for non-resident experts** — §8.11, gated by FreeToken
  split.
- **PCIe expert streaming** — §8.4/8.8.
- **"Turbo" speculative decoding (DFlash-style 8-token drafter).** We **already have**
  DFlash2/MTP drafting, measured **+57% on Qwen3.6-35B-A3B** but neutral-to-slower on
  Qwen4/Qwen3.8. LocalMaxxer's 100 tok/s Qwen4 figure is **with Turbo on**; their prefill table
  (120 tok/s @ 16 GB RAM vs 240 @ 24 GB+) shows RAM-bound prefill. Our 122 tok/s prefill @
  30 GB host is comparable to their 16 GB row — the gap to their 240 row is the full-layer
  preload / shared-LRU work (§2.6), WDDM-gated. DeepSeek V4.1 15–30 tok/s with Turbo vs 1–3
  without — our DFlash2/MTP is the mechanism; making it default-per-artifact where measured to
  win is the lever.

### 2.8 DeepInferServing FA2 (arXiv commit f98c06d) — query-token-tiled MLA

- **One program per `(sequence, 4-token q-tile, kv head)`**, m16 tile packs `rep` query heads
  of 4 consecutive tokens so all rows share one K/V page stream; online softmax + direct O
  write (no split-K workspace/merge). Measured 2048-token prefill 2.06→1.44 s.
- Our `mla_attention_shared_kernel` already shares KV across 8 heads + online softmax + direct
  output, but **one token per block.** The next MLA step: **pack 2–4 consecutive query tokens
  per block** so the same staged KV rows serve multiple tokens. This is DeepSeek2's biggest
  single lever (271 ms decode, #1 kernel there), gated behind MoE work for Qwen3.5-35B where
  MLA is absent.
- **Per-forward shape histogram** — add to trace (§1.5).

### 2.9 RDNA2 ISA opportunities — the kernel throughput unlocks

| Unlock | What | Gate | Impact |
| --- | --- | --- | --- |
| **MXFP4 half2 E2M1 LUT + `V_DOT2_F32_F16`** (P2) | Register-resident 16-entry `__half2` LUT indexed by 4-bit code, × half E8M0 scale, straight to `fdot2` — no FP32 intermediary | grouped MoE oracle + matmul oracle + ID parity | grouped MoE 61–76 → toward 265+ GB/s; **biggest prefill+decode kernel win** |
| **Tiled A8 grouped kernel** (`V_DOT4_I32_I8`) | Extend `grouped_gate_up_geglu_i8_tiled_kernel` (currently IQ2_XS/IQ3_XXS only) to Q4_K/Q5_K/Q6_K/Q8_0 with LDS token tile | oracle + ID parity per family (A8 changed DS2 IDs at tok 12) | 4.4× MAC throughput; opt-in per family |
| **`__launch_bounds__(256, MIN_WARPS)` 2nd param** | Cap registers to guarantee target active warps for grouped MoE | NT=8/16/32 A/B with occupancy readout | fixes the NT=32 register-pressure regression |
| **Launch batching / fusion** | Fuse small RMSNorm/rope/reduce/scale launches; 13.9× measured for 4-block grids | equivalence oracle | trims the ~20k-kernel DeepSeek2 trace; helps decode launch overhead |
| **`V_PK_FMA_F16` packed FP16** | Epilogues, SiLU, softmax V-accum (non-contract math only) | ID parity per model | 2.44× on elementwise |
| **Derive CU count from DeviceFacts** | Replace hardcoded 40 | none | correct split-K/tile gates on gfx1030 |

### 2.10 What the research says NOT to do (do not retry)

- ❌ Global A8 enablement for MoE (DS2 IDs diverged at tok 12; Qwen3.5-35B +5%/Qwen3.6 -11%).
- ❌ Broad `tile4s` (7× slower on MXFP4 M=12).
- ❌ Q4_K multirow decode (regressed 48.8→43.8).
- ❌ `ROCMINFER_RDNA2_COPY_STREAM=1` without new overlap evidence (WDDM serializes).
- ❌ Attention next on Qwen3.5-35B (it's <2%; the latest attention kernel already improved).
- ❌ 2-token smoke runs as decode benchmarks.
- ❌ `V_DOT8_I32_I4` / INT4 activations (lossy, no policy).
- ❌ Predicted expert *execution* (violates top-k authority); prefetch-only is fine.
- ❌ Full Engram-table copy (103 GiB); keep mmap/on-demand.
- ❌ 256-token tile before 64-vs-128 measurement; no A8 for F32/F16/BF16 (impossible
  losslessly).

---

## Part 3 — Unified fix roadmap (ordered, gated, mapped to research)

| Phase | Target | Design § | Research | Gate | Fixes |
| --- | --- | --- | --- | --- | --- |
| **0** | **Test integrity + remaining correctness fixtures** | — | review Phase 0 | O-01 DF2 >64-tok test; O-04 clamp fixture; ~~O-24~~ resolved 2026-12-29 (shape-aware A8 predicates); ctest green with checks executing | unblocks trustworthy A/B for all later phases |
| **1** | **Trustworthy per-op trace** (finish review Phase 1) | 8.10 | review Phase 1; DeepInferServing shape histogram | host submit / storage read / CPU convert / pinned alloc / queue wait / dispatch-branch separated; per-forward shape histogram | attribution for P1–P3 before/after |
| **2** | **§8.6 active-only device-routed grouped executor** (P1) | 8.6 | Strata slab table; llama.cpp slot-map; design §9 | device counts/offsets via hipCUB; delete per-layer D2H+sync; trace `host_syncs`→~0; IDs identical | decode 60% stall (all MoE families) |
| **3** | **MXFP4 half2 E2M1 LUT + `V_DOT2`** (P2) | 8.6 fused; ISA doc | Veltra weight-stationary; ISA `V_DOT2` | grouped+matmul oracle PASS; IDs identical; per-kernel ms in trace | prefill 68% / decode kernel 52% (all MXFP4 families) |
| **4** | **§8.8 tiered cache + wire §8.3/8.4** (P3) | 8.8, 8.3, 8.4 | Edge0 ExpertPool; llama.cpp direct-I/O ring; FreeToken shared LRU + LLRU | `acquire` lazy event-wait; prefetch(layer+1) at layer N; uploads overlap kernel spans (same stream); host RAM bounded | decode cold 84%→warm; first-pass prefill |
| **5** | **§8.7 layer-major macro-chunk prefill driver** | 8.7 | Veltra read-once-per-chunk; Edge0 temp banks; FreeToken full-layer preload (WDDM-gated) | each active expert loaded once per macro-chunk; IDs identical; prefill wall drops | prefill staging (all families) |
| **6** | **Dense dispatch holes + dense MXFP4 small-N** (P4) | ISA doc §3 | review Phase 4; `Q8_DENSE_NT_EXPERIMENTS` | Block64/128 multi-token GEMM; Block32 measured alternative (not tile4s); MXFP4 split-K for rows=512 | prefill dense 17.8% (all families) |
| **7** | **MoE family gaps** | — | — | O-07 prequantize-once helper; O-09 grouped MoE for Flint/Hy4 | 9 families redundant quant; 2 families no grouped MoE |
| **8** | **ISA unlocks (opt-in, per-family)** | ISA doc | ISA doc; `KERNEL_OPTIMIZATION_DEBATE` Turn 12 matrix | tiled A8 grouped (Q4_K/Q5_K/Q6_K/Q8_0); `__launch_bounds__` 2nd param; launch fusion | grouped MoE 4.4× MAC; occupancy; launch overhead |
| **9** | **Attention (family-specific, gated by trace)** | ISA doc | DeepInferServing FA2; design §3.6 | MLA 2–4 query tokens/block (DeepSeek2); query-tiled prefill for non-BF16 KV formats | DeepSeek2 decode #1; prefill KV-format holes |
| **10** | **Shared tier + optional CPU share** | 8.8 shared, 8.11 | FreeToken shared LRU + `q*` split; LocalMaxxer CPU compute | LLRU wired into shared tier; CPU share only for DeepSeek4/V4.1 (disk-dominated) | DeepSeek4/V4.1 1.6–2.2 tok/s ceiling |
| **11** | **Policy consolidation + CU derivation** | — | review architecture | one immutable policy object parsed once; derive CU count from DeviceFacts; log selected kernel+rule per op | maintainability + correct on gfx1030 |

**Phases 2+3 are the >80% win** for prefill and decode across every MoE family, and they are
exactly the unwired §8.6. Phases 4+5 close cold-start and prefill staging. Phases 6–8 are the
per-format ISA unlocks, all opt-in and gated. Phases 9–11 are family-specific and structural.

---

## Part 4 — The one-paragraph verdict

The engine has fast dense kernels (llama.cpp parity on Llama-1B, competitive long-prefill on
Qwen3.5-9B/DeepSeek2) and the MoE design is already written and half-scaffolded in `src/moe/` —
but the designed active-only, layer-major, non-blocking tier (§8.6/8.7/8.8) was never
implemented or wired in, so every MoE family runs a legacy inline path that couples the GPU to
the CPU per layer (decode 60% stall) and blocks on expert staging (cold 84%), while the single
shared grouped-MoE kernel burns cycles on a scalar FP32 MXFP4 decode instead of using the
`V_DOT2_F32_F16` ISA feature the hardware already offers (prefill 68% / decode kernel 52%).
The reference engines (Strata's slab table, llama.cpp's slot-map+direct-I/O ring, Edge0's
ExpertPool+prefetch-only prediction, Veltra's weight-stationary read-once, FreeToken's shared
LRU+bandwidth-adaptive split) and the ISA doc map 1:1 onto §8.6–8.8 + the half2 LUT — the work
is implement-and-wire the design, not reinvent it, with every change gated by ID parity and
trace attribution.
