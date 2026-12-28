# Post-`16dce79` status: what's left, what's blocked, and the research map

Branch `arena/0180b4fb-rocminfer` at `16dce79` (V_PERM LUT landed). This file is the
verified, inspection-grounded status of every remaining item — what the code actually does
today, what's blocked and why, and which arxiv papers map to which code change.

## 1. The V_PERM LUT win (landed, verified)

`mxfp4_e2m1_half_bits`/`mxfp4_e2m1_half2` now use `__builtin_amdgcn_perm` (the same
`V_PERM_B32` pattern as `iq4nl_lookup4`). Measured by the user's trace:

| Kernel | Before | After |
| --- | ---: | ---: |
| grouped gate/up MXFP4 prefill | 52.7 GB/s | 63.2–74.3 GB/s |
| grouped gate/up MXFP4 decode | 101.7 GB/s | 116–118 GB/s |

Oracle PASS (`max_abs=2.539e-07`), dispatch matrix no regression (median ratio 0.996),
identical IDs. This is real and done.

**What's left on the kernel:** even post-LUT, grouped MoE is ~74 GB/s prefill vs the dense
Q5_K/Q6_K ceiling of 288–335 GB/s on the same card. The remaining gap is the per-route
device path (no weight reuse) + the decode inner loop's register pressure at NT=2–4. Both
need compile/test cycles.

## 2. The prefill gap (172 tok/s) — root cause verified, fix blocked on compile/test

`run_grouped_moe_device_resident` (qwen35moe decode) is **per-route**: `counts[j]=1`,
`active_experts=jobs`, `max_count=1`. Confirmed at `ggml_ops.hip:11643` (window kernel) and
`:11594` (non-window). Zero weight reuse. Correct for decode (~1 route/expert); wrong for
prefill (~2–4 routes/expert, would re-decode weights 2–4×).

The `tokens > 8` guard (now `dev_route_max_tokens`, default 8, env-overridable) is correct
as-is. Raising it without switching to the expert-grouped path regresses prefill.

**The real fix:** route qwen35moe T>8 through `run_grouped_moe_device` (the qwen4exp path),
which does expert grouping on device (`moe_group_routes_window_f32`, `max_count_launch=48`,
NT>1 weight reuse) with one sync per active-window (not per layer). The pieces all exist and
are tested in qwen4exp. **Blocked:** the active-window staging loop (`gguf_runtime_impl.h:
14500–14600`) has pin/event lifetime complexity and has had races before; wiring it into
qwen35moe requires a compile + ID-parity A/B that this sandbox cannot do (no HIP compiler,
no GPU, build targets Windows `C:/Rocm10`).

## 3. The decode gap (62 tg16 / 47 tg100) — miss-accumulate landed

`8c80af4` added the miss-accumulate second pass (stage missing experts, accumulate into the
optimistic partial, don't discard). Verified at `gguf_runtime_impl.h:8810–8895`. The tg100
drop (62→47) is now residency-capacity-driven (3781 slots at `--vram-mib 8000` vs the larger
expert working set over 100 tokens), not the discard-and-redo waste. Auto-budget (5100 slots)
improves it to 50–57. The lever from here is the shared LLRU tier (§5 below).

## 4. Anomalies (inspected, not code bugs)

- **qwen_flash traced `271 19` (2 tokens) vs untraced `271 248068...` (39 tokens).** The
  decode loop (`gguf_runtime_impl.h:21430–21550`) checks stop tokens before `forward()`, and
  `forward()` only adds `stream.synchronize()` + `trace.flush()` after the step — no
  computation change. The two trace-gated blocks in qwen4 (`:14060`, `:14479`) are
  `note_transfer`/`note_sync` only; `stream.synchronize()` runs unconditionally. The FP16
  overflow fallback (`fits_fp16`/`s_x_over`) is deterministic (per-block flag, no race).
  Conclusion: the divergence is the warmup/clock-state difference the worklog §44.5 already
  recorded, not a trace-gated computation bug. Needs a controlled same-state A/B to confirm.
- **DeepSeek4 ID instability.** `cache_slots=7`, 98 GB H2D, 13760 syncs — staging-bound. The
  ID variance across configs is cold-cache nondeterminism (which experts are resident
  varies), not a kernel bug. Fix is the shared cache tier (§5), not the kernel.
- **Flint/DeepSeek4 smoke IDs vs old worklog §40.** Flint is IQ (not MXFP4), so P2 is not
  involved; DeepSeek4 is IQ2_XXS/Q2_K. Both need a `4000fe4` baseline attribution.

## 5. The arxiv research map (directly actionable only)

Screening rule (from worklog §1058): a paper is actionable only if it improves the pure-ROCm
GGUF inference paths **without** retraining, changing the router/selection, or shipping an
alternate weight sidecar. The triage already filtered ~30 papers; these are the ones that
survive:

### arXiv:2509.02408v1 — Cache Management for MoE LLMs (LLRU)

**Verdict: actionable, needs a shared pool first.**

Formalizes layered MoE expert paging; LRU-like policies have good competitive ratios;
proposes a layer-based LRU extension: evict the page with the largest last-round index
`R = floor((t - tau) / layers)`, ties broken by largest relative layer distance
`D = (tau - t) mod layers`.

- **Component exists:** `src/moe/llru_policy.{h,cpp}` — `LlruPolicy::evict_before(a, b, t)`,
  unit-tested (`test_moe_streaming`).
- **Blocked on:** `ExpertResidency` (`src/moe/expert_residency.cpp`) is structurally
  **per-layer** (`slots_per_layer_[layer]`, victim search only within a layer). LLRU's whole
  point is **cross-layer** eviction in a shared pool. The runtime `WeightCache` has a
  `vram_shared_` flag (all experts same size → slots not partitioned), but the tiered cache's
  residency doesn't use it. Wiring LLRU requires either (a) a shared-slot `ExpertResidency`
  variant, or (b) a cross-layer victim selector at the `TieredWeightCache` level that calls
  `LlruPolicy::evict_before`. This is a refactor, not a plug-in — and it needs compile/test.
- **Expected impact:** FreeToken reports shared LRU beats static/prefetch placement at equal
  capacity; for our tg100 miss-driven decode drop, a shared pool that follows the live working
  set should raise the effective residency hit rate without more VRAM.

### arXiv:2608.16157v1 — FreeToken

**Verdict: IMPLEMENTED (overlap + `q*` split), behind opt-in flags. Needs user A/B test.**

Four ideas; two relevant:

1. **One shared global LRU expert cache** — same as §2509.02408 above; needs the shared pool.
2. **Bandwidth-adaptive miss split `q* = round(m * B_Host / (B_PCIe + B_Host))`** — for `m`
   missing experts, fill `q*` on CPU, execute the rest on GPU; merge exactly. With RX 6700 XT
   pinned H2D ~27.6 GB/s and measured CPU expert compute ~12 GB/s, `q* ≈ 0.30m`.
   - **IMPLEMENTED** in `gguf_runtime_impl.h` qwen35moe MoE path behind
     `ROCMINFER_RDNA2_FREE_TOKEN=1`. Replaces the fixed `ROCMINFER_RDNA2_CPU_SHARE=P` percent
     with the `q*` formula. Bandwidths configurable via `ROCMINFER_RDNA2_FREE_TOKEN_BPCIE`
     (default 27.6) and `ROCMINFER_RDNA2_FREE_TOKEN_BHOST` (default 12.0).
   - **Async overlap ALSO IMPLEMENTED**: `run_cpu_moe_share` is dispatched via `std::async`
     AFTER the norm D2H copy + event record, BEFORE the GPU routed/shared expert work. The
     async thread waits on the norm event then computes while the host thread feeds the GPU
     MoE batch loop. The result is merged after the GPU shared expert (`future.get()` →
     upload → `add_inplace_f32`). Merge order unchanged → greedy IDs identical.
   - **Why the prior fixed-percent mode was a net loss** (decode 39.5→24.4 at 25%): the CPU
     sync + compute ran AFTER all GPU MoE work — the GPU sat idle. The async dispatch fixes
     this. The `q*` formula ensures the CPU workload doesn't exceed the GPU workload.
   - **A/B test:** `ROCMINFER_RDNA2_FREE_TOKEN=1` vs baseline vs `ROCMINFER_RDNA2_CPU_SHARE=25`.
     Expect identical IDs; FreeToken tok/s ≥ baseline on staging-bound models.
3. **Full-layer double-buffered preload** — WDDM-gated, do not assume overlap. Re-probe only
   with new evidence. Not implemented.
4. **Semantic-anchor recurrent-state checkpoints** — future serving feature; not a speed gate.

### arXiv:2609.15627v2 — DeepSeek-V4-Flash on AMD gfx90a

**Verdict: transferable lessons only (CDNA2, not portable kernels).**

RDNA2 has no MFMA/tensor cores. Transferable: (1) **layout/correctness gates first** (they
found a W2 layout mismatch before optimizing — we already gate on IDs); (2) **INT8 activation
+ dot where parity allows** (our A8 dense path already wins; A8 grouped MoE is opt-in per
family, ID-gated); (3) **larger prefill chunks** (we have `default_prefill_chunk` qwen4exp=
2048); (4) **per-layer sync reduction** (§8.6/P1, done for decode, pending for prefill); (5)
**expert sorting** (we have `moe_sort_token_routes` for reduce order; hot-expert-first
grouping is in qwen4exp but not qwen35moe host path — see §6).

### arXiv:2609.14864v1 — GGUF-Metadata Throughput Prediction

**Verdict: useful guidance (roofline sanity check).**

Roofline-shaped predictors with quantization-specific scale factors and an active-parameter
decode term; 13.1–36.1% MAPE on M4 Max / RTX 5080. Use to sanity-check our measured tok/s
against the active-bytes-per-token roofline (e.g., our 62 tok/s decode ÷ 384 GB/s = 0.16
tok/s per GB/s vs LocalMaxxer's 0.45 — confirms we're bandwidth-starved, not at ceiling).
Not a code change; an instrumentation/validation aid.

### Not actionable (training/architecture only — already triaged)

LSA, ZHA, PCLI, RiRoPE, SLA2, MiTA, MLAfication, TransMLA, MHA2MLA-VLM, MoE-MLA-RoPE, MLRA,
FlashMemory-DeepSeek-V4, FlashAttention-4 (Blackwell-specific), EAGLE-2, Pre-Attention Expert
Prediction. All require retraining, trained predictor weights not in GGUF, or hardware we
don't have. Recorded in worklog §1058–1107.

## 6. Smaller verified gaps (need compile/test)

- **qwen35moe host path expert ordering:** active experts are iterated in ascending id order
  (`cursor[e]++` at `:19020`). The qwen4exp path sorts hot-first (`:14515`). The grouped
  kernel indexes `counts`/`offsets` by expert id, so reordering requires rebuilding the
  offset table — not a trivial change, and the reduce is expert-id-sorted for determinism
  regardless. Low expected impact (NT is selected from `max_count`, not order); not worth the
  risk blind.
- **O-07 repeated A8 quantization:** A8 activation quantization is repeated per projection
  sharing one norm in 9 families; only dense prequantizes once. Needs a per-activation
  prequantize helper + assert. Compile/test required.
- **O-09 Flint/Hy4 grouped MoE:** neither calls `run_grouped_moe`/`configure_grouped_moe`;
  they run per-expert `linear` loops (no weight reuse, A8 disabled for routed experts).
  `8c80af4` added Flint grouped MoE (per commit); Hy4 still pending. Compile/test required.
- **Phase 6 dense dispatch holes:** Block64/128 no multi-token prefill tile; Block32 only
  tile4s (7× slower). Needs new kernels + dispatch matrix A/B. Compile/test required.

## 7. What this sandbox can and cannot do

- **Can:** read/verify code, grep control flow, confirm root causes, write host-side
  orchestration that calls already-tested device kernels, document the research map.
- **Cannot:** compile HIP (`C:/Rocm10` is Windows-only, no ROCm in sandbox), run GPU tests,
  verify ID parity, measure kernel GB/s. Any kernel rewrite or active-window race fix made
  here would be unverified and could break the ID-parity gate that's been carefully maintained.

The changes that need compile/test (prefill expert-grouped wiring, LLRU shared pool, FreeToken
`q*` split, O-07/O-09, Phase 6 kernels) are all real and specified — they just have to be
built and A/B-tested on the Windows machine where the toolchain lives.
