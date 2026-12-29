# Adaptive Engine + Paper Evaluation for RocmInfer

**Date:** 2026-12-27
**Scope:** Evaluate the adaptive self-improving inference engine architecture, the
November 2026 paper set, and the Kraken research references against RocmInfer's
actual source at commit `a19d6a0` (branch `arena/5be356d5-rocminfer`).

---

## 0. What was evaluated

Four source documents were read:

1. **Adaptive, Self-Improving Inference Engine** — the architecture vision. An
   AMD-focused engine that observes its own execution, learns operational patterns,
   diagnoses errors, and improves runtime decisions without a separate training GPU.
   Inference and learning are separated: inference must never block on background
   learning, research, or profile persistence.

2. **Paper Evaluation (November 2026)** — eight arxiv papers with verdicts:
   PagedAttention, Flide, Edge0, LowRAM, e-means, SparseRead, MMDM, Tree-Ising.

3. **Research References** — deeper measurements from the sibling Kraken engine
   (RX 9070 XT, gfx1201) on expert streaming, KV cache, kernels, and speculative
   decoding. The techniques are transferable even though the hardware differs.

4. **RocmInfer Max Deep Review** — a static source review of a RocmInfer snapshot
   that identified four correctness defects (C1-C4), test-quality issues, and
   performance findings.

**Key discovery:** RocmInfer **already implements** the adaptive engine vision as a
set of C++ classes in `src/adaptive/adaptive.{h,cpp}`: `CapabilityManifest`,
`Observer`, `MIP` (Model Intelligence Profile), `AIRS`, `URIM`, `MERM`, `KIAE`,
`IVAC`, `ARLS`, `EventBus`, `AsyncWorker`, and an `AdaptiveEngine` orchestrator
with lock-free routing counters. The routing observation and expert-priority hooks
are wired into the runtime. This commit wires two additional gaps (KIAE dispatch
observability, Mira per-layer hot-set) and identifies the remaining unwired
subsystems (AIRS, URIM, IVAC, EventBus) as next targets.

---

## 1. Deep-review defect verification

The deep review was of `RocmInfer-Max(2).zip`, an earlier snapshot. I verified
every finding against the current source. **All four correctness defects and both
test-quality issues are already fixed in the current branch.**

| ID | Finding | Status | Evidence |
|---|---|---|---|
| C1 | Inkling2 pair-scale indexed token-major but read grouped-major | **Fixed** | `gguf_runtime_impl.h:17214-17219`: grouped launches (T>8) now pass `w.gu_scale_dev` (expert-indexed); ungrouped (T≤8) pass token-major. Comment: "Passing the token-major array to a grouped launch was C1/O-02." |
| C2 | DeepSeek-V4.1 ignores per-layer/shared-expert SwiGLU clamps | **Fixed** | `gguf_runtime_impl.h:18259,18278,18294`: uses `w.swiglu_limit` (routed) and `w.swiglu_limit_shexp` (shared) per-layer. |
| C3 | IQ2_XS/IQ3_XXS grouped gate/up truncates routes >48 | **Fixed** | `ggml_ops.hip:16234`: tiled path uses `LoopTiles=true` with grid-stride loop (`route_tile += gridDim.z * NT`). Geglu variant sets `i8_loop_tiles = grouped_routes` (true when T>8; max_count=1 when T≤8, so no truncation). Comment: "FULL_CODE_REVIEW C3 / O-05". |
| C4 | non_causal not propagated through every attention branch | **Fixed** | `ggml_ops.hip:17294-17438`: all branches (BF16 split, grouped, prefill tile, tile, fixed, generic) receive and pass `non_causal`. |
| P0-test | Release builds compile away `assert` in `test_moe_streaming` | **Fixed** | `tests/moe/test_moe_streaming.cpp:17-21`: replaced `assert` with always-active `CHECK` macro. Comment explains the rationale. |
| P2-test | Test sets `ROCMINFER_RDNA2_TILE2_PREFILL` but dispatcher reads `ROCMINFER_RDNA2_NO_TILE2_PREFILL` | **Fixed** | Dispatcher at `ggml_ops.hip:3643` reads `ROCMINFER_RDNA2_NO_TILE2_PREFILL`; test no longer relies on the mismatched variable. |

**Architectural finding (PrefillStager unwired): also resolved.**
`PrefillStager` is wired into `TieredWeightCache` (`tiered_weight_cache.cpp:15,26-30`),
which is the production expert path (`gguf_runtime_impl.h:1210`). The deep review's
concern about parallel, unwired abstractions is addressed: `TieredWeightCache` wraps
`ExpertStore` + `ExpertResidency` + `PrefillStager` into one production-owned path.

---

## 2. The adaptive engine vision mapped to RocmInfer

The adaptive architecture defines a phased roadmap. Here is where RocmInfer stands
on each phase:

### Phase 0: Baseline and observability

| Item | RocmInfer status |
|---|---|
| Capability manifest / model fingerprint | **Exists.** `adaptive::CapabilityManifest` with `model_fingerprint`, `arch`, per-capability states (Supported/Experimental/Unsupported). Built and passed to `inspect_model()` at model load (`engine.cpp:216-232`). |
| Structured logs and metrics | **Exists.** Trace system (`src/core/trace.h`) with `SpanScope` (host timing), `note_sync`, `note_transfer`/`begin_transfer`/`end_transfer` (HIP-event-timed), kernel rows with grid/block/LDS/bytes/duration. Summary string at `gguf_runtime_impl.h:22480+` prints cache stats, route syncs, spec stats. |
| Bounded observer buffers | **Exists.** `adaptive::Observer` with bounded ring buffers (`kMaxBuffer=4096`, `kRouteRing=2048`), allocation-free hot-path routing recording (`record_routing_pod`). |
| Baseline correctness and performance suites | **Exists.** `test_batch_invariance`, `test_moe_streaming`, `test_matmul_oracles`, `test_quant_coverage`, `--selfcheck`. |
| Dispatch observability (which kernel selected, why) | **Wired (this commit).** `ROCMINFER_RDNA2_DISPATCH_LOG=1` env-gated stderr log in `matmul_f32()` and `attention_gqa_f32()`. KIAE now fed from trace ops at finalize: each op becomes a `KernelCandidate` (tok_s from device_ms, correctness-first) and a `KernelStat` in the MIP. |

### Phase 1: Persistent intelligence

| Item | RocmInfer status |
|---|---|
| LMDB / JSON sidecar | **Missing.** No persistent intelligence store. Route profiles are loaded from `<model>.krakenexperts.json` but there is no general profile persistence. |
| Model-specific namespaces | **Missing.** Profiles are per-file, not fingerprint-isolated. |
| Hot profile loading | **Partial.** Route profiles (`WeightCache::RouteCounts`) are loaded at init and held in memory. |

**Verdict:** Phase 1 is a larger build (LMDB dependency, schema, import lifecycle). Not
host-side-only. Defer.

### Phase 2: Runtime learning

| Item | RocmInfer status |
|---|---|
| Routing observations | **Exists.** `adaptive::Observer` records routing events via `record_routing()` (allocation-free, lock-free counter path). `adaptive_moe_route_hook` is called per layer per token from the runtime. |
| Prefetch rankings | **Exists.** `adaptive_expert_priority` hook returns lock-free routing counter value per (layer, expert). Prefetch sorted by priority (`ROCMINFER_RDNA2_NO_PREFETCH_PRIORITY` to disable). |
| Cache policy updates | **Exists.** Configurable Heat/LRU/LFU/SpecMD (PR #2). Heat decay every 1024 notes. |
| Per-layer hot-set protection (Mira) | **Wired (this commit).** `AdaptiveEngine::hot_experts(layer, k)` returns top-K by routing count. `maybe_apply_hot_set()` in the runtime calls this every 128 prefetch calls and marks the returned experts non-evictable via `tiered_->set_protected()`. Env-gated `ROCMINFER_RDNA2_HOT_SET=K`. |

### Phase 3-5: Error research, resource coordination, kernel intelligence

Larger builds requiring persistent state, coordination frameworks, and autotuning
infrastructure. Not host-side-only. Defer.

---

## 3. Paper-by-paper evaluation

### PagedAttention (arXiv:2309.06180) — Build later

**Claim:** Block-level KV with per-sequence block tables, refcounts, copy-on-write.
2-4× throughput by eliminating fragmentation.

**RocmInfer today:** `n_slots` sequences each own a contiguous KV region of `kv_cap_`
rows, sized at init. Prefix reuse is one held record, cut back with `kv_rollback`.
The KV tier pages whole layers and refuses batching.

**Verdict:** In scope but **build later**. Touches every attention kernel and the KV
tier. The silent-correctness risk (indirection bug reads another sequence's history)
requires the batch-exactness harness as a gate. Not host-side-only. The Flide paper
evaluation correctly notes: "Without pages, a fork either copies a whole region or
shares a linear buffer that only one branch can append to. The storage has to come
first."

### Flide (arXiv:2610.42148) — Build later

**Claim:** Exact state forking over a shared trunk via per-token metadata
`(trunk, branch, position)` instead of layout. Up to 9.5× faster for decision trees.

**RocmInfer today:** Row-table carries `(slot, position)`. Forks copy trunk KV rows
into independent slots. No ancestry metadata.

**Verdict:** **Build later**, behind PagedAttention. The mask is the work: kernels
currently take per-row slot/position and no ancestry. Highest value (unblocks beam
search, tree speculation, multi-branch prefix reuse) but largest effort. Not
host-side-only.

### Edge0 (arXiv:2609.18063) — Build now (partial)

**Claim:** SSD-streamed MoE with a trained prerouter that predicts layer N+1's routing
one token ahead and uses the prediction AS the routing. ≈20 tok/s at K=4 with 2.9 GiB
peak.

Three separable pieces, evaluated independently:

1. **Incremental expert stack (runtime, no artifact):** Keep the previous step's
   per-expert views and pin stacks; rewrite only the slots that moved. Cannot change
   output — gate is runtime + bit-identical tokens. **→ Build now, host-side.**

2. **Unmerged adapter delta** (`y = W(x) + (α/r)·BAx`): No LoRA support exists
   anywhere in RocmInfer. The arithmetic argument (group-quantised base erases a
   merged adapter) is sound. **Build later** — independent capability, needs adapter
   loading infrastructure.

3. **Trained predictor (staging only):** Needs a training artifact this repo does not
   have. **File item.** The existing staging predictor contract ("a wrong guess costs
   a read that is dropped and never a wrong output") is the exact baseline. Prediction
   as routing is explicitly never the default.

**Mira cross-reference (from RESEARCH-REFERENCES):** The sibling engine measured
reuse distance p10/p50/p75 = 319/641/1919 acquires ≈ 1/2/6 tokens at ~320
acquires/token. A lookahead of a couple of layers is the right length. The per-layer
hot set is **bimodal**: hottest 240 experts (6/layer, 2.3% of slots, ~225 MiB) carry
42% of all acquires; single experts are used on every token. **→ Build: per-layer
hot-set auto-protection.**

### LowRAM (arXiv:2611.07025) — Build later

**Claim:** Per-head value amortisation + cross-layer low-rank keys. ~4× near-lossless
value compression; up to 5× decode throughput at 4× compression.

**RocmInfer today:** Four KV quantisation modes (F16, Int8, Turbo3, Rot4). No
low-rank representation or test-time parameter fitting.

**Verdict:** **Build later**, behind KV pages. Lossy, needs a real checkpoint, must be
opt-in/experimental. The cheapest step (value amortisation alone, keys unchanged) is
bounded but still needs reconstruction-error measurement on a named model.

### e-means (arXiv:2611.09501) — Reference only

EMA-based mini-batch k-means. No clustering in the inference path. Useful only if
offline codebook learning is ever added. Nothing to build.

### SparseRead (arXiv:2608.22237) — Reference only

Agent-side bounded reading. RocmInfer is an inference server, not an agent. Out of
scope.

### MMDM (arXiv:2611.14309) — Build later (gated)

Decision model benchmark. Requires a per-option scoring endpoint (Flide's Eq. 1) and
a named decision checkpoint. Neither exists. Build later, behind Flide.

### Tree-Ising (arXiv:2611.14210) — Investigate (sidecar)

Weight repair by discrete optimisation (QUBO per output row, sign flips/exponent
shifts). RocmInfer is inference-only. A source-preserving repair sidecar is a
separate offline tool. Do not implement in the core engine.

---

## 4. Research-reference techniques (from Kraken measurements)

These are not full papers but measured findings from the sibling engine. They are
directly transferable because the MoE streaming problem is the same.

### llama.cpp device-resident expert cache (#29949)

**Finding:** Moving the LRU decision + copies INTO the compute graph
(`LRU_DECIDE` reads router top-k on device, `LRU_FILL` copies misses) gives 31.2
tok/s vs 20.1 tok/s at equal budget. The gap is WHERE the work runs, not capacity or
bus.

**RocmInfer today:** Has device-side route grouping (`moe_group_routes_f32`) and
device-resident MoE (`run_grouped_moe_device_resident`, 0 sync for qwen35moe decode).
The per-expert loop with host round-trip is the default where a cache is needed.

**Verdict:** The device-resident path exists but is per-route (no cross-expert weight
reuse). Extending device-side LRU decision to the shared pool is compile/test
territory (kernel work). **Reference for now; the host-side SpecMD Least-Stale
(PR #2) is the current shared-pool policy.**

### Mira per-layer hot set (arXiv:2609.38090)

**Finding:** Per-layer LRU of K slots: K=2→0%, K=8→14.1%, K=64→49.3% hit rate. But
the hottest 6 experts/layer (2.3% of slots, ~225 MiB) carry 42% of acquires. The hot
core is real, narrow, and cheap to hold.

**RocmInfer today:** `ExpertResidency` has `set_protected(layer, expert)` and
`note_use(layer, expert)` heat tracking, but nobody auto-populates the protected set
from observed heat.

**→ Build: auto-protect top-K hottest experts per layer after a warmup window.**
Host-side, uses existing primitives, can't change output (protection only prevents
eviction of already-resident experts).

### SeqMoE deadline-aware prefetch (arXiv:2609.12978)

**Finding:** Synchronous expert loop puts miss latency on the critical path (29.4 ms
of a 60.6 ms step). With corpus pre-warmed: 0 promotions, 35.0 tok/s vs 16.5.

**RocmInfer today:** Background prefetch exists (worker threads, bounded ring).
`ROCMINFER_RDNA2_MOE_PREFETCH` and warm-start budget (`ROCMINFER_RDNA2_WARM_START_MIB`)
are wired. The demand-miss fallback is still synchronous.

**Verdict:** The async prefetch infrastructure exists. Improving it to be
deadline-aware (layer-distance priority) is host-side but requires understanding the
prefetch ring's current scheduling. **Medium effort, host-side.**

### FATE adjacent-layer prefetch (arXiv:2502.12224)

**Finding:** Predict next layer's experts from current layer's routing. Reuse distance
1-6 tokens.

**RocmInfer today:** Route profile provides warm-start ranking. No per-token
next-layer predictor.

**Verdict:** When the corpus fits VRAM (our 12 GB card, small models), a predictor's
value is cold-start only. After one pass, nothing to predict. **Low priority for our
hardware; high priority for SSD-streamed models that exceed VRAM.**

---

## 5. What to build now (host-side, compile-free, safe)

Ranked by value × safety. Items marked **✓ Done** were implemented in this commit.

### Build 1: Adaptive Phase 0 — Dispatch observability ✓ Done

Env-gated (`ROCMINFER_RDNA2_DISPATCH_LOG=1`) stderr log in `matmul_f32()` and
`attention_gqa_f32()` that records: quant type, M (rows), K, N (tokens), gather
mode; attention tokens, head counts, head_dim, non_causal, split mode.

**KIAE wiring:** `write_trace()` now feeds `adaptive::KIAE` with
`KernelCandidate` entries (name, tok_s from device_ms, correct=true, hw=device
name) and populates `mip_.kernels` with `KernelStat` entries (name, launches,
device_ms, host_ms, bytes). KIAE's `best()` (correctness-first selection) and
the MIP kernel profile are no longer empty shells.

**Safety:** env-gated, off by default, stderr-only. Cannot affect inference path
when disabled. KIAE/MIP population happens at finalize time (post-inference).
**Files:** `src/ops/ggml_ops.hip`, `src/runtime/engine.cpp`.

### Build 2: Mira per-layer hot-set auto-protection ✓ Done

After a warmup window, the runtime calls `AdaptiveEngine::hot_experts(layer, k)`
every 128 prefetch calls to identify the top-K hottest experts per layer by
observed routing count (lock-free relaxed atomic reads). Those experts are
marked non-evictable via `TieredWeightCache::set_protected()`. Previously
protected experts that drift out of the hot set are unprotected. Env-gated
`ROCMINFER_RDNA2_HOT_SET=K` (default 0 = disabled).

The sibling engine measured: hottest 6 experts/layer (2.3% of slots, ~225 MiB)
carry 42% of all acquires. Protecting them is cheap and high-value.

**Safety:** protection only prevents eviction of already-resident experts. If a
protected expert is not resident, `acquire()` still loads it. Cannot change
output — the router remains authoritative. Lock-free counter reads, throttled to
every 128 calls (~3 forward passes).
**Files:** `src/adaptive/adaptive.{h,cpp}`, `src/runtime/gguf_runtime.{h,cpp}`,
`src/runtime/gguf_runtime_impl.h`, `src/runtime/engine.cpp`.

### Build 3: Edge0 incremental expert stack (next)

Keep the previous decode step's per-expert pin stack and rewrite only the slots
whose routed expert changed. The paper evaluation says: "It cannot change output,
so the gate is runtime plus bit-identical tokens, not quality."

**Safety:** output is bit-identical by construction (same experts, same weights,
same compute). The only change is avoiding redundant pin/unpin and view rebuild work.
**Files:** `src/runtime/gguf_runtime_impl.h` — decode MoE path.
**Status:** Needs careful study of the per-step expert visit structure. Medium effort.

---

## 5a. Adaptive engine subsystems — defined but not yet wired

The adaptive architecture is already implemented as a set of C++ classes in
`src/adaptive/adaptive.{h,cpp}` and an `AdaptiveEngine` orchestrator. The
observation hooks (routing, priority, hot-set) are wired into the runtime. The
following subsystems are fully defined but not yet connected to the inference
path — they are the next wiring targets:

| Subsystem | Defined | Wired | What's missing |
|---|---|---|---|
| **CapabilityManifest** | ✓ | ✓ | Could be richer (per-layer quant types, KV format, backend states) |
| **Observer** | ✓ | ✓ | `record_dense_activation` not called for dense models |
| **MIP** | ✓ | ✓ | `mip_.kernels` now populated. Task-conditioned profiles not populated. |
| **AIRS** | ✓ | ✓ (this commit) | NaN/overflow detection points now call `report_error()`. ErrorDetected events published. AIRS records persisted in `finalize()`. |
| **URIM** | ✓ | ✓ (this commit) | Budget configured from device facts at load. Usage synced from cache stats at inference boundaries. `vram_pressure()` returned; backpressure set when >0.9. |
| **MERM** | ✓ | Partial | `prefetch_hint()` not called (priority comes from `expert_priority` counters instead). `ResidencyInfo` (load_cost_ms, reuse) not tracked. |
| **KIAE** | ✓ | ✓ | Now fed from trace. `best()`/`validate()` not consulted at dispatch time (no autotuning loop yet). |
| **IVAC** | ✓ | ✗ | `check_f32`/`check_quant` not called during inference for correctness verification. |
| **ARLS** | ✓ | ✓ | `reward()` called at finalize. `credit_expert()` (causal credit) not called. |
| **EventBus** | ✓ | ✓ (this commit) | InferenceStarted/Completed, ErrorDetected, CapabilityManifestCreated, ModelProfileExported events published. |
| **AsyncWorker** | ✓ | ✗ | Worker pool exists but no tasks submitted (finalize runs synchronously). |

**Remaining unwired:** IVAC (correctness verification), AsyncWorker (async
finalize), MERM prefetch hints (superseded by `expert_priority` counters).
These are lower priority — IVAC needs golden vectors, AsyncWorker needs careful
finalize ordering, and MERM is effectively replaced by the lock-free counter
priority system.

---

## 6. What needs compile/test (deferred to the Windows machine)

These are kernel-level or require HIP compilation:

| Technique | Source | Potential | Why deferred |
|---|---|---|---|
| V_DOT8_I32_I4 packed i4 | ISA coverage §6 | 8.59× | Kernel rewrite, needs compile |
| V_DOT2_F32_F16 packed FP16 | ISA coverage §6 | 2.06× | Kernel rewrite |
| 64/128-token prefill tile | Extension §4.3 | Halves weight traffic | New kernel family |
| global_load_lds + LDS double-buffer | Extension §5 | Overlap load/compute | Kernel rewrite |
| Fused MoE per layer (3 kernels not 40+) | Extension §5 | Launch reduction | Major kernel work |
| Device-side LRU decision + in-graph fill | Kraken #29949 | 1.55× at equal budget | Kernel + graph work |
| PagedAttention KV | arXiv:2309.06180 | 2-4× throughput | Touches every attention kernel |
| Flide exact forking | arXiv:2610.42148 | 9.5× for decisions | Mask + recurrent path |
| Unmerged LoRA adapter | Edge0 §3.2 | Adapter serving | New loading infrastructure |
| LowRAM value amortisation | arXiv:2611.07025 | 4× KV compression | Lossy, needs checkpoint |

---

## 7. Priority order

1. ~~**Dispatch observability + KIAE wiring**~~ ✓ Done — `ROCMINFER_RDNA2_DISPATCH_LOG`,
   KIAE/MIP kernel stats from trace.
2. ~~**Mira per-layer hot-set**~~ ✓ Done — `ROCMINFER_RDNA2_HOT_SET=K`, auto-protects
   top-K hottest experts per layer from the adaptive routing counters.
3. **Edge0 incremental stack** — keep previous step's expert stack, rewrite only
   changed slots. Bit-identical output, measurable decode win.
4. **Wire AIRS** ✓ Done — NaN/overflow detection calls `report_error()`.
5. **Wire URIM** ✓ Done — budget from device facts, usage synced at inference boundaries.
6. **Wire EventBus** ✓ Done — InferenceStarted/Completed/ErrorDetected events published.
7. *(compile/test)* Block64/128 prefill GEMM — the deep review's biggest dispatch hole.
8. *(compile/test)* Device-side LRU for shared pool — Kraken's 1.55× at equal budget.
9. *(compile/test)* PagedAttention → Flide → scoring surface — the paper evaluation's
   storage → metadata → consumer order.

---

## 8. Key principle from the adaptive architecture

> **Inference must remain independent of learning, while verified learning must
> continuously improve future inference decisions.**

Every host-side technique above respects this: the capability manifest and dispatch
log are observation-only (never block inference); the hot-set protection uses
already-computed heat data (no extra inference work); the incremental stack changes
only host-side bookkeeping (same kernels, same weights, same output). The router
remains authoritative in every case.
