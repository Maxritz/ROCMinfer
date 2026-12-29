# Comparative Inference Research: Qwen Dense and MoE on gfx1031

## Executive finding

The useful ideas in Strata, Basalt, Magnitude, and llama.cpp are mostly dataflow
and residency policies, not kernels that can be copied unchanged. Strata and
Basalt are CUDA-oriented and Basalt targets Blackwell; their architecture-specific
instructions are not gfx1031 implementations. ROCMinfer already has quantized
expert storage, bounded host/VRAM tiers, route tracing, FATE prediction, and
grouped MoE paths. The highest-value gap visible in the current Qwen3.5 trace is
that file movement and route fences leave long periods with little GPU work.

Do not claim a speedup from the just-added batched positioned-read experiment:
it reduced the trace from 1,772 per-expert read submissions to 40 per-layer
batch submissions, but its untraced warm-cache A/B was effectively tied
(20.05 vs 20.0 tok/s median, two observations each), with exact output-ID hash
agreement. It remains opt-in. The Qwen3.5 short-prompt result is nowhere near
the requested improvement target; this comparison is a diagnosis, not a finish.

## What the other projects actually suggest

| Project | Mechanism worth studying | What transfers to ROCMinfer | What does not transfer directly |
|---|---|---|---|
| RustingStrata / Strata | Group token rows by expert, load/consume an expert once per group; overlap next-layer staging with current-layer work using bounded double buffers and events. | Expert-major grouped execution, reuse of a loaded expert across prompt rows, and explicit event-lifetime tests. | CUDA kernels, `cp.async`, NVIDIA peer-copy assumptions, and claimed throughput across different models/hardware. |
| Basalt | Qwen-specific prompt chunking and bounded ahead-of-time expert staging; seed residency from the current prompt’s expert histogram. | A limited, route-informed next-layer read-ahead window with hard slot caps and handoff waits. | Blackwell-specific kernel tuning and GPU/CPU split values without ROCm measurements. |
| Magnitude | A bounded “conveyor” that reads cold experts ahead, computes the current group, and applies backpressure/leases; preserve quantized expert data until compute. | The ownership model for safe asynchronous read/stage/consume and a latency-aware queue, adapted to Windows overlapped reads + HIP events. | Its performance claims or implementation choices as proof of gains on Windows/gfx1031. |
| llama.cpp MoE cache | Tiered VRAM/host LRU and a small-batch device-side lookup/miss strategy, with different handling for larger prompt batches. | Compare device-routed resident hits against CPU route readback, with explicit threshold by token rows and active-expert density. | CUDA graph mechanics or thresholds copied verbatim to HIP. |

Project references: [Strata benchmark notes](https://github.com/RustingStudio/RustingStrata/blob/main/docs/BENCHMARKS.md), [Basalt Qwen configuration](https://github.com/jesdga95/basalt/blob/main/docs/configuration/index.md), [Magnitude](https://github.com/magnitudedev/magnitude), [llama.cpp MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md). These are design references and project-authored claims, not independent proof of ROCMinfer performance.

## ROCMinfer trace facts and implications

Target in this report is the RX 6700 XT (gfx1031), with the Qwen3.5-35B-A3B
Q4_K_XL artifact on E:. In the 32-token, chunk-128 Sherlock trace, only about
107 ms of kernel time occurred across a 1.07 s device timeline; 40 route-readback
wait spans totalled about 331–346 ms. The fresh batched-read trace reports
731 ms in 40 batch-read calls (2.71 GiB), 346 ms in route waits, and about 3.40 ms
in the aggregate expert-acquire spans. These spans can overlap in wall-time
semantics; do not add them as disjoint time buckets. File-system bytes do not
prove physical SSD reads because Windows caching is uncontrolled.

The source path preserves quantized GGUF planes when reading experts. The
current trace does not prove a whole-process RAM ceiling or peak dedicated VRAM;
report the cache budgets separately from process working set/commit and GPU
memory counters. The host cache configuration is a cap for that tier only.

## Pareto-ordered engineering work

### 1. Replace serial route fences where correctness permits

Qwen35 prefill with 32 rows exceeds the resident device-route path’s default
8-token cap and falls back to D2H route IDs/weights plus one synchronization per
layer (40 layers, 40 waits). Prototype an expert-major route plan for batches:
compact routes on device, group token-row indices per expert, execute resident
experts in groups, and only hand cold/missing expert IDs to the host. Do not
just raise the token cap: that can repeat expert-weight work and increase VRAM.
Measure row/expert distributions and use explicit thresholds. Start with
resident-only exact-ID tests; preserve the existing host fallback for misses.

### 2. Make asynchronous expert staging truly overlap compute

The current prefetch API is invoked before the layer’s grouped work and its
batch-read option changes submission granularity, not overlap. A useful design
must create a bounded queue of exact quantized planes, own each host slot until
its H2D completion event, and keep the device slot pinned until the consuming
compute event. Run next-layer I/O only after routing evidence exists; avoid
speculative reads from unverified route predictions. Apply backpressure instead
of growing RAM/VRAM. The existing `PrefillStager` callback/slot lifetime cannot
be wired in as a pointer collector without changing those semantics.

### 3. Tune dense and MoE kernels independently by shape

The Qwen35 trace ranks MXFP4 gate/up, dense MXFP4, and MoE down/scatter as the
largest measured kernel categories after host gaps. Capture ISA, occupancy,
LDS usage, wave count, and bytes moved for representative shapes before editing.
Then compare tile/block variants per prompt-row count and quant family. Keep
only wins that retain greedy IDs and do not regress decode. Strata’s LDS staging
and reuse is a hypothesis for ROCm, not a drop-in shader.

### 4. Model-specific policy, not one global “fast” setting

For Qwen dense and MoE, benchmark a matrix of prompt rows/chunk size, active
experts, resident fraction, VRAM/host budgets, and SSD file-cache state. Qwen
families differ (GDN/attention mix, expert dimensions, QSA/MLA, and quant); do
not carry a Qwen3.5 result to Qwen4 or Qwen3.8 Flash. For small decode batches,
weight reuse and route overhead dominate differently from prompt prefill.

## Falsifiable test plan

1. Establish repeated untraced baseline for each fixed model/quant, seed IDs,
   context, chunk, cache budgets, and prompt/decode lengths. Record median and
   dispersion, plus exact generated token IDs.
2. Preflight process list, GPU compute utilization, CPU, dedicated GPU memory,
   process working set and commit before and during each run. One GPU workload
   at a time. Abort if GPU state is occupied or memory exceeds configured caps.
3. Collect a short Sherlock trace to localize the changed phase; use separate
   disk counters where available and explicitly label Windows file-cache state
   as unknown unless controlled by a safe method.
4. Test small resident-only route batches first, then host-miss fallback, cache
   eviction, cancellation/error paths, and repeated slot reuse. Require exact
   greedy IDs and no hangs before performance runs.
5. Use ABBA order for sequential/batched or route-policy comparisons, at least
   five measured samples per variant once the pilot is stable. Report p50/p90,
   not a single best sample. Keep cold and warm experiments separate.
6. Accept an optimization only when its relevant prefill/decode target improves
   repeatably and the other direction, peak RAM/VRAM, and correctness remain
   within agreed limits.

## Local source map examined

- `C:\Users\rr\Desktop\sources\Strata\engine\src\qwen35\q36_engine.cu`
  — grouped expert handling and event-backed staging paths.
- `C:\Users\rr\Desktop\sources\Strata\engine\src\prefill\moe_p1a.cu`
  — staged activation/weight reuse in custom prefill kernels.
- `C:\Users\rr\Desktop\sources\basalt\src\models\qwen4exp\prefill\ahead.cpp`
  — bounded ahead-of-compute staging.
- `C:\Users\rr\Desktop\sources\basalt\src\models\qwen4exp\serve\tiers.cpp`
  — prompt-informed residency seed.
- `C:\Users\rr\Desktop\sources\magnitude\inference\engine\executor\src\experts\conveyor.rs`
  — bounded prompt-group expert conveyor/backpressure.
- `C:\Users\rr\Desktop\sources\llama.cpp\docs\moe-cache.md` and
  `src\llama-moe-cache.h` — tier policy and batch-size-specific routing paths.
- ROCMinfer: `src/moe/expert_store.cpp`, `src/moe/tiered_weight_cache.cpp`,
  `src/moe/prefill_stager.cpp`, `src/runtime/gguf_runtime_impl.h`,
  `src/ops/ggml_ops.hip`, and
  `docs/research/SHERLOCK_TRACE_QWEN35_STREAMING.md`.

## Immediate next implementation target

The next high-value code experiment should be a resident-only, device-side
expert-major route for Qwen35 prompt batches above eight rows, with a hard cap
on route scratch and no cold-expert upload in the first iteration. Add a test
that compares route IDs, output logits, and greedy IDs against the current host
path for multiple rows and repeated expert sets. Then benchmark only that
shape. In parallel, instrument the route-readback wait and H2D completion with
event-specific spans so the measured overlap can be distinguished from an
unattributed stream synchronization. No speculative prefetch should be enabled
by default until exact route agreement and memory bounds are demonstrated.
