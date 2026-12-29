# Full-stack performance trace and rewrite backlog (gfx1031)

## Why this exists

The user-visible problem is cross-model: prefill and decode are far below the
expected performance on dense, MoE, low-bit/ternary, and long-context models.
This document consolidates the existing execution maps, source audits, traces,
and fresh matched Qwen3.5 experiments into a falsifiable rewrite plan. It is
not a claim that the performance goal has been met.

The 6700 XT target is the user-stated floor of about 2,500 tok/s prefill and
100 tok/s decode on the stated representative workloads. The stronger
3,000+/120+ figures are stretch goals. These are goals, not conclusions drawn
from the non-matched published numbers in the prompt.

## Finding in one sentence

There is no single loader bug explaining every model. The engine has a shared
host/cache/launch pipeline that often serializes work, and several independent
format/family kernels then run inefficiently. The worst measured path differs
by model: Q8 dense GEMM, MXFP4 grouped MoE, IQ mixed-expert/sparse-attention,
PQ2_0 matmul, or a long-context path with extreme synchronization and staging.

This is consistent with the data—not a defense of the existing results. The
scores have been bad for a long time because work was marked “implemented” or
“wired” without proving full-model throughput, overlap, occupancy, or matched
performance. The rewrite work must close that gap.

## 5W1H / causal map

| Question | Evidence-backed answer |
|---|---|
| Who/what is slow? | Llama Q8 dense, Qwen35 MXFP4 MoE, DeepSeek4/4.1 mixed quant + sparse attention, Inkling grouped NF/MoE, Bonsai PQ2, and Qwen long-context ROT4 paths all have distinct hot spots. Existing matrix values are not one matched suite. |
| What is slow? | Kernel math/tiling in dense and low-bit matmuls; expert read and H2D admission; per-layer route D2H/sync; underfilled or excessively split grids; and many small dispatches. These are separate costs. |
| Where? | Main control path in `src/runtime/gguf_runtime_impl.h` and `src/runtime/engine.cpp`; generic quant kernels in `src/ops/ggml_ops.hip`; per-format CPU/reference logic in `src/ops/ggml_host.h`; expert storage/cache in `src/moe/{expert_store,tiered_weight_cache,prefill_stager}.cpp`; per-family composition under `src/families/`. |
| When? | Prefill is worst when many experts become active, prompt chunks repeat expert reads, or a dense/quant kernel cannot reuse weights across enough token rows. Decode is worst when each token reloads cold expert payloads and route/sync/launch overhead is paid serially. Long-context mode can amplify both via KV/ROT and many small stages. |
| Why? | The default grouped prefetch API submits work before the grouped layer, but the current async host-batch future is joined by the first acquire; it therefore does not prove overlap with the current layer's GPU compute. `PrefillStager::stage_layer` has no runtime call site. Several paths still fence per layer/batch. Kernel dispatch has type/shape-specific routes with different correctness and utilization. |
| How to prove/fix? | Establish matched, untraced baselines; split file-read/H2D/route/kernel time; collect actual CU/occupancy/LDS/VGPR/cache metrics; rewrite one bottleneck family/quant at a time; require oracle + greedy-ID parity + memory caps + no-hang stress before A/B acceptance. |

## Dataflow (actual points to trace)

```text
GGUF metadata/tensor map
  -> budget planner (dense pins + expert VRAM slots + host slots + KV/state/scratch)
  -> mapped file / stored quant payload
  -> prompt tokenization and family chunking
  -> embedding / norm / dense projections / router
  -> route_topk on GPU
      -> currently common host MoE path: D2H IDs+weights, stream wait,
         CPU histogram/CSR, H2D route metadata, expert prefetch/acquire
      -> optional family-specific device-route path (not universally proven)
  -> grouped gate/up -> activation -> grouped down/scatter -> shared branch
  -> attention/GDN/MLA/QSA/ROT KV path -> residual -> next layer
  -> logits/sampler -> next decode token
```

Trace each arrow with non-overlapping wall-time accounting. “Kernel sum,”
“device timeline,” “positive gaps,” “host spans,” and transfer time are not
interchangeable. Several spans overlap, and some trace summaries report zero
wait despite hundreds/thousands of sync calls. Fix the measurement model before
using a single aggregate number to assign blame.

## Cross-model evidence from current trace artifacts

The traces below are diagnosis, not matched benchmark scores. In particular,
the 16K ROT4 traces are long-context diagnostics and must not be compared to
short-prompt tok/s. Software-estimated bandwidth is not a hardware counter.

| Model/path | Measured trace evidence | Root-cause implication |
|---|---|---|
| Llama 3.2 1B Q8_0 | `llama-q8-current-p512.jsonl`: 113 Q8 linear ops take 107.82 ms (88.5% of 121.83 ms traced device work); only 1.1 MiB H2D is recorded during the trace; software-modeled bandwidth is 78.2 GB/s. | Loader-only explanation is false for this dense prefill. Q8 tiled GEMM is the first rewrite target; current 64x128 tile re-stages weights per 128-token group. Need actual counters/ISA to separate occupancy, instruction issue, and cache behavior. |
| Qwen3.5-35B-A3B MXFP4 | `qwen35-ssd-p32-scopes.jsonl`: 43.60 ms grouped gate/up, 26.07 ms dense MXFP4, 17.20 ms down/scatter; 40 route waits total 331.40 ms; 1,772 read spans 828.55 ms / 2.91 GiB and 2.85 GiB H2D. | Both device math and serialization/streaming are real. Host route grouping itself is only 30.3 us. Batching disk submissions reduced count but did not improve warm throughput; route-device prefill experiment regressed about 5% in alternating repeats and was removed. |
| DeepSeek-V4-Flash | `deepseek-v4-flash.jsonl`: Q8 linear 50.4% device time, IQ2_XXS grouped gate/up 21.5%, F16 linear 15.7%, IQ2_XXS down 12.3%; 82.2% trace timeline idle; 34,993 sync calls; 117.39 GiB H2D recorded. | The dense Q8/F16 and grouped IQ2 kernels both matter; timeline serialization/weight placement is also severe. Route and transfer spans need family-specific attribution. |
| DeepSeek-V4.1-Flash | `deepseek-v41-flash.jsonl`: Q5_K linear 19.4%, IQ2_XXS gate/up 14.4%, IQ1_M gate/up 13.5%, sparse attention 9.7%, IQ2_XXS/IQ1_M down 16.4% combined; 36.46 GiB H2D; 975 sync calls. | Mixed quant expert kernels and sparse attention must be optimized independently. The current trace's sync wait total is zero despite 975 calls: synchronization telemetry is incomplete. |
| Inkling-2 26B ROT4 diagnostic | `inkling-26b-rot4-ctx16k.jsonl`: gate/up 235.76 ms (52.5%), down 120.10 ms (26.7%), Q4_K dense 14.3%; 7.27 GiB H2D and 24.80 s expert-read spans; 431 sync calls. | Native NF/Inkling grouped kernels plus a real read/compute conveyor are necessary; this is not explained by the Llama dense kernel. Re-capture after native-bit runtime fixes because this artifact predates some current support. |
| Bonsai-2 27B PQ2_0 | `bonsai2-27b-pq2-profile.jsonl`: PQ2_0 matmul 2.47 s, 98.3% device work, 25.8 GB/s modeled bandwidth; only 463,760 B H2D. | PQ2 decode/compute is the blocker. Streaming/cache changes cannot plausibly fix it; rewrite the PQ2 kernel and inspect wave occupancy, instruction mix, and table loads. |
| Qwen3 27B ROT4 long context | `qwen3-27b-rot4-ctx16k.jsonl`: 135,600 kernel launches, 86,783 syncs, 49.60 s timeline, 46.29 s (93.3%) positive gaps, 126.47 GiB H2D; Q4_K/Q6_K dominate actual kernel time. | Critical long-context scheduling/serialization failure. Audit why operations expand to many launches and why syncs are in the decode/prefill loop; do not start with KV compression assumptions. |
| Qwen3 131B ROT4 long context | `qwen3-131b-rot4-ctx16k.jsonl`: Q5_K 31.5%, IQ2_XS MoE gate/up 15.5%, down 11.7%, QSA/other layers next; 10.03 GiB H2D and 831 sync calls. | Expert + dense-kernel tuning, and trace sync accounting. It does not exhibit the same 93% gap as the 27B trace, so no cross-Qwen blanket policy. |
| Neutrino2 ROT4 diagnostic | `neutrino2-rot4-ctx16k.jsonl`: Q8_0 77.6%, F32 22.3% of only 53 ms device work; host work 549 ms; trace predates native packed path fixes. | Re-run the current native-bit artifact end-to-end before deriving a performance fix. Separately optimize remaining Q8/F32 output/attention paths. |
| BitNet TQ2 / Bonsai ternary | `bitnet-tq2-rot4-ctx16k.jsonl`: TQ2_0 76.6%, Q8_0 10.0%, attention 6.8%. | TQ2 quant decode/compute deserves a separate tuned path; do not assume PQ2 results carry over. |

### Fresh matched Qwen35 pilot (current rebuilt runner)

Same Q4_K_XL artifact on E:, seed IDs 1..512, context 1024, output 32,
warmup 1, one measured pass per process, 9,000 MiB requested VRAM and
16,384 MiB host cache, no trace. Each run had zero competing ROCMinfer/llama/
rocprof/hip processes and zero active compute engines immediately before launch.
All output IDs matched across the comparisons.

| Chunk | Prefill samples (tok/s) | Decode samples (tok/s) | Median / interpretation |
|---:|---:|---:|---|
| 128 | 255.8, 257.1 | 27.52, 27.98 | p50 256.45 / 27.75 |
| 512 | 318.9, 315.5 | 27.01, 27.77 | p50 317.2 / 27.39 |

For this synthetic fixed-ID p512 pilot, chunk 512 is +23.7% prefill and -1.3%
decode. It is not a natural-prompt or p2048 proof, and the default family chunk
is already 1024 (the 512-token prompt is processed as one chunk); therefore it
does not justify changing the default. The result shows that explicit 512 vs
128 materially changes prefill and that decode must be watched alongside
workspace/cache residency.

Separate MXFP4 switch ABBA pilot at chunk128: MXFP4 prefill off samples
219.8/219.8 tok/s; on samples 241.9/242.1 tok/s (+10.1% median); decode
medians 27.93 vs 27.79 tok/s (effectively unchanged); all IDs match. The
FP16-dot2 route is already the default on these shapes. Keep it; do not
mistake an opt-in control A/B for a new default improvement.

The prior experimental Qwen35 expert-major/device-route prefill path measured
92.7 tok/s median versus 97.5 tok/s host path in a separate ABBA setup and
produced the same tested IDs. It was removed. This rejects that implementation,
not the broader possibility of a correct resident-only device route.

## Cross-cutting code findings

1. **Streaming is not a conveyor today.** `TieredWeightCache::prefetch_host_batch_async`
   uses a bounded future and reserved host slots, but `acquire()` calls
   `finish_pending_host_batch()` before lookup/use. The generic prefetch is
   requested before grouped execution, so the first acquire joins it. This can
   overlap CPU grouping but does not demonstrate host read/H2D of expert batch
   N+1 overlapped with GPU compute for batch N. `TieredWeightCache::stage_layer`
   and `PrefillStager::run_layer_blocking` have no production call site.
2. **Route fences are frequent.** Qwen35 host routing performs D2H route IDs
   and weights followed by `stream.synchronize()` once per layer. DeepSeek and
   Inkling traces show hundreds to tens of thousands of sync calls, but most
   traces do not attribute wait time to named spans.
3. **One public “device-route” flag is not one proven route.** It has distinct
   Qwen4 and family paths; old docs say it bypasses host grouping broadly, while
   Qwen35 correctness/performance evidence says that cannot be assumed.
4. **Profiler gap.** The installed ROCm 7.2 bin contains `rocgdb.exe` but no
   `rocprof*` tool. ROCgdb is a debugger, not an occupancy/counter profiler.
   Existing traces provide launch geometry and software estimates, not actual
   CUs, waves, VGPR/LDS allocation, cache hit rates, or DRAM/PCIe counters.
5. **Benchmark/trace contract is inconsistent.** 16K ROT4 diagnostic traces
   are intermingled with short p512/tg128 score rows. `analyze_trace.py` can
   say host work dominates and report “idle” near zero while named host spans
   exceed the kernel timeline; it does not produce mutually-exclusive wall
   time buckets. A subset of traces has hundreds of syncs but zero measured
   wait. Fix instrumentation before using it as a root-cause oracle.
6. **Dispatch candidates are not all correct.** The current `--quick`
   dispatch matrix exits nonzero with 54 experimental-route mismatches across
   Q8_0/MXFP4/Q4_K. For MXFP4, 64x128 differs from decode/default by about
   0.0018–0.0023 at M=12..32 and is slower there; at M=64 it matches the
   reference default. Experimental routes must not be promoted just because
   they are faster or finite.
7. **Docs disagree with current code.** `docs/ARCHITECTURE.md` and the MoE
   redesign describe parts of `src/moe` as zero-callsite scaffolding, while
   `TieredWeightCache` is used by current runtime acquisition/prefetch paths.
   Several research/remaining-implementation lists still mark already-wired
   features “future” or imply broad guarantees. Reconcile status after the
   trace/benchmark contract is fixed.

## Rewrite tasks (Pareto order)

### P0 — Benchmark and trace truth (blocks every performance decision)

- Create one current-build matched suite: p32/p512/p2048/tg128, fixed real
  prompt tokens and separate synthetic-ID tests; five ABBA samples; exact
  command, flags, context, chunk, cold/warm label, IDs/logit checks, median and
  spread. Keep `llama-bench` comparisons on identical model/quant/seed/shapes.
- Preflight before every GPU run: no inference/test process, zero compute
  engine, no existing GPU workload; sample CPU, dedicated VRAM, shared GPU RAM,
  process working set/private bytes and disk counters during run; one GPU
  process only. Preserve volume cache state rather than clearing it destructively.
- Rewrite trace timing into disjoint buckets: CPU submit/blocked time, stream
  device timeline, kernel durations, route-wait events, file read, H2D/D2H,
  allocator time. Give every sync a caller/site/reason and wait duration.
- Add a GPU profiler availability gate. Build/install the Windows ROCm profiler
  separately from ROCgdb; capture representative kernel ISA and actual waves,
  VGPR, LDS, cache, memory, and occupancy counters. Until then mark these
  hardware limits “unknown,” not “99% utilized.”
- Acceptance: repeated results reproduce within a stated variance and trace
  totals reconcile. No optimization is merged based on trace-enabled tok/s.

### P1 — Shared bounded expert conveyor (all MoE families)

- Design a bounded per-layer conveyor: reserve exact quantized host slots for
  the next active expert batch; while GPU computes batch N, worker reads batch
  N+1; event/lease protects source host slot through H2D and device slot through
  consuming kernel; backpressure when slot capacity is reached; cancellation,
  exceptions, and model teardown join safely.
- Keep exact route IDs/weights and current stored quant bytes. Do not dequantize
  whole experts/model into RAM; no eager full expert preloads. Honor configured
  VRAM and host budgets including metadata/workspaces.
- First integrate in Qwen35 and Inkling where current traces show large read
  spans; then Qwen3/Qwen4/DeepSeek only through family-specific parity gates.
- Compare sequential vs conveyor under cold-ish and warm OS-cache conditions;
  prove overlap by event timeline and disk/H2D counters, not fewer read calls.
- Acceptance: identical full token IDs, no cache-slot reuse race, no GPU hang,
  memory within cap, and improved end-to-end prefill/decode on each enabled
  family. If a family does not win, leave it on its measured fallback.

### P2 — Dense Q8/Q4/Q5/Q6 matrix pipeline (Llama, dense models, dense branches)

- Rewrite the gfx1031 Q8 prefill matmul around the traced shape family. Current
  64x128 tile stages the same weights for each 128-token tile; inspect ISA and
  occupancy first, then prototype a wider/reused tile or split-K/weight
  stationary strategy that fits LDS and keeps enough workgroups resident.
- Sweep `M`, `N`, and `K` with actual matrices from Llama/Qwen/DeepSeek, not
  only synthetic random weights. Benchmark Q8_0, Q4_K, Q5_K, Q6_K. Keep a
  separate small-M decode route and medium/large-M prefill route.
- Remove FP16/FP32 conversion or re-read costs only where exact math contract
  permits. Verify with quant oracles and multi-layer greedy IDs.
- Acceptance: hit at least 7,643 tok/s p512 and 163 tok/s tg128 on the
  user-specified matched Llama Q8 baseline; then retain the requested extra
  margin over the agreed current Llama.cpp reference. No decode regression.

### P3 — MoE grouped-kernel families

- Qwen35 MXFP4: tune grouped gate/up, dense MXFP4, down/scatter separately;
  record shape (`T`, active experts, count histogram, rows, K), LDS/VGPR, waves,
  decode table/per-element decode and FP16-dot2 issue rate. Test token-row reuse
  and expert batch size. Current measured hot kernels account for ~81% of
  summed kernel time in the named trace.
- DeepSeek4/4.1: separate IQ2_XXS/IQ2_XS/IQ1_M gate/up/down from Q8/Q5_K dense
  and sparse attention; build accurate per-type shape matrices and avoid
  forcing one grouped tile across unlike codebooks.
- Inkling: profile the native NF/Trellis `gate_up` and `down` paths by bit/group
  layout, then benchmark the fused activation/reduction route against current
  kernels. Keep group64 and group128 exact paths validated.
- Qwen3/Qwen4: separately map GDN, QSA/MLA/attention, expert and MTP layers;
  address the Qwen3 27B ROT4 launch/sync explosion before kernel tuning.
- Acceptance per family: independent output oracle, full output IDs, matched
  p512/p2048/tg128, no fallthrough to silent-zero/unsupported route, and exact
  GPU/host memory envelope.

### P4 — Ternary and very-low-bit dense kernels

- Rewrite PQ2_0, PTQ1_0, TQ1_0/TQ2_0 decode kernels; Bonsai PQ2 is 98.3% of
  device time at only 25.8 GB/s modeled bandwidth. Investigate serial nibble/
  trit reconstruction, lookup placement, integer dot path, row/tile occupancy,
  and redundant scale decode.
- Add representative real GGUF block fixtures and reference outputs. Compare
  per-element decode versus block decode/reuse; measure small-N underfill and
  large-N bandwidth. Do not infer that the Q8 or MXFP4 solution transfers.
- Acceptance: exact block decode, model perplexity/token IDs, measured kernel
  and end-to-end gains, no whole-model RAM dequantization.

### P5 — Route/attention/long-context scheduling

- Qwen3 27B ROT4: explain 135,600 launches/86,783 syncs/93.3% positive gaps;
  isolate a short-context baseline then add context incrementally. Test each
  KV format/path (BF16, INT8, ROT4, paged/host) for the exact family.
- DeepSeek sparse attention: capture Q/K/indexer/paged/MLA shapes, verify
  page/row strides and reductions, then tune independently from experts.
- Replace per-layer full stream synchronizations only when a specific event
  dependency is sufficient and proven by slot-lifetime tests. A stream event
  does not magically overlap work on the same dependency chain.
- Acceptance: no missing/duplicated tokens, no stale KV/page state, no hang at
  16K and larger contexts, bounded CPU/GPU memory, and measured decode benefit.

### P6 — Decoder, loader, and memory invariants (all model families)

- Build a GGUF tensor ledger from file offsets/quant types through mapped read,
  host slot, VRAM slot, and kernel pointer for every tensor class. Hash exact
  stored bytes at bounded sample sites; prove quantized payload stays quantized
  unless an explicitly bounded activation/temporary is produced.
- Audit every device dispatch and CPU fallback for supported type, dimensions,
  strides, alignment, tail behavior, aliasing, and failure propagation. No
  silent-zero fallback. Reconcile host dot/dequant against upstream gold for
  every standard/custom quant.
- Add stage-specific counters: model map bytes, host file-read bytes, host
  admission bytes, H2D bytes, initial pinned dense bytes, transformed bytes,
  current/peak VRAM, current/peak process RAM/commit, and KV/workspace. Existing
  `weight_uploads` alone is not proof of total weight placement.
- Acceptance: every model path loads and generates the expected IDs, resident/
  streamed expert payload hashes match, configured caps hold under stress, and
  GPU remains responsive on repeated/cancelled runs.

### P7 — Only after the baseline kernels: dispatch/fusion/speculation

- Retune dispatch by `{family, quant, shape, resident fraction, context}`;
  default only routes with exact oracle and repeated end-to-end wins. The
  current dispatch matrix's 54 failures are rejected candidates, not wins.
- Evaluate graph capture and launch fusion on decode separately. Many small
  launches are visible for Qwen ROT4 and DeepSeek, but reducing launch count
  cannot mask a slow PQ2/Q8/IQ kernel or expert-transfer wall.
- MTP/speculation is an independent final layer: measure acceptance and
  end-to-end decode after baseline token throughput is healthy. Never use it to
  hide a slow non-speculative path; require the established acceptance gate.

## Task execution order and dependency gates

```text
P0 truth/telemetry
  -> P1 bounded overlap + P2 dense Q8/Q4/Q5/Q6 in parallel branches
  -> P3 family/quant kernels and P4 ternary kernels
  -> P5 long-context/attention scheduling
  -> P6 full loader/runtime invariant suite across all artifacts
  -> P7 dispatch/fusion/speculation only after the above evidence
```

P0 is a blocker for claims; P1/P2 are the largest immediate Pareto targets.
P3/P4 are required for the user's all-model goal. P5/P6 preserve long-context,
streaming, CPU fallback, and memory requirements while optimizing. No task is
“done” because a file builds or a flag exists: each needs correctness,
GPU/CPU activity and utilization evidence, p50/p90 performance, and a stated
resource envelope.

## Files and evidence used

- Existing maps: `docs/ARCHITECTURE.md`, `docs/FAMILY_FLOWCHARTS.md`,
  `docs/MOE_STREAMING_REDESIGN.md`, `docs/research/LLM_COMPONENT_MAP.md`,
  `docs/research/INFERENCE_LOOP_FULL_SURVEY.md`.
- Existing cross-model/trace analysis: `docs/research/CROSS_MODEL_SHARED_PIPELINE_AUDIT.md`,
  `docs/research/INFERENCE_ENGINE_COMPARATIVE_RESEARCH.md`,
  `docs/research/SHERLOCK_TRACE_Q8_PREFILL.md`,
  `docs/research/SHERLOCK_TRACE_QWEN35_STREAMING.md`.
- Existing raw traces: `artifacts/traces/sherlock-2026-12-29/` and
  `artifacts/traces/model-diagnostics/`.
- Primary implementation: `src/runtime/gguf_runtime_impl.h`,
  `src/runtime/engine.cpp`, `src/runtime/kernel_policy.h`,
  `src/moe/expert_store.cpp`, `src/moe/tiered_weight_cache.cpp`,
  `src/moe/prefill_stager.cpp`, `src/ops/ggml_ops.hip`,
  `src/ops/ggml_host.h`, and `src/families/*/forward.cpp`.
