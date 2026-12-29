# Sherlock-It Master Trace Runbook — ROCMinfer / gfx1031

## Mission

Find and prove the causes of lost performance or broken behavior in ROCMinfer,
then change only the measured critical path. The target is at least **+20% prompt
processing** and **+50% decode** over the user's matched llama.cpp baseline, while
preserving correctness, model streaming, bounded memory, and feature behavior.
The current Q8 results are a reference point, not proof that other families or
large-model streaming meet these goals.

This is a diagnostic workflow, not authorization to run overlapping workloads.
Every GPU test has a fresh preflight, runs alone, and records its exact command,
environment, model identity, and output. Never force-kill another user's process.
If an unrelated GPU process is active, stop and ask before scheduling the run.

## Sherlock framing: 5W1H

| Question | Required answer in every trace report |
|---|---|
| Who/what | Model + hash, family, quant types, GPU/CPU, build revision and compiler/runtime versions |
| What path | Prefill/decode/CPU/streaming/cache/KV route, selected kernels, fallback route, feature flags |
| When | Cold or warm, first or repeated request, context/prompt/output length, exact measurement window |
| Where | Host tier, SSD, pinned staging, VRAM, CU/kernel, copy stream, cache and KV placement |
| Why | A causal explanation supported by trace/counter/correctness evidence; separate fact from hypothesis |
| How much | Median and spread, tokens/s, wall/device/transfer/sync time, bytes, peak memory, correctness result |

## Pareto ranking rule

Rank suspects by measured contribution to the elapsed critical path, not by code
size, novelty, or visual GPU activity. For each candidate report:

`rank | path | time share | bytes/launches | evidence | confidence | next falsification test`

Prioritize paths covering roughly 80% of elapsed time, but keep memory-safety and
correctness failures as release blockers even when they are not performance
dominant. A kernel-time share is not a hardware bottleneck diagnosis: software
byte estimates do not establish DRAM bandwidth, cache hit rate, occupancy, or
instruction issue. Use a supported profiler/ISA evidence source or label the
hardware-level explanation “unknown”.

## Evidence hierarchy

1. Exact output IDs / logits or reference oracle establish correctness.
2. Repeated matched A/B benchmark establishes a performance difference.
3. JSONL trace attributes time to ops, kernels, transfers, synchronization,
   host spans, and allocations.
4. ISA / profiler counters explain the mechanism (occupancy, VGPR/LDS, cache,
   bandwidth, waves, issue stalls). If unavailable on this Windows ROCm stack,
   state the limitation and do not promote a hypothesis as fact.

## Safe run protocol

Before **each** GPU workload, check that no `rocminfer_run`, benchmark, test, or
other known ROCm workload is active; sample the RX 6700 XT compute engine and
dedicated VRAM; and check CPU load. Use the repo's approved preflight helper if
available. Require GPU compute under 5% and CPU under 25% for a quiet baseline,
while allowing ordinary desktop VRAM/render activity. Recheck if the workload
does not start promptly. Run only one GPU workload at a time. Use serial CTest
for GPU tests. Never use an executable from the llama.cpp reference directory;
the baseline may be imported from a user-provided result file only.

Record one run manifest per experiment:

```text
revision, dirty-worktree note, build dir/config, GPU + driver + ROCm,
CPU + ISA, model path + SHA256 + size, model family/quant, prompt token IDs,
context, chunk, output tokens, warmups, repetitions, cache state, flags,
preflight time + processes + GPU compute + CPU + dedicated/shared VRAM,
stdout/stderr path, JSONL trace path, exact output-ID hash, correctness result
```

Use at least 1 warm-up and 5 measured repetitions for performance claims where
runtime permits. Report median, min/max, and spread. A single run is exploratory.
Do not mix traced and untraced throughput: tracing is diagnostic and can perturb
the result. Keep cold and warm SSD/cache runs separate. Label benchmark token
accounting and whether rates are pooled.

## Trace stages and stop gates

### Stage 0 — Inventory and baseline (no edits)

- Read the architecture/family flowcharts and implementation/status indexes.
- Capture `git status`, revision, build flags, GPU/driver/ROCm versions, CPU ISA,
  and available model files. Preserve the dirty worktree.
- Choose one representative model per path: small dense Q8 for in-VRAM kernels;
  a larger dense model for tiered weights; a MoE model for active-expert routes;
  a model with the target attention/KV variant for long context.
- Establish matched prompt IDs, context, chunk, output length, and warm/cold
  policy against the recorded llama.cpp baseline.

**Stop gate:** do not compare rates unless commands and work are equivalent.

### Stage 1 — Correctness and dispatch map

For each representative family, record expected and selected route for prompt
and decode shapes: quant family, M/N/K, tile, attention/KV route, expert route,
fallback reason, device placement. Run the most specific oracle first, then
end-to-end greedy ID comparison. Check that route toggles change only the intended
path and that an unsupported feature fails clearly rather than silently falling
back to an unmeasured route.

**Stop gate:** no optimization result counts unless exact IDs (or the applicable
reference oracle) pass before and after. For speculative decoding, additionally
require at least 98% draft acceptance; never use it to hide a slow baseline.

### Stage 2 — GPU prefill trace

Use exact token IDs, fixed context/chunk, no generation (`--tokens 0`), one warm-up
and a diagnostic trace. Run the trace analyzer and group by phase, op, kernel,
shape, route, and layer. Attribute:

- kernel sum and critical-path span;
- launch gaps, host enqueue time, synchronization waits;
- H2D/D2H/D2D bytes and event-timed duration;
- allocations/live bytes at trace boundaries;
- quantization, dense/MoE matmul, attention, RoPE, GDN, KV, residual/norm;
- first-token vs later chunk behavior where applicable.

Start from the existing `SHERLOCK_TRACE_Q8_PREFILL.md`; do not overwrite its
baseline. Missing op scopes (attention/GDN/RoPE/family paths) are a trace coverage
gap, not evidence that those costs are zero.

**Falsification:** compare traced op totals against end-to-end wall time and use
one-variable A/B dispatch. If unexplained gaps dominate, instrument the host or
transfer path before kernel tuning.

### Stage 3 — Decode trace

Use a fixed seed prompt and fixed generated-token count; separate prompt setup
from steady-state generation. Trace short and longer decode windows, with warm
weights and a stated cache state. Attribute per-token time to:

- dense quantized weight reads and matvec/GEMV kernels;
- KV read/attention, recurrent/GDN update, sampling and tokenization;
- expert routing/readback, active-expert cache hit/miss, expert load and H2D;
- synchronization, launch gaps, and allocation/reuse.

Report first generated token separately from steady-state tokens. Check that
resident and streamed paths are not accidentally compared as if equivalent.
Test multirow/fused decode only against the same shapes and exact output IDs.

### Stage 4 — CPU and hybrid trace

Run CPU-only and hybrid configurations as distinct experiments. Record selected
CPU ISA at runtime (not merely the build target), threads, affinity, NUMA policy,
RAM bandwidth if available, page faults, CPU utilization, and per-op timings.
Check that CPU work is not serializing GPU submission or competing with SSD
staging. Compare a single controlled thread-count change at a time; don't infer
CPU bottlenecks solely from total CPU percentage.

### Stage 5 — SSD model streaming and memory envelope

For a model that exceeds VRAM, measure cold and warm runs separately. Collect
file-read bytes/time, page faults, pinned-host staging occupancy, H2D bytes/time,
copy/compute overlap, cache hit/miss, evictions, expert identities, and peak
dedicated VRAM + process working set + system commit. Run with the documented
VRAM/host limits and verify the limits are enforced, not just printed.

Audit that quantized GGUF bytes remain quantized in host storage: conversions are
bounded to the active tile/expert/transfer staging buffer. Prove no whole-model
dequantized host copy through allocation records, source path inspection, and
peak-memory deltas. Exercise cache-cold, cache-warm, eviction pressure, and
re-request of the same experts; MDBX/index hits must correlate with fewer reads
or lower load latency to count as useful.

**Memory safety gates:** no unbounded queue; no duplicate prepack unless route is
enabled; no unexpected growth across repeated requests; no allocation above the
configured envelope; no shared-memory fallback misreported as VRAM residency.

### Stage 6 — Cross-feature matrix

Run the smallest deterministic test for each capability before the broad model
matrix. The feature report must say `PASS`, `FAIL`, `NOT TESTED`, or `BLOCKED` and
include evidence. At minimum cover:

| Area | Probe | Required evidence |
|---|---|---|
| Quant kernels | each enabled quant family, prefill and decode shapes | oracle + dispatch + matched timing |
| Attention/KV | GQA/QSA/MLA, BF16/INT8/ROT4/paged/host routes supported by build | oracle, context, memory, latency |
| MoE | router, grouped gate/up/down, active expert load/cache, shared expert | IDs, route counts, cache/read trace |
| SSD streaming | large model, cold/warm, bounded staging | disk/H2D trace, overlap, peak memory |
| Low-memory | configured VRAM/RAM caps and eviction | observed peak, no OOM/hang, exact IDs |
| CPU | CPU-only and hybrid, supported ISA variants | selected ISA, utilization, timings, IDs |
| Tokenizer/template | family template and streaming API | exact token roundtrip / expected response |
| Speculation | draft + target where supported | acceptance >=98%, exact final IDs, net speed |
| Service streaming | incremental output / cancellation / backpressure | chunk order, latency, cleanup, no leak |
| Build/ABI | Windows clean no-LTO build, DLL/HSACO paths | compile log, load path, actual dispatch proof |

Do not label a feature “working” based only on a registered CTest or a capability
manifest. Require at least one execution trace proving the route was reached.

### Stage 7 — Fix, validate, and re-measure

For each Pareto winner, state a falsifiable root-cause claim, implement the
smallest reversible change, rebuild only the necessary targets, repeat the
correctness oracle and the exact baseline A/B, then inspect regressions across
relevant features. Keep a rollback point through a separate patch/branch or
preserve existing user changes; never reset or clean the worktree broadly.

Promote an optimization only if the median improves beyond observed run noise,
correctness is unchanged, and memory/streaming constraints remain satisfied.
Run the full CTest suite serially after focused passes, with GPU-idle preflight
before GPU tests. Record failures as failures; do not skip or reinterpret them.

## Minimal command templates

Use the current build path and model paths that exist on this machine. These are
templates; first verify the executable and flags with `--help` and perform the
GPU preflight before launching any workload.

```powershell
# Diagnostic prefill: IDs must be the same for every A/B variant.
rocminfer_run.exe MODEL.gguf benchmark --seed IDS --tokens 0 `
  --context 2048 --chunk 512 --warmup 1 --bench-runs 1 --trace TRACE.jsonl
python scripts/analyze_trace.py TRACE.jsonl

# Decode trace: fixed prompt IDs and generated length.
rocminfer_run.exe MODEL.gguf benchmark --seed IDS --tokens 128 `
  --context 512 --warmup 1 --bench-runs 1 --trace TRACE.jsonl --ids

# Clean performance sample (no trace), repeated and pooled by the runner.
rocminfer_run.exe MODEL.gguf benchmark --seed IDS --tokens 128 `
  --context 512 --warmup 1 --bench-runs 5 --ids

# Focused tests, serial only. Select actual target names from `ctest -N`.
ctest --test-dir BUILD_DIR -R 'q8_tiled|attention_oracles|moe_streaming' --output-on-failure -j1
```

Use the repository's benchmark scripts for matched llama.cpp format only when
their preflight and command equivalence are confirmed. Keep command output and
trace JSONL under a clearly named `traces/<date>/<model>/<phase>/` directory;
do not mix raw traces with published summaries.

## Required report format

```text
Question / scope:
Environment and preflight:
Exact workload and command:
Correctness result + output-ID hash:
Performance (median, range, repetitions; traced/untraced):
Trace coverage and Pareto table:
Observed memory/streaming behavior:
Root cause: PROVEN / LIKELY / UNKNOWN + evidence:
One-variable falsification experiment:
Change made (or why no change):
Regression checks and remaining blockers:
```

## Current known starting point

See [`SHERLOCK_TRACE_Q8_PREFILL.md`](SHERLOCK_TRACE_Q8_PREFILL.md) for the current
Q8_0 Llama 1B prefill trace and its explicitly bounded conclusions. That report
proves Q8 matmul dominance for one shape; it does not prove a universal kernel
bottleneck, large-model SSD streaming, ROT4/1M context, all model-family feature
coverage, or the requested prefill target. Treat all un-retested features as
`NOT TESTED` until this runbook's evidence gates are met.
