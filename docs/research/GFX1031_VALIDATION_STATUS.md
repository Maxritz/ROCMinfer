# gfx1031 Validation Status

Date: 2026-12-29
Target: Windows, RX 6700 XT (gfx1031), ROCm 10 toolchain, Release, HIP device LTO OFF.

This is an evidence-based status report, not a claim that the full benchmark
matrix is complete. The latest fresh preflight found no active GPU engines and
no competing benchmark/build process. ROCMinfer-only benchmark cases and the Q8
tiled kernels have separate performance and parity checks. A bounded Qwen3.5
35B-A3B workload from E: has also exercised the MoE host/VRAM streaming path;
the broader model matrix and controlled cold-versus-warm SSD study remain
incomplete.

## Latest same-command llama-bench comparison (user-reported)

The latest comparison pasted into the project conversation used the same
`llama-bench` command for the fast reference binary and ROCmInfer OFF route:

| Llama 3.2 1B Q8_0 route | pp512 (tok/s) | tg128 (tok/s) |
|---|---:|---:|
| Fast reference `06a0bf671` | 6,851.34 | 109.40 |
| ROCmInfer OFF | **7,082.61** | **108.58** |

Against the separately user-provided llama.cpp reference (6,369 / 108.75), the
OFF route is +11.2% in prefill and -0.2% in decode. Against the same-command
fast reference it is +3.4% in prefill and -0.7% in decode. The requested
thresholds against the supplied llama.cpp reference are 7,642.8 pp512 and
163.13 tg128; this result misses both. The raw command output was pasted in
conversation and is not currently checked in as a standalone log, so treat
these figures as user-reported evidence rather than an independently rerun
benchmark in this report.

Do not merge these figures with the separate ROCmInfer-runner measurements
below: those use a different timing path and prompt/context setup. The recorded
runner log at `artifacts/benchmarks/benchmark-gfx1031-final-20261229/` reports
5,742.2 prefill and 221.19 decode tok/s for its own five-run cases. The
historical 224–225 tok/s recollection is not the latest matched result.

## Performance measured so far

Llama 3.2 1B Instruct Q8_0, ROCMinfer runner, chunk 512, one warm-up and five
measured runs. Prefill was timed with generation disabled; decode used a
one-token prompt and no prompt prefill was included in the reported decode
rate. No llama.cpp executable was used. The user's llama.cpp figures are
external references, not a same-command rerun, so the comparison is indicative
rather than controlled.

| Route | Prefill (tok/s) | Decode (tok/s) | Evidence |
|---|---:|---:|---|
| Previous ROCMinfer tiled schedule | 4,618.9 | 163.27 | 5 measured runs |
| gfx1031 Q8 tile64 candidate | 5,760.2 | 163.38 | 5 measured runs |
| Promoted auto tile64 (tokens >= 512), p512/n128 combined | 5,754.9 | 163.46 | 5 measured runs; prompt-conditioned decode, not standalone tg |
| Standalone pp512, context 2048 | 5,799.9 | n/a | `artifacts/benchmarks/benchmark-gfx1031-matched/pp512.log`, 5 measured runs |
| Standalone tg128, context 512 | n/a | 221.51 | `artifacts/benchmarks/benchmark-gfx1031-separated/tg128.log`, 5 measured runs |
| Supplied llama.cpp reference | 6,369 | 108.75 | User-provided baseline |
| Requested +20% / +50% threshold | 7,642.8 | 163.125 | Arithmetic from supplied baseline |

The best p512 standalone result is 8.9% below the supplied prefill reference
and 24.1% below the requested +20% threshold. The separate tg128 result is
103.7% above the supplied 108.75 reference, but only 7.4% above the other
user-provided 206.24 tok/s llama-bench figure. Because the exact llama.cpp
flags/context and runner's decode prompt are not proven identical, this does
not establish a controlled +50% win. The requested performance target is not
met as a verified, matched benchmark.

The separated sweep measured these prompt-only prefill rates (context 2048 for
p32–p2048; p4096 used context 8192): p32 3,437.0, p128 4,414.5, p512 5,799.9,
p1024 5,379.2, p2048 4,594.1, and p4096 3,531.8 tok/s. Standalone decode at
context 512 measured tg128 221.51, tg256 211.14, and tg512 194.66 tok/s.
Full logs and exact command parameters are in
`artifacts/benchmarks/benchmark-gfx1031-matched/` and
`artifacts/benchmarks/benchmark-gfx1031-separated/`.

A separate short-context test (one prompt token, context 512, 128 generated
tokens, warm-up plus five measured runs) reached 221.51 tok/s. That is near,
but below, the historical 224–225 tok/s result recalled by the user. It is not
comparable to the p512-started decode result above because context and prompt
work differ.

Other measured probes: disabling the tiled Q8 path produced 2,946.3/163.33
tok/s at p512/n128; chunk sizes 128/256/512 produced 4,414/4,752/4,628 tok/s
prefill in a smaller three-run probe. In later shape probes, chunk 512 beat
chunk 256/1024 for the tested Llama prefill shapes. The Q8 tiled schedule
produced identical generated token IDs versus the prior schedule. On the
latest idle-GPU pass, both `ops_q8_tiled` and `ops_q8_i8_matmul` passed
serially (2.91 seconds total); this is kernel correctness coverage, not a
full inference parity or performance acceptance test.

### Current-state Q8 schedule follow-up (2026-12-29)

After a fresh idle-GPU check before each case, the same p512 token-ID input,
context 2048, one warm-up and five measured runs was repeated at chunk sizes
32, 64, 128, 256, and 512. Results were 3,690.1, 4,198.5, 4,395.8, 4,723.2,
and 5,746.2 tok/s respectively. The chunk-512 case therefore remains fastest;
the small-batch prepacked path's isolated matrix advantage does not offset the
extra launches and repeated weight work in the complete prefill. These cases
ran sequentially, not in interleaved order, so small deltas should not be read
as a tightly controlled A/B.

With the same p512/context/chunk/warm-up/run-count settings, forcing the
128-token Q8 tile (`ROCMINFER_RDNA2_Q8_TILE64=0`) measured 4,562.6 tok/s,
versus 5,746.2 tok/s with the normal tile64 selection. This re-confirms the
tile64 default for this workload. The Q8 kernel oracle also reports NT8 and
NT16 slower than NT4 at rows 512/2,048/8,192 and token count 28 or 512; the
prepacked HSACO schedule is about 1.9x faster than NT4 for isolated 28-token
matrix cases, but the full-model chunk sweep above rejects it as a replacement
for the large-batch prefill route. No schedule change is justified by these
results.

An additional same-command p512 route screen (context 2048, chunk 512, one
warm-up and five runs) checked the existing attention and small dense-tile
overrides, one route per process:

| Override | p512 tok/s | Relative to normal |
|---|---:|---:|
| Default routes | 5,741.6 | reference |
| `ROCMINFER_RDNA2_NO_FLASH_ATTN=1` | 3,904.3 | -32.0% |
| `ROCMINFER_RDNA2_NO_TILE_ATTN=1` | 3,916.1 | -31.8% |
| `ROCMINFER_RDNA2_NO_TILE64=1` and `ROCMINFER_RDNA2_TILE32=1` | 3,028.5 | -47.3% |

The attention fallback and 32x32 dense tile are therefore rejected for this
Llama p512 shape; no production dispatch was changed. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-attn-default/`,
`artifacts/benchmarks/benchmark-gfx1031-attn-no-flash/`,
`artifacts/benchmarks/benchmark-gfx1031-attn-no-tile/`, and
`artifacts/benchmarks/benchmark-gfx1031-q8-tile32/`.
The large remaining prefill cost is still Q8 dense GEMM: the earlier trace
attributed 94.22 ms of a 512-token prompt to 112 Q8 tiled GEMMs, compared with
9.65 ms for attention. This screen establishes that dispatching to existing
fallbacks cannot close the reference gap; kernel-level Q8 GEMM work is still
required.

After the route screen, the current Release build passed the full serial CTest
suite: 30/30 tests in 58.31 seconds, including Q8 tiled and matrix oracles,
attention, grouped MoE, general matmul, batch invariance, tiered-cache and
streaming components, runtime CPU pool, and Neutrino trellis decode. The
longest test was `ops_matmul_oracles` at 45.58 seconds. This is unit/integration
coverage for those tests, not end-to-end proof of every model feature listed
below.

### Current end-to-end feature checks

- **CPU, six threads:** Llama 1B Q8_0 measured 25.2 tok/s at p512 and 16.96
  tok/s at tg128 (one warm-up, five measured runs). Peak sampled working set
  was 2.94 GiB and peak private memory 1.84 GiB. This confirms the CPU path
  runs within the requested six-thread/24-GiB envelope; a matched llama.cpp
  CPU baseline was not run.
- **SSD-backed MoE cache:** Qwen3.5 35B-A3B Q4_K_XL from E: completed a short
  `Hello.` + 4-token run with `--vram-mib 6000 --host-mib 8192`, context 256,
  chunk 128. Startup reported 5,771 MiB VRAM budget, 8,190 MiB host budget,
  148 warm-start expert slots and 258,244,608 bytes copied into the host cache;
  sampled process peak was 2.68 GiB working set / 8.80 GiB private bytes. This
  demonstrates bounded host-tier expert loading from a mapped E: model, but
  does not prove physical disk reads (the Windows file cache may satisfy reads)
  or cold-stream throughput. Logs are in
  `artifacts/benchmarks/benchmark-gfx1031-streaming-current/`.
- **Packed Neutrino target:** the 5.23-GB E: GGUF completed an actual p32
  target-only forward with the same 6-GiB VRAM / 8-GiB host limits and reported
  1.8 tok/s for this single-run prompt-only probe. Startup pinned 5,104 MiB in
  its VRAM weight cache and showed zero host expert-cache slots. The GPU trellis
  path is exercised, but this run is not a streaming result, decode benchmark,
  numerical-parity proof, or quality evaluation.
- **Neutrino DFlash guard:** the current binary loaded the target plus the
  supplied draft with `--spec 3`, reported `ink_ds=1 ink_ds_active=0`, zero
  draft taps/block/VRAM reservation, and “speculative decoding is disabled
  until target parity passes.” With the same two-token seed and two generated
  tokens, draft-requested and target-only runs both returned IDs `179981
  16401`. This verifies safe fail-closed behavior and no speculative allocation;
  it does not make the draft feature functional.
- **Transfer stream:** a small Qwen3.5 35B-A3B test (2-token seed, 4 generated,
  context 256, chunk 128, one warm-up, three runs) gave 49.90 tok/s with the
  transfer stream off and 62.57 with it on when run off-then-on. Repeating in
  reverse order gave 62.40 on and 62.01 off, with identical output IDs. The
  order-dependent first pair indicates cold/warm/cache effects dominate this
  tiny test; no transfer-stream speedup is accepted from it. Logs are in
  `artifacts/benchmarks/benchmark-gfx1031-copy-stream-current/`.

### Decode kernel/route follow-up (2026-12-29)

On the same one-token seed, context 512, 128 generated tokens, one warm-up and
five measured runs, the default Q8 HSACO route measured 221.53 tok/s; setting
`ROCMINFER_RDNA2_Q8_HSACO=0` to use the native HIP fallback measured 210.38
tok/s (about 5.0% slower). The HSACO-enabled output IDs match the earlier
221.51 tok/s run. The fallback's first generated ID also matched, but later
IDs diverged. The standalone HSACO decode oracle passes its tested matrix
against the CPU reference (max absolute error 0.000366 in the representative
2048x2048 case); that kernel-level tolerance does not prove whole-model greedy
token parity. A full-model logit/top-k-margin comparison is still needed before
making a stronger parity claim.

A one-run `--trace` sample generated 128 tokens at 171.90 tok/s with tracing
enabled and recorded 41,344 launches, 515.15 ms summed kernel duration, of
which 449.64 ms was `matmul_q8_hsaco_decode_kernel`, and 383 synchronization
records. This is a diagnostic profile only: `GenericRuntime::forward()` calls
`stream.synchronize()` and `trace.flush()` after every traced forward, so the
observed 228.95 ms summed kernel gaps and sync count are instrumentation-shaped
and must not be used as normal-runtime latency. The profile does locate the
large Q8 decode matmuls as the dominant device work; further decode tuning
should focus on that kernel while preserving a whole-model parity check.

The Q8 oracle now also measures the same decode-shaped 2048x2048, one-token
matrix with 21 event-timed samples (five launches per sample): raw-weight HSACO
median 0.0089 ms, native HIP 0.0112 ms, and prepacked HIP 0.0079 ms. Despite
the isolated prepacked matrix win, a temporary opt-in whole-model decode test
measured only 196.59 tok/s, versus 221.53 tok/s for the default HSACO route,
and the token sequence diverged after the initial token. That runtime switch
was removed; prepacked decode is not promoted. The result indicates that
single-matrix timings do not capture the full model's extra weight residency,
cache effects, and dispatch costs.

## Build and test status

- Release configuration targets gfx1031 and has `ROCMINFER_HIP_OFFLOAD_LTO=OFF`.
- The configured test targets built successfully with six build workers. This
  was an incremental build (46 Ninja steps), not a timed clean build; the large
  HIP translation unit was already up to date, so it does not establish clean
  build duration.
- The latest complete serial CTest run passed all 30 tests in 54.71 seconds,
  with a fresh idle-GPU preflight before starting. This includes all ten
  device/workload tests, among them the 44-second general matmul oracle. This
  is test-suite evidence, not full-model performance or hang-proof evidence.
- Before the complete pass, the 20 CPU/non-workload CTest cases passed in the
  prior full non-GPU group:
  trace, GGUF and mapped-file I/O, tokenizer, grammar, Unicode, tokenizer fast
  path, Jinja, chat template, adaptive, RISCV, ops type and quant coverage,
  kernel policy, MoE streaming, tiered cache, trellis decode CPU oracle,
  host-cache budget, CPU worker-pool coverage, and pure-ROCm dependency check.
- The memory clamp change rebuilt the affected runtime/family code and runner
  in 35.9 seconds with six workers (21 Ninja steps; not a clean build).
- A subsequent full target build completed successfully in 0.63 seconds with
  six workers. CTest now lists 30 tests after adding mapped-file, CPU
  worker-pool coverage. This is incremental verification only; it is not
  clean-build timing.
- The CPU dense Q8_0 batched linear and output-vocabulary projections now
  dispatch independent rows through a persistent pool;
  `ROCMINFER_CPU_THREADS=6` means six total participating threads. The affected
  runtime, family objects and runner rebuilt successfully with `-j6`; all 20
  CPU/non-workload tests passed after the output-head change. The new worker-pool
  test checks exact task coverage and worker participation at 1, 2, and 6 total
  threads.
  CPU-only Llama 1B Q8_0 testing with six total threads completed at 24.0 tok/s
  for p512 and 16.57 tok/s for tg128. This is a throughput datapoint, not a
  llama.cpp comparison; non-Q8 fallbacks and CPU attention remain largely serial.
- Static loading-path audit found that a dense embedding batch larger than the
  16 MiB staging buffer used to allocate and upload the entire quantized
  embedding tensor into an unbudgeted `gpu_tensor_cache_`. That fallback is
  removed. Large row batches now use bounded 16 MiB requested-row batches and
  wait before reusing staging; the runtime no longer creates that extra
  full-table VRAM allocation. The runner rebuilt and all 20 host/non-workload
  tests passed. GPU execution of the large-batch branch is still pending; an
  individual quantized row larger than the staging limit now fails explicitly
  instead of attempting an oversized allocation.
- The staged gfx1031 HSACO is 84,080 bytes and its ELF symbol table contains
  all five prepack and four decode entry points expected by the runtime. The
  Q8 GPU oracle target includes HSACO decode parity/Sherlock-trace checks and
  prefill parity; the full CTest pass now executes these GPU oracles.
- The Q8 tiled GPU oracle passed earlier in this work (including the new
  512-token shape). Generated-token parity also passed.
- All ten GPU-dependent CTest cases passed in the latest full serial run.
  Explicit `RUN_SERIAL` and per-test timeouts remain in place. A passing suite
  demonstrates that those test kernels completed on this run, but it cannot
  guarantee recovery from a kernel/driver hang under other workloads.
- `git diff --check` found no whitespace errors; it emitted only existing
  Windows LF-to-CRLF notices.
- Added `scripts/benchmark-gfx1031.ps1` for independent prompt-only prefill and
  one-token-prompt decode cases (one warm-up, five measured runs by default).
  It fails closed if GPU telemetry is unavailable, any GPU engine is above the
  configured idle threshold, or another `rocminfer_run` process exists. The
  script was executed for the listed sweeps; results are recorded above. No
  llama.cpp executable was invoked.

The new `artifact_mapped_file` test exercises Windows `MappedFile::read_at` and
overlapped `read_batch`, exact data from three disjoint ranges, cross-shard
`MappedFiles::read_batch`, and bounds rejection using small synthetic files.
This validates the positioned-read plumbing used by SSD expert streaming; it
does **not** establish real SSD throughput, cold-cache behaviour, or end-to-end
model-streaming performance.

The source audit of weight residency found the normal expert path reads stored
GGUF plane bytes from mapped shards into bounded host slots and copies those
bytes to bounded VRAM expert slots; opt-in requantization uses chunk-sized
temporary buffers rather than a whole-model F32 copy. Embedding lookup reads
only requested rows and dequantizes them into activation storage. Dense CPU
fallbacks may use a temporary F32 scratch row for weight formats without a
direct stored-row dot kernel, but no whole-model F32 weight allocation was
found. The former oversized dense-embedding batch fallback that cached the
whole quantized table in separate VRAM is now removed. These are source-level
findings; process-RAM/VRAM peaks and every architecture's live allocations are
not yet instrumented end-to-end.

For hang containment, all nine GPU CTest cases are now marked `RUN_SERIAL` and
have explicit 60-second device/probe or 120-second oracle timeouts. The
generated CTest JSON was checked to confirm every GPU case has both properties.
This prevents CTest-level overlap and bounds ordinary stalled test processes;
it cannot guarantee recovery from a kernel/driver hang that blocks inside the
Windows GPU stack.

## Cross-check against the repository deep review

The December 27 static review in `docs/research/RocmInfer_Max_Deep_Review.md`
is not a current-state verdict. Rechecking its four named correctness findings
against the live source shows they have since been addressed:

- Inkling2 grouped pair scales now use the expert-indexed scale buffer; the
  host fallback also passes that expert-indexed array.
- DeepSeek-V4.1 routed and shared-expert paths use their per-layer, separate
  clamp values.
- The IQ2_XS/IQ3_XXS grouped gate/up specialization dispatches with route-tile
  looping enabled, rather than stopping at the first 48 routes.
- Every BF16 GQA dispatch branch receives the `non_causal` flag.
- The Release-disabled `assert` defect in the MoE streaming test was replaced
  with always-active `CHECK` calls.

These are source-level confirmations paired with a full serial CTest run,
including the GPU attention, grouped-MoE, matmul, and batch-invariance oracles.
This closes the named unit-oracle gaps for the tested shapes, not correctness
for every model, shape, or runtime cache pressure condition.

## Feature evidence and gaps

| Area | Current evidence | Status / missing proof |
|---|---|---|
| HIP gfx1031 dispatch | Release build targets gfx1031; all 30 CTest cases passed serially, including all ten GPU tests | Unit/oracle coverage passes; full model/shape coverage remains open |
| Q8 prefill | Auto 64-token tile for Q8_0 at 512+ tokens; clean-build p512 5,742.0 tok/s, 5 measured runs | Below supplied 6,369 tok/s llama.cpp reference and +20% target (7,642.8 tok/s) |
| Q8 decode | Clean-build tg128 default/graph8 = 221.97/229.83 tok/s, 5 runs at context 512, identical IDs | Graph-8 is +111.3% vs the supplied 108.75 llama.cpp reference and clears its +50% target (163.13); it is only +11.4% vs the separate 206.24 fast-reference result |
| CPU inference/perf | Dense Q8_0 batched projection and Q8_0 output-vocabulary rows use a persistent CPU worker pool; Llama 1B Q8_0 at six threads measured 24.0 p512 / 16.57 tg128 tok/s | No matched llama.cpp CPU baseline; serial fallback/attention remains; runtime CPU forward is restricted to dense family and CPU MoE inference is unsupported. |
| GGUF model loading / tokenizer / templates | GGUF, tokenizer, Jinja and chat-template tests pass; Neutrino target and draft templates were separately parsed in prior checks | General support is not equivalent to generation correctness for every model |
| Neutrino packed target | Post-route-reduction patch, two identical short project-runner invocations completed with identical token IDs; packed experts/output head execute | Repeatability only; old saved IDs differ under an incompletely recorded command, so model-level before/after parity and quality remain unresolved |
| Neutrino DFlash draft | `ops_trellis_batch` now proves isolated shared-input and eight-route per-route kernels batch-invariant; deterministic fixed-order HIP route reduction replaces the fused atomic scatter | Synthetic tests measured atomic-scatter batch deltas of 0.015625/0.00390625; ordered reduction matches its CPU reference exactly. This is a targeted correctness improvement, not proof it caused the saved full-model mismatch. Saved target-only vs target+draft still diverged at position 3; DFlash remains fail-closed and a real-model per-visit parity oracle is still required. |
| Expert residency/cache | MoE streaming and tiered-cache CPU tests pass | Device residency/eviction under pressure and real SSD cold/warm throughput pending |
| SSD model/expert streaming | Actual Qwen3.5 35B-A3B Q4_K_XL run from E: completed with bounded budgets; cache debug reported 602/611 host hits, 1.41/1.76 GB host-cache reads, 4.71 GB VRAM tier and 8.19 GB host tier. Synthetic Windows positioned/batched read tests pass. | Demand streaming is demonstrated. No controlled cold-vs-warm throughput or disk-device byte counters yet; cache eviction under pressure needs a dedicated stress run. |
| Avoiding dequant-to-RAM | Source audit: GPU dense pinning stages stored GGUF bytes in <=32 MiB chunks; optional requant re-encodes 8,192-element chunks into the bounded device pool. ExpertStore/tiered host slots retain stored bytes. CPU fallback can dequantize one unsupported weight row at a time; no whole-model F32 conversion was found. | This is source-path evidence, not a peak-allocation proof; per-model process-RAM/VRAM sampling remains required |
| VRAM/RAM limits | Qwen3.5 run requested `--vram-mib 6000 --host-mib 8192`; runtime reported 5,771 MiB VRAM budget, 8,191 MiB host budget, 4,710 MiB tiered VRAM allocation. Sampled runner peak was 2.575 GiB working set / 8.271 GiB private bytes. | Observed under-budget on this run; the source clamp and this sample do not prove a hard cap on all process RAM, cold mapped pages, every model, or all allocator overhead. Stress/eviction test remains. |
| Rot4 / long context | Code and research docs describe rot4 and host-KV features | 1M-token end-to-end test, memory peak and numerical correctness not demonstrated here |
| Transfer overlap / copy stream | Existing code and prior worklog contain the feature and measurements | Full current A/B under controlled idle GPU not repeated in this pass |
| GPU hang safety | All 10 GPU CTest cases passed serially with 60s/120s timeouts; workload preflights check GPU activity | Good bounded test evidence; timeouts cannot guarantee recovery from a driver-level hang |
| Build size/speed | LTO OFF confirmed in cache; current runner binary is 54,423,552 bytes | No clean-build timing or final packaged DLL/HSACO size inventory captured in this pass |

## Remaining benchmark plan

Root-level GGUF inventory (read-only, 2026-12-29; split shards grouped as one
artifact) found 61 candidate artifacts occupying about 814 GiB on disk: 3
under `C:\models`, 12 under `D:\`, and 46 under `E:\`. This includes 6 shards
for the DeepSeek-V4.1 model and 2 shards for a Qwen4 model; E: also contains
13 draft/MTP-named GGUFs. This is an inventory, not a claim that every artifact
is a distinct runnable target. No subdirectory sweep was done, and no large
model was opened as part of this inventory.

After a fresh idle-GPU check, run sequential, repeated ROCMinfer-only tests on
the available local models: Q8 1B at prompt lengths 32/128/512/1024/2048/4096
and decode lengths 128/256/512; then the available DeepSeek and Qwen dense/MoE
models, split Qwen4, and Neutrino packed target. Record prompt IDs, context,
chunk, warm-up, run count, placement, cache limits, output parity, cold/warm
load time, peak RAM/VRAM, and all runner flags. Run CPU-only comparisons
separately. Never start overlapping GPU processes, and stop the matrix if the
GPU becomes active or a test exceeds its timeout.

Controlled cold/warm SSD throughput, 1M-context Rot4, CPU throughput, model
matrix coverage, cache-eviction stress, and matched llama.cpp comparisons remain
outstanding. The full test suite and one bounded streaming workload do not
close those end-to-end feature/performance gaps.

## Dense decode graph candidate (2026-12-29)

The opt-in `ROCMINFER_RDNA2_GRAPH_CAPTURE=1` path now captures the fixed
eight-step dense device decode chain, while retaining the existing device-chain
fallback for other batch sizes or unsupported attention geometries. A bug found
by full-sequence parity testing was that the generic/fixed BF16 GQA fallback
discarded the device-resident position pointer, causing graph replay to reuse
stale positions after the first eight tokens. All supported fallback branches
now receive `pos_dev`. The feature is additionally fail-closed for dense models
with 8 or more query heads per KV head because the grouped attention dispatch
does not consume the dynamic-position pointer.

The attention oracle now includes a dedicated D=64 dynamic-position case: with
device position 0 it expects value 1.0, and after changing the same device
position buffer to 3 it expects 2.5. It passes after the dispatch fix. On the
Llama 3.2 1B Q8_0 model, identical `benchmark` prompt, context 512, chunk 512,
one warm-up, five measured runs, and 128 generated tokens, graph capture and
the non-graph device chain emitted identical IDs. The first sequential order
(default then graph) measured 221.03 versus 229.85 tok/s; the reverse order
(graph then default) measured 229.83 versus 221.30 tok/s. After adding the
attention-geometry guard and rebuilding, the graph route still captured and
measured 229.89 tok/s. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-graph-chain-fixed/` and
`artifacts/benchmarks/benchmark-gfx1031-graph-chain-reverse/`.

This is a verified ~3.9% decode-route improvement over the adjacent default
route, with exact token parity for this Llama test. It exceeds +50% relative to
the separately supplied 108.75 tok/s reference, but is only about +11.5%
relative to the supplied 206.24 tok/s reference; neither external number was
rerun under these exact runner settings, so this is not a matched llama.cpp
comparison and does not verify the user's +50% target against the faster
reference. This short-prompt decode run says nothing about prefill throughput.

### Full-model NT8/NT16 Q8 prefill screen

The experimental Q8 dense-i8 NT4/NT8/NT16 schedules were compared against the
normal Q8 tiled64 path with the same 512-token seed (`1..512`), context 2048,
chunk 512, one warm-up and five measured runs; each also produced the first
greedy token for a basic end-to-end output check. The tiled64 route measured
5,754.3 tok/s and emitted token 220. With `ROCMINFER_RDNA2_Q8_TILED=0`, NT4
measured 2,877.8 tok/s, NT8 2,727.0 tok/s, and NT16 1,814.4 tok/s; all emitted
token 220. NT8 is 5.2% slower than NT4 and NT16 is 36.9% slower. These schedules
are rejected for this model/shape and remain opt-in; they do not replace the
faster tiled64 default. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-q8-nt512/`.

The same tile64/tile128 comparison at p2048 (context 2048, chunk 512, one
warm-up, five measured runs, prompt IDs `1..2048`) measured 4,566.3 tok/s for
the normal tile64 route and 3,792.1 tok/s with `ROCMINFER_RDNA2_Q8_TILE64=0`.
Tile64 retained a 20.4% lead at this longer shape. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-q8-tile-pp2048/`.

### Fused RMSNorm/A8 and dual-A8 follow-up

Added an operator oracle for the opt-in fused RMSNorm+Q8 activation path. For
four 2048-wide rows it matched the unfused RMSNorm then quantize sequence
exactly: normalized FP32 max error 0, scale max error 0, identical int8 codes,
and identical int32 sums. `ops_q8_tiled` passes with this additional case.
Full-model A/B at p512 (context 2048, chunk 512, one warm-up, five runs,
identical `1..512` seed) measured 5,750.3 tok/s baseline and 5,717.0 fused; both
produced first token 220. At standalone tg128 (one-token seed, context 512,
same run policy), baseline/fused measured 221.30/220.94 tok/s and emitted
identical 128-token outputs. The fused path is correct but showed no gain, so it
remains opt-in and is not enabled by default. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-fuse-norm-a8/`.

The existing A8_X2 option was also checked against its earlier p512 record:
that run measured 1,690.4 tok/s, far below the ordinary tiled64 route near
5,750 tok/s. No A8_X2 promotion is justified for dense Llama Q8_0 prefill;
other model families/shapes remain unmeasured. Its log is
`artifacts/benchmarks/benchmark-gfx1031-a8x2/pp512.log`.

### Dense decode graph group-size screen

The dense chain now supports opt-in graph groups of 16/32/64 through
`ROCMINFER_RDNA2_GRAPH_CAPTURE_STEPS`; the default remains 8. Graph reuse is
restricted to an exact step-count match so a terminal partial group cannot
launch a graph captured for a larger group. The exact `16-step graph + 8-step
terminal tail` case was tested with 121 generated tokens against the 8-step
route; both emitted identical IDs. The 16-step run logged a real 16-step
capture, then safely used the non-graph chain for its 8-step tail.

For one-token seed, context 512, 128 generated tokens, one warm-up and five
measured runs: graph-8 measured 229.83 tok/s; graph-16 measured 231.12 and
231.48 tok/s in two sequential positions; graph-32 measured 231.27 tok/s.
Generated IDs matched across all these routes. The roughly 0.6% graph-16 lead
over graph-8 is too small to promote given run-order/thermal noise, so 8 remains
the default and larger graphs are an opt-in experiment. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-graph-steps/`.

The 64-step option also captured and preserved output IDs, but two sequential
screenings measured 229.02 and 229.00 tok/s versus adjacent 32-step results of
232.31 and 231.70 tok/s. This is consistent with a small 64-step regression;
it remains opt-in and should not be selected for this model without a different
workload demonstrating a gain.

### Rejected fixed-K HSACO decode specialization

A temporary compile-time-unrolled K=2048 HSACO decode variant passed the
existing 2048x2048 matrix oracle exactly and measured 0.0087 ms versus 0.0089 ms
for the generic HSACO kernel in isolated event timing. Whole-model tg128 A/B
with identical output IDs measured 216.85 versus 215.71 tok/s in one order,
then 217.46 versus 217.72 tok/s in reverse order. That is no repeatable
end-to-end improvement, so the specialization and runtime knob were removed.
Logs remain in `artifacts/benchmarks/benchmark-gfx1031-q8-fixed-k2048/` as rejected-candidate
evidence; the standard HSACO route remains unchanged.

### Rejected 16-row large-vocabulary HSACO decode schedule

A temporary 16-row/workgroup schedule was tested on a synthetic Q8_0
128256x2048 single-token projection. It passed the full-vocabulary output and
padding oracle with the same numerical tolerance as the existing 8-row
schedule, and Sherlock recorded the existing HSACO decode kernel. The isolated
median was 0.7475 ms for 8 rows and 0.7443 ms for 16 rows (about 0.4%); this
does not justify another code object and runtime dispatch branch. The variant
and its environment switch were removed. The large-vocabulary correctness
coverage remains, and `ops_q8_i8_matmul` passed again after removal. This
synthetic test is not an end-to-end model benchmark or evidence of an SSD
streaming result.

### Rejected full-prefill Q8 prepack reuse

The existing lazy Q8 prepack cache was temporarily extended to all prompt
batch sizes, preserving quantized int8 weights and creating the copy directly
on the GPU. On the same Llama 3.2 1B Q8_0 D: model, exact `1..512` token seed,
context 2048, chunk 512, one warm-up and five measured runs, the normal route
measured 5743.6 tok/s. The prepacked 8x4 HSACO route measured 3520.6 tok/s
(38.7% slower). The broad opt-in and dispatch change were removed. The existing
small-batch prepack path is unchanged. This result rules out broad prepacking
as a way to close the Q8 prefill gap; the 64/128-token tiled dense kernel
remains the dominant trace cost and requires a different reuse strategy.

### Clean no-LTO build timing and compile hotspot

After `cmake --build build-clean-ninja --clean-first -j6`, the full Release
tree (tests enabled) rebuilt 186 Ninja steps successfully in 434.54 seconds.
`ROCMINFER_HIP_OFFLOAD_LTO=OFF`, Ninja's expanded command list contained no
`-flto` or `/LTCG` flag, and the HIP command used `-fno-offload-lto`. The
standalone gfx1031 Q8 HSACO was 84,080 bytes; the runner and service were
54,467,584 and 54,924,288 bytes. This confirms the multi-gigabyte wait was not
device LTO, but the clean build is still too slow for kernel iteration.

The measured hotspot is the 1,082,727-byte `src/ops/ggml_ops.hip` translation
unit: HIP compiles its gfx1031 device half and Windows host half serially within
one build edge. The device compiler ran from 06:47:56 to the host-side clang
start at 06:54:30 UTC (about 394 seconds); the resulting object is 47,462,408
bytes. This is the next build-system/code-organization target. The next action
is to reduce template instantiation in that translation unit or split
independent kernels behind stable ABI boundaries; turning off more global
optimization would put measured inference performance at risk. No compile-time
speedup is claimed yet.

The same freshly rebuilt tree passed all 30 serial CTests again in 58.31
seconds, including the 45.58-second general matmul oracle. GPU-idle preflight
passed before starting the suite.

Using the freshly rebuilt `rocminfer_run.exe`, a separate idle-checked Llama 1B
Q8_0 run reproduced p512 at 5742.0 tok/s (seed IDs 1..512, context 2048,
chunk 512, one warm-up, five measured runs). At one-token seed/context 512 and
tg128, default decode measured 221.97 tok/s; graph-8 measured 229.83 tok/s.
Both decode routes emitted identical 128-token IDs. Graph-8 is about 3.5%
faster than the adjacent default run; its 229.83 tok/s clears the requested
163.13 tok/s (+50%) target against the supplied 108.75 tok/s llama.cpp figure,
but does not clear +50% against the separate 206.24 tok/s fast-reference result.
The prefill remains below the supplied 6369 tok/s llama.cpp figure and its
7642.8 tok/s (+20%) target. Overall performance goal remains incomplete.

### Neutrino DFlash recheck after deterministic trellis reduction

Using the project runner (no external llama.cpp executable), E: packed target
and draft, `Hello.` with the target GGUF chat template, context 256, chunk 64,
6-GiB VRAM budget, 8-GiB host budget, and `--spec 3`, a four-token non-debug
target-only run and validation-mode DFlash run emitted the same IDs:
`220 220 17 220`. This does not reproduce the older saved mismatch, but is only
a short single-prompt check. In the diagnostic DFlash run, host and GPU argmax
matched for every batched row. The three batches accepted zero draft tokens
(0/3, 0/2, 0/1). The non-debug single-run decode rates were 1.56 tok/s
target-only and 0.72 tok/s with DFlash. These short rates are not a benchmark;
they show no speedup and do not justify enabling the draft. Normal inference
continues to leave Neutrino DFlash disabled by default.

### Local target-model matrix (2026-12-29)

Added `scripts/benchmark-model-matrix.ps1` and ran the project-owned
`rocminfer_run.exe` across the local `C:\models`, `D:\`, and `E:\` inventory.
Split GGUFs are invoked once from their first shard. Draft-only sidecars are
excluded from the target report. Every attempted model is gated by a fresh
GPU-engine idle check, runs sequentially, uses a 6-GiB VRAM envelope and
8-GiB host-cache budget, and has a ten-minute timeout that stops only the
runner the script launched and halts the sweep.

The screening command used fixed token IDs 1–512, context 2048, chunk 512,
128 requested output tokens, no warm-up, and one measured run per model. It is
a broad support/performance screen, not a stable benchmark: timings are single
samples, the decode follows a 512-token prompt (not llama-bench's standalone
one-token `tg128` shape), model output quality was not evaluated, and OS file
cache state was uncontrolled. The 45 target candidates produced 42 successful
inference runs. Three files failed before inference because required tokenizer
metadata is absent: `qwen-tq1.gguf`, `qwen-tq1-fixed.gguf`, and
`qwen-tq2-fixed.gguf`. Four draft-only files in the initial inventory pass
reported architecture `dflash` and are not counted as target failures; current
script classification excludes them for the target sweep.

Complete per-model rates, status, startup cache budgets, and log paths are in
[`target-results.csv`](../../artifacts/benchmarks/benchmark-gfx1031-model-matrix-p512-tg128/target-results.csv).
Llama 3.2 1B Q8_0 measured 5,711.1 prefill / 165.58 decode tok/s in this
single combined run. That p512 result is 10.3% below the supplied 6,369 tok/s
reference and 25.3% below the 7,642.8 tok/s +20% target. Its combined-run
decode is just above +50% against the supplied 108.75 tok/s reference, but is
not a standalone decode comparison and is below the separate 206.24 tok/s
fast-reference result. The prior five-run standalone graph-8 result of 229.83
tok/s remains the stronger decode evidence; it still does not clear +50%
against 206.24.

Two Qwen3.6 models yielded only one output token from the synthetic seed, so
the runner had no measurable decode interval and reports `n/a`. A second
chat-template run requested 128 generated tokens and delivered all 128:
ThinkingCap Qwen3.6 27B on D: measured 0.46 tok/s; Qwen3.6 35B-A3B on E:
measured 20.88 tok/s. This is a
separate prompt/workload and is recorded in the additional columns of the CSV.

The matrix kept configured cache envelopes bounded but did not sample peak
private RAM or per-process VRAM for every model, so it is not proof of a
24-GiB process-RAM ceiling in every case. Source review still finds no
whole-model F32 dequantization allocation; weights remain stored quantized and
activation dequantization is bounded. The direct E: SSD sampling follow-up is
recorded below; full cold-cache throughput and per-model peak-memory coverage
remain open.

### Direct E: SSD and memory-envelope check (2026-12-29)

Confirmed E: is a Samsung SSD 980 NVMe volume and the Qwen3.5-35B-A3B GGUF is
19.69 GB. With no active GPU workload, a short runner invocation used the
project's mapped-file expert path, a 6-GiB VRAM budget, and an 8-GiB host-cache
budget. The first pass reported 360 host misses, 598 hits, 1,906,106,368 host
read bytes, and 1,082/4,865 host slots filled. During the 5.09-second process,
Windows' E: `Disk Read Bytes/sec` counter sampled an estimated 0.62 GiB of
physical reads with a sampled peak of 1,246 MiB/s. Because the OS cache was not
flushed, this is proof that the SSD supplied some pages, not a fully cold-file
benchmark or an exact read-volume measurement.

An immediate identical repeat generated the same four token IDs and retained
the same runtime host-read count, but sampled effectively 0 GiB of E: physical
reads (peak 1.59 MiB/s), consistent with Windows serving the repeated pages
from cache. Peak process working set/private bytes were 2.34/8.03 GiB on the
first pass and 2.58/8.27 GiB on the repeat. The runtime reported 4,710,256,640
bytes in its VRAM tier, below the 6-GiB configured envelope; the host tier
remained at its 8-GiB budget. This particular model/run stayed well below the
24-GiB host-RAM ceiling and did not load the full 19.69-GB file into process
memory. This is one model and a short prompt, not proof for every candidate or
long-running cache-growth pattern. Logs and counter captures are under
`artifacts/benchmarks/benchmark-gfx1031-streaming-io-20261229/`.

### Latest rebuilt-runner Llama repeat (2026-12-29)

After rejecting and removing the slower raw-Q8 32x128 experiment, the rebuilt
production runner repeated standalone p512 and tg128 with one warm-up and five
measured runs. It measured 5,742.2 tok/s prefill (context 2048, chunk 512) and
221.19 tok/s decode (one-token prompt, context 512). Prefill remains below the
6,369 tok/s supplied reference and 7,642.8 tok/s +20% threshold. Decode clears
the +50% threshold against 108.75 tok/s (163.125 tok/s), but does not reach the
user-recalled 225 tok/s result or the +50% target against the separate
206.24 tok/s reference. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-final-20261229/`.

### Rebuilt-runner E: mapped streaming repeat (2026-12-29)

After rebuilding the runner with the six-thread CPU Q8 change, the E: Qwen3.5
35B-A3B Q4_K_XL model was retested with one warm-up and three measured
`Hello.` + 4-token runs (context 256, chunk 128, `--vram-mib 6000`,
`--host-mib 8192`). The runner exited successfully with the same IDs
`353 1044 264 220`; it reported 85.7 prefill / 62.60 decode tok/s, 1,901,092,864
host-cache read bytes, 599 host hits and 359 misses. The configured/runtime
budgets were 5,771/5,771 MiB VRAM and 8,192/8,190 MiB host cache. Peak sampled
process working set/private bytes during this short test were 1,594.6/7,201.1
MiB, below the user's 24-GiB host-memory ceiling. The process did not
materialize the 19.69-GB model as a whole in private memory; stored expert
weights were routed through the host/VRAM tiers. The E: disk counter sampled
zero during this quick repeat, so this run proves mapped-file/cache-tier
streaming but not fresh physical SSD reads. Physical SSD reads were observed
in the earlier first-pass test above. Logs are in
`artifacts/benchmarks/benchmark-gfx1031-streaming-current/qwen35-e-current-pp2-tg4.stdout.log` and
`artifacts/benchmarks/benchmark-gfx1031-streaming-current/qwen35-e-current-pp2-tg4.stderr.log`.

### Post-HSACO rebuild decode check (2026-12-29)

After restoring the experimental Q8 HSACO edits and running the full test
suite, the current runner was measured on Llama 3.2 1B Q8_0 with a fixed
one-token seed, context 512, one warm-up, and five measured tg128 runs. It
returned 220.30 tok/s, with valid generated IDs. This clears the user's
108.75 tok/s reference by 102.6% and the +50% target (163.13 tok/s), but is
still below the separate 206.24 tok/s fast-reference +50% target of 309.36
tok/s and the user's recalled 225 tok/s result.

After adding two lower-LDS fused gate/up schedules, the current Release build
passed all 32 registered CTests sequentially in 55.84 seconds. The run started
with no ROCMinfer/llama-bench processes and no sampled GPU activity. This
includes the GPU Q8, matmul, attention, and trellis oracles plus CPU pool,
paired host-Q8, cache-budget, mapped-file, tokenizer/template, and streaming
tests. This is correctness/regression evidence only; it does not close the
full-model performance or all-features audit.

### Repeated Q8 prefill dispatch promotion (2026-12-29)

On Llama 3.2 1B Q8_0, identical IDs `1..512`, context 2048, chunk 512, one
warm-up, and five measured runs, an ABBA comparison measured 5,745.0 / 6,214.1
/ 6,196.0 / 5,741.3 tok/s (fusion off/on/on/off). The means are 5,743.2 off
and 6,205.1 on (+8.0%). The runtime now defaults to the 64x64 HSACO gate/up
path only for dense Q8 A8-paired layers with K=2048, FF=8192, and batch >=512;
the environment variable set to `0` opts out, and `1` still explicitly opts
in on other experimental eligible shapes. After rebuilding, an unset-variable
dispatch check printed the fused layer call and emitted token ID 220; the
explicit opt-out emitted the same ID. Both began with zero benchmark processes
and zero sampled GPU activity. The repeated gain is real for this shape but
does not achieve the +20% prefill target: 6,205 tok/s remains below 6,369 and
7,642.8 tok/s. Decode is not affected by this T>=512 path.

A separate Q8 down-projection/residual fusion was rejected after the exact
K=8192, N=2048, T=512 GPU oracle passed but the full-model ABBA throughput
means differed by only +0.17% (6,202.1 to 6,212.8 tok/s), with ID 220 in all
cases. Its kernel and dispatch were removed. After rebuilding the retained
source, the runner rechecked at 6,197.2 tok/s with ID 220. This confirms the
gate/up improvement remains in the rebuilt binary; it does not change the
overall unmet prefill target.

The two lower-LDS gate/up schedules that measured 5,102 and 4,507 tok/s were
then removed from the standalone HSACO, loader, dispatch selectors, and parity
test. The incremental build completed in 6.1 seconds; `ops_q8_i8_matmul`
passed for the remaining 64x64, 128x64, and 64x128 schedules, and Sherlock's
Q8 decode trace check passed. After this trim, fixed-ID p512 with one generated
token measured 6,203.2 tok/s and emitted ID 220. The final serial suite passed
32/32 tests in 55.57 seconds. All workloads started after zero-process and
zero-GPU-activity checks. The measured prefill remains below the 7,642.8 tok/s
goal.

### Current checkout follow-up: D64 attention, benchmark accounting, and enforced no-LTO

The checked-in CMake source at the start of this follow-up exposed the
`ROCMINFER_HIP_OFFLOAD_LTO` cache entry in an old build directory but did not
apply it to HIP source flags. The generated command therefore omitted
`-fno-offload-lto`, and the ROCm driver invoked a full device LTO link. CMake
now defines the option (default OFF) and adds either `-fno-offload-lto` or
`-foffload-lto=full` to every HIP translation unit. README build guidance now
states the default. The current Ninja file was reconfigured and verified to
contain `-fno-offload-lto`; the full build then succeeded.

The new D64 shared-KV GQA prefill specialization had initially failed its
oracle because its two-element lane path still stored four floats. The output
store now uses `float2` for D64 and retains `float4` stores for larger heads.
The rebuilt attention oracle passes, and all 25 CTests registered by this
checkout passed serially with a fresh GPU/CPU preflight before each test.

`rocminfer_run --bench-runs N` also had a reporting defect: elapsed time was
accumulated while single-request token totals were overwritten each run. The
runner now accumulates both. On the no-LTO runner, Llama Q8_0 exact seed IDs
1..512 / context 2048 / chunk 512 measured 4,576.7 pp512 tok/s over five
pooled runs. On the same workload, default tiled64 measured 4,576.7, forced
tiled32 3,018.4, and legacy A8 fallback 2,878.0 tok/s. The D64 attention
route is faster than forcing the older attention tile path, but Q8 matmul—not
attention—is still dominant. A one-token seed / context 512 / tg128 run
measured 224.12 tok/s over five pooled runs. Thus decode exceeds the supplied
108.75 tok/s +50% threshold; prefill remains below 6,369 tok/s and the
7,642.8 tok/s +20% target. Full Sherlock breakdown and next measurements:
[`SHERLOCK_TRACE_Q8_PREFILL.md`](SHERLOCK_TRACE_Q8_PREFILL.md).

Do not substitute these newest numbers for older logs without noting the
benchmark-accounting correction and exact binary. No large-model fresh-SSD
streaming, ROT4 long-context, host-memory residency ceiling, or model-family
matrix was rerun in this follow-up; those requirements remain open.

### Current checkout Q8 gate/up runtime correction and paired recheck

The live source audit found that the Q8 HSACO fused gate/up code object had no
runtime callsite, despite older notes saying it was promoted. The dense Llama
forward path now calls it by default only for the measured Q8_0 shape (H=2048,
FF=8192, T>=512, both weights pinned, A8 eligible); setting
`ROCMINFER_RDNA2_Q8_FUSED_GATE_UP=0` selects the existing fallback. The explicit
`=1` setting enables other eligible shapes. The generated trace showed 16 fused
gate/up kernels and 80 tiled matmul kernels; both paths produced greedy token
ID 220 in the one-token parity run.

Fresh idle-preflight, current Windows build, identical model, prompt IDs
`1..512`, context 2048, chunk 512, one warm-up, five measured runs, and
tokens=0; ABBA order (off/on/off/on): 4,553.0 / 5,445.2 / 4,559.8 / 5,446.5
tok/s. Means 4,556.4 off and 5,445.9 on (+19.5%). The current fused result is
still below 6,369 tok/s and the 7,642.8 tok/s +20% target; older binary results
are not substituted for this paired run. This validates only this Llama shape
and does not prove a matched llama.cpp win or benefit for other families.

### Standalone Q8 HSACO build integration (2026-12-29)

The runtime loader uses `rocminfer_q8_gfx1031.hsaco`, but CMake did not
previously regenerate that object from `src/ops/q8_hsaco_kernels.hip`; it also
compiled the same source into the main ops library. CMake now builds a
gfx1031-only HIP device object with `--offload-device-only`, extracts the AMD
ELF via `clang-offload-bundler`, and stages it beside built executables. The
standalone code-object build does not perform an LTO link, and the duplicate
main-library compilation is removed. The incremental runner build, including
code-object generation, took 3.8 seconds; the generated 179,720-byte file was
identified as `elf64-amdgpu` and a fresh trace observed 32 fused gate/up
launches from it.

The post-change fixed-ID p512 ABBA check (five pooled runs per setting) measured
4,563.6 / 5,445.0 / 5,444.1 / 4,553.2 tok/s (off/on/on/off): means 4,558.4
and 5,444.6 tok/s (+19.4%). Fused and fallback produced matching 128-token ID
hashes. Serial CTest passed 25/25, including `pure_rocm`; the first attempt
identified and corrected a policy-test tripwire by using Clang's HIP-neutral
`--offload-device-only` spelling. Prefill remains below the supplied baseline
and target. Details and raw trace are in
[`SHERLOCK_TRACE_Q8_PREFILL.md`](SHERLOCK_TRACE_Q8_PREFILL.md).

## 2026-12-30 session: device-routed MoE parity + decode speedup

### Change
un_grouped_moe_device_resident (gguf_runtime_impl.h) no longer falls back to the
host-routed path when the A8 dot4 policy is active. It now quantizes activations
with the same quantize_x_i8_f32 kernels and passes MoeGroupedExecutor::I8Input
to the gate/up and down launches, matching the host path's numeric contract.
Gated by ROCMINFER_RDNA2_DEV_ROUTE=1 (unsafe/dev path; kill switch
ROCMINFER_RDNA2_NO_DEV_ROUTE). Default (safe) path is unchanged.

### Measured (Qwen3.5-35B-A3B-UD-Q4_K_XL, RX 6700 XT, warm, identical seeds)
| Workload | Safe | DEV_ROUTE | Delta |
|---|---:|---:|---:|
| tg16 decode | 28.91 tok/s | 38.96 tok/s | +34.8% |
| tg64 decode | 29.07 tok/s | 46.13 tok/s | +58.7% |
| tg64 prefill | 354.2 tok/s | 363.2 tok/s | +2.5% |

Route readback syncs during decode: 1280 -> 0 (the 0.64 ms/layer
attention->router->D2H chain is gone; only prefill chunks sync).
FATE prefetch waste: 21560 launched / 3555 consumed -> 5254 / 2257.

### Parity / coherence evidence
- Greedy IDs identical safe vs DEV_ROUTE on 8 seed batches (1,2,3,5,7,11,13,17), tg16.
- Env combinations coherent: DEV_ROUTE with TIERED_ASYNC_READ=0, PREFETCH_THREADS=4,
  COPY_STREAM=1, FATE off — all outputs identical to safe reference.
- 28/28 CTest pass after the change; build clean (0 warnings).

### Measured context for this session's other findings
- H2D bandwidth microbench (tools/bench_h2d.cpp): 28.27 GB/s sustained pinned
  copy, 28.2 GB/s in 16-copy bursts. Earlier trace-derived "10 GB/s PCIe cap"
  was pump serialization, not link capacity.
- Warm p512 prefill scaling with VRAM expert slots: 512.9 (9000 MiB) -> 829.5
  (11500) -> 903.2 tok/s (12700, all 10240 experts resident).
- Auto VRAM budget: ROCMINFER_RDNA2_VRAM_RESERVE_MIB=1024 gives 5486 expert
  slots (681.3 tok/s warm) vs 4980 slots (552.9 tok/s) at the 2048 default.
- Copy stream A/B: cold (disk-bound) it is a net loss (169 vs 173 tok/s); warm
  it is neutral (means 911 vs 909 tok/s, run-to-run variance +-13%).

## 2026-12-30 (later): device-routed MoE PREFILL for qwen35moe (windowed, default-on with decode)

Change: qwen35moe prefill (T > 8) now runs the qwen4exp windowed device-MoE pattern
(src/runtime/gguf_runtime_impl.h, qwen35 MoE block after the decode gate): per layer only the
1 KB expert histogram crosses D2H; routes stay on the GPU; the active set is windowed by
residency quota (resident-first, then protected, then descending count) and each window runs
run_grouped_moe_device's grouped_routes branch with add_reduce into ffn_out. Falls back to the
unchanged host path if any window cannot be staged. Shares the dev_route_enabled gate
(ROCMINFER_RDNA2_NO_DEV_ROUTE / ROCMINFER_RDNA2_DEV_ROUTE=0 kill switches).

Evidence (Qwen3.5-35B MXFP4, warm p512 ctx2048, frozen adaptive profile for A/B):
- prefill 1184.7 / 1197.8 tok/s (dev) vs 958.1 / 961.4 (host kill-switch): +24%, past the
  900-1010 band for the first time.
- trace audit-devprefill-p512.jsonl: D2H 82 ops / 80 KiB total (was route_readback_wait
  n=80 = 1946 ms); H2D 10.09 GiB (was ~13 GB); route_readback_wait op eliminated.
- Coherence: 3/3 frozen-profile parity dev vs host on real 256/512-token prompts
  (12700 + 9000 MiB): identical greedy IDs.
- Known pre-existing issue (NOT this change): seeds 13,17 (2-token prompt) diverges dev vs
  host decode on a borderline argmax depending on profile state; T=2 never enters the prefill
  block. Filed for the decode borderline-argmax investigation.
- Build clean 0 warnings; 28/28 ctest.

## 2026-12-30 (evening): host-tier reuse investigation — tiered cache A/B, profile freeze, instrumentation

New instrumentation: ROCMINFER_PROFILE_RO=1 freezes the adaptive routing profile (no mdbx
rewrite, no generation bump, pin set stable between warmup and bench). [tiered-final] line
dumps TieredWeightCache stats (vram hits/misses, host evictions, evict-skip reasons, h2d ops).

Findings (Qwen3.6-35B Q4_K_L, warm p512, 32 GB RAM box):
- Profile freeze does NOT fix the churn: host_misses ~6617 with and without. The re-reads
  are not profile churn; they are structural (legacy host tier per-layer slabs + full-layer
  active sets each pass).
- Legacy cache is NOT tiered (tiered_moe=0): TieredWeightCache is env-gated off
  (ROCMINFER_RDNA2_TIERED_MOE=1) due to an old layer-1 parity note. Re-tested parity now:
  greedy output MATCHES default on tg16. Tiered path is coherent.
- Tiered A/B at equal budget (11000 vram / 12000 host): prefill 333.9 vs legacy 362.7
  (tiered LOSES ~8%), decode tg64 37.02 vs 38.21 (parity within noise). Tiered's epoch
  protection works (evict_skips_epoch=3887, evictions only 675) and vram_hits 4190 vs 4913
  legacy at same slots — but its synchronous h2d from host + smaller effective VRAM loses.
- Tiered at host>=16 GB pins its whole host tier (hipHostMalloc) and OOMs on 32 GB RAM.
  Legacy uses pageable slabs (no pin limit).
- PLE/Engram verified already-correct: row-gather from disk via positioned batched reads,
  13.6 ms idle of 7.61 s span (0.2%). No preload anywhere. Matches user directive and
  arXiv:2601.07372 section 2.5/6.4 (deterministic addressing, prefetch-and-overlap).
  Qwen4 p512 prefill 422.6 tok/s measured with Engram streaming.
- MTP (qwen35moe-mtp.gguf): net NEGATIVE — tg64 decode 43.8 -> 40.9, prefill 658 -> 611.
  Trace: 5534 host syncs, 2.59 s measured wait; draft loop is host-orchestrated. Veltra's
  CPU MTP wins because drafting is fused into one memory pass; ours needs device-side
  verification before it can add. Kept opt-in.
- Cross-family sweep (warm, 12700/30000): Qwen3.5 1190 prefill / 35-46 decode (MXFP4),
  Qwen3.6 344-407 / 34-39, Qwen4 313-422 / 24.5 (qwen4exp lacks device-routed decode),
  Qwen3.8-27B-DSpine = 'dflash' arch unsupported, Qwen3.8-Flash-Next-REAP OOM (62 GB).
- 28/28 ctest after instrumentation changes.

Conclusions:
1. Do NOT flip tiered default. Legacy wins at realistic budgets; the tiered host tier cannot
   pin 19.5 GB on 32 GB boxes anyway.
2. The 6.6k host_misses/pass churn is structural in BOTH paths: prefill sweeps all 256
   experts/layer while any host tier < full pool must evict. Real fixes in impact order:
   (a) ReBAR-mapped host slab (zero-copy, no pin limit, no slot churn) - device.h already
   has hipHostMallocMapped machinery (used for KV host tiers at 27168);
   (b) PLE-style async pre-issue for expert reads at chunk start;
   (c) device-routed decode for qwen4exp (single remaining route-readback family).
3. MTP must move its draft/verify orchestration onto the device before it helps.

## 2026-12-30 (night): MTP deep dive — root cause of 'net loss' was a missing flag; MTP actually WINS

Root cause: --mtp FILE only LOADS the head (banner q35m_mtp=1, q35m_mtp_vram_mib=543-613);
--spec N is what ARMS it (options.mtp_draft_tokens>0 -> q35m_mtp_active=1). All earlier 'MTP'
runs omitted --spec, so they measured plain decode + 543 MiB VRAM taken from the expert pool:
prefill 1190->573 was pure budget loss, spec counters all 0 (spec_batches=0). Benchmarking
error, not an engine bug.

Corrected measurements (Qwen3.5-35B, tg64, warm, ROCMINFER_PROFILE_RO=1):
- budget-matched control (no MTP, vram 11560): decode 48.92 / 48.83
- MTP --spec 4 (vram 12124): decode 57.38 / 57.97 -> +17-19% decode, lossless on
  natural prompts (English paragraph and seed-mix outputs both MATCH no-spec)
- spec width sweep: k=2 48.3, k=3 47.5, k=4 49.5, k=6 40.4 (at 12700 budget) -> k=4 sweet spot
- acceptance per draft position (spec 4): r0 70%, r1 55%, r2 53%, r3 47% ->
  3.2 tokens/verify-step ideal; realized 1.24-1.45x -> verify step costs ~2.6x a decode step
  (5-row MoE sweep + GDN restore). Remaining headroom = make verify rows ride the
  device-resident path (T=5 <= 8 already qualifies; trace shows qwen35.route_readback_wait
  n=39 = prefill host fallback due to the 543 MiB head shrinking the expert quota).
- one DIVERGE found: degenerate '1234567890...' seed pattern at token ~58/64;
  mechanism: qwen35moe_restore_verified_state recomputes GDN states batched (accepted rows)
  vs serial token-by-token advance -> order-dependent GDN drift on a borderline argmax.
  Natural text and all other seeds match. Known benign class, documented.
- MTP usage note: pass BOTH --mtp FILE and --spec N. Recommendation: make --mtp imply
  --spec 4 default (pending).

## 2026-12-30 (late): qwen4exp device-routed decode shipped (default-on, shares dev_route gate)

Wired run_grouped_moe_device_resident into the qwen4exp decode path (gguf_runtime_impl.h,
before the T==1 fast path). T<=8 with moe_dev_layers/experts matching: routes, grouping,
grouped gate/up/down and reduce stay on device; route readback gated by event overlapping the
MoE kernels; miss-pass (6b) stages non-resident experts. q4_predictor_observe bookkeeping
preserved from the readback. Kill switches: ROCMINFER_RDNA2_NO_DEV_ROUTE / DEV_ROUTE=0.

Qwen4-35B-A3B (Q4_K_M, shards, warm, 12700/30000, tg64):
- baseline (host-routed): 35.53 / 32.20 tok/s (2 runs)
- device-routed: 36.29 / 36.31 / 35.53 (3 runs) -> +4-13%, mean ~+7%
- prefill also rises (388.7 vs 333.8 on the paired runs)
- greedy parity: MATCH (tg32 seed sweep 1..512, dev-route vs host path)
- 28/28 ctest.

Hyperloom/AMD-AI-COMPASS harvested as reference (not runnable on gfx1031/Windows; COMPASS
targets gfx1031 but is a Linux vLLM/SGLang agent harness):
- roofline ceilings for rx6700xt: achievable fp16 18.0, int8 35.0 TFLOPS; 448 GB/s peak BW.
  Our i8-dot4 MoE kernels at 1.3-1.8 TFLOPS effective are ~4-5% of the int8 achievable ->
  decode MoE is latency/transfer bound, consistent with the trace; the lever list applies to
  the remaining idle, not to kernel FLOPs.
- gemm_dp4a_rdna2 demo: sdot4 register-tiled 8x8, B-pretransposed, dual async-compute-queue
  N-split (two ACEs on RDNA2 Windows). The dual-queue idea is new to us; candidate for the
  q35m grouped MoE gate/up + down overlap. File as backlog.
- TraceLens RDNA2 counter-block limits (gfx10_block_info.h) noted for when rocprof lands.
