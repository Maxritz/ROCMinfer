# Q8_0 Dense-I8 NT8 / NT16 Experiments

## Scope

The experimental schedules are wired into `matmul_i8_dense_f32()`, which is the
Q8_0 dense-I8 dispatch used by the measured DOT4 prefill path. This is distinct
from `matmul_q8_0_i8_f32()`, which has its own Q8-specific kernel and token-tile
selection. Changing that helper alone does not tune the measured
`matmul_dense_i8_kernel` route.

The established NT4/NROW4 schedule remains the default. The opt-in setting is:

```text
ROCMINFER_RDNA2_Q8_DENSE_NT=8
ROCMINFER_RDNA2_Q8_DENSE_NT=16
```

The setting is considered only for Q8_0, single-plane activations, and
`tokens > 8`. The existing explicit MMQ override is checked first, and the
existing explicit Q8 tiled override is allowed to take precedence. Unsupported
or absent values retain NT4. The test calls the dense dispatcher directly, so it
isolates schedule dispatch from the runtime's separate `ROCMINFER_RDNA2_DOT4`
eligibility gate. End-to-end model runs must still set DOT4 explicitly.

| Schedule | NT | NROW | Rows/workgroup (`8 * NROW`) | Accumulators/thread (`NT * NROW`) |
|---|---:|---:|---:|---:|
| Baseline | 4 | 4 | 32 | 16 |
| Candidate A | 8 | 2 | 16 | 16 |
| Candidate B | 16 | 1 | 8 | 16 |

The experiment changes token rows per workgroup while preserving the same
K-partitioning, dot4 arithmetic, and warp reduction. It is not a new MMQ kernel.

For a 28-token prompt and 2,048 output rows, the CTA counts are:

| Schedule | Token tiles | Row tiles | Total CTAs |
|---|---:|---:|---:|
| NT4/NROW4 | 7 | 64 | 448 |
| NT8/NROW2 | 4 | 128 | 512 |
| NT16/NROW1 | 2 | 256 | 512 |

Thus NT8/NT16 reduce token-tile count and the logical weight-read multiplier,
but they also increase row-tile count. This is an explicit trade-off to measure,
not an assumed win. The kernel test records median and p95 matrix time for each
schedule; the full-model benchmark remains the final acceptance gate.

## GPU test

Build the new target with the repository's existing Windows ROCm toolchain:

```powershell
cmake --build build --target rocminfer_test_q8_i8_matmul -- -j 8
ctest --test-dir build -R ops_q8_i8_matmul --output-on-failure
```

The test exercises odd row/token tails, K/V-like, Q/output-like, FFN gate/up-like,
and FFN-down-like Q8_0 shapes. It compares NT8 and NT16 against NT4, checks
output padding sentinels, and checks NT4 against an independent CPU Q8_0 oracle
for a small shape and a representative 512x2048 projection. For model-sized
shapes it reports 21-sample median and p95 per-matrix GPU event timings.

## End-to-end model comparison

Run the same model, prompt, context, generated-token count, and warm-up policy
for NT4, NT8 and NT16. Do not set MMQ or the tiled override during this test.

```powershell
$env:ROCMINFER_RDNA2_DOT4 = "1"
$env:ROCMINFER_RDNA2_NO_Q8_PREPACK = "1"
Remove-Item Env:ROCMINFER_RDNA2_Q8_MMQ -ErrorAction SilentlyContinue
Remove-Item Env:ROCMINFER_RDNA2_Q8_TILED -ErrorAction SilentlyContinue

$exe = "C:\Users\rr\Desktop\RocmInfer-Max\build\rocminfer_run.exe"
$model = "D:\Llama-3.2-1B-Instruct-Q8_0.gguf"
$prompt = "Write a short story about a robot learning to paint. The robot lived in a small workshop and spent every day watching the old painter work."

foreach ($nt in @("4", "8", "16")) {
    $env:ROCMINFER_RDNA2_Q8_DENSE_NT = $nt
    & $exe $model $prompt --tokens 32 --context 512 --warmup 1
}
Remove-Item Env:ROCMINFER_RDNA2_Q8_DENSE_NT -ErrorAction SilentlyContinue
Remove-Item Env:ROCMINFER_RDNA2_NO_Q8_PREPACK -ErrorAction SilentlyContinue
```

Use repeated interleaved runs and compare medians and p95, not the fastest
single result. Capture a trace for each variant and confirm its kernel name is
`matmul_dense_i8_kernel`, `matmul_dense_i8_nt8_kernel`, or
`matmul_dense_i8_nt16_kernel`, respectively. Prefill and decode throughput must
be reported separately.

## Prepacked Q8 schedules

The prepacked Q8_0 dense kernel has a separate opt-in schedule selector,
`ROCMINFER_RDNA2_Q8_PREPACK_SPEC`. It is distinct from
`ROCMINFER_RDNA2_Q8_DENSE_NT`, which selects the non-prepacked dense-I8
kernel above. Supported candidates are `8x4`, `8x2`, `16x1`, and `16x2`; an
unset or unrecognized value retains the production `4x4` schedule. NT8/NROW2
and NT16/NROW1 keep 16 accumulators per thread, matching the NT4/NROW4
baseline while changing token reuse and row work per CTA.

For each candidate, first run the Q8 I8 matmul oracle test in a separate process
with the environment variable set, then run the same fixed-token Llama Q8_0
workload repeatedly. Compare output IDs, prefill, and decode independently.
The switch is experimental; no candidate is promoted without parity and a
repeatable end-to-end gain. The generic prepacked trace label currently does
not identify the selected tile, so record the environment value alongside
trace output.

## Q8_0 tiled64 prefill schedule

`matmul_i8_tiled64_kernel` has separate 64-token and 128-token workgroup
templates. On gfx1031, the 64-token template improved the measured Llama 3.2
1B Q8_0 512-token prefill from 4,618.9 to 5,760.2 tok/s in the initial A/B
run, while decode was unchanged within noise (163.27 vs 163.38 tok/s). The
production default now selects the 64-token schedule for Q8_0 batches of at
least 512 tokens; smaller batches and other quantization types retain the
existing selection.

`ROCMINFER_RDNA2_Q8_TILE64=0` forces the previous 128-token schedule for
comparison, and `=1` forces 64-token scheduling for every eligible Q8_0 batch.
The 64-token path passed the Q8 tiled oracle at the added 512-token shape and
produced identical generated token IDs in a 128-token A/B inference. With the
new automatic default, the five-run p512/n128 result was 5,754.9/163.46 tok/s.
This is a verified optimization versus the previous ROCMinfer path, not yet the
requested +20% prefill versus the supplied llama.cpp baseline (6,369 tok/s).
Keep the environment override available for regressions and future gfx1031
measurement.

## Rejected raw-Q8 32x128 HSACO candidate (2026-12-29)

A separate raw-Q8 HSACO kernel was tested to halve the token-tile count by
processing 32 output rows by 128 prompt tokens per CTA. The Q8 tiled GPU test
passed against the existing dense-i8 reference, including non-256 K sizes and
row/token tails. End-to-end performance contradicted the weight-reuse
hypothesis:

| Route | p512 tok/s, 5 measured runs |
|---|---:|
| Existing 64x64 production route | 5,663.9 |
| 32x128 candidate | 505.7 |
| Candidate with explicit per-row weight-vector reuse | 534.3 |

Both candidate runs used the same runner, fixed IDs 1..512, context 2048,
chunk 512, one warmup, and five measured runs. The candidate is removed from
the runtime; the production default was not changed. Raw logs are retained in
`benchmark-gfx1031-q8-tile32x128-ab/` for diagnosis. Correctness alone is not
enough to promote a kernel when its end-to-end result is this much slower.

The first build also separated compilation costs: changing the shared kernel
header caused a 383.89-second `ggml_ops.hip` rebuild, while the incremental
standalone HSACO compile itself took 1.85 seconds. Therefore, the HSACO split
is effective for isolated kernel edits only when they do not touch headers
included by the large generic HIP translation unit. To make that boundary
explicit, the host-facing Q8 prepack/HSACO declarations now live in
`src/ops/q8_kernels.h`; the generic `ggml_ops.hip` translation unit does not
include it. The one-time refactor build and both Q8 GPU tests completed
successfully. Future HSACO wrapper/interface edits confined to this header and
its implementation should no longer invalidate the generic HIP object.

## Infinity Cache / row-window follow-up

No row-windowing is included in this first patch. A row window is a software
working-set schedule; it does not reserve a physical Infinity Cache way or
partition. Test 8, 12 and 16 MiB windows only after NT8/NT16 are measured and
only with cache counters or a controlled trace indicating cache pressure.

For the current Llama 3.2 1B Q8_0 dimensions, the largest projection weight
matrix is approximately 17.8 MB. It is smaller than either the 96 MB Infinity
Cache on the RX 6700 XT or a 64 MB cache on another target. Splitting this
projection can add kernel launches and should not be assumed to help. The
64/96 MiB synthetic stress cases are useful for a separate row-window study,
but they are not evidence of an end-to-end model speed-up.

## Opt-in fused Q8 gate/up SiLU experiment (2026-12-29)

Added a standalone gfx1031 HSACO kernel that consumes the already-quantized
activation once, computes Q8_0 gate and up projections, and writes
`SiLU(gate) * up` directly. Runtime dispatch is opt-in via
`ROCMINFER_RDNA2_Q8_FUSED_GATE_UP=1`; it is restricted to dense Q8_0 pairs with
resident, non-requantized weights and prefill batches of at least 64 tokens.
Streamed/unpinned weights and all other cases stay on the existing path. The
default is unchanged.

The new test compares the fused HSACO against two existing dense Q8 GEMMs plus
SiLU at 64x256x64: max absolute error `9.54e-7`, cosine `1.0`, intact output
padding. The full `ops_q8_i8_matmul` GPU test passed. A 512-token Llama 3.2 1B
Q8_0 run also produced the same greedy output ID (`220`) with fusion on and
off.

Four alternating five-run p512 A/Bs (fixed IDs 1..512, context 2048, chunk
512, one warmup) measured 5,738.0 and 5,738.4 tok/s off versus 6,209.2 and
6,206.2 tok/s on. The paired means are 5,738.2 versus 6,207.7 tok/s (+8.18%),
so the improvement repeated in both measurement positions. This is a promising
opt-in result, but it is not the requested
20% over the supplied 6,369 tok/s llama.cpp baseline: the fused result remains
2.53% below that baseline and 18.8% below the 7,642.8 tok/s target. Do not
promote it as default or describe it as meeting the goal without broader
repeated A/Bs. The runtime diagnostic confirms resident gate/up pointers and
the eligible branch. A named trace scope now records the HSACO kernel directly;
the verified p512 trace shows `q8_hsaco_gate_up_silu_64x64` at grid 8x128,
with about 2.27 ms device time per large gate/up projection pair.

Further p512 alternatives were tested with gate/up fusion enabled under the
same five-run settings. None beat the 64x64 fused route:

| Schedule | p512 tok/s |
|---|---:|
| 64x64 fused default | 6,204.1; repeat mean 6,207.7 |
| 64x128-token fused | 5,910.2 |
| 128x64-row fused | 5,518.8 |
| existing 128-token Q8 tile | 5,447.3 |
| dense-I8 NT8 | 3,950.0 |
| dense-I8 NT16 | 2,792.9 |
| A8_X2 | 2,783.4 |

The 128x64 and 64x128 HSACO kernels both pass direct GPU parity but remain
opt-in because they are slower end-to-end. The 64x128 candidate halves token
grid width and reuses activation staging, but did not compensate for its extra
register/synchronization cost. NT8/NT16 and A8_X2 are rejected for this model
shape. The fused trace's remaining device-time leaders are 36.4 ms for fused
gate/up (16 calls), 30.7 ms for other Q8 tiled GEMMs (80 calls), and 9.6 ms
for attention (16 calls); the next investigation should target the other Q8
projection schedule or attention rather than add more gate/up variants.

Chunk-size A/B with the 64x64 fused route confirmed chunk 512 remains best:
512 measured 6,207.7 tok/s (alternating-repeat mean), chunk 256 measured
5,395.1, and chunk 128 measured 4,999.2. A separate five-run p2048 A/B with
chunk 512 measured 4,562.7 tok/s off and 4,851.6 tok/s fused (+6.33%). The
fused route helps at both lengths, but does not close the prefill goal; the
longer prompt remains a weaker point and needs independent attention/FFN
optimization with matched llama-bench measurement.

The current runner's separate tg128 measurement (one-token prompt, context
512, one warmup, five measured runs) was 220.41 tok/s. This exceeds the
supplied 108.75 tok/s llama.cpp baseline by 102.7% and clears the +50% target
(163.13 tok/s); it is just below the user's remembered 225 tok/s mark. This
decode path does not use the new fused-prefill kernel.

Logs are in `benchmark-gfx1031-gateup-off/` and
`benchmark-gfx1031-gateup-fused/`.

## Acceptance criteria

- NT4 output and dispatch remain unchanged when the variable is absent.
- NT8 and NT16 match NT4 within the strict schedule-parity tolerance in the GPU
  test; the NT4 route also passes the CPU oracle checks.
- No output-padding sentinel is overwritten.
- The full Llama workload confirms the intended kernel names and shows a
  repeatable improvement over NT4 before either schedule is promoted.
- No quantisation, precision, API or default dispatch changes are made.

## CPU Q8 two-token AVX2 prefill experiment (2026-12-29)

The six-thread CPU Q8 path already quantized each activation to two int8 planes,
but then walked tokens one at a time for every output row, rereading each packed
Q8_0 weight block. The path now handles token pairs per output row: one packed
weight block feeds four activation-plane dot products. An odd final token and
single-token decode retain the existing implementation. This does not dequantize
weights into a float matrix; weights stay in their stored Q8_0 form.

Release build (`cmake --build build-clean-ninja --target rocminfer_run -j 6`)
passed after correcting the AVX2 reduction helper's target annotation. The GPU
`ops_q8_i8_matmul` CTest passed (2.70 s). On the Ryzen 5 5600X with six CPU
threads, Llama 3.2 1B Q8_0, context 1024, chunk 512, repeated 512-token
`hello` prompt, one warmup and three measured runs, prefill measured 34.3 and
32.6 tok/s in two consecutive runs. Their mean is 33.45 tok/s, +40.0% versus
the prior 23.9 tok/s CPU measurement (different prompt text, same 512-token
shape). Both repeated runs produced ID 323. The unchanged one-token decode
path measured 16.29 tok/s over three runs, consistent with the earlier
16.22 tok/s CPU result. This is an initial CPU prefill improvement, not
evidence of parity with GPU or the overall llama.cpp target; broader CPU model
coverage remains unmeasured after this change. A CPU-only unit test now checks
the paired AVX2 helper against two independent existing Q8_0 two-plane dots at
K=32, 256 and 2048; `ops_host_q8_pair` passes.

The rebuilt runner was also retested on the fixed-ID GPU p512 workload
(context 2048, chunk 512, one warm-up, three measured runs). It measured
5,752.5 tok/s with fusion off and 6,208.3 tok/s with fusion on (+7.9%). Both
tests began with zero ROCMinfer/llama-bench processes and zero sampled GPU
activity. This confirms the current build retains the previously measured
fused-prefill gain but still misses the 7,642.8 tok/s target.

The opt-in `ROCMINFER_RDNA2_FUSE_NORM_A8=1` path was then tested against
gate/up fusion alone using the same 512 fixed IDs, one warm-up, five measured
runs, context 2048, chunk 512, and one generated token. Gate/up-only measured
6,206.1 tok/s; adding fused RMSNorm+quantization measured 6,176.1 tok/s
(-0.48%). Both produced greedy ID 220. Keep fused RMSNorm+quantization
unpromoted for this workload; saving a launch did not offset its kernel cost.

Two isolated-HSACO micro-optimizations were also falsified and removed. Explicit
unrolling of the eight Q8 sub-block loop measured 6,157.1 tok/s versus 6,206.1
for the matched gate/up-only case (-0.79%), despite passing fused-kernel parity.
Replacing SiLU's `expf` with the existing hardware `exp2` approximation passed
parity (max absolute error `3.81e-6`) but measured 6,219.6 tok/s, only +0.22%
versus 6,206.1 and within observed run-to-run variation. Neither candidate is
retained. The restored HSACO passed the complete sequential CTest suite:
32/32 tests, including Q8 tiled/matmul, fused gate/up, attention, MoE streaming,
trellis, CPU pool and the new host Q8 pair oracle (56.46 s total).

Two additional lower-LDS fused gate/up schedules were evaluated on the same
fixed-ID p512 workload (context 2048, chunk 512, one warm-up, five measured
runs, one generated token). The 64-row x 32-token schedule used 29,184 bytes
of LDS and measured 5,102.3 tok/s; the 32-row x 64-token schedule also used
29,184 bytes and measured 4,506.9 tok/s. Both passed fused-kernel numerical
parity, but lost 17.8% and 27.4%, respectively, against the 64x64 schedule at
6,206.1 tok/s. Smaller LDS alone therefore did not improve this workload; the
extra CTAs and repeated input/weight traffic outweighed the occupancy benefit.
Both schedules and their runtime selectors, loader lookups, and parity-loop
cases have now been removed. This keeps the standalone HSACO and startup path
smaller without losing a useful production schedule.

### Bounded default dispatch for the measured Llama Q8 prefill shape

An ABBA full-model repeat used identical prompt IDs `1..512`, context 2048,
chunk 512, one warm-up, and five measured runs per case. Fusion-off measured
5,745.0 then 5,741.3 tok/s; fusion-on measured 6,214.1 then 6,196.0 tok/s.
The paired means are 5,743.2 and 6,205.1 tok/s (+8.0%). The measured off-run
drift was 0.1%, much smaller than the gain. The HSACO gate/up path already had
kernel parity coverage, and the matched one-token full-model check emitted ID
220 with both routes.

The runtime now selects 64x64 fusion by default only for dense Q8 A8-paired
layers with `K=2048`, `FF=8192`, and a batch of at least 512 tokens. Setting
`ROCMINFER_RDNA2_Q8_FUSED_GATE_UP=0` opts out; `=1` retains explicit selection
for other experimental shapes. This bound avoids extrapolating the win to
other dimensions/model families. A post-build default-dispatch check confirmed
the fused layer was entered with the variable unset and produced ID 220;
explicit opt-out produced the same ID. One-run prefill samples were 6,205.5
and 5,743.4 tok/s, respectively. These are path/ID checks, not the reported
five-run throughput estimates.

The +8.0% gain does not meet the supplied +20% prefill goal: even the fused
mean is below both the supplied 6,369 tok/s reference and the 7,642.8 tok/s
target. Decode is unchanged by this prefill-only dispatch.

### Rejected Q8 down-projection + residual fusion

A fixed-shape in-place variant combined the 8192-to-2048 Q8 down projection
with the immediately following residual add. The standalone GPU oracle at
K=8192, N=2048, T=512 matched the separate matmul-plus-add result (max absolute
error 2.55e-4). Full-model ABBA at fixed IDs `1..512`, context 2048, chunk 512,
one warm-up and five measured runs produced 6,195.9 / 6,207.3 / 6,218.2 /
6,208.2 tok/s (fusion off/on/on/off), with output ID 220 in all four cases.
Paired means were 6,202.1 off and 6,212.8 on (+0.17%), within run noise. The
variant was removed; eliminating an intermediate and a launch did not yield a
measurable end-to-end gain on this GPU/model. The experiment also forced a
rebuild of the large `ggml_ops.hip` translation unit (compiler working set
about 1.7 GiB), strengthening the case for keeping future isolated Q8
experiments in the standalone HSACO unit when their kernel boundaries allow.

### Isolated Q8 down-projection tile schedule

The exact down-projection shape (N=2048, K=8192, T=512) was measured with
alternating GPU events. The 64-token tile took 1.1041 ms versus 1.4696 ms for
the 128-token tile (ratio 0.751), with identical outputs (maximum absolute
difference 0). The production selector already chooses the 64-token schedule
for Q8 batches of at least 512 tokens, so the measurement justified no
dispatch change. The focused GPU test passed. A fresh five-run end-to-end
rerun measured p512 at 6,202.8 tok/s and standalone tg128 at 219.70 tok/s.
Prefill remains below the supplied 6,369 tok/s reference and 7,642.8 tok/s
+20% target. Decode clears the +50% target relative to the 108.75 tok/s table
figure, but remains below the user's recalled 225 tok/s result.
