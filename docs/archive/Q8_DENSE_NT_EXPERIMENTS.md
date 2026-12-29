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
```

Use repeated interleaved runs and compare medians and p95, not the fastest
single result. Capture a trace for each variant and confirm its kernel name is
`matmul_dense_i8_kernel`, `matmul_dense_i8_nt8_kernel`, or
`matmul_dense_i8_nt16_kernel`, respectively. Prefill and decode throughput must
be reported separately.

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

## Acceptance criteria

- NT4 output and dispatch remain unchanged when the variable is absent.
- NT8 and NT16 match NT4 within the strict schedule-parity tolerance in the GPU
  test; the NT4 route also passes the CPU oracle checks.
- No output-padding sentinel is overwritten.
- The full Llama workload confirms the intended kernel names and shows a
  repeatable improvement over NT4 before either schedule is promoted.
- No quantisation, precision, API or default dispatch changes are made.
