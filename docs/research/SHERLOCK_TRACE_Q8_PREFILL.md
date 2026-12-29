# Sherlock Trace: Llama Q8_0 Prefill on gfx1031

## Scope and baseline

- Hardware: AMD Radeon RX 6700 XT, gfx1031, 12 GiB reported VRAM, 40 CUs.
- Model: `D:\Llama-3.2-1B-Instruct-Q8_0.gguf` (1,321,083,008 bytes).
- Workload: 512 exact seed IDs (`1..512`), context 2048, chunk 512, one warm-up,
  one measured run, Q8 tiled dispatch enabled, trace enabled.
- Device preflight: no ROCm/llama-bench process, compute engine below 5%, CPU
  below 25%; dedicated VRAM was about 693 MiB before launch.
- Uninstrumented CLI result in the final no-device-LTO five-run series:
  4,576.7 tok/s prefill. Matched dispatch A/B on the same command measured
  3,018.4 tok/s with forced tiled32 and 2,878.0 tok/s with the legacy A8
  fallback. The D64 shared-KV attention route is correct in
  `rocminfer_test_attention_oracles` (all GQA/QSA/MLA cases pass).

The user-supplied llama.cpp target is 6,369 tok/s, so the requested +20% target
is 7,642.8 tok/s. The current prefill result is below target. Decode measured
224.12 tok/s over five pooled runs, above +50% of the supplied 108.75 tok/s
baseline (163.13 tok/s), but below +50% of the separate 206.24 tok/s fast
reference (309.36 tok/s).

## Instrumented run

```powershell
$env:ROCMINFER_RDNA2_TRACE = '0'
.\build-clean-ninja\rocminfer_run.exe 'D:\Llama-3.2-1B-Instruct-Q8_0.gguf' benchmark `
  --seed ((1..512) -join ',') --tokens 0 --context 2048 --chunk 512 `
  --warmup 1 --bench-runs 1 --trace "$env:TEMP\rocminfer-pp512-d64.jsonl"
```

The trace was captured before the final no-LTO rebuild and includes the warm-up
and measured generation. Its 646 kernel records, device span 228.22 ms, kernel
sum 217.677 ms, and positive inter-kernel gaps 10.542 ms therefore represent
two prompt passes. Instrumented throughput was 4,480 tok/s; tracing is
diagnostic, not the accepted performance number.

## Ranked findings

| Rank | Path | Calls across 2 passes | Device time | Share of kernel sum | Trace evidence |
|---:|---|---:|---:|---:|---|
| 1 | Q8_0 dense `linear.ggml` / `matmul_i8_tiled64_kernel` | 226 / 224 | 191.72 / 190.12 ms | 88.1% / 87.3% | Q8 route; primary grid 4x128, 512 threads, ~35.21 MiB estimated weight bytes per launch |
| 2 | GQA prefill | 32 | 19.22 ms | 8.8% | D64 shared-KV prefill specialization |
| 3 | SiLU multiply | 32 | 2.44 ms | 1.1% | `silu_mul_kernel` |
| 4 | Activation quantize-to-I8 | 128 | 1.55 ms | 0.7% | `quantize_x_i8_kernel` |
| 5 | Residual, norm, RoPE, KV store, gather | 228 combined | 2.74 ms | 1.3% | All individually under 1% |

Trace-wide traps reported modeled reads of 15.79 GB and writes of 3.26 GB over
both passes, 1.994 TFLOP useful work, 83.45 GB/s modeled aggregate bandwidth,
8.74 TFLOP/s average, five host synchronizations, zero allocations during the
trace, and 2.23 MB H2D / 8 bytes D2H. Byte and FLOP values are software trace
estimates, not hardware-counter measurements. The 10.54 ms positive gaps and
5 syncs are secondary to the Q8 kernels but should remain in the next trace.

## Dataflow and current dispatch

`seed token IDs → embedding gather → per-layer RMSNorm → activation quantize
to I8 → Q8_0 dense projections/FFN via 64-row × 128-token tiled kernel →
RoPE/KV store → D64 shared-KV GQA → residual/SiLU → output head`.

At M=512, the tiled64 dispatcher selects a 128-token tile and launches four
token tiles per dense projection. Each tile stages the same projection weights
for its own 128-token group; the trace's estimated weight traffic reflects
those repeated reads. This establishes the dispatch/dataflow fact, but does
not by itself prove that bandwidth is the limiting hardware resource. The
software-estimated 83.45 GB/s is only about 22% of the nominal 384 GB/s DRAM
rate; occupancy, instruction issue, cache behavior, LDS staging, and compiler
instruction selection still need hardware-counter/ISA evidence.

## Root cause status

- **Proven:** Dense Q8 matmuls dominate this shape (about 88% of traced kernel
  time); the D64 GQA path is correct and faster than the forced tile route in
  the matched A/B; prefill remains below the requested target.
- **Strong lead, not yet proven:** Repeated weight staging across four token
  tiles plus per-K-block LDS staging/barriers contributes materially to the
  matmul cost.
- **Unknown:** Actual CU occupancy, VGPR pressure, `v_dot4_i32_i8` issue rate,
  L0/L1/L2 hit rates, DRAM transactions, and whether launch-bound occupancy or
  instruction scheduling caps the Q8 kernel. Do not claim a hardware bottleneck
  until a profiler/ISA dump verifies it.

## Next experiments (one variable per run)

1. Capture raw per-kernel distributions and exact `(rows, K, M)` shapes for all
   113 dense calls per pass; correlate each call with layer/tensor identity.
2. Inspect gfx1031 ISA for `matmul_i8_tiled64_kernel` and verify dot4 lowering,
   vector global loads, register count, LDS bytes, and barriers. If ROCm's
   Windows profiler exposes counters, collect occupancy, cache, memory, and
   issue metrics on only this model/workload.
3. Interleave repeated A/B runs for M=32/64/128 tile choices and the current
   M=128 route; preserve exact outputs and report median plus spread. Do not
   infer a win from a single run.
4. Test a weight-stationary wider-M Q8 kernel only if measured occupancy/LDS
   headroom supports it; gate every shape against `test_q8_tiled` and end-to-end
   greedy token IDs before promoting dispatch.
5. Keep SSD/host streaming, residency envelope, and no-weight-dequant-to-RAM
   as separate validation gates. This 1.3 GB model fits the configured VRAM
   cache and does not validate large-model SSD streaming.

## Benchmark accounting correction and verification

`rocminfer_run --bench-runs N` previously summed elapsed time but overwrote the
single-request token counts on each iteration, understating pooled throughput.
`tools/run.cpp` now accumulates both token counts and elapsed times. The
reported five-run decode/prefill figures above use the corrected accounting.
The exact no-device-LTO CMake configuration was rebuilt; the generated HIP
commands carry `-fno-offload-lto`. All 25 registered CTests then passed
serially with a GPU-idle preflight before each. The focused attention oracle
verified D64 with max absolute error at or below `1.19e-7` in the affected case.

## Q8 prepack residency A/B (2026-12-29)

The optional Q8 prepack route was audited because it appeared to reserve and
materialize duplicate weight buffers even when its dispatch was disabled. The
default eager prepack and budget reservation are now gated by
`ROCMINFER_RDNA2_Q8_PREPACK=1`; unset/`0` means the standard tiled path and no
eager duplicate prepack.

Fresh preflight before both runs: no ROCMinfer/llama-bench/CTest process, no
compute engine above 5%, and CPU below 25%. Same model, 512 seed IDs, context
2048, chunk 512, 16 output tokens, one warm-up, one measured run:

| Q8 prepack | Prefill tok/s | Decode tok/s | Output-ID SHA-256 |
|---|---:|---:|---|
| off (default) | 4,561.8 | 167.67 | `6D070B996036E29DA228DEA3E4FF29E5D7AF590A6C8F9BB510D09251938F19F7` |
| on (opt-in) | 3,374.5 | 168.18 | `6D070B996036E29DA228DEA3E4FF29E5D7AF590A6C8F9BB510D09251938F19F7` |

This is a one-run diagnostic A/B, not a publishable performance series. The
identical ID hash proves output identity for this tested prompt/shape, not all
models or shapes. The measured prefill difference is consistent with the
previous trace allocation snapshots: prepack-on added 1,408,398,336 bytes
(about 1.31 GiB) of live allocation and was slower in that traced A/B as well.
The benefit of the change is preventing unnecessary default memory pressure;
the route remains available for future measured cases. `ops_q8_tiled` passed
after this change, followed by a serial rerun of all 25 registered CTests:
25/25 passed in 51.49 seconds, including the Q8, attention, grouped-MoE,
streaming/cache, and pure-ROCm targets. This verifies registered tests only; it
does not substitute for large-model SSD streaming or all-family runtime traces.

## Current-checkout fused Q8 gate/up wiring and recheck

An audit of the live source found that the HSACO Q8 fused gate/up kernels and
their earlier promotion notes existed, but no runtime callsite invoked them.
The dense Llama path now invokes the fused path for the measured Q8_0 shape
(`llama`, H=2048, FF=8192, T>=512) when both tensors are pinned and A8 is
available. `ROCMINFER_RDNA2_Q8_FUSED_GATE_UP=0` opts out; `=1` opts in for other
eligible Q8 A8-paired shapes. Failed/unavailable HSACO loading falls back to the
existing two-projection plus SiLU path. Decode dispatch is unchanged.

On the current Windows checkout, same model/IDs/context/chunk and five pooled
measurements per run, interleaved as off/on/off/on:

| Fused gate/up | Prefill tok/s | Output check |
|---|---:|---|
| off | 4,553.0 | tokens=0 |
| on (default shape policy) | 5,445.2 | tokens=0 |
| off | 4,559.8 | tokens=0 |
| on (default shape policy) | 5,446.5 | tokens=0 |

Means: 4,556.4 off and 5,445.9 on, a 19.5% gain within this current-build
ABBA screen. A separate one-token run produced greedy ID 220 with both paths.
The 512-prompt/128-generated-token comparison then produced all 128 IDs on both
paths with identical SHA-256
`A7F8B542341E8C046021CF148EF2AEFEBE94338FF93396D33D459C26BE4F53DE`.
The trace confirms 16 `q8_hsaco_gate_up_silu_64x64` calls and 80 remaining
`matmul_i8_tiled64_kernel` calls; the earlier unfused trace had 112 tiled
matmuls. This is a measured improvement over the current checkout's fallback,
not a matched llama.cpp win. The fused result is still below the supplied 6,369
tok/s reference and 7,642.8 tok/s +20% target. Older 5,742/6,205 results in
the status log are from earlier binaries and are not substituted for this
current paired comparison. The trace-enabled rate is instrumentation-shaped
and is not included in the throughput table.

The same rebuilt runner's standalone decode guard (one-token seed, context 512,
128 generated tokens, one warm-up, five pooled runs, graph capture enabled with
8-step groups) measured 224.39 tok/s. This is above 163.13 tok/s, the +50%
threshold against the supplied 108.75 tok/s reference, but below the separately
supplied 206.24 tok/s fast reference's +50% threshold (309.36). This is
ROCMinfer-only evidence, not a matched llama.cpp rerun.

## Current fused-tile sweep and fresh trace

Before the tile sweep, the process check found zero ROCMinfer/llama-bench/CTest
processes and zero sampled active GPU engines. The sweep used the exact 512 seed
IDs `1..512`, Q8_0 model above, context 2048, chunk 512, one warm-up, and five
pooled measurements per process. Dispatch was explicitly selected through the
existing fused-kernel environment controls:

| Fused gate/up tile | First five-run result | Second five-run result | Mean |
|---|---:|---:|---:|
| 64 rows × 64 tokens | 5,450.2 tok/s | 5,458.6 tok/s | 5,454.4 tok/s |
| 64 rows × 128 tokens | 5,225.2 tok/s | 5,226.0 tok/s | 5,225.6 tok/s |
| 128 rows × 64 tokens | 4,898.8 tok/s | 4,905.7 tok/s | 4,902.3 tok/s |

The already-implemented 64×64 schedule is the winner for this artifact and
shape. The other two schedules remain opt-in; neither should be promoted based
on their lower throughput here. These are ROCMinfer-only results, and the best
mean remains below the user-supplied 6,369 tok/s llama.cpp baseline and its
7,642.8 tok/s +20% target.

Each of the three schedules also generated 128 tokens from the same 512 seed
IDs. Their ID-line SHA-256 values were identical:
`667AF4B636AA3A0DF3157CBE58039313A48878EB22F3FA0294BA28FBB8A8B926`.
This is a greedy-output parity check for this one Llama artifact/shape, not a
replacement for the Q8 operator oracle or wider model-family validation.

A fresh trace with one warm-up plus one measured 512-token pass recorded 582
kernel events, no trace overflow, and a 207.43 ms device span across both passes.
Across those events, the largest reported kernel sums were:

| Kernel | Calls | Sum (ms) | Trace-estimated read volume |
|---|---:|---:|---:|
| `q8_hsaco_gate_up_silu_64x64` | 32 | 77.27 | 13.0 GiB |
| `matmul_i8_tiled64_kernel` | 160 | 91.19 | 3.45 GiB |
| `attention_gqa_prefill_kernel` | 32 | 19.32 | 8.16 GiB |

The byte counts are wrapper estimates, not hardware-counter measurements of
physical DRAM traffic. They point to fused gate/up and remaining tiled Q8 matrix
work as the next kernel targets; attention is a smaller but still material
share. The trace is diagnostic and includes warm-up, so its times are not the
accepted throughput measurement. Raw trace:
`artifacts/traces/sherlock-2026-12-29/llama-q8-current-tiles.jsonl`.

## Reproducible HSACO build-path verification

The runner loads `rocminfer_q8_gfx1031.hsaco` beside the executable, but the
previous CMake build did not regenerate or stage that code object from
`q8_hsaco_kernels.hip`. This made kernel edits vulnerable to testing a stale
HSACO and also compiled the same translation unit into the main ops library.
CMake now uses Clang's HIP `--offload-device-only` flow, extracts the gfx1031
ELF code object with `clang-offload-bundler`, stages it beside built programs,
and excludes the source from the main library. The code-object path does not
perform an LTO link. An incremental `rocminfer_run` build regenerated the
179,720-byte ELF HSACO and completed in 3.8 seconds. `llvm-readobj` identified
it as `elf64-amdgpu`; a fresh trace from the rebuilt runner recorded 32
`q8_hsaco_gate_up_silu_64x64` calls, proving the newly staged code object loaded
and executed.

After this build-path change, the same fixed-ID prefill command (IDs 1..512,
context 2048, chunk 512, one warm-up, five measured passes) was run in off/on/on/off
order:

| Fused gate/up | Run 1 | Run 2 | Mean |
|---|---:|---:|---:|
| off | 4,563.6 | 4,553.2 | 4,558.4 tok/s |
| on | 5,445.0 | 5,444.1 | 5,444.6 tok/s |

The current build retains a 19.4% gain over its fallback, but remains below the
6,369 tok/s llama.cpp reference and 7,642.8 tok/s +20% target. The rebuilt
fallback and fused path both generated 128 tokens from the same 512-token seed;
their ID-line hashes matched at
`667AF4B636AA3A0DF3157CBE58039313A48878EB22F3FA0294BA28FBB8A8B926`.
All 25 registered CTests passed serially after the first run exposed and then
fixed the pure-ROCm policy check (`--cuda-device-only` was replaced by the
HIP-neutral `--offload-device-only`).

The post-build trace is at
`artifacts/traces/sherlock-2026-12-29/llama-q8-rebuilt-hsaco.jsonl`.

## HSACO ISA/resource census (2026-12-29)

Disassembled the staged `rocminfer_q8_gfx1031.hsaco` with ROCm's
`llvm-objdump --mcpu=gfx1031`, selecting
`rocminfer_q8_gate_up_silu_64x64`. The code object contains the expected
`v_dot4c_i32_i8` instructions and no VGPR/SGPR spills. Its AMDGPU metadata
reports 58,368 bytes of static LDS and 205 VGPRs per thread. With a 64-KiB
per-CU LDS budget, static LDS alone limits this kernel to one resident CTA per
CU; a 256-thread CTA then exposes eight wave32 waves per CU before considering
register limits. This is a resource-derived ceiling, not a profiler-measured
occupancy result.

The tile stages 64×272 bytes for gate weights, the same for up weights, and
64×272 bytes of activation data (256 K values plus a 16-byte padded stride),
plus scale arrays. The next
kernel experiment should reduce that static LDS footprint while preserving
coalesced loads and reuse—e.g. a split/projection staging schedule that gets
below 32 KiB so two CTAs can be resident. Merely shrinking the token tile is
not assumed to win: the existing 64×128 variant is slower in the measured
full-model sweep. Any new schedule must pass the Q8 operator oracle and exact
greedy-ID comparison, then an interleaved full-model A/B. Hardware occupancy
and cache counters remain unavailable in this Windows run.

### Rejected half-K LDS tile (2026-12-29)

Tested a 128-K staging loop in the 64×64 fused kernel. It reduced static LDS
from 58,368 to 30,720 bytes and VGPRs from 205 to 189, making two-CTA
residency possible by the LDS budget alone. This did **not** improve the
end-to-end result: matched p512/context2048/chunk512 runs with one warm-up,
five measured passes, and 128 generated tokens returned 4,945.3 and 4,946.4
tok/s for the 128-K version versus 5,448.9 and 5,449.4 tok/s for the original
256-K version (about 9.2% slower). All generated IDs matched. The extra K-loop
and barrier cost outweighed the LDS residency reduction on this workload.

The 128-K kernel change was removed. Rebuilding regenerated an HSACO whose
SHA-256 exactly matches the saved original code object
`artifacts/traces/sherlock-2026-12-29/rocminfer_q8_64x64_k256_baseline.hsaco`
(`FCFAF4835EB58743CA23119A64634A9CAF706DA171644B3B4A7D33D0ABE9E16A`). The
two retained arm logs are `q8-k128-ab-new-0.log` and
`q8-k128-ab-old-1.log`; each runner invocation passed its own zero-process,
zero-compute-engine preflight. This experiment is rejected and is not part of
the current dispatch.
