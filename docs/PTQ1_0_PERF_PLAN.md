# ROCMinfer 27B PTQ1_0 - perf map, gaps, and fix plan

Source of truth for the 27B prefill/decode work. Every claim below has a
command/file reference.

## 1. Flowchart (current dispatch)

```
launch_matmul_type<Type>  (src/ops/ggml_ops.hip)
|
+- tokens <= 8 -----------------------------> ternary_matmul_small_m_f32 / decode range
+- IsBlock256 (K-quants, IQ*, TQ*, ...)
|   +- tokens 9..32 & !NO_TILE2 -------------> matmul_tile2
|   +- tokens 33.. & rows>=2048 -------------> matmul_tile8_128
|   +- block-256 & !NO_F16_DOT2 -------------> matmul_tile64x128_f16
|   +- else ---------------------------------> matmul_tile4s
+- IsBlock32 (Q4_0..Q8_0, MXFP4, IQ4_NL, ...)
|   +- small-M guard ------------------------> decode range
|   +- k%128==0 & !NO_F16_DOT2 --------------> matmul_tile64x128_f16
|   +- else ---------------------------------> matmul_tile4s
+- IsBlock64 | IsBlock128 (Q2_0, PQ2_0, PTQ1_0, IQ2_XXS_128, IQ2_XS_128)
|   +- tokens>=9 & x_row_ids==null & k%128==0 -> matmul_tile4s
|   |                                              (+ PTQ1_0 trit sidecar when it fits)
|   +- else ---------------------------------> decode range
+- dense F32/F16/BF16 ----------------------> tile64x128_f16 / rowblock / tile4s
```

Default path for the 27B (PTQ1_0, k=5120/6144/17408, tokens=512) is the **A8
tiled64 path**, not tile4s:

```
linear() in src/runtime/gguf_runtime_impl.h
+- dense_i8_candidate = tokens>8 && k%32==0 && kernel_policy.dense_a8_dot4
    +- matmul_i8_dense_f32
        +- matmul_i8_tiled_dense_f32
            +- matmul_i8_tiled64_kernel<PTQ1_0, 64|128>   (91% of prefill device time)
```

## 2. Measured baseline (clean, bit-exact IDs)

Command:
`rocminfer_run.exe D:\Ternary-Bonsai-2-27B-...gguf benchmark --seed 1..512 --tokens 32 --context 2048 --chunk 512 --warmup 1 --ids`

```
ids: 220 17 15 16 20 12 15 16 12 15 16 51 15 15 25 15 15 25 15 15 57 6 317 8 317 92 317 92 317 92 317 92
prefill 207.7 tok/s  decode 28.18 tok/s  (512 + 32 tokens)
```

Clean trace (`artifacts/tmp/t_fixed.jsonl`, traced run):
```
matmul_i8_tiled64_kernel    prefill n=400  read_GB=21.29  ms=2551.2  (98%)
matmul_tile64x128_f16_kernel prefill n=96  read_GB=0.19  ms=36.7
quantize_x_i8_kernel        prefill n=304  read_GB=4.93  ms=7.6
```
Per-shape PTQ1_0 prefill (512 tok): n=17408 k=5120 is 46.1% of PTQ1_0 time.
Achieved ~9.8 TFLOPS of the measured 40.09 TOPS sdot4 peak (~24%).

AI-COMPASS (`tools/analyze.py --arch rdna2 --cu-count 40`) on the same trace:
99.7% "Vector" (its RDNA2 kernel DB has no entry for our kernel names),
mem BW util 127% -> bandwidth-bound verdict, which is wrong for the tiled64
compute-bound kernel.

## 3. Gap map (what was missing / broken)

| # | Gap | Evidence | Fix |
|---|-----|----------|-----|
| G1 | `matmul_tile4s` had no `IsBlock64` branch (Q2_0) | tile4s `if constexpr` chain had Block32, Block256, PTQ1_0, Block128, F32, F16, else(BF16) | added `IsBlock64` branch using `decode_value_small<Type>` |
| G2 | `matmul_tile4s` PTQ1_0 fallback built `s_trit` with `__syncthreads()` inside a per-row loop (divergent when rows not multiple of 64, and repeated per row) | tile4s lines ~2757-2766 | build `s_trit` once before the k0 loop + one `__syncthreads()` |
| G3 | Sidecar cache keyed only by weight pointer; device buffers are reused for different content (tests and dense ring slots) -> stale sidecar | `launch_matmul_type` static map | key by `(w, rows, k)` + `reset_ptq1_sidecar_cache()` + `invalidate_ptq1_sidecar(w)` called when a dense ring slot is overwritten |
| G4 | Sidecar only wired into `tile4s`; default 27B path is A8 `matmul_i8_tiled64_kernel` which still decodes trits per value | trace: 91% time in tiled64 | wired sidecar into `stage_i8_tiled64_extra` (template `UseSidecar`, no VGPR cost when off); all-or-nothing model budget set by the loader in `WeightCache` |
| G5 | A8 type table in `docs/KERNEL_OPTIMIZATION_DEBATE.md` was stale ("not implemented" for Q2_K/Q3_K/IQ*/Q4_0/...) | all 35 `a8_tiled64_type_id` types staged + dispatched; 343 i8 oracle rows PASS | updated table in doc |
| G6 | PTQ1_0 A8 staging did per-value 3-way branch + div (`jv/16`, `jj/8`, `jj/2`) | lines ~7214-7245 | hoisted per-lane byte source and pow3 out of the 8-iteration loop (measurement: 182.2 -> 208.6 tok/s prefill, identical IDs) |
| G7 | Host `launch_matmul_tile4s` sized LDS/split-K for kBK=64 while the kernel used kBK=128 for block-128 formats -> shared-memory overflow, wrong IDs, 68-88 tok/s | host `stride`/`kBK` vs kernel `kBK` | host now uses `(IsBlock256 || IsBlock128) ? 128 : 64` (restored 182.2 tok/s and bit-exact IDs) |
| G8 | `rocminfer_perf_chase` crashed (`0x80000003`) on every GPU kernel: `attach()`/`cmd_sweep()` called `finalize_perf` with an empty times vector (`times[0]` OOB) | `tools/perf_chase.cpp:finalize_perf`, `build_registry` attach lambda, `cmd_sweep` | `finalize_perf` only updates timing when `times` non-empty; `attach` recomputes roofline fractions safely |
| G9 | `rocminfer_perf_chase` reported bogus ceilings: 24 GB/s, 387.8 INT8 TOPS, 0.19 FP16 TFLOPS, 0.10 FP32 TFLOPS; also computed `tops`/`tflops` before `median_ms` was set (division by zero -> inf) | `tools/perf_chase.cpp:compute_roofline`, `bench_*` order | formulas now use 40 CUs (HIP reports 20 WGPs), 64 lanes/CU, GDDR6 16 Gbps; `tops`/`tflops` computed after `finalize_perf`; roofline now prints 384 GB/s, 49.6 INT8 TOPS, 24.82 FP16, 12.41 FP32 |
| G10 | No unified harness per C:\llm-PERF-SKILL.md / HARNESS_SPEC.md (CLI, case IDs, report.json, verdicts/exit codes, paired CI, baseline store, coverage, modes) | see docs/HARNESS_GAP_MAP.md | mapped in docs/HARNESS_GAP_MAP.md; not implemented yet |

## 4. Done in this session (verified)

- G7, G1, G2, G3, G4, G5, G6, G8, G9.
- `rocminfer_test_matmul_oracles.exe` -> `matmul oracles PASS`
  (35 i8 types, 343 PASS, 0 FAIL; sidecar ON and OFF).
- `ctest --test-dir build --output-on-failure -j 1` -> 28/28 passed (52.01 s).
- 27B: prefill 207.7 tok/s, decode 28.18 tok/s, IDs bit-exact
  (was 182.2 before the staging hoist).
- `rocminfer_perf_chase.exe roofline` -> 384.0 GB/s, 49.6 INT8 TOPS,
  24.82 FP16 TFLOPS, 12.41 FP32 TFLOPS; `scan` completes.
- Measured ceilings: sdot4 40.09 TOPS, sdot8 81.63 TOPS, fma 12.03 TFLOPS,
  D2D copy 302.6 GB/s.

## 5. TODO / plan (remaining)

1. **Sidecar on larger models** (G4 follow-up): the full 27B sidecar is 6.72 GB and
   does not fit on the 12 GB card alongside 5.92 GB of pinned weights, so the
   loader disables it all-or-nothing (`[sidecar] model budget=0 ... disabled`).
   It is active on models whose sidecar fits (oracle exercises it on every run).
2. **Harness** per docs/HARNESS_GAP_MAP.md P0:
   - `rocminfer_harness` CLI (list/show/run/compare/report/baseline save/check)
   - case registry + case IDs + case.json
   - verdicts + exit codes 0..12, report.json/report.md/jtag.jsonl, schema 0.2
   - O0 float64 reference + per-quant tolerance table
   - paired interleaved compare with bootstrap CI + threshold 5%
   - calibration.json / env.json / machine_id
3. Add PTQ1_0 to `tests/ops/bench_matmul_dispatch.cpp` (type list currently
   F32/Q4_0/Q8_0/IQ4_NL/MXFP4/Q2_0/Q2_K/Q4_K/Q5_K/Q6_K/IQ2_XS).
4. Raise A8 tiled64 efficiency: 9.8 TFLOPS now; measured sdot4 ceiling 40.09 TOPS.
   The hot loop for PTQ1_0 is 155 instructions per g16 with 64 sdot4, 16 cvt,
   16 mul, 16 fma, 16 mov, 10 ds_read_b128 (sdot4 share ~41%).
