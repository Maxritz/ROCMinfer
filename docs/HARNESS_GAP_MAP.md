# ROCMinfer Harness Gap Map
#
# Mapped against:
#   C:\llm-PERF-SKILL.md            (moksha-harness skill: hard rules, P0 list)
#   C:\Users\rr\Desktop\Moksha\docs\HARNESS_SPEC.md (= C:\FINAL_HARNESS_SPEC.md, Rev 0.3)
#
# Status legend: PRESENT / PARTIAL / MISSING / FIXED (this session).

## 1. Flow chart

### 1.1 ROCMinfer runtime pipeline mapped to the harness stages A-E

```
              +----------------------------------------------------------------------------------+
 Stage A      | A. LOAD / PLAN / BIND                                                          |
 (load/plan)  |   src/artifact/gguf.cpp + mapped_file.cpp   GGUF parse / mmap                   |
              |   src/families/registry.cpp                 family select                       |
              |     qwen35 24L/h2048/2B -> src/runtime/engine.cpp (registered dense path)      |
              |     every other model    -> src/runtime/gguf_runtime_impl.h (GenericRuntime)   |
              |   WeightCache (gguf_runtime_impl.h): pinned VRAM / dense ring / expert tiers  |
              +----------------------------------------+-----------------------------------------+
                                                       |
              +----------------------------------------v-----------------------------------------+
 Stage B      | B. QUANT / PACK / DEQUANT                                                      |
 (quant)      |   src/ops/ggml_quant.cuh     device block decoders (38+ stored types)           |
              |   src/ops/ggml_host.h        dequant_block_host (host, 29 stored types)        |
              |   tests: ops_types, ops_quant_coverage, ops_host_dequant                         |
              +----------------------------------------+-----------------------------------------+
                                                       |
              +----------------------------------------v-----------------------------------------+
 Stage C      | C. COMPUTE KERNELS                                                             |
 (compute)    |   registered qwen35-2b: src/ops/linear_a16fast.hip (PTQ1_0 Walk+LUT dot2)     |
              |                           src/ops/linear_a8.hip, linear_ptq.hip,             |
              |                           producer_fused.hip, qwen35_ops.hip                  |
              |   generic runtime:      src/ops/ggml_ops.hip                                   |
              |       matmul_i8_tiled64_kernel (A8 prefill, 35 types)  <-- 91% of 27B prefill  |
              |       matmul_tile4s_kernel     (A16 prefill, block64/128, K-tails)           |
              |       matmul_tile64x128_f16 / tile2 / tile8_128 / tile32x128                    |
              |       matmul_decode / ternary_matmul_small_m_f32 (decode)                       |
              |     src/ops/attention_gqa.hip, moe_grouped.hip, ternary_gemv.hip, ...          |
              +----------------------------------------+-----------------------------------------+
                                                       |
              +----------------------------------------v-----------------------------------------+
 Stage D      | D. RUNTIME / ENGINE                                                           |
 (runtime)    |   src/runtime/engine.cpp::forward_chunk        qwen35-2b dense path              |
              |   src/runtime/gguf_runtime_impl.h::linear()    generic path                      |
              |   src/runtime/kernel_policy.h                  route policy                     |
              +----------------------------------------+-----------------------------------------+
                                                       |
              +----------------------------------------v-----------------------------------------+
 Stage E      | E. END-TO-END MODEL                                                            |
 (e2e)        |   rocminfer_run <model.gguf> benchmark --seed ... --tokens ... --context ...    |
              |                 --chunk ... --warmup ... --ids [--trace trace.jsonl]             |
              +----------------------------------------------------------------------------------+
```

### 1.2 Harness capability map (spec CLI vs what existed before this session)

```
before this session: rocminfer_harness (MISSING - no `harness` binary existed; now in tools/harness.cpp)
  |
  |-- list / show                  MISSING (no case registry, no case IDs, no case.json)
  |-- run --case --impl            PARTIAL via separate binaries:
  |                                     rocminfer_test_* (28 ctest targets)
  |                                     rocminfer_bench_kernel         (10 kernels)
  |                                     rocminfer_perf_chase           (roofline/scan/sweep/ab/kernel)
  |                                     rocminfer_perf_ab               (model env A/B)
  |                                     rocminfer_bench_matmul_dispatch (11 types x shapes x routes)
  |                                     rocminfer_run --trace           (model prefill/decode + JSONL trace)
  |-- compare (paired A/B + CI)    PARTIAL: perf_ab does sequential baseline block then optimized block,
  |                                     median only, no pairing/CI/noise floor
  |-- report                        MISSING: no report.json / report.md / jtag.jsonl / baseline.json
  |-- baseline save / check        MISSING: no baseline store, no regression gate
  |
  |-- verify (must gate any perf  PARTIAL: tests self-report PASS/FAIL (exit 0/1); no harness-owned verdict,
  |     verdict)                       no verdict taxonomy, no exit codes 0..12
  |-- reference oracle (O0)       PARTIAL: test_matmul_oracles.cpp decodes CPU-side, but accumulates the
  |                                     A16 route in float (`std::vector<float> ref`), double for i8 ref
  |-- tolerance table              MISSING: one tolerance `1e-5 + 1e-5 * peak` for all types
  |-- calibration / ceilings       PARTIAL: rocminfer_perf_chase roofline (was broken; FIXED this session)
  |                                     no calibration.json, no env.json/machine_id, no persisted ceilings
  |-- coverage metric              MISSING
  |-- modes quick/full/nightly/ci  MISSING
  |-- first-divergence (R15)      MISSING
  |-- replay capsules (R16)        MISSING
  |-- adapter ABI / sandbox       MISSING
  |-- fault injection (R22)        MISSING (artifact_gguf only)
```

### 1.3 Where the 27B prefill time actually goes (clean trace)

```
rocminfer_run 27B benchmark --seed 1..512 --tokens 32 --context 2048 --chunk 512 --warmup 1
  prefill 208.6 tok/s   decode 28.28 tok/s   (512 + 32 tokens)
  ids: 220 17 15 16 20 12 15 16 12 15 16 51 15 15 25 15 15 25 15 15 57 6 317 8 317 92 317 92 317 92 317 92

trace (artifacts/tmp/t_fixed.jsonl, traced run 169.6 tok/s):
  matmul_i8_tiled64_kernel   prefill  n=400  read=21.29 GB  2551.2 ms  (98% of device time)
    - per shape: n=17408 k=5120  128 launches 1179.5 ms (46.1%)
                  n= 5120 k=17408  64 launches  584.1 ms (22.9%)
                  n=10240 k=5120   48 launches  282.6 ms (11.1%)
                  n= 5120 k= 6144  64 launches  212.2 ms ( 8.3%)
    - achieved ~9.8 TFLOPS = ~25% of measured sdot4 peak (40.09 TOPS)
  matmul_tile64x128_f16_kernel prefill n=96  36.7 ms  (BF16 dense projections)
  quantize_x_i8_kernel         prefill n=304  7.6 ms
  matmul_decode_kernel         decode  n=96   1.1 ms
```

Hardware ceilings measured on this RX 6700 XT (gfx1031) with a dedicated
HIP microbenchmark (32 independent chains, best of 5):
```
device=AMD Radeon RX 6700 XT arch=gfx1031 mp=20 clock=2424 MHz
sdot4<32>: 40.09 TOPS     (theoretical 49.64)
sdot8<32>: 81.63 TOPS     (theoretical 99.28)
fma<32>:   12.03 TFLOPS   (theoretical 12.41)
D2D 256MiB copy: 302.6 GB/s read+write (peak DRAM 384 GB/s)
```

## 2. Gap table (skill hard rules / P0 / spec clauses)

| # | Spec requirement (source) | Current ROCMinfer state | Evidence | Status | Priority |
|---|------------------------------|---------------------------|----------|--------|----------|
| 1 | Unified harness CLI: `list/show/run/compare/pipeline/report/baseline save/check` (HARNESS_SPEC "CLI (normative)") | `rocminfer_harness` implemented (all 8 commands; `selftest`, `coverage` added) | `tools/harness.cpp`, CMake target `rocminfer_harness`; `harness --help`; see section 5 | IMPLEMENTED | P0 |
| 2 | Canonical case IDs `<stage>.<component>.<quant_or_model>.<shape>.<cache>.<tN>` + `case.json` (R2, R7) | Case registry: 29 stored quants x 3 shapes (m64n32k256, m256n128k256, m1024n1k256), impls a16 (+a8 where supported) = 87 cases; `case.json` written per run | `harness list` = 88 lines (header + 87 cases); `harness show --case C.matmul.ptq1_0.m64n32k256.warm.t1` -> schema_version 0.2 | IMPLEMENTED | P0 |
| 3 | Verdict taxonomy + exit codes 0..12 with precedence (R3) | Harness owns the verdict: PASS/IMPROVEMENT_CONFIRMED/INCONCLUSIVE_NOISE=0, FAIL=1, PERF_REGRESSION=2, UNSUPPORTED=5, STALE_BASELINE=12, ... | `run --impl a16` exit 0; `run --case C.matmul.f32... --impl a8` -> UNSUPPORTED exit 5; `baseline check` -> exit 2 / exit 12 meshed | IMPLEMENTED | P0 |
| 4 | `report.json`, `report.md`, `jtag.jsonl`, `baseline.json`, artifact layout, `schema_version 0.2` (R28/R30) | Artifact dirs contain case.json, jtag.jsonl, report.json, report.md, stdout.log, stderr.log; baselines in `harness_baselines/<name>.json` | `artifacts/harness_runs/ptq1_0_a16/`, `compare_ptq1_0/`, `harness_baselines/dev_ref_a8.json` | IMPLEMENTED | P0 |
| 5 | Harness owns the verdict; verify mode vs benchmark mode; perf invalid unless verify passes (skill hard rules 1-3) | Harness verifies against O0 before timing and refuses perf on verify failure; legacy tests still self-report | `tools/harness.cpp` `verify_matmul` / `benchmark_matmul`; `artifacts/harness_runs/*/report.json` `verify.pass=true` | PARTIAL (legacy tests unchanged) | P0 |
| 6 | O0 independent float64 oracle for quant kernels (skill hard rule 4, P0) | FIXED: `test_matmul_oracles.cpp` A16 and Q4_K_NATIVE references accumulate in `double`; i8 reference is `double`; harness O0 uses `dequant_block_host` + double accumulation | `tests/ops/test_matmul_oracles.cpp` (`std::vector<double> ref`); `rocminfer_test_matmul_oracles.exe` -> `matmul oracles PASS`; harness `verify.reference=cpu_host_dequant_f64` | FIXED | P0 |
| 7 | Paired interleaved A/B compare (A,B,A,B) with bootstrap CI and 5% threshold (R8, R21) | `harness compare`: interleaved pairs, auto-batched 50 ms samples, 2000-iteration bootstrap 95% CI, baseline-vs-baseline noise floor, default threshold 5% | `compare --case C.matmul.ptq1_0.m256n128k256.warm.t1 --baseline a16 --candidate a8` -> IMPROVEMENT_CONFIRMED, improvement 46.71%, CI [46.56, 47.44], noise_floor 0.89%; a16 vs a16 -> INCONCLUSIVE_NOISE, CI [-1.39, 1.19], noise_floor 1.29% | IMPLEMENTED | P0 |
| 8 | Calibration/ceilings recorded per machine, never from device names (R11) | FIXED: `harness_runs/calibration.json` persisted from measured HIP kernels, `harness_runs/env.json` with `machine_id=m-891262f4a3b4d02d`; measured sdot4 39.51 TOPS, sdot8 81.11 TOPS, fma 11.88 TFLOPS, D2D 276.86 GB/s | `harness_runs/calibration.json`, `harness_runs/env.json`; `perf_chase roofline` fixed formulas | IMPLEMENTED | P0 |
| 9 | Per-quant tolerance table (skill P0) | Every stored type has an explicit `QuantSpec` entry (`atol=1e-5, rtol=1e-5`, ~50x margin over measured <2e-7 max_abs/peak) | `tools/harness.cpp` `quant_specs()`; emitted in `show` / `case.json` / `report.json` | IMPLEMENTED | P1 |
| 10 | Coverage metric and matrix (quants x shapes x threads x cache) (R23) | `harness coverage [--in <dir>] [--out file]` reports registry cells (29 quants x 3 shapes x 1 thread x warm = 87 cases, 150 impl cells) and executed coverage from report.json files | `coverage` -> registry_cases=87 registry_impl_cells=150; `coverage --in artifacts/harness_runs` -> observed_impl_cells=5 covered_cases=3 (3.33%) | IMPLEMENTED | P1 |
| 11 | Execution modes `quick/full/nightly/ci` + wall budgets (R8) | `--mode` accepted by `list` (quick filters to ptq1_0/q4_k/q8_0/f32), `run` and `compare` (quick/ci/full/nightly adjust warmup/runs) | `list --impl a8 --mode quick`; `tools/harness.cpp` `cmd_list` / `cmd_run` / `cmd_compare` | IMPLEMENTED | P1 |
| 12 | Environment capture, `machine_id`, models manifest with sha256 (R9) | Trace metadata has GPU/HIP/toolchain; no machine_id, no model hash manifest | `engine.cpp` `trace.metadata(...)` | PARTIAL | P1 |
| 13 | JTAG/probe records with R13 event fields (event_id, parent_event_id, dependency_ids, queue_id, stream_id, thread_id, device_id, clock_domain, enqueue_ts, exec_start, exec_end, completion_ts, run_index) | IMPLEMENTED in harness `write_jtag`/`fill_jtag_r13`: every JTAG record carries all 13 R13 event fields plus attribution fields (`exclusive_ns`, `inclusive_ns`, `overlap_ns`, `queue_wait_ns`, `idle_gap_ns`, `scheduling_gap_ns`, `sync_delay_ns`, `unattributed_ns`, `critical_path`, `attribution{elapsed_ns,exclusive_ns,gaps_ns,unattributed_ns,within_2pct,status}`); `run` and `compare` supply real host-monotonic envelopes and total device exclusive time from HIP event samples; `pipeline` emits `J-PIPELINE`; `divergence` emits `J-DIVERGENCE` | `selftest` -> `jtag R13 selftest: PASS (13 event fields, attribution OK, ATTRIBUTION_ERROR)`; `artifacts/harness_runs/jtag_r13_run/jtag.jsonl` | IMPLEMENTED | P2 |
| 14 | First-divergence detection (R15) | IMPLEMENTED: `rocminfer_harness divergence` captures decode checkpoints in layer order (`rmsnorm`, `q`, `k`, `v`, `rope_q`, `rope_k`, `kv_store_k`, `kv_store_v`, `attention`, `o_proj`, `ffn_norm`, `ffn`, `logits`, plus `gdn_qkv`/`gdn` for hybrid layers), compares with `atol + rtol*peak`, marks post-failure checkpoints `DOWNSTREAM_INVALID`, reports `(tensor, index)`, saves inputs/replay command | `divergence --model E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf --baseline a16 --candidate a8 --prompt-tokens 16 --gen-tokens 4 --decode-only` -> FAIL exit 1, first step=1 pos=16 checkpoint=gdn_qkv layer=0 index=0 diff=0.004926 tol=0.000227; a16 vs a16 -> PASS exit 0, 732 checkpoints, max_diff=0; 27B a16 vs a16 -> PASS exit 0, 964 checkpoints, max_diff=0 | IMPLEMENTED | P1 |
| 15 | Fault injection and mutation testing (R22) | IMPLEMENTED in harness: `mutate` runs all 7 mandatory mutants (wrong_accumulator, incorrect_stride, swapped_dimensions, off_by_one_tail, dropped_bias, wrong_dtype_cast, skipped_cleanup) against the O0 verifier and reports kill rate; `fault list`/`fault run` injects 7 runnable harness-level faults (corrupt/truncated capsule weights, missing activations, invalid manifest, unknown case, tensor size mismatch, corrupt GGUF header) plus lists 10 external/driver-level R22 scenarios that require hooks not present in-process. Exercised `artifact_gguf` tests separately | `mutate` -> 7/7 killed, kill_rate_pct=100, exit 0 for a16, a8 and decode shape; `fault run` -> passed=7 failed=0 skipped=10 verdict=PASS exit=0 | PARTIAL (in-process fault set implemented; driver/adapter/expert/KV faults require external hooks) | P2 |
| 16 | Adapter ABI / manifests / sandbox (R25/R26) | IMPLEMENTED in harness: `adapter list`, `adapter validate <name>`, `adapter conformance <name>`, `adapter run --name <name> --case <id>`; manifests in `adapters/<name>/adapter.json` with schema/name-collision/harness-version/supports validation; external protocol `--case case.json --input <dir> --output <dir>`; adapter writes `outputs/output.f32`, `jtag.jsonl`, `result.json`; conformance requires supported trivial cases PASS twice (determinism) and undeclared cases UNSUPPORTED, writes conformance marker; run checks cleanup `freed_bytes == allocated_bytes`, error_code mapping (UNSUPPORTED/BUILD_FAIL/LOAD_FAIL/CRASH/OOM/TIMEOUT), write confinement and hash of inputs; sandbox enforces env allowlist, cwd=case work dir, stdout/stderr capture, timeout + Windows Job Object kill-on-close/memory/CPU limits, reports `enforcement: partial` (network block and kernel ACL read-only not enforced) and `release_gate_eligible:false`; `--release-gate` returns UNVERIFIED_COVERAGE when partial | `adapter conformance reference_host` -> PASS exit 0; `adapter run --name reference_host` -> PASS exit 0, secret env hidden; bad_mismatch/leak/crash/escape -> FAIL exit 1; bad_timeout -> TIMEOUT exit 6; bad_unsupported -> UNSUPPORTED exit 5; `--release-gate` -> UNVERIFIED_COVERAGE exit 11; invalid manifest -> INVALID exit 1; duplicate name -> collision error exit 4 | IMPLEMENTED (sandbox partial; network blocking and hard read-only ACL not enforced) | P2 |
| 17 | Replay capsules (R16) | IMPLEMENTED for stage-C matmul AND Stage-E model cases: Stage-C `capture --case ... --impl ...` writes inputs/weights.bin, inputs/activations.f32, a8_* buffers, reference/candidate outputs and descriptors; Stage-E `capture --model <path> [--impl ...] [--reference-impl ...] [--prompt-tokens N] [--gen-tokens N]` writes model_sha256, prompt token IDs, reference/candidate output token IDs and public-domain logits (`logits.f32` + `logits.json`), KV/RNG state descriptor, execution graph, tensor descriptors, resolved config, reproduce scripts; `replay --capsule <dir> [--impl ...] [--reference stored|oracle] [--exact] [--model <path>]` verifies manifest hashes/model_sha256 and reproduces the original verdict (token_equal default; exact requires bit-identical logits when captured, else token IDs) | Stage-C: capture a8 -> PASS; replay a8 -> PASS bit_exact=1; replay a8 --exact -> PASS; replay a16 -> FAIL; FAIL capsule reproduces; corrupted weights -> hash mismatch exit 4. Stage-E 2B: capture a16 -> PASS, logits_compared=4, logits_bit_exact=1; replay stored/oracle/exact -> PASS bit_exact=1; replay a8 stored -> PASS tokens_match=1 bit_exact=0 max_diff=0.154596; replay a8 --exact -> FAIL; model_sha256 mismatch -> ENVIRONMENT_MISMATCH exit 10; missing model -> LOAD_FAIL exit 4. Stage-E 27B: capture a16 -> PASS logits_compared=2 logits_bit_exact=1; replay stored -> PASS bit_exact=1 | IMPLEMENTED | P2 |
| 18 | Baseline store + regression gate (R21/R27) | `baseline save` writes `harness_baselines/<name>.json`; `baseline check` gates on case_id, machine_id, verify pass, threshold | `baseline save --in artifacts/harness_runs/ptq1_0_a16 --name dev_ref_a16`; `baseline check` -> INCONCLUSIVE_NOISE exit 0; threshold -20 -> PERF_REGRESSION exit 2; different case -> STALE_BASELINE exit 12; missing -> exit 12 | IMPLEMENTED | P1 |
| 19 | Reference benchmark tooling works | `rocminfer_perf_chase` crashed (`0x80000003`) on every GPU kernel and computed `tops`/`tflops` before `median_ms` was set, and roofline formulas were wrong | FIXED this session (`tools/perf_chase.cpp`): `finalize_perf` guards empty times, `tops`/`tflops` computed after median, roofline = 384.0 GB/s, 49.6 INT8 TOPS, 24.82 FP16 TFLOPS, 12.41 FP32 TFLOPS; `scan` completes | FIXED | - |
| 20 | A8 tiled64 type coverage | The docs table said Q2_K/Q3_K, IQ*, Q4_0.., MXFP4, TQ*, etc. "not implemented". In fact all 35 types in `a8_tiled64_type_id` are staged + dispatched + oracle PASS | FIXED doc (`docs/KERNEL_OPTIMIZATION_DEBATE.md`) | FIXED | - |

## 3. A8 tiled64 support - direct answer to "are all implemented?"

Yes: every row in the old table is implemented in `matmul_i8_tiled64_kernel`
(`src/ops/ggml_ops.hip`), either inline (Q4_K/Q5_K/Q6_K/Q8_0) or through
`stage_i8_tiled64_extra` (all other 31 types). `a8_tiled64_type_id()` lists 35
types; dispatch covers all 35; oracle `rocminfer_test_matmul_oracles.exe`:
35 i8 types, 343 PASS, 0 FAIL (UNSUPPORTED rows are shapes outside the route:
k not multiple of 256, or tokens <= 8 for types that are tiled-only).


## 4. TODO / plan (ordered, with acceptance criteria)

### P0 - make the harness real
1. **`rocminfer_harness` binary** implementing the normative CLI:
   - `list [--stage A-E] [--component name] [--impl name]`
   - `show --case <id>`
   - `run --case <id> --impl <name> [--runs N --warmup N --out dir]`
   - `compare --case <id> --baseline <impl> --candidate <impl>`
   - `report --in <run_dir|report.json> [--md file]`
   - `baseline save --in <run_dir> --name <name>`
   - `baseline check --in <run_dir> --against <name> [--threshold-pct N]`
   - Acceptance: emits `case.json`, `jtag.jsonl`, `report.json`, `report.md`,
     `stdout.log`, `stderr.log`; exit codes 0..12 per spec; every JSON has
     `schema_version: "0.2"`.
2. **Case registry** for at least: `C.matmul.<type>...` (all stored types via
   `matmul_f32` / `matmul_i8_dense_f32`), `C.attention...`, `E.model.bonsai27b...`
   and `E.model.bonsai2b...` (via engine). Acceptance: `harness list` shows
   stage/component/quant/shape; `run` verifies against O0 and benchmarks.
3. **O0 float64 reference** for the matmul oracle (replace float accumulation in
   `tests/ops/test_matmul_oracles.cpp` reference and reuse in the harness) plus
   a **per-quant tolerance table**.
4. **Paired interleaved compare** (A,B,A,B) with bootstrap 95% CI of the delta,
   noise floor, and `--threshold-pct 5` -> `IMPROVEMENT_CONFIRMED` /
   `PERF_REGRESSION` / `INCONCLUSIVE_NOISE`.
5. **`calibration.json`** persisted from measurements (sdot4 40.09 TOPS,
   sdot8 81.63 TOPS, fma 12.03 TFLOPS, D2D 302.6 GB/s, peak DRAM 384 GB/s,
   peak INT8 49.64 TOPS) and `env.json` + `machine_id`.
6. **Fix `rocminfer_perf_chase`** (done this session; add a `--mode` gate later)
   and add PTQ1_0/PQ2_0/NVFP4 to `tests/ops/bench_matmul_dispatch.cpp`.

### P1 - coverage and reporting
7. Coverage metric over (quant x shape x threads x cache) from
   `rocminfer_test_*` outputs; `--mode quick/full/nightly/ci`.
8. Baseline store under `harness_baselines/` + regression gate in CI script.
9. Environment capture (OS build, CPU, GPU, HIP version, git commit, FP flags)
   with `machine_id` from stable fields only.
10. First-divergence checkpoint diff for decode. DONE: `rocminfer_harness divergence`
    (see section 5.2).

### P2 - long tail
11. Replay capsules DONE for Stage-C matmul and Stage-E model runs
    (`capture`/`replay`, see sections 5.3 and 5.6). Full R13 JTAG event fields
    DONE (see section 5.3).
12. Fault injection and mutation testing DONE for the in-process scenarios
    (`mutate`, `fault list`, `fault run`; see section 5.4). Adapter ABI,
    manifest validation, conformance and sandbox DONE (`adapter ...`; see
    section 5.5), with sandbox enforcement recorded as `partial` because
    network blocking and kernel-level read-only ACL are not available in-process.
    Remaining: the external/driver-level R22 hooks listed in `fault list`.

## 5. Evidence for this session's fixes

```
cmake --build build --target rocminfer_test_matmul_oracles rocminfer_run -j 9   -> success
ctest --test-dir build --output-on-failure -j 1                                -> 28/28 passed (52.01 s)
rocminfer_test_matmul_oracles.exe                                             -> matmul oracles PASS
  35 i8 types, 343 PASS, 0 FAIL (sidecar ON and OFF)
rocminfer_run.exe D:\Ternary-Bonsai-2-27B-...gguf benchmark --seed 1..512 --tokens 32 \
   --context 2048 --chunk 512 --warmup 1 --ids
   -> prefill 207.7 tok/s  decode 28.18 tok/s
      ids: 220 17 15 16 20 12 15 16 12 15 16 51 15 15 25 15 15 25 15 15 57 6 317 8 317 92 317 92 317 92 317 92
rocminfer_perf_chase.exe roofline
   -> 40 CUs (20 WGP reported), 384.0 GB/s, INT8 49.6 TOPS, FP16 24.82 TFLOPS, FP32 12.41 TFLOPS
rocminfer_perf_chase.exe scan      -> completes (no crash)
microbench: sdot4 40.09 TOPS, sdot8 81.63 TOPS, fma 12.03 TFLOPS, D2D 302.6 GB/s
```

### 5.1 `rocminfer_harness` evidence (all commands exercised)

```
cmake --build build --target rocminfer_harness -j 9        -> success
build\rocminfer_harness.exe selftest
   -> sha256 selftest: PASS (ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb...
build\rocminfer_harness.exe list                          -> header + 87 cases (88 lines)
build\rocminfer_harness.exe list --impl a8 --mode quick  -> filtered rows
build\rocminfer_harness.exe show --case C.matmul.ptq1_0.m64n32k256.warm.t1
   -> JSON schema_version 0.2, supported_impls [a16, a8], tolerance abs_rel 1e-5/1e-5
build\rocminfer_harness.exe run --case C.matmul.ptq1_0.m64n32k256.warm.t1 --impl a16 \
      --runs 5 --warmup 1 --out artifacts/harness_runs/ptq1_0_a16
   -> verdict=PASS exit=0  max_diff=0.000012 tolerance=0.000296 reference=cpu_host_dequant_f64
build\rocminfer_harness.exe run --case C.matmul.ptq1_0.m64n32k256.warm.t1 --impl a8 \
      --runs 5 --warmup 1 --out artifacts/harness_runs/ptq1_0_a8
   -> verdict=PASS exit=0  max_diff=0.000001 tolerance=0.000094 reference=cpu_host_dequant_f64
build\rocminfer_harness.exe run --case C.matmul.f32.m64n32k256.warm.t1 --impl a8 \
      --out artifacts/harness_runs/unsupported
   -> verdict=UNSUPPORTED exit=5
build\rocminfer_harness.exe compare --case C.matmul.ptq1_0.m256n128k256.warm.t1 \
      --baseline a16 --candidate a8 --runs 8 --warmup 2 --out artifacts/harness_runs/compare_ptq1_0
   -> verdict=IMPROVEMENT_CONFIRMED exit=0
      base_median_ns=19039.63 cand_median_ns=10144.36 improvement_pct=46.710064
      ci95=[46.562905,47.440096] noise_floor_pct=0.888276 threshold_pct=5.000000
build\rocminfer_harness.exe compare --case C.matmul.ptq1_0.m256n128k256.warm.t1 \
      --baseline a16 --candidate a16 --runs 8 --warmup 2 --out artifacts/harness_runs/compare_noise
   -> verdict=INCONCLUSIVE_NOISE exit=0
      base_median_ns=19125.94 cand_median_ns=19171.38 improvement_pct=0.118447
      ci95=[-1.390166,1.186023] noise_floor_pct=1.290915 threshold_pct=5.000000
build\rocminfer_harness.exe report --in artifacts/harness_runs/compare_ptq1_0 \
      --md artifacts/harness_runs/compare_ptq1_0/report_regen.md   -> wrote ... exit=0
build\rocminfer_harness.exe baseline save --in artifacts/harness_runs/ptq1_0_a16 --name dev_ref_a16
   -> saved baseline dev_ref_a16 -> harness_baselines/dev_ref_a16.json exit=0
build\rocminfer_harness.exe baseline save --in artifacts/harness_runs/ptq1_0_a8 --name dev_ref_a8
   -> saved baseline dev_ref_a8 -> harness_baselines/dev_ref_a8.json exit=0
build\rocminfer_harness.exe baseline check --in artifacts/harness_runs/ptq1_0_a16 --against dev_ref_a16
   -> verdict=INCONCLUSIVE_NOISE exit=0  slowdown_pct=0.000000 within threshold 5%
build\rocminfer_harness.exe baseline check --in artifacts/harness_runs/ptq1_0_a16 --against dev_ref_a8 \
      --threshold-pct -20
   -> verdict=PERF_REGRESSION exit=2
build\rocminfer_harness.exe baseline check --in artifacts/harness_runs/compare_ptq1_0 --against dev_ref_a8
   -> verdict=STALE_BASELINE exit=12 (case_id changed)
build\rocminfer_harness.exe baseline check --in artifacts/harness_runs/ptq1_0_a16 --against nope
   -> error: baseline not found; exit=12
build\rocminfer_harness.exe pipeline --model E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf \
      --swap C.matmul=a16 --baseline default --prompt-tokens 16 --gen-tokens 2 \
      --out artifacts/harness_runs/pipeline_2b
   -> verdict=PASS exit=0  baseline_prefill_tps=634.67 candidate_prefill_tps=868.97
      baseline_decode_tps=212.92 candidate_decode_tps=224.66 tokens_match=1
build\rocminfer_harness.exe coverage --in artifacts/harness_runs --out artifacts/harness_runs/coverage.json
   -> registry_cases=87 registry_impl_cells=150 observed_impl_cells=5 covered_cases=3
      covered_pct=3.333333 exit=0
build\rocminfer_harness.exe coverage (no --in)
   -> registry_cases=87 registry_impl_cells=150 observed_impl_cells=0 exit=0
```

Note: `compare` auto-batches each timed sample to >= 50 ms (`auto_batch_reps`), which
dropped the baseline-vs-baseline noise floor from 64-363% (single-launch timing) to
0.89-1.29%. Two concurrent harness processes compete for the GPU and inflate the floor,
so comparisons must run sequentially.

### 5.2 First-divergence evidence (R15)

Engine hook: `EngineOptions::on_checkpoint` (`include/engine/engine.h`) plus
`CheckpointSample`. Captured by the registered qwen35 dense path
(`src/runtime/engine.cpp::forward_chunk`) and the generic qwen35d path
(`src/runtime/gguf_runtime_impl.h::qwen35d_forward_chunk` / `qwen35d_logits_rows`).
Checkpoint capture disables HIP graph capture automatically
(`graph_capture_disabled_by_env()` returns true when `on_checkpoint` is set).
For prefill chunks only the last row is captured (the row whose logits predict the
first generated token); decode forwards (`T == 1`) capture the single row.
`--decode-only` restricts comparison to positions `>= prompt_tokens`.

```
cmake --build build --target rocminfer_harness -j 9        -> success

build\rocminfer_harness.exe divergence \
    --model "E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf" --baseline a16 --candidate a16 \
    --prompt-tokens 16 --gen-tokens 4 --out artifacts/harness_runs/div_2b_same
   -> [harness] divergence model=Ternary-Bonsai-2-2B-PTQ1_0.gguf baseline=a16 candidate=a16
      verdict=PASS exit=0
      divergence: checkpoints_compared=732 tokens_match=1 first=none max_diff=0.000000
      exit=0

build\rocminfer_harness.exe divergence \
    --model "E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf" --baseline a16 --candidate a8 \
    --prompt-tokens 16 --gen-tokens 4 --out artifacts/harness_runs/div_2b_a8
   -> [harness] divergence model=Ternary-Bonsai-2-2B-PTQ1_0.gguf baseline=a16 candidate=a8
      verdict=FAIL exit=1
      divergence: checkpoints_compared=732 first step=0 position=15 checkpoint=gdn_qkv layer=0
      index=0 baseline=0.603710 candidate=0.602386 abs_diff=0.001325 tolerance=0.000221
      downstream=DOWNSTREAM_INVALID
      replay: rocminfer_harness divergence --model "E:/Ternary-Bonsai-2-2B-PTQ1_0.gguf"
      --baseline a16 --candidate a8 --prompt-tokens 16 --gen-tokens 4 --atol 0.000010
      --rtol 0.000010 --out "artifacts/harness_runs/div_2b_a8"
      exit=1

build\rocminfer_harness.exe divergence \
    --model "E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf" --baseline a16 --candidate a8 \
    --prompt-tokens 16 --gen-tokens 4 --decode-only \
    --out artifacts/harness_runs/div_2b_a8_decode
   -> [harness] divergence model=Ternary-Bonsai-2-2B-PTQ1_0.gguf baseline=a16 candidate=a8
      verdict=FAIL exit=1
      divergence: checkpoints_compared=549 first step=1 position=16 checkpoint=gdn_qkv layer=0
      index=0 baseline=0.024431 candidate=0.019504 abs_diff=0.004926 tolerance=0.000227
      downstream=DOWNSTREAM_INVALID
      exit=1

build\rocminfer_harness.exe divergence \
    --model "D:\Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-MTP-Q4_0.gguf" \
    --baseline a16 --candidate a16 --prompt-tokens 8 --gen-tokens 2 \
    --out artifacts/harness_runs/div_27b_same
   -> [harness] divergence model=Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-MTP-Q4_0.gguf
      baseline=a16 candidate=a16 verdict=PASS exit=0
      divergence: checkpoints_compared=964 tokens_match=1 first=none max_diff=0.000000
      exit=0

build\rocminfer_harness.exe divergence \
    --model "D:\Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-MTP-Q4_0.gguf" \
    --baseline a16 --candidate a8 --prompt-tokens 8 --gen-tokens 2 \
    --out artifacts/harness_runs/div_27b_a8
   -> verdict=PASS exit=0, checkpoints_compared=964, tokens_match=1, max_diff=0.000000
      (for k=8/tokens<=8 the generic qwen35 path does not enable A8 for short prefill or
       decode, so both policies execute the same kernels)

Report artifacts written on FAIL:
  report.json, report.md, jtag.jsonl, case.json, stdout.log, stderr.log,
  inputs.json, checkpoint_baseline.f32, checkpoint_candidate.f32,
  replay.cmd, replay.sh
```

Regression re-check after the engine checkpoint hook (hook is inactive unless
`on_checkpoint` is set):

```
rocminfer_test_matmul_oracles.exe -> matmul oracles PASS   (exit 0)
ctest --test-dir build --output-on-failure -j 1 -> 100% tests passed, 0 failed out of 28 (exit 0)
rocminfer_run.exe E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf benchmark --seed <comma-list 1..128> \
   --tokens 8 --context 512 --chunk 128 --warmup 1 --ids
   -> prefill 1914.5 tok/s  decode 381.49 tok/s  (128 + 8 tokens)
      ids: 222 126 116 126 116 126 116 126
rocminfer_run.exe D:\Ternary-Bonsai-2-27B-...-Q4_0.gguf benchmark --seed <comma-list 1..512> \
   --tokens 32 --context 2048 --chunk 512 --warmup 1 --ids
   -> prefill 208.4 tok/s  decode 28.21 tok/s  (512 + 32 tokens)
      ids: 220 17 15 16 20 12 15 16 12 15 16 51 15 15 25 15 15 25 15 15 57 6 317 8 317 92 317 92 317 92 317 92
```

### 5.3 JTAG R13 event fields and replay capsule evidence (R13 / R16)

R13 fields are added to every JTAG record by `fill_jtag_r13()` in `tools/harness.cpp`:
`event_id`, `parent_event_id`, `dependency_ids`, `queue_id`, `stream_id`,
`thread_id`, `device_id`, `clock_domain`, `enqueue_ts`, `exec_start`, `exec_end`,
`completion_ts`, `run_index`. The harness also writes the attribution breakdown:
`exclusive_ns`, `inclusive_ns`, `overlap_ns`, `queue_wait_ns`, `idle_gap_ns`,
`scheduling_gap_ns`, `sync_delay_ns`, `unattributed_ns`, `critical_path`, and
`attribution{elapsed_ns, exclusive_ns, gaps_ns, unattributed_ns, within_2pct, status}`.
`benchmark_matmul()` supplies a real monotonic envelope and the total HIP event
device time; `compare` supplies the envelope and device time summed over baseline,
candidate and noise-floor samples.

```
cmake --build build --target rocminfer_harness -j 9 -> build_exit=0

build\rocminfer_harness.exe selftest
-> sha256 selftest: PASS (ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb...
   jtag R13 selftest: PASS (13 event fields, attribution OK, ATTRIBUTION_ERROR)
   exit=0

build\rocminfer_harness.exe run \
    --case C.matmul.ptq1_0.m64n32k256.warm.t1 --impl a16 --runs 5 --warmup 1 \
    --out artifacts/harness_runs/jtag_r13_run
-> jtag.jsonl record:
   {"attribution":{"elapsed_ns":149588700.0,"exclusive_ns":147105958.94,
     "gaps_ns":968900.0,"status":"OK","unattributed_ns":1513841.06,
     "within_2pct":true}, "case":"C.matmul.ptq1_0.m64n32k256.warm.t1",
     "clock_domain":"host_monotonic_ns","completion_ts":216488036455500,
     "critical_path":true,"dependency_ids":[],"device_id":0,
     "enqueue_ts":216487886866800,"event_id":"evt-000000",
     "exec_end":216488036455500,"exec_start":216487887835700,
     "exclusive_ns":147105958.94,"idle_gap_ns":0.0,"inclusive_ns":148619800.0,
     "name":"J-MATMUL","overlap_ns":0.0,"parent_event_id":"",
     "queue_id":0,"queue_wait_ns":968900.0,"run_index":0,
     "scheduling_gap_ns":0.0,"stream_id":0,"sync_delay_ns":0.0,
     "thread_id":6513985514429708209,"unattributed_ns":1513841.06, ...}
   exit=0

build\rocminfer_harness.exe compare \
    --case C.matmul.ptq1_0.m256n128k256.warm.t1 --baseline a16 --candidate a8 \
    --runs 4 --warmup 1 --out artifacts/harness_runs/jtag_r13_compare
-> verdict=IMPROVEMENT_CONFIRMED exit=0
   jtag attribution: elapsed_ns=679721200.0, exclusive_ns=667785995.48,
   gaps_ns=1264700.0, unattributed_ns=10670504.52, within_2pct=true, status=OK

build\rocminfer_harness.exe pipeline --model E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf \
    --swap C.matmul=a16 --baseline default --prompt-tokens 16 --gen-tokens 2 \
    --out artifacts/harness_runs/pipeline_r13_2b
-> verdict=PASS exit=0; jtag.jsonl has a J-PIPELINE record with all R13 fields
   ("name":"J-PIPELINE", "attribution":{"status":"OK","within_2pct":true}, ...)

build\rocminfer_harness.exe capture \
    --case C.matmul.ptq1_0.m64n32k256.warm.t1 --impl a8 \
    --out artifacts/harness_runs/capsule_ptq1_0_a8
-> [harness] capture ... reference_impl=a8 verdict=PASS exit=0
   capture: verify_pass=1 max_diff=0.000000 tolerance=0.000094 files=17
   capsule files: manifest.json, environment.json, case.json,
     execution_graph.json, tensor_descriptors.json, resolved_config.json,
     trace.jsonl, reproduce.cmd, reproduce.sh,
     inputs/{weights.bin,activations.f32,a8_xq.bin,a8_sx.f32,a8_sumq.i32},
     initial_state/state.json, reference_outputs/output.f32,
     candidate_outputs/output.f32

build\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_ptq1_0_a8 \
    --impl a8 --reference stored --out artifacts/harness_runs/replay_a8_stored
-> [harness] replay ... verdict=PASS exit=0
   replay: pass=1 max_diff=0.000000 tolerance=0.000094 bit_exact=1 reproduced_original=1

build\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_ptq1_0_a8 \
    --impl a8 --reference oracle --out artifacts/harness_runs/replay_a8_oracle
-> [harness] replay ... verdict=PASS exit=0
   replay: pass=1 max_diff=0.000001 tolerance=0.000094 bit_exact=1 reproduced_original=1

build\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_ptq1_0_a8 \
    --impl a8 --reference stored --exact --out artifacts/harness_runs/replay_a8_exact
-> [harness] replay ... exact=1 verdict=PASS exit=0
   replay: pass=1 max_diff=0.000000 tolerance=0.000094 bit_exact=1 reproduced_original=1

build\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_ptq1_0_a8 \
    --impl a16 --reference stored --out artifacts/harness_runs/replay_a16_stored
-> [harness] replay ... verdict=FAIL exit=1
   replay: pass=0 max_diff=31.288891 tolerance=0.000094 bit_exact=0 reproduced_original=0
   (stage-C harness generates A8 xq independently of x, so a16 vs a8 activations are
    intentionally different; both still verify against their own O0 reference)

build\rocminfer_harness.exe capture \
    --case C.matmul.ptq1_0.m64n32k256.warm.t1 --impl a16 --reference-impl a8 \
    --out artifacts/harness_runs/capsule_ptq1_0_a16_vs_a8
-> [harness] capture ... reference_impl=a8 verdict=FAIL exit=1
   capture: verify_pass=1 max_diff=31.288891 tolerance=0.000094 files=17

build\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_ptq1_0_a16_vs_a8 \
    --impl a16 --reference stored --out artifacts/harness_runs/replay_a16_vs_a8
-> [harness] replay ... verdict=FAIL exit=1
   replay: pass=0 max_diff=31.288891 tolerance=0.000094 bit_exact=0 reproduced_original=1

corrupted capsule (one byte flipped in inputs/weights.bin):
build\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_corrupt \
    --impl a8 --out artifacts/harness_runs/replay_corrupt
-> error: capsule file hash mismatch: inputs/weights.bin
   corrupt_exit=4
```

### 5.4 Fault injection and mutation testing evidence (R22)

```
build\rocminfer_harness.exe mutate --out artifacts/harness_runs/mutation_default
-> [harness] mutate case=C.matmul.ptq1_0.m64n32k256.warm.t1 impl=a16
   killed=7/7 kill_rate_pct=100.000000 verdict=PASS exit=0
   mutant wrong_accumulator: KILLED max_diff=0.122025 tolerance=0.000296 changed=2048
   mutant incorrect_stride: KILLED max_diff=39.061861 tolerance=0.000296 changed=2048
   mutant swapped_dimensions: KILLED max_diff=42.262912 tolerance=0.000296 changed=2046
   mutant off_by_one_tail: KILLED max_diff=0.967359 tolerance=0.000296 changed=1248
   mutant dropped_bias: KILLED max_diff=0.053203 tolerance=0.000296 changed=2048
   mutant wrong_dtype_cast: KILLED max_diff=0.999929 tolerance=0.000296 changed=2048
   mutant skipped_cleanup: KILLED max_diff=35.802228 tolerance=0.000296 changed=256

build\rocminfer_harness.exe mutate --case C.matmul.ptq1_0.m64n32k256.warm.t1 \
    --impl a8 --out artifacts/harness_runs/mutation_a8
-> killed=7/7 kill_rate_pct=100.000000 verdict=PASS exit=0

build\rocminfer_harness.exe mutate --case C.matmul.q4_k.m1024n1k256.warm.t1 \
    --impl a16 --out artifacts/harness_runs/mutation_decode
-> killed=7/7 kill_rate_pct=100.000000 verdict=PASS exit=0

build\rocminfer_harness.exe fault list
-> name,expected,runnable,description
   capsule_corrupt_weights,LOAD_FAIL exit 4 (capsule hash rejected),yes,...
   capsule_truncated_weights,LOAD_FAIL exit 4 (weights size rejected),yes,...
   capsule_missing_activations,LOAD_FAIL exit 4 (missing input rejected),yes,...
   capsule_invalid_manifest,LOAD_FAIL exit 4 (bad manifest rejected),yes,...
   capsule_unknown_case,LOAD_FAIL exit 4 (unknown case rejected),yes,...
   capsule_tensor_size_mismatch,LOAD_FAIL exit 4 (tensor size rejected),yes,...
   corrupt_gguf_header,explicit load error before allocation,yes,...
   insufficient_vram,...,no,...
   gpu_device_loss,...,no,...
   slow_storage,...,no,...
   failed_expert_load,...,no,...
   thread_cancellation,...,no,...
   adapter_timeout,...,no,...
   incorrect_simd_feature_detection,...,no,...
   incorrect_kv_position,...,no,...
   corrupted_cached_expert,...,no,...
   failed_layout_conversion,...,no,...

build\rocminfer_harness.exe fault run --out artifacts/harness_runs/faults
-> fault capsule_corrupt_weights: PASS ... detail=error: capsule file hash mismatch: inputs/weights.bin
   fault capsule_truncated_weights: PASS ... detail=error: capsule weights size does not match case C.matmul.ptq1_0.m64n32k256.warm.t1
   fault capsule_missing_activations: PASS ... detail=error: capsule input missing: ...
   fault capsule_invalid_manifest: PASS ... detail=error: invalid capsule manifest: ...
   fault capsule_unknown_case: PASS ... detail=error: capsule case_id not in registry: C.matmul.unknown.m1n1k1.warm.t1
   fault capsule_tensor_size_mismatch: PASS ... detail=error: capsule tensor sizes do not match case C.matmul.ptq1_0.m64n32k256.warm.t1
   fault corrupt_gguf_header: PASS ... detail=GGUF file is too small: ...
   [harness] fault passed=7 failed=0 skipped=10 verdict=PASS exit=0
```
Artifacts: `artifacts/harness_runs/mutation_default/{report.json,mutation.json,report.md,jtag.jsonl}`,
`artifacts/harness_runs/faults/{report.json,fault_report.json,report.md,jtag.jsonl}`.
Every `J-MUTATION` and `J-FAULT` JTAG record carries the full R13 event field set.

### 5.5 Adapter ABI / manifests / conformance / sandbox evidence (R25 / R26)

Test adapter: `tests/harness/test_adapter.cpp` (CMake target `rocminfer_test_adapter`),
a host-side double-precision matmul adapter that speaks the external protocol.
Test manifests live under `artifacts/harness_runs/adapters_test/<name>/adapter.json`
(untracked test artifacts).

```
cmake --build build --target rocminfer_harness rocminfer_test_adapter -j 9 -> build_exit=0

build\rocminfer_harness.exe adapter list --adapters-dir artifacts/harness_runs/adapters_test
-> name,version,kind,impl,thread_safety,network,supports,manifest
   bad_crash,1.0.0,external,a16,serialized,false,C.matmul.f32.*|C.matmul.ptq1_0.*,...
   ...
   manifest_error: .../invalid_manifest/adapter.json: incompatible schema_version '9.9'
   manifest_error: .../invalid_manifest/adapter.json: invalid 'kind' (expected cpu|gpu|accelerator|external)
   manifest_error: .../invalid_manifest/adapter.json: invalid 'thread_safety' (expected serialized|thread_safe)
   manifest_error: .../invalid_manifest/adapter.json: manifest must declare 'command' or 'entry'
   manifest_error: .../invalid_manifest/adapter.json: missing 'supports' array

build\rocminfer_harness.exe adapter validate reference_host --adapters-dir ...
-> adapter reference_host: VALID schema_version=0.2 version=1.0.0 kind=external
   thread_safety=serialized manifest=...
   validate_exit=0

build\rocminfer_harness.exe adapter validate invalid_manifest --adapters-dir ...
-> adapter invalid_manifest: INVALID (5 errors listed)
   validate_bad_exit=1

build\rocminfer_harness.exe adapter conformance reference_host --adapters-dir ... \
    --out artifacts/harness_runs/adapter_conformance/reference_host
-> conformance C.matmul.f32.m64n32k256.warm.t1: PASS declared_supported=1 expected=PASS observed=PASS
   conformance C.matmul.ptq1_0.m64n32k256.warm.t1: PASS declared_supported=1 expected=PASS observed=PASS
   conformance C.matmul.f16.m64n32k256.warm.t1: PASS declared_supported=0 expected=UNSUPPORTED observed=UNSUPPORTED
   [harness] adapter conformance name=reference_host verdict=PASS exit=0
   conformance_exit=0

# parent env has ROCMINFER_TEST_SECRET=topsecret; manifest env only ROCMINFER_TEST_ALLOWED=yes
build\rocminfer_harness.exe adapter run --name reference_host \
    --case C.matmul.ptq1_0.m64n32k256.warm.t1 --adapters-dir ... \
    --out artifacts/harness_runs/adapter_run_ref
-> [harness] adapter run name=reference_host case=C.matmul.ptq1_0.m64n32k256.warm.t1
   verdict=PASS exit=0
   adapter: name=reference_host version=1.0.0 kind=external impl=a16
   thread_safety=serialized manifest=...
   adapter_sandbox: enforcement=partial job_object=1 env_allowlist=1 release_gate_eligible=0
   adapter_result: cleanup_ok=1 deterministic=1 adapter_jtag_valid=1 adapter_jtag_records=1 reason=
   perf: wall_ns=40104100 max_diff=0.000001 tolerance=0.000296
   run_exit=0
   report.json adapter_result: cwd=.../adapter_run_ref/work
   env_allowed=yes secret_seen=false

build\rocminfer_harness.exe adapter run --name reference_host --case ... --release-gate -> UNVERIFIED_COVERAGE exit=11
build\rocminfer_harness.exe adapter run --name bad_mismatch --case ... -> UNSUPPORTED exit=5 (no conformance record)
build\rocminfer_harness.exe adapter run --name bad_mismatch --case ... --allow-unconformed
   -> verdict=FAIL exit=1 reason=adapter output max_diff 28.641780 > tolerance 0.000296
build\rocminfer_harness.exe adapter run --name bad_leak --case ... --allow-unconformed
   -> verdict=FAIL exit=1 reason=cleanup freed_bytes (0) != allocated_bytes (4096)
build\rocminfer_harness.exe adapter run --name bad_crash --case ... --allow-unconformed
   -> verdict=FAIL exit=1 reason=adapter result status=error error_code=CRASH detail=simulated adapter crash
build\rocminfer_harness.exe adapter run --name bad_escape --case ... --allow-unconformed
   -> verdict=FAIL exit=1 reason=sandbox write confinement violation: created outside output dir: escape.txt
build\rocminfer_harness.exe adapter run --name bad_unsupported --case ... --allow-unconformed
   -> verdict=UNSUPPORTED exit=5 reason=adapter result status=error error_code=UNSUPPORTED detail=...
build\rocminfer_harness.exe adapter run --name bad_timeout --case ... --allow-unconformed
   -> verdict=TIMEOUT exit=6 reason=adapter process timed out and the process tree was killed
build\rocminfer_harness.exe adapter validate dup --adapters-dir <two manifests named dup>
   -> error: adapter name collision for: dup   (exit 4)
build\rocminfer_harness.exe adapter conformance bad_mismatch --adapters-dir ...
   -> conformance ...: FAIL ... reason=adapter output max_diff ...; verdict=FAIL exit=1
```

Sandbox enforcement recorded in `report.json`:
`enforcement: "partial"`, `platform: "windows_job_object"`, `job_object: true`,
`env_allowlist_keys: ["ROCMINFER_TEST_ALLOWED"]`, `env_allowlist_enforced: true`,
`cwd: "<case work dir>"`, `input_read_only: "readonly_attribute_plus_post_hoc_hash"`,
`write_confinement: "post_hoc_output_dir_only"`, `network_requested: false`,
`network_enforced: false`, `memory_limit_enforced: true`,
`cpu_limit_enforced: true`, `timeout_enforced: true`,
`stdout_captured: true`, `stderr_captured: true`,
`release_gate_eligible: false`, `not_enforced: ["network_block",
"kernel_level_read_only_acl"]`.
The Job Object is created with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` plus optional
`JOB_OBJECT_LIMIT_PROCESS_MEMORY` and `JOB_OBJECT_LIMIT_JOB_TIME`; on timeout the job
is terminated with `TerminateJobObject`, which kills the process tree.

### 5.6 Model-level (Stage E) replay capsule evidence (R16)

`capture --model <path> [--impl <name>] [--reference-impl <name>]
[--prompt-tokens N] [--gen-tokens N] [--out <capsule_dir>]` captures:
`inputs/prompt_token_ids.json`, `reference_outputs/output_token_ids.json`,
`reference_outputs/logits.json` + `logits.f32`,
`candidate_outputs/output_token_ids.json` + logits,
`environment.json` (contains local `model_path`),
`initial_state/state.json` (reset_state / greedy RNG),
`tensor_descriptors.json`, `execution_graph.json`, `resolved_config.json`,
`trace.jsonl` (J-CAPTURE), `reproduce.cmd`, `reproduce.sh` and
`manifest.json` (`capsule_kind: "model"`, `model_sha256`, per-file SHA-256).
`replay --capsule <dir> [--impl <name>] [--reference stored|oracle] [--exact]
[--model <path>] [--out <dir>]` checks `model_sha256`, replays greedy decode
(no speculative drafting, graph capture disabled while capturing checkpoints),
and compares token IDs (default token_equal) and logits (bit-exact under
`--exact` when logits were captured).

```
build\\rocminfer_harness.exe capture --model "E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf"     --impl a16 --reference-impl a16 --prompt-tokens 16 --gen-tokens 4     --out artifacts/harness_runs/capsule_model_2b_a16
-> [harness] capture case=E.model.Ternary-Bonsai-2-2B-PTQ1_0.p16g4.warm.t1
   kind=model impl=a16 reference_impl=a16 verdict=PASS exit=0
   capture: model_sha256=36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa
   prompt_tokens=16 gen_tokens=4 tokens_match=1 logits_compared=4 logits_bit_exact=1
   capture_tps: reference_prefill=244.400554 reference_decode=38.991675
   candidate_prefill=388.586250 candidate_decode=42.720559
   capture_model_exit=0

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_2b_a16     --impl a16 --reference stored --out artifacts/harness_runs/replay_model_2b_stored
-> [harness] replay capsule=capsule_model_2b_a16 kind=model impl=a16
   reference=stored verdict=PASS exit=0
   replay: pass=1 tokens_match=1 bit_exact=1 max_diff=0.000000
   logits_compared=4 reproduced_original=1

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_2b_a16     --impl a16 --reference oracle --out artifacts/harness_runs/replay_model_2b_oracle
-> verdict=PASS exit=0 pass=1 tokens_match=1 bit_exact=1 max_diff=0.000000
   logits_compared=4 reproduced_original=1

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_2b_a16     --impl a16 --reference stored --exact --out artifacts/harness_runs/replay_model_2b_exact
-> verdict=PASS exit=0 pass=1 tokens_match=1 bit_exact=1 max_diff=0.000000
   logits_compared=4 reproduced_original=1

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_2b_a16     --impl a8 --reference stored --out artifacts/harness_runs/replay_model_2b_a8
-> verdict=PASS exit=0 pass=1 tokens_match=1 bit_exact=0 max_diff=0.154596
   logits_compared=4 reproduced_original=1

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_2b_a16     --impl a8 --reference stored --exact --out artifacts/harness_runs/replay_model_2b_a8_exact
-> verdict=FAIL exit=1 pass=0 tokens_match=1 bit_exact=0 max_diff=0.154596
   logits_compared=4 reproduced_original=0

build\\rocminfer_harness.exe capture --model "D:\Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-MTP-Q4_0.gguf"     --impl a16 --reference-impl a16 --prompt-tokens 8 --gen-tokens 2     --out artifacts/harness_runs/capsule_model_27b_a16
-> [harness] capture case=E.model.Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-MTP-Q4_0.p8g2.warm.t1
   kind=model impl=a16 reference_impl=a16 verdict=PASS exit=0
   capture: model_sha256=83ea5564a9adad0610ff53077f8d92fb2154baf60094b554b371df5974cce0cb
   prompt_tokens=8 gen_tokens=2 tokens_match=1 logits_compared=2 logits_bit_exact=1
   capture_tps: reference_prefill=13.048419 reference_decode=11.098410
   candidate_prefill=23.261379 candidate_decode=10.817933
   capture27_exit=0

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_27b_a16     --impl a16 --reference stored --out artifacts/harness_runs/replay_model_27b_stored
-> [harness] replay capsule=capsule_model_27b_a16 kind=model impl=a16
   reference=stored verdict=PASS exit=0
   replay: pass=1 tokens_match=1 bit_exact=1 max_diff=0.000000
   logits_compared=2 reproduced_original=1
   replay27_exit=0

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_2b_a16     --model CMakeLists.txt --impl a16 --out artifacts/harness_runs/replay_model_mismatch
-> error: model_sha256 mismatch: expected 36061ad4... got 6e714ce1...
   mismatch_exit=10

build\\rocminfer_harness.exe replay --capsule artifacts/harness_runs/capsule_model_2b_a16     --model does_not_exist.gguf --impl a16 --out artifacts/harness_runs/replay_model_missing
-> error: model not found: does_not_exist.gguf
   missing_exit=4
```

