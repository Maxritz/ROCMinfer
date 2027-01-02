# Adversarial three-way kernel optimization debate

**Scope:** RocmInfer on the RX 6700 XT (gfx1031, 12 GiB VRAM), pure HIP/ROCm,
lossless GGUF weights, unchanged routing and greedy IDs. Primary evidence model:
DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M (`deepseek2`, 15.7 B total / ~2.4 B active)
on the 332-token `taskA_short.txt` prompt; cross-checks on Qwen3.5-9B (`qwen35`,
dense) and DeepSeek-V4 / V4.1 (`deepseek4` / `deepseek41`, C:\models).

**Roles (speaking one turn at a time):**

- **A - Architect:** wants to change kernels and dispatch; must name the file, the
  mechanism and the expected ms saved.
- **B - Profiler / Adversary:** attacks every performance claim with measurements,
  occupancy, LDS/register pressure, padding and benchmark hygiene.
- **C - Correctness / Systems Adversary:** attacks every change with the project
  constraints: identical greedy IDs, lossless GGUF source of truth, no weight
  copies, no sidecars, all supported families, tests and documentation.

**Debate rules:** no claim without evidence; predictions are labelled as
predictions; all GPU runs are exclusive (never mixed with a second GPU process);
speed changes are accepted only with before/after numbers on identical workloads
and matching IDs.

---

## Round 1 - Grouped MoE A16 token tile (largest DeepSeek2 prefill cost)

**Evidence before the debate (DeepSeek2, p333, traced, exclusive):**

- Prefill wall: **565.9 tok/s** (~587 ms for 332 tokens). llama.cpp ROCm
  `llama-bench` pp333: **1569.01 tok/s** (~212 ms).
- Prefill kernel sum per pass (trace contains the warm-up pass plus the measured
  pass; values below are halved accordingly):
  - `grouped_moe_gate_up_silu_r2_kernel`: **221.3 ms** (26 MoE layers, one launch
    per layer; ~39% of prefill)
  - `matmul_tile64x128_kernel`: **114.9 ms** (~20%)
  - `grouped_moe_down_r2_kernel`: **102.6 ms** (~18%)
  - `mla_attention_kernel`: **79.5 ms** (~14%)
  - `matmul_tile32x128_kernel`: **21.3 ms**
  - `mla_absorb_q4k_kernel`: **15.2 ms**
  - everything else: ~7 ms
- In `src/runtime/gguf_runtime_impl.h`, prefill passes `max_count_launch = 48`
  for grouped routes, but `launch_grouped_gate_up_impl` and `launch_grouped_down`
  only instantiated `NT = 1, 2, 4, 8`. The kernel therefore splits each expert's
  ~31 tokens into four 8-token groups and re-reads that expert's weights four times.

### Turn 1 - Architect (A)

**Proposal:** add `NT = 16` and `NT = 32` instantiations to the A16 grouped
gate-up and grouped-down kernels, and size the tile from the real route density:
`avg_routes = ceil(tokens * topk / E)`, `max_count_launch = clamp(avg_routes + 4,
8, 32)` for prefill (`1` for decode). With ~31 routes/expert, DeepSeek2 goes from
four weight passes to one or two. The gate-up kernel holds `s_x[NT * 288]` floats:
NT=32 is 36,864 B, still inside the 64 KiB per-workgroup LDS limit. The kernel
loop (`for t0 = 0; t0 < count; t0 += NT`) already supports any NT, and the
per-token accumulation order is unchanged, so this should be ID-preserving.

**Prediction (not a result):** gate-up + down drop from ~324 ms/pass to below
~160 ms/pass, taking DeepSeek2 p333 prefill from ~566 toward >800 tok/s.

### Turn 2 - Profiler (B)

**Rebuttal:** you are assuming the kernel is weight-bandwidth bound, but on
DeepSeek2 the whole 9.5 GiB model fits the VRAM weight cache (`cache_budget_mib
= 10008`, `cache_slots = 1664`, `weight_uploads = 1664`, `weight_hits = 0` on
the warm run). The "four weight reads" may hit L2/VRAM rather than HBM. Meanwhile:

- `NT = 32` allocates `ag0/au0/ag1/au1` = `4 * 32 = 128` accumulators per
  thread, plus `xp[32]` and `out_route[32]`. That is a register-pressure cliff.
  A spill would make the kernel slower, not faster.
- `s_x[NT * 288]` is 36,864 B at NT=32. If the CU's LDS budget is shared between
  blocks, occupancy can collapse to one block per CU (8 warps), which is exactly
  the wrong trade-off for small batches.
- The estimate `avg_routes + 4` is not a bound. A hot expert can exceed it; the
  kernel loops, which is correct, but then the tile size is not matching the
  actual load.
- DeepSeek2 p29 has only ~3 routes/expert. If the estimate is wrong there, a
  32-token tile wastes registers and shared memory on 29 tokens and could regress
  the short-prompt benchmark.
- Earlier `--a8` on DeepSeek2 was both slower and changed the token sequence at
  token 12 (`a8` p333: 429.6 prefill / 44.40 decode, IDs diverged; default:
  565.9 / 51.99, IDs `13628 5700 11 285 2985 8979 13 429 13628 5700 14431
  3947 9281 1108 372 7832`). So any switch to a different MoE path must be
  ID-gated, not assumed lossless.

**Demands:** keep an environment override (`ROCMINFER_RDNA2_MOE_NT`) so 8/16/32
can be A/B tested without rebuilding; measure p29 and p333; require identical IDs;
measure kernel time directly (trace), not only end-to-end tok/s; do not change the
default until the numbers win.

### Turn 3 - Correctness / Systems (C)

**Rebuttal:** changing `max_count_launch` from the conservative 48 affects more
than the A16 kernel: the same value is passed to the A8 grouped gate/down
launchers (`launch_grouped_gate_up_i8`, `launch_grouped_down_i8`) and to trace
accounting. Those launchers still cap at NT=8, so a value above 8 is safe there,
but a value below 8 for a real hot expert must not break correctness. Confirm the
kernels loop over the device-side `counts[expert]` and never use `max_count` as a
buffer bound or iteration bound:

- `grouped_gate_up_r2_kernel` loops `for (t0 = 0; t0 < count; t0 += NT)` using
  device `counts[expert]`; `xp[t] == nullptr` masks inactive lanes.
- `grouped_down_r2_kernel` has the same loop.
- `moe_group_routes_f32` / `moe_build_device_jobs_f32` do not take
  `max_count_launch`.

**Demands:** (1) keep `NT = 1` for decode; (2) add NT=16/32 only after `static_
assert`-safe compilation for every grouped type; (3) run the full ctest suite and
compare greedy IDs on DeepSeek2 p29 and p333; (4) document the dispatch rule and
the env override in `docs/RDNA2_OPTIMIZATION_WORKLOG.md`.

### Turn 4 - Architect (A)

**Rebutting B and accepting the gates:**

- **Register pressure:** the concern is real; that is why NT=16 and NT=32 are both
  measured, not assumed. The kernel is launched per type and the env switch lets
  the same binary run NT=8 (old), 16 and 32.
- **LDS occupancy:** NT=32 at 36 KiB is a deliberate experiment; NT=16 at 18 KiB
  is the conservative point. The A/B will show which wins.
- **Short prompt:** with the estimate, p29 gives `avg_routes = ceil(29*6/64) = 3`,
  `max(8, 3 + 4) = 8`, so p29 keeps NT=8 exactly as before.
- **IDs:** the A16 grouped kernel changes only token grouping, not the arithmetic
  per token; A8 stays opt-in for DeepSeek2.
- **Overlap with C:** the loop safety was verified in the code above; the
  acceptance gate is explicit:
  1. `cmake --build build -j 9` RC=0 and all 16 ctests pass.
  2. DeepSeek2 p333, NT default vs NT=8, identical 16-token IDs.
  3. End-to-end and per-kernel timings recorded for NT=8/16/32; default only
     changes if the median wins and IDs match.

**Decision:** implement NT=16/32 + env override now; keep the default change
only if the measurement passes.

---

## Round 2 - MLA attention (largest DeepSeek2 decode cost, 14% of prefill)

**Evidence before the debate:**

- `mla_attention_kernel` (`src/ops/ggml_ops.hip`, ~line 8467) launches one
  128-thread block (4 warps) per `(token, head)`. Within a block the 4 warps split
  KV positions (`s = warp; s <= qpos; s += 4`). Each block reads the KV cache for
  its head independently.
- DeepSeek2 geometry: `heads = 16`, `qk_dim = kvw = 512 + 64 = 576`,
  `v_dim = kv_rank = 512`. Every KV row is read for the dot product over 576
  values and again for the V accumulation over the first 512 values.
- Global KV traffic per token/layer is therefore
  `16 * (qpos+1) * (576 + 512) * 2 bytes`. The same KV row is loaded once per
  head (16x redundancy) and the first 512 values are loaded twice per head.
- Trace: prefill `mla_attention_kernel` = **79.5 ms/pass**; decode = **271.2 ms**
  (the largest decode kernel; more than all grouped MoE decode kernels combined).

### Turn 5 - Architect (A)

**Proposal:** write a head-shared MLA attention kernel:

- One block per `(token, head_group)`. A block has `H_GROUP` warps; warp `w`
  owns head `h0 + w`.
- For every KV position, the block stages the row into shared memory **once**
  (double-buffered: `2 * 576` floats = 4,608 B), using all threads cooperatively;
  one `__syncthreads()` per position with double buffering.
- Every warp computes its head's dot product and V accumulation from the shared
  row. This removes the 16x global KV redundancy and the duplicate K/V read.
- Start with `H_GROUP = 8` (256 threads, 2 blocks per token for 16 heads).
  Expected global KV traffic drops 8x and shared-memory bandwidth is cheap on
  RDNA2; prefill `mla_attention` should drop from ~80 ms/pass to <30 ms/pass.

### Turn 6 - Profiler (B)

**Rebuttal:**

- For decode (`tokens = 1`), `H_GROUP = 8` gives only **2 blocks** = 16 warps on
  the whole GPU vs the current 16 blocks * 4 warps = 64 warps. Even though each
  warp now has all positions instead of 1/4, the GPU has 40 CUs; 16 warps may
  be latency-bound and *slower* than the redundant version. L2 might already be
  serving the 16x KV reads for short context (KV per layer/token is only ~576 *
  2 * context bytes, well inside L2 for context 512).
- At long context, per-position `__syncthreads()` becomes a barrier chain; the
  double-buffer trick is mandatory.
- The current prefill `mla_attention` is 79.5 ms/pass; even perfect globalization
  cannot make the whole prefill 2-digit ms by itself, but it attacks decode,
  where MLA is the #1 kernel.
- Softmax reduction order changes: the old kernel merges 4 warp partials with
  `exp(part_m - gm)`; the new one has one online softmax per head over all
  positions in order. That can change the last bits and therefore greedy IDs.

### Turn 7 - Correctness / Systems (C)

**Rebuttal:**

- Inactive warps must not return early before a `__syncthreads()`; when `heads`
  is not a multiple of `H_GROUP`, inactive warps must still participate in the
  KV staging/barriers and only skip the math/output.
- The output layout is `out[(h * tokens + t) * v_dim]`, not token-major; the new
  kernel must match exactly.
- `q_cat` is `[t, heads, qk_dim]`; `k_cache` is `[max_context, qk_dim]` BF16;
  `v` is the first `v_dim` values of the same KV row. Keep the `qk_dim > 576` and
  `v_dim > 512` guards.
- New kernels must be compared against the existing kernel on the GPU with a
  CPU reference or a direct old-vs-new oracle across heads=16, tokens 1..N and
  several `pos0`; then end-to-end IDs must match.
- `mla_attention_f32` is shared by DeepSeek2 paths (including the host-pinned
  variant); any dispatch threshold must keep both paths correct.

### Turn 8 - Architect (A)

**Rebutting B and accepting the gates:**

- **Decode warps:** B is right that prefill and decode have different optimal
  geometry. Dispatch will choose the shared kernel for prefill (or tokens >= a
  measured threshold) and keep the existing 4-warp position-split kernel for
  token=1 until a head-shared decode variant is measured to win. We can also test
  `H_GROUP = 2/4` for decode.
- **Barrier cost:** double-buffered staging gives one barrier per position; if
  that is still too expensive at long context, a 2-position staging strip can be
  tried, but measure first.
- **Numerical order / IDs:** the head-shared kernel will be checked with an
  oracle first; end-to-end ID parity is a hard gate before default enable. If IDs
  differ only at last-bit level, the old kernel remains the default for the
  affected path or the attention math is adjusted to match reduction order.

**Decision:** implement and oracle the head-shared kernel behind an env switch;
use it for prefill only after ID parity; then measure decode variants separately.

---

## Round 3 - Dense GEMM, "all quants", and 64/128/256-token tiles

**Evidence before the debate:**

- `matmul_tile64x128_kernel` (A16, all block-256 types) is 114.9 ms/pass on
  DeepSeek2 p333. It uses 256 threads, 52,224 B LDS
  (`(64*132 + 128*36) * 4`), 4x8 accumulators, and decodes 128 weights per row per
  k-strip.
- The A8 `sdot4` tiled64 kernel (`matmul_i8_tiled64_kernel`) instantiates
  `TOKS = 64` (256 threads, `kNT=16`, 8 rows/warp) and `TOKS = 128` (512 threads,
  `kNT=32`, 4 rows/warp).
- Commit `12c51ef` enabled `TOKS = 128` for the four formats the A8 tiled64 kernel
  implements: **Q4_K, Q5_K, Q6_K, Q8_0**. It also fixed the Q6_K/Q8_0 token stride
  bug (`tt + 16 * j` -> `tt + kNT * j`), which the 128-token oracle caught
  (`Q8_0 max_abs=1.25e+03`, `Q6_K max_abs=2.79e+04` before; PASS after).
- Measured after the fix: Qwen3.5-9B p333 813.5 tok/s prefill / 38.87 decode, IDs
  `7314 7673 1440 321 1970 9191 13 561 27510 12669 369 264 4618 5792 12669 314`
  (unchanged); Llama-3.2-1B Q8_0 2241-token prompt 1393.5 prefill / 63.96 decode,
  IDs `9842 264 2875 3446 922 264 12585 6975` (unchanged).
- Type support in the A8 bridge (`ggml_i8_type_supported`,
  `src/ops/ggml_ops.hip`): Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS,
  IQ4_NL, Q4_K_NATIVE. Of these, only Q4_K/Q5_K/Q6_K/Q8_0 have a tiled64
  implementation; the IQ types use the 4-token `launch_matmul_dense_i8_one`
  path.
- The A16 prefill path (`matmul_tile64x128_kernel`, `Tile2Supported`) already
  covers all block-256 formats, including **Q2_K and Q3_K**, and uses a 128-token
  tile when `tokens >= 128` and `blocks64 >= 40`. BF16/F16/F32 and block-32
  formats use the A16 `tile2` / `tile8_128` / `tile4s` kernels.

### Turn 9 - Architect (A)

**Proposal:**

1. For the A8 128-token path: it is now enabled for every type the kernel
   supports. If "all quants" means K-quants, add **Q2_K and Q3_K** to the A8
   tiled64 kernel (and add Q2_K/Q3_K CPU decoders to `test_matmul_oracles.cpp`).
   Q3_K is a natural fit for the existing Q6_K compute branch (16 groups of 16,
   signed 3-bit codes, per-16 scale, no min). Q2_K needs 16 scale/min groups and
   per-16 activation partial sums for the min term, so it is more work but still
   fits if scales are stored compactly.
2. Add an env switch to force the 64-token instantiation and measure 64 vs 128
   directly before writing a 256-token kernel.
3. Only if the 64->128 gain is large, implement a **256-token two-pass**
   variant: keep the 64-row weight tile staged in LDS, loop over two 128-token
   activation strips with the same 512 threads. A plain `TOKS = 256` template is
   not viable: 1024 threads and ~87 KiB LDS (`sw` 17,408 B + `sxp` 69,632 B)
   exceeds the 64 KiB workgroup LDS limit.

### Turn 10 - Profiler (B)

**Rebuttal:**

- Padding kills 256 at `tokens = 333`: `ceil(333/128) = 3` blocks (384 token
  capacity, 87% useful) vs `ceil(333/256) = 2` blocks (512 capacity, 65% useful).
  256 can only help at lengths near multiples of 256 (e.g. 2241 tokens: 18 vs 9
  token blocks). p28 is already served by TOKS=64. Measure on a long prompt too.
- The 128-token path is compute-bound: Qwen3.5-9B p333 reaches ~813 tok/s with
  sdot4 at ~9B parameters active, while weight staging per `k0` is a tiny fraction
  of the 1024 `sdot4` instructions per thread. Halving weight staging again is
  unlikely to produce a big win. Prove the 64 vs 128 delta first.
- The A16 tile64x128 is the larger dense cost (114.9 ms/pass on DeepSeek2) and it
  is FMA/LDS bound, not weight-read bound: 4,096 FMAs per thread per k0 vs 32
  weight decodes. A 256-token variant there would not fix that either.
- Enabling A8 for DeepSeek2 changed IDs at token 12 (see Round 1), so adding
  Q2_K/Q3_K to A8 must not change any family's default without ID evidence.

### Turn 11 - Correctness / Systems (C)

**Rebuttal:**

- **BF16/F16/F32 cannot join A8 losslessly.** A8 requires integer weight codes
  multiplied by post-dot scales. Turning BF16/F16/F32 weights into int8 needs a
  lossy weight transform and an extra weight representation, which violates the
  requirements (GGUF source of truth, no dequantized/alternate weight copies).
  Q8_0 is included because its stored codes are already exact int8. The correct
  answer for BF16/F16/F32 is the A16 float path.
- **Q2_K/Q3_K A8 is a new kernel implementation, not an "enable".** Both need
  their own staging in `matmul_i8_tiled64_kernel`, the `static_assert` updated,
  `tile64_type`, `switch`, `ggml_i8_type_supported`, and oracle decoders. Q2_K's
  min term also needs per-16 activation sums, which does not fit in the current
  128-token LDS budget without compact scale storage.
- The 64-token path *already exists* (`TOKS = 64`, 256 threads) and is selected
  whenever `ceil(tokens/64)` is odd (including the 28-token prompt). The 128-token
  path is selected when it is even. The A16 path also has 64x64, 32x128 and
  64x128 tiles. Document this table in the final answer and worklog.

### Turn 12 - Architect (A)

**Rebuttal accepted:** no 256-token kernel before a 64 vs 128 measurement; no A8
for float weights; Q2_K/Q3_K A8 only with oracles and only as an extension of the
A8 route. Add the concrete support matrix to the worklog:

| Type | A16 prefill | A8 tiled64 64/128 |
| --- | --- | --- |
| Q2_K / Q3_K | block-256 tiles (`tile64x128` for long prompts) | yes, TOKS=64/128 (`stage_i8_tiled64_extra`, oracle PASS) |
| Q4_K / Q5_K / Q6_K | block-256 tiles | yes, TOKS=64/128 |
| Q8_0 | block-32 A16 tiles | yes, TOKS=64/128 |
| IQ2_XXS / IQ2_XS / IQ4_NL | block-256/32 A16 | yes, TOKS=64/128 (`stage_i8_tiled64_extra`, oracle PASS) |
| IQ1_*/IQ3_*/IQ2_S/IQ4_XS/TQ1/TQ2 | block-256 A16 | yes, TOKS=64/128 (`stage_i8_tiled64_extra`, oracle PASS) |
| Q4_0/Q4_1/Q5_0/Q5_1/MXFP4 | block-32 A16 | yes, TOKS=64/128 (`stage_i8_tiled64_extra`, oracle PASS) |
| NZFP4 / IQ2_XXS_128 / IQ2_XS_128 / ROCmFP4/FPX types | per-type A16 | yes, TOKS=64/128 (`stage_i8_tiled64_extra`, oracle PASS) |
| F32/F16/BF16 | dense float A16 | impossible losslessly (A16 tile64x128_f16) |

All 35 types in `a8_tiled64_type_id` are staged by `matmul_i8_tiled64_kernel`
(inline staging for Q4_K/Q5_K/Q6_K/Q8_0, `stage_i8_tiled64_extra` for the rest)
and dispatched by `matmul_i8_tiled_dense_f32`.
Oracle evidence:
`rocminfer_test_matmul_oracles.exe` -> 35 i8 types, 343 PASS, 0 FAIL
(`k` not a multiple of 256 and `tokens <= 8` for tiled-only types are
unsupported by design and fall back to the A16 decode range).

---

## Round 4 - Decode, GGUF loading, Engram, and the huge DeepSeek artifacts

**Evidence before the debate:**

- DeepSeek2 p333 decode: **51.99 tok/s** (default) vs llama.cpp ROCm tg16
  **104.97 tok/s**. Decode trace totals (including warm-up): MLA attention
  **271.2 ms** (#1), grouped gate-up 80.5 ms, `matmul_decode_kernel` 58.1 ms,
  grouped down 49.1 ms, shared expert gate/up 27.0 ms, shared expert down
  20.9 ms, `mla_absorb_q4k` 14.8 ms, `mla_v_q4k_batched` 7.8 ms.
- DeepSeek2 p29 warm: **247.5 prefill / 90.31 decode** vs llama.cpp ROCm
  pp29 **530.60** / tg16 **103.12**.
- Dense Qwen3.5-9B (A8 default): p333 **813.5 prefill / 38.87 decode** vs
  llama.cpp ROCm pp333 1569.01? (Qwen3.5-9B llama.cpp measured earlier:
  pp333 788.13 / tg16 60.23; pp28 451.03 / 58.76). Prefill is at/above
  llama.cpp; decode is still lower.
- DeepSeek V4 (57.4 GB file, 1328 tensors, 160 experts, top-6) and V4.1
  (6 shards, 1043 tensors, 192 experts, top-6, 2 Engram layers; shard 6 is a
  103 GiB Engram table) now initialize after the I32 storage-type fix:
  - V4: RC=0, 9.2 s wall for 1+4 tokens, IDs `42498 123191 438 5062`,
    prefill 0.5 tok/s, decode 1.58 tok/s.
  - V4.1: RC=0, 8 s wall, IDs `223 45948 21390 70544`, prefill 0.5 tok/s,
    decode 2.23 tok/s.
- DeepSeek2 first (cold) p29 run was 63.2 prefill; warm was 247.5, showing
  ~0.35 s of one-time 9.5 GB weight upload during the first prefill.

### Turn 13 - Architect (A)

**Proposals:**

1. **MLA attention** (Round 2) first: it is the largest decode kernel and 14%
   of prefill.
2. **MLA absorb Q4_K batching**: `mla_absorb_q4k_kernel` launches one block per
   `(token, head)` and re-reads the same `attn_kv_b` rows for every token. Batch
   multiple tokens per block (same weights across token Q vectors) to cut its
   15 ms/pass and 14.8 ms decode total.
3. **DeepSeek4/V4.1 loading**: trace startup vs forward. The 103 GiB Engram
   shard must be mapped on demand (it is: startup is 8 s, not 103 GiB read).
   Tune host cache (`--host-mib 8192` was used; 42 GiB RAM is free) and check
   whether dense pinning leaves too few VRAM cache slots (V4 shows `cache_slots=40`,
   `pinned_slots=7338`). Add expert prefetch and avoid loading unnecessary dense
   tables.
4. **Dense Qwen decode**: compare `matmul_decode_kernel` per-tensor timings;
   Q4_K multirow was already measured negative (48.8 -> 43.8 tok/s), so look for
   vectorization/occupancy wins instead of re-trying multirow blindly.

### Turn 14 - Profiler (B)

**Rebuttal:**

- Do not blame DeepSeek4's 1.6-2.2 tok/s on kernels before tracing it. Its
  active expert slice per token is roughly 6 experts * 43 layers * ~7 MB =
  ~1.8 GB read from disk when not cached, so ~2 tok/s is exactly the disk-read
  ceiling unless host cache/prefetch changes the hit rate. The 12 GiB card
  cannot pin 48-174 GiB of weights. Measure `h2d_bytes`, disk/read time, and
  cache final counters before editing kernels.
- DeepSeek2 decode: after MLA attention, grouped gate-up/down are still ~130 ms
  of the decode trace; checking whether the new NT path affects decode (it should
  stay NT=1) is mandatory.
- For dense Qwen3.5-9B, the A8 prefill result is already good; decode is the
  remaining gap. Do not regress prefill while tuning decode.
- The earlier parallel llama-bench/our-run measurement was invalid due to GPU
  contention; all numbers in this debate are from exclusive runs. Keep it that
  way and use three-run medians for acceptance.

### Turn 15 - Correctness / Systems (C)

**Rebuttal:**

- DeepSeek4 has a `deepseek4-dspark` MTP companion next to it. The user asked
  for dense Qwen improvements **without MTP**; do not silently enable MTP for
  DeepSeek4 either. It is auto-discovered only when `--spec > 0`
  (`options.mtp_model_path.empty() && options.mtp_draft_tokens > 0`), so default
  runs stay non-speculative.
- Engram shard 6 is not an optional weight: it is part of the model's
  `per_layer_token_embd.weight`; it must be read from its shard on demand, and
  must not be materialized as a full copy. Preserve the mmap/read-only shard path.
- The I32 fix must keep `gemm_type_id()` throwing for actual kernel dispatch
  (only the startup scans use the non-throwing `try_gemm_type_id()`); a storage
  tensor must never silently reach a matmul kernel.
- Qwen3.5-9B and DeepSeek2 IDs must be rechecked after every kernel change;
  `ops_matmul_oracles` and `ops_attention_oracles` must keep passing.

### Turn 16 - Architect (A)

**Rebuttal accepted:** trace DeepSeek4/V4.1 before claiming a kernel fix there;
keep MTP off by default; do MLA attention and absorb batching first; use
three-run medians and ID parity for every accepted change.

## External references checked (usefulness verdicts)

- **DeepSeek-V2 (arXiv:2405.04434)**: confirms our DeepSeek2 MLA math (W_UK absorbed into Q,
  W_UV into output) and V2-Lite geometry (no Q compression, 16 heads, kv_rank 512, rope 64,
  2 shared + 64 routed experts, top-6, expert width 1408). The remaining gaps are kernel
  efficiency, not architecture.
- **DeepSeek-V4.1-Flash (arXiv:2609.19969)**: confirms the CSA2 / FP4 KV / SWA bounded replay
  layout implemented by `deepseek41`; not a short-prompt speed lever.
- **FlashMemory-DeepSeek-V4 (arXiv:2606.09079, LSA)**: future only; trained neural memory
  indexer requiring a new trained indexer.
- **DeepSeek-V4 technical report (arXiv:2606.19348)**: family reference for CSA+HCA/mHC.
- **DeepSeek-V4-Flash on gfx90a (arXiv:2609.15627)**: CDNA2/SGLang specifics (MFMA, FP4) do
  not port to RDNA2, but the transferable findings are correctness gates first (a W2 layout
  mismatch made an early fast path invalid), online BF16->INT8 per-32 activation quantization
  with `v_dot4_i32_i8` (exactly our A8 scheme), chunked prefill growth 512/1024 -> 2048,
  and an expert sorter block increase 32 -> 64 rows that cut gate/up 7.26 -> 5.55 ms and
  down 6.01 -> 5.26 ms (~18.5% combined kernel time).
- **FlashAttention-4 (arXiv:2603.05451v1)**: Blackwell-focused (B200/B100); techniques are
  TMEM accumulators, fully asynchronous MMA, 2-CTA MMA, TMA pipelines, warpgroup ping-pong
  and CuTe-DSL JIT. gfx1031 has no matrix cores, TMEM, TMA or clusters, so the core design
  does not port. Two ideas are arch-agnostic and worth measuring: (a) LPT scheduling for
  causal attention (process long query blocks first; reported 4-8% MHA and 7-14% MQA gain on
  H200/Hopper); our `mla_attention_shared_kernel` launches blocks over tokens where work
  grows with `t`, so reversing the token order (longest first) could reduce the tail; (b)
  software-emulated exponential on FMA when SFU throughput is the bottleneck, plus skipping
  unnecessary online-softmax rescales. Our kernels already rescale only when the running max
  increases, so only the exp emulation is a new candidate. The backward pass, deterministic
  backward, 2-CTA atomic reduction and CuTe-DSL compile-time results do not affect our
  inference engine.
- **RiRoPE / Native Position Reindexing for Sparse Attention (arXiv:2611.37952v1)**,
  **MiTA (arXiv:2602.01219v6)**, **SLA2 (arXiv:2602.12675v2)**,
  **Latent Sparse Attention (arXiv:2610.42147v2)**,
  **PCLI (arXiv:2612.41318v1)**: all require training, change the selection or change the
  model architecture/position encoding, so none is applicable to inference on existing GGUF
  weights. PCLI is the closest to us (it targets DeepSeek-V3.2/GLM-5.3 sparse indexers) but
  it is an approximate selector with 99.99% recall, which would change DeepSeek4/4.1
  selection and violate exact top-k authority. RiRoPE's shared-KV rotation reuse (rotate a
  key once and reuse across heads sharing KV and selection) is already what our head-shared
  MLA kernels do for KV staging; its actual change (query-specific position reindexing) needs
  continued pretraining. LSA and the two surveys (arXiv:2604.01757v1, arXiv:2507.19595v3)
  are reference material for future long-context work only.
- **DeepInferServing commit f98c06d (FA2 prefill)**: the key idea is one program per
  `(sequence, 4-token q-tile, kv head)`, with the m16 tile packing `rep` query heads of 4
  consecutive tokens so all rows share one K/V page stream, online softmax and direct O write
  (no split-K workspace/merge). Measured 2048-token prefill forward 2.06 s -> 1.44 s, with 95%
  of device time previously in attention. Our `mla_attention_shared_kernel` already shares KV
  across 8 heads and uses online softmax + direct output, but still uses one token per block;
  the next MLA step is packing 2-4 consecutive query tokens per block so the same staged KV
  rows serve multiple tokens as well. The commit also adds a per-forward shape histogram; our
  trace already records per-op shapes but a forward-shape summary would help compare mixed
  batches.

---

## Prior llama.cpp / Q8 / Veltra lessons applied to this round

The debate is not starting from zero; these findings were already established in this
repository and in the reference-engine analysis:

| Prior evidence | Lesson | Where it is applied now |
| --- | --- | --- |
| `docs/RDNA2_OPTIMIZATION_WORKLOG.md` item 15: Qwen3.5-9B p333 A8 tiled32 **526.2** vs tiled64 **798.6** tok/s | Weight reuse across a wider token tile is decisive on GPU prefill | Grouped MoE NT 8 -> 16/32; MLA KV sharing across heads |
| `docs/Q8_DENSE_NT_EXPERIMENTS.md`: NT4/NT8/NT16 trade CTA count against weight re-reads; must measure per shape | Never assume a larger tile wins; keep an env override and compare medians with ID parity | `ROCMINFER_RDNA2_MOE_NT` override; NT=8/16/32 A/B before changing defaults |
| `docs/Q8_DENSE_NT_EXPERIMENTS.md` / `TODO.md`: decode GEMV, NT8/16/32, 4x8/8x4/16x2 and tiled-LDS experiments in the dense-Q8 context were neutral or slower | Failed ideas stay failed unless the bottleneck changes; measure, do not re-try blindly | No blind A8 on DeepSeek2 (429.6 vs 565.9 tok/s and IDs diverged); no blind 256-token tile |
| `docs/ENGINE_COMPARISON_DEBATE.md` B5/B6: grouped gate/up is the lowest-bandwidth MoE kernel (184-222 GB/s vs down 254-333, decode GEMM 271-348) | MoE gate/up is the first kernel target; attention must share K/V across query heads | Grouped gate/up NT change first; head-shared MLA kernel |
| Veltra `docs/ENGINE.md`: expert tensors streamed from mmap, each unique expert read once per chunk; weight-stationary K-quant prefill for `T>=64`; batch-independent MoE decoding | Expert weight-stationary prefill and token-batched attention | Grouped MoE NT=32 (all tokens of an expert in one pass); head/token-batched MLA attention; Engram shard stays mmap/on-demand |
| Veltra `engine/ops.cpp`: `attn_chunk_batch_avx2` / `dot_f32_i8_blocks_multi` reuse K/V across batched query rows | Attention must batch query rows/heads against the same KV rows | MLA head-shared kernel; future 2-token-per-block variant |
| llama.cpp `docs/ENGINE_COMPARISON_DEBATE.md` A3/A4/A7: large ubatches, direct-I/O multi-thread ring, device-resident slot map | Separate prefill/streaming path from decode; overlap reads with compute | Keep device grouped route, host cache bounded; trace DeepSeek4 before touching its kernels |

## FreeToken (arXiv:2608.16157v1) and AMD HIP Programming Guide transferable points

The two attached PDFs were converted to text locally (`pdftotext -layout`; pypdf is also
installed) because the model cannot ingest PDFs directly. Key transferable items:

| FreeToken idea | What it does | Applicability in RocmInfer |
| --- | --- | --- |
| Full-layer double-buffered prefill loading | While the GPU evaluates layer `l`, a transfer stream loads the *complete* expert set of layer `l+1` into a second full-layer buffer. Prefill then becomes transfer-bound rather than on-demand. | Directly addresses the Qwen4/DeepSeek4 idle-time diagnosis. Caveat: our `ROCMINFER_RDNA2_COPY_STREAM=1` experiment was **slower** on this WDDM stack (20.8 vs 29.7 tok/s on Qwen4), and the ISA probe showed WDDM serializes concurrent copy/compute. We must measure full-layer preloading via the normal stream or re-test overlap with new evidence; do not assume overlap. |
| One shared global LRU expert cache across all layers | No per-layer static placement; cache follows the router's live working set. At equal capacity it beat static/prefill-updated placement in the paper's routing traces. | Our `WeightCache` still uses per-layer quotas/static profile pins; we already implemented the LLRU policy (`src/moe/llru_policy.*`) but have not wired it into a shared tier. FreeToken is additional motivation for the shared-tier work. |
| Bandwidth-adaptive miss split `q* = m * B_PCIe / B_Host` | For `m` missing experts, fill `q*` over PCIe and execute the rest in place on CPU; merge exactly. | Our `run_cpu_moe_share` exists but earlier was a net loss. With RX 6700 XT measured pinned H2D ~27.6 GB/s and Ryzen 5600X host bandwidth ~40-50 GB/s, `q*` would be roughly 0.55-0.7 of misses, so only a minority would run on CPU. Worth re-testing only on DeepSeek4/V4.1 where disk/PCIe dominates; not needed for DeepSeek2 which fits VRAM. |
| Fast bootstrap: build host pool in final layout before pinning | Avoids pinning/zeroing empty pages and then overwriting them. | Our dense/host caches allocate pinned buffers lazily and read directly into them; verify DeepSeek4 startup cost with a trace before changing. `ram_total=48 GB` means the 48.7 GB V4 expert pool cannot be fully host-resident alongside the 103 GiB V4.1 Engram table, so an elastic cache is still required. |
| Semantic-anchor recurrent-state checkpoints | Snapshot attention/recurrent state at tool-call/thinking boundaries so agent edits only re-prefill the suffix. | Future serving feature; requires prefix-state reuse infrastructure (Veltra has a similar prompt cache). Not needed for the single-request speed gates now. |
| AMD HIP Programming Guide: `__launch_bounds__(MAX_THREADS_PER_BLOCK, MIN_WARPS_PER_EU)` | The second parameter caps register usage to guarantee a target number of active warps per EU. | Our tiled kernels already use `__launch_bounds__` and `amdgpu_waves_per_eu(6, 8)` in places, but grouped MoE uses only `__launch_bounds__(256)`. This is a concrete experiment for the grouped MoE register/occupancy tradeoff (the NT=32 run regressed from register pressure). |

---

## Verdict: ordered, measurable plan

1. **Grouped MoE A16 NT=16/32** (`src/ops/ggml_ops.hip`,
   `src/runtime/gguf_runtime_impl.h`):
   - Change: extend `launch_grouped_gate_up_impl` and `launch_grouped_down` to
     NT=16/32; runtime estimates `max_count_launch` from average routes; env
     override `ROCMINFER_RDNA2_MOE_NT`.
   - Gate: ctest 16/16; DeepSeek2 p333 default vs NT=8 identical IDs; p29 default
     keeps NT=8; default only switches if median kernel time drops.
   - Status: implemented in the working tree, build/benchmark in flight; record
     the measured before/after before committing.
2. **MLA attention head-shared prefill kernel**:
   - Change: new kernel in `src/ops/ggml_ops.hip` (8 warps / 8 heads per block,
     double-buffered shared KV row); keep old kernel for decode until measured.
   - Gate: CPU reference/oracle for all heads and token counts; DeepSeek2 p333
     IDs match; prefill `mla_attention` time and end-to-end prefill improve.
3. **Dense Qwen decode / MLA absorb batching**:
   - Change: batch tokens in `mla_absorb_q4k_kernel`; profile and fix the top
     dense decode kernels on Qwen3.5-9B.
   - Gate: three-run medians, IDs match, prefill not regressed.
4. **A8 quant coverage and token-tile experiments**:
   - Change: add Q2_K/Q3_K CPU decoders to `tests/ops/test_matmul_oracles.cpp`;
     implement Q3_K (and Q2_K if LDS fits) in `matmul_i8_tiled64_kernel`; add a
     forced-64 env switch and measure 64 vs 128 before considering 256.
   - Gate: `matmul oracles PASS` at tokens=64/128 for every type; Qwen3.5-9B and
     Llama-1B IDs unchanged.
5. **DeepSeek4 / V4.1 loading and Engram**:
   - Change: traced startup + first token; verify Engram shard reads are
     on-demand; tune host cache and prefetch; report disk vs H2D vs kernel ms.
   - Gate: RC=0 and finite IDs on both artifacts; no full Engram-table copy.
6. **Documentation**:
   - Every accepted or rejected change goes into
     `docs/RDNA2_OPTIMIZATION_WORKLOG.md` with exact command lines, timings,
     IDs and the reason for acceptance/rejection.
