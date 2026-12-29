# Qwen3.5-35B-A3B prefill/decode diagnosis — where the issue is and what to rewrite

Evidence base: the user's measured trace (`%TEMP%\qwen35_35b_new_trace.jsonl`,
HEAD `4000fe4`, `--vram-mib 8000`), the dispatch matrix (`bench_quick5.log`), the cache-debug
run, direct inspection of `src/runtime/gguf_runtime_impl.h` and `src/ops/ggml_ops.hip`, and the
design docs (`docs/MOE_STREAMING_REDESIGN.md`, `docs/RDNA2_ISA_OPPORTUNITIES.md`).

> **The design is already written and the scaffolding is already built — it is just not
> wired in.** `docs/MOE_STREAMING_REDESIGN.md` §7–8 specifies an active-only, layer-major,
> non-blocking MoE execution tier. Components §8.1–8.5 are scaffolded in `src/moe/` and
> compiled (CMake globs `src/moe/*.cpp`), but referenced **only** by
> `tests/moe/test_moe_streaming.cpp` — **zero production call sites.** The three components
> that would actually replace the legacy path — §8.6 `moe_grouped_exec`, §8.7
> `moe_prefill_driver`, §8.8 `tiered_weight_cache` — **do not exist as files yet.** The
> runtime instead runs a completely separate legacy inline path (`WeightCache` +
> `run_grouped_moe_layer`/`run_grouped_moe_device`, 61 references in
> `gguf_runtime_impl.h`) with the per-layer D2H+sync+host-grouping that is 60% of decode wall
> and the blocking acquire that is 84% of cold decode. **There are two parallel
> implementations and the wrong one is live.** That is "the design not being followed."

Headline: **prefill and decode have two different killers, and neither is RoPE/norm/attention
or a memory-bandwidth wall.** Prefill is kernel-efficiency-bound. Decode is ~60% host-coupling
stall + ~40% the same kernel inefficiency.

> **This is an engine-wide problem, not a qwen35moe problem.** Both killers live in the
> shared runtime (`src/runtime/gguf_runtime_impl.h`) and shared ops (`src/ops/ggml_ops.hip`),
> reached by every MoE family through the same entry points. The 13-family smoke matrix proves
> it: dense families are fast (llama 1342/189, muse 17/18 tok/s); **every** MoE family is bad
> (qwen35moe 3.8/5.7, qwen3moe 1.8/3.2, qwen4exp 0.6/2.0, gemma4 6.3/8.8, flint 4.0/4.4,
> inkling2 4.7/6.8, deepseek2 3.3/9.8, deepseek4 3.3/1.3, laguna 4.8/5.5, k2 0.7/1.4). The
> qwen35moe numbers here are just the most thoroughly measured instance.
>
> The shared chokepoints (verified by grep, not assumption):
> - **One grouped-MoE entry pair** — `run_grouped_moe_layer` / `run_grouped_moe_device` in
>   `gguf_runtime_impl.h`, with **11 call sites** serving qwen35moe, qwen3moe, qwen4exp,
>   gemma4, inkling2, k2, laguna, deepseek2, deepseek4, deepseek_v41, flint.
> - **One grouped r2 kernel pair** — `grouped_gate_up_r2_kernel` / `grouped_down_r2_kernel`
>   in `ggml_ops.hip`, defined once, launched by the runtime for every family.
>   `docs/ENGINE_COMPARISON_DEBATE.md:161` already measured this across families: grouped
>   gate/up is the lowest-bandwidth MoE kernel for **every** family (gemma4 184, qwen35moe 197,
>   qwen3moe 216, qwen4 219, deepseek2 222 GB/s) vs down 254–333 and dense decode 271–348.
> - **One dispatch function** — `launch_matmul_type` in `ggml_ops.hip`, shared by all families.
> - **One weight cache** — `WeightCache` in `gguf_runtime_impl.h`, shared by all families.
>
> So fixing the four chokepoints below fixes every MoE family at once. Per-family tuning is
> the last 10%, not the first 90%.

---

## 1. The proof: wall time vs device kernel time

The trace only sums *kernel device time*. Comparing it to end-to-end wall time separates
"kernels are slow" from "the host starves the GPU."

| Workload | tok/s | wall/token | device kernels/token | **non-kernel stall/token** |
| --- | ---: | ---: | ---: | ---: |
| Prefill p12 (warm) | 151.5 | 6.6 ms/tok¹ | ~6.7 ms/tok | **~0** (kernel-bound) |
| Decode (warm, run2/3) | 33.1 | 30.2 ms | 11.8 ms | **18.4 ms = 61% of wall** |
| Decode (cold, run1) | 13.7 | 73.1 ms | 11.8 ms | **61.3 ms = 84% of wall** |

¹ Prefill wall = 12 tok / 151.5 tok/s × 1000 = 79 ms for the whole 12-token prompt; device
kernel sum for that pass = 80.4 ms. They match → **prefill is purely kernel-bound**; there is
no host stall to hide behind.

**Decode is the opposite:** only ~40% of wall time is GPU kernels. The other ~60% (and 84%
on a cold run) is the CPU blocking the GPU — route readback, sync, grouping, expert staging.
The 13.7→33 tok/s jump between run1 and run2/3 with identical IDs is the cache warming, i.e.
that 61% stall shrinks as experts go resident.

---

## 2. The proof: the grouped MoE kernels are not at the bandwidth wall

Effective bandwidth from the trace (bytes read / device ms):

| Kernel | Prefill GB/s | Decode GB/s |
| --- | ---: | ---: |
| `grouped_moe_gate_up_silu_r2_kernel` MXFP4 | **61.6** | **65.8** |
| `grouped_moe_down_r2_kernel` MXFP4 | **73.2** | **76.3** |
| `matmul_decode_kernel` MXFP4 (dense) | 74.2 | 141.5 |
| `matmul_decode_kernel` Q6_K (dense) | 120.4 | **334.8** |
| `matmul_decode_kernel` Q5_K (dense) | 119.1 | **281.0** |
| `matmul_f32_rowblock_kernel` | — | **265.7** |

The RX 6700 XT is a 384 GB/s part. The dense Q5_K/Q6_K/F32 decode kernels already sustain
**265–335 GB/s** on this exact GPU. The grouped MoE r2 kernels run at **61–76 GB/s — about
one quarter of the ceiling the same hardware already reaches.** This is not a memory wall; it
is a kernel-efficiency problem specific to the grouped MoE r2 path.

And grouped MoE is the dominant cost: **68.2% of prefill device time, 51.6% of decode device
time.** So both prefill (kernel-bound) and the kernel portion of decode are owned by kernels
that are 4× slower than they should be.

---

## 3. Root cause A — per-layer host route round-trip (decode's #1 killer, ~60% of decode wall)

`qwen35moe_forward_chunk` (`src/runtime/gguf_runtime_impl.h`) does this on **every one of the
40 layers**:

```
router linear -> route_topk (device)
   -> D2H copy of route IDs + weights
   -> stream.synchronize()              <-- GPU waits for CPU, 40x per layer-pass
   -> host counts / CSR offsets / grouped IDs
   -> H2D grouped routes
   -> run_grouped_moe_layer (or per-expert fallback)
```

That is 40 D2H+sync+H2D round-trips per layer-pass. At decode (T=1–4) the kernel work per
layer is ~0.2 ms but the sync+grouping stall is ~0.3 ms — so the GPU sits idle behind the CPU
for most of the layer. This single pattern is the ~18 ms/token non-kernel stall.

A device-routed path already exists (`run_grouped_moe_device` with `moe_group_routes` /
`moe_build_device_jobs`, ~7919–8270) but is **not the default** for `qwen35moe`, and the
grouped r2 kernels already accept device-resident `counts` / `slot_offsets` / `w_ptrs`.
hipCUB/rocPRIM (device scan/histogram/radix-select) is already a declared dependency. The
plumbing to remove the sync is mostly present; it is just not wired as the default and the
host path is.

---

## 4. Root cause B — grouped MoE r2 kernel decode overhead (prefill's #1 killer, decode's #2)

The block-32 (MXFP4) path of `grouped_gate_up_r2_kernel` does, per 256-K group:

1. `__syncthreads()` ×2 (stage NT activations into LDS)
2. `decode32_sub8` **4 times per warp** (gate row0, up row0, gate row1, up row1) — each does
   scalar `nvfp4_e2m1` in **FP32**, then
3. `__floats2half2_rn` to convert each pair back to `__half2`, then
4. NT × 4 `__builtin_amdgcn_fdot2` per row.

For **decode, NT=1** (see `launch_grouped_gate_up_impl` NT selection: `max_count <= 1 → NT=1`).
So per 256-K group, each warp does 32 scalar E2M1 FP32 decodes + 8 half2 conversions + only
**8 `fdot2`**. The decode-and-convert overhead dwarfs the useful dot work, and the weight is
reused once. **The kernel is decode-overhead-bound, not memory-bound** — exactly why it sits
at 1/4 of the streaming ceiling while the dense decode kernel (which decodes once and streams)
sits at the ceiling.

The same FP32→half2 round-trip throttles the block-256 path and `matmul_tile64x128_f16_kernel`
for MXFP4.

The E2M1 codebook is only 8 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} × 2 signs = 16 entries,
and the E8M0 scale is a power of two constructible directly as a half. So the decode can be a
**register-resident 16-entry `__half2` LUT indexed by the 4-bit code, scaled by a half
E8M0**, feeding `fdot2` with no FP32 intermediary and no per-value conversion call. That is
the single highest-leverage kernel change.

---

## 5. Root cause C — expert staging blocks the forward thread (decode cold-start, ~84% of cold wall)

`run_grouped_moe_layer` calls `cache->acquire()` per batch (`gguf_runtime_impl.h:2292–2665`).
On a VRAM miss with no host hit, `acquire` does disk read + conversion + H2D **on the forward
thread** — the GPU is idle. The prefetch workers + 16-slot ring + host tier exist but the
forward loop does not issue `prefetch_experts_async` early enough or wait lazily on slot
events, so staging does not overlap the preceding layer's attention/MoE. `PrefillStager`
(`src/moe/prefill_stager.*`) was written to fix exactly this but **has zero runtime call
sites** and uses an `ExpertStore` interface while production uses `WeightCache`. The
cache-debug run confirms the cost: 3018 distinct experts read once (5.33 GB) before the
measured pass — i.e. the entire first pass is staging-bound.

---

## 6. What is NOT the issue (so we stop rewriting the wrong things)

- **RoPE** (0.024 ms prefill / 0.081 ms decode), **RMSNorm** (0.083 / 0.279 ms), **attention**
  (0.073 / 0.427 ms), **GDN** (1.339 / 1.128 ms). Combined <2% of device time. The trace
  directly contradicts "rewrite RoPE/norm/attention first."
- **Memory bandwidth wall.** The dense kernels hit 265–335 GB/s on this card. The card is not
  the limit; the grouped MoE kernels are.
- **tile4s / Q4_K multirow / global A8 / broad ROCMINFER_RDNA2_COPY_STREAM.** All measured
  neutral-or-worse and reverted (see Errors & Dead Ends). Do not retry blindly.

---

## 7. Rewrite priority (ordered by measured impact)

| # | Target | Files | Kills | Design-doc § | Status |
| --- | --- | --- | --- | --- | --- |
| **P1** | **Active-only device-routed grouped executor.** Build `counts`/`slot_offsets`/grouped `w_ptrs` on device (hipCUB histogram+scan); delete the per-layer D2H+`synchronize()`+H2D+host-grouping. The grouped r2 kernels already consume device-resident tables. | `gguf_runtime_impl.h` `qwen35moe_forward_chunk`, `run_grouped_moe_device`; new `src/moe/moe_grouped_exec.{h,hip}` | decode ~60% wall stall (all MoE families) | §8.5 (built) + §8.6 | §8.5 scaffolded/test-only; §8.6 implemented in `src/moe/moe_grouped_exec.{h,cpp}` and wired through `run_grouped_moe_layer`/`run_grouped_moe_device` + the optimistic resident qwen35moe path |
| **P2** | **Rewrite the MXFP4 grouped r2 inner loop to direct FP16 E2M1 decode + half E8M0 scale, no FP32 intermediary.** `fdot2` (`V_DOT2_F32_F16`, 2.06× FMA) is currently used only in dense ternary kernels, never in grouped MoE. Apply to `grouped_gate_up_r2_kernel` / `grouped_down_r2_kernel` block-32 path and the block-256 path; mirror in `matmul_decode_kernel` MXFP4 and `matmul_tile64x128_f16_kernel`. | `ggml_ops.hip`, `ggml_quant.cuh` | prefill 68% / decode kernel 52% → toward 5.45 TFLOPs ceiling (all MXFP4/NVFP4 families) | §8.6 fused gate+up; ISA doc §"on the table" | implemented in grouped gate/up, grouped down and the 64×128 FP16 tile; dense `matmul_decode_kernel` MXFP4 still on the FP32 decode path |
| **P3** | **Non-blocking expert residency + staging wired in.** `acquire` waits lazily on a slot event, never a sync; `prefetch_experts_async(layer+1)` issued at layer N start. Adopt `prefill_stager`/`expert_residency`/`tiered_weight_cache` to replace inline `WeightCache`. **WDDM caveat:** concurrent copy/compute streams do not overlap on this stack (measured), so the lever is residency hits (fewer bytes/copies), not more streams. | `gguf_runtime_impl.h` WeightCache; new `src/moe/tiered_weight_cache.{h,cpp}`; wire `src/moe/{prefill_stager,expert_residency,expert_store}` | decode cold-start 84%→warm stall; first-pass prefill (all families) | §8.3/8.4 (built) + §8.8 | §8.3/8.4 scaffolded/test-only; §8.8 not written |
| **P4** | **Dense MXFP4 small-N dispatch.** `matmul_decode_kernel` MXFP4 = 14.3 ms = 17.8% of prefill; rows=512 launches only 8 workgroups on 40 CUs. Add a split-K or wider-tile small-N MXFP4 kernel. | `ggml_ops.hip`, `launch_matmul_type` | prefill dense 17.8% (all families) | ISA doc §3 | not written |
| **P5** | **Correctness + test integrity first.** C1 Inkling2 device-routed pair-scale order; C2 DeepSeek-V4.1 ignored SwiGLU clamps; C3 IQ2_XS/IQ3_XXS grouped INT8 route truncation >48; C4 `non_causal` propagation. Fix the Release-`assert` in `test_moe_streaming.cpp` and the `_TILE2_PREFILL` vs `_NO_TILE2_PREFILL` env mismatch in `test_quant_coverage.cpp`. | per review line refs | unblocks trustworthy gating for P1–P4 | — | **done** in `4000fe4` |

P1 and P2 are independent and together address **>80% of both prefill and decode wall time**
across every MoE family. P1 alone should move decode from ~33 tok/s toward the kernel ceiling
(~85 tok/s if the 11.8 ms device/token were the only cost); P2 then raises that ceiling by
~2–3× on the grouped MoE fraction. P3 closes the cold-start gap. P4 trims the remaining
prefill dense cost. **Every one of P1–P4 is already specified in `MOE_STREAMING_REDESIGN.md`
§8 / `RDNA2_ISA_OPPORTUNITIES.md`; the work is implement-and-wire, not redesign.**

---

## 8. One-line verdict

Not "no fast kernels" and not "memory bound": the runtime couples the GPU to the CPU per layer
(decode, every MoE family), and the single shared grouped-MoE MXFP4 kernel burns cycles on a
scalar FP32 E2M1 decode instead of streaming weights (prefill + decode kernel time, every MoE
family). The fix is four shared-engine chokepoints, not per-family rewrites.
