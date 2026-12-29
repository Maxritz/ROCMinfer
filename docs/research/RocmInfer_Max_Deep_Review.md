# RocmInfer-Max: deep source review

**Reviewed snapshot:** `RocmInfer-Max(2).zip`  
**Review date:** 27 December 2026  
**Target documented by the repository:** RX 6700 XT, `gfx1031`, 12 GB VRAM, Windows 11 WDDM, HIP 7.18  
**Review type:** Static source review plus examination of the benchmark and optimisation records shipped in the archive.

## Executive verdict

The engine is not failing for one reason. It has several independent problems which reinforce one another:

1. **The expert-weight path is still demand-driven and can block the forward thread.** A cache miss can require disk reads, optional CPU requantisation, and an H2D upload before the next operation can proceed. Background prefetch exists, but a late or missed prefetch falls back to this synchronous path.
2. **MoE execution remains host-coupled.** Several family paths bring route IDs, route weights or route counts back to the CPU, synchronise, sort/group routes, then upload grouping metadata. This inserts serial work into every layer where it is used. Qwen4's single-token path even busy-waits on a route event.
3. **The matrix dispatcher has large format/shape holes.** Some quantisation families have useful prefill tiles, some are forced through decode-range kernels for every prompt size, and the Block32 path has only one generic multi-token tile choice. Decode multirow coverage is also narrow and deliberately avoids some formats because measured attempts regressed.
4. **The test suite can report success while important checks are not executing.** The default single-configuration CMake build is Release, while `test_moe_streaming` relies on `assert`, including assertions containing the operations being tested. A separate quantisation coverage test is a hand-maintained table that marks almost every registered type as supported without interrogating production dispatch.
5. **There are real correctness defects, not just performance shortcomings.** I found two strong metadata/indexing defects and one conditional route-truncation defect. There is also a latent non-causal attention dispatch defect for paths that do not propagate the `non_causal` argument.
6. **The profiling data is not yet good enough to drive a full redesign confidently.** It shows a large gap between kernel time and the measured execution span, but does not independently time file reads, CPU conversion, H2D transfers, queueing and synchronisation. Kernel byte estimates are not a substitute for measured transfer time.

This is not a verdict that every kernel is bad. The bundled benchmarks show that the simple Llama 1B path is around llama.cpp parity, and that some long-prompt prefill cases are competitive. The failures are concentrated in particular formats, shapes, MoE execution modes and streaming workloads. That unevenness is itself important: **the dispatcher is not selecting a consistently good path for each workload.**

## Scope and confidence

I inspected the current source in the ZIP, including the shared runtime, HIP operations, quantisation dispatch, expert cache, mapped-file I/O, tracing, family-specific forward code, tests, benchmark tables and the RDNA2 worklog.

I did **not** compile the project, execute HIP kernels, or run model benchmarks in this review. The correctness findings below are source-level findings. Where the trigger depends on an environment setting, model metadata or route distribution, I state that condition explicitly. Performance conclusions are based on the measurements recorded in the archive, not newly executed benchmarks.

## Critical correctness findings

### C1. Inkling2 device-routed MoE indexes pair scales in the wrong order

**Severity: P0 correctness**  
**Confidence: high**  
**Files:**
- `src/ops/inkling2_ops.hip:489-532`
- `src/runtime/gguf_runtime_impl.h:16071-16099`
- `src/ops/ggml_ops.hip:11320-11359`
- `src/ops/ggml_ops.hip:12110-12118`
- Host fallback comparison: `src/runtime/gguf_runtime_impl.h:16125-16176`

The Inkling2 route kernel writes `pair_scale[idx]` with `idx = token * top_k + k`. That is **token-major route order**. It writes the scale selected from `gu_scale[expert]` for that route.

The device MoE path then calls `run_grouped_moe_device(...)` and passes the original `ink_pair_scale_dev` directly at `gguf_runtime_impl.h:16091-16098`. That function groups routes by expert. The grouped gate/up kernel uses `route_base = slot_offsets[expert]` and reads `pair_scale[route_base]` at `ggml_ops.hip:12113`.

Those are different index spaces:

- `pair_scale[]` is still in the original token-major route order.
- `route_base` is an offset into the expert-major grouped route array.

The host fallback explicitly fixes this ordering: it builds `grouped_ps[slot] = r_ps[idx]` at `gguf_runtime_impl.h:16143-16152`, uploads that grouped array, and passes it to `run_grouped_moe_layer` at `16168-16176`. The device fast path bypasses this reorder.

**Likely impact:** Inkling2 device-routed outputs can use a different expert's scale for a grouped route. It may appear correct when scales are all equal or when the route ordering happens to line up, which makes this a particularly dangerous data-dependent defect.

**Fix:** Do not pass the token-major pair-scale vector to a kernel that indexes it by grouped route position. Either:

1. generate a grouped pair-scale buffer in the device route-grouping kernel, using the exact same destination slot as the grouped token/weight; or
2. represent the scale as an expert-indexed vector and have the grouped kernel read `gu_scale[expert]`, if the model's semantics guarantee one scale per expert.

The second option is likely simpler because `route_kernel` currently selects `gu_scale[e]`, so the scale appears expert-constant.

**Required retest:** Construct a tiny Inkling2 case with at least three tokens, several experts, deliberately different `gu_scale[e]` values, and a route order that differs from expert-sorted order. Compare the device path against the host grouped fallback and a CPU oracle. Compare intermediate gate/up activations as well as final logits. Run both cold and warm expert residency.

### C2. DeepSeek-V4.1 loads per-layer and shared-expert SwiGLU limits, then ignores them

**Severity: P0 correctness when non-uniform clamp metadata is present**  
**Confidence: high**  
**Files:**
- `src/families/deepseek_v41/forward.cpp:52-82, 278-288`
- `src/runtime/gguf_runtime_impl.h:17122-17127, 17144-17147, 17158-17164`

The family loader supports scalar or array metadata for `deepseek41.swiglu_clamp_exp` and `deepseek41.swiglu_clamp_shexp`. It stores the per-layer values in `DeepSeek41Layer::swiglu_limit` and `swiglu_limit_shexp`.

The runtime does not use those layer fields in the DeepSeek41 execution block. It passes `c.swiglu_limit`, which is initialised from `c.swiglu_limits.front()`, to the grouped MoE path, the per-expert fallback and the shared-expert path. It also uses the routed clamp for the shared expert, despite loading a separate shared-expert clamp array.

**Likely impact:** Any model with layer-varying clamp arrays, or a distinct shared-expert clamp, gets the wrong activation clipping. If the model stores only one scalar value and both limits are identical, this bug is masked.

**Fix:** Use the current layer's `w.swiglu_limit` for routed experts and `w.swiglu_limit_shexp` for the shared expert. Ensure the grouped and fallback paths receive the same layer-specific value. Do not silently collapse array metadata to the first element.

**Required retest:** A synthetic GGUF metadata fixture with different clamp values on at least two layers and a distinct shared-expert clamp. Compare grouped and non-grouped MoE outputs against an independent CPU implementation.

### C3. IQ2_XS / IQ3_XXS grouped INT8 gate/up can truncate expert route counts above 48

**Severity: P0 correctness when the specialised path is enabled and a count exceeds 48**  
**Confidence: high for the conditional path**  
**Files:**
- `src/runtime/gguf_runtime_impl.h:7924-7926, 7955-7964, 8018-8022`
- `src/ops/ggml_ops.hip:10794-10817, 11088-11110, 15664-15688, 15722-15755`

For grouped prefill, the runtime sets `max_count_launch = 48` regardless of the actual maximum per-expert route count. The IQ2_XS/IQ3_XXS specialised tiled INT8 gate/up launch computes its Z grid from that maximum. The kernel uses `LoopTiles=false`; after processing its first tile it breaks. Consequently, if an expert has more than 48 routed rows in the current batch, rows after the first 48 are not computed by this kernel.

This is conditional. It requires the MoE A8/DOT4 path to be enabled, the type to take the IQ2_XS/IQ3_XXS special tiled path, and at least one expert to receive more than 48 routes in that batch. It is plausible for sufficiently long prompts or strongly concentrated routing, but I have not seen a trace proving that the current user's normal test prompts hit it.

The IQ4_NL grouped down path has a separate `loop_tiles` option and is not the same defect. Do not generalise this finding to all grouped down kernels.

**Fix:** Make the gate/up kernel loop over all route tiles, or supply a correct launch grid and maximum count derived from actual counts. The cleanest kernel design is to have each Z block process one route tile and not rely on a fixed per-expert cap.

**Required retest:** Force this kernel path with per-expert counts of 47, 48, 49, 96 and 97. Fill the output with a sentinel before launch and verify every expected output row is written. Compare against A16 grouped MoE and the CPU oracle. Include skewed routing, not only uniform random routes.

### C4. Non-causal attention is not propagated through every dispatch branch

**Severity: P1 latent correctness**  
**Confidence: high in the dispatcher; model impact depends on caller geometry**  
**Files:** `src/ops/ggml_ops.hip:16798-16950`; live non-causal caller `src/runtime/gguf_runtime_impl.h:9079-9084`.

`attention_gqa_f32` accepts a `non_causal` argument. The grouped kernel and the main query-tiled prefill kernel receive it. However:

- the BF16 split-KV launch does not receive it;
- the second `attention_gqa_tile_kernel` branch does not receive it;
- the final fixed/generic fallback kernels do not receive it.

The DFlash caller explicitly passes `non_causal=true` at `gguf_runtime_impl.h:9079-9084`. Therefore the API's non-causal contract is not honoured for every supported shape and branch.

For a single decode token, this may not change the result because there are no future tokens in the current sequence. For multi-token chunks, causal masking can change which tokens attend to one another, so the path is potentially semantically wrong when a DFlash shape takes one of the branches that ignores the flag.

**Fix:** Thread `non_causal` through every attention kernel and dispatch wrapper. If a kernel cannot support it, reject that dispatch and use a correct fallback rather than silently changing semantics.

**Required retest:** Add oracle tests for `non_causal=false` and `true` across split-KV, grouped, query-tiled, small-head-dimension tiled and generic fallback paths. Use multi-token chunks, not only T=1.

## Major performance findings

### P1. Expert cache misses still block the forward thread on I/O, conversion and H2D

**Severity: P1 systemic performance**  
**Files:**
- `src/runtime/gguf_runtime_impl.h:2292-2339`
- `src/runtime/gguf_runtime_impl.h:2438-2475, 2551-2622, 2625-2665`
- `src/artifact/mapped_file.cpp:237-240, 258-361, 422-452`

There is background expert prefetch, including worker threads and a bounded prefetch ring. That is useful, and it must not be ignored. The problem is the miss path when prefetch has not completed or an expert was not predicted.

On a demand miss, `load_expert_vram()` calls `read_expert_into_host_slot()` or `load_via_staging()` before it returns. Those paths read the expert's gate/up/down planes, may convert Q4_K to the native layout, may requantise stored weights on the CPU in chunks of 4,096 elements, and then enqueue the H2D copy. The caller cannot use the expert pointer until this synchronous preparation path has progressed far enough.

`read_planes_into()` does overlap plain 2-3 plane reads using `MappedFiles::read_batch`, which is a good optimisation. But `read_batch` waits for every pending overlapped read before returning. It is synchronous batching, not an asynchronous future that lets the forward pass continue while storage completes. Requantisation/native conversion also falls back to per-plane reads and CPU conversion.

The worklog's Qwen4 Task A trace is the clearest evidence of the scale of the problem:

- 3,864-token prompt;
- 92.10 GB recorded H2D bytes;
- 36.66 seconds measured span versus 13.36 seconds summed kernel time;
- 23.30 seconds of gaps between recorded kernels;
- grouped MoE and matrix kernels still take material time, but attention was no longer the dominant remaining cost.

Do not interpret the 23.30 seconds as a proven disk-only time. The trace does not separately time file I/O, CPU requantisation, copy duration, host scheduling and queue wait. It proves a large non-kernel gap, not a precise decomposition of that gap.

**Fix direction:** The current cache should become the one source of truth for a true layer-ahead streaming pipeline. Publish the next layer's expert set early, read it in bounded batches, convert it off the critical forward thread where required, stage it into pinned host slots, and enqueue H2D early enough to overlap current-layer compute. A demand miss should be a measured fallback, not the normal mechanism by which a layer becomes runnable.

Do not simply turn on `ROCMINFER_RDNA2_COPY_STREAM`. The existing worklog has recorded configurations where the copy-stream path was slower. The fix is a correct producer/consumer schedule with useful overlap, not merely a second stream.

### P2. There are two expert-streaming architectures, but the newer one is not wired into the runtime

**Files:**
- `src/moe/prefill_stager.h:19-49`
- `src/moe/prefill_stager.cpp:99-160`
- Runtime call sites: none found outside the stager's own implementation/header.

`PrefillStager` describes a sensible event-gated ring: worker threads read experts, a copy stream uploads them, the compute stream waits on the ready event and records a consumed event before slot reuse. But the current runtime does not call it. It is also built around `ExpertStore`, while the actual forward path uses the separate `WeightCache` implementation in `gguf_runtime_impl.h`.

This creates parallel concepts for expert residency, staging, host buffers and lifecycle. It is architectural dead weight until integrated. More importantly, improving `PrefillStager` in isolation will not improve model throughput while real model forwards continue to call `WeightCache`.

**Fix:** Choose one owner for expert I/O and residency. Either integrate the stager into the existing `WeightCache` so that actual `acquire()` paths use it, or remove/retire it until the integration is ready. Do not build a third expert cache.

### P1. MoE route handling still performs CPU round-trips at layer granularity

**Files / examples:**
- `src/runtime/gguf_runtime_impl.h:13587-13614` Qwen4 single-token route transfer and busy-wait
- `src/runtime/gguf_runtime_impl.h:16084-16124` Inkling2 host fallback route transfer
- `src/runtime/gguf_runtime_impl.h:17075-17155` DeepSeek41 host route grouping and expert execution
- `src/runtime/gguf_runtime_impl.h:7839-7862` contains a route-histogram D2H/synchronise helper, but it currently has no call sites, so it is dead code rather than evidence of a live stall

The engine does have device-side route grouping. That is good. It is not the universal execution path, and several family paths still transfer route IDs/weights/counts to the CPU, synchronise, sort or group them, and upload grouping arrays.

Qwen4 T=1 copies route IDs and weights to pinned host memory, records an event, then spins until it is ready. DeepSeek41 copies route metadata to the host, builds counts/offsets and token-route mappings, then uploads grouped data. Inkling2 also has a host fallback with a full stream synchronisation.

These operations are serial in the decode loop. In decode, an extra CPU decision per layer is particularly expensive because each token already traverses every layer sequentially. In prefill, synchronising once per layer blocks overlap between layers and data delivery.

**Fix direction:** Keep route selection, route histogramming, grouping and token-slot mapping device-resident where the active expert set is already resident. Where CPU scheduling is unavoidable because expert residency is a host-managed decision, move the synchronisation to a single explicit planning boundary and overlap the plan with earlier-layer compute. Do not read route counts back just to recreate structures that can be generated on the GPU.

### P2. Qwen4 T=1 expert pins are released immediately after enqueue, without the prefill path's completion event

**Severity: P2 conditional resource-lifetime hazard, not a proven default-path race**  
**File:** `src/runtime/gguf_runtime_impl.h:13561-13567, 13680-13710, 13790-13799`.

The Qwen4 prefill window path explicitly records `moe_window_done_event_` after the grouped kernels and documents that expert slots must remain pinned until the kernels and reduction have completed. The T=1 fast path acquires and pins each expert, enqueues gate/up, down and reduce kernels, then calls `unpin_expert()` immediately on the host at line 13798. It does not record the same completion event before releasing those pins.

This is not enough by itself to prove corruption in the default same-stream path: later copies queued on the same compute stream may remain ordered after the current kernels. The risk becomes more important when slot reuse and the optional independent copy stream are involved, because host-side unpinning is not itself a GPU-consumption fence.

**Fix / validation:** Make pin retirement event-based for every path. Record the last-use event after the final kernel referencing the slot and permit eviction/reuse only after that event completes. Stress the T=1 route with forced cache pressure, slot reuse, copy-stream enabled and disabled, and verify deterministic logits. Keep the copy-stream option off by default until this test demonstrates safe overlap and a throughput benefit.

### P1. The generic `linear()` expert path bypasses the dense A8 route

**Files:** `src/runtime/gguf_runtime_impl.h:7016-7046`; grouped MoE A8 selection at `7955-7964`.

At the beginning of `linear()`, an `expert_key >= 0` branch acquires the expert slice, calls `ops::ggml::matmul_f32`, then returns. The dense A8 candidate selection follows after that return. So an expert projection using the generic `linear()` route cannot reach the dense A8 activation quantisation and INT8 GEMM path.

There is a separate A8 route inside `run_grouped_moe_device`, but it is only selected for supported activation modes, types, workspace and policy. It is not equivalent to making all expert projections A8-capable.

This creates a fragmented situation: dense projections may use A8 while many expert projections remain on A16. This is especially costly for models where MoE gate/up/down are a large fraction of the forward pass.

**Fix direction:** Add a per-family/per-type/per-shape grouped expert policy, rather than globally enabling A8. The worklog records a DeepSeek2 A8 MoE experiment that diverged in token IDs and a Qwen35 A8 configuration that was slower. Preserve the A16 oracle path and require exact or explicitly bounded numerical comparison before enabling any A8 route.

### P1. Prefill dispatch is missing useful kernels for entire quantisation families

**File:** `src/ops/ggml_ops.hip:3422-3695`.

The current dispatch has materially different behaviour by type family:

| Type family | Current multi-token behaviour | Problem |
|---|---|---|
| Block256 | Several prefill paths: FP16-dot2 tile, 32x128, 8_128, tile2 and fallback chunks | Most developed path, but thresholds are shape heuristics and still need per-type measurement. |
| Block32 | For aligned M>8, always `matmul_tile4s`; M<=8 or row-gather uses decode ranges | Only one general prefill tile. Previous worklog experiment showed tile4s could regress MXFP4 and Q8_0, so it is not safe to assume this is a good path. |
| Block64 / Block128 | Always `launch_decode_range`, even for long prompts | No multi-token weight-reuse GEMM path in this dispatcher. This is a clear prefill coverage hole. |
| Dense F32/F16/BF16 | FP16-operand 64x128 dot2 tile when M>8 and K aligned | Can be very wasteful for small prompts because the tile computes padded token rows. |
| Other formats | A 32-token tile for full groups and decode kernels for tails | Tail and shape policy is generic rather than per-format. |

The Qwen4 task trace shows 816 launches of `matmul_tile64x128_f16_kernel`, with roughly 4.21 seconds of kernel time. Muse's 12-token prefill trace shows nearly the entire prefill matrix time in the 64x128 FP16 tile, doing padded work. The benchmark log reports Muse p12 prefill at 47.3 tok/s versus 99.27 for llama.cpp, while p333 is essentially competitive. This is a classic tile-utilisation problem: performance changes dramatically with M.

The prior rejected block32 tile4s experiment is important evidence: for one Qwen35/MXFP4 case, linear time increased from 47.93 ms to 69.93 ms; Q8_0 linear time increased from 2.90 ms to 5.39 ms; end-to-end prefill fell from 80.9 to 64.8 tok/s. Do not respond to this finding by enabling `tile4s` more broadly. It already is the Block32 default, and its results are type/shape dependent.

**Fix direction:** Build a real dispatch table keyed by `(quant type, M, K, N, gather/non-gather, activation layout)`. Add a Block64/128 prefill kernel family. Add a Block32 tile family that is distinct from the failed tile4s path. Use the same correctness oracle for every dispatch variant. Track padding ratio, weight bytes read, LDS bytes, occupancy and effective bandwidth.

### P1. Decode multirow specialisation is too narrow and the fallback still dominates many shapes

**File:** `src/ops/ggml_ops.hip:3442-3520`.

The dispatcher has a multirow-NT route for selected Block256 types for batches of 1-8 tokens. Q5_K and Q6_K have a few exact-shape multirow exceptions for T=1. The source explicitly records that extending the Q4_K multirow path reduced Qwen35 decode from 48.8 to 43.8 tok/s and was reverted. That is a correct decision, but it shows why no single multirow strategy can be applied across the quantisation formats.

The general decode-range route still selects a small NT (up to 8), with a split path for output rows below 1024 and a different path for larger row counts. Many of the current quant formats lack a proven multirow decode kernel. The Muse trace, for example, attributes 326.83 ms of 346.0 ms decode-device time to `matmul_decode_kernel` across six steps. This corresponds to roughly 54.5 ms per generated token in that trace. Its measured read estimate was about 10.7 GB per decode token at approximately 196 GB/s.

This does not automatically mean that the kernel has poor bandwidth. It may be close to the useful bandwidth limit for the data it is being asked to read. The bigger questions are whether the model requires those bytes to be read again for every token, whether the current cache residency strategy is optimal, whether expert and dense projections are being fused/combined effectively, and whether alternative multirow or matrix-vector forms improve occupancy without increasing register pressure.

**Fix direction:** Measure each quant family at T=1,2,4,8 and at realistic output sizes. Do not enable a multirow kernel just because it reduces weight reads on paper. It must beat the existing kernel on gfx1031 and preserve the required output semantics. Treat Q4_K, Q5_K, Q6_K, IQ2, IQ3, MXFP4 and Q8_0 as separate tuning problems.

### P1. The attention dispatcher has good kernels, but the coverage is not uniform across KV formats

**File:** `src/ops/ggml_ops.hip:16798-16950`, plus family-specific attention functions throughout `src/ops`.

The generic BF16 GQA path has a query-tiled prefill kernel for supported head dimensions and Q/KV ratios. There are also grouped decode and smaller query-tiled paths. However, this does not mean every family uses that path. Several model families have their own KV representations or attention mechanisms, including INT8 KV, QSA, MLA, sink attention and other specialised formats. Each has its own kernel and tiling behaviour.

The Qwen4 worklog shows why attention should not be blamed indiscriminately: grouped INT8 attention improved one kernel from 899.2 ms to 263.7 ms over the trace, and the remaining Qwen4 gap was largely elsewhere. In contrast, attention formats with no query-token tiling remain potential long-prompt bottlenecks on their own workloads.

**Fix direction:** Create a family/KV-format attention matrix with query tile size, key tile size, KV reuse, cache format, causal mode and effective bandwidth. Only add attention kernels where the trace shows attention is material. The Qwen4 trace does not justify spending the next optimisation cycle on attention.

## Profiling and test infrastructure defects

### P1. Trace output shows gaps but cannot explain the gaps precisely

**File:** `src/core/trace.cpp:153-180, 266-293, 458-479`.

The trace records operation/kernel boundaries and transfer byte counts. `note_sync` records a timestamp, and `note_transfer` records transfer direction/bytes, but transfer elapsed time is not independently measured. The trace resolver performs stream synchronisation to resolve pending kernel slots. At finish, operation byte counts may be replaced with aggregate kernel byte estimates.

Therefore, the Qwen4 result that shows 23.3 seconds between recorded kernels is an important warning, but it does not tell us exactly how much time was spent in:

- storage read wait;
- host-side conversion/requantisation;
- pinned-host buffer acquisition;
- H2D transfer duration;
- route readback and CPU grouping;
- HIP enqueue/driver delay;
- event or stream wait;
- allocator or cache-management work.

Tracing also changes performance. The worklog's Qwen4 clean no-trace median prefill is 137.9 tok/s, while the trace-enabled run was 99.0 tok/s. Treat traced runs as diagnostic evidence, not as comparable throughput measurements.

**Fix:** Add host-span timers around file read, CPU conversion, cache lookup/eviction, route planning and wait. Measure H2D and D2H with HIP events on the actual streams, and report queue wait separately. Keep tracing overhead calibrated and publish a no-trace throughput result alongside every trace.

### P0 test-quality defect. Release builds compile away `assert` checks in the MoE streaming test

**Files:** `CMakeLists.txt:35-37, 391-396`; `tests/moe/test_moe_streaming.cpp:7-10, 32-105`.

When no build type is supplied for a single-configuration generator, CMake forces `CMAKE_BUILD_TYPE=Release`. In Release, `NDEBUG` disables ordinary C/C++ `assert` expressions. The MoE streaming test uses `assert` for its checks, and some tested operations occur inside the assertion itself, such as `assert(cache.acquire(0, 0) == 0)`.

That means those acquire calls can disappear entirely from a Release test binary. The test can print its success line without having executed the behaviour it appears to verify. A 19/19 CTest pass is therefore not sufficient proof that this component works.

**Fix:** Replace `assert` with an always-active `CHECK`/`REQUIRE` helper or a test framework. Never put side effects inside an assertion. Add a build-time check that makes test targets keep assertions active if the project continues to use them.

### P1 test-quality defect. Quantisation coverage is a static declaration, not a production dispatch test

**File:** `tests/ops/test_quant_coverage.cpp:1-75`.

The test labels itself as an operation coverage contract, but `coverage()` is a manually maintained switch table. Almost every registered type returns `{true, true, true, true, true}`. The test does not call the production matmul dispatcher, row dequantisation, gather dequantisation, fused MoE or grouped MoE selection. It cannot detect a missing kernel switch case or an unsupported shape.

The test therefore verifies that its own table says the types are supported, not that the runtime can execute those operations.

**Fix:** Add production-dispatch tests that request the operation for each registered format and shape, verify that the selected kernel ID is expected, run an oracle comparison, and verify that unsupported combinations reject cleanly instead of silently falling back to an unrelated path.

### P2. A test sets an environment variable the dispatcher does not read

**Files:** `tests/ops/test_matmul_oracles.cpp:1106-1122`; `src/ops/ggml_ops.hip:3643-3649`.

The test sets and clears `ROCMINFER_RDNA2_TILE2_PREFILL`. The dispatcher checks `ROCMINFER_RDNA2_NO_TILE2_PREFILL`; it does not read the variable set by the test. The default path may still pick tile2 for the tested shape, but the environment variable does not explicitly select or force that route. The test's stated route control is therefore ineffective.

**Fix:** Replace environment-driven dispatch tests with an explicit `KernelPolicy` or test-only dispatcher argument. If environment variables remain, centralise their names and test every one against the actual parser.

## Architecture and maintainability problems

### The shared runtime is too monolithic

`src/runtime/gguf_runtime_impl.h` is over 21,000 lines. It contains shared runtime behaviour, cache management, route planning, family dispatch and many family-specific forward branches. `src/ops/ggml_ops.hip` is over 19,000 lines and combines quantisation kernels, grouped MoE kernels, attention kernels and dispatch wrappers.

This structure makes it difficult to reason about a change's effect on all families. It also encourages runtime policy decisions to be embedded inside hot code. The Inkling2 and DeepSeek41 issues above are examples of how family metadata can be loaded correctly and then ignored by a shared execution path.

**Fix:** Do not start with a wholesale rewrite. Extract stable interfaces in stages:

1. `WeightCache` and expert residency contract;
2. route plan representation and device/host boundary;
3. per-family execution adapters;
4. matrix/attention kernel policy and dispatch;
5. trace/profiling spans.

Keep a single runtime orchestration owner while splitting implementation. Avoid introducing duplicate caches or parallel execution systems.

### Environment-variable policy is scattered and inconsistent

A scan found over 100 `getenv()` call sites in the shared runtime and 35 in the HIP operation file. Both `ROCMINFER_RDNA2_*` and older `NINFER_RDNA2_*` prefixes remain. Some policy is read during initialisation, while other controls are read at dispatch time.

This makes it hard to know which combination of policy is active, makes automated route forcing fragile, and can add repeated string/environment checks in frequently called code.

**Fix:** Parse and validate all runtime/kernel policy once into an immutable policy object. Pass it down to the dispatchers. Log the selected policy and the selected kernel path per op. Keep compatibility aliases only at parsing time and print a warning when a legacy alias is used.

### There are multiple overlapping cache/residency abstractions

The codebase contains the production `WeightCache`, plus newer `ExpertStore`, `ExpertResidency`, `MoEGroupPlan`, logical cache and stager abstractions. Some may be useful as standalone components, but the current runtime's actual expert acquisition still goes through `WeightCache`. The test suite primarily tests the standalone abstractions rather than the production cache path.

**Fix:** Decide which abstractions are production. Wire them into the same runtime path or mark them as prototypes and stop treating their tests as validation of production behaviour.

## What the current measurements really say

The benchmark file itself disproves the idea that every workload is equally bad. It also proves that the larger and more complicated models have substantial gaps.

| Workload | RocmInfer | llama.cpp ROCm | Interpretation |
|---|---:|---:|---|
| Llama 1B Q8_0, p28/tg16 | 2,544 / 209.6 tok/s | 2,500 / 205.7 tok/s | Simple dense path is approximately parity. |
| Muse, p12/tg32 | 47.3 / 16.5-16.7 tok/s | 99.27 / 24.01 tok/s | Short prefill is about half the reference; decode is behind. |
| Muse, p333 | 184.9 tok/s prefill | 181.84 tok/s prefill | Long prefill is competitive. |
| Qwen3.5-9B, p28/tg16 | 333.8 / 48.75 tok/s | 451.03 / 58.76 tok/s | Short prefill and decode both lag. |
| Qwen3.5-9B, p333/tg16 | 813.5 / 38.87 tok/s | 788.13 / 60.23 tok/s | Long prefill is competitive, decode remains behind. |
| DeepSeek2, p333/tg16 | 744.9-751.1 / 94.2-94.8 tok/s | 1,569.01 / 104.97 tok/s | Prefill is far behind; decode is moderately behind. |
| Qwen4 131.6B streamed, p3864/tg2 | 137.9 / 21.32 tok/s | no same-build comparable reference in this table | Large streaming run has 92.1 GB recorded H2D and large non-kernel gaps. |

The Qwen4 smoke matrix uses only two generated tokens and should not be used as a stable decode-performance benchmark. The worklog explicitly labels it as a smoke test. Likewise, EOS-shortened runs are not suitable for reliable decode throughput comparisons. Use fixed generation lengths in future tests.

## Fix order: what I would do next

Do this in the following order. Do not combine all changes into one large performance patch.

### Phase 0: correctness and test integrity

1. Fix Inkling2 pair-scale indexing.
2. Fix DeepSeek41 per-layer/shared-expert clamps.
3. Fix IQ2_XS/IQ3_XXS grouped gate/up route tiling.
4. Propagate `non_causal` through every attention path.
5. Replace Release-disabled assertions and make quant coverage execute real dispatch.
6. Add route-count, scale-order and non-causal oracle tests.

Do not tune a kernel while the path may be computing the wrong rows or using the wrong metadata.

### Phase 1: make measurement trustworthy

For each operation, capture:

- host submit time;
- storage read start/end;
- CPU conversion/requantisation time;
- pinned-host allocation/acquisition time;
- H2D/D2H event duration;
- stream/event wait time;
- kernel duration;
- bytes actually transferred;
- selected dispatch branch and reason.

Run with tracing off for throughput and with tracing on for decomposition. Do not compare the two as if their performance were identical.

### Phase 2: establish a shape matrix, not one benchmark number

For every available representative model, test:

- Prefill M = 1, 2, 4, 8, 9, 16, 28, 32, 64, 128, 512, 2,048.
- Decode batch = 1, 2, 4, 8 where supported.
- Fixed generation = 128 tokens, with EOS handling controlled so early stop does not truncate the measurement.
- Warm process, warm cache; cold process, cold cache; warm process, cold expert tier.
- Same model, quantisation, context, prompt, output length and reference settings.

Record median and p95 token latency as well as throughput. Keep output token IDs or logits checks with each performance row.

### Phase 3: remove serial work from the forward loop

1. Make layer-ahead expert planning publish early enough to overlap with the current layer.
2. Unify the production expert cache and streaming stager.
3. Move route grouping/counting onto the GPU where possible.
4. Keep host decisions at explicit boundaries instead of synchronising in every layer.
5. Add event-based buffer retirement and test slot reuse under copy/compute overlap.

Do not use GDS on this Windows path. The repository's documented target is WDDM and the user's previous testing found GDS unsuitable here.

### Phase 4: replace the actual bad dispatches

1. Build Block64/128 multi-token GEMM.
2. Build a measured Block32 prefill alternative rather than broadening tile4s.
3. Tune Block256 by quant type and M, including small-prompt utilisation.
4. Tune decode by quant type and output shape. Preserve the Q4_K negative result as a warning against speculative multirow changes.
5. Tune attention only for the KV formats whose traces show it is dominant.
6. Add per-family A8 only where the correctness oracle and end-to-end A/B show a win.

### Phase 5: make dispatch observable and reproducible

Every operation trace should tell us which exact kernel was selected, which policy rule selected it, its dimensions, quantisation type, padding ratio, LDS size and fallback reason. A benchmark result without this information is not enough to explain a regression.

## Experiments I would not repeat blindly

- Do not globally enable A8 for all MoE. The archive documents both correctness divergence and performance regressions in previous A8 experiments.
- Do not force `tile4s` more broadly. The recorded Block32/MXFP4 and Q8_0 experiment regressed.
- Do not add Q4_K multirow decode just because it reduces apparent weight work. The recorded test was slower.
- Do not enable the copy stream without measuring overlap and slot ownership on the actual WDDM system.
- Do not optimise Qwen4 attention next based on the current trace. The latest attention kernel was already materially improved, and the remaining gap is dominated by data delivery and matrix/MoE work.
- Do not treat a 2-token smoke run as a decode benchmark.
- Do not treat 19/19 CTest passing as proof of production MoE/cache correctness until the Release `assert` issue is fixed and real dispatch coverage exists.

## Bottom line

The biggest issue is not that RocmInfer has no fast kernels. It is that **the runtime does not consistently feed the GPU with the right weights, route plan and shape-specific work without blocking**, and the dispatcher lacks strong prefill/decode coverage for several quantisation families. At the same time, a few correctness paths are insufficiently tested and at least two currently contain concrete metadata/indexing mistakes.

My recommended next milestone is not “optimise prefill” or “optimise decode”. It is:

**Correctness-clean execution + trustworthy per-op timing + non-blocking expert/route orchestration + per-format prefill/decode dispatch.**

That is the work needed before another round of experimental kernels can produce reliable gains.
