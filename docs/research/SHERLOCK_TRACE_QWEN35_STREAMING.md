# Sherlock Trace: Qwen3.5-35B SSD/Host Expert Streaming

## Question and scope

Does the Qwen3.5-35B MoE prefill use bounded quantized expert streaming, and what
is limiting it on the current Windows gfx1031 build? This is a diagnostic trace
of one short prompt, not a cold/warm storage benchmark or a general throughput
claim.

## Environment and workload

- GPU: AMD Radeon RX 6700 XT (gfx1031, 12 GiB reported VRAM).
- Model: `E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf`, 19,687,234,144 bytes (18.34 GiB).
- Volume: E: (exFAT volume, label `MODELs`; prior repo validation identifies
  this volume as the Samsung 980 NVMe SSD).
- Build: `build-clean-ninja\rocminfer_run.exe`, current local dirty worktree.
- Preflight immediately before run: no ROCMinfer/llama-bench/CTest process, no
  compute engine above 5%, CPU 6.4%.
- Workload: seed IDs 1..32, context 512, chunk 128, output 0, warm-up 0,
  one measured pass; configured VRAM weight cache 8,000 MiB and host expert cache
  8,192 MiB.
- Trace: [`qwen35-ssd-p32.jsonl`](../../artifacts/traces/sherlock-2026-12-29/qwen35-ssd-p32.jsonl).
- Command wall time: 5.97 s; traced CLI prefill rate 10.8 tok/s. This rate is
  instrumentation-affected and must not be compared to untraced benchmark rows.

## Trace facts

| Measure | Observed |
|---|---:|
| Ops / kernel launches | 909 / 1,389 |
| Summed kernel duration | 112.22 ms |
| Device timeline span | 2,509.8 ms |
| Positive kernel gaps | 2,397.59 ms, max 149.52 ms |
| Trace host submission total | 486.97 ms |
| Named host expert-read spans | 1,772 calls, 2.47 s, 2.91 GiB |
| H2D records | 1,822 ops, 2.85 GiB |
| D2H records | 41 ops, 80 KiB |
| Synchronizations | 42, measured wait 346.06 ms |
| Trace-time allocations | 128 B; live tracked bytes 8,645,978,156 → 8,645,978,284 |
| Startup-reported budgets | VRAM cache 8,000 MiB; host expert cache 8,192 MiB |
| Startup-reported host slab | 1,127,743,488 B across 40 allocations |
| Startup-reported expert prefetch | 0 launched / 0 consumed |

The large difference between 2.51 s device timeline and 112 ms summed kernels
means this run is predominantly waiting between kernels. The analyzer ranks
Qwen35 MXFP4 gate/up at 42.2% of kernel time, then dense MXFP4 at 23.1% and
MoE down/scatter at 15.5%. Those are the device-side priorities after the much
larger host/ordering gap is addressed.

## Follow-up with named host spans

The first trace established a large host delay but could not split route waits
from synchronous expert acquisitions. Three no-op timing scopes were added to
the runtime (no dispatch/dataflow change): `qwen35.route_readback_wait`,
`qwen35.route_host_group`, and generic `moe.expert_acquire_batch`. The same
shape was rerun after a fresh idle preflight; the raw trace is
[`qwen35-ssd-p32-scopes.jsonl`](../../artifacts/traces/sherlock-2026-12-29/qwen35-ssd-p32-scopes.jsonl).

| Measure | Follow-up trace |
|---|---:|
| Command wall time / traced prefill | 3.70 s / 20.7 tok/s |
| Device timeline / summed kernels | 1,069.08 ms / 107.05 ms |
| Positive kernel gaps | 962.03 ms; max 56.54 ms |
| `cache.read_expert` | 1,772 calls, 828.55 ms, 2.91 GiB |
| `qwen35.route_readback_wait` | 40 calls, 331.40 ms total |
| `qwen35.route_host_group` | 40 calls, 30.3 us total |
| `moe.expert_acquire_batch` | 47 calls, 3.31 ms total |

The repeated run had much lower expert-read wall time than the first trace
(0.83 s vs. 2.47 s), but cache state and run order were not controlled; this is
not a valid cold/warm comparison. Both runs independently show 2.91 GiB read
through the expert path. The named spans now show the principal visible waits:
expert reads and route fences. `route_host_group` CPU aggregation is negligible.
The route fence duration can include all previously queued GPU work, not only
the tiny D2H copy, so it must not be interpreted as PCIe transfer time.

## Batched positioned-read experiment

The runtime now has an opt-in batch path (`ROCMINFER_RDNA2_TIERED_BATCH_READ=1`)
that reserves a bounded set of existing host-cache slots and submits exact
quantized plane reads for a layer in one `MappedFiles::read_batch` call. The
sequential path remains the default. A fresh trace of the same 32-token prompt
completed at 19.9 tok/s and recorded:

| Span | Calls | Host time | Bytes |
|---|---:|---:|---:|
| `moe.tiered_batch_file_read` | 40 | 731.36 ms | 2.71 GiB |
| `moe.tiered_file_read` (warm-start/other path) | 93 | 150.09 ms | 0.15 GiB |
| `moe.expert_acquire_batch` | 42 | 3.40 ms | 2.85 GiB |
| `qwen35.route_readback_wait` | 40 | 346.46 ms | — |

The corresponding untraced warm-cache ABBA A/B measured 20.1 and 20.0 tok/s
for batched mode versus 20.1 and 19.9 tok/s for sequential mode (medians
20.05 and 20.0 tok/s). Greedy output-ID hashes matched exactly. This is no
demonstrated performance win; the feature stays opt-in. The trace shows 40
batched file-read submissions instead of 1,772 one-expert submissions, but
submission reduction alone did not improve end-to-end prefill. This is not a
controlled cold-NVMe test.

## Pareto / causal assessment

| Rank | Cause/path | Evidence | Confidence / boundary |
|---:|---|---|---|
| 1 | Synchronous expert reads prevent timely GPU work | 1,772 `cache.read_expert` spans, 2.47 s total, 2.91 GiB; 2.40 s positive kernel gaps | Proven host-side delay. Whether each read hit physical SSD or Windows file cache is unknown. |
| 2 | Host-routed MoE route readback/sync serializes layers | 42 syncs/346 ms; Qwen35 source copies route IDs/weights D2H and calls `stream.synchronize()` before host grouping | Proven code path exists and trace has corresponding waits; per-sync attribution still needs named route spans. |
| 3 | No bounded prefill staging overlap on this default configuration | Runtime sets `ring_slots=0` by default when `host_slots_ > 0`; prefill stager `stage_layer()` has no runtime callsites; `prefetch_launched=0` | Proven source/config fact. The current one-expert fallback stager path is not equivalent to grouped prefill overlap. |
| 4 | MXFP4 grouped kernels are the next device cost | gate/up 47.39 ms (42.2%), down/scatter 17.43 ms (15.5%) | Proven trace ranking; exact CU/occupancy/cache limiter unknown without ISA/profiler counters. |

Do not interpret trace-estimated weight bytes as physical SSD reads. `MappedFiles`
positioned reads can be served by Windows' file cache; this run has no disk
device byte counter or controlled cache eviction, so it proves the runtime read
path and byte volume, not cold-NVMe throughput.

## Quantization and memory safety evidence

`ExpertStore::read_expert` builds positioned read requests from each expert
plane's GGUF tensor offsets and exact stored `slice_bytes`, then reads directly
into the destination host slot. It does not convert a whole model/expert bank
to F32. The trace's 2.91 GiB reads and 2.85 GiB H2D are stored expert data
movement; there is no trace evidence of whole-model dequantization.

The 8,192 MiB host-cache setting is a cache budget, not a cap on total process
RAM: mapped model pages, model metadata, and staging/workspace allocations are
separate. This short run observed a 1.13 GB host slab and only 128 B of trace-time
new allocation. It does **not** prove peak whole-process RAM stayed below 40 GB,
nor does the trace allocation trap prove total VRAM usage; future reports must
pair it with process working set/commit and dedicated GPU memory measurements.

## Source path verified

1. `ExpertStore::read_expert` issues 2–3 plane reads per selected expert using
   `MappedFiles::read_batch`; it preserves GGUF quant bytes.
2. `TieredWeightCache::acquire` first looks for a VRAM hit, then a host-tier hit.
   On a miss with host slots available, it synchronously calls `read_expert`
   into the host slot and enqueues H2D.
3. Qwen35 `run_grouped_moe_layer` acquires expert gate/up/down storage while
   assembling each active batch; the read spans are therefore on the critical
   host path before the grouped kernels.
4. `PrefillStager` exists and is referenced by `TieredWeightCache`, but runtime
   defaults its ring to zero when host expert slots are configured. A search of
   runtime/family sources found no callsite for `TieredWeightCache::stage_layer`.

## Next falsification and implementation sequence

1. Keep host-cache hit/miss and file-read timing separate, and instrument H2D
   enqueue/wait separately. The experiment shows batched file reads remain a
   large host-side cost; the aggregate acquisition scope does not isolate it.
2. Run identical cold-ish and warm passes with OS/device read counters where
   available; report file-system read bytes, process working set/commit, and
   dedicated VRAM before/peak/after. Do not clear OS caches by invasive means.
3. Prototype bounded async host staging for a known active expert set while
   keeping exact quant bytes, event-guarded buffers, host/VRAM limits, and current
   grouped-kernel semantics. Avoid calling `stage_layer` as-is from grouped
   prefill: its callback returns per expert and records the ring slot consumed,
   so a callback that merely saves the pointer would allow unsafe reuse before
   the batched kernels consume it.
4. First compare IDs/logits and stress slot reuse/eviction; then A/B a single
   shape. Promote only with repeated untraced timing and measured overlap.
5. Once host delay is reduced, optimize MXFP4 gate/up and down kernels against
   actual ISA/counters, and verify no regression in decode or memory envelopes.

## Status

- Quantized SSD/mapped-file expert movement: **observed**.
- Full-model dequantization to host RAM: **not found in the audited expert read
  path**; whole-process proof remains incomplete.
- Bounded model/expert residency: **configured and observed**, but peak total
  process RAM and GPU dedicated-memory cap still need external counters.
- Useful asynchronous prefill expert overlap with host tier enabled: **not
  demonstrated; current source/config indicate it is not active by default**.
- Cold vs. warm SSD bandwidth and disk-cache behavior: **not measured**.
- Requested +20% prefill target / +50% decode target for this model: **not
  evaluated in this trace**.

## Current Windows memory-counter follow-up (2026-12-29)

After the Q8 HSACO rebuild, Qwen3.5-35B was rerun from E: with seed IDs 1..512,
context 2048, chunk 512, no warm-up, one run, `--vram-mib 9000`, and
`--host-mib 30000`. The GPU preflight found zero ROCMinfer/llama-bench/CTest
processes and zero sampled active compute engines. It completed at 97.8 tok/s
for this single, untraced prompt.

Windows process and GPU-process counters were sampled once per second for seven
samples. The sampled peaks were 10.64 GiB working set and 18.93 GiB private
bytes; WDDM reported 8,938 MiB dedicated and 10,409 MiB shared GPU-process
usage. Dedicated usage remained below the adapter's reported 12,272 MiB; shared
usage is reported separately and is not added to private bytes as a distinct
RAM total. The runner's effective weight-cache budgets were 8,404 MiB VRAM and
17,208 MiB host cache (configured host limit 30,000 MiB); its host slab was
1,127,743,488 bytes. These are sampled observations for this run, not hard
proof of allocator-wide maxima for other models or contexts.

The corrected `PhysicalDisk(2 E:)` counter reported zero disk-read bytes/sec
for all seven samples. The runtime still reported 258,244,608 bytes moved into
the host expert cache from the E:-backed mapped GGUF. This is evidence of the
quantized mapped-file demand path, but the Windows file cache satisfied this
run (or physical activity was below counter resolution); it is **not** evidence
of cold physical SSD throughput. No OS cache was forcibly cleared. Raw runner
log: `qwen35-ssd-p512-9g-30g-counter-verified.stdout.log`; counter values are
recorded above.

## Bounded async host-tier read experiment (2026-12-29)

Added an opt-in asynchronous batch-read path for the tiered expert host cache.
It reserves existing bounded host slots, reads the original stored quantized
expert planes into those slots on a worker, and joins before a host lookup or
expert acquisition can consume or evict the slots. It does not allocate a
second batch-sized staging buffer and it does not dequantize experts into RAM.
Enable it with `ROCMINFER_RDNA2_TIERED_ASYNC_READ=1`; default remains off.

The traced Qwen3.5-35B-A3B run used FATE prefetch and the async tiered path.
`qwen35-async-fate-trace.jsonl` recorded 79
`moe.tiered_async_batch_wait` spans, 1,407 kernels, and no trace overflow. This
confirms the async join path was reached; it does not, by itself, prove useful
I/O/compute overlap. The trace also reports 42 host synchronizations and a
single eager serial-chain stream, so route readback and host/device handoffs
remain visible bottlenecks.

An untraced, fresh-process, one-run paired screen at p32/context512/chunk128,
with FATE enabled and identical prompt IDs within each pair, produced:

| Prompt pair | Sync prefill tok/s | Async prefill tok/s | Greedy ID/hash match |
| --- | ---: | ---: | --- |
| A (seeds 1–32) | 14.4 | 19.7 | yes |
| B (seeds 33–64) | 12.8 | 17.4 | yes |
| C (seeds 65–96) | 13.0 | 17.9 | yes |
| D (seeds 97–128) | 14.7 | 19.7 | yes |
| Mean | 13.73 | 18.68 | yes |

That is a preliminary +36.1% on this short, cold-process screen. A separate
same-prompt warm-cache screen was effectively flat. The screen has only one
sample per prompt/configuration, and Windows file-cache state is not controlled;
therefore it is not a promotion-quality performance claim. Keep the feature
opt-in until repeated interleaved runs establish a stable win and the runtime
trace shows where reads overlap compute. Greedy output IDs matched for each
pair. These numbers are not comparable to the Q8 llama.cpp benchmark and do not
show the global +20% prefill / +50% decode goal is met.

The full serial CTest suite passed after these changes: 25/25, including the
async tiered-cache test. The overall streaming/memory limitations above remain:
no cold physical-SSD bandwidth proof and no allocator-wide hard-cap proof
across models/contexts.

## Dispatch-matrix validation correction and current MXFP4 screen (2026-12-29)

The dispatch-matrix executable previously marked a route `ok` whenever its
outputs were finite; it printed `max_abs_vs_default` but never compared that
value with a tolerance. The status could therefore imply correctness when the
candidate differed materially. The harness now uses the `1e-5 + 1e-5 * peak`
absolute tolerance used by `test_matmul_oracles.cpp`, reports
`NUMERIC_MISMATCH`, and exits nonzero if any compared route exceeds it. This
does not establish that the default route is independently correct; the
matmul-oracle test remains the independent reference gate.

After an idle-process/zero-compute-engine preflight, the rebuilt tool ran
`rocminfer_bench_matmul_dispatch.exe --quick`. The screen covers Q8_0, MXFP4,
and Q4_K at K=2048, rows=512/4096, and M=12/16/28/32/64. The tool correctly
returned exit 1 because several experimental routes exceeded tolerance. For
MXFP4 rows=512, the default route took 0.0319/0.0335/0.0510/0.0537/0.1109 ms
at the five M values. `decode` matched default at M=12/16/28/32 but differed by
0.002227 at M=64; `tile4s` matched at M=12/16/28/32 within 1.43e-5 absolute
but differed by 0.002227 at M=64. Both alternatives were slower at M<=32;
`decode` was slightly faster at M=64 but failed the current strict parity
gate. `64x128` was slower than default at M<=32 and differed by 0.001755–0.002208;
at M=64 it matched within the gate and was effectively tied (0.1113 vs.
0.1109 ms). Do not promote these routes from this screen.

The raw CSV-style output is
`artifacts/traces/sherlock-2026-12-29/matmul-dispatch-quick-validated.csv`.
This short matrix is not a full quant-family/M sweep or a model-level
benchmark. The harness correction prevents false-positive route validation;
it does not itself improve inference throughput.

## Qwen35 decode reproducibility gate (2026-12-29)

Follow-up fresh-process checks used `E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf`,
seed IDs 1..333, context 512, chunk 512, 6000 MiB VRAM budget, 8192 MiB host
expert cache, and 16 generated tokens. Each inference was launched only after
checking that no ROCMinfer/llama-bench/CTest process was alive and that the GPU
compute-engine counter was zero.

The runs did not establish stable greedy IDs. A pre-gate default run produced
`198 220 16 17 ...`; forced grouped sync produced `198 1 198 ...`; explicitly
disabling device route produced `198 1 198 ...`. After changing Qwen35 device
route to opt-in, two warmup=1 runs produced `198 220 220 16 ...` and
`198 220 220 16 13 ...`; warmup=0 produced `198 220 220 196 ...`. Disabling
the tiered cache produced another sequence beginning `1 198 220 318 ...`.
These are evidence of a reproducibility/correctness problem, not proof that any
single path is the reference. Do not use these token rates for optimization
claims.

As a safety gate, the Qwen35 device-resident route now requires
`ROCMINFER_RDNA2_DEV_ROUTE=1`; `ROCMINFER_RDNA2_NO_DEV_ROUTE` remains a kill
switch. The host route also remains under investigation because it varied
between fresh processes and warmup settings. Next diagnostic should compare
per-layer route IDs, route weights, and hidden-state checksums on the same fixed
prompt, then inspect the earliest diverging layer. Relevant raw logs are
`qwen35-async-333-0.log`, `qwen35-force-sync-0.log`,
`qwen35-no-devroute-async.log`, `qwen35-host-default-postfix.log`,
`qwen35-host-default-postfix-2.log`, `qwen35-host-default-nowarmup-0.log`, and
`qwen35-notiered-nowarmup.log` under
`artifacts/traces/sherlock-2026-12-29/`.

### Follow-up: isolated tiered-cache divergence

Added an opt-in `ROCMINFER_RDNA2_Q35_CHECKSUM=1` diagnostic for attention
residuals, router logits, host route IDs/weights, grouped-MoE output, shared
expert output, and layer output. For two fresh-process runs at the same 333-token
seed, context/chunk 512, `--tokens 1`, and warmup 0:

- With `ROCMINFER_RDNA2_NO_TIERED_MOE=1`, all 280 recorded checkpoints matched
  byte-for-byte, including generated ID 1.
- With the tiered cache enabled, attention, router logits, route IDs, and route
  weights matched through layer 1, but the `moe_out` hash first differed at
  layer 1. The shared-expert output still matched at that layer.
- With forced grouped synchronization, the first mismatch moved to layer 2's
  `moe_out`; synchronization did not restore parity.

This localized the symptom to grouped expert output, but did not prove the
tiered cache is the cause. The first differing layer varied between runs, so
the evidence is not consistent with a deterministic bad slot mapping by itself.
The tiered cache is now opt-in via
`ROCMINFER_RDNA2_TIERED_MOE=1`; the Qwen35 device-resident route remains opt-in
via `ROCMINFER_RDNA2_DEV_ROUTE=1`. Default execution uses the legacy expert
cache while the tiered path is repaired. Checksum runs synchronize and are
diagnostic only, not performance measurements.

Detailed logs: `qwen35-checksum-detail-{0,1}.log`,
`qwen35-checksum-notiered-{0,1}.log`, and
`qwen35-checksum-forcesync-{0,1}.log` in
`artifacts/traces/sherlock-2026-12-29/`.

### Follow-up: tiered VRAM slot byte verification and repeatability

After an idle compute-engine preflight, an opt-in verifier copied each acquired
layer-1/2 VRAM slot back to host and compared every plane byte-for-byte against
a fresh read of the corresponding expert from the GGUF. It checked 242 layer-1
and 237 layer-2 slot occupants (1,974,272 bytes per slot); all 479 comparisons
matched. This rules out a persistent wrong-byte payload for those observed
slot occupants in that run, but the verification synchronizes the stream and
can perturb timing, and it does not validate slots in other layers.

Two subsequent fresh-process checksum runs with the verifier disabled again
matched all layer-1 checkpoints. Their first mismatch was layer 2 `moe_out`:
attention residual, router logits, host route IDs/weights, and shared-expert
output still matched. The earlier checksum pair had first differed at layer 1,
so the earliest bad layer is not stable. The evidence now supports only this
narrow conclusion: the mismatch is in or immediately around grouped expert
execution, while routing and the separately computed shared expert agree. It
does not establish whether the cause is grouped-kernel indexing/initialization,
workspace lifetime, concurrency, or another input not covered by the current
checksums. Keep both experimental paths opt-in; do not call the cache root
cause proven or report performance from these diagnostic runs.

Raw files: `qwen35-tiered-slot-verify-layers12.log`,
`qwen35-tiered-checksum-repeat-{0,1}.log` in
`artifacts/traces/sherlock-2026-12-29/`.

### ROCgdb attempt (ROCm 7.2, Windows, 2026-12-29)

The installed `rocgdb.exe` is GNU GDB 18.0.50 with ROCdbgapi 0.80.0 and
advertises the AMDGPU target. It initially failed to start because the
installation did not include `amd_comgr_3.dll`; a temporary hard-link alias to
the installed COMGR 3.5 DLL in `C:\Rocm10\bin` allowed the debugger to launch
without changing the ROCm install.

The one-token Qwen35 run completed under ROCgdb, but GPU debugging did not:
ROCdbgapi logged `AMDGPU driver's version 0.0 not supported (version must be
>= 1.0 and < 2.0)` followed by `unable to enable GPU debugging due to a
restriction error`. `dispatch find grouped` returned no matching dispatches.
The current CMake build is `Release` (`-O3 -DNDEBUG`) and GDB found no grouped
function symbols. Thus this debugger run did not inspect a GPU kernel and its
15.2 tok/s result is not a performance measurement; the matching non-debug
diagnostic runs were 57.9 and 62.4 tok/s, and the GDB event instrumentation is
intrusive. Full GPU source-level debugging requires fixing ROCdbgapi's driver
version/restriction failure and building the relevant host/device code with
debug symbols. Raw log: `qwen35-rocgdb-dispatch.log`.
