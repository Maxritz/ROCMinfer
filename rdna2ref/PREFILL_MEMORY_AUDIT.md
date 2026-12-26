# Prefill and host-RAM audit (RX 6700 XT / 48 GB Windows host)

> Current follow-up (2026-12-20): host-tier quotas now use exact per-layer
> slot bytes, Qwen4 MTP block 40 is implemented with phase-aware protected
> pins, and the block-40 cache quota is capped. See
> [QWEN4_MTP_AND_CACHE.md](QWEN4_MTP_AND_CACHE.md) for the current measurements
> and cache-tier policy. The Laguna audit below records the earlier slab/cap
> measurements; current Laguna warm run 2 on the cat prompt is 0.683 s
> prefill (73.3 tok/s) / 0.650 s decode (36.9 tok/s) with MTP phase-pins active
> and unchanged output ids.

## 1. What prefill actually spends time on

Warm run 2, Laguna-S-2.1 IQ2_XXS, 50-token prompt, 24 output tokens, DFlash n=3,
`NINFER_RDNA2_DOT4=1`, `chunk64`, `ctx1024`, VRAM 11200 MiB:

- Total prefill 868 ms = 310 ms device + 558 ms gap.
- Device: dense Q8_0 A8 dot4 109.8 ms, IQ2 MoE gate/up 93.8 ms, down 77.8 ms,
  attention 5.2 ms, small F32/norm/router ops.
- Gap: 5713 expert H2D copies x 2.433 MB = 13.9 GB over PCIe at 28.2 GB/s = 493 ms,
  plus ~65 ms route sync/meta/queue overhead.
- Why 5713 copies: the 50-token prompt activates ~136 unique experts per MoE layer
  (6398 total in run 1) while the VRAM expert pool holds ~61 slots/layer (2876 total
  with DFlash). Each active expert must be copied once for the chunk; run 2 only hits
  ~685 of them in the decode-resident set.
- PCIe copy + device compute floor is therefore ~803 ms; measured 852-868 ms is close.
  Speeding prefill further requires reducing DMA bytes (payload/VRAM capacity/CPU
  offload), not merely more host RAM. Pageable/file-mapped H2D was measured at
  9.45/8.52 GB/s vs 27.9 GB/s pinned (`probe_h2d.exe`), so the pinned host tier is
  required for maximum warm speed.

## 2. Root cause of the RAM overload

The host tier allocated one `hipHostMalloc` buffer per 2.43 MB expert slot. On Windows
WDDM that rounded each slot to roughly 4 MB and left thousands of tiny pinned buffers:
one cold run touched 7230 slots (17.6 GB payload) but reached **29.1 GB working set and
40.5 GB private memory**, and cold prefill took 6.61 s (vs 2.3-4.0 s when streams).

## 3. Fix

- Host slots now live in lazily allocated **16-slot pinned slabs** (exact layer slot
  size), cutting allocation count from 7230 to ~450 and eliminating per-slot rounding.
- Automatic host-cache budget is capped at **30 GiB** (was 18 GiB in this measurement;
  explicit `host_expert_cache_mib` still overrides). The measurements below were taken with
  the 18 GiB cap; a later Qwen3.8 A/B measured 25.1 -> 26.0 tok/s tool warm decode going
  from 18 to 30 GiB (see `benchmark-6700xt.m`).
- Startup report and trace metadata now expose `host_slab_bytes` and `host_slab_allocs`
  for persistent memory accounting.

## 4. Measured before/after (same workload, long prompt, DOT4 + DFlash n=3)

| Metric | Before slabs (28 GiB budget) | After slabs (28 GiB explicit) | After slabs (auto 18 GiB) |
|---|---:|---:|---:|
| Peak process working set | 29.1 GB | 17.8 GB | **18.4 GB** |
| Peak private commit | 40.5 GB | 29.2 GB | ~29 GB |
| Slab / slot allocations | 7230 per-slot | 457 slabs | 492 slabs |
| Cold run 1 prefill | 6.61 s (7.6 tok/s) | 5.62 s (8.9 tok/s) | **3.99 s (12.5 tok/s)** |
| Cold run 1 decode | 3.29 s (7.3 tok/s) | 1.71 s (14.1 tok/s) | **1.48 s (16.2 tok/s)** |
| Warm run 2 prefill | 0.826 s (60.5 tok/s) | 0.836 s (59.8 tok/s) | **0.852 s (58.7 tok/s)** |
| Warm run 2 decode | 0.987 s (24.3 tok/s) | 1.005 s (23.9 tok/s) | **0.839 s (28.6 tok/s)** |

Warm run 2 decode improves with the 18 GiB cap because the full measured verify/decode
working set (~7455 host slots) fits; 16 GiB was too small and caused verify host misses.
The `Hi` prompt with auto 18 GiB measured peak WS 16.2 GB, warm prefill 0.778 s
(56.6 tok/s), warm decode 0.316 s (28.5 tok/s), slab bytes 16.73 GB in 430 slabs.

## 5. Remaining gap and next actions

- Cold prefill still includes pinning/locking the touched host slabs (~17-19 GB) and
  reading the unique experts; reducing below 18 GiB trades warm prefill/decode speed
  (host=8 GiB: warm prefill 1.29 s, decode 1.40 s) for RAM.
- Warm prefill is now within ~5-8% of the PCIe+DMA+compute floor for this chunk/VRAM
  split. Real prefill gains need fewer transferred bytes: expert payload compression,
  larger VRAM expert share (only helps cross-run hits, not single-chunk active count),
  or CPU/GPU split of one-shot experts.
- Host-cache prefetch ring buffers are still individual 2.43 MB pinned allocations; they
  can be slabbed too (only ~16 slots / 64 MB current overhead).
