# Cross-model shared pipeline audit (gfx1031)

## Finding

The poor and drifting results are real, but current evidence does **not** point
to one universal loader defect. It points to several expensive model-specific
GPU paths plus benchmark/cache-state sensitivity. The common layer worth fixing
first is the profiling/dispatch/transfer contract: existing traces are not
uniformly comparable, some operations fall through to generic kernels, and
runtime counters do not consistently distinguish resident weights from streamed
weights.

## Evidence from current local traces

These are diagnostic runs, not matched performance comparisons. Some have
tracing enabled, and the Qwen traces are short prompt-only probes.

| Model / trace | Observed result / dominant work | Interpretation |
| --- | --- | --- |
| Llama 3.2 1B Q8_0, `llama-q8-current-p512.jsonl` | 323 ops, 323 launches, 2 host syncs; 112 Q8 prefill matmuls account for 106.63 device ms. H2D total is 1.12 MB. Startup says 1,252 pinned slots and 1,380 MiB cache budget. | Q8 prefill time is on-device after the dense weights are resident. The loader is not the explanation for this traced prefill cost. The Q8 GEMM route is. |
| Qwen3.5-35B-A3B Q4_K_XL, `qwen35-ssd-p32-scopes.jsonl` | 907 ops / 1,387 launches / 42 syncs; grouped MXFP4 gate-up 43.60 ms, grouped MXFP4 down/scatter 17.20 ms, other MXFP4 linear 26.07 ms; H2D totals 3.06 GB. | This model has both a substantial grouped-MoE kernel cost and substantial weight movement. It needs separate device-kernel and SSD/cache timing; a short traced run cannot distinguish warm OS cache from physical reads. |
| Bonsai 2 27B PQ2_0, `bonsai2-27b-pq2-profile.jsonl` | 2,807 decode PQ2 matmuls / 1,236.01 device ms; 400 prefill PQ2 ops / 1,226.74 device ms; 16 H2D transfers totaling 463,760 bytes. | Direct PQ2 decode and prefill kernels dominate this profile. File streaming is not the dominant measured work in this run. |

The Llama route provides direct evidence against a loader-only explanation for
the most important dense baseline: its inference weights are already resident,
and H2D traffic is tiny compared with the weight payload. A shared decode-kernel
problem remains plausible because decode kernels are shared across many block
formats; however, it cannot explain the full prefill gap by itself. Q8 prefill,
MXFP4 grouped MoE prefill, and PQ2 prefill take distinct kernel paths.

## Why the scores drift

Current notes contain different Q8 p512 results from different builds and
benchmark shapes: older clean-build measurements around 5.74k tok/s, later
fused-path ABBA measurements around 5.45k tok/s, and earlier fixed-ID probes
around 6.2k tok/s. Those values must not be mixed as if they were one benchmark.
Prompt IDs, context, output-token count, warmup, benchmark accounting, kernel
flags, cache state, and tracing differ. Qwen streaming probes also vary with
warm-start/host cache residency. The next comparison must use one current binary,
identical inputs, isolated settings, ABBA ordering, process/GPU idle preflight,
and no trace instrumentation in the timed run; a separate trace run can explain
the result.

## Loader/dequant evidence and gaps

- The source has bounded GGUF mapped reads, bounded host slabs, bounded VRAM
  slots, and direct stored-block GPU dispatch. Normal streamed expert planes are
  read as stored bytes and copied to VRAM; optional format conversion/requant
  uses per-plane scratch, not a whole-model FP32 copy.
- The available Qwen input audit verified matching host/device input activation
  and stored expert payload hashes for sampled layer-6 active experts. That is
  useful but is not a cross-format audit for PQ2, PTQ1, Q8, all tensors, or all
  stream/cache paths.
- The zero `weight_uploads` startup counter is not a trustworthy claim that no
  weights were transferred: pinned dense startup placement is accounted
  separately. Improve this telemetry before using it to prove streaming.
- The current source now reports exact `pinned_weight_bytes`, resident expert
  VRAM bytes, and filled host-cache bytes separately in startup/profile metadata;
  the existing `weight_uploads`/miss count remains for compatibility and must
  not be interpreted as total weight placement.
- Current CTest quant oracles cover multiple formats, but do not by themselves
  verify that every GGUF loader path passes the exact stored payload to every
  model-family kernel at runtime.

## Engineering order

1. Repair telemetry semantics: report initial pinned bytes, runtime H2D bytes,
   file bytes read by source, host-cache bytes, and transformed/requantized
   bytes as separate counters. Keep each counter tied to its actual operation.
2. Add bounded opt-in stored-byte verification for one selected tensor/plane
   through mapped file -> host staging/cache -> device slot. Hash in chunks and
   compare exact bytes without allocating a dequantized copy. Run on resident
   Q8, streamed Q4_K MoE, PQ2_0, and PTQ1_0 paths.
3. For each model family, separate measured device time from file read, H2D,
   route/readback, and synchronization time. Do not infer SSD speed from a
   warm Windows file cache.
4. Optimize Q8 prefill GEMM and the measured MXFP4/PQ2 kernels independently;
   run the relevant oracle after each candidate. Keep decode changes only when
   whole-model IDs/logits remain correct and matched benchmark throughput wins.
5. Validate memory caps with process peak/private bytes and VRAM peak/used
   telemetry under real cold and warm streaming, then test long-context KV/ROT4
   separately.

## No universal performance claim

The project still has not demonstrated the full goal across model families,
CPU, all quant formats, long contexts, or true cold SSD streaming. On the Llama
reference, documented latest p512 prefill remains below the +20% target of
7,642.8 tok/s. Decode has exceeded the +50% target in some matched-shape runs,
but that does not establish the total goal. Keep this objective open.
