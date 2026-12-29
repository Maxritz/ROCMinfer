# Bonsai speculation and quant audit (gfx1031)

## Scope

This records what the current Windows ROCMinfer build actually demonstrated for
the local Bonsai 2 files. Upstream Bonsai documents are references, not evidence
that a ROCMinfer path is enabled or fast on this RX 6700 XT.

References: [Bonsai speculative decoding](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/SPECULATIVE.md),
[model formats](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/MODEL-FORMATS.md),
[backend support](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/BACKEND-SUPPORT.md).

## Local evidence

| Artifact / configuration | Result | What it proves |
| --- | --- | --- |
| `E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf`, 3 GiB VRAM budget, 1 GiB host budget, IDs 1..333, 128 generated tokens | 1804.9 prefill tok/s; 371.38 decode tok/s; loaded as 151 PTQ1_0 + 169 F32 tensors, 418,184,448 stored payload bytes | PTQ1_0 model opens and runs on gfx1031 without whole-model host dequantization. This synthetic prompt does not validate chat quality/template behavior. Log: `artifacts/traces/sherlock-2026-12-29/bonsai2-2b-ptq1-endtoend.log`. |
| `D:\Ternary-Bonsai-2-27B-PQ2_0.gguf`, 10 GiB VRAM budget, 8 GiB host budget, 8-token profile | 171.5 prefill tok/s; 5.41 decode tok/s. Profile: 3,984 op and 4,384 kernel records; 23 sync records. | The path runs, but this short instrumented profile is not a cold/warm SSD benchmark. `linear.ggml / PQ2_0` decode accounts for 1,236.01 device ms and 2,807 launches; prefill accounts for 1,226.74 device ms and 400 ops. Log/profile: `bonsai2-27b-pq2-profile-run.log`, `bonsai2-27b-pq2-profile.jsonl`. |
| `D:\Ternary-Bonsai-2-27B-PTQ1_0-MTP-Q4_0.gguf`, `--spec 4`, 8 GiB VRAM budget, 32 generated tokens | Same output IDs and essentially same speed as baseline; counters were `spec_batches=0 spec_verified=0 spec_accepted=0`. | The option was accepted but did not run speculation. This artifact is classified as `qwen35`, while current MTP dispatch is implemented for selected other families (including `qwen35moe`), not this dense `qwen35` path. Log: `bonsai2-27b-ptq1-spec4.log`. |

The last result exposed a silent no-op. `gguf_runtime.cpp` now fails clearly if
`--spec N` is requested for a multi-token generation but no compatible active MTP
path exists. This prevents ordinary decode from being reported as a speculative
test. A smoke run on the local PQ2_0 model exited with that expected error before
prefill/decode; see `artifacts/traces/sherlock-2026-12-29/bonsai2-27b-spec-guard-smoke.log`.
It does not add Qwen35 dense MTP support.

## Kernel/loader diagnosis

The PQ2 profile shows the largest current cost in `matmul_decode_kernel` for
single-token `PQ2_0` linear operations. The heaviest decoded shapes are
`n=17408,k=5120` (896 calls), `n=5120,k=17408` (448), and
`n=5120,k=6144` (448). This is stronger evidence for a decode-kernel/dispatch
bottleneck than for slow SSD reads: the trace attributes most time to GPU
matmul kernels and records only 16 H2D transfers totaling about 464 kB. It does
not independently prove the PQ2 file bytes are correct; a stored-byte hash and
an exact reference comparison are still required before changing the decoder.

For Bonsai formats, the repository already has distinct type IDs and direct
stored-block decode paths for PQ2_0 and PTQ1_0. Keep the GGUF bytes quantized in
the file, mapped host cache, and VRAM cache; do not materialize a dequantized
whole-model copy in RAM. Validate any optimized path against the existing CPU
oracle and exact output IDs. In particular, verify group/block metadata and
Hadamard/sign transforms independently—the upstream backend matrix describes
source support and is not a gfx1031 test result.

## Next checks

1. Rebuild after the MTP no-op guard, then verify `--spec 4` on this dense model
   exits before decode with the documented error; verify an actually supported
   MTP model still reports nonzero proposal/verification counters.
2. Capture PQ2 stored tensor payload hashes and compare the bytes read by the
   active decoder with the GGUF tensor extents. Keep reads bounded and use the
   model's existing cache budget.
3. Benchmark the PQ2 decode shapes above against a controlled alternate kernel
   (same buffers, warm-up, exact oracle), and retain it only if it improves
   measured decode without changing outputs. Current traces do not justify a
   speculative decoder rewrite.
4. Test proper Bonsai chat-template rendering and token IDs separately from
   synthetic seed-ID throughput runs.
5. Only consider speculative speedups after draft counters are nonzero and
   measured acceptance is at least the requested 98% threshold; otherwise report
   plain target decode.
