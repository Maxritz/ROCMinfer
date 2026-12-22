# ROCmInfer streaming GGUF runtime (Qwen3-MoE, DeepSeek-V2-Lite, DeepSeek-V4.1)

This page documents the native RDNA2 (`gfx1031`, RX 6700 XT) streaming runtime that runs models
outside the dense `qwen35` fast path directly from their stored GGUF weights, with no conversion,
repacking, or host copy of the weight bytes. The existing dense `qwen35` path and its contracts are
unchanged.

## 1. What runs

`src/rdna2/runtime/gguf_runtime.cpp` dispatches architectures other than `qwen35` to
`GenericRuntime`:

| Architecture | Model tested here | Notes |
|---|---|---|
| `qwen3moe` | `Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf` (32.15 GB) | 84 layers, hidden 2048, 32 Q / 4 KV heads, 128 experts top-10, width 768, separate output head, per-head QK RMSNorm, NEOX RoPE, BF16 KV. |
| `deepseek2` | `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` (10.36 GB) | 27 layers, hidden 2048, MLA absorbed attention with resident `attn_kv_b` (Q4_K, ~32 MB), single BF16 latent cache `[layer][context][576]`, YaRN RoPE, shared expert width 2816. |
| `laguna` | `E:\Laguna-S-2.1-PS-IQ2_XXS.gguf` (33.65 GB) | 48 layers, hidden 3072, 1:3 full/SWA GQA (48/72 query heads, 8 KV heads, dim 128), partial YaRN RoPE on full layers and plain RoPE on SWA layers, per-head softplus attention output gate, sigmoid router over 256 experts top-10 with selection bias and scale 2.5, shared expert width 1024, dense layer 0 width 12288, IQ2_XXS routed experts, Q8_0 dense signal path, BF16 KV with ring-buffered SWA (window 512). Optional runtime requantization (`-RQ N` / `--requant N` / `EngineOptions::requant_bits`): 4/8/16 re-encode dense tensors into Q4_0/Q8_0/F16 while pinning when that shrinks them (lossy; default off). |
| `deepseek41` | `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001..00006-of-00006.gguf` (191 GB, 6 shards) | 40 layers, hidden 5120, 64 heads of dim 512, 4-stream hyper-connections (20-iteration Sinkhorn), 192 routed experts top-6 with sqrt-softplus routing and clamped SwiGLU (limit 10, scale 1.5), shared expert, Engram/PLE table (110.6 GB `per_layer_token_embd.weight` IQ4_NL, 48 row reads per token from the mapped shard), compressed latents (ratios 0/2/1), indexer and sparse attention (window 128 + top-512 compressed, sink logits, candidate block masks), grouped low-rank attention output (8 groups of rank 1024), four hyper-connection streams per token. |

The model family is selected from `general.architecture`; split GGUFs are resolved from
`split.no` / `split.count` / `split.tensors.count` and every shard header is parsed. Tensor payloads
stay in read-only memory-mapped shard files (`artifact/mapped_file.cpp`); RAM therefore holds no
model weights, only metadata, bounded staging buffers, and reclaimable OS file cache.

## 2. Quantized formats

The streaming runtime decodes GGML blocks directly on the device (`src/rdna2/ops/ggml_quant.cuh`,
`ggml_ops.hip`):

- Dense: F32, F16, BF16.
- Legacy/GGML K-quants: Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL.
- I-quants used by the local models: IQ2_XXS, IQ2_XS, IQ1_M.
- PTQ1_0 remains on the dense `qwen35` path.
- Direct FP4: **NVFP4 (GGML type 40)** and **MXFP4 (GGML type 39)**, including native
  dequantization and matrix products for both.

### NVFP4 / MXFP4 reference math

GGUF NVFP4 block: 64 values in 36 bytes: `d[4]` UE4M3 scales (one per 16-value sub-block) followed
by `qs[32]` E2M1 code bytes. In each 16-value sub-block, code byte `j` holds value `j` in the low
nibble and value `j + 8` in the high nibble. UE4M3 has E4M3's 4 exponent bits (bias 7) and 3
mantissa bits, subnormals included; GGUF scales are non-negative (`0x00` and `0x7F` decode to zero,
matching llama.cpp). E2M1 values are `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with sign bit 3 (code 8 is
`-0`, which contributes nothing). The exact value is `E2M1(code) * UE4M3(scale)`, and the global
`weight_scale_2` can be folded once per output row when the format is extended to side tensors.

GGUF MXFP4 block: 32 values in 17 bytes: one E8M0 scale byte `e` and 16 code bytes; value `j` is the
low nibble of byte `j` and value `j + 16` its high nibble, with value `E2M1(code) * 2^(e - 127)`.

The exact E2M1/UE4M3 decode and the GGUF block layout are ported from Nibbler's NVFP4 specification
and reference math: Nibbler, MIT License, Copyright (c) 2026 Helge Keck
(`docs/spec/05-nvfp4.md` in `HelgeMagnusKeck/Nibbler`); the GGUF type 40/39 block definitions follow
llama.cpp (`ggml-quants.c`, `ggml-common.h`, MIT License, ggml-org/llama.cpp).

## 3. Memory model (strict budgets)

`EngineOptions::vram_weight_cache_mib` (default 2048 MiB) bounds the streaming weight cache:

- One contiguous device pool of `slots = floor(budget / 1 MiB)` slots of 1 MiB.
- Startup pins hot dense tensors in priority order while capacity remains (output head first, then
  model-specific hot dense tensors; for DeepSeek-V4.1: head, Engram projections, HC mixers,
  attention Q/KV low-rank projections and as many Q projections as fit).
- All other weight tiles are read from the mapped shard into one of two 1 MiB pinned bounce buffers
  and copied to an LRU slot. No tile can exceed one slot; expert tensors are sliced by whole
  experts into tiles.
- Resulting device memory is `slot_count * 1 MiB` for the pool plus the model-independent
  workspace and latent/KV state. For DeepSeek-V4.1 at `max_context=1024`, `prefill_chunk=64`
  (effective chunk 64): workspace 73,508,864 B, latent/window caches 17,158,144 B. With a 512 MiB
  cache the trace allocation trap measured 639,407,296 B live device bytes; with the 2048 MiB cache
  it measured 2,250,020,032 B (difference exactly 1,610,612,736 B = 1536 MiB). Both settings
  produced identical generated token IDs (`5, 5`) in the 2-token e2e; the arithmetic smoke prompt
  at 2048 MiB produced `4`.

Host memory is bounded similarly: model weights are not copied; pinned staging is small
(16 MiB row staging, 2 x 1 MiB weight bounce, plus per-architecture route/top-k/score pinned
buffers bounded by chunk and context). DeepSeek-V4.1's 110,595,290,816-byte Engram table is mapped
and read a row at a time (144 bytes per row) so only the OS page cache grows on demand. Measured
process private memory for model construction was ~502 MiB for DeepSeek-V4.1 (independent of a 512
or 1024 MiB cache setting), ~226 MiB for Qwen3-Coder, and ~177 MiB for DeepSeek-Coder-V2; working
sets also include the touched mapped-file pages, which are file-backed and reclaimable.

_Note:_ `test_e2e` and `test_smoke` expose the budget for experiments (`--cache-mib N` on
`test_e2e`, `NINFER_RDNA2_CACHE_MIB=N` on `test_smoke`); the production default remains 2048 MiB.
DeepSeek-V4.1's prefill chunk is capped at 64 tokens to keep its streamed workspace bounded and to
fit the window/compressed caches in the LRU budget.

## 4. DeepSeek-V4.1 implementation notes

- **Hyper-connections**: `h` is `[T][4][5120]` FP32. Each site computes 24 mixes with
  `hc_*_fn` (F32), runs 20 Sinkhorn iterations (`hc_split`), pre-mixes the streams for the sublayer
  input (BF16 rounding at the release's boundaries), and post-mixes the sublayer output into the
  four streams. The first layer's attention input uses stream 0; FFN input uses the attention
  site's pre-mix, while the next layer's attention and the final head collapse use the previous
  FFN site's pre-mix.
- **MLA attention**: low-rank Q (1280) with per-rank RMSNorm, low-rank KV latent (512) with
  RMSNorm and adjacent-pair RoPE on the last 64 values; FP8 window rows (528 B: 512 E4M3 codes +
  16 E8M0 scales) in a per-layer ring sized `round_up(window + chunk, 256) = 256`.
- **Compression**: ratio 2 layers pool consecutive token pairs with softmax gate weights (previous
  row in call or a 16-slot tail across chunks), ratio 1 layers compress every token; compressed
  latents and indexer keys are stored in packed E2M1/scale caches (288 B and 64+4 B rows).
- **Indexer and sparse attention**: indexer Q/key use FP4 E8M0 rounding (queries) and E4M3-scaled
  FP4 latents; scores use ReLU dot products over 32 heads × 128 dims with scaled head weights.
  Candidate block selection at layer 20 keeps the best 2048 blocks of 8 positions (last block
  pinned); later index sources restrict to those blocks. Per-row top-k is 512 positions, sorted
  ascending, with `-1` padding. Sparse attention attends over the 128-position window plus selected
  compressed latents and includes one learned sink logit per head. Selection helpers live in
  `src/rdna2/runtime/ds41_select.h` and are unit-tested.
- **Output projection**: de-rope + BF16 + FP8 per 32 values, grouped low-rank `output_a`
  (`[G][T][4096]`), BF16-rounded latent, then `output_b`; FFN experts use clamped SwiGLU
  (BF16 rounding before clamp, limit 10) and sqrt-softplus routing with bias + 1.5 scale.
- **Engram**: layers 1 and 14 hash the token and previous 3 compressed token IDs per head
  (`ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`, `engram.token_map`),
  gather 24 IQ4_NL rows of 256 values per module from `per_layer_token_embd.weight`, project
  through `engram_kv` (width 25600), and gate the shared value into each stream.
- **Head**: final collapse uses the last FFN site's pre-mix with `output_norm`, then the Q5_K
  output head (129,280 rows).

### Observed behaviour (RX 6700 XT, Windows 11 WDDM, 48 GB host RAM, model on C:)

- Prompt `"What is 2+2? Answer with one number."` (21 tokens) with chat template → `4`, stop token,
  prefill 24.0 s, one decode step 1.69 s (cache 2048 MiB; the 512 MiB e2e run produced the same
  token IDs as the 2048 MiB e2e run).
- Prompt `"Count from one to three, separated by commas. Do not explain."` → `1, 2, 3` (7 tokens,
  31 prompt tokens, 21.5 s prefill + 12.0 s decode for 6 decode steps).
- 271-token long-context prompt (crosses multiple 64-token chunks and the 128-token window) asking
  `"seven times eight"` → `56` (121.5 s prefill, 1.84 s decode).
- e2e `gen` test token IDs `5 5` are identical with 512 MiB and 2048 MiB weight caches.

These timings are dominated by streaming dense and expert weights from the mapped 191 GB file
through the bounded cache; the trace below quantifies the split between kernel time and host
staging/disk time.

## 5. Instrumentation and trace

The generic runtime uses the same always-compiled `Trace` (`--trace PATH`) as the dense path:

- Every kernel in `ggml_ops.hip` and `ds41_ops.hip` takes a per-launch `TraceSlot` and per-block
  32-bit end-timestamp slice. `TraceBlockGuard` records start at block 0 thread 0 and end from
  every active block's thread 0 on all exit paths (including early returns). No HIP events are
  recorded per op.
- `GenericRuntime` opens `Trace::OpScope` rows for every logical operation (linear tiles including
  weight staging, gathers/dequant, RMSNorm/RoPE/cache writes, hyper-connection stages, compressor,
  indexer, sparse attention, output projection, routing, clamped SwiGLU, scatter-add, shared
  expert and Engram). Weight-cache uploads and D2H/H2D staging copies are recorded as transfers;
  host synchronisations are recorded as sync rows.
- `Trace::finish()` emits the eight trap rows (dispatch, memory, synchronization, allocation,
  transfer, dependency, accuracy, regression), the instrumentation floor, and summary metadata.

Representative trace (DeepSeek-V4.1, 2-token prompt + 2 decode rows, context 256, chunk 64,
cache 512 MiB, after the final code state):

- 6,297 op rows, 20,519 kernel rows, 0 invalid kernel timestamps, no overflow.
- `weight_bytes = 17,315,962,880` B (logical weight bytes summed over linear op calls, including
  pinned-cache hits), `read_bytes = 19,417,813,312` B, `write_bytes = 160,833,376` B,
  `useful_flops = 100.338 GFLOP`, `device_span_ms = 6,408.49`, `kernel_sum_ms = 610.33` (achieved
  3.06 GB/s kernel read bandwidth, 0.0157 TFLOP/s kernel-only). The transfer trap shows 17,431 H2D
  copies totalling 16,783,921,856 B (weight misses and row staging) and 98 D2H copies totalling
  1,040,176 B (routing, top-k selection and the two logits readbacks), so at 512 MiB almost all
  weight bytes still cross the bus.
- Per-op device time is dominated by `linear.ggml` (3,615 calls, 577.3 ms = 94.6% of kernel sum);
  the next largest are `ds41.hc_split` (160 calls, 18.3 ms), `ds41.route` (80 calls, 7.0 ms),
  `ds41.sparse_attention` (80 calls, 3.1 ms), `ds41.hc_pre_norm` (1.8 ms), and the remaining small
  elementwise/cache kernels (<1 ms). The difference between device span and kernel sum is host
  staging, disk/page-cache reads, host synchronisation (124 syncs) and launch gaps.
- Trace-on/off: single-run prefill/decode on the same 2-token workload was 4.200/2.270 s with trace
  versus 4.196/2.277 s without (within ~0.3%, not a statistical claim; later trace runs measured
  4.182/2.263 s and 4.165/2.250 s with the same IDs `5 5`); the trace path flushes per forward
  chunk to recycle timestamp slots, adding one host sync per chunk only when tracing is enabled.
- The `deepseek2` path was traced on the same harness (2-token prompt + 2 decode rows, context 128,
  chunk 16, 512 MiB cache): 4,219 ops, 6,974 kernels, 0 invalid timestamps, 611,761,856 B live
  device allocation, 80.1 ms kernel sum inside a 1,551.5 ms device span, with the same split
  between kernel time and host weight staging.

## 6. Tests and commands

Run from `build/rdna2-dev/bin` with:

```powershell
$env:HSA_OVERRIDE_GFX_VERSION = '10.3.1'
$env:PATH = "$pwd;C:\Windows\System32;C:\Windows"
```

Regression and unit checks:

```powershell
# Dense qwen35 regression (unchanged outputs / scores)
.\ninfer_rdna2_test_e2e.exe 'E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf' scores --context 256
# -> scores -6.73554707 -12.9865961 ; next_after_three=0

# New direct-format tests (NVFP4/MXFP4 decode against host oracle + ds41 selection)
.\ninfer_rdna2_test_gguf_formats.exe
# -> nvfp4 dequant max_abs=0 matmul +0.00162 PASS; mxfp4 dequant max_abs=0 PASS; ds41_select PASS

# Streaming MoE models
.\ninfer_rdna2_test_smoke.exe 'C:\models\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf' 'What is 2+2? Answer with one number.' 2
.\ninfer_rdna2_test_smoke.exe 'C:\models\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf' 'What is 2+2? Answer with one number.' 2

# DeepSeek-V4.1 (first shard path; the runtime resolves shards 2..6)
.\ninfer_rdna2_test_smoke.exe 'C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf' 'What is 2+2? Answer with one number.' 2
# -> text=[4], hit_stop=1

# e2e generation + trace with a strict 512 MiB cache
.\ninfer_rdna2_test_e2e.exe 'C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf' gen --tokens 2 --context 256 --chunk 64 --cache-mib 512 --trace 'C:\temp\ds41_trace.jsonl'
# -> prefill_s=4.1645 decode_s=2.2504 ids 5 5
```

## 7. Known gaps and limitations

- Generic runtime covers `qwen3moe`, `deepseek2`, and `deepseek41`; other architectures still throw
  a clear unsupported-architecture error.
- The runtime is single-sequence through the public `Rdna2Engine` API (no serving, concurrency
  batching, prefix cache, DSpark drafter, vision, loop adapters, pipeline stages, or tensor
  parallelism for the streaming family yet).
- DeepSeek-V4.1 candidate-block listed-block optimization (scoring only listed blocks when the
  context exceeds 16,384 positions) is not implemented; the candidate mask is applied after
  scoring all visible positions, so results are the same but long contexts cost more indexer work.
- DeepSeek-V4.1 has been verified up to 271-token prompts; the >16,384-position candidate path and
  top-k truncation (`visible > 512` for ratio-1 layers) are covered by unit selection tests and code
  paths but not yet by a full model run at that context length.
- Per-expert host loops still launch one `linear` op per expert with per-expert routing D2H syncs.
  The trace shows the bottleneck is host weight staging/disk transfer (device kernel sum 0.61 s of
  a 6.41 s span on the 512 MiB run), not launch count; grouped/fused expert job tables (as in
  Nibbler) and GPU-side head argmax are identified as future work rather than implemented here.
- No local NVFP4 or MXFP4 model artifact exists on this machine; direct FP4 decode and matmul are
  tested with synthetic blocks/scales against an independent host oracle, not end-to-end weights.
  NVFP4 global `weight_scale_2`/`input_scale` side tensors (used by safetensors checkpoints) are not
  part of the GGUF format and are not yet handled by the runtime.
- Trace slot recycling is done once per forward chunk; very long generations still accumulate op
  and kernel rows in host vectors until `finish()` (the timestamp slots themselves are recycled).
- The full qwen35 trace floor numbers remain in `docs/rdna2/DEEP_TRACE_MAP.md`; generic-runtime
  trace overhead was checked only by single-run parity above.
- Host page-cache behaviour for the 110 GB Engram table and 191 GB shards is OS/disk dependent;
  first touches pay disk latency (the results above were collected with files on a local SSD).
