# RDNA2 optimization worklog

Target: pure HIP/ROCm engine on RX 6700 XT (`gfx1031`, 12 GB VRAM, Windows 11 WDDM,
HIP 7.18). GGUF weights are the source of truth. No CUDA emulation, no dequantized weight
copies, no lossy routing changes, no alternate weight sidecars.

This file is the running record of measured work. Each entry lists the change, the evidence
(command and output), and the remaining gap. New kernels/functions carry Doxygen-style
`/** ... */` comments in source.

## Current verified status (2026-12-27)

### Per-model BPW (from GGUF tensor table, same formula as `artifact_quant_summary()`)

The scanner lives at `$env:TEMP\opencode\bpw_scan.py`; it reproduces the runtime values
exactly for the two checked artifacts (Qwen4 and Llama Q8_0).

| Model | bpw_total | bpw_experts | bpw_other | bpw_embd | params (B) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct-Q8_0 | 8.50129 | 0 | 8.50170 | 8.50015 | 1.236 |
| Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI (Qwen4, 2 shards) | 4.07009 | 3.67361 | 6.28526 | 4.49303 | 131.622 |
| Qwen4-35B-A3B-Uncensored-AD-Q4_K_M | 5.47988 | 5.17175 | 8.87151 | 5.57941 | 76.857 |
| Qwen3.5-35B-A3B-UD-Q4_K_XL | 4.54147 | 4.48125 | 5.22203 | 5.47035 | 34.661 |
| Qwen3.5-9B-Q4_K_M | 5.09540 | 0 | 4.98176 | 5.46004 | 9.197 |
| Qwen_Qwen3.6-35B-A3B-Q4_K_L | 5.10382 | 4.93293 | 6.64649 | 8.27320 | 35.505 |
| Qwen3-Coder-53B-A3B-…-Q4_K_M | 4.85473 | 4.84375 | 5.28216 | 4.98368 | 52.964 |
| Gemma 4 26B A4B Q2_K_XL | 3.33882 | 3.05834 | 6.46122 | 5.52153 | 25.233 |
| Gemma 4 26B q4_0-it | 4.57289 | 4.50000 | 4.75251 | 5.83340 | 25.233 |
| Gemma 4 31B q4_0-it | 4.59588 | 0 | 4.50139 | 5.14709 | 30.697 |
| DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M | 5.27702 | 5.29487 | 4.92304 | 5.31211 | 15.706 |
| K2-Horizon-MoVA-36B-A4B-Q4_K_M | 4.77642 | 4.74978 | 4.82663 | 5.24075 | 37.445 |
| GLM-4.7-Flash-Q4_K_M | 4.84200 | 4.82880 | 4.93677 | 5.08043 | 29.943 |
| Whittle-Next-27B-A3B-v4.4-Q5_K_M | 5.70205 | 5.67708 | 6.06425 | 5.67444 | 27.553 |
| Tiel-Coder-35B-A3B-MTP-APEX | 6.00617 | 5.95020 | 7.27930 | 6.09014 | 35.505 |
| Ornith-1.5-122B-UD-IQ2_XXS | 2.69307 | 2.57823 | 4.99841 | 4.55268 | 124.635 |

Conclusion: the Qwen4 artifact is already a low-bit total (4.07 BPW) because its expert
weights are 3.67 BPW. Its speed problem is not a high BPW: traces show ~93 GB H2D for a
3864-token prefill and ~23 s of host/transfer idle time, plus 1.49 s in the INT8 attention
kernels before the fix below.

### Measured runs

**Llama-3.2-1B-Instruct Q8_0, 4k context, 28-token prompt** (`--tokens 16 --context 4096
--warmup 1 --ids`, default environment):

| Route | Prefill tok/s | Decode tok/s | IDs |
| --- | ---: | ---: | --- |
| default before policy | 796.6 | 210.32 | `1283 574 61914 555 …` |
| `ROCMINFER_RDNA2_DOT4=1` before policy | 2534.3 (median of 3) | 210.52 (median of 3) | same |
| default with `KernelPolicy` (`a8-dot4-q8-family`) | 2541.6 / 2556.9 / 2544.0 (median 2544.0) | 210.30 / 209.43 / 209.63 (median 209.63) | same |
| llama.cpp ROCm (`llama-bench -p 28 -n 16 -r 3`) | 2500.36 ± 304.23 | 205.66 ± 0.94 | — |

Long prompt (2241 tokens): default 1388.2 / 1392.6 tok/s prefill, 77.22 / 77.21 tok/s
decode, IDs `9842 264 2875 3446 922 264 12585 6975`; explicit DOT4=1 gives 1390.3 / 77.09
with the same IDs.

**Qwen4 Task A** (`E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf`, prompt
`$env:TEMP\opencode\taskA_q4.txt`, 3864 tokens, `--tokens 2 --context 8192 --chunk 1024
--ids`, `ROCMINFER_RDNA2_KV_INT8=1`, default policy):

| State | Prefill tok/s | Decode tok/s | IDs |
| --- | ---: | ---: | --- |
| documented host baseline (earlier build) | 123.4 | 5.84 | `6065 0` |
| after P0 fixes (trace run) | 78.7 traced | 15.35 traced | `6065 0` |
| after grouped INT8 attention (trace run) | 95.0 traced | 16.93 traced | `6065 0` |
| after `read_batch` plane reads (trace run) | 104.6 traced | 20.12 traced | `6065 0` |
| final clean runs (no trace) | 109.2 / 110.4 / 110.6 (median 110.4) | 20.72 / 23.03 / 22.94 (median 22.94) | `6065 0` |

Traced A/B (same command, trace enabled) on the 3864-token Task A run:

| Trace metric | after P0 fixes | after grouped INT8 + read_batch |
| --- | ---: | ---: |
| device span | 48858.5 ms | 36662.3 ms |
| kernel sum | 14245.0 ms | 13363.3 ms |
| idle gaps | 34613.5 ms | 23299.0 ms |
| H2D bytes | 93.12 GB | 92.10 GB |
| `attention_gqa_int8_kernel` | 24 launches, 899.2 ms | replaced by `attention_gqa_int8_grouped_kernel` 24 launches, 263.7 ms (3.41× faster) |
| `qwen4_qsa_sparse_attention_int8` | 36 launches, 591.7 ms | grouped 24 launches 518.3 ms + ungrouped 12 launches 4.3 ms |
| `matmul_tile64x128_kernel` | 816 launches, 4236.1 ms | 816 launches, 4210.5 ms |
| `grouped_moe_gate_up_silu_r2_kernel` | 3434 launches, 3973.8 ms | 3295 launches, 3879.1 ms |
| `grouped_moe_down_r2_kernel` | 3434 launches, 1969.4 ms | 3295 launches, 1953.2 ms |

The remaining Qwen4 wall-time cost is dominated by idle gaps (23.3 s) from host-side
expert staging/disk reads (93 GB H2D) and by the grouped MoE/matmul kernels, not attention.

## Changes landed

1. **Dense Q8_0 default policy** (`src/runtime/kernel_policy.h`,
   `src/runtime/gguf_runtime_impl.h`): `KernelPolicy` selects `a8-dot4-q8-family` for
   dense Q8_0 artifacts by default while keeping other families opt-in. Explicit `--a8` /
   `ROCMINFER_RDNA2_DOT4` and `NO_*` switches still win. Qwen4 stays `a16-fp32` / `fp32`
   by default.
2. **Q8_0 tiled correctness oracle** (`tests/ops/test_q8_tiled.cpp`, `CMakeLists.txt`):
   compares tiled32/tiled64 against the NT4 dense-i8 route over 7 shapes including tails
   and non-256 K (`max_abs <= 2.44e-4`, `cosine=1.000000000`). Tiled Q8_0 is enabled by
   default again; `ROCMINFER_RDNA2_Q8_TILED=0` forces the fallback.
3. **Attention GQA prefill high-reuse fix** (`src/ops/ggml_ops.hip`,
   `attention_gqa_prefill_kernel`): allows `q_per_kv` up to `8 * NQ` (32 for D <= 256,
   16 for D = 512) and adds the `tloc < bq` validity guard so trailing warps do not read or
   write another tile's rows. Qwen4 geometry (24 Q / 2 KV = 12, D=256, bq=2) now selects
   the kernel.
4. **QSA grouped-tree shared-memory mask fix** (`src/ops/qwen4_ops.hip`,
   `qsa_sparse_attention_bf16_grouped_tree_kernel`): `s_ok[kBatch]` is now initialized per
   staged position from the ancestor bitmask and bounds before the shared KV is consumed.
   Previously the shared array was read uninitialized.
5. **GQA-shared INT8 dense attention** (`attention_gqa_int8_grouped_kernel` in
   `src/ops/ggml_ops.hip`): one workgroup per (token, KV head), one warp per query head of
   the KV group, K/V int8 rows and scales staged once in shared memory per 16-position
   batch. Used for prefill (`tokens >= 8`, `q_per_kv` in 4..32); small decode batches keep
   the per-head kernel for parallelism. Measured 899.2 ms -> 263.7 ms on Task A.
6. **GQA-shared INT8 QSA sparse attention** (`qsa_sparse_attention_int8_grouped_kernel`
   in `src/ops/qwen4_ops.hip`): same grouping for selected/tail rows, including the
   optional verification tree parent mask. Used for `tokens >= 8`, `q_per_kv` in 4..32.
7. **Concurrent plane reads** (`WeightCache::read_planes_into`, `ExpertStore::read_expert`):
   plain-layout expert planes are read with one `MappedFiles::read_batch` (2-3 overlapped
   reads per expert) instead of serial `read_at` calls. Task A traced idle gaps fell from
   26.73 s to 23.30 s.
8. **Removed duplicate Q8_0 prepack VRAM reservation** in the `GenericRuntime::Impl`
   constructor (the same reserve block was executed twice, subtracting the reserve twice
   when present).
9. **Attention oracle test** (`tests/ops/test_attention_oracles.cpp`, ctest
   `ops_attention_oracles`): CPU-softmax oracles for dense GQA prefill, dense GQA INT8
   grouped, QSA grouped tree, QSA INT8 grouped; also asserts kernel selection through a
   trace. All cases `max_abs <= 4.77e-7`, `cosine=1.000000000`.

Full verification after these changes: `cmake --build build -j 9` RC=0;
`ctest --test-dir build --output-on-failure` = 14/14 passed
(`core_device`, `artifact_gguf`, `text_tokenizer`, `text_grammar`, `text_unicode`,
`text_jinja`, `text_chat_template`, `adaptive`, `riscv`, `ops_types`, `ops_q8_tiled`,
`ops_attention_oracles`, `moe_streaming`, `pure_rocm`).

## Paper triage (external research)

Screening rule: a paper is directly actionable only if it can improve the existing pure-ROCm
GGUF inference paths **without** retraining weights, changing the router/block selection, or
shipping an alternate weight sidecar. Papers that require training/distillation are recorded
as future architecture work only.

| Paper | Verdict | Reason / applicability |
| --- | --- | --- |
| 2610.42147v2 Latent Sparse Attention (LSA) | Future only | Clusters keys in a learned latent space; needs trained index projections and CUDA SGLang kernels; targets 1M–10M context. Replacing QSA selection would change routing/output. |
| 2610.42112v2 ZHA | Future only | Tree indexer with learned reference queries trained by KL distillation on 1B tokens; modelled gains start ~48K vs dense, ~0.48M vs MSA; optimized kernels are not released. |
| 2612.13265v3 How Predictable Is Expert Routing in MoE Models? | Useful guidance | Measures predictability: ~90% next-token activation predictable, ~17% after 64 steps; trained predictor recovers about half of next-step predictability; 12–14% modeled decode saving on edge. Supports bounded lookahead prefetch and cache design; any trained predictor would need weights not present in current GGUF. |
| 2509.02408v1 Cache Management for MoE LLMs | Useful guidance | Formalizes layered MoE expert paging; shows LRU-like policies have good competitive ratios and proposes a layer-based LRU extension. Applicable to WeightCache host/VRAM eviction policy without model changes. |
| 2511.10676v1 Pre-Attention Expert Prediction and Prefetching | Future only | Lightweight trained linear pre-attention routers (93–98% accuracy on cited models). Requires training and extra predictor weights not in GGUF; relevant only if predictor weights are admitted into the artifact format. |
| 2412.14219v2 Survey on MoE Inference Optimization | Reference | Taxonomy of model/system/hardware MoE optimizations; useful checklist, no new kernel to implement directly. |
| 2606.19348v1 DeepSeek-V4 technical report | Family reference | CSA+HCA hybrid attention, mHC, Muon; 1M context. Relevant to the DeepSeek family correctness/architecture notes, not an immediate RDNA2 speed fix. |
| 2606.09079v3 FlashMemory-DeepSeek-V4 (LSA) | Future only | Trained neural memory indexer with backbone-free decoupled training; changes selection/output, not usable with existing GGUF. |
| 2609.07008v2 RedKnot-MLA | Future only (serving/prefix cache) | Offline/online head partition and reuse for DeepSeek-V4 MLA; requires new preprocessing and model-specific serving; potential future prefix-cache work. |
| 2610.17202v1 MLAfication | Not applicable | Converts MHA/GQA models to MLA via distillation and changed weights; cannot be applied to existing GGUF inference. |
| 2607.05147v1 DSpark | Partly relevant (decode) | Confidence-scheduled speculative verification + semi-autoregressive drafter. Our engine already has DSpark/DFlash2 support; the confidence-scheduled verify length is a future decode tuning item after current prefetch/attention costs. |
| 2601.07372v2 Conditional Memory via Scalable Lookup (Engram) | Family reference | Architecture primitive (N-gram conditional memory) already represented in the Qwen3.5/Qwen4 Engram/PLE code; not a generic speedup. |
| 2410.07499v1 Dense Optimizer | Not applicable | Convolutional-network architecture search on CIFAR; unrelated to LLM inference. |
| 2408.10613v3 tDRO for LLM dense retrieval | Not applicable | Training-time retrieval data reweighting; unrelated to inference speed. |

## Next measured priorities

1. **Host-staging idle gaps (23.3 s, 93 GB H2D)**: inspect per-layer expert read volume and
   prefetch hit rate; evaluate larger bounded prefetch ring / fewer plane copies / mapped
   zero-copy uploads while keeping host RAM bounded. Do not preload the full expert set.
2. **Grouped MoE + dense matmul kernels**: `matmul_tile64x128_kernel` 4.21 s and grouped
   MoE 5.83 s dominate kernel time after attention. Tune tiling / V_DOT4 coverage per family.
3. **Attention remaining cases**: small-batch decode still uses per-head INT8 kernels
   (`attention_gqa_int8_kernel`, `qsa_sparse_attention_int8_kernel`) for parallelism; evaluate
   split-K grouped variants if decode attention becomes dominant at longer context.
4. **Per-family validation**: run the same traced baseline and oracle checks for qwen3moe,
   qwen35moe, gemma4, deepseek2, deepseek4, dense, flint, k2, laguna and inkling2, and
   record BPW + IDs per family.
