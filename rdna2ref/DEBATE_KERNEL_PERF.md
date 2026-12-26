# RDNA2 Kernel and Runtime Performance — Adversarial Review, Waterfall, Fishbone and Optimization Plan

Target: `C:\Users\rr\Desktop\RocmInfer\infer-latest` (read-only review; no source changes in this task).
Hardware: AMD Radeon RX 6700 XT (`gfx1031`, 40 CU / 20 WGP, wave32, 12 GB VRAM, 3 MB L2 + 96 MB Infinity Cache, 64 KiB LDS/workgroup, 2.51 GHz measured sustained), Windows 11 WDDM, ROCm 10.x / HIP 7.18.
Models in scope: Qwen4-35B-A3B (`qwen4exp`), DeepSeek-V4.1-Flash (`deepseek41`), DeepSeek-V4-Flash (`deepseek4`), Qwen3-MoE (`qwen3moe`), DeepSeek-V2-Lite (`deepseek2`), dense Qwen3.5 PTQ1_0 (`qwen35`), plus the shared GGML streaming runtime.

Confidence labels used in every number below:

| Label | Meaning |
|---|---|
| **M** | Measured, with raw evidence already in `profiles/rdna2/` or `docs/rdna2/` |
| **C** | Code-derived (read directly from the cited lines; arithmetic is deterministic) |
| **E** | Estimate/hypothesis with assumptions stated; must be closed by a microbenchmark in §8 |

Baseline numbers supplied with the task and cross-checked against the repository:
- Qwen4-35B-A3B: prefill ~7.4 s for 35 tokens, decode ~0.22 s/token (crude). No Qwen4 trace exists under `profiles/rdna2/traces/`; explanation below is code-derived (**C**) plus estimates (**E**). Decisive experiment specified in §8.
- Dense Qwen3.5-2B PTQ1_0: ~14.6 ms prefill for 24 tokens, ~2.47-2.55 ms/token decode. `DEEP_TRACE_MAP.md` records the measured medians **14.620 ms** prefill / **2.549 ms/tok** A16 and **9.393 ms** / **2.204 ms/tok** A8 (**M**).

---

## 0. Executive verdict — ranked top findings

| # | Finding | Evidence | Cost (current → after fix) | Fix IDs |
|---:|---|---|---|---|
| 1 | **Qwen4/DS41 prefill timer includes `plan_query_cache()`**, which by default may spend up to 5.0 s synchronously dropping all streaming entries and loading experts tile-by-tile (with 2-bounce event waits) *before* `prefill_end` is sampled. | `engine.h:35` (`query_plan_seconds = 5.0`), `gguf_runtime.cpp:1038-1043` (`deadline`, `drop_streaming_entries`), `3837-3856` (`plan_query_cache()` called after the prompt loop but before `prefill_seconds`). | **Qwen4 reported prefill −2.5 to −4.5 s** (E; out of ~7.4 s) just from removing the blocking planner from the forward path; up to **−5 s** for DS41/Qwen3-MoE/DS2 cold first call. Decode unchanged directly, but planner state is wiped and rebuilt on every call. | P0.1 |
| 2 | **The 1 MiB shared tile cache wastes 18-44 % of expert slot bytes** for Qwen4 (gate/up 590 KB and down 721 KB/860 KB each occupy a full 1,048,576 B slot, 56-82 % fill, 3 slots per expert) and uses the same 1 MiB granularity for the host cache. With the default 4 GiB host cache, Qwen4 caches only ~1,365 of 10,240 experts in RAM even though all 19.1 GiB fit in 48 GB RAM. | `gguf_runtime.cpp:33`, `129-153`, `308-334`, `359-419`, `954-980`; model bytes from `MOE_EXPERT_TIER_RESEARCH.md:527-563`. | **Qwen4 decode −40 to −80 ms/token** (E, mostly from raising host/VRAM hit rate and removing tile staging overhead); VRAM expert capacity rises ~1.4-1.6× at the same byte budget; **prefill H2D ops/events cut ~3×**. | P0.2 |
| 3 | **Every streaming weight tile is fetched by synchronous `ReadFile` under a per-file mutex, copied through one of two pinned 1 MiB bounce buffers, then `hipMemcpyAsync` with a per-tile event wait.** There is no async I/O, no queue depth, no prefetch overlap, and no direct DMA from a host slot. | `mapped_file.cpp:177-212` (`SetFilePointerEx`+`ReadFile` under mutex), `gguf_runtime.cpp:374-419` (bounce wait lines 378-381), `994-1143` (planner). | DS41 512 MiB trace: **16.78 GB H2D in 17,431 copies, 6.408 s device span vs 0.610 s kernel sum; 90 % is host staging/gaps** (M: `STREAMING_MODELS.md:154-163`). DS41 271-token prefill 121.5 s is explained by ~254 GB of per-chunk expert reads at ~2.1-2.4 GB/s (§4.3). Async IOCP + coalesced extents + depth-16 ring targets **2.5-4 GB/s disk and ≥10-20 GB/s overlapped H2D** (E; probe required). | P0.1, P0.2, P0.3 |
| 4 | **Per-layer host route readback blocks the whole pipeline.** Qwen4, DS41, Qwen3-MoE and DS2 copy route ids/weights D2H and call `stream.synchronize()` inside every MoE layer, then regroup on the host and launch one `linear` per active expert. Qwen4 = 40 syncs/token + ~320 expert visits (~1,600-2,400 kernels/token); Qwen3-MoE = 84 syncs/token + ~840 visits (~4,200 kernels/token). | `gguf_runtime.cpp:2112-2116` (Qwen4), `3106-3144` + `3211-3217` (DS41), `3438-3448` (Qwen3-MoE), `2787-2799` (DS2). | **−10 to −30 ms/token** across MoE models from removing syncs/launch gaps alone (E); mandatory before HIP graph capture can even be attempted. Also eliminates host-side `now`/grouping latency hidden between kernels. | P0.3 |
| 5 | **The generic quantized matmul is a scalar-FMA GEMV with FP32 activations loaded from global memory once per weight value, and it re-reads each weight matrix once per 8-token chunk.** At T=35 each dense linear reads weights 5×; at effective chunk 64 it reads them 8×. For `tokens=2..7` it still launches the `TB=8` template with `valid[]` predication. | `ggml_ops.hip:21-141` (one warp per row, lines 59-61/77-78 `x[...]` global load per FMA, lines 167-174 `t0 += 8`), `143-177` (grid `(rows+7)/8`). | Measured DS41 trace: linear is **577.3 ms of 610.3 ms kernel sum (94.6 %)**, kernel-only ≈**32 GB/s / 0.164 TFLOP/s** (corrected arithmetic, §0 finding 12) vs 372 GB/s and 5.48 TFLOP/s FP32. A tiled packed-dot kernel targets **5-8× fewer instructions** (§7 P0.4), turning Qwen4 dense kernel time from ~25-45 ms to ~9-14 ms/token and DS41 4-token kernel sum 610 ms → ~90-180 ms (E). | P0.4 |
| 6 | **DeepSeek-V4.1 prefill scaling is dominated by expert union bytes per chunk, and the runtime forces `chunk_capacity <= 64`.** DS41 U(64) ≈ 167 experts/layer × 40 layers × 8.60 MB = **57.4 GB per 64-token chunk**; a 271-token prompt is 5 chunks ≈ **254 GB** streamed through a 2 GiB cache, which at ~2.1-2.4 GB/s measures ~106-121 s — matching the reported **121.5 s** (M: `STREAMING_MODELS.md:124-125`). | `gguf_runtime.cpp:2469` (`chunk_capacity = min(chunk_capacity, 64)`), `994-1143`; union formula in §10. | Increasing chunk to 256/512 (workspace permitting) collapses the prompt to **one 66 GB expert pass**, and with a 40 GiB host cache + ~4-5 GiB VRAM expert cache only ~21 GB remains on disk: **121.5 s → ~10-15 s** (E; 8-12×). Qwen4 prompts >64 tokens and DS4 have the same super-linear chunk penalty. | P0.5 |
| 7 | **Qwen4 decode is active-expert streaming plus dense kernel inefficiency, not a compute limit.** Per token: dense 2.54 GB + active experts 40×8×~2.0 MB = 0.64 GB. With the current tile cache only ~22-26 % of experts fit VRAM and ~13 % host (default 4 GiB), so ~60-65 % of 0.64 GB is re-staged every token; dense 2.54 GB runs through the scalar kernel. | `MOE_EXPERT_TIER_RESEARCH.md:1170-1174`, `1228-1265`; `gguf_runtime.cpp:1533-1866` pin list; code paths above. | **Crude ~220 ms/token → ~35-55 ms/token with P0** and **~15-25 ms/token with P1 (CPU share + profile/power-law hits)**; dense-only floor ~8-12 ms (E). Cold first-touch prefill remains bounded by 13.75 GB of prompt expert reads from disk (§4.2). | P0.2-P0.4, P1.1 |
| 8 | **Attention kernels are scalar, reread shared KV per query head, and under-occupy the GPU at T=1.** DS41 `sparse_attention` launches only **8 blocks** at T=1 (64 heads / 8 warps per block) on 20 WGPs and decodes E4M3/E2M1 per head separately; DS2 `mla_attention` has 16 blocks rereading the shared latent cache 16× and issues **16 separate MLA-V projection launches per layer**; Qwen4 QSA uses dense GQA with no indexer and hard-fails for `max_context > 2048` while loading `indexer.q_proj/k_proj` weights that are never used. | `ds41_ops.hip:610-668` (grid line 971), `710-783`; `ggml_ops.hip:712-783`, `2750-2758` (16-head loop), `413-491`; `gguf_runtime.cpp:1595-1597`, `1717-1720` (pinned but unused), `2059-2070`; `qwen4_ops.hip` line 18. | DS41 sparse attention 3.1 ms in the 4-token trace (M) and its share grows at long context; split-key 8-warp blocks + shared decode targets **5-10×** on attention at ctx ≥512 (E). DS2 V-projection launch count 16→1 per layer saves **~432 launches/token** (~0.3-0.8 ms + gaps). QSA tiled/grouped flash + indexer gives ~2-4× at 2K context and unlocks >2048 sparse context (E). | P1.2, P1.3, P1.5 |
| 9 | **Qwen4 HC/GDN kernels have 1-block or tiny grids at T=1 and no producer/epilogue fusion.** Per GDN layer: `group_rmsnorm` 4 blocks (×2 HC sites), `hc_lo` **1 block** (×2+final), `hc_read_combine` **1 block** (×2+final), `gdn_controls` **1 block**, `gdn_recurrent` 32 blocks (20 % of CUs idle), `l2norm` 16 blocks ×2, plus separate conv/norm/recurrent/gated-norm kernels. | `qwen4_ops.hip:34-56,58-70,72-94,173-198,200-218,220-235,237-288,290-311,313-371`; `gguf_runtime.cpp:1997-2034`. | ~200-400 launches/token removed and ~80 norm/low-rank kernels fused: **−2-5 ms/token** once streaming is fixed (E); GDN prefill serial-loop scan saves ~0.3-1 ms at T=35 and more at larger chunks. | P1.4 |
| 10 | **Dense Qwen3.5 is well documented but still has large measured headroom.** Decode 2.549 ms/token = linear 1.735 ms (weight floor 1.106 ms) + non-linear dev 0.426 ms + gaps 0.297 ms + boundary ~0.09 ms; prefill T=24 14.62 ms = linear 12.71 ms (6-tile weight reread: 2.47 GB read, 6.63 ms weight floor, 5.87 ms dot2 floor) + non-linear 1.08 ms + gaps/boundary. A8 prefill 9.39 ms = linear 7.49 ms against a 1.106 ms single-pass weight floor and 2.94 ms dot4 floor. | `DEEP_TRACE_MAP.md:14-26,80-150,286-334`; `linear_a16fast.hip:698-826`, `959-1092`, `1339-1386`; `engine.cpp:441-758`. | Decoded 4-trit index sidecar (bit-exact trits, +14 % VRAM) removes the Walk multiply chain: **decode 2.549 → ~1.9-2.0 ms/token A16** (A8 2.204 → ~1.65-1.75). Single-pass token-tiled PTQ GEMM: **prefill 24 T 14.62 → ~8.5-9.5 ms A16** and **9.39 → ~4.8-5.5 ms A8**; T=512 A16 268.6 → ~170-200 ms (E, microbench-gated). | P1.6 |
| 11 | **DeepSeek-V4-Flash (`deepseek4`) is not implemented in this tree, and its Q2_K expert format is unsupported.** `GenericRuntime` initialises/forwards only `qwen3moe`, `deepseek2`, `deepseek41`, `qwen4exp`. `gemm_type_id` has no type 10 (Q2_K) and `ggml_quant.cuh` has no Q2_K decoder, yet the local DeepSeek-V4-Flash uses Q2_K for all routed down projections. | `gguf_runtime.cpp:76-97` (type table), `874-893` and `3573-3590` (arch dispatch), `init` throws at 891; `ggml_quant.cuh:32-88` (no Q2_K); model bytes in `MOE_EXPERT_TIER_RESEARCH.md:542-552`. | **Blocker**: zero measured speed today. Implementation target from MOE sizing: decode **~75-130 ms/token** (6-12 tok/s) and warm chunk-512 prefill **~50-150 tok/s** (E) once P0 tier + grouped kernels exist. | P2.1 (blocker) |
| 12 | **Instrumentation/reporting and several code defects distort attribution.** (a) Almost all `NINFER_TRACE_CALL` kernels report 0 read/write bytes and 0 flops (`gguf_runtime.cpp:23-24`); (b) `STREAMING_MODELS.md:154` labels 3.06 GB/s and 0.0157 TFLOP/s as "kernel-only", but those are device-span-normalised (kernel-sum-normalised values are ~32 GB/s and 0.164 TFLOP/s); (c) `plan_query_cache` and host staging have no dedicated op/phase row; (d) `test_e2e`/`bench_e2e` expose neither `query_plan_seconds` nor `host_expert_cache_mib`; (e) `meta_of` silently truncates non-multiple tensor widths; (f) `route_topk_kernel` has a dead placeholder loop and computes an unused `selected_sum`; (g) `pin_tensor` only pins a whole tensor, so partially fitting dense tensors can later pin opportunistically and silently steal expert slots. | `trace.cpp` (op/trap schema), `ggml_ops.hip:496-595`, `gguf_runtime.cpp:105-116`, `202-229`, `251-256`; `test_e2e.cpp:10-67`, `bench_e2e.cpp:22-112`. | No direct speed, but every estimate in this report depends on fixing these before optimization A/B can be trusted. | P0.6, §8 |

---

## 1. Hardware anchors, model geometry and floors

### 1.1 Measured hardware anchors (RX 6700 XT, gfx1031)

| Quantity | Value | Source |
|---|---:|---|
| Sustained DRAM read | 371.97-372.49 GB/s | `probe_g0` (**M**) |
| Effective clock under full load | 2,511.7 MHz (reported 2,424) | `bench_components` (**M**) |
| FP32 FMA32 peak measured | 5.477 TFLOP/s | `bench_isa` (**M**) |
| FP16 HFMA2 / `V_DOT2_F32_F16` | 12.107 / 11.389 TFLOP/s | `bench_isa` (**M**) |
| INT8 `V_DOT4_I32_I8` | 22.701 TOPS | `bench_isa` (**M**) |
| INT4 `V_DOT8_I32_I4` | 48.510 TOPS | `bench_isa` (**M**) |
| Device timestamp + launch floor | 0.04 µs empty slot; 0.5-0.6 µs host launch; ~0.64-0.81 µs between-kernel gap | `DEEP_TRACE_MAP.md:56-57`, `330-334` (**M**) |
| WDDM per-event floor | 24-29 µs elapsed / 41-54 µs host per event pair (why eager stream timestamps are used) | `DEEP_TRACE_MAP.md:58-63` (**M**) |
| Pinned allocation latency | 16/64/256/1024 MiB took 2.08/6.18/25.70/102.55 ms to allocate | `probe_g0` (**M**, allocation not copy bandwidth) |
| HIP graph tiny probe | 1000 eager tiny kernels 1.858 ms; 1000 replays of a 2-kernel graph 2.453 ms | `probe_g0` (**M**) — graph benefit for a 350-node chain is **not** established; must probe (§8) |
| Direct H2D bandwidth (pinned) | **Not probed**; MOE research assumes 20-25 GB/s | `MOE_EXPERT_TIER_RESEARCH.md:1163` — high-priority probe |
| Direct disk read (consumer NVMe reference) | buffered pread QD1 up to 4.2 GB/s; O_DIRECT QD8 ~2.35 GB/s | `MOE_EXPERT_TIER_RESEARCH.md:153-168` (reference host, not this machine) |
| mmap random read | ~0.064 GB/s (fault serialization) | `MOE_EXPERT_TIER_RESEARCH.md:155,166` — directly criticises `files_.at` for row lookups |

### 1.2 Model geometry and active bytes

Exact bytes from `MOE_EXPERT_TIER_RESEARCH.md:532-563, 1170-1174` (headers parsed from local GGUFs, **M**) and architecture code.

| Model | Arch / support | Dense active bytes / token | Expert pool | Expert blob | Active expert bytes / token (all miss) | All-VRAM floor @372 GB/s | Current status / baseline |
|---|---|---:|---:|---:|---:|---:|---|
| Dense Qwen3.5-2B PTQ1_0 | `qwen35` native fast path | 411.3 MB total linear weights | — | — | — | **1.106 ms** linear floor (measured 1.735 ms) | Measured 14.62 ms prefill 24 / 2.549 ms tok A16; 9.39 ms / 2.204 ms A8 |
| Qwen4-35B-A3B Q4_K_M | `qwen4exp` | ~2.54 GB (incl. 540 MB head) | 20.49 GB main (+0.86 GB MTP) | 1.90 MB (30 layers), 2.30 MB (10 layers) | 0.640 GB (40×8×~2.0 MB) | 8.55 ms (dense 6.83 ms) | ~7.4 s prefill 35 tok / ~220 ms tok crude; no trace in repo |
| DeepSeek-V4.1-Flash IQ2_XXS/1_M | `deepseek41` | 5.626 GB (incl. 455 MB head, 216 MB engram_kv) | 66.04 GB (40×192) | 7.74-10.23 MB, avg 8.60 MB | 2.064 GB (40×6) | 20.7 ms | 4.16 s prefill 2 tok / 2.25 s decode with 512 MiB cache; 121.5 s prefill 271 tok / 1.84 s/tok at 2048 MiB |
| DeepSeek-V4-Flash IQ2/Q2_K | `deepseek4` **not implemented** | 7.708 GB (incl. 563 MB head, 1.15 GB shared) | 48.70 GB (43×160) | 7.078 MB | 1.826 GB (43×6) | 25.6 ms | No runtime; `throw architecture 'deepseek4' is not implemented yet` |
| Qwen3-MoE (Qwen3-Coder-53B-A3B) | `qwen3moe` | ~1.3 GB estimated from 84 layers (Q/K/V/O + head) (E) | ~29 GB (84×128, ~2.65 MB/expert) (E) | ~2.65 MB (E) | ~2.27 GB (84×10) | 9.6 ms | Not in repo traces; sourced from `STREAMING_MODELS.md:15` |
| DeepSeek-V2-Lite Q4_K_M | `deepseek2` | ~0.8 GB dense + shared (E) | ~9 GB (26×64, ~4.9 MB/expert) (E) | ~4.9 MB (E) | ~0.76 GB (26×6) | 4.2 ms | 512 MiB trace: 1.55 s span, 80 ms kernel sum for 2-token workload |

> Qwen3-MoE and DS2 active/dense bytes marked (E) are derived from architecture and the file sizes in `STREAMING_MODELS.md`; replace with exact GGUF header counts before quoting in a performance table.

### 1.3 Union-of-experts formula (used throughout)

For uniform top-k routing with `E` experts and `T` tokens in one layer,

```
U(T) = E * (1 - (1 - k/E)^T)        experts touched per layer
bytes(T) = U(T) * layers * blob_bytes
bytes/token(T) = bytes(T) / T
```

| T | Qwen4 (E256 k8 blob 2.00 MB) | DS41 (E192 k6 blob 8.60 MB) | DS4 (E160 k6 blob 7.08 MB) | Qwen3-MoE (E128 k10 blob 2.65 MB E) | DS2 (E64 k6 blob 4.9 MB E) |
|---:|---:|---:|---:|---:|---:|
| 1 | 640 MB/tok | 2.064 GB/tok | 1.826 GB/tok | 2.23 GB/tok | 764 MB/tok |
| 16 | 0.51 GB/tok | 1.64 GB/tok | 1.39 GB/tok | — | — |
| 35 | **13.75 GB** / 35 = **393 MB/tok** | **44.3 GB** / 35 = **1.27 GB/tok** | **29.7 GB** / 35 = **849 MB/tok** | **26.8 GB** / 35 = **767 MB/tok** | **7.9 GB** / 35 = **225 MB/tok** |
| 64 | 17.80 GB / 64 = **278 MB/tok** | **57.4 GB** / 64 = **897 MB/tok** | **44.5 GB** / 64 = **695 MB/tok** | **28.3 GB** / 64 = **443 MB/tok** | **8.14 GB** / 64 = **127 MB/tok** |
| 256 | 20.48 GB / 256 = **80 MB/tok** | 65.8 GB / 256 = **257 MB/tok** | 48.7 GB / 256 = **190 MB/tok** | 28.5 GB / 256 = **111 MB/tok** | ~8.2 GB / 256 = 32 MB/tok |
| 512 | 20.49 GB / 512 = **40 MB/tok** | 66.0 GB / 512 = **129 MB/tok** | 48.7 GB / 512 = **95 MB/tok** | 28.5 GB / 512 = **56 MB/tok** | ~8.2 GB / 512 = 16 MB/tok |

---

## 2. Flowcharts

### 2.1 Request-level dispatch

```text
Rdna2Engine::generate_tokens
 │
 ├─ arch == "qwen35" ──► dense engine.cpp (device-resident 411 MB PTQ1_0 in VRAM)
 │      generate_tokens ──► forward_chunk(prefill T<=chunk) ──► read_argmax
 │                       ──► async device-token decode chain (zero per-token host sync
 │                           when stop unreachable; otherwise 8-step batches)
 │
 └─ arch ∈ {qwen4exp, deepseek41, qwen3moe, deepseek2} ──► GenericRuntime
        Impl::generate_tokens (gguf_runtime.cpp:3808)
          reset_state()  (memset KV/state; WeightCache NOT cleared)
          for prompt in chunks of chunk_capacity:  forward(ids,pos)
          plan_query_cache()          ◄── blocking up to query_plan_seconds (default 5 s)
                                         inside prefill_seconds timing! (line 3848)
          logits_for_hidden(last_row)  ──► linear(head) + synchronize + D2H 1 MB
          argmax_logits_host (CPU)     ──► next token
          loop: forward({token}) ──► logits + sync + D2H + CPU argmax  (per token)
```

### 2.2 GenericRuntime layer pipeline — Qwen4 (`qwen4_forward_chunk`, `gguf_runtime.cpp:1868-2232`)

```text
For each chunk (T tokens):
  [HOST] build pos[]; allocate PinnedBuffer; H2D pos; ▼ stream.synchronize()   (sync #1)
  [HOST] lookup_rows_dequant(token_embd): memcpy mapped row → pin → H2D → dequant kernel
         ▼ stream.synchronize()                                                 (sync #2)
  expand_streams_copy
  For layer l = 0..39:
    if l == PLE layer (1):
       [HOST] hash 16 row ids/token; lookup_rows_dequant(PLE table 14 GB mapped)
              (row memcpy + H2D + dequant + ▼ sync)                            (sync #3)
       linear ple_key(8192×2048), linear ple_value(2048×2048)   [tiled stream]
       group_rmsnorm ×2 → ple_gate → group_rmsnorm → ple_conv → ple_add
    ┌─ HC attention site ──────────────────────────────────────────────────────┐
    │ group_rmsnorm (grid=T×4; T=1 → 4 blocks)                                 │
    │ linear hc_attn_down_inject (260×8192) [~1.2 MB weight, 2 tiles]          │
    │ hc_lo (grid=ceil(T×256/256); T=1 → 1 block!)                             │
    │ linear hc_attn_up (8192×256) [~1.2 MB, 2 tiles]                          │
    │ hc_read_combine (grid=T; T=1 → 1 block!)                                 │
    └──────────────────────────────────────────────────────────────────────────┘
    if recurrent (GDN, ~30 layers):
       linear attn_qkv_gate (12288×2048 ~14 MB, ~14 tiles)
       linear ssm_beta_alpha (64×2048)
       gdn_conv_silu (32 blocks, sequential t) → l2norm q (16 blocks×32) → l2norm k
       gdn_controls (1 block at T=1!) → gdn_recurrent (32 blocks×512 th, serial t)
       gated_norm_gate (T×32 blocks of 32 th) → linear ssm_out (2048×4096)
    else (QSA, ~10 layers):
       linear attn_q (2×4096×2048 = 8192×2048) → qsa_extract_qg
       rmsnorm_heads(q) + rope(q) → linear attn_k → linear attn_v
       rmsnorm_heads(k) + rope(k) → kv_store_bf16 → attention_gqa_f32 (naive dense,
       no indexer, grid=T×16 blocks of 128 th, O(context) per key) → gate_mul
       linear attn_output (2048×4096)
    hc_post (grid-stride, up to 4096 blocks)
    ┌─ HC FFN site ─────────────────────────────────────────────────────────────┐
    │ group_rmsnorm → linear hc_ffn_down_inject → hc_lo → linear hc_ffn_up      │
    │ → hc_read_combine                                                          │
    └──────────────────────────────────────────────────────────────────────────┘
    MoE:
       linear ffn_gate_inp (256×2048) → route_topk (+ separate normalize kernel)
       shared_gate (T blocks)
       ═══ HOST: D2H route ids + weights; ▼ stream.synchronize()  (sync per layer!) ═══
       ═══ HOST: count[c E], offsets, grouped_ids/weights; H2D; hipMemset ffn_out ═══
       for each active expert e (T=1: 8; T=35: ~172 per layer):
           linear gate_exps[512×2048, cnt rows, device x_row_ids]  ◄─ cache->acquire
           linear up_exps  [512×2048, cnt rows]                     ◄─ (on miss: sync
           silu_mul                                                  ReadFile + bounce
           linear down_exps[2048×512, cnt rows]                      + H2D + event)
           moe_scatter_add
       linear shared gate/up (512×2048), silu_mul, linear down (2048×512), scale_add
    hc_post (FFN)
  Final HC mixer: group_rmsnorm → linear output_hc_down (256×8192) → hc_lo
                  → linear output_hc_up (8192×256) → hc_read_combine(no inject)
  logits: linear output (248320×2048 Q8_0 = 540 MB pinned) ▼ stream.synchronize()
          D2H 993 KB logits + host argmax 248k floats + ▼ sync
```

### 2.3 GenericRuntime layer pipeline — DeepSeek-V4.1 (`deepseek41_forward_chunk`, `2885-3327`)

```text
Embedding (mapped row lookup) → expand_streams_copy
Loop 40 layers:
  if Engram layer (1, 14):
     host n-gram hash → 24 row ids/token; lookup_rows_dequant(110.6 GB mapped table)
     (memcpy mapped row → pin → H2D → dequant + ▼ sync)
     bf16_round → linear engram_kv (25600×6144) → engram_gate
  HC attention: linear hc_attn_fn (24×20480) → hc_split (20-iter Sinkhorn)
     → hc_pre_norm (collapse streams + RMS + BF16)
  Attention:
     linear q_a (1280×5120) → linear kv (512×5120) → rms_rows → linear q_b (32768×1280)
     rotate_heads(q) → kv_post (norm+RoPE+FP8 window ring #pragma unroll)
     if kv_source (ratio 0/1/2): linear compressor_kv (+gate) → compress/tail
         → linear index_attn_k (128×512) → latent_post (FP4/FP8 caches)
     if index_source:
         linear index_attn_q_b (4096×1280) → rotate_heads_index(fp4)
         linear index_proj (32×5120) → index_scores (warp per (t,j), 32 heads serial)
         ═══ HOST: D2H T×width scores; ▼ sync; CPU select_candidates/select_topk
             (allocates vectors per row, partial_sort); H2D topk (+mask); ▼ sync ═══
     sparse_attention: one warp per (t, head); grid = ceil(T×64/8) = 8 blocks at T=1;
         window 128 + topk 512, per-head E4M3/E2M1 decode, warp reduce per key
     attention_output (de-rope+BF16+FP8 grouped) → 8× linear output_a (1024×4096)
         → bf16_round → linear output_b (5120×8192) → hc_post
  HC FFN: linear hc_ffn_fn → hc_split → hc_pre_norm
  Router: linear ffn_gate_inp (192×5120) → route (sqrt-softplus + bias top-6)
     ═══ HOST: D2H ids/weights; ▼ sync; host grouping; H2D grouped; memset ═══
     for each active expert (40×6=240 visits/token):
         linear gate_exps [2304×5120 IQ1/2, cnt rows] ← cache->acquire (1 MiB tiles)
         linear up_exps, clamped_swiglu, linear down_exps [5120×2304], scatter_add
     shared expert gate/up/clamped_swiglu/down → add → hc_post (FFN)
Final hc_pre_norm(head) → logits linear (129280×5120 Q5_K) + sync + CPU argmax
```

### 2.4 WeightCache dataflow and stalls (`gguf_runtime.cpp:118-458`)

```text
GGUF shard file (mapped + separate read handle with mutex)
   │
   ├─ files_.at()/mapped page fault ──► token_embd / PLE / Engram row lookups  [unbounded OS cache; slow random faults]
   │
   └─ files_.read_at() (blocking ReadFile under mutex) ─► 1 of 2 pinned 1 MiB bounce slots
                                                           │
                                                           ▼ hipMemcpyAsync(H2D) + Event
                                                           ▼ on 3rd tile: bounce_events.sync()  ◄── WDDM wait
   VRAM pool: slots = budget/1MiB (budget auto = free - 2GiB; default host cache 4GiB)
     ├─ pinned dense tiles  (pin_tensor succeeds only if ALL tiles fit;
     │                       otherwise opportunistic pinning later steals expert slots)
     └─ unpinned expert/dense tiles (heat = layer*1024+expert; decayed LFU + LRU)
   Host cache: host_slots = host_budget/1MiB (4GiB default) pageable new[] slots
     └─ on VRAM miss: host hit → memcpy host_slot → bounce → H2D (double copy)
                       host miss → read_at → bounce + memcpy to host_slot → H2D

Matmul per tile: linear() loops tiles; each tile matmul_f32 launches
  T=1: 1 kernel matmul_kernel<Type,1>
  T>1: ceil(T/8) kernels matmul_kernel<Type,8>, each re-reading the whole tile weight
```

### 2.5 Dense Qwen3.5 decode/prefill pipeline (`engine.cpp`, already device-resident)

```text
Decode T=1 (per layer, 24 layers: 18 GDN + 6 attention):
  producer_rmsnorm_rotate.attn_input (fused FWHT512 + A16/A8 quant pack)
  attention layers: fused GEMV attn_qkv (3 matrices in one launch) → attention_norm_rope
      → append_kv → attention_forward_default (grid (1,8)=8 blocks! 256 th/block)
      → producer_sigmoid_gate_rotate → GEMV attn_output (+ residual)
  GDN layers: gdn_norm_control_parallel_alpha (32 blocks/token) → rotate_activation
      → fused GEMV gdn_qkv_z → gdn_conv_silu_split → gdn_normalize_qk
      → gdn_recurrent_decode_alpha (256 blocks × 256 th) → producer_gated_norm_rotate
      → GEMV gdn_output (+ residual)
  producer_rmsnorm_rotate.ffn_input → fused GEMV ffn_gate_up → producer_swiglu_rotate
      → GEMV ffn_down (+ residual)
  producer_rmsnorm_rotate.head_input → GEMV head_tied (358 µs) → argmax (2 kernels)
  Whole decode chain is enqueued asynchronously; 366 kernels, 297 µs device gaps.

Prefill T=24:
  Same producers + GEMM dispatch MaxCols=4: each linear re-reads its weight from VRAM
  6 times (grid.y=6), Cols4 global read-only LUT, no activation LUT copy;
  4-token tiles keep VGPR count low but repeat weight decode 6×.
```

---

## 3. Function map

### 3.1 Generic streaming runtime — host control and tier

| Function / site | Lines | Per-token / per-chunk role | Current bottleneck | Planned action |
|---|---|---|---|---|
| `WeightCache::acquire` / `upload` / `alloc_slot` | `gguf_runtime.cpp:234-257, 308-334, 374-419` | Called for every 1 MiB weight tile of every `linear()` | 1 MiB tile rounding; blocking `ReadFile`; bounce event waits; LFU scan over all slots | P0.2 whole-expert tier + async ring; P0.1 |
| `WeightCache::plan_query_cache` | `994-1143` | Runs after prompt, inside `prefill_seconds`; drops streaming pool, loads hottest experts to VRAM/host | Up to 5 s synchronous; repeats each `generate_tokens`; 3 slots/expert waste | P0.1 make optional/async/prewarmed; never inside timed forward |
| `WeightCache::drop_streaming_entries` | `278-286` | Clears all unpinned entries before planning | Throws away warm prompt experts every call | P0.1 |
| `WeightCache::pin_tensor` | `202-229` | Startup pin of dense tensors | All-or-nothing; partial dense tensors later get opportunistically pinned (`can_pin`, `251-256`) and steal expert slots | P0.2 separate dense arena |
| `lookup_rows_dequant` | `1145-1189` | token_embd, Qwen4 PLE table, DS41 Engram table; every chunk/token | Mapped page faults; `memcpy` row → pin → H2D → dequant; `stream.synchronize()` inside and after loop | P0.3 bounded 4 KiB page cache + async gather; no sync |
| `linear` | `954-980` | Every projection / expert tile | Tile loop with host acquire per 1 MiB; calls `matmul_f32` per tile | P0.2/P0.4: whole-expert pointers, one tiled kernel per linear |
| `qwen4_forward_chunk` | `1868-2232` | 40 layers; GDN/QSA/PLE/HC/MoE | Pos H2D+sync; PLE lookup sync; route D2H+sync/layer; HC/GDN small grids; per-expert launches | P0.3, P1.4 |
| `qwen4_logits` / `generate_tokens` | `2234-2239`, `3808-3889` | Per token | 540 MB head GEMV + sync + 993 KB D2H + host argmax + sync | P0.3 device argmax + device-chained decode |
| `deepseek41_forward_chunk` | `2885-3327` | 40 layers; HC/MLA/Engram/compressor/indexer/sparse/MoE | Two syncs per index layer + sync per MoE layer; host top-k vector allocations; sparse attention 8 blocks; expert staging | P0.3, P1.2 |
| `deepseek2_forward_chunk` | `2679-2883` | 27 layers; absorbed MLA + MoE | Per-layer route sync; 16 `mla_v` launches/layer; scalar MLA kernels | P0.3, P1.5 |
| `qwen3moe_forward_chunk` | `3347-3528` | 84 layers; 128 experts top-10 | 84 route syncs/token; ~840 expert visits (~4,200 kernels); weight streaming | P0.2-P0.4 |
| `forward` / `reset_state` / `score_tokens` | `3573-3667`, `3771-3806` | Engine hooks | Trace-enabled path syncs per forward; score_tokens forwards one token at a time | §8 instrumentation; P2 optional batch scoring |
| `gemm_type_id` / `meta_of` | `76-116` | Weight type & geometry validation | Missing Q2_K (type 10); no block-size divisibility check | P2.1, P0.6 |

### 3.2 Generic kernels (`ggml_ops.hip`, `qwen4_ops.hip`, `ds41_ops.hip`)

| Kernel / host entry | Lines | Grid / block (typical) | Issue | Action |
|---|---|---|---|---|
| `matmul_kernel<Type,TB>` / `launch_matmul_type` | `ggml_ops.hip:21-177` | grid=ceil(rows/8), 256 th; T>1 loop `t0+=8` | 1 warp/row; FP32 x global load per FMA; scalar FMA after FP32 decode; weight reread every 8 tokens; `TB=8` used for tokens=2..7 | Replace with format-specialised packed GEMV (T=1) and token-tiled GEMM (T>1), P0.4 |
| `dequant_rows_kernel` | `183-259` | grid=rows, 256 th | Used for embedding/PLE/Engram after mapped row copy; separate sync | Fuse gather/dequant into producer; keep for fallback |
| `rmsnorm_kernel` / `rmsnorm_heads_kernel` | `264-318` | rmsnorm: grid=tokens; heads: grid=tokens×heads, **32 th blocks** | T=1 one block; per-head norm one warp per block | Fuse into linear/producer or multi-head blocks with 256 th |
| `rope_kernel` | `353-382` | grid=tokens×heads, 32 th | cosf/sinf per head per lane; small 1-warp blocks | Fuse with norm+attention/QK prep; precompute cos/sin once per token |
| `kv_store_kernel` | `387-409` | grid=ceil(total/256) | Scalar elementwise; okay | Fuse into attention append where safe |
| `attention_gqa_kernel` | `413-491` | grid=tokens×q_heads, 128 th (4 warps) | One key at a time/per warp with `warp_sum` + exp per key; no GQA K/V sharing; no flash tiling / split-KV; rereads K/V 8× per KV head | P1.3 flash/grouped + split-KV decode |
| `mla_absorb_q4k_kernel` | `651-708` | grid=(tokens, 16 heads), 256 th | Decode Q4_K to FP32 then FMA into 8×512 LDS partials; 16 blocks at T=1 (<40 CU) | P1.5 packed dot4/dot2 + occupancy split |
| `mla_attention_kernel` | `712-783` | grid=tokens×16, 128 th | 16× latent-cache reread; scalar BF16 loads/FMA; per-key warp reduce | P1.5 shared-latent tiled/split-KV |
| `route_topk_kernel` / `route_normalize_kernel` | `496-595` | grid=ceil(tokens/8), 256 th + second kernel | Dead placeholder loop 553-558; unused `selected_sum`; second launch when normalize=true; top-k by repeated warp scan | P0.3 fuse normalize, delete dead code, device top-k |
| `moe_scatter_add_kernel` | `597-613` | grid≤4096, 256 th | Integer div/mod per element; scalar FP32; non-vectorized | P0.4 vectorized deterministic combine |
| `row_store_bf16_kernel`, `gather_rows_kernel` | `615-646` | elementwise | Small launches | Fuse with consumers |
| `expand_streams_copy`, `hc_split`, `hc_pre_norm`, `hc_post`, `rms_rows`, `kv_post`, `rotate_heads`, `compress`, `compress_tail`, `latent_post`, `route`, `bf16_round`, `engram_gate` | `ds41_ops.hip:185-799` | per token / per (token,head); hc_split 1 block/token, 256 th, Sinkhorn on 1 thread | Mostly vectorized float4; decode T=1 has 1-block latency for HC split/pre_norm; Engram row staging sync; small ops add launches | Keep, fuse adjacent (HC split/pre_norm, compressor pair linears, Engram gather) |
| `index_scores_kernel` | `548-585` | grid=((width+7)/8, tokens), 8 warps/block | One warp/(t,j); loops 32 heads sequentially with **5-shfl warp reduce per head** = 160 shfl/key; q reloaded per key warp | P1.2 lane=head / LDS-q / packed-dot kernel |
| `sparse_attention_kernel` | `610-668` | grid=ceil(tokens×64/8), 256 th | **T=1: 8 blocks** on 20 WGPs; 640 keys serial per warp; E4M3/E2M1 decoded per head; online softmax warp reduce per key | P1.2 split-key multi-warp blocks + shared decode + LUT/dot2 |
| `attention_output_kernel`, `clamped_swiglu_kernel` | `670-708` | grid tokens×64 / elementwise | Fine; elementwise output projection | Fuse clamped_swiglu into down linear epilogue (optional) |
| `group_rmsnorm_kernel` | `qwen4_ops.hip:34-56` | grid=tokens×groups; T=1 → 4 blocks | 1 block per 2048-wide stream; 256 th | Fuse with hc_post (produce new h + normed xn) |
| `hc_lo_kernel` | `58-70` | grid=ceil(T×256/256); **T=1 1 block** | Tiny elementwise between two linears | Fuse into hc_down_inject linear epilogue |
| `hc_read_combine_kernel` | `72-94` | grid=tokens; **T=1 1 block** | 256 threads × 8 hidden × 4 streams sigmoid/mul; 1 block | Parallelize over hidden blocks + fuse activation pack for next linear |
| `hc_post_kernel` | `96-111` | grid-stride ≤4096 | Fine | Fuse with next group_rmsnorm |
| `ple_gate_kernel`, `ple_conv_kernel`, `ple_add_kernel` | `113-171` | 1 block per (t,stream) / ceil(channels/256) | Small; PLE layer only (1 layer) | Lower priority; fold add into conv |
| `gdn_conv_silu_kernel` | `173-198` | grid=ceil(8192/256)=32 blocks, sequential t | 32 blocks on 40 CU; scalar per channel; exp per element | Block per 128-ch group to fuse q/k L2 norm; vectorize 4 ch/thread |
| `l2norm_heads_kernel` | `200-218` | grid=T×heads, 32 th | Two launches/layer (q,k); separate from conv | Fuse into conv kernel output |
| `gdn_controls_kernel` | `220-235` | grid=ceil(T×32/256); **T=1 1 block** | 30 launches/token | Fuse into recurrent kernel prologue (per-head block reads ba) |
| `gdn_recurrent_kernel` | `237-288` | grid=32 blocks × 512 th; serial t loop | 32 blocks (8 CU idle); 2 `__syncthreads`/token; state 2 MB/layer; separate gated norm | Fuse gated RMSNorm (BF16 boundary preserved); chunked parallel scan for prefill |
| `gated_norm_gate_kernel` | `290-311` | grid=T×32, 32 th | 30 launches/token; reads rec + z | Fuse into recurrent output / separate vectorized y-split |
| `qsa_extract_qg_kernel`, `gate_mul_kernel`, `shared_gate_kernel`, `scale_add_rows_kernel` | `313-371` | elementwise | 3-4 extra launches per QSA layer | Fuse extract into attn_q epilogue, gate_mul into attention epilogue, scale_add into down epilogue |

### 3.3 Dense Qwen3.5 kernels (`linear_a16fast.hip`, `linear_a8.hip`, `producer_fused.hip`, `qwen35_ops.hip`, `engine.cpp`)

| Kernel / function | Lines | Issue | Action |
|---|---|---|---|
| `Walk`, `walk_next_keep`, `block_fast_cols1_2chain`, `block_fast_cols` | `linear_a16fast.hip:30-61, 698-826` | ~0.7-0.8 warp instructions/weight byte; Walk multiply chain + LUT address arithmetic dominate; dot2 only 8/46 instructions | **Decoded 4-trit index sidecar** (32 B per 128 values, exact trits, built once at load; +14 % VRAM for PTQ1_0 weights) removes Walk and halves LUT instruction count; probe 5/6-trit LUT layout; keep split LUT modes (global for GEMM, LDS swizzle for GEMV) |
| `linear_a16fast_gemv_kernel`, `linear_a16fast_gemv_fused_kernel` | `831-954`, `1100-1233` | Decode 1.735 ms vs 1.106 ms weight floor; head 358 vs 299 µs; small projections grid-limited; k=6144 LDS 24 KiB | Index-sidecar GEMV + decoded LUT; tune Group/grid for small n (e.g., 4 rows/block for n≤512), head fused with argmax? |
| `linear_a16fast_gemm_kernel` / `fast_dispatch_impl` | `959-1092`, `1339-1437` | MaxCols=4 → 6× weight reread at T=24 (2.47 GB read); Cols8/16 regressed due to x LDS per all cols + VGPR spills | Single-pass token-tiled GEMM: reuse weight block across token tile (N=8-32) staged in LDS/CTA warps; x streamed per K-block, not all tokens resident; budget VGPR ≤64-80, verify no spills via compiler resource output |
| `linear_a8_gemv/gemm_kernel`, `linear_ptq_a8_*` | `linear_a8.hip:356-812, 893-1010` | Same reread pattern; 9.39 ms prefill = 7.49 linear (near 6.63 ms 6-tile weight floor) | Same single-pass token tiling for A8: target linear ~3.5-4.5 ms, prefill ~4.8-5.5 ms |
| `producer_fused.hip` kernels (`rmsnorm_rotate_fused_*`, `gated_norm_rotate_fused_*`, `sigmoid_gate_rotate_fused_*`, `swiglu_rotate_fused_*`) | `producer_fused.hip:165-337` | Already fused producers; 97 calls/token = 140 µs A16 / 130 µs A8; single-block fusion previously regressed | Keep; investigate fusing `gdn_normalize_qk` into `gdn_conv_silu_split` and `gdn_norm_control_parallel_alpha` into producer path without losing 4-CU parallelism |
| `gdn_recurrent_decode_alpha_kernel` / `gdn_recurrent_chunk_kernel` | `qwen35_ops.hip:802-904` | Decode 4.3 µs/call ×18 = 77 µs; prefill chunk 23 µs/layer at T=24; chunk kernel one warp per (head,dv) with no q/k sharing | Decode good (Infinity-cache resident 493 GB/s); optional shared-q/k chunk kernel for long T; do not disturb exact pred/update FMA order |
| `attention_forward_default_kernel` | `510-589` | Decode grid (1,8)=8 blocks; 8 warps split keys; at long context 8 blocks under-use GPU; prefill each query rereads K/V | Split-KV decode grid (8 heads × 4-8 splits) with deterministic fixed-order merge; flash prefill tiles for long T |
| `engine.cpp::forward_chunk` / `generate_tokens` | `441-758`, `862-995` | 366 kernels/token, 297 µs gaps; device async chain already zero-sync | Probe HIP graph capture of 350-node decode chain; if win >~0.1 ms keep; otherwise fuse remaining tiny ops |
| `score_tokens` | `825-860` | Scores one token per `forward_chunk` | Optional batch-scoring path (P2/perplexity tooling) |

---

## 4. Waterfall analysis

### 4.1 Dense Qwen3.5-2B — measured waterfall (M) and target (E)

Decode T=1 (ms/token):

| Stage | A16 measured | A8 measured | Notes |
|---|---:|---:|---|
| Linear projections (all) | 1.735 | 1.432 | Weight-stream floor 1.106 ms; A16 linear is 63.7 % of probe bandwidth; A8 77.2 % |
| — of which tied head | 0.358 | 0.353 | 111.3 MB, floor 299 µs |
| — of which ffn_gate_up fused | 0.514 | 0.441 | 132.2 MB |
| — of which ffn_down | 0.335 | 0.245 | 66.5 MB |
| — of which gdn_qkv_z fused | 0.301 | 0.231 | 66.1 MB |
| Non-linear kernels (all) | 0.426 | 0.416 | 350+ tiny launches; 97 rotate producers 140/130 µs |
| Inter-kernel device gaps | 0.297 | 0.276 | ~366 kernels × ~0.68-0.81 µs |
| Boundary (first-launch/read_argmax/output copy) | ~0.091 | ~0.080 | Wall 2.549/2.204 minus above |
| **Total wall** | **2.549** | **2.204** | User baseline 2.47-2.55 ms |
| **Target after P1.6 + graph/fusions** (E) | **1.9-2.0** | **1.65-1.75** | Linear 1.35-1.45 / 1.20-1.25; non-linear ~0.30; gaps ≤0.10; boundary ~0.10 |

Prefill T=24 (ms):

| Stage | A16 measured | A8 measured | Notes |
|---|---:|---:|---|
| Linear projections | 12.709 | 7.492 | 6 tiles × 411.3 MB = 2.47 GB read; floors: weight 6.63 ms, dot2 5.87 ms, dot4 2.94 ms |
| Non-linear dev | 1.079 | 1.103 | Producers, norms, GDN chunk, attention |
| Gaps | 0.319 | 0.311 | |
| Boundary | 0.514 | 0.486 | |
| **Total wall** | **14.620** | **9.393** | |
| **Target after token-tiled GEMM + index sidecar + fusions** (E) | **8.5-9.5** | **4.8-5.5** | A16 linear 7.5-8.5 (compute-bound, ~70-80 % dot2); A8 linear 3.5-4.5 (dot4 ~65-70 % + 1.1 ms weight) |

T=512 A16 measured 268.59 ms (1,906 tok/s), A8 165.01 ms (3,103 tok/s) (**M**): A16 dot2 floor ~125 ms; single-pass N=16 weight traffic 13.2 GB (vs 52.6 GB now) targets ~170-200 ms; A8 targets ~105-125 ms. Long-prompt numbers stay compute-bound; short/interactive prefill benefits most from removing weight rereads.

### 4.2 Qwen4-35B-A3B — code-derived/estimated waterfall (no trace in repo; close with §8)

Decode T=1, current crude **~220 ms/token** (E):
Assumptions: auto VRAM budget ~10.3 GiB; pinned dense ~2.4 GiB (with 1 MiB tile rounding ~3.0-3.5 GiB); unpinned ~6.8-7.3 GiB = ~6,900-7,400 slots ÷ 3 slots/expert ≈ 2,300-2,470 experts = 22-24 % of 10,240; host cache 4 GiB ÷ 1 MiB slots ≈ 4,096 tiles ÷ 3 ≈ 1,365 experts = 13 % (next hottest). Effective staged bandwidth of synchronous `read_at`+bounce+H2D ≈ 2.5-4 GB/s (E; DS41 trace effective 2.6 GB/s supports this range).

| Stage | Estimate (ms) | Derivation / evidence |
|---|---:|---|
| Expert weight staging (host/disk misses) | 100-150 | Active 0.64 GB/token; ~60-65 % not cached = 0.38-0.42 GB; at 2.5-4 GB/s staged = 95-170 ms; per-tile bounce waits add latency |
| Dense weights through `matmul_f32` (2.54 GB) | 25-45 | 2.54 GB at ~60-100 GB/s effective scalar/dequant kernel (DS41 kernel-only 32 GB/s; Qwen4 dense has more Q4_K/Q5_K/Q6_K/Q8_0 and tiny matrices with low LC utilization) |
| PLE/embedding lookup + head logits staging + D2H/argmax | 5-12 | Mapped row memcpy+H2D+dequant syncs; 540 MB head at ~120-180 GB/s = 3-4.5 ms; 993 KB D2H + host argmax + sync ~1-2 ms; PLE 16 mapped rows/token |
| HC/GDN/QSA/PLE non-linear kernels + 40 route syncs + host grouping + ~2,400 launches/gaps | 20-35 | 40 × `stream.synchronize` + D2H/H2D routes; 81× `group_rmsnorm`/`hc_lo`/`hc_read_combine` tiny grids; 30× GDN recurrent (~10 µs each = 0.3 ms); QSA naive attention 10 layers; ~1,600 expert launches (~0.7 µs gap each = 1.1 ms) + host `acquire` calls |
| **Total** | **150-242 (nominal 220)** | Fits reported crude 220 ms |

Decode after fixes (E):

| Stage | P0 (tier + kernels + no syncs, no CPU share) | P1 (+ CPU share + profile/hit skew) |
|---|---:|---:|
| Dense 2.54 GB | 9-13 ms (@200-280 GB/s packed kernel) | 9-12 ms |
| Experts 0.64 GB: VRAM share ~35-37 % with whole-expert slots (~7 GiB / 2.0 MB ≈ 3,500 experts), host all fits in ~20 GB auto cache | host misses ~0.40 GB @ H2D 15-20 GB/s (E) = 20-27 ms | CPU+H2D split (~35 GB/s combined) = 11-14 ms; with profile skew VRAM hits 60-95 % (optimistic 62-pos probe) → 2-8 ms |
| Non-linear + GDN + attention + launch overhead | 5-8 ms | 4-6 ms |
| **Total** | **~35-50 ms/token (~20-28 tok/s)** | **~15-25 ms/token (~40-65 tok/s)**; dense-only floor ~8-12 ms |

Prefill T=35, current **~7.4 s** (E breakdown; decisive split by setting `query_plan_seconds=0` in §8):

| Stage | Estimate (s) | Derivation |
|---|---:|---|
| `plan_query_cache()` inside `prefill_seconds` | 2.5-4.5 | Fills unpinned VRAM pool (~6.5-7 GiB) and host cache (4 GiB) at ~2.5-4 GB/s staged; hard 5 s deadline; dropped/rebuilt every `generate_tokens` |
| Expert prefill staging | 2.5-4.5 (warm partial) / 3.5-5.5 (cold) | Union = 13.75 GB for 35 tokens (§1.3). With default caches ~35 % resident → ~8.9 GB miss; at 2.5-4 GB/s = 2.2-3.6 s; repeated same prompt leaves ~35 % hot, cold first run reads 13.75 GB (disk floor at ~3 GB/s ≈ 4.6 s) |
| Dense + shared + router linears | 0.25-0.65 | T=35 runs 5 token-chunks per tile, re-reading dense 2.54 GB 5× (12.7 GB VRAM) and doing ~200 GFLOP total at ~0.3-0.6 TFLOP/s scalar kernel (~0.35-0.7 s) |
| GDN/PLE/QSA/HC non-linear + 40 route syncs + host grouping + PLE mapped page faults | 0.15-0.45 | PLE 560 mapped rows; QSA 10 layers O(T²); route syncs/host loops; ~1,600 expert launches |
| **Total** | **5.4-10.1 (reported 7.4)** | |

Prefill after fixes (T=35, E):
- **Warm host cache (20 GiB auto host cache holds all 19.1 GiB experts; after first prompt)**: no planner; VRAM holds ~35 %; 8.9 GB host→VRAM at 15-20 GB/s async ring = **0.45-0.6 s**; dense compute with tiled kernels ~0.1-0.2 s; non-linear/launch ~0.1 s → **~0.7-1.1 s** (6-10× vs 7.4 s).
- **Cold first-touch (empty host cache)**: 13.75 GB disk read at 2.5-4 GB/s = **3.4-5.5 s** unavoidable unless the host cache is prewarmed before the timed region (background preload at startup / persistent profile). Report both cold and warm; do not hide cold disk behind a smaller denominator.
- Larger prompts (>64 tokens, currently clamped): each extra 64-token chunk re-reads up to ~57 GB-class union if cache cannot retain across chunks; removing the 64 cap and/or layer-window borrowing is essential (same math as DS41).

### 4.3 DeepSeek-V4.1-Flash — measured trace waterfall and 271-token extrapolation

Measured 512 MiB cache trace (2-token prompt + 2 decode rows, `STREAMING_MODELS.md:148-163`, **M**):

| Component | Measured | Share / note |
|---|---:|---|
| Device span (all kernels + gaps) | 6.408 s | |
| Kernel sum | 0.610 s | 9.5 % of span |
| Host staging / disk / sync / launch gaps | 5.798 s | **90.5 %** |
| H2D transfers | 16.784 GB / 17,431 copies | average 963 KB/copy; end-to-end 2.62 GB/s over span |
| D2H transfers | 98 copies / 1.04 MB | routes, top-k, logits |
| Host syncs | 124 | across ~2 forward passes + plan/indexer/route/logit/head |
| Logical weight bytes | 17.316 GB | includes pinned-cache hits |
| Read/write bytes | 19.418 GB / 0.161 GB | |
| Useful FLOPs | 100.34 GFLOP | span-normalised 15.7 GFLOP/s; **kernel-only 164 GFLOP/s** (corrected) |
| `linear.ggml` kernel time | 577.3 ms / 3,615 calls | **94.6 %** of kernel sum |
| `ds41.hc_split` | 18.3 ms / 160 calls | |
| `ds41.route` | 7.0 ms / 80 calls | |
| `ds41.sparse_attention` | 3.1 ms / 80 calls | short context; grows with context |
| `ds41.hc_pre_norm` | 1.8 ms | |
| Everything else | <1 ms | |

Per-op kernel rate: 19.58 GB / 0.610 s ≈ **32 GB/s**; 100.34 GFLOP / 0.610 s ≈ **0.164 TFLOP/s** — 8.6 % of DRAM probe and 3 % of FP32 FMA peak.

271-token prefill at 2048 MiB cache (**M** 121.5 s total, 448 ms/token) is explained (**C**):
- `chunk_capacity` clamped to 64 (`gguf_runtime.cpp:2469`): 271 tokens = 4 full chunks + 15-token tail.
- U(64) = 166.8 experts/layer × 40 layers × 8.5985 MB = **57.38 GB/chunk**; tail U(15) ≈ 72.4/layer × 40 × 8.60 MB = 24.9 GB. Total ≈ **254 GB** of expert weight reads.
- 2048 slots of 1 MiB, 3 projections × 3 tiles ≈ 9 slots/expert → only ~227 whole experts of 7,680 fit (3 %); almost every chunk re-reads the full union from disk/page cache. 254 GB / ~2.1-2.4 GB/s effective staged throughput = **106-121 s**, plus dense/non-linear ≈ matches 121.5 s.
- Decode 1.84 s/token at 2048 MiB: per token 2.064 GB active experts + most of 5.6 GB dense since dense 5.24 GB cannot pin into 2 GiB (many tensors do not fit whole, so dense tiles stream too) ≈ 7 GB of serialized staging per token × ~3.8 ms/GB ≈ 2.7 s ideal; ~1.84 s observed due to partial pinning/reuse.

Post-fix target (E):
- Dense 5.24 GB pinned fully in VRAM (~9.2 GiB available after workspace/KV/reserve): dense weight stream 5.24 GB / 250 GB/s = 21 ms/token (token-tiled GEMM reads dense once per chunk for prefill: 21 ms total per 271-token chunk weight stream + compute).
- Expert cache: ~4.0-4.5 GiB VRAM = ~500-560 whole experts (~6-7/layer, 7-8 % uniform, more with skew), 40 GiB host cache = ~4,900 experts (~64 %); remaining ~28 % on disk (~16-22 GiB pool / 271-token union 66 GB → ~21 GB disk for the full prompt).
- Decode: disk 0.52 GB/token uniform (25 %) / 2.4 GB/s ≈ 215 ms; host 1.37 GB / 20 GB/s = 68 ms (or ~39-45 ms with CPU share at 35 GB/s combined); dense 21-25 ms; overlap disk reads with shared-expert/dense GPU compute within a layer → **~150-250 ms/token (4-7 tok/s)** vs 1.84 s/token (7-12×), consistent with MOE research 2.5-7 tok/s.
- Prefill 271 tokens at chunk 256/512: one 66 GB expert union; host+VRAM ~68-72 % cached; disk ~19-21 GB at 2.4 GB/s ≈ 8-9 s (cold; overlaps partially with ~3-4 s GPU compute) → **~10-15 s (18-27 tok/s)** vs 121.5 s (8-12×); warm after OS/page cache not counted unless host cache persists in-process.
- At 271-token prompt with 512 MiB cache test command (`--tokens 2 --context 256 --chunk 64 --cache-mib 512`): 4.16 s prefill / 2.25 s decode; planner is up to 5 s but candidate/threshold may be capped by actual 2-token prompt routing (~12 experts/layer) — inspect plan time in trace; still the 2-token prompt touches ~3.9 GB expert bytes + 5.6 GB dense, mostly streaming.

### 4.4 Remaining models

**DeepSeek-V2-Lite** (`deepseek2`):
- Measured 512 MiB trace: 6,974 kernels, **80.1 ms kernel sum inside 1,551.5 ms span** for a 2-token prompt + 2 decode rows (**M** `STREAMING_MODELS.md:168-171`), i.e. 95 % host staging.
- Per-layer structural launch storm: 16 separate `mla_v` `matmul_f32` launches/layer (`gguf_runtime.cpp:2750-2758`) × 27 layers = **432 kernels/token**; plus per-layer route D2H sync (26/token); plus `rope+norm+store` split kernels; V active experts ≈ 0.76 GB/token, dense ~0.8 GB/token (E).
- Post-fix target (E): all dense + ~8-9 GiB expert pool resident in VRAM, host cache holds entire ~9 GB expert pool; decode **~10-25 ms/token** (from current hundreds of ms), prefill chunk 256/512 **~20-40 ms/token** warm (all experts fit host; first-touch cold reads ~8 GB from disk ≈ 3-4 s for 35-token prompt because top-6/64 touches 97 % of experts at T=35).

**Qwen3-MoE** (84 layers, 128 experts top-10):
- Per token: dense ~1.3 GB (E) + active experts 840 visits × ~2.65 MB = **2.23 GB/token** (E).
- Current default 4 GiB host cache cannot hold 29 GB expert pool; 84 route syncs/token; ~4,200 expert-related kernels/token.
- Post-fix target (E): host cache auto ~40 GiB holds all ~29 GB experts; VRAM ~8.5-9 GiB expert pool ~28-32 %; host miss ~1.55-1.6 GB/token. H2D-only at 15-20 GB/s = **78-107 ms/token**; with CPU AVX2 share combined ~35 GB/s = **45-60 ms/token**; dense ~4-7 ms; total **~50-90 ms/token (11-20 tok/s)**; dense/VRAM floor ~9.6 ms. Prefill T=35 touches ~94 % of experts = **~27 GB**; warm host cache H2D ~27 GB/17 GB/s ≈ 1.6 s (or ~0.8 s with combined CPU/bus), cold disk ~27 GB/3 GB/s ≈ 9 s. Larger chunk (512) amortises to ~56 MB/token expert traffic.

**DeepSeek-V4-Flash** (`deepseek4`, unsupported):
- No code path, no measured baseline. 43 layers, hidden 4096, 160 experts top-6, width 2048, first 3 layers hash-routed; expert blob 7.078 MB (IQ2_XXS gate/up + Q2_K down); dense 7.708 GB/token; expert pool 48.70 GB; active experts 1.826 GB/token; per MOE research 48 GB host: 40 GiB host cache (5,700+ experts, ~90 %), VRAM ~2.5-3 GiB experts (~7-8/layer), disk ~3.2 % uniform (58 MB/token).
- Target after P2.1 implementation + P0 tier/kernels (E): dense 7.18 GB VRAM at ~250 GB/s = 29 ms; host experts 1.64 GB/token over H2D+CPU ~35 GB/s = 47 ms; disk 58 MB/2.4 GB/s = 24 ms overlapped with ~29 ms dense-ish → **~80-130 ms/token (8-12 tok/s)**; warm chunk 512 prefill ~50-150 tok/s per MOE research estimates. Blockers: Q2_K codec + `deepseek4` init/forward (hash routing, geometry, REAP compact routing) and a proper tier.

---

## 5. Fishbone (Ishikawa) analysis

```text
                                  EFFECT: low prefill tok/s and decode tok/s
                                             (Qwen4 7.4 s/35 tok, 220 ms/tok;
                                              DS41 121.5 s/271 tok, 1.84 s/tok;
                                              Qwen3.5 14.6 ms prefill, 2.55 ms/tok)

  HOST / SYNC / DISPATCH          WEIGHT STORAGE & TRANSFER         KERNEL MICROARCHITECTURE
  ───────────────────────         ─────────────────────────         ─────────────────────────
  • 40-84 route D2H +              • 1 MiB slots: 3 slots/expert     • mm_kernel: 1 warp/row, FP32 x
    stream.synchronize per token     (60-73 % slot fill)               global load per FMA, scalar FMA
    (qwen4:2112, ds41:3211,        • blocking ReadFile under mutex   • T>1 re-reads weights per 8
    qwen3moe:3438, ds2:2787)         (mapped_file:177-212)             tokens (5× at T=35, 8× at 64)
  • plan_query_cache synchronous   • 2 pinned bounce buffers + per-  • tokens=2..7 run TB=8 template
    up to 5 s inside prefill         tile event wait (:378-409)        with valid[] predicates
    (gguf_runtime:1038,3848)       • 4 GiB host cache default;       • tiny 32-th/1-block kernels:
  • pos H2D+sync every chunk;        Qwen4 19.9 GB needs 20 GB        rmsnorm_heads, rope, hc_lo,
    PinnedBuffer heap alloc/token    (engine.h:31)                     hc_read_combine, gdn_controls
    (qwen4:1896-1906)              • mapped row faults for PLE/      • GDN recurrent 32 blocks on 40
  • lookup_rows_dequant syncs        Engram/token_embd (14/110 GB)     CUs, serial T, 2 syncthreads/tok
    (embedding/PLE/Engram)         • dense not always pinned;         (qwen4_ops:237-288)
  • per-token head sync + 1 MB       opportunistic pin steals slots  • GQA/MLA/sparse attention no
    logits D2H + host argmax         (gguf_runtime:251-256)            K/V sharing, no tiling, no
    (qwen4_logits, ds*_logits)     • host cache double copy           split-KV; DS41 T=1 only 8
  • per-expert host loop: 320-840    (mapped/host → bounce → H2D)      blocks (ds41_ops:971)
    visits × 3 linears + silu +   • planner drops warm pool every   • DS2 16 mla_v launches/layer
    scatter launches per token       generate_tokens call              (gguf_runtime:2750-2758)
  • no device-grouped job table,   • 1 MiB tiles for 1.9-10.2 MB    • no packed dot4/dot2 on GGML
    no HIP graph capture             experts → 3-9+ slots/prefill      quant formats; Walk/LUT
  • no CPU AVX2 share; host→         union re-read across 64-token    chain dominates PTQ GEMV
    GPU/CPU overlap not pipelined    chunks (DS41 254 GB total)      • Q4_K/Q5_K/Q6_K/IQ decode to
                                                                       FP32 then scalar FMA
  ───────────────────────         ─────────────────────────         ─────────────────────────
  MEMORY HIERARCHY / CACHE        MODEL / ALGORITHM / DATAFLOW       MEASUREMENT / TOOLING
  ─────────────────────────       ────────────────────────────       ────────────────────────
  • 3 MB L2 / 96 MB Infinity      • QSA indexer absent despite       • trace: NINFER_TRACE_CALL
    Cache; 64-input weights re-     pinned idx_q/k_proj; max_context   rows report 0 bytes/flops
    read 8× across GQA heads        >2048 hard error (qwen4:1595)   • host staging/planner/sync
  • x loaded from global per      • QSA dense O(T²) attention; no      duration not attributed;
    weight value, no LDS staging    block selection/sparse GQA         plan_query_cache no op row
  • DS41 indexer recomputes       • DS41 index scores all visible    • "kernel-only" metrics were
    key bytes per query head        positions (no listed-block >16k)   span-normalised (3.06 GB/s,
    (64× reread of window/topk)   • DS41 top-k/candidate selection     0.0157 TFLOP/s → actually
  • MLA latent cache reread 16×     on host with per-row vectors       ~32 GB/s / 0.164 TFLOP/s)
    via 16 head blocks            • DS41 chunk cap 64 → 5.7× class  • bench/test CLI lacks
  • KV/state competing with         expert union inflation per chunk   --plan-seconds,
    streamed weights for L2/IC    • Qwen4 PLE 16 rows/tok + Engram    --host-cache-mib, IO mode
  • Pinned dense/dense tile        48 rows/tok read via mmap faults • no H2D bandwidth probe;
    rounding wastes capacity      • DeepSeek-V4-Flash absent,         no MoE hit/miss/staging
  • pageable host cache exposed     Q2_K codec missing (type 10)      counters; trace-on syncs
    to Windows trimming           • Qwen3-MoE 2.23 GB active experts   per forward in GenericRuntime
                                    vs ~10 GB VRAM; PCIe/H2D bound
```

Fishbone branch → fix mapping:

| Branch | Root causes | Fix IDs |
|---|---|---|
| Host / sync / dispatch | per-layer route sync, planner, pos/lookup/logits syncs, per-expert launches, no graph | P0.1, P0.3, P0.6 |
| Weight storage / transfer | 1 MiB slots, blocking ReadFile, bounce waits, 4 GiB host cache, mapped row faults, partial pinning, double copy | P0.2, P0.3, P0.5 |
| Kernel microarchitecture | scalar matmul, 8-token chunking, tiny grids, GDN serial/under-occupied, attention redundancy, missing packed dots | P0.4, P1.2-P1.6 |
| Memory hierarchy / cache | x global loads, L2/IC eviction by streamed weights, head rereads, KV rereads | P0.4, P1.2-P1.5 |
| Model / algorithm / dataflow | QSA indexer missing, DS41 host selection, chunk cap, mapped PLE/Engram, DS4 absent | P0.5, P1.2, P1.3, P2.1 |
| Measurement / tooling | zero-byte trace rows, unattributed host time, no tier counters, missing CLI flags, mislabeled metrics | P0.6, §8 |

---

## 6. What-if matrix and aggressive targets

| ID | What-if experiment | Mechanism | Expected impact (E unless marked) | Kill / verify criterion |
|---|---|---|---|---|
| W1 | `query_plan_seconds = 0` during forward; planner asynchronously prewarms caches outside timed prefill | Remove blocking 5 s budget from `prefill_seconds`, keep hot-set promotion on side path | Qwen4 prefill **−2.5 to −4.5 s** (7.4 → 2.9-4.9 s without other fixes); DS41/Qwen3-MoE/DS2 up to **−5 s** first call | Trace shows `plan_query_cache` wall time; run both cold/warm |
| W2 | Whole-expert exact slots + separate dense pins + auto host cache (min(pool, RAM−reserve)) + 4 KiB PLE/Engram page cache | Removes 27-40 % slot waste; Qwen4 host 4→20 GB; VRAM hits ↑; no mapped faults | Qwen4 decode **−40 to −80 ms/token**; Qwen4 VRAM capacity 1.4-1.6×; H2D copies/expert 3→1; DS41 decode staging cut | Measure hit/miss/bytes per layer; verify no dense reads from disk/after pin |
| W3 | Async IOCP reads (4 KiB aligned, QD8-16, coalesced extents) + depth-16 pinned ring + direct DMA from ready staging; no per-tile event sync | Serialized 2.6 GB/s effective → disk 2.4-4 GB/s + H2D overlapped 10-20 GB/s | DS41 512 MiB 4-token span 6.41 s → **~1.2-1.8 s**; Qwen4 cold prefill approaches disk floor; all generic models | Probe random-read matrix first; ensure WDDM ordering via events, no host spin |
| W4 | Device-side route + grouped expert jobs (one/few launches per layer, deterministic combine); no per-layer D2H/sync | Eliminates 40-84 syncs/token and 1,600-4,200 launches/token | MoE decode **−10 to −30 ms/token**; enables graph capture | Trace sync count = 0 inside layer loop except optional async CPU-share ring |
| W5 | Packed dot tiled kernels (int8 dot4 for 4-8-bit formats; scaled FP16 dot2 for PTQ/IQ/F16; LDS x; token tile N=8-32/64) + Q2_K | Kernel rate 0.16 TFLOP/s / 32 GB/s → 1.5-3 TFLOP/s / 150-300 GB/s | Qwen4 dense 25-45 → 9-14 ms/tok; DS41 4-token kernel sum 610 → 90-180 ms; Qwen3-MoE/DS2 kernel time 5-10× | Per-format FP64 oracle across shapes; no `VGPR spill`; fallback flags |
| W6 | QSA indexer + sparse GQA + flash/split-KV GQA sharing | Removes O(T²) dense scan, unlocks ctx>2048; 8× less KV reread; split-KV fills 40 CUs | Short ctx Qwen4 attention −50-70 %; long ctx >2048 enables 4-8× sparse reduction; eliminates hard error | Match upstream `qsa_*` oracle/tests; context boundary tests up to 8K |
| W7 | DS41 head-shared split-key sparse attention + 32-head lane indexer + device top-k/candidates | 8 blocks → 64 blocks at T=1; 160 shfl/key → 5 shfl/key; remove host sync/vector sort; >16k candidate blocks | Attention 3-10× at ctx≥512; indexer+selection ~10-30 ms/token → <1 ms at 4K+; long-context prefill big | Device top-k deterministic tie-break test vs `ds41_select`; oracle attention |
| W8 | DS2 batched MLA-V + shared-latent attention + fused Q/KV norm/RoPE/store | 16 launches/layer → 1; latent reread 16×→1-2×; split-KV | **−432 launches/token**; decode ~10-25 ms (from current 100s ms) | Kernel oracle vs FP32 naive; exact launch count in trace |
| W9 | Device argmax + device-chained decode token + async output history ring | Removes per-token 1 MB logits D2H, host argmax, head sync | **−1 to −3 ms/token** Qwen4/DS41 (plus no per-token host wait); enables graph | Greedy IDs identical to current host argmax; stop-token path exact |
| W10 | Dense PTQ decoded trit-index sidecar (bit-exact) + single-pass token-tiled PTQ GEMM (A16/A8) + fusions + graph | Removes Walk chain; removes 5-8× weight reread; graph cuts gap | Decode 2.55→**1.9-2.0 ms** A16, 2.20→**1.65-1.75** A8; prefill T=24 14.6→**8.5-9.5 ms** A16, 9.39→**4.8-5.5 ms** A8; T=512 268→~170-200 / 165→~105-125 | Bit-exact trits/fallback; trace-on floor ≤2 %; graph vs eager probe |
| W11 | Chunk 64 → 256/512 for Qwen4/DS41 once workspace fits (and prefill layer-window borrow) | DS41 prompt expert bytes 254 GB (5 chunks) → 66 GB (1 chunk); Qwen4 >64 tok similarly 5-7× less | DS41 271-tok prefill 121.5 s → **10-15 s** (with W2-W5); Qwen4 longer prompts 3-6× | Measure workspace + KV + free VRAM; no cache thrash regression at short prompts |
| W12 | CPU AVX2 expert share + cost-based CPU/bus split | H2D-only 15-20 GB/s → combined CPU+bus ~35 GB/s; uses 5600X idle | Qwen3-MoE −30-45 ms/token; DS41 −30-60 ms/token; DS4 −40-70 ms/token; Qwen4 −5-10 ms/token | Probe `cpu_us_expert` per format; release-fenced combine; report placement rounding |
| W13 | Startup background preload + persistent routing profile + adaptive swaps | Converts cold first-touch disk into startup/background; power-law routing increases VRAM hit % | Cold prefill UX (first token) — no change to warm floor; Qwen4 decode host miss ↓2× with profile | Honest cold vs warm reporting; don't count OS page cache as guaranteed |
| W14 | DeepSeek-V4-Flash `deepseek4` + Q2_K implementation on the new tier | Adds missing model; reuses DS41/P0 machinery | New capability; target **80-130 ms/token decode**, 50-150 tok/s warm prefill | Q2_K FP64 oracle; hash-routing oracle; real e2e output sanity |

Model target summary table (current measured/crude vs post-fix targets, all E except dense baseline):

| Model / phase | Current | P0 target (tier+kernels+syncs, no CPU share) | P1/P2 target (+ CPU share, profile, chunk, attention) | Floor / limiting resource |
|---|---:|---:|---:|---|
| Dense Qwen3.5 decode (A16/A8) | 2.549 / 2.204 ms/tok (M) | 2.05-2.15 / 1.80-1.90 (fusions+graph) | **1.9-2.0 / 1.65-1.75 ms/tok** | 1.106 ms weight stream |
| Dense Qwen3.5 prefill 24 (A16/A8) | 14.62 / 9.39 ms (M) | 9.0-11.0 / 5.2-6.5 (tiled GEMM) | **8.5-9.5 / 4.8-5.5 ms** | A16 dot2 5.87 ms; A8 dot4 2.94 ms |
| Qwen4 decode T=1 | ~220 ms/tok (crude) | **35-55 ms/tok** | **15-25 ms/tok** | dense 8-12 ms floor; host expert H2D/CPU |
| Qwen4 prefill 35 | ~7.4 s (crude) | 0.8-1.2 s warm / 3.4-5.5 s cold | same (disk-bound cold) | 13.75 GB expert union; disk 2.5-4 GB/s |
| DS41 decode T=1 | 1.84 s/tok (M) | 0.25-0.45 s/tok | **0.15-0.25 s/tok** | disk ~0.52 GB/tok uniform; host 1.37 GB |
| DS41 prefill 271 | 121.5 s (M) | 20-35 s (chunk 512, async) | **10-15 s** | disk ~21 GB / 2.4 GB/s + compute |
| DS4 decode / prefill | unsupported | — | **80-130 ms/tok / 50-150 tok/s warm** | dense 7.18 GB; host 1.64 GB/tok; disk 3 % |
| Qwen3-MoE decode | not measured | **50-100 ms/tok** | **50-90 ms/tok** | 2.27 GB active experts/token; H2D/CPU |
| DS2 decode | not measured (512 MiB span 1.55 s for 2-tok) | **15-35 ms/tok** | **10-25 ms/tok** | dense ~0.8 GB + 0.76 GB experts; launches |

---

## 7. Prioritized optimization plan

Ordering principle: remove serialized host/staging and structural waste first (ms-scale, model-agnostic), then replace the scalar kernels, then fuse model-specific pipelines. Each item names exact files/lines/kernels/routes.

### P0 — immediate, largest measured/code-derived wins

#### P0.1 Remove the synchronous planner from the forward/prefill path and stop rebuilding caches every call
- **Files/lines**: `gguf_runtime.cpp:994-1143` (`plan_query_cache`), `3808-3889` (`generate_tokens`), `engine.h:27-35`, `test_e2e.cpp:10-67`, `bench_e2e.cpp:22-112`, `STREAMING_MODELS.md`.
- **Changes**:
  1. Default `query_plan_seconds = 0` for timed forward; move planning to an explicit `prepare_for_decode()` called outside the measured prefill interval, or run asynchronously on a worker/stream while decode starts on resident weights. If the product wants TTFT to include preload, expose both `ttft_total` and `prefill_forward` separately — do not fold a 5 s budget into the prefill metric.
  2. Never call `drop_streaming_entries()` per query; preserve warm resident tiles across requests; promote/demote with per-layer quotas and decayed heat.
  3. Add CLI flags `--plan-seconds N`, `--host-cache-mib N`, `--preload` to `bench_e2e`/`test_e2e`; currently neither can control `query_plan_seconds` or `host_expert_cache_mib`, which makes A/B impossible.
- **Expected impact**: Qwen4 prefill **−2.5 to −4.5 s** (E); any generic model first call **−0 to −5 s**. Also removes the repeated warm-pool wipe that neutralizes cross-request reuse.
- **Verification**: trace with a dedicated top-level `op` row for `plan_query_cache`; compare `--plan-seconds 0` vs `5` on identical prompt; confirm prefill_seconds excludes planner.

#### P0.2 Replace the 1 MiB shared tile cache with an exact whole-expert tier + separate dense arena
- **Files**: new `src/rdna2/runtime/expert_tier.{h,cpp}` (adapted Basalt concepts, MIT attribution per `BASALT_MOE_STREAMING_NOTES.md`) or refactor `WeightCache` in `gguf_runtime.cpp:118-458`; update `linear()`/`qwen4_forward_chunk`/`deepseek41_forward_chunk`/`deepseek2_forward_chunk`/`qwen3moe_forward_chunk`; `engine.h` options; startup reports.
- **Changes**:
  1. **Exact-size expert slots** per (layer, expert): `align_up(blob_bytes, 4096)`; projection sub-offsets 64 B aligned; layout `[gate | up | down]` contiguous (Qwen4: 1.90/2.30 MB blob instead of 3×1 MiB; DS41: 7.74-10.23 MB blob in 2,048 B-aligned projections padded per slot; DS2/DS3/Qwen3-MoE uniform per layer). VRAM arena split into per-layer ranges with per-layer quotas; host arena per-layer exact slots (pageable, 64 B/4 KiB aligned).
  2. **Separate dense arena**: pinned dense weights never share eviction/pool with experts; `pin_tensor` failure must be explicit (either fit or logged partial policy), never opportunistic pinning later (`gguf_runtime.cpp:251-256`).
  3. **Auto host cache**: default `host_expert_cache_mib = 0` → `auto = min(expert_pool_bytes, max(0, TotalPhys - os_floor - host_fixed))` with `os_floor` default 6 GiB (MOE doc §2.5). On this 48 GB host: Qwen4 19.1 GiB (all main experts), Qwen3-MoE ~29 GB (all), DS2 ~9 GB (all), DS4 ~40 GB (~90 %), DS41 ~40 GB (~66 %). Keep slots pageable; pin only a bounded staging ring + optional hot subset (`--pin-expert-gib`, default ≤1 GiB).
  4. **Bounded PLE/Engram/token_embd page cache**: 4 KiB page LRU (Qwen4 64 MiB default, DS41 128-256 MiB) filled with aligned async reads; never mmap-fault a 14-110 GB table per row (`gguf_runtime.cpp:1145-1189` uses `files_.at`). Batch row IDs are known host-side before lookup — prefetch all rows for a token/chunk with QD≥8 and overlap with previous layer.
  5. Correct `meta_of` validation: assert `dims[0] % block_elems == 0`; reject unsupported types explicitly.
- **Expected impact**: Qwen4 decode **−40 to −80 ms/token** (E); Qwen4 VRAM expert count ~2,300 → ~3,500+ at 7 GiB; H2D ops/expert 3→1; all generic models reduce tile bookkeeping/events ~3×(Qwen4) to ~9×(DS41); host cache turns most future expert traffic into RAM reads instead of disk. Qwen3-MoE/DS2/DS4 gain capacity 2-7× vs 4 GiB default.
- **Risk/verification**: exact slot table must match tensor bytes (unit test read-back vs GGUF slice, including 2,048 B-aligned DS41 projections); placement-dependent rounding report (CPU vs GPU) required; memory budget arithmetic logged at startup (`dense_resident`, `workspace`, `kv`, `reserve`, `expert_slots_total/per_layer`, `host_cache_bytes`).

#### P0.3 Remove per-layer/per-token host synchronisation; device-side routing/grouped jobs, async row staging, device argmax
- **Files**: `gguf_runtime.cpp` all four forward functions + `generate_tokens`/logits; `ggml_ops.hip` (`route_topk_kernel` 496-595, add grouped job kernels); `qwen4_forward_chunk` 2092-2210; `ds41_forward_chunk` 2953-3327; `qwen3moe_forward_chunk` 3347-3528; `deepseek2_forward_chunk` 2679-2883; reuse `ops::argmax_logits_f32` from `qwen35_ops.hip:111`/dense engine.
- **Changes**:
  1. **Device-side route + grouped expert job table**: one fused `route_topk_kernel` (remove `route_normalize_kernel` launch, dead placeholder loop `553-558`, reuse `selected_sum`); a device compaction kernel builds per-expert `{expert_id, row_ids[], weights[], count}` in stable token order (deterministic). Launch a grouped expert kernel that loops over job slots on device (no host D2H). For CPU-share/disk-miss mode, copy the compact route table once asynchronously into a pinned ring slot with a HIP event; overlap readback with shared-expert/dense GPU work instead of blocking `stream.synchronize()` inside the layer.
  2. **Grouped expert compute kernel** (`grouped_expert_gemv/gemm_kernel<Type>`): takes device pointer table, route counts/row ids, handles all active experts in one/few launches; for T=1 use the fast GEMV path with `x_row_ids` loaded from a small LDS table; for prefill process each expert's rows in one weight pass. Fused gate+up pair kernel for each expert (`linear_pair` reading x once and both projections in one launch).
  3. **Remove per-forward position H2D+sync**: pass `pos0` scalar (kernels compute `pos = pos0 + t`), or persistent pinned position ring with async H2D and no `stream.synchronize`; remove per-call `PinnedBuffer::allocate`.
  4. **Async `lookup_rows_dequant`**: replace mapped `files_.at` + per-batch sync with `PagedTableCache` gather into a persistent pinned ring; issue H2D and dequant on the same stream without host wait; keep row-staging byte budget bounded. Prefetch PLE/Engram rows for the next layer while current layer computes.
  5. **Device argmax and decode token chain**: after head GEMV, run `argmax_logits_f32` over public-token domain writing `{token, value}` and optional output-history slot; copy only 8 B or bounded history once (mirror dense `engine.cpp:904-988`). For generic runtime with no route syncs, enqueue decode steps asynchronously when no stop token is reachable. For DS41, keep the stop-check batching path for stop-enabled generation.
  6. **Fuse `silu_mul`/`clamped_swiglu` or `moe_scatter_add` into grouped expert epilogue** where it does not change rounding order: gate/up pair kernel writes SwiGLU output (BF16/FP32 boundary preserved); down kernel writes per-expert output; deterministic combine kernel sums route contributions in fixed token/route order (no float atomics). Removing 840/320 extra launches.
- **Expected impact**: **−10 to −30 ms/token** across MoE models (E) from syncs + ~1,600-4,200 launch gaps; **−1 to −3 ms/token** for device argmax/logits (Qwen4 993 KB D2H + host argmax disappears; DS41 129k logits; Qwen3-MoE head); mandatory precondition for graph capture.
- **Verification**: trace sync count per forward must drop from 40-84+ to 0 in core loop (or 1 async event per layer only when CPU share enabled); deterministic output IDs vs current host grouping on fixed prompts; `test_gguf_formats`/oracle for grouped kernels.

#### P0.4 Fast quantized GEMV/GEMM kernels for GGML formats (packed dots, LDS x, token tiling) + Q2_K
- **Files**: new `src/rdna2/ops/ggml_fast_ops.hip` + `ggml_fast_kernels.h`; extend `ggml_quant.cuh` (Q2_K decode, shared half/byte LUT helpers); rewrite dispatch in `ggml_ops.hip:790-814`; optionally add activation prep kernels.
- **Changes**:
  1. **T=1 specialized GEMV per format** (Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q4_0, IQ4_NL, IQ2_XXS, IQ2_XS, IQ1_M, Q2_K, F16/BF16/F32, MXFP4/NVFP4):
     - Stage activation x in LDS (FP32 for exact default; or quantized per-32 int8/FP16 for fast route) and share across warps; load weights as aligned dword/uint4 with lane mapping chosen for contiguous 8/32-value groups per lane.
     - Use `V_DOT4_I32_I8` for Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K: unpack 4-bit nibbles to signed int8 (or signed offset with exact sum correction: `dot(q_unsigned, x_i8) = dot(q_signed, x_i8) + 8*sum(x_i8)`; sum(x_i8) computed by producer), multiply per-block scale in FP32; Q4_K/Q5_K per-16/32 scale/min folded after int32 dot.
     - Use `V_DOT2_F32_F16` with power-of-two-scaled FP16 activations (A16-fast pattern already proven in `linear_a16fast.hip` with exact fallback flags) for F16 tensors and IQ grid formats whose decoded values are LUT-based (convert grid byte to FP16 via 256-entry LDS/const LUT; E2M1 E2M1×scale values exactly fit FP16 for normal range, fallback for extreme).
     - No native BF16 dot on gfx1031: widen BF16 to FP32 or convert BF16→scaled FP16 (with range check/fallback) for dot2; never assume `fdot2_bf16`.
     - Avoid huge grid/tail imbalance: for small row counts (router 192-256, controls 64, hc_lo 128-256, k/v 512) use 4-8 rows/block or split-K with deterministic partials; for expert gate/up 512-2304 rows use 8 rows/block 256 th.
  2. **T>1 token-tiled GEMM**: one kernel per linear (or per whole-expert group) with token tile N=8/16/32 (and loop over more tokens in-CTA for prefill chunks up to 64/512), weight block decoded once and consumed across the token tile; x tile in LDS; outputs FP32/BF16 add modes; no per-8-token kernel launch or weight re-read. For MoE groups with cnt=1..4 use the GEMV or a small-M kernel specialisation (no TB=8 waste for tokens=2..7).
  3. **Activation prep + producer fusion**: add `a8_prepare`/`a16_prepare`-style kernels for generic runtime with per-32 scales and tokens flags (extreme-range fallback to exact FP32 path), fused into preceding producers where practical: `hc_read_combine_quant`, `gated_norm_gate_quant`, `silu_mul`/`clamped_swiglu` epilogue for down projection, `rms_rows`/`kv_post` for attention inputs. Keep pure-FP32 route as default/fallback and qualify fast route against FP64 oracle.
  4. **Q2_K codec**: add `kQ2_K` (type 10) block decode to `ggml_quant.cuh` (84-byte block: 16 scales 4-bit, 16 mins 4-bit, 64 bytes 2-bit quants, FP16 d/dmin) and `gemm_type_id` mapping; required by DeepSeek-V4-Flash and useful generally.
- **Expected impact**: DS41 4-token trace kernel sum **610 ms → ~90-180 ms** (E); Qwen4 dense weight stream 2.54 GB **25-45 ms → 9-14 ms/token**; Qwen4 prefill dense compute **0.3-0.7 s → 0.1-0.2 s**; Qwen3-MoE/DS2 kernel time 5-10×; makes CPU/GPU split and chunk amortization meaningful.
- **Verification**: independent FP32/FP64 naive dequant+FMA oracle for every format/shape; route-boundary tests (zeros, extreme exponents, NaN/Inf, negative scales, subnormals, all-0xF nibbles, scale min/max); per-tile extreme-range flag fallback bitwise vs exact FP32 path; no VGPR spills checked from compiler resource output (`-Rpass-analysis`/llvm-readelf metadata); trace bytes/flops.

#### P0.5 Raise chunk capacity for Qwen4/DS41 and make chunk adaptive
- **Files**: `gguf_runtime.cpp:1666` (Qwen4 `min(chunk_capacity,64)`), `2469` (DS41 64 cap), `ds41_ring` sizing 2471-2472, workspace allocations, `4096`; `engine.h:18` default prefill_chunk.
- **Changes**: compute workspace/KV/state bytes for candidate chunks 64/128/256/512 from `hipMemGetInfo` and configured cache; pick largest chunk that leaves ≥ target expert cache; for long prompts consider layer-window borrowing (MOE research §2.10) but only if measured break-even; fix DS41 window ring `round_up(window + chunk,256)`. Qwen4 max_context≤2048 check remains until QSA indexer (P1.3) exists.
- **Expected impact**: DS41 271-token prefill **121.5 s → ~30 s even before full tier async** (5 chunks→1 chunk: 254 GB→66 GB at same 2.1-2.4 GB/s ≈ 28-31 s), then **10-15 s** with P0.2/P0.3/P0.4 (E). Qwen4 prompts >64 tokens similarly 3-6×. Short 35-token Qwen4 unchanged (already one chunk).
- **Verification**: workspace allocation trap, peak VRAM never below reserve; accuracy identical chunks vs larger chunk (routing/attention cross-chunk semantics for DS41 compress tail/candidate mask, Qwen4 GDN conv state/cache/PLE history).

#### P0.6 Fix instrumentation, trace attribution and benchmark switches (always-compiled rule)
- **Files**: `trace.cpp`/`trace.h`, `gguf_runtime.cpp:23-24` macro and all `NINFER_TRACE_CALL` sites, `test_e2e.cpp`, `bench_e2e.cpp`, `test_smoke.cpp`, `bench_trace_floor.cpp`.
- **Changes**:
  1. Populate read/write bytes and FLOPs for every `NINFER_TRACE_CALL` (currently all zero) or route them through a macro that derives bytes/flops from op type/shape; include weight bytes staged.
  2. Add trace op/phase rows for: `plan_query_cache` (with bytes loaded, deadline hits, elapsed), `weight_stage` (host read time, pinned copy time, H2D wait time, H2D bytes), `host_route_group` (D2H sync wait, grouping, H2D), `table_gather` page-cache hit/miss/read bytes. Record sync duration (host wall around each `stream.synchronize`), not just timestamp.
  3. Add MoE tier counters to trace/summary (or summary metadata + per-layer op rows): per-layer `vram_hits/host_hits/disk_misses`, bytes served per tier, staging ring wait µs, evict/admit counts, CPU-share rows computed, H2D/d2h bytes split by category (weights vs activations/routes). Expose via CLI `--moe-stats`.
  4. Make `GenericRuntime::forward()` trace flush not insert an extra host sync in normal operation; if trace requires per-chunk flush, document it and account it in the trace floor measurement for generic models (currently only dense floor measured).
  5. Add CLI options listed in P0.1/P0.5; add `--profile <file>` (expert profile save/load) to support P1.1/W13.
- **Expected impact**: no direct speed; closes all attribution gaps, fixes doc mislabeling (kernel-only vs span-normalized), lets every subsequent item be accepted/rejected on evidence.

### P1 — model-specific kernels, CPU share, attention and dense PTQ

#### P1.1 CPU AVX2 expert pool + cost-based CPU/H2D split (and combined host memory budget)
- **Files**: new `src/rdna2/runtime/cpu_experts.{h,cpp}`, new `src/rdna2/ops/ggml_cpu_avx2.cpp` (Ryzen 5 5600X: AVX2, 6C/12T, no AVX-512), worker pool persistent 4-6 threads, release-fenced combine; integrate in `gguf_runtime.cpp` expert loop with async route ring; `EngineOptions` `cpu_share` (off|auto|fraction), `ram_reserve_mib`.
- **Changes**: exact block-native AVX2 GEMV/GEMM for Q4_K/Q5_K/Q6_K/Q8_0/Q5_0/IQ4_NL/IQ2_XXS/IQ2_XS/IQ1_M/Q2_K/F16/BF16; cost model from Phase-0 microbench `cpu_us_expert[fmt][rows]` vs `bus_us = bytes / measured_h2d_gbps`; assign largest-row experts to bus first (`bus_by_rows` ratio `cpu_us/(cpu_us+bus_us)`); produce FP32 outputs in route order; combine in fixed deterministic order; report placement rounding deltas vs FP64 oracle.
- **Expected impact**: Qwen3-MoE decode **−30 to −45 ms/token** (1.6 GB host misses: 78-107 ms H2D-only → 45-60 ms combined); DS41 decode **−30 to −60 ms/token**; DS4 **−40 to −70 ms/token**; Qwen4 **−5 to −10 ms/token**; also overlaps CPU work with GPU resident experts within a layer.
- **Risk**: CPU/H2D share host DRAM bandwidth (~40-50 GB/s combined); WDDM readback cost only when CPU share enabled; auto-disable if measured cost model says H2D is faster; never claim placement-independent bitwise output.

#### P1.2 DeepSeek-V4.1 attention, indexer and selection overhaul
- **Files**: `ds41_ops.hip` (`index_scores_kernel:548-585`, `sparse_attention_kernel:610-668`, `route_kernel:710-756`, `compress/latent_post`), `gguf_runtime.cpp:3079-3163`, new `ds41_select_device` kernels; tests in `test_gguf_formats.cpp` for selection parity.
- **Changes**:
  1. **Sparse attention**: one block per (token, head) with 256 threads/8 warps splitting keys; grid = tokens×64 blocks (T=1 → 64 blocks filling 40 CUs instead of 8 blocks); each warp handles `window+topk` strided subset, online-softmax partials merged deterministically in LDS (fixed warp order), then sink logits; decode E4M3/E2M1 rows via 256/16-entry half LUTs, use `V_DOT2_F32_F16` when range-safe (q after FP4 rounding and key values fit FP16; fallback FP32); optionally two heads per block sharing decoded key rows in LDS for 2× decode reduction.
  2. **Indexer scores**: map 32 lanes to 32 index heads per key warp; load q (32×128 floats = 16 KiB) + weights (128 B) into LDS once per token/block; lane h computes 128-dim dot against key row (64 B + 4 scales) loaded/broadcast in LDS/registers; one 5-shfl warp reduce per key instead of 160 shfl; grid `(ceil(width/8), tokens)`. Use half2 dot2 for q/key if FP16-exact after E2M1/E8M0 rounding or int8 dot4 with per-32 scale.
  3. **Device-side top-k & candidate selection**: implement GPU `select_topk` (ascending indices, -1 padding, tie lower position) and `select_candidates` (block maxima, keep top-k blocks, last block pinned; mask bitset) matching `ds41_select.h:16-75` exactly; keep scores/topk/mask device-resident; sparse attention consumes device topk directly; remove score D2H, host `std::vector` per row, partial_sort, topk H2D, candidate mask H2D and both stream syncs.
  4. **Listed-block scoring optimization** for `visible > 16,384` when candidate mask source exists: only score allowed blocks (per `STREAMING_MODELS.md:213-218` gap).
  5. Fuse `attn_q_a` + `attn_kv` (same x) and `compressor_kv` + `compressor_gate` (same x) into dual-output kernels; fuse `compress` + `compress_tail` tail copy; fuse `engram_kv` linear + `engram_gate`? Keep rounding boundaries; at minimum async Engram row gather.
- **Expected impact**: sparse attention 3-10× at ctx ≥512 and DS41 long-context decode; indexer+selection at 4K ctx **10-30 ms/token → <1 ms** (E); removes 2 syncs/index layer; prefill indexer speedup 3-5×.

#### P1.3 Qwen4 QSA: flash/grouped GQA + split-KV decode + indexer/sparse block selection
- **Files**: `qwen4_ops.hip` (add kernels), `gguf_runtime.cpp:1595-1597`, `2035-2072`, `qwen4_kernels.h`; reference upstream `src/ops/softmax_attention/qsa/{prepare,indexer,sparse_gqa}` and `tests/ops/softmax_attention/qsa` for exact semantics.
- **Changes**:
  1. **Flash/grouped GQA**: for QSA (q_heads=16, kv_heads=2, head_dim=256, BF16 K/FP16/BF16 V) load K/V tiles in LDS shared across the 8 query heads of one KV head; FP32 accumulation and softmax; prefill tiles query rows × key tiles; decode split-KV with fixed-order merge kernel, 8-warp blocks, grid `tokens×heads×splits` (T=1 → 64+ blocks instead of 16). Keep exact BF16/FP16 contract; optional scaled-FP16 dot2 route only after oracle qualification.
  2. **Fuse QSA prep/epilogue**: `qsa_extract_qg` into `attn_q` linear epilogue; per-head RMSNorm + partial RoPE fused in one kernel for q and k (or pair heads per block); `gate_mul` folded into attention output store; `kv_store` kept but vectorized (4/8 BF16 per thread).
  3. **Implement QSA indexer/cache/tail/sparse GQA** per upstream contract: index key projection already stored (`indexer.q_proj/k_proj`, `idx_heads=4`, `idx_dim=128`, `idx_topk=2048`, block=4): append 4-token pooled index keys + norm/RoPE, index scores per query, device top-k block selection shared by all query heads, sparse GQA attending selected blocks + visible incomplete-block tail; remove `max_context > 2048` hard error. This is required for exact long-context behavior and unlocks sparse speedup at long ctx.
- **Expected impact**: short-context decode attention ~2-4× faster; at ctx 2048 naive dense attention ~1.5-2.5 ms/token → ~0.3-0.6 ms (E); enables >2048 contexts with top-2048-position indexer budget instead of O(context) per head; saves ~5 launches/layer.

#### P1.4 Qwen4 GDN / hyper-connection fusion and parallel prefill scan
- **Files**: `qwen4_ops.hip:34-311`, `gguf_runtime.cpp:1983-2090`, `qwen4_kernels.h`.
- **Changes**:
  1. **HC linear epilogues**: `linear(hc_*_down_inject)` epilogue computes `lo = silu(down/S)` into `hc_lo` and `w_inj = 2*sigmoid(down[LR+c]/S)` directly (eliminates `hc_lo_kernel`, 2×40+1 launches). Requires linear kernel epilogue mode for generic runtime.
  2. **Fuse `hc_post` + next `group_rmsnorm`**: block per (token, stream) with 256 threads (8 elements/thread) computes new h stream in registers, writes h, reduces RMSNorm, writes normalized `xn`; eliminates 2 norms/layer + final norm launch and avoids re-reading h.
  3. **Parallelize `hc_read_combine`** over hidden blocks (e.g., 8 blocks/token) and fuse activation pack for the following linear; avoid 1-block T=1 latency.
  4. **GDN fusions**: compute beta/alpha inside `gdn_recurrent` prologue from `ba` (removes 30 `gdn_controls` launches/token); fuse L2Norm q/k into `gdn_conv_silu` (block per 2 heads / 256 channels, 128-lane shared reduction; removes 2 launches/layer, 60/token); fuse gated RMSNorm × norm_w × sigmoid(z) into recurrent output per head preserving the BF16 rounding of `rec` before RMSNorm (`f32_to_bf16_rne` boundary), removing `gated_norm_gate` launch and o_bf global roundtrip; keep one block per v_head (32 blocks) or evaluate two-block split with deterministic merge.
  5. **Chunk-parallel GDN prefill scan**: replace serial t loop in `gdn_recurrent_kernel` for T>16 with chunked WY/blocked delta-rule scan (or at least split T across chunks with matrix-factor associative composition) so prefill chunks 64-512 parallelise over token chunks as well as 32 heads; validate against the serial recurrence with FP64/FP32 oracle and exact BF16 outputs for T=1..64.
  6. Fuse `shared_gate` into router GEMM epilogue or compute with sigmoid in shared expert scale-add; fuse `scale_add_rows` into shared down epilogue.
- **Expected impact**: removes ~200-400 launches/token and ~80 1-block kernels: **−2 to −5 ms/token** after streaming fixed (E); GDN prefill serial loop share reduced 2-3×.

#### P1.5 DeepSeek-V2-Lite MLA kernels and DSM launch reduction
- **Files**: `ggml_ops.hip:651-783`, `gguf_runtime.cpp:2717-2882`; new kernels in `ggml_ops.hip` or `ds2_ops.hip`.
- **Changes**:
  1. **Batched `mla_v_q4k_heads_kernel`**: one launch computes all 16 heads' `v_out = W_v(h) * latent` (grid `(ceil(16/heads_per_block), tokens)` or block per token with heads looped); read Q4_K rows from resident `ds2_kv_b` using packed dot4; output directly into `v_out` layout; replaces 16 `matmul_f32` launches/layer (432/token).
  2. **Fused MLA Q/KV prep**: fuse `rope(kv_pe)` + `rmsnorm(kv_pe, kv_rank)` + `row_store_bf16` into one kernel; fuse q rope into q projection epilogue or a single Q+KV rope kernel; remove 2-3 launches/layer.
  3. **MLA attention shared-latent tiling**: block per (token, key-split) loads latent cache tile `[keys][576]` into LDS once and computes all 16 heads' dot/values with per-head online-softmax partials; split-KV across blocks for T=1 (context up to 128/256 in test; longer in production) with deterministic merge; vectorized BF16 loads and FP32 FMA.
  4. **Remove route sync** via P0.3; fuse residual adds into linear output mode (`out += residual` FP32 variant); optimize `mla_absorb_q4k` with dot4 and fewer LDS partials.
- **Expected impact**: removes ~432 + ~80 launches/token and ~2 launches/layer; MLA attention 2-4×; decode target **~10-25 ms/token** after tier fixes (from ~1.55 s trace workload).

#### P1.6 Dense Qwen3.5 PTQ1_0: decoded trit-index sidecar, single-pass token-tiled GEMM, fusions, graph
- **Files**: `src/rdna2/models/qwen35/gguf_model.{h,cpp}` (build sidecar once at load), `linear_a16fast.hip`, `linear_a8.hip`, `producer_fused.hip`, `engine.cpp`.
- **Changes**:
  1. **Decoded 4-trit index sidecar**: at model load, expand each 128-value PTQ1_0 block (28 B stored) into the 32 4-trit LUT indices (32 B) with the exact existing base-3 digit extraction; keep original weights untouched; sidecar in VRAM (151 PTQ tensors: 411.3 MB × 32/28 ≈ 470 MB, **+~58 MB / +14 %**; fits 12 GB easily alongside the 111 MB head). GEMV/GEMM load 4 indices at once (uint4/uint2) and do LUT-dot2 without the Walk multiply chain; bit-identical trit sequence and same FP16/power-of-two scaling; fallback flags unchanged. Test exactness vs current route on random blocks and model outputs.
  2. **Single-pass token-tiled PTQ GEMM** (A16 & A8): CTA computes tile `ROWS×TOKENS` (e.g., 4-8 warps: each warp handles 8 rows × token tile 8-16; weight block decoded once and shared across token tile via LDS/register; x tile per K-block in LDS, not all tokens resident). Dispatch tiles over all tokens in one kernel per projection (or per tile block); eliminate grid.y=ceil(T/4) weight rereads. Keep exact per-token reduction order (fixed order across token lanes) so fallback/exact contract holds; target VGPR ≤80 and no spills for Cols 8/16.
  3. **Producer/GDN fusions**: fuse `gdn_normalize_qk` into `gdn_conv_silu_split`; evaluate fusing `gdn_norm_control_parallel_alpha` with producer (careful with 32-block recompute vs 4-block rotate); keep prior rejected experiments (single-block producer regressed) in mind; don't regress decode.
  4. **Graph capture probe**: capture full T=1 decode chain (device-token chain, 366 kernels, dynamic smem, device-written ids) once per context bucket; compare replay vs eager wall and per-kernel gaps. Only ship if >~0.1 ms/token gain and trace timestamps still valid (graph replay timestamps were noted stale in `DEEP_TRACE_MAP.md:63`; in-kernel wall_clock64 writes inside kernels should remain valid, verify).
  5. Long-context attention split-KV/flash for dense qwen35 (P1.3 pattern) if measurements at ctx ≥2K show it as top-5 component; `score_tokens` chunked path for evaluation throughput (P2/low priority).
- **Expected impact**: decode 2.549 → **~1.9-2.0 ms/token** A16 (A8 2.204 → ~1.65-1.75); prefill 24 T **14.62 → ~8.5-9.5 ms A16**, **9.39 → ~4.8-5.5 ms A8**; T=512 A16 268.6 → ~170-200 ms, A8 165 → ~105-125 ms (all E, microbenchmark-gated).

### P2 — missing capability and long-term

#### P2.1 DeepSeek-V4-Flash (`deepseek4`) support (required for "all local models")
- **Files**: `gguf_runtime.cpp` `gemm_type_id`/`meta_of`/`Impl` arch dispatch; new `init_deepseek4()`/`deepseek4_forward_chunk()` or parameterise the `deepseek41` pipeline by metadata; `ggml_quant.cuh` Q2_K decoder; `gguf_runtime.cpp` tensor bindings/hash routing; tests.
- **Changes**:
  1. Implement Q2_K decode (type 10) and packed dot kernels for IQ2_XXS gate/up + Q2_K down.
  2. Parse `deepseek4` metadata (43 blocks, hidden 4096, 160 experts top-6, expert width 2048, first 3 hash-routed layers per `hash_layer_count=3`, REAP `keep_count=160 from 256`, shared experts, attention/compression/indexer geometry from real headers) and implement hash routing for layers 0-2 (top-k by hash table, matching release semantics) plus standard routing for layers 3-42; reuse DS41 HC/attention/output-group machinery where semantics match; verify against release/llama.cpp reference and tests.
  3. Add its dense/head pin priority (keep token_embd F16 1.06 GB disk-backed per MOE doc §2.4), expert pool 48.7 GB with 40 GB host cache auto + VRAM remainder.
  4. Optional DSpark drafter later after core decode works; default off.
- **Expected impact**: new model capability; target **80-130 ms/token decode** and **50-150 tok/s warm chunk-512 prefill** (E); without it DeepSeek-V4-Flash speed is undefined/unsupported.

#### P2.2 Startup preload, persistent expert profiles, adaptive placement
- Background preload of host cache (bounded rate, cancellable) at engine construction / idle; `--expert-profile-save/load` matching model geometry (record routing counts; seed per-layer quotas; decay/rebalance on prompt boundaries); use Qwen4 `Qwen4-...krakenexperts.json` style profile only as initial experiment (62 positions, optimistic). Report cold vs warm and placement-dependent accuracy.

#### P2.3 MTP/DSpark drafters and speculative decoding (generic runtime)
- Not implemented for generic models; only pursue after decode is cache/tier efficient (speculation adds union experts and disk/CPU traffic; MOE research §2.11 recommends default off on 12 GB until warm resident). For DS4 DSpark 1-stage drafter (1.13 GB experts) and Qwen4 MTP block 40 (0.86 GB Q8_0 experts) are optional; budget VRAM/host explicitly.

#### P2.4 Long-context / quantization roadmap
- QSA indexer >2048 contexts (P1.3), DS41 listed-block >16384 (P1.2), rotated 4-bit / paged KV profiles (LONG_CONTEXT_KV_NOTES) only after tier/kernels; not default until measured quality/KLD gates.
- NVFP4/MXFP4 direct paths already present (`ggml_quant.cuh`, `gguf_quant` decode) and tested synthetically; optimize via LUT/FP16 dot2 once a real artifact exists.

---

## 8. Microbenchmark and instrumentation plan

### 8.1 Existing harness (run from `build\rdna2-dev\bin` with WDDM/RDNA2 env)

```powershell
$env:HSA_OVERRIDE_GFX_VERSION = '10.3.1'
$env:PATH = "$pwd;C:\Windows\System32;C:\Windows"

.\ninfer_rdna2_g0_probe.exe            # hardware anchors + probe_g0.txt
.\ninfer_rdna2_bench_isa.exe           # fdot2/sdot4/sdot8/fma anchors
.\ninfer_rdna2_bench_linear.exe        # PTQ linear microbench
.\ninfer_rdna2_bench_components.exe <qwen35.gguf> out.txt
.\ninfer_rdna2_bench_e2e.exe <qwen35.gguf> --prompt 24 --decode 32 --chunk 64 --context 256 --repeats 5 --warmup 1
.\ninfer_rdna2_bench_trace_floor.exe <qwen35.gguf> floor.jsonl
.\ninfer_rdna2_test_ops.exe            # FP64/CPU oracles
.\ninfer_rdna2_test_optimized.exe      # bitwise fused A16/A8 vs separate GEMV
.\ninfer_rdna2_test_gguf_formats.exe   # NVFP4/MXFP4 decode + ds41_select
.\ninfer_rdna2_test_e2e.exe <model.gguf> gen --tokens 2 --context 256 --chunk 64 --cache-mib 512 --trace <trace.jsonl>
.\ninfer_rdna2_test_smoke.exe <gguf> "<prompt>" <max_new>
```

Known gaps in existing harness: no Qwen4 trace/profile stored; no `--plan-seconds`/`--host-cache-mib`/`--expert-io`/`--preload`/`--moe-stats` flags on `test_e2e`/`bench_e2e`; `test_e2e` default `max_context=256`, chunk 64; `test_smoke` `max_context=1024`, chunk 64; no generic model trace floor check; no H2D/disk/I/O probe; no GPU-side model benchmark for Qwen4 (only smoke/e2e gen).

### 8.2 New probes and benchmarks to add (all with exact shapes/metrics/gates)

| Tool (new or extend) | What it measures | Cases | Metric / gate |
|---|---|---|---|
| `probe_sync_transfer.hip` | WDDM sync cost, D2H 8B latency, pinned vs pageable H2D bandwidth, async depth, pinned alloc/VRAM side effect | `hipStreamSynchronize` after 0/1/10/100/300 kernels; D2H 8B pinned+sync ×1000; H2D 0.5/1/2/4/8/16/64 MiB pinned/pageable, depths 2/4/16, 1/2 streams; `hipHostMalloc` 0.25-2 GiB free-VRAM delta; `ReadFile` buffered vs `OVERLAPPED|NO_BUFFERING` QD1/8/16 on real expert extents from C:/E:; mmap fault vs read_at | GB/s, µs latency, p50/p95; sets real `h2d_gbps` and confirms planner/tier math; logs in `profiles/rdna2/baselines/` |
| `bench_quant_kernels.cpp` | Old `matmul_f32` vs new format GEMV/tiled GEMM/grouped expert kernels | Formats: Q4_K,Q5_K,Q6_K,Q8_0,Q5_0,IQ4_NL,IQ2_XXS,IQ2_XS,IQ1_M,Q2_K,F16,BF16,F32; shapes `(N,K)` from Qwen4 (512×2048, 2048×512, 8192×2048, 260×8192, 8192×256), DS41 (2304×5120, 5120×2304), DS2 (1408/2816×2048), Qwen3-MoE (768×2048, 2048×768), head (248320×2048 Q8_0; 129280×5120 Q5_K); T∈{1,2,3,4,8,16,32,64,256}; single expert and grouped 8/40 experts × rows | µs, weight GB/s, TFLOP/s, grid/block/LDS/VGPR/spill; FP64 oracle max abs/rel; gate: ≥3× old BM/S for T=1, ≥2.5× T=35, no spill |
| `bench_attention.cpp` | Dense Qwen35 attention vs split-KV/flash; QSA dense GQA vs grouped flash; Qwen3-MoE GQA; DS2 MLA absorb/attention/batched-V; DS41 index_scores + sparse_attention (window 128 + topk 512, 64 heads, d512) vs split-key/shared decode + lane-head indexer | T∈{1,16,64}; ctx/pos∈{128,256,512,1024,2048,4096}; d∈{128,256,512}; heads (8/2, 16/2, 32/4, 64); window/topk 64/256/512; grid occupancy vs 40 CU | µs/call, GB/s, TFLOP/s, blocks vs 40 CU, oracle max abs/rel (tie/softmax tolerance); T=1 sparse blocks ≥32; gate ≥3× attention, ≥2× indexer |
| `bench_gdn.cpp` | Dense qwen35 GDN decode/chunk vs Qwen4 GDN recurrent serial vs fused/parallel scan; HC/GDN fused kernels | T∈{1,2,4,8,24,35,64,128}; heads 16/32, d128; fused conv+l2norm, controls-in-prologue, gated-norm-in-output, parallel scan; validate BF16 boundaries exactly | µs/layer, state GB/s, TFLOP/s, bitwise/BF16 exact vs reference for default, tolerance for opt-in |
| `bench_qwen4_breakdown` (extend `test_e2e`/`bench_e2e`) | Full Qwen4 35-token prefill + decode with trace; isolate planner vs forward; cold vs warm host cache | `--plan-seconds 0|0.2|5`, `--host-cache-mib 0|4096|24576`, `--chunk 64|256`, `--preload`; trace rows + tier counters | Per-op dev/host/sync, H2D/d2h bytes, hits/misses/evictions; gate: `plan_query_cache` reported separately, sync count per layer, warm prefill ≤1.2 s after P0 |
| `bench_ds41_breakdown` | DS41 2-token and 271-token prompt, decode 4 steps with trace | cache 512/2048/auto MiB, host 0/4/32 GiB, chunk 64/256/512, index/route selection on GPU; measure cold/warm separate | Per-layer time, expert union bytes read, disk/H2D bytes, syncs, sparse/indexer time; gate: chunk 512 reduces weight reads to 66 GB once; prefill 271 ≤15 s target |
| `bench_trace_floor_generic` | Trace-on/off floor for Qwen4/DS41/DS2/Qwen3-MoE including syncs per chunk | identical prompts, interleaved, 5 rounds | delta ≤1-2 % prefill/decode; output ID parity |
| `probe_graph_chain.hip` | HIP graph capture/replay of 350-node chain with dynamic smem, small H2D, hipMemsetAsync, device-written token; timestamp freshness | eager vs graph replay, 100 warm runs; check wall_clock64 writes inside graph nodes | wall ms/token, per-kernel gaps, output parity; ship only if gain >0.1 ms and timestamps valid |
| `test_model_oracle.py/.cpp` | Real-model accuracy checks after fast-route changes | fixed prompts for each model; FP64/CPU reference logits on small oracle tensors; greedy IDs, logprob deltas/KLD; placement (VRAM/host/CPU/disk) comparisons | No unexplained regression vs baseline; document A16/A8/CPU-placement deltas explicitly |

### 8.3 Trace / instrumentation contract (always compiled, CLI `--trace`/`--moe-stats`)

- Keep the existing device `wall_clock64` slot + per-block end timestamp mechanism; no per-op WDDM events. Extend with:
  1. **Host phases** as op rows (`op` with `host_only=true` or separate `host` kind): `plan_query_cache`, `weight_stage_read`, `weight_stage_copy`, `host_route_group`, `table_gather`, `logits_d2h`, with duration, bytes, and queue-wait time.
  2. **Sync durations**: record host wall time around every `stream.synchronize` by phase/step/reason (`route`, `pos`, `embedding`, `indexer`, `logits`, `plan`, `trace_flush`). Trap row summary by reason.
  3. **Tier counters**: per layer and totals for VRAM expert hits/misses, host hits/misses, disk reads (count/bytes/µs), H2D bytes/µs, evictions/admissions, staging ring waits, CPU-share rows/µs, per-expert op count. Add trap row/JSON `moe_tier`.
  4. **Per-kernel metadata**: grid/block/LDS/bytes/flops for every kernel including `NINFER_TRACE_CALL` sites; register count/spills optionally emitted at build/bench.
  5. **Trace floor**: run on every model family, not just dense Qwen3B; include planner/indexer syncs in cost; if trace mode adds per-chunk sync, measure and keep overhead ≤2 %.
  6. **Trap rows** (currently dispatch/memory/synchronization/allocation/transfer/dependency/accuracy/regression in `trace.cpp:653-708`): add fields for host staging time vs kernel time, sync time by reason, tier bytes, queue depth; fix the doc's kernel-only vs span-normalized metric definitions.
  7. **Dense-specific**: keep `--trace` on `bench_e2e`; also add a compact per-layer table for generic runtime (layer index × phase × dev/host/bytes) to make waterfall automation possible.

### 8.4 Correctness and A/B protocol

- **Oracle rule** (per `CONTRIBUTING.md`/`AGENTS.md` and `docs/maintainer/op-development.md`): every mathematical/quantized kernel gets an independent naive FP32/FP64 oracle using decoded stored blocks (scales applied per block), at real model shapes and boundary values; exact codecs (Q2_K/Q4_K decode, trit index sidecar) get exact oracles.
- **Routes**: default lossless FP32 path must remain available and unchanged where promised; fast A8/A16/IQ-LUT routes are explicit routes with per-tile fallback flags and independent qualification; report max abs/rel, logprob deltas, top-1 agreement, and placement-dependent deltas (CPU vs GPU expert compute/rounding) rather than claiming cross-route bitwise equality.
- **Performance A/B**: preserve baselines under `profiles/rdna2/baselines/`; interleaved identical workload; report median + MAD/spread, worst run, cold vs warm cache, exact commands/hardware; no cherry-picking best run; record rejected experiments (see §9). Acceptance is end-to-end prefill/decode and TTFT with correctness rerun, not just kernel microbenchmarks; kernel microbenchmarks establish route feasibility, then trace attributes end-to-end.

---

## 9. Rejected, negative and dangerous approaches (keep visible)

From `DEEP_TRACE_MAP.md:381-402` and code audit — do not repeat without new evidence:
- Full unroll of A16 block dot (code size/VGPR regression: decode 3.43→3.58 ms).
- Single-block fused RMSNorm+rotate (lost 4-CU parallelism: decode regressed).
- k=6144 streaming-LDS GEMV (changed accumulation order, broke exact output IDs; not shipped until bitwise root cause fixed).
- Global read-only LUT for all routes (decode +17 %; keep LutMode split: LDS-swizzle GEMV vs global GEMM).
- Cols16/Cols8 PTQ GEMM with all-token x LDS (VGPR spills: A16 16.07→19.68 ms prefill); the new token tiling must stream x per K-block and verify spills.
- Fused linear projection grid caps 128/160/192 (no gain); per-kernel WDDM events (24-54 µs floor); dual-stream/high-priority overlap (0.88× speedup; WDDM serialization); graph event timestamps stale; raw direct-to-LDS copy probe reads zeros on this toolchain.
- WDDM-specific traps (from `BASALT_MOE_STREAMING_NOTES.md:59-62,135-137`): host route readbacks can cost tens of ms per layer when they drain an active queue; do not rely on CUDA pinned/VMM assumptions; pin ≤1 GiB staging + optional bounded hot subset, keep host cache pageable; test NTFS unbuffered serialization with QD sweep before choosing direct I/O default; avoid `MappedFile::at` for 14-110 GB tables (OS page cache growth/output; use bounded engine page cache).
- `plan_query_cache` default 5 s inside prefill is a measurement/product trap: it both hides latency and defeats cross-call reuse; do not treat its removal as "prefill speedup" without reporting the cold-start disk floor honestly.
- HIP graph benefit is unproven on WDDM/gfx1031 (tiny 2-kernel graph took 2.45 ms/1000 replays vs 1.86 ms/1000 eager kernels; graph launch overhead may cancel gap savings). Treat P1.6 graph as probe-gated, not assumed.
- `query_plan_seconds`/host cache defaults discrepancy (`EngineOptions` auto/4096 MiB vs `STREAMING_MODELS.md` says default 2048 MiB) must be fixed in docs and CLI before benchmark comparisons.
- Do not introduce CUDA/WMMA/TMA/PDL assumptions, BF16 hardware dot, `sudot4/8`, or cooperative launch: unavailable on gfx1031 (`RDNA2_FUNCTION_TABLE.md:280-287`).

## 10. Appendix — quick formulas and line index

### 10.1 Staging / hit-rate arithmetic
- Whole-expert VRAM slots at budget `Bv`: `slots = Bv / align_up(blob,4096)`; Qwen4 blob 1.90-2.30 MB, DS41 7.74-10.23 MB, DS4 7.078 MB, DS2 ~4.9 MB (E), Qwen3-MoE ~2.65 MB (E).
- Current 1 MiB tile slots: Qwen4 3 slots/expert (`589,824/1,048,576=56%`, `720,896/1,048,576=69%`, `860,160/1,048,576=82%`); DS41 ~9 slots/expert for ~8.6 MB blob; host cache same granularity.
- Host cache target: `min(expert_pool, max(0, TotalPhys - os_floor - host_fixed))`; 48 GB host → 40.8 GiB with 6 GiB floor + 1 GiB fixed (MOE doc §2.5).
- Staging floor per token = `miss_bytes / effective_GBps`; measured DS41 span-normalized effective 2.6 GB/s (staging + H2D) (**M**), desired async: disk 2.4-4 GB/s + H2D ≥10-20 GB/s overlapped (E; probe).
- Kernel instruction budget at 372 GB/s and 2.5 GHz / 40 CU: ~3.72 bytes/cycle/CU. A kernel at `k` warp-instructions per weight byte needs `3.72k` warp-instructions/cycle/CU to stay bandwidth-bound; budgets of ~4 warp-instr/cycle/CU mean k ≤ ~1.0 (packed dot4/dot2 GEMV targets k=0.2-0.4 vs current DS41 matmul ~3-5 effective).

### 10.2 Exact source index for the citations used above
| Topic | File:lines |
|---|---|
| Engine option defaults | `include/ninfer/rdna2/engine.h:14-39` |
| Generic arch dispatch/init | `src/rdna2/runtime/gguf_runtime.cpp:76-116, 840-894, 3573-3604` |
| WeightCache | `src/rdna2/runtime/gguf_runtime.cpp:118-458` |
| Planner | `src/rdna2/runtime/gguf_runtime.cpp:994-1143, 3848` |
| `linear` streaming | `src/rdna2/runtime/gguf_runtime.cpp:954-980` |
| Row gather/dequant sync | `src/rdna2/runtime/gguf_runtime.cpp:1145-1189` |
| Qwen4 init/forward/logits | `src/rdna2/runtime/gguf_runtime.cpp:1533-1866, 1868-2232, 2234-2239` |
| DS41 init/forward/logits | `src/rdna2/runtime/gguf_runtime.cpp:2241-2677, 2885-3327, 3329-3334` |
| DS2 forward/logits | `src/rdna2/runtime/gguf_runtime.cpp:2679-2883, 3336-3345` |
| Qwen3-MoE forward/logits | `src/rdna2/runtime/gguf_runtime.cpp:3347-3528, 3530-3539` |
| Generic generate loop | `src/rdna2/runtime/gguf_runtime.cpp:3808-3889` |
| Mapped file read/open/prefetch | `src/rdna2/artifact/mapped_file.cpp:78-175, 177-212` |
| Generic matmul/dequant/elementwise/attention/route/MLA | `src/rdna2/ops/ggml_ops.hip:21-177, 182-783, 790-1052` |
| Qwen4 kernels | `src/rdna2/ops/qwen4_ops.hip:34-371, 375-607` |
| DS41 kernels | `src/rdna2/ops/ds41_ops.hip:185-799, 806-1051` |
| Dense Qwen35 kernels | `src/rdna2/ops/qwen35_ops.hip:21-976, 980-1356`; `linear_a16fast.hip`, `linear_a8.hip`, `producer_fused.hip` |
| Dense engine flow | `src/rdna2/runtime/engine.cpp:117-182, 441-758, 862-995` |
| Trace | `src/rdna2/core/trace.h:71-177`, `trace.cpp`, `trace_slot.h` |
| Bench/test harness | `tests/rdna2/{bench_e2e.cpp,bench_components.hip,bench_trace_floor.cpp,test_e2e.cpp,test_smoke.cpp,probe_g0.hip}` |
| Existing evidence | `docs/rdna2/{DEEP_TRACE_MAP.md,STREAMING_MODELS.md,MOE_EXPERT_TIER_RESEARCH.md,BASALT_MOE_STREAMING_NOTES.md,RDNA2_FUNCTION_TABLE.md,LONG_CONTEXT_KV_NOTES.md}`; `profiles/rdna2/` |
