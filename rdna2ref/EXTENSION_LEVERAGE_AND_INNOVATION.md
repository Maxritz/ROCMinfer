# RDNA2 / ROCm extension leverage and out-of-the-box inference design

Target: RX 6700 XT (`gfx1031`), Windows 11 WDDM, ROCm 10.x / HIP 7.18
(`AMD clang 24.0.0git`, rocclr). This note separates what is actually available from
what is folklore, and maps every lever onto the inference pipeline.

Evidence labels: **M** = measured on this host; **C** = code/ISA-derived; **E** =
hypothesis that needs a microbenchmark before it is allowed to drive an A/B.

---

## 1. Measured state after the Qwen4 multi-token fixes

Two correctness bugs were fixed in this cycle:

1. `q4_qkvz` workspace was allocated as `T * GDN_QKV` instead of `T * QKVZ`
   (missing the `z` half); multi-token cursor overflowed into neighbouring device
   allocations. Workspace is now `T = max(chunk_capacity, q4_verify_rows)` and
   `pos_dev` holds at least 8 positions.
2. The final hyper-connection projection wrote `output_hc_down` with stride `LR`
   while `hc_lo_f32` reads `down[t][LR + S]`. Row `t > 0` read the wrong offset,
   which made every multi-token final hidden row after row 0 wrong (chunked
   prefill logits depended on final chunk size, and speculative verification rows
   1..K-1 were degraded while row 0 matched the single-token path exactly).
   The projection now writes with stride `LR + S`.

After the fix, prefill chunk sizes 1..8 produce identical logits (tile-kernel
chunks differ only by FP accumulation order), and lookup-ngram speculative
decode matches ordinary greedy output exactly, including full rollback with
forced bad drafts (`spec_accepted == spec_batches`, accepted=1).

### 1.1 Qwen4 decode trace (warm profile, 24 repeated-prompt tokens, drafts=3)

Untraced: `prefill_s=2.47` (cold, 53 tokens), `decode_s=0.379` for 20 output
tokens (5 verify batches, 17/20 draft tokens accepted). Route syncs dropped
from 800 (`drafts=0`) to 120 (`drafts=3`), `route_sync_ms` from ~502 to 65 ms
over 20 tokens.

Traced run (`q4sp_trace.jsonl`):

| Phase | Span (ms) | Kernel busy (ms) | Gap/sync (ms) | Kernels | Notes |
|---|---:|---:|---:|---:|---|
| prefill (53 tok, cold) | 2400.6 | 321.3 (13%) | 2079.3 (87%) | 22,934 | expert fetch + H2D + host gaps |
| plan (2 s budget) | 1.4 | 1.4 | 84.2 | 1 | only one Q8_0 head probe fits in 2 s |
| verify (5 batches) | 289.1 | 163.4 (57%) | 126.4 (43%) | 27,165 | ~1,358 launches/token |
| decode (remaining) | 88.1 | 49.1 (56%) | 39.7 (44%) | 8,541 | |

Verify kernel busy by format (logical weight bytes passed to launches):

| Format | Device ms | Launches | Weight GB | Effective GB/s |
|---|---:|---:|---:|---:|
| Q8_0 | 62.8 | 2,075 | 12.14 | 193 |
| Q4_K | 43.9 | 6,412 | 3.83 | 87 |
| Q5_K | 25.7 | 5,498 | 3.99 | 155 |
| Q6_K | 5.6 | 1,146 | 0.99 | 177 |
| F32 | 4.4 | 200 | 0.42 | 95 |

Key conclusions:

- **Host/sync/launch gaps are ~44% of decode wall time and 87% of cold prefill**.
- Q4_K decode is instruction-bound at 87 GB/s (vs 372 GB/s sustained DRAM
  probe); Q5_K at 155 GB/s, Q6_K at 177 GB/s. Q8_0 reaches 193 GB/s on
  fragmented small matrices and 325–368 GB/s on dense whole-tensor GEMV.
- Speculative batching already amortizes the fixed dense weight read: Q8_0
  dense weights are read once per verify batch, not once per token.
- Prefill is dominated by cold expert reads (4.9 GB host-cache fills, 8.15 GB
  H2D) and 22.9k launches, not by math.

### 1.2 S1–S2 implemented optimizations (same-process scores)

Changes landed after the baseline trace:

- `rope_pos_f32`: implicit positions `pos0 + t`; removed the per-forward position
  H2D copy and `stream.synchronize()` for Qwen4, DeepSeek-V2 and Qwen3-MoE.
- Device `argmax_rows_f32` plus 4-byte id readback (full-vocabulary D2H drops
  from 24.03 MB to 0.191 MB per traced run; no host 248k scan).
- Coalesced GDN recurrent state layout `[v_head][i=j&31][tid=d*4+(j>>5)]`
  (512 contiguous floats per load/store); GDN recurrence 3.55 → 3.14 ms traced.
- Fused MoE kernels: `fused_gate_up_silu_kernel` decodes gate and up weight rows
  together, shares the activation load and computes `silu(gate)*up` in registers;
  `fused_down_scatter_kernel` fuses down projection and weighted scatter-add.
  Bitwise identical to the primitive sequence in unit tests (Q8_0/Q5_0/Q4_K/
  Q5_K/Q6_K/F32, tokens=3 with `x_row_ids`, max_abs=0). Shared expert uses the
  same fused kernels when pinned and `T <= 8`. Route top-k normalization merged
  into the selection kernel.
- LDS-staged activation strips for `SK=1` decode matmuls, bank-conflict-free
  swizzle (lane two-float4 layout), shared across 8 row warps.

Measured Qwen4 repeat prompt (`prompt_tokens=53`, 20 output tokens, warm profile,
`max_context=2048`, drafts=3, query_plan=2 s; `test_smoke`):

| Run | prefill s | prefill tok/s | decode s | decode tok/s |
|---|---:|---:|---:|---:|
| cold profile, run 1 | 2.491 | 21.3 | 0.291 | 68.7 |
| same process, run 2 | 0.360 | 147.4 | 0.302 | 66.2 |
| same process, run 3 | 0.360 | 147.4 | 0.289 | 69.4 |

The first-call prefill is dominated by 8.15 GB first-touch H2D and 4.9 GB disk
reads (cold expert cache), not prefill arithmetic. With weights resident, prefill
is 147 tok/s vs decode 66–69 tok/s; prefill beats decode as expected. DeepSeek-V2
shows the same pattern (run 1 cold: 9.6 tok/s prefill, 19.4 tok/s decode;
run 2 warm: **118.2 tok/s prefill vs 50.6 tok/s decode**, same output ids).

Trace delta (traced run, 20 output tokens, 5 verify batches):

| Version | Launches | Syncs | D2H MB | Verify span ms | Verify busy ms | Verify gap ms |
|---|---:|---:|---:|---:|---:|---:|
| S0 baseline | 58,641 | 400 | 24.03 | 289.08 | 163.39 | 126.38 |
| S2 fused MoE | 32,975 | 386 | 0.191 | 238.78 | 153.65 | 85.77 |
| S4 + shared fusion + route norm merge | 31,655 | 386 | 0.191 | 238.03 | 154.77 | 83.83 |

Warm-profile untraced decode improved from ~0.343 s (S1) to 0.289–0.302 s
(66–69 tok/s) for 20 tokens; full rollback with forced bad drafts remains
token-identical.

### 1.3 S2b overlapped expert reads, host-slot prefetch and mapped-row prefetch

Implemented after the S2 trace:

- **Concurrent positioned file reads (`MappedFile::read_at`)**: Windows read
  handle opened `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`; each read uses
  its own `OVERLAPPED` + event, so multiple worker threads issue concurrent
  expert-extent reads on the same shard without a per-file mutex. POSIX `pread`
  path is now lock-free as well. (`tests/rdna2/probe_io.cpp` measures the
  baseline: 512–768 KiB random extents, cold single-handle sync 1.47 GB/s,
  overlapped QD1 1.78 GB/s, overlapped QD4 **3.56 GB/s**; OS-cache-warm reads
  14–15 GB/s.)
- **`WeightCache` async host-slot prefetch pool** (4 worker threads): before a
  layer's expert loop, the active experts that the synchronous path would admit
  to the host tier (hot: prior heat + route count >= 1.5) are reserved in the
  existing pinned host slots and read by workers in parallel. `acquire` waits
  for the prefetched expert, commits its host-slot metadata and issues the H2D
  copy. One-shot experts stay on the bounded 4-slot staging ring so they do not
  pin extra RAM or evict page cache. Per-layer prefetch is triggered for Qwen4,
  DeepSeek-V2, DeepSeek-V4.1 and Qwen3-MoE. Counters:
  `prefetch_launched / prefetch_consumed / prefetch_failed`.
- **Batch mapped-row prefetch**: `MappedFile::prefetch_ranges` /
  `MappedFiles::prefetch_ranges` call `PrefetchVirtualMemory` once per batch of
  scattered embedding/PLE/Engram row offsets before copying rows in
  `lookup_rows_dequant`.
- **Pinned H2D probe** (`tests/rdna2/probe_h2d.hip`): 27.7 GB/s regular pinned,
  27.9 GB/s write-combined (2 MiB chunks); H2D is not the bottleneck.

Measured results (same-process scores, `test_smoke`):

| Model / run | prefill_s | prefill tok/s | decode_s | decode tok/s |
|---|---:|---:|---:|---:|
| Qwen4 cold profile, before S2b | 2.491 | 21.3 | 0.291 | 68.7 |
| Qwen4 cold profile, after S2b | **2.038** | **26.0** | 0.290 | 68.9 |
| Qwen4 warm profile, before S2b | 0.360 | 147.4 | 0.302 | 66.2 |
| Qwen4 warm profile, after S2b | **0.358** | **148.1** | 0.287 | 69.6 |
| DeepSeek-V2 cold, before S2b | 1.976 | 9.6 | 0.206 | 19.4 |
| DeepSeek-V2 cold, after S2b | **1.077** | **17.6** | 0.143 | **28.0** |
| DeepSeek-V2 warm, after S2b | 0.161 | 118.3 | 0.079 | 50.5 |

Qwen4 cold prefill improved **18%** (2.49 → 2.04 s, 21.3 → 26.0 tok/s) with
`prefetch_launched=2434`, `prefetch_consumed=2434`, `prefetch_failed=0` on the
warm-profile first run. DeepSeek-V2 cold prefill improved **1.84×** (9.6 → 17.6
tok/s) with `prefetch_launched=753`, `prefetch_consumed=753`, `prefetch_failed=0`.
Warm decode/prefill and output token ids are unchanged. Cold prefill remains
I/O-bound (8.15 GB expert H2D / ~5–8 GB disk reads for a 53-token Qwen4 prompt);
the trace still shows ~1.35 s of host wait before fused MoE kernels.

---

## 2. Verified platform and extension inventory

### 2.1 Device facts (`hipInfo`, **M**)

| Property | Value |
|---|---|
| Compute units / WGPs | 40 CUs / 20 WGPs (HIP reports `multiProcessorCount=20`) |
| Wavefront | 32 lanes, 256 VGPR dwords/thread max |
| Threads / multiprocessor | 2048 (per WGP view); max 1024/block |
| LDS | 64 KiB/block, 128 KiB/multiprocessor |
| L2 reported | 3 MiB (plus 96 MiB Infinity Cache, not reported by HIP) |
| VRAM | 12 GiB, 3 GiB reported L2; `isLargeBar=0` |
| Sustained DRAM read | 372 GB/s (`probe_g0`, **M**) |
| `cooperativeLaunch` | **0** (no grid-wide sync primitive via cooperative groups) |
| Dynamic parallelism | 0 |
| Concurrent kernels / streams | `concurrentKernels=1`, but two-stream kernel probe gives **0.856×** (serialized/slower on WDDM, **M**); priorities exist (`low=1 high=-1`) and make no difference |
| `canMapHostMemory` | 1; prior `hipHostMallocMapped` write probe hung on WDDM (avoid) |
| Native host atomics | 1 |
| Instruction peaks (bench_isa) | FP32 FMA 5.48 TF/s, HFMA2 12.1 TF/s, `v_dot2_f32_f16` 11.4 TF/s, `v_dot4_i32_i8` 22.7 TOPS, `v_dot8_i32_i4` 48.5 TOPS |
| Launch floor | 0.5–0.6 us host, 0.64–0.81 us inter-kernel gap; WDDM event pair 24–54 us |
| HIP graph tiny probe | 1000 eager tiny kernels 1.86 ms vs 1000 2-kernel graph replays 2.45 ms (not a free win) |

### 2.2 What “1000+ extensions” actually means on gfx1031

LLVM's AMDGPU backend carries roughly a thousand target intrinsics/builtins across
all AMD generations. On gfx1031 + HIP 7.18:

- Matrix cores (`MFMA`, `WMMA`) are **absent** on RDNA2 consumer: verified
  `__has_builtin(...) == false`.
- Cooperative grid launch is **unavailable**; a custom atomic global barrier
  inside a persistent kernel is the only grid-sync option.
- Multi-stream kernel concurrency does not pay on this WDDM stack (**M**).
- Most remaining intrinsics are internal or for other ISAs; roughly 60–80 are
  relevant to us.

Verified with `__has_builtin` during the HIP device pass (**M**):

| Available (**M**) | Not available (**M**) |
|---|---|
| `__builtin_amdgcn_global_load_lds` | `wmma_f32_16x16x16_f16_w32` |
| `ds_bpermute`, `ds_permute`, `ds_swizzle` | `mfma_f32_16x16x16f16` |
| `readfirstlane`, `readlane`, `mbcnt_lo/hi` | `buffer_load_dwordx4` builtin |
| `s_barrier`, `wave_barrier`, `sched_barrier`, `sched_group_barrier`, `s_waitcnt` | `flat_load_dwordx4` builtin |
| `alignbit`, `alignbyte`, `perm` | `ds_read_b128`/`ds_write_b128` builtins (use inline asm) |
| `fdot2`, `sdot4`, `udot4`, `sdot8`, `udot8` | `global_atomic_fadd_f32` builtin |
| `mov_dpp`, `update_dpp` | `__builtin_amdgcn_waitcnt` |
| `s_memtime`, `s_memrealtime`, `ballot_w32/w64` | |
| `exp2f`, `rcpf`, `rsqf`, `fract`, `frexp_mant`, `ldexp` | |

Inline asm still reaches `ds_read_b128`, `ds_write_b128`, `global_load_dwordx4`,
`buffer_load_dwordx4` (if a descriptor is built), cache modifiers (`glc`, `slc`,
`dlc`, `nt` where valid), and `global_atomic_add_f32`.

HIP runtime flags present in headers and worth testing: `hipHostMallocWriteCombined`,
`hipHostMallocMapped`, `hipHostMallocCoherent/NonCoherent`, `hipHostRegisterReadOnly`,
`hipStreamCreateWithPriority`, `hipGraph*`, `hipMemPool*`, VMM (`hipMemCreate/Map`),
`hipMemAdvise`, `hipMemPrefetchAsync`. Note: mapped host memory and zero-copy paths
must be probed in a throwaway process with a timeout; device writes to mapped host
memory already hung WDDM once.

---

## 3. Pipeline flowchart with extension hooks

```mermaid
flowchart TD
  A["Disk: GGUF shards / PLE table / Engram table"] -->|"Windows IO"| B["Host RAM / OS page cache"]
  B -->|"ReadFile overlapped IOCP, PrefetchVirtualMemory, FILE_FLAG_SEQUENTIAL_SCAN, mmap vs pread"| C["Pinned staging ring"]
  B -->|"hipHostRegisterReadOnly / direct read-only host access (UNVERIFIED; timeout-probe)"| K
  C -->|"hipHostMallocWriteCombined, large-page VMM, batched H2D"| D["VRAM expert/dense pool + host pinned cache"]
  D -->|"cache policy: glc/slc/dl/nt, Infinity Cache residency"| E["RDNA2 compute"]
  E -->|"async global_load_lds, ds_read_b128, LDS double buffer"| F["Matmul core"]
  F -->|"v_dot4_i32_i8 / v_dot8_i32_i4 / v_dot2_f32_f16, packed int8/int4 activation"| G["MoE / GDN / HC / QSA nonlinear"]
  G -->|"fused MoE gate+up+silu, fused down+weighted-sum, fused GDN layer, flash-decode attention"| H["Head + device argmax/sampling"]
  H -->|"4-byte D2H only; ring token id in VRAM"| I["Next token"]
  I -->|"device-resident token loop; no CPU sync between greedy tokens"| E
  G -.->|"route ids stay on device; slot table in VRAM"| E
  B -.->|"prefetch rows for PLE/Engram using current + drafted tokens"| C
  D -->|"prepack once to native ABI: int8/int4 blocks, separated scales, gate/up interleaved"| D
```

ASCII view of the same pipeline:

```text
DISK ──async pread/IOCP──► page cache ──► pinned host cache ──H2D──► VRAM tiered pool
  │  (PLE/Engram rows prefetched for token+drafts)        │                │
  │                                                        │                ▼
  └──────────────► CPU AVX2 miss-share (optional)          │        RDNA2 WGPs x20
                                                           │         ├─ prepacked weights (decode once)
HOST CONTROL                                               │         ├─ int8/int4 dot4/dot8 + fdot2
  ├─ no per-forward stream.synchronize (pos in kernel arg) │         ├─ global_load_lds + LDS b128
  ├─ no full-logits D2H: device argmax/top-k, 4B copy      │         ├─ fused MoE (3 kernels/layer)
  ├─ route/slot table in VRAM (device-driven when resident)│         ├─ fused GDN layer + transposed state
  └─ single final sync per burst / generation              ▼         └─ KV/state fits 96MB Infinity Cache
                                                       DEVICE TOKEN RING (greedy loop stays on GPU)
```

---

## 4. Lever assessment: what can actually go faster

Expected gains are brackets; **M** means measured evidence exists, **C** code-derived,
**E** hypothesis to close with a microbenchmark. No row is accepted without an
oracle/correctness check and an end-to-end trace.

### 4.1 Host, disk and staging

| Lever | Mechanism | Expected | Confidence / risk |
|---|---|---|---|
| Overlapped I/O ring | Replace synchronous `ReadFile` under mutex with IOCP/pre-created overlapped reads at depth 8–16 into pinned ring; read gate/up/down extents of expert in one batch submission | Cold prefill gaps 2.08 s → target <0.4 s; cold decode first-touch | **E**, high value for DS41/DS4/Qwen4 prefill |
| Pin/prefetch PLE and Engram rows | Row ids are deterministic from token + draft tokens; issue async reads before the layer that needs them; keep table in page cache (Qwen4 PLE 13.4 GiB fits 41 GiB free RAM) | Remove random 1.4 KB per-token read stalls | **E**, low risk |
| `PrefetchVirtualMemory` / sequential hints | Prefetch next layer's predicted hot experts while current kernels run; prefer buffered page-cache reads over `NO_BUFFERING` for reused experts | Less host wait on warm experts | **E**, low risk |
| Write-combined pinned staging | `hipHostMallocWriteCombined` for CPU-filled staging buffers; benchmark CPU memcpy + H2D vs regular pinned | Possibly +10–30% staging fill | **E**, probe first; some drivers make WC slower |
| Larger/contiguous expert slot packing | Pack gate/up/down contiguously (already) and enqueue multiple experts' H2D back-to-back; slot-aware batch H2D from host pinned cache | Fewer copy launches/events | **E** |
| mmap vs `read_at` A/B | Page-cache mapped file for random rows (PLE/Engram) vs buffered pread for sequential expert blobs | Row tables win with page-cache views; experts win with pread | **E**, earlier notes report mmap random faults poor |
| DirectStorage / GPU decompression | RDNA2 hardware supports it, but GGUF payload is already compressed blocks and Windows ROCm/ROCclr path not exposed here | Not useful for raw GGUF; only if a native GPU-compressed cache format is built | **C**, low priority |
| Large-page/VMM pool | 2 MiB VRAM mappings for 10 GiB cache reduce TLB pressure when streaming experts | Unknown, small–moderate | **E**, first check `VirtualMemoryManagementSupported` |

### 4.2 Synchronization, dispatch and control

| Lever | Mechanism | Expected | Confidence / risk |
|---|---|---|---|
| Remove per-forward `stream.synchronize()` | `qwen4_forward_chunk` synchronizes after copying positions every call. Pass `pos0` as kernel argument or compute positions in a device kernel | ~0.1–0.5 ms/token + removes pipeline bubble | **C**, trivial |
| Device argmax + 4-byte readback | Head currently D2H copies full vocab (993 KiB) and host scans 248k floats. Add argmax/top-k kernel writing one int; copy 4 bytes. Spec verify keeps K ids | Removes ~1 MB/token PCIe + host scan + one wait | **C**, trivial and safe |
| Fuse MoE launches | 40 launches/layer (8 experts × gate/up/silu/down/scatter). Fuse (a) gate+up+silu per expert in one kernel sharing x loads, (b) down+weighted-scatter via global atomic fadd or row-reduction. Or one device-driven kernel using VRAM slot table | Launches/token 1,358 → ~150–250; gap time 126 ms → tens of ms | **C/E**, high value |
| Device-driven MoE | Router writes ids on device; slot pointer table in VRAM; kernel loops experts with no host route D2H. All-hit fast path with miss flag; spec batches already amortize sync | Removes 120 syncs/20 tokens (~65 ms traced) | **C/E**, medium complexity |
| Fused GDN layer | 6 kernels/layer ×30 = 180 launches/token. Fuse conv+norm+controls+recurrent+gated-norm into one block-per-head-group kernel; compute controls on the fly | Saves ~150 launches/token and global round-trips; cuts GDN device time 3.6 ms/20 tok | **C/E**, medium |
| Fused attention decode | Flash-decode with warps split over keys, `exp2f` + `rcpf` intrinsics, shared online softmax; remove redundant BF16 conversions | QSA attention 2.4 ms/20 tok now; grows with ctx | **C/E**, low risk |
| Fused HC + norms | Combine group_rmsnorm + hc_lo + read combine / post into 1–2 kernels per site; combine shared_gate with shared expert epilogue | ~80–160 launches/token saved; small kernels 0.2–0.7 ms each | **C/E** |
| HIP graphs | Tiny probe showed graphs slower than eager (2.45 vs 1.86 ms). Only revisit after launch count is <200/token | Low now | **M**, deprioritize |
| Multi-stream overlap | Kernel overlap probe 0.856× (none on WDDM); copy/compute overlap still untested with a dedicated probe | Do not assume; test H2D copy vs kernel overlap only | **M** for kernel/kernel |

### 4.3 Matmul and instruction-level

| Lever | Mechanism | Expected | Confidence / risk |
|---|---|---|---|
| Native packed weight ABI (“decode once”) | GGUF is an archive format; convert weights once into engine layout: scales/mins in separate aligned arrays, q nibbles pre-swizzled for int8/int4 dot, gate/up row pairs interleaved. Dense weights converted at startup; experts converted when admitted to host/VRAM cache | Removes GGML bit-extraction from every token; unlocks dot4/dot8/fdot2 and aligned 128-bit loads | **C/E**, very high; watch host-cache conversion cost |
| Dynamically quantized activation + integer dot | Quantize x per 32/64 block to int8 (with scale/zero-point); Q8_0 weights already int8: `v_dot4_i32_i8` gives 4 MACs/instr; Q4_K/Q5_K use per-subblock scale/min so dot = d_w*d_x*Σ(q_w*q_x) − m*Σ q_x. Validate logits vs FP32 oracle | Q4_K decode 87 GB/s → 250–350 GB/s; Q5_K 155 → ~300; prefill ALU 4× | **E**, accuracy must pass oracle gate (Q8_0 int8 path is standard and near-lossless; Q4_K/Q5_K needs validation) |
| `v_dot2_f32_f16` path | For formats/layers where int8 accuracy is questionable, decode weights to FP16 pairs and x to FP16; 2× FMA rate, FP32 accumulate. Keep FP32 where oracle fails | 2× ALU over FP32 for prefill; decode limited by bandwidth once >200 GB/s | **E**, accuracy gate |
| 64/128-token prefill tile | Current 8×32 tile rereads every weight row once per 32-token y-block (53-token prompt = 2 full dense passes). Use 8×64 (2 accum sets) or 8×128 with K-strip 64 and LDS staging | Halves dense prefill weight traffic at T≤64; more at T≤128 | **C/E**, LDS budget fits (64 tokens × 65 stride × 4B at K-strip 128 = 33 KiB) |
| `global_load_lds` + LDS double buffer | Async global→LDS copies without VGPR staging; overlap next weight/x tile fetch with current decode+dot; `ds_read_b128`/`ds_write_b128` via inline asm for 4-float LDS ops | Hide memory latency in prefill tile and fused MoE; raise achieved bandwidth toward 372 GB/s | **E**, requires scheduling probe with `s_waitcnt` |
| Register scheduling and occupancy | Inspect VGPR/SGPR/LDS/spill metadata per kernel (`llvm-readobj --notes`/objdump); tune `__launch_bounds__`, avoid local arrays; align grids to 20 WGPs / 40 CUs (20 blocks = 1 per WGP, 40 = 1 per CU). GDN 32 blocks currently leaves WGP slots uneven | Remove spills, fix wave quantization; low-risk | **C**, use compiler metadata |
| Warp intrinsics for decode | `v_perm_b32` / `alignbit` / `bfe` for nibble extraction; `ds_bpermute`/`ds_swizzle`/`v_permlane16` for cross-lane reductions/transposes; `readfirstlane` for scalar broadcast; `mbcnt` for ballot compaction; `ballot` for top-k masks | Fewer instructions in decode inner loops and routing | **C/E**, measure per kernel |
| Flash-attention intrinsics | `exp2f(x*log2e)` and `rcpf` for softmax normalization; vectorized BF16 pairs (`v_pk_fma_f16`/fdot2 if accuracy holds) | 1.5–2× attention at ctx 2K | **E**, oracle gate |

### 4.4 State, KV and cache hierarchy

| Lever | Mechanism | Expected | Confidence / risk |
|---|---|---|---|
| Transposed/coalesced GDN state | State is `[v_head][d][j]`; each warp-load currently strides 512 B between lane groups. Store as `[v_head][j_block][d_batch]` or `[v][i][d]` so 32 lanes load contiguous 128 B; use `float4`/`dmatrix` equivalently in registers | GDN recurrent is 60 MiB state read+write per token; better coalescing can cut 1–3 ms/token | **C/E**, high value and lossless |
| Half-precision state experiment | Store GDN/conv state in FP16/BF16 halves 60 MiB → 30 MiB per token; recurrent decay/update precision risk over 1K+ tokens | Approx 2× state bandwidth if accuracy passes long-generation check | **E**, risky; keep FP32 fallback |
| Infinity Cache / L2 residency hints | 96 MiB LLC; Qwen4 state 86 MiB at ctx 1024. Mark weight streams evict-first/non-temporal (`nt`/`slc` where valid) so KV/state stays cache-resident; keep KV pages contiguous | Free bandwidth on state reads; protect hot dense rows | **E**, needs cache-modifier microbench + end-to-end A/B |
| KV compression and paged pool | ROT4/nvfp4/FlagRot/TurboQuant styles, 4 KiB pages in shared LRU VRAM pool, prefill warming, async page reads (MFlashKV pattern); feed dot4/fdot2 attention directly from packed KV | 2–4× KV size/traffic reduction and long-context viability; unlocks QSA >2048 indexer | **E**, sequence-level accuracy gate |
| PLE/Engram table policy | Qwen4 PLE 13.4 GiB fits OS page cache; avoid pinning it all in pinned memory (competes with 20.5 GiB expert host cache). Batch/prefetch row reads for token+drafts; dequant once per row; keep 16-row staging batched | Removes per-token random-read stall and H2D sync | **E**, low risk |
| Expert profile seeding | Already implemented; profile JSON seeds plan/cache quotas. Next: evaluate longer-run hit rate (host_cache_hits currently 0 in short runs because VRAM residency serves repeats) and tune decay/heat admission | Better VRAM/host hit rates on chat/coder workloads | **E** |

### 4.5 Speculation, MTP and model coverage

| Lever | Mechanism | Expected | Confidence |
|---|---|---|---|
| Lookup-ngram spec (done) | Works on Qwen4 with state rollback; extend to other families and combine with MTP/DSpark | Measured 0.49 vs 0.68 s/20 tok cold; more with longer repeats | **M** |
| Qwen4 MTP block 40 | Embedded MTP layer in model; use new snapshot/rollback + verify path for self-speculation without prompt repetition | Drafts for non-repetitive chat/code; 1.5–2.5× decode | **C/E** |
| DeepSeek4 + Q2_K + DSpark | Implement Q2_K decoder, 43-layer HCA/CSA/hash routing/compressors, DSpark MTP GGUF | Enables unserved 53.5 GiB model | **C** blocker |
| DeepSeek41 long context | Indexer top-k + candidate mask already partly present; page/compress KV; Engram row prefetch | >271-token correctness + speed | **C** |
| Qwen4 QSA indexer | Implement sparse indexer for ctx >2048 | Unlocks long context; reduces attention over sparse top-k | **C** |

---

## 5. Out-of-the-box ideas worth prototyping first

1. **Decode-once native weight ABI + integer dot core.** The current kernels pay
   GGML bit-unpacking on every token and stall at 87–193 GB/s on K-quants. Convert
   dense weights once at startup and experts once when admitted to host/VRAM cache
   into a kernel-native layout (128-byte aligned blocks, separate scale/min arrays,
   gate/up interleaved). Pair Q8_0/Q4_K/Q5_K/Q6_K with per-32/64-block quantized
   int8 activations and `v_dot4_i32_i8` (22.7 TOPS measured); keep an FP32 or
   fdot2 fallback tier only where the oracle gate fails. This attacks both decode
   bandwidth starvation and prefill ALU.
2. **GPU-resident greedy token loop.** With device argmax writing the next token
   id into VRAM and embeddings reading that id, the host can enqueue many token
   steps ahead without any per-token D2H/sync. Positions become kernel arguments.
   The blocker is expert misses; solve it by (a) profile-hot experts resident in
   VRAM with a device slot table, and (b) probing read-only pinned host access or
   a miss flag + host repair path. Even without zero-copy host reads, all-hit
   bursts can run host-sync-free.
3. **Fused MoE per layer: 3 kernels instead of 40+.** Router/route on device;
   gate+up+SiLU fused sharing x; down+weighted reduction fused using
   `atomicAdd` f32 (supported) or row-owner reduction for T=1; shared expert
   appends to the same epilogue. For prefill, a work-stealing grouped-expert
   kernel removes thousands of tiny launches.
4. **Fused GDN layer + coalesced state layout.** One kernel per GDN layer handling
   conv, L2 norm, controls, recurrence and gated norm, with state transposed so
   each warp loads contiguous 128-byte lines. This removes ~150 launches/token and
   most of the 60 MiB/token state traffic inefficiency.
5. **64/128-token prefill tile + `global_load_lds` pipeline.** 64-token activation
   tile with two accumulator sets halves dense weight passes for ≤64-token prompts;
   async LDS DMA and b128 LDS reads hide latency. Combined with async IOCP expert
   prefetch, cold prefill gap time collapses.
6. **Cache hierarchy as a first-class scheduling input.** Keep KV/GDN state in the
   96 MiB Infinity Cache; stream weights with non-temporal/evict-first hints; batch
   PLE/Engram row reads for token+draft set; pack host-pinned experts and prefetch
   the next layers predicted by the profile while GPU computes.

---

## 6. Roadmap (objective, measurable gates)

| Stage | Work | Gate / measurement |
|---|---|---|
| S0 (done) | Fix multi-token workspace/HC stride; lookup spec + rollback; unit tests for GDN/PLE/attention/matmul | Baseline/spec token-identical; tests pass; trace baseline |
| S1 (quick wins) | Remove per-forward `stream.synchronize()`; device argmax + 4B D2H; cast/avoid per-layer vectors; fuse small HC/norm ops; transpose GDN state; coalesced loads | Decode gap ms; launches/token; trace before/after |
| S2 (MoE/MoE+prefill) | Fused gate+up+silu and down+weighted sum; atomic f32 or row reduction; 64-token prefill tile; overlapped IOCP read ring + prefetch PLE/Engram rows | Launches/token <300; cold prefill gaps <0.5 s; Qwen4 decode kernel busy and gaps |
| S3 (ALU/ABI) | Native weight ABI + int8 activation/dot4 (Q8_0/Q4_K/Q5_K/Q6_K), fdot2 fallback; oracle logits vs FP32 reference; bench_ggml real-data bandwidth | Q4_K/Q5_K/Q6_K GB/s ≥ 250; logits/perplexity within gate |
| S4 (state/cache) | Fused GDN layer; flash-decode attention with exp2/rcp; KV ROT4/pages/LLC hints; host read-only probe; PLE/Engram async prefetch | State traffic & ms; long-context correctness; trace |
| S5 (spec/models) | Qwen4 MTP block 40; DeepSeek4 + Q2_K + DSpark; DS41 long context/indexer; Qwen4 QSA >2048; all spec methods | Output identity vs greedy; tok/s per model; full trace |

Every stage keeps `--trace` instrumentation, oracle checks, and a before/after
trace table; no optimization is accepted on a single noisy number or without a
correctness check.

---

## 7. Session S6 results (grouped MoE, device-routed decode, decode256 ISA diet)

### 7.1 Implemented and verified

1. **Grouped MoE kernels** (`grouped_moe_gate_up_silu_f32`,
   `grouped_moe_down_f32`, `grouped_moe_reduce_f32` in `src/rdna2/ops/ggml_ops.hip`):
   one launch covers up to 16 active experts per batch (`blockIdx.y`), using a
   pinned/device metadata ring (`kMoeMetaBatch=16`, `kMoeMetaRing=64`) for
   weight pointers, counts and route offsets. Down writes per-route partials and
   a deterministic reduce sums routes in ascending grouped-slot order (no FP32
   atomics, no per-expert launches). Wired into Qwen4 (decode + verify/prefill),
   DeepSeek-V2, and Qwen3-MoE (new fused/grouped path in `qwen3moe_forward_chunk`).
   Grouped kernels support all formats of `fused_moe_supported`.
2. **Qwen4 T==1 host fast path**: sorted top-k routes, stack arrays, two small
   meta copies, overlap of down-weight acquisition with the gate kernel launch;
   removes per-layer `std::vector` heap allocations and route-array H2D copies.
   Correct outputs verified against greedy token IDs (including forced bad-draft
   rollback).
3. **DeepSeek-V2 full-VRAM residency + device-routed MoE**: `WeightCache`
   disables the redundant host tier when all experts fit the VRAM quota
   (`all_experts_fit_vram()`), and `init_deepseek2` preloads all 1,664 experts
   into VRAM at model load (`NINFER_RDNA2_NO_PRELOAD` disables). A per-layer
   device slot-pointer table feeds `moe_build_device_jobs_kernel` +
   grouped gate/up and down kernels, eliminating all per-layer route D2H/sync
   and host grouping for `T <= 8` (decode and speculative verify). Verified
   identical token IDs on greedy and lookup-spec runs, including forced bad
   drafts.
4. **Generic lookup-ngram speculative decode for DeepSeek-V2 and Qwen3-MoE**
   (stateless flat KV, no rollback needed beyond keeping `pos`; `logits_rows`
   dispatch allocates 8-row logits buffers). Verified copy-prompt output IDs are
   identical to greedy; DS2 copy prompt went from 95→140 tok/s decode in one
   measured run.
5. **Q4_K/Q5_K decode ISA diet** (`ggml_quant.cuh`): superblock scales/mins are
   loaded as three aligned dwords and decoded branchlessly via
   `detail::k_scale_min6`; Q4_K/Q5_K q bytes are loaded with one `uint16_t` per
   2 values instead of individual byte loads; d/dmin/fp16 load combined. All
   multi-token vs single-token format tests remain bitwise equal (`max_abs=0`).
   This raised DS2 warm decode to ~100 tok/s (greedy prompt, full-VRAM device
   route) and ~140 tok/s on the copy prompt with lookup spec.
6. **Prefetch correctness fixes**: prefetch plans now carry a generation id;
   superseded queued/in-flight tasks release host/ring reservations and are
   discarded; a full host quota falls through to the staging ring instead of
   stalling the plan; stop cancels queued work; host slots allocate exact
   per-layer slot bytes instead of `expert_stride`; host cache disabled when all
   experts fit VRAM (DS2 frees ~9.5 GiB pinned RAM). `route_event->synchronize`
   was tested and rejected (slower than the existing ready-spin loop).
7. **Q6_K int8 dot4 sign bug fixed** (sign-extend bit 5 after XOR 0x20); dot4 is
   kept **opt-in** (`NINFER_RDNA2_DOT4`) because the current scalar-scale
   per-block implementation measured slower than the optimized FP32 decode path
   on DS2/Qwen4 (163 µs vs 148 µs per grouped gate/up launch on DS2 decode);
   enabling it requires folding dot4 into a prepacked/native weight layout.
8. **DS41 source-only compressed caches + speculative rollback**: latent/key/key-scale
   caches and ratio-2 tail rings are now allocated only on `kv_source` layers
   (`kv_bytes=6.51 MB` at ctx=1024 instead of allocating on all 38 compressed
   layers; saves ~1.2 GiB at 128K), with reset paths guarded identically.
   Generic lookup-ngram spec decode is wired for `deepseek41` with 8-row logits
   allocation and partial-accept rollback: snapshots the ratio-2 source tail
   rings, records per-source `comp_kv/comp_score` verify rows, restores tails,
   replays accepted compressor rows + tail update, and trims Engram history.
   DS41 smoke still produces identical token IDs with the rollback code
   compiled; draft acceptance itself needs a repeating-prompt test to exercise.
   Also added `test_grouped_moe` (Q8_0/Q4_K gate_up, down, deterministic reduce
   vs fused/single-expert references: all `max_abs=0`), and speculative buffer
   minimum 8-row sizing for Qwen3-MoE/DeepSeek-V2/DS41 even with small chunks.
9. **Grouped MoE batch pinning + DeepSeek-V4.1 clamped grouped activation**:
   `WeightCache` now pins each acquired expert slot for the lifetime of a
   host-built batch (`pin_expert`/`unpin_expert`) and exposes
   `resident_batch_limit`; victim selection skips pinned slots, and grouped
   batches are capped to the simultaneous resident slots. This fixes a real
   corruption where acquiring more experts than the shared VRAM pool held evicted
   earlier pointers in the same batch before kernel launch (DS41 with its 512 MiB
   budget has only 4 expert slots, so 16-expert batches read overwritten slots and
   produced wrong tokens `223 19 223 19`). Qwen4's T==1 grouped fast path now
   requires the layer's resident limit >= top-k before using one packed batch.
   Added `grouped_moe_gate_up_clamped_f32` for DS41's BF16-rounded, clamped
   SwiGLU (routed experts are IQ1_M in the local artifact, not IQ2_XXS as the name
   suggests); DS41 forms use the grouped path (`ds41.moe_gate_up_clamped`).
   DS41 prompt-35 greedy and grouped outputs match (`671 8205 440 4496`).
   `test_grouped_moe` now covers Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ1_M with
   two-superblock shapes, including the clamped variant.
10. **Poolside Laguna-S-2.1 (`laguna`) support + DFlash note**: local
    `E:\Laguna-S-2.1-PS-IQ2_XXS.gguf` (48 layers, hidden 3072, 1:3 full/SWA GQA
    with 48/72 query heads, 8 KV heads, head dim 128, sigmoid router over 256
    experts top-10 with selection bias + scale 2.5, shared expert width 1024,
    layer 0 dense width 12288, IQ2_XXS experts, F16 signal path) now runs through
    `init_laguna`/`laguna_forward_chunk`. New ops: per-head softplus attention
    gate, sigmoid routing with bias selection, partial YaRN RoPE with magnitude
    scale, and ring-buffered sliding-window attention (`window=512`, full layers
    flat KV; SWA layers allocate a power-of-two ring >= window+chunk). Laguna
    tokenizer pre `laguna` added with its two-stage newline split and second
    BPE regex; `tokenizer.ggml.eot_token_id` is included in stop tokens. Measured
    RX 6700 XT with 9200 MiB VRAM cache + 16384 MiB host cache, ctx 2048, chunk 16,
    prompt "Hi" (44 tokens): prefill 4.67 s then 3.67 s warm (~12 tok/s), decode
    0.43 s then 0.41 s for 4 tokens (~9.7 tok/s), coherent output `Hello! How can`
    with identical token IDs at chunk 64 / ctx 1024 (`6352 70 1187 476`). These
    are cold-host-cache numbers from a 33.6 GB model on a 12 GB card; the local
    `laguna-s-2.1-DFlash-Q4_K_M.gguf` draft companion is inventoried but not yet
    wired. New op unit tests (`test_laguna_ops`) pass for router, gate, partial
    scaled RoPE and wrapped SWA ring attention.
11. **Laguna MoE Sherlock trace + host/VRAM traffic fixes**:
    trace of warm run2 (chunk64, ctx1024, VRAM 11200 MiB, host 28672 MiB)
    showed the decode cost was not "running the MoE densely" (top-10 of 256):
    ~31 ms/token device kernels (`matmul_decode_kernel` ~13.5 ms for the pinned
    F16 signal path, grouped IQ2_XXS MoE gate/up+down ~14.8 ms) plus ~38 ms
    host/stream gaps. Two concrete policy/code fixes:
    - Host-cache admission previously only admitted experts with heat >= 1.5,
      so one-shot prefill experts streamed through the 4-slot ring and were
      re-read on later generations even when the host tier fit every expert.
      `submit_prefetch_plan` and `load_expert_vram` now fill any free host slot
      (bounded ring only after the per-layer host quota is full). With a host
      tier covering all 12032 experts, run2 became all-host-hit (0 disk reads).
    - Grouped MoE metadata and route data now share one 32 KiB meta-ring slot
      uploaded once per batch; gate/up/down expert pointers are acquired before
      the gate kernel, so the down kernel is enqueued immediately after gate/up
      with no second host roundtrip/meta copy. Laguna also uses route_event ready
      spinning instead of `stream.synchronize()`, stack route scratch (removed
      per-layer heap vectors), skips unused grouped-id uploads on the grouped
      path, skips prefetch generation churn when all active experts are already
      VRAM/host resident, and only memsets `ffn_out` on the fallback path.
    Measured RX 6700 XT, prompt "Hi" (44 tokens), max_new_tokens 20, 2 runs in
    one process, host cache 28 GiB (fits all experts):
    before admission/meta fixes run2 was prefill ~14.6 tok/s, decode ~8.1 tok/s;
    after fixes run2 was prefill ~34.3 tok/s, decode ~19.5 tok/s (2.3-2.4x),
    outputs identical (`6352 70 1187 476 397 1195 453 6053 100`). Cold run1
    remains disk-bound (~6.4 tok/s prefill, reading ~15.6 GB of unique prompt
    experts; ~5.1 tok/s decode while the host tier fills). Remaining warm
    decode floor is H2D expert misses (~0.25-0.33 GB/token at ~28 GB/s) plus
    ~31 ms/token GPU compute; DFlash draft/verify is the next requirement to
    amortize the F16 signal path and lift decode toward the 50-140 tok/s class.
12. **Rejected experiment**: a row-major-`sx` + `sw` float4 LDS tile kernel
   (`matmul_tile_kernel` v2) reduced LDS instructions but regressed Qwen4 warm
   prefill (0.354 s vs 0.287 s) and DS2 warm prefill (0.125 vs 0.119 s), likely
   from bank/occupancy effects; reverted. Kept the original tile kernel.
13. **Trace arena audit (Laguna, RX 6700 XT; traces `laguna_trace4.jsonl` vs
   `laguna_trace9_req4.jsonl`, prompt "Hi" 44 tokens, 3 same-process runs,
   ctx1024, chunk64, VRAM11200 MiB, host28672 MiB).**
   - **Warm decode is 22.08 ms/token of host/stream gap + 30.89 ms/token of
     kernels** (run2 total 476.7 ms / 9 forwards). The 47 MoE layers account for
     the whole gap: a least-squares fit over per-layer gaps is
     `gap_us = 196 + 96 * copies`. The fixed 196 us/layer (~9.2 ms/token) is the
     route D2H (80 B) + event ready + host grouping/meta H2D (632 B) roundtrip;
     the 96 us/copy is the expert slot H2D DMA (~2.43 MB at ~25 GB/s). Run2
     copied 937 experts in decode (104/token = 2.2/layer) and 4061 in prefill
     (86/layer); run3 still copied 899 decode and 3899 prefill because the
     active prompt set (~150 experts/layer) exceeds the 66 VRAM slots/layer.
     That is the repetition reload: same prompt experts miss again every run
     and ~21% of active decode experts miss every token. Device kernels:
     `matmul_decode` 13.5 ms/token (pinned Q8_0 dense signal path), grouped
     IQ2_XXS gate/up 7.6 ms/token + down 7.2 ms/token, attention 0.96 ms/token,
     route 0.57 ms/token.
   - **Warm prefill (44 tokens) is 865 ms kernels + 431 ms gap**: grouped MoE
     336 ms gate/up + 299 ms down, `matmul_tile` 222 ms, expert copies 4061 x
     2.43 MB = 9.9 GB over PCIe. Cold run1 prefill adds 10.45 s gap reading
     5942 expert slots (~14.5 GB) from disk; the lazy host tier only allocated
     6382 of 12032 slots (15.5 GB of the 28 GiB capacity) across all 3 runs, so
     untouched experts are never loaded (no whole-model staging).
   - **ReBAR/zero-copy probe**: ReBAR / AMD Smart Access Memory IS enabled:
     AMD Software reports "SmartAccess Memory: Enabled" for the primary RX 6700
     XT and the driver key has `KMD_RebarControlMode=1`. Do not infer BAR state
     from `hipDeviceProp_t.isLargeBar` (returns 0 here) or Windows PnP / WMI
     (`pnputil /enum-devices /resources` and `Win32_DeviceMemoryAddress` report
     a stale 256 MiB window on Windows even with ReBAR active); GPU-Z Advanced
     -> PCIe Resizable BAR is the authoritative check. Measured memory paths
     with ReBAR/SAM active (`probe_rebar2`): pinned H2D DMA 27.4 GB/s, GPU
     kernel reading pinned host memory directly (host==device pointer via
     unified addressing) 27.1 GB/s, VRAM read 322.1 GB/s. Direct mapped host
     reads therefore match DMA bandwidth, while host writes to mapped GPU
     buffers are not visible to a CPU polling loop until the stream is flushed
     or synchronized (tested on WDDM: flag stays 0 before sync, visible after
     sync, even with `hipHostMallocCoherent`). Large BAR therefore does not
     replace DMA overlap or host-flag signaling in this runtime.
   - **Runtime size-reduction experiment (opt-in `-RQ 4` / `--requant 4` / `EngineOptions::requant_bits`, formerly `NINFER_RDNA2_REQUANT_DENSE_Q4=1`)**:
     pinning converts large Q8_0 dense tensors (attention Q/K/V/O, output head,
     shared experts, dense layer 0 FFN) to Q4_0 on the fly with the existing
     Q4_0 kernels; router and attn-gate stay Q8_0 so top-k is unchanged, and
     token embeddings stay host-row-read. Pinned VRAM dropped 3857 -> 2113 MiB
     (-1744 MiB), expert slots rose 3164 -> 3916 (+752, +23.8%), expert copies
     over 3 runs fell 16749 -> 14090 (-2659, -15.9%). Warm run2: prefill
     1296.3 -> 1204.7 ms (34.3 -> 36.3 tok/s in-run; trace9 wall 36.3/36.8),
     decode 476.7 -> 429.8 ms (19.5 -> 20.9/21.2 tok/s), identical output IDs
     and text on "Hi". `matmul_decode` fell 121.6 -> 105.1 ms/9 forwards,
     `matmul_tile` 221.9 -> 205.7 ms, gap 431 -> 356 ms (prefill) and
     198.7 -> 168.7 ms (decode). Trade-offs: Q4_0 is lossy (not default;
     broader prompt/perplexity validation required), startup performs a CPU
     requant+upload of the dense tensors (~seconds, outside run timers), and
     routing was intentionally left unquantized to preserve selection.
   - **Rejected experiments this cycle (all reverted)**: direct mapped-host
     pointers in grouped IQ2_XXS kernels removed the 10.3 ms copy gap but made
     the MoE kernel read host memory at ~11.8 GB/s effective (scattered 66-byte
     block loads): warm prefill 865 -> 1506 ms dev and decode 278 -> 506 ms dev,
     net slower (27.8/15.1 tok/s). Staging each IQ2_XXS row into warp-private
     LDS with coalesced 32-bit loads made VRAM path slower (decode dev
     278 -> 327 ms) and direct+staged still 16.3 tok/s; removed. Writing router
     ids/weights straight to mapped pinned host memory + `__threadfence_system`
     doubled route kernel time (0.55 -> 1.04 ms/token) and was within noise
     overall; removed. A lane=K, 32-token-accumulator Q8_0 tile kernel regressed
     `matmul_tile` 222 -> 326 ms (register/occupancy/LDS pressure); removed.

### 7.2 Measured examples (RX 6700 XT, gfx1031; same-process runs unless noted)

- Qwen4-35B-A3B Q4_K_M, prompt 53 tokens, lookup drafts=3, max 24 tokens,
  converged profile: warm prefill 0.234–0.247 s (215–227 tok/s), decode
  0.239–0.257 s for 20 tokens (78–84 tok/s), outputs identical
  (`760 3841 13477 …`). Cold first prefill 1.84–1.92 s (I/O bound); a fresh
  profile run shows 1.84 s cold, 0.66 s run2, 0.38 s run3 prefill and
  42.6/49.8/58.5 tok/s decode as the profile/VRAM cache warms.
- DeepSeek-Coder-V2-Lite Q4_K_M, 37-token copy prompt, lookup drafts=3:
  prefill 0.179 s (207 tok/s), decode 0.143 s for 20 tokens (140 tok/s), greedy
  and forced-bad-draft outputs identical (`429 3399 10176 …`). Greedy short
  prompt: 100.6 tok/s decode, 152–207 tok/s warm prefill.
- Qwen3-Coder-53B-A3B smoke (9-token prompt, cache 10 GiB + host 8 GiB):
  grouped MoE path runs and produces tokens; cold prefill remains disk-bound
  (~4.4 s, ~10.9 GB expert uploads), so broader use needs I/O pipelining.
- Laguna-S-2.1-PS-IQ2_XXS (33.65 GB), ctx1024, chunk64, VRAM cache 11200 MiB
  (pinned signal path 3857 MiB + 3164 expert slots), host cache 28672 MiB
  (lazy per-slot allocation; 6382/12032 slots touched over 3 runs), RX 6700 XT:
  run1 cold prefill 6.8 s (~6.4 tok/s), decode 1.76 s for 9 output tokens (hit
  stop); run2 warm prefill 1.28 s (~34.3 tok/s), decode 0.46 s (19.5 tok/s),
  identical IDs. With the lossy dense-Q4_0 requant experiment (`-RQ 4`):
  pinned 2113 MiB + 3916 slots, run2 warm prefill 1.20 s (~36.3 tok/s), decode
  0.424 s (~21.2 tok/s), same IDs/text; default remains lossless Q8_0.
  `test_laguna_ops` and format/grouped tests pass.

### 7.3 Missing capability map (not yet implemented)

The local E:\ / C:\models pool contains 50 GGUFs across more missing families
than the currently dispatchable GenericRuntime architectures (`qwen3moe`,
`deepseek2`, `deepseek41`, `qwen4exp`, `laguna`) plus the dense `qwen35` path.
Exact census and tensor layouts are in the session audit; the highest-value
remaining work is:
- Laguna DFlash draft (`E:\laguna-s-2.1-DFlash-Q4_K_M.gguf`): 6-layer decoder,
  block_size 16, target feature layers `[2,11,20,30,39,48]`, `fc.weight` and
  Q4_K/Q6_K draft tensors; needs block draft/verify wiring and target hidden
  captures.
- Qwen4 geometry generalization + QSA block indexer (>2048 ctx) + MTP block 40;
  Whittle-Next (Q5_1 decoder, separate HC/GDN names) and Qwen3.8 REAP-320
  (Q2_K/IQ3_XXS/Q5_1 decoders, IQ4_NL PLE table, hidden 2560 / 48 layers / 320
  experts / top-10).
- `qwen35moe` (Qwen3.5-35B, Tiel-Coder, Ornith-35B/122B, inline/standalone MTP);
  `deepseek4` + Q2_K + I32 hash routing + ratio 4/128 APE/indexer compressors +
  `deepseek4-dspark`; GLM-4.7-Flash `deepseek2` MLA q-LoRA/split-KV variant.
- Generic dense llama/qwen2/bitnet path (small local models), Gemma4, Inkling2
  looped family (+ DSpark/DFlash2 companions), K2-Horizon MoVA, tokenizer
  patterns (`glm4`, `llama-bpe`, `smollm`, `minicpm5`, `inkling2`, SentencePiece
  `llama`/`gemma4`), and missing quant codecs (Q2_K, Q3_K, Q5_1, IQ2_S,
  IQ3_XXS/S, IQ1_S, IQ4_XS, Q2_0, TQ1/TQ2, folded PQ2_0; AH Inkling custom types
  116/117 have no public decoder spec).
