# RX 6700 XT (gfx1031) benchmark, long-context status and model coverage

Measured 2026-12-21 on Windows 11 WDDM, AMD Radeon RX 6700 XT 12 GB
(gfx1031, 20 WGPs, 40 CUs, 96 MB Infinity Cache), Ryzen 5 5600X, 48 GB host RAM,
driver 32.0.21045.29003, HIP runtime/driver 71826491 (AMD clang 24.0.0git),
`HSA_OVERRIDE_GFX_VERSION=10.3.1`, build `infer-latest/build/rdna2-dev`
(`cmake --build build/rdna2-dev -j 8`).

**ReBAR / AMD Smart Access Memory is enabled** (AMD Software: "SmartAccess
Memory: Enabled", driver `KMD_RebarControlMode=1`). `hipDeviceProp_t.isLargeBar`
returns 0 and PnP/WMI reports a stale 256 MiB window on Windows even with ReBAR
active; GPU-Z Advanced -> PCIe Resizable BAR is authoritative. Measured memory
paths with ReBAR active: pinned H2D DMA **27.4 GB/s**, GPU kernel reading pinned
host memory directly **27.1 GB/s** (host==device pointer via unified
addressing), VRAM read **322.1 GB/s**.

All GPU jobs were run strictly sequentially.

Metric conventions:
- `prefill tok/s = prompt_tokens / prefill_seconds`.
- `decode steps tok/s = (output_tokens - 1) / decode_seconds`.
- `ninfer_rdna2_test_smoke.exe` prints `decode_tok_s = output_tokens /
  decode_seconds` ("tool" metric), which is 14.3% higher for 8 tokens and 3.2%
  higher for 32 tokens; both are given where it matters.

Shipped defaults after this cycle:
- BF16 contiguous KV (lossy/int8/rot KV remain opt-in via `NINFER_RDNA2_KV_*`).
- Automatic weight-cache budget now reserves context-dependent KV/indexer state
  before constructing `WeightCache`; at default `max_context` it is unchanged
  (~10,224 MiB). For `max_context >= 131072` with `prefill_chunk <= 128` it keeps
  1 GiB general reserve instead of 2 GiB (small chunk workspace) so nearly-full
  VRAM KV caches load automatically.
- Host expert-cache auto cap remains 30 GiB (available-RAM minus 8 GiB reserve,
  capped at 30 GiB); explicit `NINFER_RDNA2_HOST_CACHE_MIB` overrides, and 40000
  is capped by the model's expert payload (Qwen3.8: all 15,360 slots = 33,100 MiB;
  Qwen4-35B: all 10,240 slots = 19,540 MiB).
- Qwen4 embedded MTP drafting now defaults to **off** (`mtp_draft_tokens = 0`).
  MTP remains supported and opt-in via `NINFER_RDNA2_MTP_TOKENS=1..7`.
- Engine `max_context` cap raised from 262,144 to **1,048,576** (model-declared
  maximums: Qwen4/DeepSeek4/DeepSeek4.1/Inkling2=1M, K2=512K, Qwen3.8/GLM/
  Qwen3.5/Laguna/Qwen3-Coder=262K, DeepSeek-Coder-V2=163,840).
- DeepSeek-V4.1 Decoder SWA Bounded Replay (paper arXiv:2609.19969 Â§3.2.2) is
  implemented as **opt-in** `NINFER_RDNA2_DS41_REPLAY=1`; the default remains
  the full 40-layer pass because replay truncates the decoder local window at
  the boundary (approximate, model post-trained aware per the paper).
- Qwen35-MoE standalone MTP head (`qwen35moe-mtp.gguf`) now attaches as an
  **opt-in** drafter (`NINFER_RDNA2_MTP_TOKENS=1..7`, companion path from
  `NINFER_RDNA2_MTP_FILE` or auto-discovered next to a `qwen35moe` target).
  A target with its own embedded nextn block (`blk.<layers>.nextn.eh_proj` /
  `nextn.*`, e.g. Tiel-Coder-35B-A3B-MTP-APEX) loads that block automatically
  when no companion path is given; an explicit `MTP_FILE` still overrides.
  MTP conditions on the final-normed target hidden state. Default remains MTP
  off (`mtp_draft_tokens=0`).
- Inkling2 supports opt-in ROT 4/8-bit KV (`NINFER_RDNA2_KV_ROT_MODE=rot4` /
  `rot8` / `k4v8` / `k8v4`) on both full and sliding visits; BF16 remains the
  default. ROT4 lets Inkling2 load its declared 1,048,576 context (see 1.8).
- Inkling2 DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf` or `-BF16.gguf`,
  architecture `dflash`) attaches as an **opt-in** drafter via the same
  `NINFER_RDNA2_MTP_TOKENS=1..7`, auto-discovered next to the target or via
  `NINFER_RDNA2_MTP_FILE`. It is resident on the GPU (`ink_ds_vram_mib=525` at
  1K, `1557` at declared 262,144) and default remains off. At declared
  1,048,576 ROT4, its full-layer F16 draft KV (~4.1 GiB) is now host-backed in
  mapped pinned memory (`ink_ds_host_kv_mib=4097`) so DSpark fits
  (`ink_ds_vram_mib=532`, cache 1,505 MiB) and runs (1.10).
- Generic ROT KV adds opt-in 2-bit K/V (`NINFER_RDNA2_KV_ROT_MODE=rot2`): four
  symmetric levels per rotated 32-value block (BF16 scale). Qwen3-Coder-53B
  reaches its declared 262,144 context flat with ROT2 (`7.046 GB` KV, section
  1.9).
- Opt-in host-backed ROT KV (`NINFER_RDNA2_KV_HOST=1`,
  `NINFER_RDNA2_KV_HOST_SCRATCH_MIB` default 64) keeps `k2-horizon`/`qwen3moe`
  history in pageable host RAM and streams 4-aligned chunks through a device
  staging cache into streaming online-softmax kernels. It lets K2 reach its
  declared 524,288 context with ROT4 (29.0 GB host) or ROT2 (16.1 GB host) and
  Qwen3moe reach 262,144 with ROT4 (12.7 GB host); outputs match flat KV
  bit-for-bit. BF16/ROT-off remains the default (section 1.9).
- Inkling2 opt-in LooM publish-once KV sharing (`NINFER_RDNA2_INK_LOOM=1`,
  paper arXiv:2611.06835v1) is implemented and verified (section 1.13/10);
  it halves unique layer caches and skips later-pass K/V work, but is
  approximate/divergent on the existing per-visit-KV checkpoint, so default
  remains off.

## 1. Headline measurements

### 1.1 Dense Qwen3.5 gate

| Model / check | Result |
|---|---|
| `E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf` scores | `-6.73554707 -12.9865961` |
| `next_after_three` | `0` (unchanged) |

### 1.2 Qwen3.8-Flash-Next (qwen4exp, 48 layers, 320 experts top-10, 62.38 GB)

| Workload | Prompt tok | Output tok | Run | Prefill tok/s | Decode steps tok/s (tool) | Budget / notes |
|---|---:|---:|---|---:|---:|---|
| Short cat prompt, warm | 20 | 32 | run 2, col 1 | 51.6 | **29.3** (30.3) | default auto, `max_context=1024`, `chunk=1024` |
| Short cat prompt, warm | 20 | 8 | run 2 | 54.0-57.1 | **32.9-33.7** (37.2-38.5) | host cache 16/30/40 GiB tests below |
| 15,027-token prompt | 15027 | 1 (`4`) | run 1 | **185.2** | stop after `4` | `max_context=65536`, `chunk=512`, auto cache 8,581 MiB, `kv=1.83 GB` |
| 2,227-token prompt | 2227 | 1 (`4`) | run 1 | 62.7 | stop after `4` | `max_context=32768`, `chunk=64`, auto cache 9,429 MiB |
| 2,222-token prompt (earlier cycle) | 2222 | 4 | warm | 237-250 | â€” | `max_context=4096`, `chunk=1024` |
| 6,922-token prompt (earlier cycle) | 6922 | 4 | run 1 | 191.6 | â€” | `max_context=8192`, QSA sparse active past 2048 |
| **Full declared context load** | 24 | 1 (`4`) | run 1 | 4.0 | 4.4 (tool) | **`max_context=262144`**, `chunk=64`, BF16 KV `kv=6.96 GB`, auto cache 4,727 MiB |

Trace/device status from the earlier cycle (short context): device ~19.79
ms/decode step (dense ~11.5, routed MoE ~4.0, shared ~1.0, GDN/QSA/route ~2.2),
plus WDDM route-sync/readback idle (~8.8 ms/step after `qwen4.shared_gate`).
Short-context decode remains dominated by WDDM per-layer route-sync wake latency
and expert H2D misses; the new context scaling above adds no cost at short
context (auto budget unchanged at 10,224 MiB).

### 1.3 Qwen4-35B-A3B (qwen4exp, 40 layers + MTP block, 256 experts top-8, 49 GB)

| `mtp_draft_tokens` | Warm decode steps tok/s (tool) | Output ids | Accepted / verified |
|---:|---:|---|---|
| **0 (new default)** | **48.3** (49.8) | identical | â€” |
| 1 | 44.1 (45.5) | identical | 62 / 80 |
| 2 (old default) | 37.0 (38.2) | identical | 62 / 102 |
| 3 | 37.4 (38.6) | identical | 62 / 134 |
| 4 | 32.2 (33.2) | identical | 62 / 166 |

Prompt `Write a short story about a cat.` (31 chat tokens), 32 output tokens,
warm run 2, default auto cache/host. MTP drafting runs the full MTP layer plus
shared head and reads ~3x routed experts per verify batch on this card, so it is
a net loss; it remains available opt-in.

| Qwen4 work [host cache] | Warm steps tok/s (tool) | Host slots / capacity |
|---|---:|---|
| 16,000 MiB | 49.2 (50.8) | 8,354 / 15,999 MiB |
| 30,000 MiB | 50.2 (51.8) | 10,240 / 19,540 MiB (all experts) |
| 40,000 MiB | 49.9 (51.5) | 10,240 / 19,540 MiB (capped at payload) |

**Qwen4 full 1,048,576 context (host-backed paged KV, opt-in pool):**
`NINFER_RDNA2_MAX_CONTEXT=1048576 NINFER_RDNA2_CHUNK=64
NINFER_RDNA2_KV_POOL_MIB=64` (or 16) with the automatic cache budget:
- Loads at declared 1,048,576 context (`kv_paged_mode=evict`, `kv_pool_pages`
  4,096 for 16 MiB; 16,384 for 64 MiB; `kv=1.45 GB` indexer/tables/state,
  `workspace=0.13 GB`, auto cache 9,799-9,847 MiB) and answers `4`.
- A 2,238-token prompt with the 16 MiB pool forced **201,140 evictions,
  194,026 host loads, 44 MiB pinned host KV backing**; prefill 20.8 s
  (107.6 tok/s), output `**4**` (ids `332 19 332`) matching the flat-cache
  baseline on the identical prompt bit-for-bit. Sparse QSA reads only the
  selected 4-token blocks + each query's tail block; the eviction path fetches
  only those pages instead of the entire history.
- Automatic host cache reserves the full-context BF16 KV backing
  (~21.5 GB for Qwen4 at 1M) before sizing pinned experts (auto host capacity
  dropped from 30 GiB to ~12.5 GiB in this run). Explicit
  `NINFER_RDNA2_HOST_CACHE_MIB` overrides this guard, so do not combine a large
  explicit host cache with a full 1M host-backed BF16 KV context on a 48 GB host.

**Qwen4 full 1,048,576 context with host-backed paged ROT4 KV (opt-in, packed 4 KiB slots):**
`NINFER_RDNA2_KV_ROT_MODE=rot4 NINFER_RDNA2_KV_POOL_MIB=16` (or `KV_PAGED=1`
for lazy slabs without eviction):
- Each token slot packs K/V ROT data plus per-head block scales: 576 B/token at
  Qwen4 geometry, so `tpp=7` (4096/576) instead of BF16 `tpp=2`. The page pool,
  LRU eviction, table staging and async prefetch are shared; only the page
  store/decode kernels are ROT-aware. At declared 1,048,576 context with the
  16 MiB pool: exit 0, auto cache 9,876 MiB, `kv_bytes=1,420,045,200` (QSA
  state + tables; no flat KV), `kv_paged_rot=1`, answers `4` (id `19`).
- A 3,227-token prompt at 1,048,576 with the 16 MiB pool: exit 0, **19,167
  evictions, 18,643 host loads, 18.0 MiB pinned host KV backing**, prefill
  22.68 s (142.3 tok/s), decode 0.1197 s (33.4 tok/s) in a single sequential
  run; output ids `2064 5686 1040 488` (`It looks like you`) identical to the
  flat ROT4 baseline on the same prompt (prefill 35.06 s / 92.05 tok/s, decode
  0.1734 s, auto cache 4,149 MiB, `kv_bytes=7,447,859,200`). These are single
  runs, not a controlled speed comparison.
- Automatic host-cache reservation now charges the packed ROT page backing
  (~6.14 GB worst case at 1M, vs 21.5 GB for BF16) and leaves the 19,540 MiB
  expert payload active on this host. Explicit
  `NINFER_RDNA2_HOST_CACHE_MIB=16000/30000/40000` with `KV_POOL_MIB=16` all
  load/run 1M and answer `4` (reported budgets 15,998 / 19,540 / 19,540 MiB;
  30/40 GiB cap at the 19,540 MiB payload).
- Non-evict slab paged ROT4 (`KV_PAGED=1`, 4,096 context, 557-token prompt):
  exit 0, ids `2 17775 314 279` (`# Analysis of the`) matching flat ROT4,
  `kv_segments_used=50`, `kv_pool_bytes=3,276,800`, auto cache 10,201 MiB.

**Qwen4 same 1,048,576 context with ROT4 sparse-QSA KV (opt-in, flat VRAM, no host paging):**
`NINFER_RDNA2_KV_ROT_MODE=rot4`, `max_context=1048576`, `chunk=64`: automatic
cache 4,149 MiB, `kv_bytes=7,447,859,200` (5.625 GiB ROT4 K/V + 1.45 GB QSA
state), answers `4` with no paged pool. Flat INT8 and ROT 8-bit/hybrid modes are
also accepted on sparse QSA. At 4,096 context, a 557-token prompt (pruning active
on its last chunk) ran ROT4 prefill 11.17 s with ids `2 17775 314 279`
(`# Analysis of the`) and INT8 prefill 6.60 s with ids `2 36189 19752 279`
(`# Analyzing the`), the latter identical to the BF16 baseline; ROT4 differs only
by 4-bit approximation. These were single sequential runs (ROT4 first); wall
time is not a controlled speed comparison.

**Qwen4 1,048,576 flat sparse-QSA across the remaining quantized codecs (opt-in):**
Every other flat `KV_ROT_MODE` loads/answers `4` at the declared 1,048,576
context (35-token prompt, one sequential run each, exit 0, no host KV backing):

| Mode | `kv_bytes` | Automatic cache | Output |
|---|---:|---:|---|
| `rot2` | 4,763,504,640 | 6,706 MiB | ids `332 19` |
| `nvfp4` | 7,447,859,200 | 4,149 MiB | id `19` (`4`) |
| `flagrot` | 7,447,859,200 | 4,149 MiB | id `19` (`4`) |
| `flagrot-qw` | 7,447,859,200 | 4,149 MiB | id `19` (`4`) |
| `qjl` | 8,202,833,920 | 3,430 MiB | id `19` (`4`) |
| `saw` | 7,112,314,880 | 4,469 MiB | ids `332 19` |
| `kvlinc` | 4,430,581,760 | 7,026 MiB | id `19` (`4`) |
| `kvlinc-qjl` | 5,185,556,480 | 6,307 MiB | id `19` (`4`) |

At 4,096 context on the 557-token prompt (sparse pruning active on its last
chunk), all eight modes exit 0 (prefill 7.04-7.32 s, decode 0.11-0.19 s in
sequential single runs): `rot2`/`flagrot`/`saw`/`kvlinc-qjl` ids
`2 17775 314 279` (`# Analysis of the`), `flagrot-qw` `2 36189 19752 279`
(`# Analyzing the`, equal to the BF16 baseline ids), `nvfp4` `2 561 69128 13570`
(`# The Coastal Town`), `qjl` `2 561 3212 294` (`# The Repet`), and `kvlinc`
`2 357 65209 69128` (`# A Quiet Coastal`). These timings are not controlled
speed comparisons; accuracy differs by codec as expected.

### 1.4 Other models at/near declared maximum context

All loads below use the automatic cache budget unless noted. "Answer" means a
greedy chat smoke generation on that configured maximum.

| Model | Declared ctx | Tested max ctx | KV mode / chunk | Auto cache | `kv_bytes` | Result |
|---|---:|---:|---|---:|---:|---|
| Qwen3.8-Flash-Next (62 GB) | 262,144 | **262,144** | BF16 flat, 64 | 4,727 MiB | 6.963 GB | answers `4` |
| Qwen4-35B-A3B (49 GB) | 1,048,576 | **1,048,576** | BFloat16 paged evict, pool 64 MiB, 64 | 9,799 MiB | 1.450 GB | answers `4`; 2,238-tok prompt matches flat ids |
| Qwen4-35B-A3B (49 GB) | 1,048,576 | **1,048,576** | **ROT4 flat opt-in**, 64 | 4,149 MiB | 7.448 GB (5.625 GiB KV + 1.408 GB state) | answers `4`; no host KV backing |
| Qwen3.5-35B-A3B (18 GB) | 262,144 | **262,144** | BF16 flat, 64 | 5,124 MiB | 5.435 GB | answers `4` |
| Ornith-1.5-122B (40 GB) | 262,144 | **262,144** | **ROT4 opt-in**, 64 | 9,526 MiB | 1.968 GB | answers `4`; 1K coherent `# The Cat Who` |
| Ornith-1.5-122B (40 GB) | 262,144 | **262,144** | **ROT4 + embedded MTP k=1**, 64 | 6,635 MiB | 1.968 GB | answers `4`; `q35m_mtp_vram_mib=2890` |
| Ornith-1.5-122B (40 GB) | 262,144 | **262,144** | **ROT4 + DFlash2 Q4_K_M opt-in**, 64 | 8,734 MiB | 1.968 GB | loads/runs (`q35m_df2_vram_mib=791`); DFlash2 slower than off at 1K (§1.11) |
| Laguna-S-2.1 (31 GB) | 262,144 | **262,144** | **ROT4 opt-in**, 64 | 6,781 MiB | 3.666 GB | answers `4` |
| Qwen3-Coder-53B (30 GB) | 262,144 | 196,608 | **ROT4 opt-in**, 64 | 1,199 MiB | 9.513 GB | answers `4`; all 10,752 experts in 29 GiB host cache |
| Qwen3-Coder-53B (30 GB) | 262,144 | **262,144** | **ROT2 opt-in**, 64 | 4,554 MiB | 7.046 GB | flat; `**The neighbor's` (first 4 ids match 1K ROT2) |
| Qwen3-Coder-53B (30 GB) | 262,144 | **262,144** | **ROT4 + KV_HOST opt-in**, 64 | 11,248 MiB | 0.064 GB VRAM stage + 12.684 GB host | ids identical to 1K ROT4 (`**The midnight visitor**`); host cache 18,621 MiB |
| K2-Horizon-36B (21 GB) | 524,288 | 131,072 | **ROT4 opt-in**, 64 | 3,366 MiB | 7.248 GB | flat; answers `4` |
| K2-Horizon-36B (21 GB) | 524,288 | **524,288** | **ROT4 + KV_HOST opt-in**, 64 | 11,248 MiB | 0.064 GB VRAM stage + 28.991 GB host | ids identical to 1K ROT4 (`The rain fell in silver sheets, turning`); host cache 3,070 MiB |
| K2-Horizon-36B (21 GB) | 524,288 | **524,288** | **ROT2 + KV_HOST opt-in**, 64 | 11,248 MiB | 0.064 GB VRAM stage + 16.106 GB host | ids identical to 1K ROT2 (`The user wants me to write a short`); host cache 15,255 MiB |
| K2-Horizon-36B | 524,288 | 32,768 | BF16 flat, 64 | 4,272 MiB | 6.442 GB | answers `4` |
| Inkling-2-Mini (8.5 GB) | 1,048,576 | 262,144 | BF16 flat, 64 | 3,078 MiB | 8.809 GB | coherent text (`The user asks "What is`) |
| Inkling-2-Mini (8.5 GB) | 1,048,576 | **1,048,576** | **ROT4 opt-in**, 64 | 2,038 MiB | 9.754 GB | coherent (`The user`), ids match 1K run |
| Inkling-2-Mini (8.5 GB) | 1,048,576 | 262,144 | **ROT4 + DSpark k=2 opt-in**, 64 | 7,392 MiB | 2.507 GB | 16 ids match off; decode 0.854 s vs 1.014 s; `ink_ds_vram_mib=1557` |
| Inkling-2-Mini (8.5 GB) | 1,048,576 | **1,048,576** | **ROT4 + DSpark k=1 opt-in**, 64 | 1,505 MiB | 9.754 GB | 16 ids match off; decode 1.522 s vs 1.628 s; `ink_ds_vram_mib=532`, host KV 4097 MiB |
| Inkling-2-Mini (8.5 GB) | 1,048,576 | 1,024 | **LooM opt-in** (`INK_LOOM=1`), BF16, 64 | 2,038 MiB -> lower KV, more cache | 141,557,760 B (vs 242,221,056) | 16.68 vs 15.49 tok/s decode; output coherent but diverges from per-visit-KV checkpoint (approximate) |
| Inkling-2-Mini (8.5 GB) | 1,048,576 | **262,144** | **LooM opt-in**, BF16, 64 | 7,163 MiB | 4.425 GB (vs 8.809 GB) | 21.01 vs 17.99 tok/s decode; ids/text match default |
| Inkling-2-Mini (8.5 GB) | 1,048,576 | **1,048,576** | **LooM opt-in**, ROT4, 64 | 6,643 MiB | 4.898 GB (vs 9.754 GB) | 19.64 vs 14.88 tok/s decode; ids/text match default |
| DeepSeek-V4.1-Flash (130 GB, 6 shards) | 1,048,576 | **1,048,576** | compressed latent/indexer, 64 | 9,078 MiB | 0.939 GB + 256 MiB scores | answers `4` |
| DeepSeek-V4-Flash (53.5 GB) | 1,048,576 | **1,048,576** | compressed latent/indexer, 64 | 8,056 MiB | 2.025 GB + 256 MiB scores | answers `4` |
| DeepSeek-V4-Flash-K160-REAP (57.5 GB) | 1,048,576 | **1,048,576** | compressed latent/indexer, 64 | 7,773 MiB | 2.025 GB | answers `4`; **+ MTP companion k=1 opt-in** loads/runs (`ds4_mtp_vram_mib=1306`) |
| GLM-4.7-Flash (16.9 GB) | 202,752 | **202,752** | BF16 MLA latent, 64 | 831 MiB | 10.978 GB | answers `4` (after split-MLA resident fix) |
| DeepSeek-Coder-V2-Lite (9.7 GB) | 163,840 | **163,840** | BF16 MLA latent, 64 | 6,418 MiB | 5.096 GB | coherent (`The answer`) |

Physical limits on a 12 GB card with lossless BF16 are evident from the KV sizes
above; opt-in ROT2 and host-backed ROT (section 1.9) close the remaining
declared-context gaps:
- Qwen3moe 53B needs 48,384 B/token in BF16 (12.7 GB at 262K; flat ROT4 ~55 KB/token
  at 262K = 12.68 GB KV, auto cap ~220K). Flat ROT2 halves that to 26,880 B/token
  (7.046 GB at 262,144, loads flat with 4,554 MiB auto cache), or ROT4 + KV_HOST
  puts the 12.68 GB KV in host RAM with 11,248 MiB VRAM cache and 18,621 MiB host
  expert cache.
- K2 is 196,608 B/token BF16 (103 GB at 524K), 55,296 B/token ROT4 (29.0 GB at
  524K) and 30,720 B/token ROT2 (16.1 GB at 524K): flat ROT4/ROT2 fit at most
  ~192-230K, while ROT4/ROT2 + KV_HOST loads the declared 524,288 context with a
  64 MiB device staging cache and 28.991 GB / 16.106 GB host KV reservation.
- Inkling2 has 8 full-attention visits (32 KiB/token) + 40 sliding visits
  (ring 1088); BF16 at 1M would need 32 GiB VRAM. 262K fits; automatic budget
  allows up to ~333K with a minimal cache. ROT4 reduces full-visit KV to 9 KiB
  per token and loads the declared 1,048,576 context (section 1.8).
- GLM full 202,752 uses 10.98 GB KV; the adaptive 1 GiB reserve lets automatic
  cache fit with 831 MiB remaining.
- Qwen3.8 at full 262K uses 6.48 GiB KV; automatic cache shrinks to ~4.7 GiB,
  keeping the 3.1 GiB dense pin set and ~800 expert slots.

### 1.5 Host expert-cache budget comparison (Qwen3.8 cat prompt, 8 tokens)

Same process, `max_context=1024`, `chunk=256`, `RUNS=2`:

| `NINFER_RDNA2_HOST_CACHE_MIB` | Run 1 cold steps tok/s (tool) | Run 2 warm steps tok/s (tool) | Host slots / budget |
|---:|---:|---:|---|
| 16000 | 4.05 (4.63) | **30.37** (34.70) | 7,793 / 15,998 MiB |
| 30000 | 7.77 (8.88) | **34.83** (39.80) | 14,069 / 29,998 MiB |
| 40000 | 8.70 (9.94) | **35.00** (39.99) | 15,360 / 33,100 MiB (capped to all experts) |

Cold prefill/decode benefit clearly from 16 -> 30 GiB; warm differences are
within run noise (~Â±4%). Re-run on 2026-12-21: all three budgets emitted identical 8 ids (`33 1820 5923 557
524 15756 264 7993`). Qwen4 32-token re-run: 16 GiB holds 8,374 host slots /
15,999 MiB (warm 50.56 steps -> 52.20 tool tok/s, cold 9.57 -> 9.87), 30 GiB
holds all 10,240 slots / 19,540 MiB (warm 51.53 -> 53.21 tool tok/s, cold
19.34 -> 19.97), and 40 GiB caps at the same 19,540 MiB / 10,240 slots (warm
51.23 -> 52.90, cold 20.45 -> 21.11); all 32 output ids identical across
budgets (`2 561 12735 40132 271 44 ... 280`). Earlier controlled consecutive A/B
measured Qwen3.8 25.1 -> 26.0 tool tok/s for 18 -> 30 GiB.

### 1.6 DeepSeek-V4.1-Flash Decoder SWA Bounded Replay (opt-in, paper 2609.19969)

DeepSeek-V4.1 layers 0..19 are encoder (compressed ratio-2 attention at 2, 8,
14 plus 18 compressed layers); layers 20..39 are decoder layers that all share
layer 20's global compressed KV/index (`ratio=1`, `kv_source_layers=[2,8,14,20]`)
and add a 128-token SWA branch. `NINFER_RDNA2_DS41_REPLAY=1` runs only layers
0..19 across all prompt chunks, precomputes layer 20's global KV/index for the
whole prompt at the encoder boundary, captures the last 128 boundary rows
(4-stream `h` + FFN pre-mix) in a ring, then replays only the last
`min(P, 128)` prompt tokens through layers 20..39 with SWA truncated at the
replay start (`win_start`) and layer-20 global KV written once; decode then runs
all 40 layers normally. Prompt <= 128 tokens is exact (win_start=0, no skip).

| Prompt | Mode | Prompt tok | Prefill s (tok/s) | Output ids / text | Weight uploads |
|---|---|---:|---:|---|---:|
| `ds41_prompt_100.txt` | off | 91 | 19.12 (4.76) | `671 26170 295 270 12426 24652 6949 881` = `The engineers in the quiet coastal town were` | - |
| `ds41_prompt_100.txt` | on | 91 | 18.73 (4.86) | identical ids/text | - |
| `ds41_prompt_300.txt` | off (run 1) | 352 | 34.80 (10.11) | `671 14108 13308 26170 295 260 12426 24652` = `The passage describes engineers in a quiet coastal` | 205.97 GB |
| `ds41_prompt_300.txt` | **on** | 352 | **25.24 (13.94)** | identical ids/text | 147.60 GB |
| `ds41_prompt_300.txt` | off (run 2) | 352 | 34.73 (10.14) | identical ids/text | 205.97 GB |
| `ds41_needle.txt` | off | 3,294 | 278.60 (11.82) | `120235 2518 39129 15 30377` = `MERIDIAN-742` | 363,767 copies |
| `ds41_needle.txt` | **on** | 3,294 | **126.71 (26.00)** | identical ids/text (`MERIDIAN-742`) | 202,782 copies |

Settings: `max_context=512/4096`, `chunk=64`, `NINFER_RDNA2_CACHE_MIB=2048`,
48 GB host with 30 GiB host expert cache; output 8 or 12 tokens greedy. The
3,294-token prompt is 2.20x faster (same answer for a fact placed at the very
beginning, retrieved through layer 20's full global KV). Weight-upload bytes
drop ~28% at 352 tokens and ~44% at 3,294 tokens because decoder layer weights
are streamed for the encoder chunks of all layers only in full mode; with
replay they stream only for the 2 replay chunks. Decode wall time in the
replay runs was 7.94 s vs 6.82/6.75 s (352-token) and 5.57 s vs 4.55 s
(3,294-token) for the same tokens: the replay prefill touched fewer decoder
expert layers, so the host/VRAM expert cache was less warmed at decode (an
unfavorable side effect visible on these short 5-8 token decodes). Bounded
replay stays opt-in for that plus the approximate SWA truncation; the default
full pass is unchanged and verified by the gates below.

### 1.7 Qwen35-MoE MTP head (opt-in): companion and embedded nextn block

`E:\qwen35moe-mtp.gguf` (0.53 GB, Qwen3.6-35B-A3B MTP head: `mtp.norm_emb`/
`norm_hid`/`fc_emb`/`fc_hid`, layer 40 gated attention + 256-expert IQ4_NL MoE
with shared expert, `mtp.output_norm`) loads resident for `qwen35moe` targets.
`NINFER_RDNA2_MTP_TOKENS=1..7` enables drafting; `NINFER_RDNA2_MTP_FILE` sets
the path explicitly, otherwise `qwen35moe-mtp.gguf` next to the target is
auto-discovered **unless** the target carries its own embedded nextn block.
`Tiel-Coder-35B-A3B-MTP-APEX` (41 blocks, `nextn_predict_layers=1`, 20 tensors
in `blk.40`: `attn_*`, `ffn_*`, `nextn.enorm`/`hnorm`/`shared_head_norm`/
`eh_proj`, ~0.9 GB) now loads that embedded block automatically: the four
`nextn.*` tensors map to the standalone `mtp.norm_emb`/`norm_hid`/
`output_norm` roles, `nextn.eh_proj` runs as one `2H -> H` projection on
`concat([enorm, hnorm])`, and its BF16 `ffn_gate_inp_shexp` vector is converted
to F32 at load. No external companion file is needed; an explicit
`NINFER_RDNA2_MTP_FILE` still selects the companion (`q35m_mtp_embedded=0`).
The MTP stem now conditions on the target's **final-normed** hidden state and
recursive drafts feed the previous draft's final-normed MTP output (matching
the reference Qwen3.5 MTP math), instead of raw residual hidden states.

| Target / prompt | Mode | Output tokens | Decode s (tool tok/s) | Accepted / verified | Output |
|---|---|---:|---:|---|---|
| Qwen3.5-35B-A3B cat prompt (20 tok) | off | 32 | 2.659 (12.04) | - | ids identical baseline |
| Qwen3.5, `MTP_TOKENS=1` | on | 32 | **1.372 (23.32)** | 31 / 32 | identical 32 ids |
| Qwen3.5, `MTP_TOKENS=2` | on | 32 | 1.707 (18.74) | 30 / 44 | identical 32 ids |
| Qwen3.5, `MTP_TOKENS=3` | on | 32 | 1.706 (18.76) | 31 / 52 | identical 32 ids |
| Qwen3.5, `MTP_TOKENS=4` | on | 32 | 1.838 (17.41) | 31 / 65 | identical 32 ids |
| Qwen3.5 cat prompt | off | 128 | 7.345 (17.43) | - | ids identical baseline |
| Qwen3.5, `MTP_TOKENS=1` | on | 128 | 4.470 (28.64) | 127 / 142 | identical 128 ids |
| Qwen3.5, `MTP_TOKENS=2` | on | 128 | **4.238 (30.21)** | 127 / 168 | identical 128 ids |
| Qwen3.5, `MTP_TOKENS=3` | on | 128 | 4.508 (28.39) | 127 / 211 | identical 128 ids |
| Qwen3.5 @ `max_context=262144`, `MTP_TOKENS=1` | on | 1 (`4`) | 0.233 (4.29) | 0 / 2 (stop before update) | answers `4`; prefill 1.65 s |
| Qwen3.5 recheck after final-normed stem (warm) | off / k=1 | 32 | 1.754 / 1.363 (18.25 / 23.47) | off / 31 / 32 | identical 32 ids |
| Ornith-1.5-35B (`Unsloth-...Q4_K_XL`) cat prompt | off / on k=1 | 8 | 0.453 / 0.816 | off / 7 / 8 | identical ids |
| Tiel-Coder-35B-MTP-APEX (198-tok chat prompt) | off | 32 | 1.354 (23.64) | - | baseline |
| Tiel, **embedded block** k=1 | on | 32 | 1.324 (24.17) | 31 / 44 (9/22 drafts) | identical 32 ids |
| Tiel, embedded block k=2 | on | 32 | 1.428 (22.41) | 31 / 57 | identical 32 ids |
| Tiel, embedded block k=3 | on | 32 | 1.660 (19.28) | 31 / 75 | identical 32 ids |
| Tiel embedded @ `max_context=262144`, k=1 | on | 1 (`4`) | 0.213 | - (stopped on `4`) | answers `4`; cache 4,681 MiB, `q35m_mtp_vram_mib=1466`, `kv_bytes=5,434,572,800`, prefill 6.11 s |
| Tiel explicit `MTP_FILE=E:\qwen35moe-mtp.gguf`, k=1 | companion (embedded=0) | 8 | 0.762 | - | identical 8 ids to off |
| Ornith-1.5-122B (48 layers, 40 GB) cat prompt | off | 16 | 3.009 (5.32) | - | baseline ids `2 561 16847 10166 ...` |
| Ornith-1.5-122B, **embedded block** k=1 | on | 16 | **2.643 (6.05)** | 14 / 24 | identical 16 ids |
| Ornith-1.5-122B, embedded block k=2 | on | 16 | 2.818 (5.68) | 14 / 29 | identical 16 ids |
| Ornith-1.5-122B, embedded block k=3 | on | 16 | 3.152 (5.08) | 14 / 37 | identical 16 ids |
| Ornith-1.5-122B @ `max_context=262144`, ROT4, embedded k=1 | on | 1 (`4`) | 0.390 | - (stopped on `4`) | answers `4`; cache 6,635 MiB, `q35m_mtp_vram_mib=2890`, `kv_bytes=1,968,242,688` |

Settings: `max_context=1024` (except full-context rows), `chunk=64`, `RUNS=1`,
48 GB host with automatic VRAM/host budgets; model 19.7 GB (all 10,240 expert
slots fit host budget 17,208 MiB). `tool tok/s = output_tokens / decode_seconds`
(smoke convention). At 128 tokens, k=2 is best (4.238 s vs 7.345 s off, 1.73x),
with k=1 close at 4.470 s; at 32 tokens k=1 is best (1.372 s vs 2.659 s off,
1.94x). Every k sweep produced bit-identical 128 output ids to MTP off.
Full 262,144 context with MTP k=1 loads with automatic cache 5,031 MiB and
`q35m_mtp_vram_mib=1116` (about 604 MiB head/state/scratch + 2048 B/token MTP
KV = 512 MiB at 262K), `kv_bytes=5,434,572,800`, and answers `4`.
`KV_ROT_MODE=rot4` also works with the MTP cache in the matching ROT layout
(8-token baseline and k=1 ids match). Rechecks after the final-normed stem fix
kept identical output ids and the same accepted/verified counts (31/32 at k=1
on Qwen3.5, 31/44 on Tiel embedded k=1).

Unfavorable/scope notes: the Ornith, Tiel, and recheck rows are single
sequential runs, not controlled A/B; host-page-cache/GPU-state variance moved
32-token decode times by up to ~1.3 s between runs of the same binary (e.g.,
Qwen3.5 k=1 measured 2.68 s cold-ish, 1.36 s warm; Tiel embedded k=1 1.31 vs
2.04 s), so only within-run comparisons are meaningful. Tiel's own embedded
Q8_0 MTP block now loads automatically, but its draft acceptance is modest
(9 accepted drafts out of 22 at k=1, 12 of 38 at k=2), matching the companion
Qwen3.6 head's counters (22/44/31); at k=1 it is only ~2% faster than MTP off
on the 32-token run (1.324 vs 1.354 s), and k=2/3 are slower (1.428/1.660 s)
because the Q8_0 MTP MoE draft step is relatively expensive. Tiel 262,144 with
the embedded head reserves 1,466 MiB (`q35m_mtp_vram_mib`). Ornith's
0.816 s vs 0.453 s is the same warm-order noise pattern, not a speed claim;
attachment and exact ids are the verified claims. Default remains MTP off.

### 1.8 Inkling2 full 1,048,576 context via ROT KV (opt-in)

Inkling2's custom relative-attention visits previously stored FP16 K/V only and
silently ignored `KV_ROT_MODE`. Added rotated 4/8-bit KV finalize/attention
kernels (`inkling2_ops.hip`: `kv_finalize_rot`, `attention_rot_f32`) using the
same `kv_store_rot` data/scale layout (head_dim 128, R=4; Q rotated, V output
inverse-rotated once, relative-bias table and sinks preserved), plus
floating-point estimator support for ROT visits.

| Inkling2 (`E:\Inkling-2-Mini-UD-Q2_K_XL.gguf`, cat prompt 23 tok) | Context | KV mode | Cache / `kv_bytes` | Output / notes |
|---|---:|---|---:|---|
| Rot kernel unit test (`test_inkling2_rot_kv`) | - | F16 vs k4v4/k4v8/k8v4/k8v8 | - | full max_abs 0.1204/0.01329/0.1216/0.005386 (mag 1.056); sliding ring wrap 0.06947/0.01159/0.07169/0.004411 (mag 0.79), all PASS |
| runtime baseline | 1,024 | BF16 | cache 10,224 MiB / 242,221,056 B | ids `200001 200008 371 150409 159306 149878 150921 152627` = `The user wants a short story` |
| runtime `KV_ROT_MODE=rot4` | 1,024 | ROT4 | cache 10,224 MiB / 97,517,568 B | identical 8 ids/text (`The user wants a short story`) |
| runtime `KV_ROT_MODE=rot8` | 1,024 | ROT8 | cache 10,224 MiB / 154,140,672 B | identical 8 ids/text (`The user wants a short story`) |
| **runtime `rot4`, declared max context** | **1,048,576** | ROT4 | **cache 2,038 MiB / 9,754,705,920 B** | prefill 1.30 s, decode 0.23 s; ids `200001 200008 371 150409` = `The user`; matches the 1K run's first 4 ids |

ROT4 is opt-in and lossy relative to the BF16 default (kernel max_abs above;
the tested short greedy outputs happened to match, not a general guarantee).
ROT8 at 1M would need ~16 GB KV and does not fit 12 GB; BF16 remains default.

### 1.9 2-bit ROT KV and host-backed ROT KV (Qwen3moe 262K, K2 524K)

**2-bit ROT codec.** `rot_store_head`/`rot_load_value` in `ggml_ops.hip` now
implement `Bits == 2`: after the normalized FWHT, each 32-value block is
quantized to four symmetric levels (codes 0..3, reconstruction
`(code - 1.5) * scale` with `scale = amax * 2/3`, BF16 per block). Dispatch,
`kv_rot_bytes` and both `NINFER_RDNA2_KV_ROT_MODE` parsers (`engine.cpp`,
`gguf_runtime.cpp`) accept `rot2`/`2`. Lossy and opt-in; BF16 remains default.

**Host-backed ROT KV.** `NINFER_RDNA2_KV_HOST=1` (with
`NINFER_RDNA2_KV_HOST_SCRATCH_MIB`, default 64) enables `RotHostKv` for
`k2-horizon` and `qwen3moe` with a simple ROT mode (2/4/8-bit K/V):

- Full-capacity per-layer history lives in one pageable host allocation in the
  same data-then-scales layout as the flat ROT cache; pages are committed only
  as tokens are written (address space is reserved for `max_context`).
- New tokens are quantized into a device staging cache (`kv_store_rot`), copied
  D2H into the host slices, then re-read H2D per 4-aligned history chunk into
  the staging cache and consumed by new kernels
  `attention_gqa_rot_stream_chunk_kernel` and
  `attention_gqa_rot_stream_finalize_kernel` (`ggml_ops.hip`,
  `ggml_kernels.h`). Per-(token, q-head, warp) online-softmax state is carried
  across chunks in rotated domain; chunk starts are multiples of 4 so row order
  matches the flat kernel.
- The automatic VRAM estimator returns the constant staging size (no context
  growth, so the weight cache gets the full 11,248 MiB at large context); the
  automatic host expert-cache budget subtracts the full-context host KV size
  (explicit `NINFER_RDNA2_HOST_CACHE_MIB` overrides as before). Reports add
  `kv_host`, `kv_host_bytes`, `kv_host_stage_rows`, `kv_host_stage_bytes`,
  `kv_host_h2d_bytes`/`kv_host_d2h_bytes` and call counters.

| Unit test (`test_gguf_formats`) | Result |
|---|---|
| `kv_rot 2/2` vs BF16 attention (hd 256, 24 tok) | max_abs 0.8008, mag 1.633 PASS (tolerance `0.5 + 0.5*mag`; compare ROT4 0.162 at mag 1.688) |
| `kv_rot_stream` host chunk parity, 5 bit modes ({2,2},{4,4},{4,8},{8,4},{8,8}) | 12-row chunks over 37-token prompt and 8-token slice at pos0=20 spanning the chunk boundary: `max_abs=0 slice_abs=0` PASS (bitwise equal to flat ROT attention) |

| Runtime (cat prompt) | Context | Mode | Auto cache / host budget | `kv_bytes` / host KV | Time | Output ids / text | Notes |
|---|---:|---|---:|---|---:|---|---|
| Qwen3-Coder-53B BF16 | 1,024 | BF16 flat | 10,224 MiB | 192 MiB | prefill 4.43 s, decode 1.16 s | `334 785 32333 20181 56177 33648 9287 1030` = `**The midnight visitor**` | baseline |
| Qwen3-Coder-53B | 1,024 | ROT4 flat | 10,224 MiB | 72 MiB | 4.10 s / 1.10 s | `334 785 32333 20181 56177 1639 3187 388` = `**The midnight visitor**` | shares first 5 ids with BF16 |
| Qwen3-Coder-53B | 1,024 | ROT2 flat | 10,224 MiB | 36 MiB | 4.09 s / 0.89 s | `334 785 9565 594 8251 522 79 1339` = `**The neighbor's cat</p>` | coherent but diverges at token 3 |
| **Qwen3-Coder-53B** | **262,144** | **ROT2 flat** | 4,554 MiB | 7.046 GB | 7.88 s / 0.704 s (4 tok) | `334 785 9565 594` = `**The neighbor's` | matches 1K ROT2 first 4 ids; flat VRAM |
| Qwen3-Coder-53B | 262,144 | ROT4 + KV_HOST | 11,248 MiB / 18,621 MiB | 67.1 MB stage / 12.684 GB host | 4.20 s / 1.155 s (8 tok) | identical 8 ids to 1K ROT4 (`**The midnight visitor**`) | `stage_rows=116,508` |
| K2-Horizon-36B BF16 | 1,024 | BF16 flat | 10,224 MiB | 192 MiB | 5.07 s / 1.42 s | `864 14549 17982 317 17792 29168 13 330` = `The rain fell in silver sheets, and` | baseline |
| K2-Horizon-36B | 1,024 | ROT4 flat | 10,224 MiB | 72 MiB | 2.44 s / 0.98 s | `864 14549 17982 317 17792 29168 13 21856` = `The rain fell in silver sheets, turning` | first 7 ids identical to BF16 |
| K2-Horizon-36B | 1,024 | ROT2 flat | 10,224 MiB | 36 MiB | 2.36 s / 1.05 s | `864 3318 10249 803 325 6607 265 3896` = `The user wants me to write a short` | diverges at token 2 (lossy) |
| K2-Horizon-36B | 1,024 | ROT2 + KV_HOST | 10,224 MiB / 15,255 MiB | 0.64 MB stage / 30 MB host | 2.38 s / 0.955 s | identical 8 ids to flat ROT2 | parity check |
| **K2-Horizon-36B** | **524,288** | **ROT4 + KV_HOST** | **11,248 MiB / 3,070 MiB** | **67.1 MB stage / 28.991 GB host** | **1.78 s / 0.927 s (8 tok)** | **identical 8 ids to 1K ROT4 (`The rain fell in silver sheets, turning`)** | declared max; `stage_rows=58,252` |
| **K2-Horizon-36B** | **524,288** | **ROT2 + KV_HOST** | **11,248 MiB / 15,255 MiB** | **67.1 MB stage / 16.106 GB host** | **2.36 s / 0.891 s (8 tok)** | **identical 8 ids to 1K ROT2 (`The user wants me to write a short`)** | declared max; `stage_rows=104,856` |

Caveats and unfavorable findings:
- ROT2 is visibly lossy: on K2 it diverges from BF16 at the second output token
  and on Qwen3-Coder at the third, although outputs remain coherent; ROT4 stays
  much closer (identical to BF16 for 7 of 8 K2 ids). BF16 remains the default
  and ROT2 should only be used when the KV budget requires it; prefer ROT4 +
  KV_HOST where host RAM allows.
- Host KV address space is full `max_context`, but only written rows touch
  physical RAM: after the 20-token prompt the process committed only small host
  prefixes (the printed `host_slab_bytes` is the separate pinned expert cache).
  The K2 ROT4 reservation leaves only 3,070 MiB automatic pinned expert cache
  on this 48 GB host (ROT2 leaves 15,255 MiB; Qwen3moe ROT4 262K leaves
  18,621 MiB). Explicit `NINFER_RDNA2_HOST_CACHE_MIB` overrides are not reduced,
  so matching huge KV + explicit cache budgets requires enough physical RAM.
- Host KV copies go through pageable host memory in the default stream (four
  small copies per layer per chunk); at 1,024 context Qwen3moe ROT4 + KV_HOST
  measured slower than flat ROT4 (prefill 5.49 vs 4.10 s, decode 1.77 vs 1.10 s
  for 8 tokens), while at 262,144 the larger VRAM cache (11,248 vs 10,224 MiB)
  gave 4.20 s / 1.155 s and 6.93 tok/s. Only short prompts at declared context
  were measured; a full 524K-token decode would re-stream up to 29.0 GB (ROT4)
  or 16.1 GB (ROT2) per token from host RAM (~1.1 s / 0.6 s theoretical at
  27 GB/s before compute), so extreme-context decode remains bandwidth-bound
  and unmeasured.
- Timings are single sequential runs (not controlled repeats) and the 4-token
  vs 8-token outputs differ in length where noted.

### 1.10 Inkling2 DSpark drafter attach (opt-in)

`E:\dspark-Inkling-2-Mini-Q8_0.gguf` (481 MiB, architecture `dflash`, 3 dense
layers over target visits 4/22/40 and the final normed hidden, GQA 24/8 x 128,
block 8, Markov rank 256 folded with the head) and the BF16 variant now attach
to `inkling2_loop` targets via `NINFER_RDNA2_MTP_TOKENS=1..7` (auto-discovered
next to the target, or explicit `NINFER_RDNA2_MTP_FILE`). New kernels in
`inkling2_ops.hip`/`inkling2_kernels.h`: feature mixes (`ds_mix_f32`),
per-head RMSNorm+RoPE Q/K/V store (`ds_rotate_q_f32`, `ds_store_kv_f32`),
split uniform GQA attention (`ds_attention_f32`), BF16/F32 joint projection
(`ds_joint_input_f32`, `ds_joint_f32`), BF16 Markov output step
(`ds_markov_step_f32`) and BF16-key candidate selection (`ds_candidates_f32`).
The runtime captures the target taps in `inkling_forward_chunk`, projects them
into the drafter's full/sliding caches and 32-slot context ring
(`ink_ds_inject`), drafts full 8-row blocks (`ink_ds_draft`), and verifies
with the target's normal argmax; rejected drafts are overwritten positionally
and only accepted rows are injected. Default remains off.

| Inkling2 cat prompt, max_context=1024 (chunk 64, 48 output tokens, same run order) | k | Decode s (tok/s tool) | Spec batches / verified / accepted | Draft-only acceptance | Ids vs off |
|---|---:|---:|---:|---:|---|
| MTP off | - | 3.239 (14.82) | 0 / 0 / 0 | - | baseline |
| DSpark Q8_0 auto | 1 | **2.743 (17.50)** | 30 / 60 / 46 | 16/30 = 53.3% | 48/48 identical |
| DSpark Q8_0 auto | 2 | 3.163 (15.18) | 29 / 86 / 46 | 17/57 = 29.8% | 48/48 identical |
| DSpark Q8_0 auto | 3 | 3.175 (15.12) | 26 / 101 / 46 | 20/75 = 26.7% | 48/48 identical |
| DSpark Q8_0 auto | 4 | 3.529 (13.60) | 26 / 124 / 46 | 20/98 = 20.4% | 48/48 identical |
| DSpark Q8_0 auto | 7 | 4.388 (10.94) | 26 / 189 / 46 | 20/163 = 12.3% | 48/48 identical |
| DSpark BF16 explicit `MTP_FILE`, 24-token sweep | 3 | 1.280 (vs 1.216 Q8_0 earlier 24-token sweep) | 9 / 33 / 23 | 14/24 = 58.3% | 24/24 identical |

"accepted" includes the target's base token each batch, so draft-only
acceptance = (accepted - spec_batches) / (spec_verified - spec_batches).
VRAM planning: `ink_ds_vram_mib=525` at max_context=1024 (482 MiB weights plus
full-layer F16 KV 5.2 MiB, sliding rings 8.6 MiB and ~31 MiB workspace/margin),
`759` for the BF16 companion, and `1557` at declared max_context=262,144
(full-layer F16 cache 1,025 MiB). At 262,144 with `KV_ROT_MODE=rot4`, target KV
2,506,948,608 B, cache 7,392/7,529 MiB; 16-token cat prompt off decode 1.014 s
vs DSpark k=2 0.854 s (ids identical, `spec_verified=18 accepted=15` of 6
batches = 9/12 draft acceptance). At 1,048,576 ROT4, the full-layer F16 draft
cache (~4.3 GB) no longer fits beside the target's 9.75 GB KV, so when the
full-layer draft KV total exceeds 2 GiB (i.e., around 1M context) it is now
**host-backed** in mapped pinned memory (`hipHostMallocMapped`, zero-copy
device pointer, 4097 MiB) via `NINFER_RDNA2_INK_DS_HOST_KV` override
(auto-enabled above 2 GiB; `0` forces the old VRAM path, `1` forces host);
the sliding rings stay on the GPU. Pinned host KV is subtracted from the host
expert-cache budget (4097 MiB) so pinned RAM stays bounded. At declared
1,048,576 ROT4 with DSpark Q8_0 k=1: loads/runs with `ink_ds_vram_mib=532`,
`ink_ds_host_kv_mib=4097`, VRAM cache 1,505 MiB (vs 2,038 target-only),
`kv_bytes=9,754,705,920`, workspace 70,119,232 B; 16-token cat prompt ids
identical to off: `200001 200008 371 150409 159306 149878 150921 152627 150081
149878 151683 13 150078 149884 149878 150744`, decode **1.52199 s vs 1.62815 s
off**, prefill 1.66367 vs 1.48532 s, host cache budget 7,529 MiB in this run.
At 262,144 the host path stays off (`ink_ds_host_kv_mib=0`, estimate 1557 MiB
unchanged). Remaining limit: real 1M-active-context draft attention streams
the full-layer host KV through PCIe (~27 GB/s measured), so long-context draft
cost is unmeasured here; this run used a 23-token active context with a 1M
allocation. `Q8_0`/BF16 weights remain resident VRAM.

### 1.11 Qwen35-MoE DFlash2 drafter attach (Ornith-1.5-122B, opt-in)

`E:\Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` (526 MiB, architecture `dflash`
with DFlash2 conv/selector metadata: 6 all-sliding layers over target
residuals at blocks `[2,8,15,21,27,33,40,46]`, hidden 3072, intermediate 9216,
32 query / 8 KV heads x 128, symmetric window 2048, dynamic 2-tap group-16
convolutions around attention and MLP, target head top-16 candidates and a
rank-256 predecessor/successor conditional selector) attaches to `qwen35moe`
targets with `NINFER_RDNA2_MTP_TOKENS=1..7` and explicit
`NINFER_RDNA2_MTP_FILE=E:\Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` (not
auto-selected so Ornith's embedded `blk.48` MTP block keeps its existing
default).

Implementation: `src/rdna2/ops/dflash2_ops.hip` / `dflash2_kernels.h` add
`pack_features_f32`, `conv2_f32` (side 0 prepare / side 1 residual add),
`store_block_kv_f32`, `attention_f32` (F16 context ring [kv_heads][2048][128]
plus proposal block, symmetric |p_key-p_query|<2048), `topk_f32` (exact
top-16 per row) and selector kernels `selector_step_q4k_f32` (on-the-fly Q4_K
row decode, 144 B/row) and `selector_step_q2_0_f32` (on-the-fly Q2_0 type-42
row decode, 4x64-value blocks x 18 B = 72 B/row, value=(code-1)*scale).
`gguf_runtime.cpp` adds `prepare_qwen35moe_dflash2` (validates metadata and
all 96 tensor shapes, accepting Q4_K or Q2_0 codebooks; reserves weights,
6x context rings, tap capture, block workspace and GDN verify snapshots;
`q35m_df2_vram_mib=791` Q4_K / `526` Q2_0 at max_context 1,024), `load_qwen35moe_dflash2`, target tap copies
at each `target_layers` residual in `qwen35moe_forward_chunk`,
`q35m_df2_inject` (packed taps -> `fc` -> `enc.output_norm` -> per-layer
context K/V ring on accepted rows), `q35m_df2_draft` (block width W=K+1
columns over anchor + masks, both conv sides, attention, target head, top-16,
selector walk for first 7 drafts), and verification reuse of the existing
`q4_record_state` qwen35moe GDN snapshots (`qwen35moe_restore_verified_state`
now also accepts DFlash2 active) with report fields `q35m_df2`,
`q35m_df2_active`, `q35m_df2_taps`, `q35m_df2_block`, `q35m_df2_vram_mib`.

`test_dflash2_ops` PASS against host oracles: conv2 e0=1.49e-08 / e1=5.96e-08,
top16 exact, selector id=19 edge=-87751.60156, Q2_0 selector id=31
edge=2.44339 (independent 64-value block oracle), attention max_abs=5.96e-08
(mag 0.266). End-to-end 16-token Ornith-1.5-122B cat prompt at
`max_context=1024`, chunk 64, sequential sweep: off 2.080 s decode; DFlash2
Q4_K_M k=1 2.433 s, k=2 2.746 s, k=3 2.960 s, k=4 3.198 s; all 16 output ids
identical to off (`2 561 16847 10166 10049 290 279 21235 271 44 1390 704 995
11815 303 279`). Spec batches=11 for k=1..4 with verified 22/32/41/49 rows and
`spec_accepted=14` (about 3 draft-only acceptances in this greedy story, lower
than DSpark's ~53% k=1 rate). At declared `max_context=262144` with ROT4 target
KV (1,968,242,688 B), DFlash2 Q4_K_M loads with cache 8,734 MiB,
`q35m_df2_vram_mib=791` and runs. Unfavorable: on Ornith-122B's host-cache MoE
target, multi-row verification (K+1 rows per batch) costs more than the
accepted drafts save, so DFlash2 is **slower than off** for short prompts at
k=1..4 despite identical ids; it remains opt-in default off.
`Ornith-1.5-122B-DFlash2-Q2_0.gguf` (type-42 Q2_0 codebooks, 72 B/row,
`q35m_df2_vram_mib=526`) now also attaches: 16-token cat prompt emits the same
16 ids (`spec_batches=15 spec_verified=44 spec_accepted=15`) but decode 5.35 s
vs off 3.64 s in that sequential pair; declared `max_context=262144` ROT4
loads/runs (cache 8,999 MiB, `kv_bytes=1,968,242,688`, answer `4` id 19).
Q2_0 is size-optimized rather than speed-optimized here; Q4_K_M remains the
faster DFlash2 companion.

### 1.12 DeepSeek-V4-Flash MTP companion attach (57.5 GB K160-REAP, opt-in)

`E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf`
(1.31 GB, `general.architecture=deepseek4-dspark`, 32 tensors all
`mtp.0.*`) attaches to the `E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf`
target (57.5 GB, 43 layers, hidden 4096, 64 query / 1 KV head x 512, q/o LoRA
1024, 8 output groups, 160 experts top-6 with HC 4 streams) with
`NINFER_RDNA2_MTP_TOKENS=1..7`. The target itself has
`nextn_predict_layers=1` metadata but no embedded `mtp.*`/`blk.43` tensors.
When `MTP_TOKENS>0` and `MTP_FILE` is unset, the runtime auto-discovers the
unique `*MTP*.gguf` next to the target whose header architecture is
`deepseek4-dspark`; explicit `NINFER_RDNA2_MTP_FILE` overrides it.

The companion header carries DSpark metadata (`block_size=5`,
`markov_rank=256`, `noise_token_id=128799`, `target_layer_ids=[40,41,42]`,
`stage_count=1`, `n_layers=1`) but its payload is the **preview single-block
NextN layout**: `e_proj`/`h_proj` Q8_0 [4096,4096], `enorm`/`hnorm`/`norm`,
one full attention + 160-expert MoE block with `hc_attn`/`hc_ffn` and
`hc_head` hyper-connections, and no Markov/confidence tensors. Loader
validation therefore requires exactly these 32 named tensors and their
shapes (hidden 4096, streams 4, q_rank 1024, o_groups 8/o_lora 1024,
heads 64 x 512, experts 160 top-6 x 2048, vocab 129,280) and rejects other
tensor sets; it does not invent missing DSpark Markov heads.

Implementation: `src/rdna2/ops/ds4_mtp_ops.hip` / `ds4_mtp_kernels.h` add
`add_stream_broadcast_f32`; `gguf_runtime.cpp` adds
`prepare_deepseek4_mtp` (validation + exact resident estimate
`ds4_mtp_vram_mib=1306` deducted from the WeightCache budget:
10,224 -> 8,917 MiB at 1,024 context, 7,773 MiB at 1,048,576),
`load_deepseek4_mtp` (all 32 tensors resident in VRAM, 256-row sliding-window
ring, 256-row target-hidden history for prompt seeding, 64-row KV-feed
workspace, 1-token full-forward workspace, per-layer compressor snapshots),
`ds4_mtp_capture_hidden` after each prefill chunk, `ds4_mtp_seed` (feeds the
last 128 prompt positions with `(token_t, h_{t-1})` pairing through the
KV-only shortcut and carries `h_{last}`), `ds4_mtp_forward_one` (token lookup
-> `enorm`/`hnorm` -> `e_proj+h_proj` -> HC attention + window-128 attention
-> grouped/output projections -> HC MoE (6 routed experts + shared) -> HC
head/norm/shared target output head), `ds4_mtp_draft` (single-head chain
conditioned on the previous MTP hidden), `ds4_mtp_commit` (teacher-forced
KV feed of accepted rows from target pre-hc_head hidden streams), and
`deepseek4_restore_verified_state` (restores ratio-4/128 compressor
`state_kv/score`, ratio-4 `lid_state`, then replays accepted rows through
`state_update_f32` from saved post-APE compressor inputs; window/compressed
rows beyond the accepted prefix are masked until overwritten). Report fields
`ds4_mtp`, `ds4_mtp_active`, `ds4_mtp_vram_mib`. Optional
`NINFER_RDNA2_MTP_MIN_PROB` (default 0) stops a draft chain when the draft
top-1 softmax probability is below the threshold (the only adopted idea from
the reviewed JEPA/INTACT references — optional verification should be gated;
see diagnose-6700xt.m 4.7). `NINFER_RDNA2_MTP_MIN_ACCEPT` (default 0.65)
implements the INTACT Direct-vs-Guarded / SADL one-sided gate: it tracks an
EMA of observed draft acceptance `(accepted-1)/(K-1)` (alpha 0.3, start 0.75)
and, once it falls below the threshold, switches that generation to Direct
mode (no further drafts, no MTP KV feed) instead of paying verification cost
that does not pay for itself.

Verification:
- `test_ds4_mtp_ops` in `test_gguf_formats.cpp`:
  `ds4_mtp_add_stream max_abs=0 exact=1 PASS` (bit-exact stream broadcast).
- Prime prompt 16 tokens (`What are the first ten prime numbers? Reply with
  only the numbers separated by spaces.`), `max_context=1024`, chunk 64,
  runs=2 sequential:
  - off (no MTP file, budget 10,224 MiB): run1 decode 4.13589 s, run2
    1.75026 s (9.14 tok/s); prefill 6.38815 / 1.41313 s.
  - MTP file loaded inactive (`MTP_TOKENS=0`, budget 8,917 MiB): decode
    4.54357 / 2.18028 s; prefill 6.24215 / 1.53741 s.
  - k=1: decode **3.51485 / 1.75724 s**; prefill 5.73853 / 1.47461 s;
    2-run totals `spec_batches=16` (8/run), `spec_verified=32` (16/run),
    `spec_accepted=28` (14/run = 8 bases + 6 accepted first drafts, 6/8 = 75%).
  - k=2: decode 3.91919 / 2.10790 s; totals `spec_batches=16`,
    `spec_verified=46` (23/run), `spec_accepted=28` (14/run): the chained
    second draft added no accepted tokens.
  - k=3: decode 4.37440 / 2.48939 s; totals `spec_batches=16`,
    `spec_verified=60` (30/run), `spec_accepted=28` (14/run).
  - All k=1..3 runs and both off runs emitted identical 16 ids
    `20 223 21 223 23 223 25 223 779 223 907 223 1002 223 511 223`; automatic
    discovery (no `MTP_FILE`, `MTP_TOKENS=1`) reported
    `ds4_mtp=1 ds4_mtp_active=1 ds4_mtp_vram_mib=1306` and the same ids.
- Declared `max_context=1,048,576` + MTP k=1: loads/runs with cache 7,773 MiB,
  `ds4_mtp_vram_mib=1306`, `kv_bytes=2,024,992,768`, workspace 133,784,576 B;
  prompt `What is 2+2? Answer with one number.` 3 tokens answers `4` (id 22),
  with one K=2 spec batch drafting EOS (ids `cand=1,1`, `hit_stop=1`).
- Unfavorable: only k=1 is useful; the preview block's first draft (space
  token after a number) is accepted ~75%, but its chained second draft repeats
  the previous number instead of predicting the next one (0 extra accepted
  tokens for k=2/k=3). Compared with target-only off, k=1 is ~15% faster on
  the cold first run (3.51 vs 4.14 s decode) and neutral warm (1.757 vs
  1.750 s); k>=2 is slower. Against MTP-file-inactive (same 8,917 MiB budget),
  k=1 is faster both runs (4.54 -> 3.51 s cold, 2.18 -> 1.76 s warm).
  Default remains off. On the creative 16-token cat prompt, close-call greedy
  tokens flip run-to-run **even with no drafter** (e.g. target-only run2 chose
  411 where run1 chose 270; `NO_GROUPED_MOE=1` target-only run1 ended 1479 vs
  run2 21537), so exact-id checks are reported on the wide-margin prime prompt.
  The chained second draft is a model limitation, not a load failure.
  With the adaptive Direct fallback active (default `MIN_ACCEPT=0.65`, tested
  on the same prompt, runs=2): prime k=2 emitted identical ids with totals
  `spec_batches=4 spec_verified=12 spec_accepted=8` (down from unguarded
  16/46/28) and decode 4.62116 / 2.15647 s; cat k=1 emitted
  `666 671 68890 ...` with `spec_batches=4 spec_verified=8 spec_accepted=6`
  and decode 6.08767 / 3.16212 s (unguarded cat k=1 was 6.61688 s single run).
  It cuts wasted verification rows but still does not beat target-only off on
  the cat prompt (5.38 / 2.11 s) because merely loading MTP reserves 1,306 MiB
  and shrinks the target cache budget (8,917 vs 10,224 MiB); default stays off.

### 1.13 LooM loop-invariant KV for Inkling2 (opt-in, paper 2611.06835v1)

Paper: *LooM: Loop-Invariant Memory for Causal Encoder-Decoder Language
Models*, [arXiv:2611.06835v1 HTML](https://arxiv.org/html/2611.06835v1).
Implemented `NINFER_RDNA2_INK_LOOM=1` as opt-in KV sharing on the looped
`inkling2_loop` runtime (24 layers / 48 visits; see section 10 for mechanics,
oracle and full measurements). Modes via
`NINFER_RDNA2_INK_LOOM_MODE`, per-layer filter via
`NINFER_RDNA2_INK_LOOM_LAYERS`:

| Target / mode | Default per-visit KV | LooM (`INK_LOOM=1`) | Result |
|---|---:|---:|---|
| Inkling2 1K BF16, 48-token cat prompt | `kv_bytes=242,221,056`; prefill 1.029 s / 22.35 tok/s; decode 3.100 s / 15.49 tok/s | `kv_bytes=141,557,760`; prefill 0.995 s / 23.12; decode 2.877 s / 16.68 | Faster, coherent text, **diverges** after ~12 tokens (48/48 ids differ on non-LooM-trained checkpoint) |
| Inkling2 262K BF16 | `kv_bytes=8,809,086,976`; cache 3,078 MiB; prefill 1.432 s / 16.06; decode 0.2224 s / 17.99 | `kv_bytes=4,424,990,720`; cache 7,163 MiB; prefill 1.244 s / 18.49; decode 0.1904 s / 21.01 | ids `200001 200008 371 150409` (`The user`) match |
| Inkling2 1M ROT4 | `kv_bytes=9,754,705,920`; cache 2,038 MiB; prefill 1.373 s / 16.76; decode 0.2687 s / 14.88 | `kv_bytes=4,897,800,192`; cache 6,643 MiB; prefill 1.251 s / 18.38; decode 0.2036 s / 19.64 | ids/text match default (`The user`) |
| 192-token prompt, `CHUNK=64`, 1K BF16 | prefill 3.104 s / 61.85; decode 0.506 s; text `The user has pasted a` | prefill 2.689 s / 71.40; decode 0.471 s; text `The user is asking me to` | cross-chunk persistence works; coherent divergence |
| LooM + DSpark k=1, 1K BF16 | - | `ink_ds_active=1`, `ink_ds_vram_mib=525`, 16 tokens decode 0.750 s / 21.34 tok/s | first 16 ids match LooM without DSpark |
| LooM 1K ROT4 | - | `kv_bytes=69,206,016`; 16 tokens decode 0.939 s / 17.04 tok/s | first 16 ids match LooM BF16 |

Kernel oracle `test_inkling2_loom_publish_once` verifies owner K/V untouched
(`untouched=1`), shared-cache copy output bit-exact (`copy_diff=0`) and
changed output with an altered cache (`alt_diff > 1e-5`) for `f16_full`,
`f16_sliding`, `rot4_full` (PASS). Limitations: sharing only; paper's
random-depth/static path search, skipped-layer publication reuse, learned
planner, grouped memory and SWA replay prefill are not implemented; no
LooM-trained checkpoint exists locally, so quality/perplexity of true LooM is
unmeasured and existing-checkpoint divergence is expected (the model was
trained with per-visit KV). Default remains off (as-stored semantics).

NLL research pass (85-token prose prompt, 84 scored positions,
`score_tokens(first_target=1)`, `CHUNK=64`, BF16 KV unless noted; identical
values at `MAX_CONTEXT=1024` and `262,144`). Cache-sharing modes are selected
with `NINFER_RDNA2_INK_LOOM_MODE` and filtered per layer with
`NINFER_RDNA2_INK_LOOM_LAYERS`:

| Configuration | mean NLL | Delta | KV at 1K / 262K |
|---|---:|---:|---:|
| default | 2.35785 | - | 242 MB / 8.81 GB |
| ROT4 KV, no LooM | 2.38984 | +0.032 | 97.5 MB / 2.51 GB |
| LooM `mid` (best LooM) | 2.48388 | +0.126 | 141.6 MB / 4.42 GB |
| LooM `pair_first` | 2.50279 | +0.145 | 191.9 MB / 6.62 GB |
| LooM `pair_last` | 2.52114 | +0.163 | 191.9 MB |
| LooM `overwrite` | 2.81818 | +0.460 | 141.6 MB |
| LooM `pair_outer` | 2.87366 | +0.516 | 191.9 MB |
| LooM `publish` (paper) | 3.03709 | +0.679 | 141.6 MB / 4.42 GB |
| LooM `publish`, SWA core layers only | 2.82171 | +0.464 | 158.3 MB |
| LooM `publish`, full core layers only | 2.58334 | +0.225 | 225.4 MB |
| LooM `publish`, ROT4 | 3.05432 | +0.696 | - |
| LooM `publish`, one core layer (sweep 6..17) | 2.37731 (15) to 2.54328 (11) | +0.019 to +0.185 | - |

`mid` and `publish` reproduced the default greedy ids on a short `Hello`
generation while NLL still shows degradation, so matching ids is not
evidence of losslessness. The loss is inherent to sharing KV across passes
on a per-visit-KV checkpoint (the paper trains with Random-Depth over
publish-once paths, section 3.3 of the paper, plus static path search in
3.4), and KV quantization dominates LooM on this checkpoint on both quality
and memory.

## 2. New implementation work in this cycle

1. **`max_context` cap raised 262,144 -> 1,048,576** (`engine.cpp`).
2. **Context-aware automatic VRAM budget** (`gguf_runtime.cpp`): estimates
   max_context-dependent non-cache allocations (flat/int8/rot/paged KV, page
   tables, Qwen4 QSA pooled indexer and score/selected buffers, DeepSeek
   T*max_context score/candidate-mask buffers, compressed MLA latents) and
   subtracts the growth over the 1024-token baseline from the automatic weight
   cache budget before `WeightCache` is sized. At `max_context >= 131072` and
   `prefill_chunk <= 128` the general reserve drops from 2 GiB to 1 GiB.
3. **Host-backed paged KV sparse path for Qwen4**: `PagedKvPool` now allows a
   bounded resident pool over a larger logical page table (with explicit
   over-capacity range rejection), and the Qwen4 paged/evict branch reads back
   the selected block ids/counts, unions only selected block pages + tail +
   written pages, ensures just those ranges, and disables the full-history
   next-layer prefetch in sparse mode. Deep eviction test above matched flat
   output ids bit-for-bit.
4. **Split-MLA resident K/V fix**: GLM-4.7 (`split_mla`, `attn_k_b`/`attn_v_b`)
   previously required those tensors to be pinned; with a small budget they were
   not resident and forward threw `"attn_k_b is not resident"`. Both are now
   loaded once into dedicated device buffers (60.6 + 66.1 MiB) independent of
   the weight cache, enabling full 202,752 context with 831 MiB auto cache.
5. **Qwen4 MTP default changed to 0** after the sweep above; capability remains
   in `EngineOptions::mtp_draft_tokens` and `NINFER_RDNA2_MTP_TOKENS`.
6. **`test_smoke` reads `NINFER_RDNA2_PROMPT_FILE`** for long prompts that do
   not fit on a Windows command line.
7. Earlier-cycle kernel/cache work remains in the build: dense F32 rowblock and
   Q5_1 short-K GEMV, 1024-thread float4 argmax, headroom-reserved dynamic pin
   slots (all 48 Qwen3.8 MoE layers grouped), combined T=1 MoE metadata/no
   memset, grouped dense GQA/QSA attention, padded GDN norm, 30 GiB host cap.
8. **DeepSeek-V4.1 Decoder SWA Bounded Replay (opt-in)** (`gguf_runtime.cpp`,
   `ds41_ops.hip`): `NINFER_RDNA2_DS41_REPLAY=1` selects encoder-only chunks
   (layers 0..L/2-1), derives the split layer's global compressed KV/index for
   all prompt tokens at the encoder boundary, captures the last `window` rows of
   boundary streams + pre-mix in a ring, then replays the last `min(P, window)`
   tokens through layers L/2..L-1 in `chunk_capacity` slices with the new
   `win_start` lower bound in `sparse_attention` (compressor work for the split
   layer is skipped in replay because its cache is already complete). Output,
   KV caches, Engram history and candidate masks remain aligned with the
   default full pass; see 1.6 for measurements.
9. **Qwen4 sparse QSA quantized KV kernels** (`qwen4_ops.hip`, `qwen4_kernels.h`,
   `gguf_runtime.cpp`): added `qsa_sparse_attention_rot_f32` (ROT 2/4/8-bit,
   including k4v8/k8v4 hybrids), `qsa_sparse_attention_int8_f32`,
   `qsa_sparse_attention_nvfp4_f32` (NVFP4 and FlagRot/FlagRot-QW K),
   `qsa_sparse_attention_nvfp4_qjl_f32`, `qsa_sparse_attention_saw_f32`, and
   `qsa_sparse_attention_kvlinc_f32` (KVLinC incl. QJL). All read only the
   selected complete 4-token blocks plus the query's own tail block with the
   existing cache layouts/scales (ROT/FlagRot/NVFP4/SAW transformations apply on
   load and inverse-transformed once for V; KVLinC reads completed 128-token
   groups and the FP16 residual tail). Sparse-QSA init now accepts INT8 and
   every flat ROT/NVFP4/FlagRot/QJL/SAW/KVLinC mode. Paged KV now supports ROT
   2/4/8-bit + hybrids via packed 4 KiB token slots (`kv_store_paged_rot_f32`,
   `attention_gqa_paged_rot_f32`, `qsa_sparse_attention_paged_rot_f32`) for both
   the host-backed evict pool and lazy slab tables; paged INT8 and paged
   NVFP4/FlagRot/QJL/SAW/KVLinC remain rejected.
10. **Qwen35-MoE companion MTP head attach** (`gguf_runtime.cpp`,
   `engine.h`, `test_smoke.cpp`): `NINFER_RDNA2_MTP_FILE` /
   auto-discovered `qwen35moe-mtp.gguf` is parsed before the automatic VRAM
   budget, its 21 resident tensors + MTP KV cache + GDN snapshot/history
   buffers are estimated and subtracted (606 MiB at 1024 context, 1,116 MiB at
   262K), then loaded resident into dedicated buffers. Drafting runs the MTP
   stem (`fc_emb/fc_hid` on normalized embedding + main hidden), layer-40 gated
   attention over its own KV cache (BF16 or ROT4/ROT8 matching the main KV
   mode), routed IQ4_NL experts (resident fused MoE path) + shared expert,
   `output_norm` and the target's output head; prompt history is appended in
   prefill chunks using K/V projections only. Verification reuses the target
   `forward(batch,pos)` with GDN state snapshots and per-layer `qkvz/ba` history
   replay on partial acceptance; MTP cache rows are trimmed to the first true
   draft row and refreshed from accepted target hidden rows.
11. **Inkling2 ROT KV kernels and estimator** (`inkling2_ops.hip`,
   `inkling2_kernels.h`, `gguf_runtime.cpp`): `kv_finalize_rot` L2-clips K /
   RMS-normalizes V then applies the normalized FWHT and 4/8-bit block
   quantization in the `kv_store_rot` layout; `attention_rot_f32` reimplements
   Inkling2's causal/sliding relative-bias attention with per-head sinks and
   gates directly over the rotated cache (Q rotated once, accumulated V
   inverse-rotated once before gating). Runtime allocates per-visit ROT caches
   when `KV_ROT_MODE` is 4/8-bit and the estimator now sizes ROT visits instead
   of always assuming BF16.
12. **2-bit ROT KV codec** (`ggml_ops.hip`, `gguf_runtime.cpp`, `engine.cpp`,
    `test_gguf_formats.cpp`): `rot_store_head`/`rot_load_value` `Bits == 2`
    (four symmetric levels, BF16 scale `amax * 2/3`), dispatch for (2,2),
    `kv_rot_bytes` scale width 2, `KV_ROT_MODE=rot2|2` in both parsers, and
    the `kv_rot 2/2` + `kv_rot_stream 2/2` unit coverage.
13. **Host-backed ROT KV (`KV_HOST`) and streaming attention kernels**
    (`ggml_ops.hip`, `ggml_kernels.h`, `gguf_runtime.cpp`,
    `test_gguf_formats.cpp`): `attention_gqa_rot_stream_chunk_kernel` (per
    token/q-head/warp online-softmax state update over a staged history chunk)
    and `attention_gqa_rot_stream_finalize_kernel` (4-warp merge + inverse FWHT
    + normalize), `RotHostKv` (pageable per-layer host slices, device staging,
    D2H/H2D slice copies, state buffers), K2 and Qwen3moe init/forward/reset
    integration, constant-stage VRAM estimator, automatic host-budget
    subtraction of full-context host KV, and report fields
    (`kv_host`, `kv_host_bytes`, `kv_host_stage_rows`, `kv_host_stage_bytes`,
    H2D/D2H bytes, call counters).
14. **Embedded Qwen35-MoE nextn MTP block attach and final-normed MTP
    conditioning** (`gguf_runtime.cpp`): targets with `nextn_predict_layers=1`
    and `blk.<layers>.nextn.{eh_proj,enorm,hnorm,shared_head_norm}.weight`
    (Tiel-Coder-35B-A3B-MTP-APEX) load their own MTP block when no companion
    path is given: the four `nextn.*` tensors map to the canonical
    `mtp.norm_emb`/`norm_hid`/`output_norm`/`fc_eh` roles, `eh_proj` runs as
    one `2H -> H` projection on a 2D-copied `[enorm; hnorm]` concat buffer, and
    BF16/F16 `ffn_gate_inp_shexp` scalar vectors are converted to F32 at load
    (including 2-D `[hidden, 1]` storage, as in Ornith-1.5-122B's `blk.48`).
    The VRAM estimator counts only the embedded block's 20 tensors (plus F32
    conversion deltas) and reserves ~956 MiB at 1K / 1,466 MiB at 262K for
    Tiel (`blk.40`, ~0.9 GB) and 2,748 MiB at 1K / 2,890 MiB at 262K for
    Ornith-1.5-122B (`blk.48`, ~2.6 GB of Q8_0 MoE/attention); the
    report adds `q35m_mtp_embedded`. MTP now conditions on the target's
    final-normed hidden state (prompt history, carry, verified history, and
    recursive drafts via the previous draft's final-normed MTP output), matching
    the reference Qwen3.5 MTP math.
15. **Inkling2 DSpark companion drafter attach** (`inkling2_kernels.h`,
    `inkling2_ops.hip`, `gguf_runtime.cpp`, `test_gguf_formats.cpp`):
    `prepare_inkling_dspark` validates `dflash` metadata/shapes against the
    target's visit schedule (`target_layers=[5,23,41,48]` -> taps after visits
    4/22/40 plus final hidden) and reserves exact drafter weights, F16
    full/sliding layer KV caches, 32-slot context ring and draft workspace from
    the budget; at >=2 GiB full-layer draft KV (1M context) the full layer's
    K/V live in mapped pinned host memory (`hipHostMallocMapped` zero-copy
    device pointers, `NINFER_RDNA2_INK_DS_HOST_KV=1/0` override) and their
    bytes are subtracted from the host expert-cache budget instead of VRAM.
    `load_inkling_dspark` uploads tensors resident (converting a
    BF16 `mask_embd` row to F32 as needed). Tap capture in
    `inkling_forward_chunk` stores visit state pointers; `ink_ds_inject` mixes
    accepted rows and stores per-layer context K/V + Markov context ring;
    `ink_ds_draft` runs the three non-causal blocks and recurrent Markov steps;
    `generate_tokens` adds opt-in DSpark drafting/verification to the existing
    speculative branch (rejected rows overwrite positionally, target argmax
    defines the output). Report fields `ink_ds`, `ink_ds_active`,
    `ink_ds_taps`, `ink_ds_block`, `ink_ds_vram_mib`.
16. **Qwen35-MoE DFlash2 companion attach (Ornith-1.5-122B)**
    (`dflash2_kernels.h`, `dflash2_ops.hip`, `gguf_runtime.cpp`,
    `test_gguf_formats.cpp`): `prepare_qwen35moe_dflash2` detects a `dflash`
    companion with `conv_kernel_size` under explicit `MTP_FILE`, validates all
    metadata/tensor shapes and reserves exact weights/caches/snapshots;
    `load_qwen35moe_dflash2` uploads it resident; `qwen35moe_forward_chunk`
    copies residual taps at `target_layers`; `q35m_df2_inject` builds the
    per-layer context K/V rings from accepted rows; `q35m_df2_draft` runs the
    dynamic grouped-convolution blocks, symmetric ring+block attention,
    target head top-16 and Q4_K codebook conditional selector; the generator
    verifies drafts and restores qwen35moe GDN snapshots on partial
    acceptance. DFlash2 ops have independent oracle tests.
17. **DeepSeek-V4 preview MTP companion attach (deepseek4)** (`ds4_mtp_kernels.h`,
    `ds4_mtp_ops.hip`, `gguf_runtime.cpp`, `test_gguf_formats.cpp`):
    `prepare_deepseek4_mtp` validates the exact 32-tensor `mtp.0.*` preview
    e_proj/h_proj block (no Markov tensors) against target geometry and
    reserves 1,306 MiB; auto-discovers a unique `deepseek4-dspark` `*MTP*.gguf`
    next to the target or honors `MTP_FILE`; `load_deepseek4_mtp` makes it
    resident with a sliding-window ring, target-hidden history ring, feed
    workspace and per-layer compressor snapshots; the generator seeds/feeds
    `(token_t, h_{t-1})` KV pairs, drafts tokens, verifies them through the
    existing target forward and restores/commits accepted state; report adds
    `ds4_mtp`, `ds4_mtp_active`, `ds4_mtp_vram_mib`; optional draft top-1
    probability gating (`NINFER_RDNA2_MTP_MIN_PROB`). See section 1.12.

## 3. TQ1/TQ2 artifact diagnosis

`E:\qwen-coder-3b-tq1-absmean.gguf` and `E:\qwen-tq1-tok.gguf` load and run but
emit degenerate newline text. PPL on a fixed 17-token sentence:
- `qwen-coder-3b-tq1-absmean.gguf`: **PPL 240,743.9** (essentially uniform).
- `smolcode-coder-cpp-1.5b-q4_k_m.gguf` (control): **PPL 10.75**.
- Independent NumPy forward using llama.cpp TQ1_0 dequantization vs engine
  logits for the real TQ1 artifact: **corr = 0.9999987**, logit max diff 0.0276,
  target logit 2.417 vs 2.419; intermediate hidden norms blow up (layer 1 norm
  94.9, layer 35 norm 260.8). The GPU TQ1_0 path matches the independent oracle,
  so the TQ1 artifacts themselves are misquantized/broken from the AWQ source.
- `test_tq_codecs` extended to real geometry `rows=2048, k=512, T=1..64` for
  TQ1_0 (34) and TQ2_0 (35): max_abs 3.7e-7..6.6e-6, all PASS.
- `qwen-tq1-fixed.gguf`, `qwen-tq2-fixed.gguf` lack tokenizer metadata
  (`tokenizer.ggml.tokens`/`merges`) and cannot tokenize; `qwen-tq1.gguf` also
  has corrupted tensor dimensions ([256, 88064] for a 11008x2048 matrix).

## 4. Functional verification (this build)

- `ninfer_rdna2_test_gguf_formats.exe`: exit 0, all codec/oracle/MoE/attention/
  GDN/DS41 checks PASS (including extended TQ1/TQ2 rows=2048 tests and
  `attention_gqa`/paged attention).
- `ninfer_rdna2_test_paged_multi.exe`: exit 0 (eviction + host-backing tests).
- Dense PTQ1 gate: `scores -6.73554707 -12.9865961`, `next_after_three=0`.
- Full rebuild after the replay change (`cmake --build build/rdna2-dev -j 8`,
  13 targets linked); `gguf_formats`, `paged_multi` and PTQ1 gates above all
  re-run with exit 0.
- DeepSeek-V4.1 bounded replay: 91-token prompt (<= window) identical 8 output
  ids/text; 352-token prompt identical 8 ids/text at 34.8 -> 25.2 s prefill
  (34.7 s repeat off); 3,294-token needle prompt identical `MERIDIAN-742` ids
  at 278.6 -> 126.7 s prefill (2.20x, weight uploads 363,767 -> 202,782).
- `test_qsa_sparse_quantized`: sparse selected-block + tail attention PASS for
  every flat codec (`rot2`/`rot4`/`k4v8`/`k8v4`/`rot8`, `nvfp4`, `flagrot`,
  `flagrot-qw`, `qjl`, `saw`, `kvlinc`, `kvlinc-qjl`, plus `int8`): full
  selection and contiguous suffix match dense quantized attention with
  `max_abs=0`; partial selection matches the BF16 sparse oracle at quantization
  tolerance (ROT max_abs at magnitude 1.836: rot2 0.8145, rot4 0.1545, k4v8
  0.04765, k8v4 0.1545, rot8 0.009084, int8 0.008326; NVFP4/FlagRot/QJL 0.147,
  SAW 0.1552, KVLinC tail geometry 0.003399). Completed-group KVLinC checks
  `kvlinc_q128`/`kvlinc_q128_suffix`/`kvlinc_q129`/`kvlinc_q129_suffix` match
  dense with `max_abs=0`.
- `test_qwen4_paged_rot_kv`: PASS for `rot2`/`rot4`/`k4v8`/`k8v4`/`rot8` on
  both 16-page slab tables and per-page (host-pool) tables for dense and sparse
  QSA attention; all 20 checks match the flat ROT kernels with `max_abs=0`.
- Qwen4 paged ROT KV runtime: `rot4` pool 16 MiB at declared 1,048,576 loads
  with `kv_paged_rot=1 kv_tpp=7`, auto cache 9,876 MiB, `kv_bytes=1,420,045,200`,
  answers `4`; explicit host caches 16,000/30,000/40,000 MiB all exit 0 and
  answer `4` (15,998/19,540/19,540 MiB); the 3,227-token prompt at 1M forces
  19,167 evictions / 18,643 host loads / 18.0 MiB pinned host KV and matches
  flat ROT4 ids `2064 5686 1040 488`; slab paged ROT4 at 4,096 on the 557-token
  prompt matches flat ROT4 ids `2 17775 314 279` with `kv_segments_used=50`,
  `kv_pool_bytes=3,276,800`.
- Qwen4 1,048,576 flat sparse-QSA: no host KV backing; automatic cache and
  `kv_bytes` by mode: `rot4`/`nvfp4`/`flagrot`/`flagrot-qw` 4,149 MiB /
  7,447,859,200 B; `rot2` 6,706 MiB / 4,763,504,640 B; `kvlinc` 7,026 MiB /
  4,430,581,760 B; `kvlinc-qjl` 6,307 MiB / 5,185,556,480 B; `qjl` 3,430 MiB /
  8,202,833,920 B; `saw` 4,469 MiB / 7,112,314,880 B; all answer `4` at 1M. At
  4,096 context on the 557-token prompt, all flat modes exit 0 with the
  ids/texts listed in section 1.3; ROT4 gives `# Analysis of the` (11.17 s) and
  INT8 `# Analyzing the` (6.60 s, ids equal to the BF16 baseline).
- Qwen35-MoE companion MTP attach: Qwen3.5-35B 32-token sweep all k=1..4 ids
  identical to off, decode 2.659 s off -> 1.372 s (k1) / 1.707 s (k2); 128-token
  sweep identical ids, 7.345 s off -> 4.470 s (k1) / 4.238 s (k2) / 4.508 s (k3);
  full 262,144-context load with k=1 auto cache 5,031 MiB, `q35m_mtp_vram_mib=1116`,
  answers `4`; Ornith and Tiel companion attach produced identical 8-token ids.
- Final full rebuild after these changes (`cmake --build build/rdna2-dev -j 8`,
  all targets linked); `gguf_formats`, `paged_multi` and PTQ1 gates re-run at exit 0;
  auto-discovery check (no `MTP_FILE`, `MTP_TOKENS=1`) attached the head with
  identical 8-token output.
- `test_inkling2_rot_kv`: full + sliding ring-wrap ROT k4v4/k4v8/k8v4/k8v8 vs
  FP16 attention PASS (full max_abs 0.1204/0.01329/0.1216/0.005386 at mag
  1.056; sliding 0.06947/0.01159/0.07169/0.004411 at mag 0.79). Inkling2
  1,048,576 ROT4 load: auto cache 2,038 MiB, `kv_bytes=9,754,705,920`,
  coherent `The user` ids matching the 1K run's first 4 ids; 1,024 ROT4/ROT8
  ids identical to BF16 (`The user wants a short story`).
- `kv_rot 2/2` attention max_abs=0.8008 mag=1.633 PASS; `kv_rot_stream`
  2/2, 4/4, 4/8, 8/4, 8/8 chunked host parity `max_abs=0 slice_abs=0` PASS.
  Qwen3-Coder-53B 262,144 ROT2 flat loads with auto cache 4,554 MiB,
  `kv_bytes=7,046,430,720`, ids `334 785 9565 594` matching 1K ROT2; ROT4 +
  KV_HOST at 262,144 loads with `kv_host_bytes=12,683,575,296`, cache 11,248
  MiB, host cache 18,621 MiB and identical 8 ids to flat 1K ROT4. K2 at
  524,288 loads with ROT4 + KV_HOST (`kv_host_bytes=28,991,029,248`, host
  cache 3,070 MiB) and ROT2 + KV_HOST (`kv_host_bytes=16,106,127,360`, host
  cache 15,255 MiB), output ids matching their 1K flat runs.
- Final full rebuild after ROT2/host-KV (`cmake --build build/rdna2-dev -j 8`,
  exit 0, all targets linked); `gguf_formats` (including `kv_rot_stream`),
  `paged_multi` and PTQ1 gates re-run at exit 0 (`scores -6.73554707
  -12.9865961`, `next_after_three=0`).
- Embedded Qwen35-MoE MTP block: Tiel embedded (`q35m_mtp_embedded=1`) and
  Qwen3.5 companion auto-discovery both load with identical output ids to off
  across 32-token k=1..3 sweeps (Tiel embedded: decode 1.354 s off -> 1.324 s
  k=1 / 1.428 s k=2 / 1.660 s k=3; accepted/verified 31/44, 31/57, 31/75;
  Qwen3.5: off 1.754 s -> 1.363 s k=1, 31/32 accepted/verified). Tiel at
  `max_context=262144` with embedded k=1 loads (cache 4,681 MiB,
  `q35m_mtp_vram_mib=1466`, `kv_bytes=5,434,572,800`) and answers `4`.
  `MTP_FILE=E:\qwen35moe-mtp.gguf` still selects the companion
  (`q35m_mtp_embedded=0`) with identical ids. Final full rebuild exit 0 and
  all three gates re-run at exit 0 (`scores -6.73554707 -12.9865961`,
  `next_after_three=0`).
- Ornith-1.5-122B (`E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf`, 40 GB, 48 layers,
  hidden 3072, 64 GDN value heads, 12 attention layers): first load verified;
  1K context runs coherent `# The Cat Who` (ids `2 561 16847 10166`); declared
  `max_context=262144` with ROT4 answers `4` (auto cache 9,526 MiB,
  `kv_bytes=1,968,242,688`); embedded `blk.48` MTP block (including 2-D
  `[3072,1]` `ffn_gate_inp_shexp`) attaches (`q35m_mtp_embedded=1`,
  `q35m_mtp_vram_mib=2748` at 1K / `2890` at 262K) and answers `4` at 262,144.
  16-token cat sweep: off `3.009 s` -> k=1 `2.643 s` / k=2 `2.818 s` / k=3
  `3.152 s`, accepted/verified `14/24, 14/29, 14/37`, all 16 ids identical to
  off. Final rebuild and all three gates re-run at exit 0.
- Ornith-1.5-122B DFlash2 attach (`E:\Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` /
  `E:\Ornith-1.5-122B-DFlash2-Q2_0.gguf`, `MTP_FILE` + `MTP_TOKENS=1..7`):
  `test_dflash2_ops` PASS (conv2 e0=1.49e-08 / e1=5.96e-08, top16 exact,
  selector id=19 edge=-87751.60156, Q2_0 selector id=31 edge=2.44339,
  attention max_abs=5.96e-08 mag=0.266). Q4_K_M 16-token cat sweep off
  2.080 s vs k=1 2.433 s / k=2 2.746 s / k=3 2.960 s / k=4 3.198 s; all 16
  ids identical to off; spec batches=11, verified 22/32/41/49, accepted 14
  (`q35m_df2_vram_mib=791`, cache 9,432 MiB). Q2_0 now attaches too: same 16
  ids (`spec_batches=15 spec_verified=44 spec_accepted=15`,
  `q35m_df2_vram_mib=526`); 16-token decode 5.35 s vs off 3.64 s sequential.
  Declared 262,144 ROT4 + Q4_K_M loads/runs (`kv_bytes=1,968,242,688`, cache
  8,734 MiB); Q2_0 loads/runs at 262,144 ROT4 too (cache 8,999 MiB, answer
  `4` id 19). Both are slower than off on this host-cache 122B target; opt-in
  default off. Host-cache budgets re-run:
  Qwen3.8 16/30/40 GiB all emit identical ids (`33 1820 ... 7993`), cold/warm
  steps 4.05/30.37, 7.77/34.83, 8.70/35.00; Qwen4 32-token identical ids
  across all three, 16 GiB 50.56 warm steps vs 30/40 GiB 51.53/51.23 (all
  10,240 slots fit at 19,540 MiB).
- DeepSeek-V4-Flash-K160-REAP MTP attach: `test_ds4_mtp_ops` PASS
  (`ds4_mtp_add_stream max_abs=0 exact=1`). `prepare_deepseek4_mtp` validates
  the 32-tensor preview NextN layout and reserves
  `ds4_mtp_vram_mib=1306` (10,224 -> 8,917 MiB cache at 1K; 7,773 MiB at 1M).
  Prime prompt 16 tokens, runs=2: off decode 4.13589 / 1.75026 s, k=1
  3.51485 / 1.75724 s, k=2 3.91919 / 2.10790 s, k=3 4.37440 / 2.48939 s; all
  emitted the same ids `20 223 21 223 23 223 25 223 779 223 907 223 1002 223
  511 223`. k=1 totals over 2 runs `spec_batches=16 spec_verified=32
  spec_accepted=28` (first draft 6/8 accepted per run); k=2/k=3 added verified
  rows with no added accepted tokens. Auto-discovery (no `MTP_FILE`,
  `MTP_TOKENS=1`) attached `ds4_mtp=1 ds4_mtp_active=1
  ds4_mtp_vram_mib=1306` with the same ids. Declared 1,048,576 context + MTP
  k=1 loads/runs (cache 7,773 MiB, `kv_bytes=2,024,992,768`, workspace
  133,784,576 B) and answers `4` (id 22). Unfavorable: k=1 neutral warm vs
  target-only off, k>=2 slower; target-only greedy outputs flip close calls
  across runs on the creative cat prompt even without drafter; default off.
- Full rebuild after DeepSeek4 MTP/auto-discovery changes exit 0;
  `gguf_formats` (including `ds4_mtp_add_stream`), `paged_multi` and PTQ1
  gates exit 0.
- Model sweep earlier in cycle (sequential): Ternary-Bonsai 2B/27B PTQ1/PQ2/
  Abliterated-PTQ1-MTP, Llama-3.2-1B, MiniCPM5-2B, caden-sql, camne,
  smolcode, Bitnet-SmolLM-135M Q3_K/Q8_0, bitnet-b1.58-2B-TQ2, TinyLlama-15M,
  Tiny-Moe, qwen35moe (Qwen3.5-35B, Tiel-Coder-35B-MTP-APEX, Ornith-35B,
  Ornith-1.5-122B), qwen35 dense 27B, qwen4exp (Whittle-Next-27B, Qwen3.8,
  Qwen4-35B), qwen3moe 53B, deepseek2 (GLM-4.7, DeepSeek-Coder-V2-Lite),
  deepseek4, deepseek41 (6 shards), k2-horizon, inkling2_loop (UD-Q2_K_XL,
  IQ2_M, GSQ-RCO-IQ3_S, Deckard4), Laguna (+ DFlash attach), plus the TQ1/TQ2
  diagnostics above.
- Inkling2 DSpark attach (`E:\dspark-Inkling-2-Mini-Q8_0.gguf` /
  `-BF16.gguf`): `test_inkling2_dspark_ops` PASS (candidates rows=2
  vocab=600 count=128; attention full max_abs=1.192e-07 mag=0.528, sliding
  ring max_abs=1.49e-07 mag=0.5632). 48-token cat sweep k=1..7 all 48 ids
  identical to off; k=1 decode 2.743 s vs 3.239 s off, k2/3 ~3.17 s, k4 3.53 s,
  k7 4.39 s; `ink_ds_vram_mib=525`. BF16 explicit override k=3 works with
  identical ids (`759` MiB). At declared 262,144 with ROT4 target KV
  2,506,948,608 B + DSpark k=1/2: cache 7,392/7,529 MiB, 16 ids identical to
  off, decode 0.854 s vs 1.014 s, `ink_ds_vram_mib=1557`. At declared
  1,048,576 ROT4 with DSpark Q8_0 k=1: host-backed full-layer draft KV
  (`ink_ds_host_kv_mib=4097`, zero-copy mapped pinned), `ink_ds_vram_mib=532`,
  cache 1,505 MiB, `kv_bytes=9,754,705,920`; 16-token cat ids identical to off
  (`200001 200008 371 150409 ... 150744`), decode 1.52199 s vs 1.62815 s off;
  262,144 stays VRAM-only (`ink_ds_host_kv_mib=0`). Full rebuild exit 0;
  `gguf_formats`, `paged_multi` and PTQ1 gates exit 0
  (`scores -6.73554707 -12.9865961`, `next_after_three=0`).

## 5. Remaining blockers / known gaps

- Standalone companion artifacts still cannot be used as targets:
  - Gemma4 DFlash/MTP (`tokenizer.ggml.model=gemma4` unsupported; no Gemma4
    target artifact on disk).
  - `DeepSeek-V4-Flash-...REAP-MTP...gguf` (deepseek4-dspark) is now supported
    as the preview NextN companion (section 1.12); companion layouts with
    Markov/confidence tensors or multiple stages are still rejected.
  - `qwen-tq1-fixed.gguf`, `qwen-tq2-fixed.gguf` missing tokenizer metadata;
    TQ1 artifacts themselves are misquantized as diagnosed above.
- Ornith-1.5-122B DFlash2 (`Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` and
  `-Q2_0.gguf`) attaches opt-in with explicit `MTP_FILE`/`MTP_TOKENS`
  (section 1.11): both codebook formats (Q4_K 144 B/row and Q2_0 72 B/row)
  attach with ids identical to off on the tested 16-token prompt; declared
  262,144 ROT4 load/run works (`q35m_df2_vram_mib=791` Q4_K / `526` Q2_0).
  Performance limit: on this 40 GB host-cache MoE target, verifying K+1 rows
  per batch costs more than the few accepted drafts save, so k=1..4 are slower
  than off for short prompts (Q4_K 2.08 s off vs 2.43/2.75/2.96/3.20 s; Q2_0
  5.35 s vs 3.64 s in its sequential pair); it remains opt-in default off.
  Adaptive draft counts/confidence gating would be needed before enabling by
  default. Explicit `MTP_FILE` leaves the existing embedded `blk.48` MTP
  default on Ornith unchanged when unset.
- DeepSeek-V4-Flash-K160-REAP MTP (`DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf`)
  attaches opt-in by auto-discovery next to the target or explicit `MTP_FILE`
  + `MTP_TOKENS` (section 1.12, `ds4_mtp_vram_mib=1306`): ids match off on the
  wide-margin prime prompt; k=1 cold 3.51 vs 4.14 s decode and warm 1.757 vs
  1.750 s target-only off; k=2/3 slower because only the first draft (75%) is
  accepted and the chained second draft repeats the previous number. The
  preview payload has no Markov/confidence heads; full B=5 DSpark block
  drafting and adaptive depth are not implemented. Target-only greedy outputs
  themselves flip close-call tokens run-to-run on the creative cat prompt; this
  is disclosed rather than hidden in id-equality claims.
- Inkling2 DSpark (`dspark-Inkling-2-Mini-Q8_0.gguf` / `-BF16.gguf`) now
  attaches opt-in (section 1.10): k=1 improves 48-token decode 15% (3.239 ->
  2.743 s) with 53% draft acceptance, k=2..7 add more verified rows with lower
  marginal gain and k>=4 are slower; all tested ids identical to off. At
  declared 262,144 ROT4, DSpark k=2 gives 16% decode improvement and fits
  (`ink_ds_vram_mib=1557`, cache 7,392 MiB). At declared 1,048,576 ROT4,
  DSpark now loads/runs with full-layer draft KV host-backed in mapped pinned
  memory (`ink_ds_host_kv_mib=4097`, `ink_ds_vram_mib=532`, VRAM cache
  1,505 MiB; pinned bytes are subtracted from the host expert-cache budget);
  16-token ids identical to off, decode 1.522 s vs 1.628 s off. Limit kept
  visible: this uses ~4 GiB extra host RAM and long-active-context draft
  attention over host KV is PCIe-bound/unmeasured; 262,144 stays VRAM-only.
  BF16 companion matrices run with FP32 activation kernels (not BF16-rounded
  activations), a small draft-only difference verified away by the target.
- Qwen35-MoE MTP now attaches for all three `qwen35moe` targets on disk:
  Qwen3.5-35B and Ornith-1.5-35B use the companion `qwen35moe-mtp.gguf`
  (block_count 40, no embedded block), while Tiel-Coder-35B-MTP-APEX loads its
  own embedded Q8_0 `blk.40` nextn block automatically (section 1.7) and still
  accepts an explicit companion override. Remaining limits: the embedded Q8_0
  MTP MoE draft step is relatively expensive (Tiel 32-token decode 1.324 s k=1
  vs 1.354 s off, k=2/3 slower) with modest draft acceptance (9/22 drafts at
  k=1); no streaming of an embedded MTP expert bank was needed for this block
  (~0.9 GB resident) and none is implemented for larger embedded heads.
- Qwen4 sparse QSA supports flat INT8 and every flat quantized `KV_ROT_MODE`
  (ROT 2/4/8 and hybrids, NVFP4, FlagRot, FlagRot-QW, QJL, SAW-INT4, KVLinC,
  KVLinC-QJL), and paged KV supports the ROT 2/4/8 + hybrid family in packed
  4 KiB slots (`tpp=7` at Qwen4 geometry) for both host-backed eviction and lazy
  slab tables; paged INT8 and non-ROT quantized paged modes remain rejected.
  Qwen4 at 1M fits flat VRAM with ROT4/NVFP4/FlagRot (auto cache 4,149 MiB,
  7.45 GB KV+state), ROT2 (6,706 MiB, 4.76 GB), KVLinC (7,026 MiB, 4.43 GB), or
  KVLinC-QJL (6,307 MiB, 5.19 GB); paged ROT4 uses a 16 MiB pool with auto
  cache 9,876 MiB and ~6.14 GB worst-case host backing, matches flat ROT4 ids
  on a 3,227-token prompt at 1M with 19,167 evictions and 18.0 MiB pinned host
  KV, and answers `4` under 16/30/40 GiB explicit host caches. BF16 remains the
  default flat mode; BF16 host-backed paging remains available (21.5 GB host
  KV worst case).
- Qwen3moe and K2 now reach their declared maxima with opt-in modes (section
  1.9): Qwen3moe 262,144 flat ROT2 (7.05 GB KV) or ROT4 + KV_HOST (12.68 GB
  host KV), and K2 524,288 ROT4/ROT2 + KV_HOST (29.0 / 16.1 GB host KV).
  Limits kept visible: ROT2 changes greedy outputs (lossy, opt-in), host KV
  streams through pageable memory and at full 524K context is bandwidth-bound
  (short prompts only measured), K2 ROT4 host KV leaves only ~3 GiB automatic
  pinned host expert cache on a 48 GB machine, and BF16 remains the default
  (flat BF16 limits stay ~32K K2 / ~131K Qwen3moe). Inkling2 reaches its
  declared 1,048,576 with opt-in ROT4 (section 1.8); default BF16 reaches ~333K.
- Runtime remains single-sequence via the public API except the explicit
  multi-sequence paths (`max_sequences > 1`) for Laguna/Qwen4; no pipeline
  stages, serving, vision tower, or loop adapters in this RDNA2 tree.

## 6. Reproduction

```powershell
cd C:\Users\rr\Desktop\RocmInfer\ninfer-latest
cmake --build build/rdna2-dev -j 8
$env:HSA_OVERRIDE_GFX_VERSION='10.3.1'
$bin = "build\rdna2-dev\bin\ninfer_rdna2_test_smoke.exe"

# default Qwen3.8 warm 32-token story
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='1024'; $env:NINFER_RDNA2_RUNS='2'
& $bin 'E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf' 'Write a short story about a cat.' 32

# Qwen3.8 15K prompt through prompt file (max_context 65536)
$env:NINFER_RDNA2_MAX_CONTEXT='65536'; $env:NINFER_RDNA2_CHUNK='512'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\long_prompt_16k.txt'
& $bin 'E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf' ignored 4

# Qwen3.8 full context
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_CHUNK='64'
Remove-Item Env:NINFER_RDNA2_PROMPT_FILE
& $bin 'E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf' 'What is 2+2? Answer with one number.' 2

# Qwen4 default (MTP off) and MTP opt-in
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='512'; $env:NINFER_RDNA2_RUNS='2'
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'Write a short story about a cat.' 32
$env:NINFER_RDNA2_MTP_TOKENS='2'
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'Write a short story about a cat.' 32

# Qwen4 full 1M context with host-backed paged KV
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_KV_POOL_MIB='64'
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'What is 2+2? Answer with one number.' 2

# GLM full 202752 context (auto cache)
$env:NINFER_RDNA2_MAX_CONTEXT='202752'; $env:NINFER_RDNA2_CHUNK='64'
Remove-Item Env:NINFER_RDNA2_KV_POOL_MIB
& $bin 'E:\GLM-4.7-Flash-Q4_K_M.gguf' 'What is 2+2? Answer with one number.' 2

# DeepSeek-V4-Flash MTP companion (auto-discovered *MTP*.gguf next to target, or MTP_FILE)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='2'
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MTP_TOKENS='1'
& $bin 'E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf' 'What are the first ten prime numbers? Reply with only the numbers separated by spaces.' 16
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_RUNS='1'
& $bin 'E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf' 'What is 2+2? Answer with one number.' 3
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue

# host-cache budget comparisons
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='256'; $env:NINFER_RDNA2_RUNS='2'
foreach ($h in '16000','30000','40000') {
  $env:NINFER_RDNA2_HOST_CACHE_MIB = $h
  & $bin 'E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf' 'Write a short story about a cat.' 8
}

# DeepSeek-V4.1 Decoder SWA Bounded Replay (opt-in) on the 3,294-token needle prompt
$env:NINFER_RDNA2_MAX_CONTEXT='4096'; $env:NINFER_RDNA2_CHUNK='64'
$env:NINFER_RDNA2_CACHE_MIB='2048'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\ds41_needle.txt'
$ds41='C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf'
Remove-Item Env:NINFER_RDNA2_DS41_REPLAY -ErrorAction SilentlyContinue
& $bin $ds41 ignored 12
$env:NINFER_RDNA2_DS41_REPLAY='1'
& $bin $ds41 ignored 12

# Qwen4 full 1M context with flat ROT4 sparse-QSA KV (opt-in, no host paging)
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_CHUNK='64'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'
Remove-Item Env:NINFER_RDNA2_KV_POOL_MIB -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_PROMPT_FILE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_CACHE_MIB -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_HOST_CACHE_MIB -ErrorAction SilentlyContinue
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'What is 2+2? Answer with one number.' 2

# Qwen4 paged ROT4 host-backed eviction at declared 1M, explicit host-cache budgets
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'; $env:NINFER_RDNA2_KV_POOL_MIB='16'
Remove-Item Env:NINFER_RDNA2_PROMPT_FILE -ErrorAction SilentlyContinue
foreach ($hb in '16000','30000','40000') {
  $env:NINFER_RDNA2_HOST_CACHE_MIB=$hb
  & $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'What is 2+2? Answer with one number.' 2
}
# eviction/long-prompt check against flat ROT4 ids (3,227-token prompt at 1M)
Remove-Item Env:NINFER_RDNA2_HOST_CACHE_MIB
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\q4_sparse_prompt_3200.txt'
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
# lazy slab paged ROT4 without a pool
Remove-Item Env:NINFER_RDNA2_KV_POOL_MIB
$env:NINFER_RDNA2_KV_PAGED='1'; $env:NINFER_RDNA2_MAX_CONTEXT='4096'
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\q4_sparse_prompt.txt'
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
Remove-Item Env:NINFER_RDNA2_KV_PAGED -ErrorAction SilentlyContinue

# Qwen4 sparse path with ~557-token prompt at 4096 (ROT4 and INT8)
$env:NINFER_RDNA2_MAX_CONTEXT='4096'
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\q4_sparse_prompt.txt'
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE
$env:NINFER_RDNA2_KV_INT8='1'
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
Remove-Item Env:NINFER_RDNA2_KV_INT8
# every flat quantized sparse-QSA codec at 4096 on the 557-token prompt
foreach ($m in 'rot2','nvfp4','flagrot','flagrot-qw','qjl','saw','kvlinc','kvlinc-qjl') {
  $env:NINFER_RDNA2_KV_ROT_MODE=$m
  & $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
}

# Qwen35-MoE companion MTP head (auto-discovered next to the model; opt-in)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
Remove-Item Env:NINFER_RDNA2_PROMPT_FILE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_CACHE_MIB -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_HOST_CACHE_MIB -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MTP_TOKENS='2'
& $bin 'E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf' 'Write a short story about a cat.' 32
# full declared context with MTP attached
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_MTP_TOKENS='1'
& $bin 'E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf' 'What is 2+2? Answer with one number.' 2
# Tiel-Coder embedded nextn MTP block (auto when no MTP_FILE; q35m_mtp_embedded=1)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_MTP_TOKENS='1'
& $bin 'E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf' 'Write a short story about a cat.' 32
$env:NINFER_RDNA2_MAX_CONTEXT='262144'
& $bin 'E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf' 'What is 2+2? Answer with one number.' 2
# explicit companion override still selects qwen35moe-mtp.gguf (embedded=0)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_MTP_TOKENS='1'
$env:NINFER_RDNA2_MTP_FILE='E:\qwen35moe-mtp.gguf'
& $bin 'E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf' 'Write a short story about a cat.' 8
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue

# Ornith-1.5-122B: declared 262,144 with ROT4 and embedded MTP k=1, or 1K sweep
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_MTP_TOKENS='1'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'
& $bin 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'What is 2+2? Answer with one number.' 2
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MAX_CONTEXT='1024'
& $bin 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'Write a short story about a cat.' 16
$env:NINFER_RDNA2_MTP_TOKENS='1'
& $bin 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'Write a short story about a cat.' 16
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue

# Inkling2 full declared 1,048,576 context with opt-in ROT4 KV
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'
& $bin 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 4
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue

# Ornith-1.5-122B DFlash2 opt-in drafter (explicit companion; embedded MTP remains default)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_MTP_FILE='E:\Ornith-1.5-122B-DFlash2-Q4_K_M.gguf'
$env:NINFER_RDNA2_MTP_TOKENS='1'
& $bin 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'Write a short story about a cat.' 16
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_KV_ROT_MODE='rot4'
& $bin 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'What is 2+2? Answer with one number.' 2
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue

# Inkling2 DSpark drafter (auto-discovers dspark-Inkling-2-Mini-Q8_0.gguf next to target)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_MTP_TOKENS='1'
& $bin 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 48
$env:NINFER_RDNA2_MTP_FILE='E:\dspark-Inkling-2-Mini-BF16.gguf'; $env:NINFER_RDNA2_MTP_TOKENS='3'
& $bin 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 24
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_KV_ROT_MODE='rot4'; $env:NINFER_RDNA2_MTP_TOKENS='2'
& $bin 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 16
# 1,048,576 ROT4 with DSpark k=1, full-layer draft KV host-backed (4097 MiB)
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_MTP_TOKENS='1'
& $bin 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 16
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue

# Qwen3-Coder-53B declared 262,144: flat ROT2, or ROT4 + host-backed KV
Remove-Item Env:NINFER_RDNA2_KV_HOST -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_KV_ROT_MODE='rot2'
& $bin 'C:\models\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf' 'Write a short story about a cat.' 8
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'; $env:NINFER_RDNA2_KV_HOST='1'
& $bin 'C:\models\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf' 'Write a short story about a cat.' 8

# K2-Horizon declared 524,288 with host-backed ROT KV (ROT4 or ROT2)
$env:NINFER_RDNA2_MAX_CONTEXT='524288'; $env:NINFER_RDNA2_KV_HOST='1'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'
& $bin 'E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf' 'Write a short story about a cat.' 8
$env:NINFER_RDNA2_KV_ROT_MODE='rot2'
& $bin 'E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf' 'Write a short story about a cat.' 8
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_KV_HOST -ErrorAction SilentlyContinue

# gates
.\build\rdna2-dev\bin\ninfer_rdna2_test_gguf_formats.exe
.\build\rdna2-dev\bin\ninfer_rdna2_test_paged_multi.exe
.\build\rdna2-dev\bin\ninfer_rdna2_test_e2e.exe 'E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf' scores
```

## 7. 2026-12-21 synthetic verification: Gemma 4 and Flint text runtimes

Real target artifacts for the two families are not on E:/C: (Gemma 4 26B-A4B
QAT is 14.44 GB and the host link delivered only ~0.2-0.3 MB/s; Flint
UD-Q4_K_XL is ~23.4 GB), so this cycle verified the new GGUF runtimes against
independent FP64/NumPy oracles in `infer-all-RDNA/tools/reference/` using
deterministic synthetic GGUFs (Q8_0 matrices, F32 vectors, tokenizer metadata).

- Gemma 4 (`gemma4`) synthetic MoE, 4 layers (3 sliding + 1 full K=V), 4
  experts top-2, window 4, proportional RoPE (`rope_freqs.weight`):
  - `test_smoke` prompt `"ab"` (2 prompt tokens, 4 outputs): output ids
    `12 12 26 26` identical to reference; first-position top-5
    `12(2.8380) 26(2.6934) 15(2.4805) 17(2.3819) 1(2.2569)` vs reference
    `12(2.839584) 26(2.701289) 15(2.486439) 17(2.38553) 1(2.259493)`.
  - `chunk=2`, prompt `"ababab"` (4 tokens, 2 chunks): output `26 26 26 26`
    matches reference.
  - Gemma 4 dense synthetic (4 layers, same attention mix): prompt `"ab"`
    output `12 12 12 12` matches reference; first top-5 `12(4.1979)
    2(2.6866) 5(2.4538) 13(2.3215) 17(1.5786)` vs reference `12(4.199032)
    2(2.686601) 5(2.455037) 13(2.317574) 17(1.580315)`; `chunk=2`, 6-token
    prompt `"ababababab"` output `12 12 12 12` matches reference.
- Flint (`flint`) synthetic, 3 layers (dense full no-rope, MoE sliding + RoPE,
  MoE full no-rope), 4 heads / 2 KV x 8, 4 experts top-2 + shared expert,
  BF16 router, attention sinks, window 4, Q8_0 token/output heads:
  - prompt `"ab"` (1 prompt token): output `29 29 29 29` matches reference;
    first top-5 `29(2.7604) 27(2.6142) 23(1.4743) 1(1.4414) 24(1.4066)` vs
    reference `29(2.756668) 27(2.61116) 23(1.477119) 1(1.441993) 24(1.411586)`.
  - `chunk=2`, prompt `"ababab"` (3 tokens): output `29 29 29 29` matches
    reference.
- New `ninfer_rdna2_test_families.exe`: `gelu_tanh_mul` max_abs 4.446e-07,
  `scale_inplace` 5.96e-08, `scale_cols` 4.172e-07, `softcap` 1.742e-07,
  `attention_gqa_sink` max_abs 7.547e-08; `test.families.result=PASS`, exit 0.
- Gates after Gemma 4/Flint changes (sequential on RX 6700 XT): build exit 0;
  `ninfer_rdna2_test_gguf_formats.exe` exit 0; `ninfer_rdna2_test_paged_multi.exe`
  exit 0; `ninfer_rdna2_test_e2e.exe E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf scores`
  exit 0 with `scores -6.73554707 -12.9865961`, `next_after_three=0`;
  `git diff --check` exit 0.
- Pending evidence: real Gemma 4 and Flint artifact load/prefill/decode/score,
  benchmark numbers, and declared-context tests. Synthetic GGUFs were in a
  temporary directory and are not targets on E:/C:.

### 7.1 Opt-in MoE top-k cap (`NINFER_RDNA2_MOE_K`)

Implemented `moe_topk_override` (Veltra `--moe-k` analog) in the GGUF runtime
for Qwen4exp, Qwen35-MoE, Qwen3-MoE, Laguna, K2, DeepSeek2, Gemma4 and Flint:
a positive env value smaller than the artifact's top-k selects only that many
highest-probability experts and the existing route kernels renormalize the
selected weights. Default unset is unchanged/lossless.

- Qwen4-35B-A3B (`E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf`,
  cat prompt 31 tok / 32 out, `max_context=1024`, `chunk=1024`, `RUNS=2`,
  warm run 2, sequential):
  - off: prefill 122.33 tok/s, decode 0.605395 s / 52.858 tool tok/s; ids
    reference from prior cycle (`2 561 12735 40132 271 44 755 11136 ...`)
  - `NINFER_RDNA2_MOE_K=6`: prefill 161.99 tok/s, decode 0.582343 s / 54.95
    tool tok/s; ids diverge at output token 7 (`... 271 44 8878 13293 ...`).
  - `NINFER_RDNA2_MOE_K=4`: prefill 176.78 tok/s, decode 0.566204 s / 56.52
    tool tok/s; ids diverge at output token 5 (`... 271 11718 9997 ...`).
  - This is lossy and opt-in (default off); decode gain is modest (~4-7% on
    this card), prefill gain larger. Synthetic Gemma4/Flint `top_k=1` runs
    confirmed the override path (exit 0; ids changed as expected).

## 8. 2026-12-21 Hy4-Flash (`hy_v4_flash`) text runtime

No Hy4-Flash GGUF is present on E:/C: (the dondon Q2_K_M release is ~56 GB
plus ~36 GB Engram table, and download throughput is ~0.2-2 MB/s), so this
cycle implemented and synthetic-verified the `hy_v4_flash` runtime on RX 6700 XT
against an independent FP64 reference (`tools/reference/hy4_flash.py`) and a
BF16-KV-rounded copy of it.

- **Implementation**: `init_hy4` / `hy4_forward_chunk` / `hy4_logits_rows`
  (`src/rdna2/runtime/gguf_runtime.cpp`), new native kernels
  (`src/rdna2/ops/hy4_kernels.h`, `src/rdna2/ops/hy4_ops.hip`): iHC gates /
  collapse+norm / post, Engram lookup-norm / residual update, clamped SwiGLU,
  absorbed MLA BF16 latent-cache attention with per-head sinks (ring-window
  and sparse-pick modes), k-pool indexer pool/tail/scores/radix top-k select.
  Loader covers per-layer heads, sliding-window vs sparse layers, interleaved
  partial RoPE, split/mixed GGUF shards/tables, Q4_0/IQ4_NL/Q8_0 Engram table,
  leading dense layer, latent MoE + shared expert, and context-budget reserve
  for BF16 KV + F32 pooled/tail indexer + score/pick buffers.
- **Synthetic fixture**: 3 layers (2 sparse MLA + 1 SWA), hidden 256, 4 query
  heads / 8 SWA heads, kv_lora 64, qk 64 (nope 32 + rope 32), v 64, 4 experts
  top-2 (latent 128), Engram layer 1 (4 columns, head 32, Q4_0 table), window
  16, indexer heads 4 dim 64 kpool 4 top-k 8 (n_picks=1), Q8_0 matrices, BF16
  output head, llama test tokenizer. Fixture and logs are temporary under
  `%TEMP%\opencode`; not targets on E:/C:.
- **Measured parity** (sequential on RX 6700 XT, `HSA_OVERRIDE_GFX_VERSION=10.3.1`):
  - Prompt `ab` (2 tokens, `max_context=64`, chunk 8, 4 outputs):
    `output_ids: 3 407 335 493` exact match to the FP64 reference; first top-5
    runtime `3(1.0182) 414(0.8865) 345(0.7943) 303(0.7897) 407(0.7575)` vs
    FP64 `3(1.014727) 414(0.885703) 345(0.795216) 303(0.793302) 407(0.753315)`.
  - Prompt `ababab` (6 tokens): `output_ids: 329 393 401 369` with both
    `CHUNK=2` and `CHUNK=8`. The sparse indexer/tail path at qpos 8 matches the
    BF16-KV-rounded reference top-5 exactly (`369(0.7983) 114(0.7891)
    319(0.7753) 311(0.7685) 151(0.7647)`); FP64 reference differs because its
    top margins flip with exact-KV vs BF16-KV rounding. (Caught and fixed a
    tail-ring write race at multi-token chunks: `indexer_tail_write_f32` now
    writes each slot once with the latest token.)
  - 24-token prompt (`ab`×12, crosses the 16-token SWA window), chunk 8,
    3 outputs: `output_ids: 355 96 122`; first top-5 `355(0.8648) 206(0.7958)
    445(0.7628) 211(0.7437) 181(0.7036)` vs BF16 reference `355(0.8632)
    206(0.7917) 445(0.7567) 211(0.7467) ...`.
  - `max_context=4096`, chunk 8, `RUNS=2`: both runs output `3 407`;
    startup report `kv_bytes=1622016`, `workspace_bytes=17176768`,
    `vram_weight_cache_mib=10222` (automatic reserve grew by 2 MiB vs the
    10224 MiB seen at max_context=64).
- **Permanent oracle tests** in `ninfer_rdna2_test_families.exe`: 14 Hy4 checks
  all PASS — iHC pre/post gates max_abs 3.295e-08 / 1.499e-07, collapse
  3.255e-07, post 3.53e-07, clamped SwiGLU 2.78e-07, Engram lookup-norm
  1.875e-07, Engram apply 2.549e-07, MLA ring-window 6.922e-08, MLA sparse
  picks 5.269e-08, indexer tail latest iv/ig max_abs=0, pool+RoPE 3.188e-07,
  scores 1.574e-07, select `[1 0 0 1]` exact.
- **Gates after Hy4 changes**: build exit 0; `test_families` exit 0;
  `test_gguf_formats` exit 0; `test_paged_multi` exit 0; PTQ1 gate
  `scores -6.73554707 -12.9865961`, `next_after_three=0`; `git diff --check`
  exit 0.
- **Pending**: real Hy4 artifact load/prefill/decode/score and tokenizer
  dialect; BF16-only KV (no paged/quantized/host-backed KV); 1M-context latent
  KV (~12 sparse layers × 576 BF16 values/token) exceeds 12 GB VRAM without
  host-backed KV; per-head MLA projections and indexer selection need batched
  GPU kernels; single-sequence only, no serving/TP/prefix cache.


### 8.1 Host-backed sparse Hy4 KV and batched MLA/indexer optimizations

Added to the `hy_v4_flash` runtime on the RX 6700 XT:

- **Host-backed sparse latent KV** (`NINFER_RDNA2_KV_HOST=1`):
  sparse-layer BF16 `[kv_lora, k_pe]` rows live in pageable host memory
  (`hy4_host_kv_bytes`; ~13.5 GiB for 12 sparse layers at real 1,048,576
  geometry), SWA layers remain in VRAM ring caches, and each sparse
  layer/chunk stages early causal rows + unique selected complete `kpool`
  blocks + per-token tail rows into a reusable device cache for the new
  `mla_attention_staged_f32` kernel. Automatic VRAM context reserve excludes
  sparse KV and includes staging; configured host-cache budget subtracts
  `hy4_host_kv_bytes` (new report field `host_cache_budget_cfg_mib`).
- **Batched pinned MLA projections**: when `attn_k_b`/`attn_v_b` are pinned,
  Q absorption uses `mla_absorb_wk_f32` across all heads in one launch and
  V projection uses the new `mla_v_batched_f32` kernel across all heads/tokens
  in one launch (scalar per-head `linear` fallback preserved for unpinned or
  unsupported weight types). Counters on the synthetic 3-layer model
  (prefill + decode) report `hy4_q_fast=6 hy4_v_fast=6`, slow=0.
- **Indexer score kernel**: each warp now loads its pooled row once into
  registers and reuses it across all indexer heads instead of rereading the
  row per head (up to 16x less pooled bandwidth on the real 16-head indexer).
- **Synthetic 1,048,576-context parity** (`hy4_tiny.gguf`, 32-token prompt,
  `CHUNK=8`, 4 outputs, sequential normal then `KV_HOST=1`):
  - normal: `output_ids: 303 398 430 101`; first top-5
    `303(0.9070) 130(0.8195) 255(0.8168) 419(0.7672)`; startup
    `vram_weight_cache_mib=10728`, `kv_bytes=402702336`,
    `workspace_bytes=159755456`.
  - `KV_HOST=1`: same `output_ids` and identical top-5 values
    (`Compare-Object` diff_count=0); startup `vram_weight_cache_mib=11112`
    (+384 MiB VRAM cache), `kv_bytes=49152` (SWA ring only),
    `workspace_bytes=159770848`, `hy4_host_kv_bytes=402653184`.
  - Tiny prompt `ab` at `max_context=1048576`, `KV_HOST=1`:
    `output_ids: 3 407 335 493`, `prefill_s=0.212524`, `decode_s=0.003872`.
- **16/30/40 GiB host-budget accounting** (synthetic 1M context, `KV_HOST=1`,
  `NINFER_RDNA2_FORCE_HOST_CACHE=1` so configured host budget is retained):
  auto/16000/30000/40000 MiB inputs report `host_cache_budget_cfg_mib`
  `30336/15616/29616/39616` after subtracting the 384 MiB synthetic host KV;
  all four exit 0 with `output_ids: 3 407` (host cache slots capped at 8
  because the synthetic 2-layer ?4-expert set fits all experts).
- **New permanent oracle checks**: `hy4_mla_staged_host` max_abs 3.523e-08;
  `hy4_mla_v_batched_q8` max_abs 2.415e-05 (n=18); 16 Hy4 checks total, all
  PASS in `ninfer_rdna2_test_families.exe`.
- **Pending after this step**: real Hy4 artifact/tokenizer; quantized/paged KV
  codecs (host KV is BF16 only); overlapped/asynchronous host staging to
  remove one sync per sparse layer/chunk; batched unpinned MLA projection
  (pinned fast path exists); faster indexer selection (portable radix scan);
  async/GPU indexer top-k and prefix/serving/TP.


## 9. 2026-12-22 performance pass, KV matrix and declared-context verification

> Historical pass: section 10 records the later final pass (LooM + additional
> decode work: 1,533 tok/s warm prefill, ~127.8 tool decode, 8.066 ms/step
> device trace, 635 kernels/step; LooM opt-in). Section 9 numbers below remain
> as measured at that earlier point and are superseded by section 10.

Host: Windows 11 WDDM, RX 6700 XT 12 GB (gfx1031), Ryzen 5 5600X, 48 GB RAM,
driver 32.0.21045.29003, HIP runtime 71826491, `HSA_OVERRIDE_GFX_VERSION=10.3.1`,
High performance power plan active (`powercfg /setactive
8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`). All GPU jobs sequential. Build:
`cmake --build build/rdna2-dev -j 8` exit 0.

### 9.1 Changes made in this pass

- `src/rdna2/ops/ggml_ops.hip`:
  - `matmul_i8_tiled64_kernel` generalized to `<Type,TOKS>` with the existing
    64x64/256-thread tile and a new Q5_K 64x128/512-thread tile (two route/row
    warps share each token's activation staging; warp mapping keeps the old
    16-token x 2-row-group LDS bank pattern). The 64x128 tile is used only
    when `ceil(tokens/64)` is even and `Type == kQ5_K`; measured exact
    (`max_abs=0`) against 64x64 in the standalone probe and used at T=614.
  - New fused `gemma4_post_norms_kernel_fixed<ITERS>` +
    `gemma4_post_norms_f32`: post-FFN dense/moe RMSNorm pair, add+RMSNorm and
    layer-scale residual update in one launch (same per-element FP32 order as
    the unfused sequence; returns false for non-multiple-of-256 widths so the
    runtime falls back).
  - New fused `rmsnorm_qkv_heads_kernel_fixed<R>` +
    `rmsnorm_qkv_heads_f32` (Q/K/V per-head RMSNorm, V unweighted) and
    `gemma4_qkv_norm_rope_kernel<D>` + `gemma4_qkv_norm_rope_f32` (Q/K/V norms
    plus Q/K RoPE with one shared cos/sin table per token block).
  - `rmsnorm_heads_kernel` generic fallback accepts a null weight (unweighted).
  - Added unit coverage in `tests/rdna2/test_gguf_formats.cpp`
    (`test_gemma_fused_ops`) comparing `gemma4_post_norms_f32` (widths
    1024/2816) and `gemma4_qkv_norm_rope_f32` (D=256/512, qh=16, kvh=8)
    against the unfused sequences; `rmsnorm_qkv_heads_f32` vs three
    `rmsnorm_heads_f32` calls.
- `src/rdna2/runtime/gguf_runtime.cpp`: Gemma 4 attention now calls
  `gemma4_qkv_norm_rope_f32` (one launch replaces Q/K/V norm + RoPE), and MoE
  post-norms call `gemma4_post_norms_f32` with fallback to the old path.
- `src/rdna2/ops/ggml_kernels.h`: declarations for the new fused ops.

### 9.2 Headline measurements (Gemma 4 26B-A4B UD-Q2_K_XL)

Commands from `build/rdna2-dev/bin`:

```powershell
powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c
$env:HSA_OVERRIDE_GFX_VERSION='10.3.1'
$env:NINFER_RDNA2_DOT4='1'; $env:NINFER_RDNA2_MAX_CONTEXT='2048'
$env:NINFER_RDNA2_CHUNK='1024'; $env:NINFER_RDNA2_RUNS='5'
.\ninfer_rdna2_test_smoke.exe 'E:\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf' 'Hello' 9
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\pp_prompt.txt'
$env:NINFER_RDNA2_RUNS='3'
.\ninfer_rdna2_test_smoke.exe 'E:\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf' 'x' 1
```

| Metric | Before this pass (2026-12-22 start) | Final |
|---|---:|---:|
| Warm prefill, 614 tokens, device KV (`MAX_CONTEXT=2048`, `CHUNK=1024`, `DOT4=1`) | 0.4151 s = 1,479 tok/s | **0.4058 s = 1,513 tok/s** (run 2/3: 1,512.4/1,513.0; cold first run 0.632-0.635 s) |
| Warm decode, `Hello`, 9 output tokens / 8 steps, 8 warm runs | 0.0760 s/step batch = 118.4 tool / 105.2 steps tok/s | **median 0.0746-0.0752 s/8 steps = ~120.6 tool / 107.2 steps tok/s** (5-run set tool 121.26, 120.37, 119.69, 119.67, 119.71; final-binary 3-run set 121.53, 121.72, 120.88; combined median 120.63, range 119.7-121.7) |
| Decode output ids | `9259 236888 2088 740 564 1601 611 3124 236881` | identical |
| Prefill 614 output | `1509` | identical |
| `tests`/oracles | PASS | PASS (plus new fused post-norm/QKV-norm-RoPE exact checks) |

The prefill gain is +34 tok/s (+2.3%), decode +2.2 tok/s median tool (+2.6% at 120.6 vs 118.4; 8-run range 119.7-121.7). Both
targets (>2500 prefill, >140 decode) remain unmet; see section 9.6.

### 9.3 Device trace attribution (final pass)

Prefill 614 tokens, one traced run (`TRACE=...jsonl`; trace wall 0.638 s
cold, trace-off warm 0.4058 s; 404.0 ms device busy, 986 kernels):

| Kernel / op | Calls/run | Device ms/run |
|---|---:|---:|
| `matmul_i8_tiled64_kernel` (dense Q5_K/Q6_K/Q8_0) | 205 | 148.56 |
| — of which `linear.ggml` route Q5_K (tile 64x128) | 116 | 95.31 |
| — of which Q6_K (tile 64x64) | 58 | 38.00 |
| — of which Q8_0 (tile 64x64) | 31 | 17.62 |
| `grouped_moe_gate_up_geglu_i8_tiled_kernel` (IQ2_XS) | 29 | 128.02 |
| `grouped_moe_gate_up_geglu_r2_kernel` (layer 29 IQ3_XXS) | 1 | 10.99 |
| `grouped_moe_down_i8_tiled_kernel` (IQ4_NL) | 30 | 66.26 |
| `attention_gqa_prefill_kernel` + `kv_store_kernel` | 30+30 | 28.22 + 1.25 |
| `grouped_moe_reduce_kernel` | 30 | 3.96 |
| `matmul_tile4s_kernel` (F32 router) | 30 | 3.95 |
| `quantize_x_i8_kernel` | 264 | 3.50 |
| `gemma4_post_norms_kernel` (fused) | 30 | 1.84 |
| `rmsnorm_kernel` | 90 | 1.84 |
| `gemma4_qkv_norm_rope_kernel` (fused) | 30 | 1.73 |
| `rmsnorm_add_kernel`, `rmsnorm_scale_cols_kernel` | 30+30 | 1.02 + 0.77 |
| `matmul_decode_kernel` (router), `gelu_tanh_mul_kernel`, `moe_group_routes_kernel`, `route_topk_kernel` | 30 each | 0.70, 0.55, 0.47, 0.28 |

Before the pass dense i8 tiled was 154.4 ms, post-norms (pair+add_rmsnorm+
add_scale) ~3.2 ms, norm_heads+rope ~3.2 ms; after 148.6, 1.84, 1.73.

Decode one step (traced run adds trace sync and records 783 kernels; trace-free
step is 9.35 ms total for 120 tool tok/s):

| Kernel | Calls/step | Device ms/step |
|---|---:|---:|
| `matmul_decode_kernel` (Q5_K/Q6_K/F32) | 175 | 4.697 |
| `grouped_moe_gate_up_geglu_i8_kernel` (T=1) | 29 | 0.988 |
| `grouped_moe_down_i8_kernel` (T=1) | 30 | 0.888 |
| `matmul_q8_0_i8_kernel` | 30 | 0.579 |
| `matmul_f32_rowblock_kernel` (router) | 30 | 0.133 |
| `route_topk_kernel` | 30 | 0.131 |
| `attention_gqa_kernel` | 30 | 0.105 |
| `gemma4_qkv_norm_rope_kernel` | 30 | 0.100 |
| `rmsnorm_kernel` | 91 | 0.088 |
| `gemma4_post_norms_kernel` | 30 | 0.087 |
| `grouped_moe_gate_up_geglu_r2_kernel` (IQ3_XXS) | 1 | 0.056 |
| `grouped_moe_reduce_kernel` | 30 | 0.051 |
| `rmsnorm_scale_cols_kernel` | 30 | 0.043 |
| `quantize_x_i8_kernel` | 89 | 0.038 |
| `rmsnorm_add_kernel`, `moe_build_device_jobs_kernel`, `kv_store_kernel` | 30 each | 0.036, 0.035, 0.035 |
| `matmul_q8_0_i8_fused_t1_kernel`, `gelu_tanh_mul_kernel`, misc | 1/30/etc | 0.018, 0.010, ~0.002 |
| **Total device busy** | **783** | **8.119** |

Trace-free step is 9.35 ms: 8.12 ms device + ~1.1-1.2 ms launch gaps / host
submission (0.8-1.3 us per kernel; trace `gap_us` sum in step 1 was 1.88 ms
including the trace-only sync) + ~0.1 ms softcap/argmax/D2H-sync sequence
(`softcap` 3.2 us GPU, `argmax_rows` 23.1 us GPU, 4-byte D2H+sync 50.9 us
wall). Decode remains dominated by weight streaming: 2,365 MB logical weight
reads/step in 8.12 ms device (~291 GB/s including non-matmul; dense Q5_K/Q6_K/
Q8_0 and MoE kernels at 316-334 GB/s vs ~379 GB/s raw VRAM read.

### 9.4 Microbenchmarks and rejected variants

`ninfer_rdna2_bench_i8.exe` (final build, warm):

- Dense T=512: `q5k_ffn_up` 0.406 ms (15.0 TF/s), `q5k_attn_q` 0.798 ms
  (14.8 TF/s), `q5k_attn_o` 0.815 ms (14.5 TF/s), `q6k_attn_k` 0.470 ms
  (12.6 TF/s), `q6k_attn_v` 0.467 ms, `q8_ffn_down` 0.427 ms (14.3 TF/s);
  T=102: q5k ffn 0.120 ms (10.1 TF/s), attn q 0.236 ms; T=1024: 0.795 ms
  (15.3 TF/s).
- MoE T=512 (routes=4096, max_cnt=44): gate/up 3.692 ms (8.80 TF/s), down
  1.791 ms (9.07 TF/s). NT=16/32/48/64 sweep: gate 6.345/4.034/3.694/3.807 ms,
  down 2.929/1.889/1.844/1.919 ms (NT=32 doubles gz for counts >32; NT=64
  wastes route slots).
- Tile 64x128 alone (probe): Q5_K 2112x2816 T=512 0.408 vs 0.460 ms (+12.7%),
  T=1024 0.792 vs 0.880 (+11.1%), T=614 0.517 vs 0.558 (+7.9%), T=102 0.117
  vs 0.157 (+34%); exact `max_abs=0` against 64x64. The same 64x128 tile for
  Q6_K/Q8_0 measured 14% slower than 64x64 in bench_i8 (large VGPR counts
  159/160 vs Q5_K 114 in the tile128 build, occupancy/tail effects) and was
  restricted to Q5_K only.
- Rejected: `matmul_i8_tiled64` `__launch_bounds__(...,2)` register cap
  (slower Q5_K); 512-thread MoE row-halves (2x32 output rows gate / 2x64
  rows down; gate 8.79->8.19 TF/s, down 8.81->6.13 TF/s, reverted); inline
  asm LDS loads without compiler waitcnt (wrong results / rejected); MoE
  `launch_bounds` / `waves_per_eu` / `#pragma unroll 2` variants (within
  noise 1.77-1.80 ms down, 3.63-3.64 gate).
- Instruction analysis: `v_dot4c_i32_i8` peak probe 47.4 TOPS (1/cycle/SIMD32)
  vs dense kernel 13-15 TF/s, MoE 8.8-9.1 TF/s; hot blocks are issue-bound
  (e.g. Q5_K 128 dots + 133 non-dot instructions per 32-k step; Q6 64 dots +
  91 non-dot; MoE gate 48 dots + 83; down 96 dots + 91) plus staging/decode
  and ~0.6 IPC from LDS/sync stalls. IQ3_XXS single layer remains on the
  fallback r2 kernel (10.99 ms prefill, 0.056 ms decode).

### 9.5 KV modes, host budgets, and declared-context model matrix (final build)

Gemma 4 26B Q2_K_XL, `MAX_CONTEXT=4096`, `CHUNK=512`, `DOT4=1`, prompt `Hello`,
1 output: all modes exit 0 and output `9259`:

| Mode | `kv_bytes` |
|---|---:|
| BF16/default (`off`) | 398,458,880 |
| `KV_INT8=1` | 202,014,720 |
| `rot2` | 62,259,200 |
| `rot4` | 112,066,560 |
| `rot8` | 224,133,120 |
| `k4v8` / `k8v4` | 168,099,840 |
| `nvfp4` / `flagrot` / `flagrot-qw` | 112,066,560 |
| `saw-int4` | 105,185,280 |
| `qjl` | 125,911,040 |
| `kvlinc` | 158,597,120 |
| `kvlinc-qjl` | 190,873,600 |

At `MAX_CONTEXT=262144` (`CHUNK=1024`, prompt `Hello`, 1 output), device modes
exit 0 output `9259`: `KV_INT8` 0.996 s prefill / `kv_bytes=2,918,318,080`;
`rot2` 0.972 s / 904,396,800; `rot4` 0.967 s / 1,627,914,240; `nvfp4` 0.975 s
/ 1,627,914,240; `qjl` 0.961 s / 1,820,917,760.

Host-backed KV (`KV_HOST=1`, BF16 full layers in pageable host memory; quantized
+ `KV_HOST` rejected `exit=1` with explicit error):

| Run | Result |
|---|---|
| 614-token prompt, 262,144, `HOST_CACHE_MIB` unset, auto budget | exit 0, output `1509`, 0.4182 s = 1,468 tok/s, `kv_bytes=570,949,632`, `host_cache_budget_cfg_mib=25600` |
| 614-token prompt, 1,048,576 override | exit 0, output `1509`, 0.4189 s = 1,466 tok/s, `host_cache_budget_cfg_mib=10240` |
| `Hello`, 1,048,576, `HOST_CACHE_MIB=16000/30000/40000` | exit 0, output `9259`; configured `host_cache_budget_cfg_mib=0/9520/19520` (20,480 MiB host-KV reserve subtracted from 30 GiB auto cap; host cache slots 0) |
| 1,215-token prompt (`CHUNK=1024`), 262,144 host KV | exit 0, output `1509 5724`, 1.116 s / 1,088 tok/s |
| 1,215-token prompt (`CHUNK=1024`), 4,096 device KV | exit 0, output `1509 5724`, 1.079 s / 1,126 tok/s |

Other real models (declared contexts from GGUF metadata are 262,144 for all
three):

| Model | Test | Result |
|---|---|---|
| `D:\gemma-4-26B_q4_0-it.gguf` | 4,096 `KV_HOST=1`, `Hello`, 1 tok | exit 0, `9259`; 1.522 s, wall 3.37 s; `vram_weight_cache_mib=10162`, `kv_bytes=398,721,024`, `host_cache_slots=3840`, `host_cache_budget_mib=12255` |
| `D:\gemma-4-26B_q4_0-it.gguf` | **262,144** `KV_HOST=1`, `Hello`, 1 tok | exit 0, `9259`, 3.39 s wall, prefill 1.565 s; same cache/workspace report |
| `D:\gemma-4-26B_q4_0-it.gguf` | **262,144** `KV_HOST=1`, 1,215-token prompt, 2 tok | exit 0, `1509 5724`; prefill 17.42 s (69.7 tok/s), wall 20.0 s (weights streamed through 12 GB card) |
| `D:\gemma-4-31B_q4_0-it.gguf` | **262,144** `KV_HOST=1`, `Hello`, 1 tok | exit 0, `9259`, prefill 3.876 s, wall 30.4 s; `kv_bytes=1,426,587,648` (device part), workspace `312,737,872`, cache 10,000 MiB, `host_cache_budget_cfg_mib=10240` |
| `E:\flint-q4_1.gguf` | contexts 2,048 / 8,192 / 16,384 / 32,768 / 65,536 / 131,072 / **262,144**, `CHUNK=64`, `Hello`, 1 tok | all exit 0, id `150006`; kv_bytes 113,770,496 / 289,931,264 / 524,812,288 / 994,574,336 / 1,934,098,432 / 3,813,146,624 / **7,571,243,008**; auto weight cache 10,196 / 10,028 / 9,804 / 9,356 / 8,460 / 7,692 / **4,108 MiB**; warm prefill ~0.674-0.686 s at all contexts after page-cache warm (cold 2,048 1.373 s) |

### 9.6 Gates and remaining gaps

- Gates (final build): `cmake --build build/rdna2-dev -j 8` exit 0;
  `ninfer_rdna2_test_gguf_formats.exe` exit 0 (`gemma4 fused norm/scale/rope
  ops PASS` incl. new fused post-norm and QKV norm+RoPE checks, Q5_K/Q6_K
  decode oracles, grouped MoE i8 tiled/non-tiled, paged checks);
  `ninfer_rdna2_test_families.exe` exit 0 (`test.families.result=PASS`);
  `ninfer_rdna2_test_paged_multi.exe` PASS; PTQ1
  `ninfer_rdna2_test_e2e.exe E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf scores`
  exit 0 `scores -6.73554707 -12.9865961`, `next_after_three=0`.
- Remaining gap vs >2500 prefill / >140 decode: prefilling at 1,513 tok/s is
  bounded by stored-format dot4 instruction mixes and staging (dense i8 149 ms,
  MoE gate/up 139 ms incl. 11 ms IQ3_XXS fallback, down 66 ms, attention
  28 ms). Reaching 2,500 needs ~1.65x across these kernels; instruction-mix
  limits (~23 TF/s dense / ~17-24 TF/s MoE) and MoE staging unless a different
  exact schedule/kernel family is built. Decode at ~120.6 tool (119.7-121.7) needs ~1.3 ms
  less per step to reach 140: ~0.7 ms from saturating all 2.35 GB/step reads
  at 379 GB/s (currently 291-334 GB/s), ~0.3-0.6 ms from launch/kernel gaps
  (783 kernels/step) and ~0.2-0.3 ms from non-matmul device work; a full
  decode-graph/persistent mega-kernel path is not implemented.
- Pending functional work unchanged: Gemma 4 Assistant MTP / vision tower /
  E2B-E4B-12B unified; Flint tool-call/typed-decision parsing and KV
  quantization/host KV; Hy4-Flash real artifact (56 GB + 36 GB Engram);
  dense Qwen4/Edge0/Dexter `.ninfer` artifacts and serving/TP/pipeline; IQ3_XXS
  i8 grouped fast path; quantization fusion into producer kernels; 31B long
  prompt streaming is functional but slow.

## 10. 2026-12-22 final pass: fused Gemma 4 path, IQ3_XXS/IQ2_XS decode work, LooM (opt-in)

Host/build same as section 9: Windows 11 WDDM, RX 6700 XT 12 GB (gfx1031),
Ryzen 5 5600X, 48 GB host, driver 32.0.21045.29003, HIP runtime 71826491,
`HSA_OVERRIDE_GFX_VERSION=10.3.1`, High performance power plan active before
every run, all GPU jobs sequential, `cmake --build build/rdna2-dev -j 8` exit
0. This section supersedes the section 9 Gemma 4 numbers and adds the LooM
implementation.

### 10.1 Changes retained in the final build

- **Gemma 4 fusions A/B/C** (`src/rdna2/runtime/gguf_runtime.cpp`):
  - A: `gemma4_post_norms_f32` takes an optional next-layer attention-norm
    weight/output and precomputes the next layer's normalized input in the
    same launch (`NINFER_RDNA2_NO_FUSE_A=1` disables).
  - B: `rmsnorm_add_then_norm_f32` fuses the post-attention residual add and
    the pre-FFN RMSNorm into one launch (`NO_FUSE_B=1` disables).
  - C: `rmsnorm_quantize_i8_f32` fuses the MoE pre-FFN RMSNorm with i8
    activation quantization when `DOT4=1` and device routing is active
    (`NO_FUSE_C=1` disables). All three enabled together measured best in
    interleaved end-to-end A/B.
- **IQ3_XXS i8 fast path and grouped kernels** (`ggml_ops.hip`): IQ3_XXS now
  runs on the grouped gate/up i8 kernel and tiled prefill kernel (instead of
  the r2 fallback); standalone and grouped oracles pass. IQ2_XS grouped
  gate/up uses a precomputed mask table (`s_iq2_masks[128]`), RPW=2 (two
  output rows per warp, 8 warps / 256 threads).
- **Decode specialization**: shape-specific `matmul_decode_multirow_kernel`
  dispatch on Q5_K/Q6_K at decode: Q5_K k=2816 rows=4096 -> RW2; Q5_K k=2816
  rows>=16384 -> RW3; Q6_K k=2816 rows=2048 -> RW2; Q6_K k=8192 rows=2816 ->
  RW3. K-quant x-staging was removed (E1) using lane-owned `load_x8` values.
  `fused_gate_up_silu` remains at RPW=1 for dense Gemma 4 decode; earlier
  `gemma4_post_norms_f32` / `gemma4_qkv_norm_rope_f32` fusions remain.
  VGPR counts of the final kernels: `matmul_decode` Q5_K NT1/SK1 57, Q6_K 52;
  multirow RW2 49/47, RW3 62/60; `fused_gate_up_silu` Q5_K/Q6_K 56/52; IQ2_XS
  grouped gate/up RPW2 NW8 51; grouped down up to 79; `attention_gqa` 65.
- **LooM publish-once KV** (`NINFER_RDNA2_INK_LOOM=1`, opt-in; see 10.4):
  `InklingVisit::kv_owner` maps shared loop visits to the first visit of the
  same layer, only owners allocate caches, later passes skip K/V projection,
  K/V conv, `kv_finalize_*` and K/V history commits and attend against the
  owner cache/ring; `estimate_context_state` counts unique layers once;
  `reset_state` skips shared visits; report prints `ink_loom=1`. Kernel oracle
  and real e2e verified; default off.

Rejected after interleaved kernel-level A/B (`ninfer_rdna2_bench_i8.exe`) or
untraced e2e: IQ2_XS paired-block prefetch / arithmetic sign-mask E2,
disabling `matmul_decode` preload, 2/3-row per-warp `matmul_decode`, global
multirow dispatch for other shapes, NWARPS 4/16/32 in grouped kernels, RPW
3/4 grouped gate/up, dense gate/up RPW=2, 128-thread Block256 decode, and
IQ2_XS 2-block preload. (Reasons: lower throughput or no gain once kernel
variance/drift was controlled by interleaving.)

### 10.2 Final Gemma 4 26B-A4B UD-Q2_K_XL measurements

`NINFER_RDNA2_DOT4=1`, `MAX_CONTEXT=2048`, `CHUNK=1024`; device KV unless noted:

| Metric | Final measurement |
|---|---|
| Warm prefill 614 tokens | **0.400487 / 0.400665 / 0.400683 s = 1,533.13 / 1,532.45 / 1,532.38 tok/s** (final rerun; cold first run 0.66716 s = 920.3 tok/s; earlier section 9 build 0.4058 s / 1,513) |
| Warm decode `Hello`, 9 output tokens / 8 steps, 5-run rerun | 0.0707422 / 0.0704297 / 0.0703098 / 0.0704501 / 0.0703885 s; tool 127.22 / 127.79 / 128.01 / 127.75 / 127.86 tok/s; steps 113.09 / 113.59 / 113.78 / 113.56 / 113.65 tok/s |
| Combined 8 warm runs (3 earlier + 5 final) | **median ~127.77 tool / ~113.57 steps tok/s**, range 127.22-128.20 tool (70.31-70.74 ms per 8 steps) |
| Output ids | `9259 236888 2088 740 564 1601 611 3124 236881` (all runs); prefill output `1509` |
| Host KV (`KV_HOST=1`), 614-token prompt, warm rerun | 262,144: 0.413061 s = **1,486.46 tok/s**; 1,048,576 override: 0.413678 s = **1,484.25 tok/s**; both output `1509`; earlier pass 1,468/1,466 |
| Untraced decode overhead vs traced device | traced 8.066 ms/step device; untraced 70.2-70.5 ms / 8 steps = 8.78-8.81 ms/step including CPU/launch gaps |

### 10.3 Final decode trace attribution (635 kernels/step, 8.066 ms/step)

One traced run (`final2_decode.jsonl`, 8 decode steps; trace sync inflates
wall time, not device sums):

| Kernel | Calls/step | Device ms/step |
|---|---:|---:|
| `matmul_decode_multirow_kernel` (Q5_K 26 + Q6_K 51) | 77 | 2.7691 (Q5_K 2.0097, Q6_K 0.7594) |
| `matmul_decode_kernel` (Q5_K 33 + Q6_K 5) | 38 | 1.1021 (Q5_K 1.0144, Q6_K 0.0877) |
| `grouped_moe_gate_up_geglu_i8_kernel` (30 layers, incl. IQ3_XXS layer) | 30 | 1.0282 |
| `grouped_moe_down_i8_kernel` | 30 | 0.8933 |
| `fused_gate_up_geglu_kernel` (dense MLP) | 30 | 0.7703 |
| `matmul_q8_0_i8_kernel` | 30 | 0.5783 |
| `matmul_f32_rowblock_kernel` (router) | 30 | 0.1327 |
| `route_topk_kernel` | 30 | 0.1306 |
| `gemma4_post_norms_kernel` | 30 | 0.1156 |
| `attention_gqa_kernel` | 30 | 0.1068 |
| `gemma4_qkv_norm_rope_kernel` | 30 | 0.1017 |
| `rmsnorm_quantize_i8_kernel` | 30 | 0.0702 |
| `rmsnorm_add_then_norm_kernel` | 30 | 0.0617 |
| `grouped_moe_reduce_kernel` | 30 | 0.0481 |
| `rmsnorm_scale_cols_kernel` | 30 | 0.0422 |
| `kv_store_kernel` | 30 | 0.0350 |
| `moe_build_device_jobs_kernel` | 30 | 0.0347 |
| `quantize_x_i8_kernel` (2 sites) | 60 | 0.0285 |
| `matmul_q8_0_i8_fused_t1_kernel` / `rmsnorm_kernel` / misc | 1 / 2 / - | 0.0181 / 0.0029 / ~0.002 |
| **Total device busy** | **635** | **8.066** |

Dense Q5_K+Q6_K total is 3.8712 ms (multirow 2.7691 + decode 1.1021), dense
gate/up 0.7703, MoE gate/up 1.0282 (~240-272 GB/s vs 379 GB/s raw VRAM read),
MoE down 0.8933, Q8_0 0.5783; remaining non-matmul device work ~0.93 ms.
Untraced step is ~8.8 ms including ~0.7 ms launch gaps/host/driver overhead
(635 launches, ~0.6-0.8 us/kernel plus amortized chain sync).

### 10.4 LooM real e2e evidence and limitations

Full table in section 1.13. Summary of measured scope on
`E:\Inkling-2-Mini-UD-Q2_K_XL.gguf` (24 layers / 48 visits, `CHUNK=64`,
`NINFER_RDNA2_INK_LOOM=1`, High performance):

| Mode | Default `kv_bytes` | LooM `kv_bytes` | Default decode | LooM decode |
|---|---:|---:|---:|---:|
| 1K BF16 48-token cat prompt | 242,221,056 | 141,557,760 | 15.49 tok/s | 16.68 tok/s |
| 262,144 BF16 | 8,809,086,976 | 4,424,990,720 | 17.99 tok/s | 21.01 tok/s |
| 1,048,576 ROT4 | 9,754,705,920 | 4,897,800,192 | 14.88 tok/s | 19.64 tok/s |
| 192-token chunked prompt, 1K BF16 | prefill 61.85 tok/s | prefill 71.40 tok/s | text `The user has pasted a` | text `The user is asking me to` |

LooM + DSpark k=1 at 1K BF16: `ink_ds_active=1`, `ink_ds_vram_mib=525`,
`kv_bytes=141,557,760`, 16 tokens decode 0.7499 s / 21.34 tok/s, ids match
LooM off-DSpark first 16. LooM 1K ROT4: `kv_bytes=69,206,016`, 16 tokens
0.9387 s / 17.04 tok/s, ids match LooM BF16 first 16. Kernel oracle
`test_inkling2_loom_publish_once` passes: `f16_full untouched=1 copy_diff=0
alt_diff=1.53 mag=1.46`, `f16_sliding untouched=1 copy_diff=0 alt_diff=0.667
mag=0.519`, `rot4_full untouched=1 copy_diff=0 alt_diff=1.77 mag=1.02`.

Unfavorable / limitation reporting: on the 48-token cat prompt, LooM output
is coherent but diverges from default after ~12 tokens and all 48 output ids
differ at 48 tokens; this is expected because the existing checkpoint was
trained with per-visit KV, so publish-once sharing is an approximation and
**not lossless** on it. There is no locally available LooM-trained checkpoint,
so true LooM quality/perplexity is unverified. Only publish-once sharing is
implemented; the paper's random-depth/static path search, skipped-layer
publication reuse, learned planner, grouped memory design and SWA
replay-based prefill are not. Default remains off.

### 10.5 Gates on the final build

- `ninfer_rdna2_test_gguf_formats.exe` exit 0, 283 lines, 277 PASS lines,
  including `inkling2_loom_publish_once` for all three cache modes.
- `ninfer_rdna2_test_families.exe` exit 0, `test.families.result=PASS`.
- `ninfer_rdna2_test_paged_multi.exe` exit 0, `max_abs=0` PASS lines.
- PTQ1 gate `ninfer_rdna2_test_e2e.exe E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf
  scores` exit 0: `scores -6.73554707 -12.9865961`, `next_after_three=0`.
- Synthetic PLE `ninfer_rdna2_test_smoke.exe synthetic_ple.gguf ab 3` exit 0:
  `output_ids: 109 88 56`, `text=[hS3]`.

Remaining gaps: >2500 prefill / >140 decode still unmet (1,533 / ~127.8
tool; traced 8.066 ms/step). Decode needs ~1.0-1.1 ms less per step to reach
140 steps/s: MoE gate/up bandwidth deficit (~0.2-0.4 ms if raised to raw
bandwidth), kernel launch gaps at 635 kernels/step (~0.4-0.6 ms if merged or
graph-captured), and non-matmul device work. Full decode graph / persistent
dispatch is not implemented. LooM path search/planner/SWA replay remain
unimplemented; functional gaps unchanged (Gemma 4 Assistant MTP/vision/
unified 12B, Flint tool-call/KV, Hy4 real artifact, dense Qwen4/Edge0/
Dexter `.ninfer`/serving/TP/pipeline).
