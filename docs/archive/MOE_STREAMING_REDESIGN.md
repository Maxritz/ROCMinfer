# MoE streaming redesign: flowcharts, reference comparison, and ROCm components

This document is the working architecture for the Qwen4 / MoE prefill and decode rewrite.
It is based on the local reference trees:

- `C:\Users\rr\Desktop\sources\Strata`
- `C:\Users\rr\Desktop\sources\veltra-public`
- `C:\Users\rr\Desktop\sources\llama.cpp`
- `C:\Users\rr\Desktop\sources\basalt`

and on measured RocmInfer traces in `rdna2ref/EXECUTION_PLAN.md` and the current
`src/runtime/gguf_runtime_impl.h`.

Non-negotiable constraints:

- Pure HIP/ROCm on gfx1031.
- GGUF quantized weights stay the source of truth; no dequantized weight copies, no lossy
  routing, no alternate weight sidecar.
- Top-k routing is authoritative.
- No full expert-pool preload into RAM as the default. The host tier is bounded and lazy.
- Every performance change must preserve greedy IDs and ship with trace evidence.

---

## 1. Current RocmInfer flow (what is actually running)

### 1.1 Load and tier setup

```mermaid
flowchart TD
  A[GGUF shard files] --> B[parse metadata + tensor table]
  B --> C[compute VRAM cache budget and KV/workspace reserve]
  C --> D[allocate one VRAM pool: dense pins + per-layer expert quotas]
  D --> E[allocate bounded host budget: pinned slabs, auto or --host-mib]
  E --> F[load compact routing profile JSON/MDBX if fingerprint matches]
  F --> G[warm_start_hot_hosts: capped 256 MiB seed]
  G --> H[configure_device_moe: slot table + grouped MoE buffers]
  H --> I[family init: dense weights, KV/GDN state, workspace]
  I --> J[ready]
```

Current file: `src/runtime/gguf_runtime_impl.h`, `WeightCache`, `configure_experts`,
`configure_device_moe`, family `init_*`.

Measured Qwen4 startup (`--host-mib` omitted):

```text
host_cache_slots=4187
host_cache_budget_mib=8452
warm_start_host_experts=64
warm_start_host_bytes=268636160
vram_weight_cache_mib=9464
```

### 1.2 Forward chunk loop (prefill and decode share this)

```mermaid
flowchart TD
  A[prompt tokens split into prefill chunks] --> B[for each chunk: qwen4_forward_chunk]
  B --> C[for each of 48 layers]
  C --> D[HC pre-attention + GDN or QSA attention]
  D --> E[HC FFN read + router linear]
  E --> F[route_topk on device -> route_ids route_w]
  F --> G{chunk size T}
  G -- T > 8 and DEVICE_MOE --> H[device histogram D2H + sync]
  H --> I[host picks active windows from per-layer quota]
  I --> J[active_mask H2D + moe_prepare_active_slot_table]
  J --> K[run_grouped_moe_device over active mask]
  K --> L[event record / pin release]
  L --> M{all experts done?}
  M -- no --> I
  M -- fallback/fail --> N[host route D2H + sync]
  G -- T <= 8 or host path --> N
  N --> O[host counts, CSR grouping, grouped ids/weights H2D]
  O --> P[prefetch current layer experts: async host reads]
  P --> Q{grouped MoE available?}
  Q -- yes --> R[run_grouped_moe_layer in batches]
  R --> S[acquire whole experts from VRAM/host/disk]
  S --> T[grouped gate/up -> quant/act -> grouped down]
  T --> U[stream.synchronize before unpin]
  U --> V[reduce routes into ffn_out]
  Q -- no --> W[per-expert linear loop with acquire]
  V --> X[shared expert + HC FFN post]
  W --> X
  X --> Y[next layer]
  Y --> Z[next chunk / output head]
```

### 1.3 Qwen4 host fallback details

- `run_grouped_moe_layer` (`gguf_runtime_impl.h`) batches active experts by
  `dynamic_batch_limit`; each batch calls `cache->acquire()` for gate/up/down, uploads a
  small pointer table, launches grouped kernels.
- `cache->acquire()` resolves one whole-expert slot:
  - VRAM hit: return slot pointer.
  - VRAM miss: host hit -> H2D; prefetched ring hit -> H2D; otherwise read GGUF slices
    through `read_expert_into_host_slot()` or `load_via_staging()` and H2D.
- `prefetch_experts_async` uses 4 workers and a bounded pinned ring; once the per-layer host
  quota is full it falls back to the ring instead of evicting into the host tier.
- The active-window path is opt-in via `ROCMINFER_RDNA2_DEVICE_MOE`; it has had multi-window
  pin/event bugs and serialized fallback behavior.

### 1.4 Measured current failure

Qwen4 Task A, short prompt 333 tokens, chunk 1024, trace:

```text
device_span_ms=7361.61
kernel_sum_ms=477.706
idle_gap_us=6883900
h2d_bytes=23,532,009,532
h2d_ops=11347
host_syncs=50
```

Device GPU work is 478 ms inside 7.36 s wall; 93% is host staging / disk reads / waits.
The prefill problem is **expert traffic and staging serialization**, not the GEMM kernels.

Qwen4 Task A full prompt 3864 tokens:

> **Correction (2026-12-27):** the `6065 0` IDs below were produced before the
> `matmul_decode_kernel` block-32 single-token staging fix. The corrected greedy IDs are
> `6065 417`; see `docs/RDNA2_OPTIMIZATION_WORKLOG.md`. Throughput meanings are unchanged,
> though the pre-fix decode work was numerically wrong.

| Config | Prefill tok/s | Decode tok/s | Notes |
| --- | ---: | ---: | --- |
| host path, chunk 1024, bounded host | 123.4 | 5.84 | correct IDs `6065 0` |
| device-window path, chunk 256, bounded host | 55.0 | 17.10 | correct IDs, but slow |
| 24 GB pinned host experiment | 138.6 | n/a | rejected: violates no-bulk-RAM constraint; pinned-host OOM at 32 GB |

---

## 2. Strata flow (Qwen4 / Qwen3.8 Flash Next)

Reference source: `C:\Users\rr\Desktop\sources\Strata`.

Relevant files:

- `engine/src/q4lite/q4_model.hpp/.cu`: layout, `load_experts`, slot pointer tables.
- `engine/src/q4lite/q4_tier.hpp/.cu`: hottest experts into VRAM, rest into pinned host
  memory; exact per-expert `ExpertDesc` and `slab_ptrs` table.
- `engine/src/q4lite/q4_engine.cu`: layer loop, routing, RDNA23 CPU/GPU split, async
  prefill staging, decode LRU.
- `engine/src/q4lite/q4_moe.cu`: grouped and per-expert kernels; `moe_routed` and
  `moe_routed_rdna23`.
- `engine/src/q4lite/q4_moe_cpu*.cpp`: CPU expert compute pool.
- `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md`, `docs/DISJOINT_EXPERT_CACHE.md`.

### 2.1 Load and tier placement

```mermaid
flowchart TD
  A[Qwen pack file sections] --> B[read expert directory: per-expert body offset, code, size]
  B --> C[expert_hot_order from profile/rank map]
  C --> D{VRAM budget >= all experts?}
  D -- yes --> E[all experts in one VRAM pool]
  D -- no --> F[hottest experts fill VRAM pool to budget]
  F --> G[remainder in pinned host block]
  E --> H[build device slab_ptrs table]
  G --> I[build device slab_ptrs: VRAM ptr or pinned host ptr]
  H --> J[build expert_desc array]
  I --> J
  J --> K[load trunk/dense weights, KV, PLE, MTP]
```

Key design: every expert has one exact slab, and one device pointer table indexes every
`(layer, expert)` pair. Kernels read whatever `slab_ptrs[slot]` points to; no per-token
re-layout of the weight.

### 2.2 Prefill flow

```mermaid
flowchart TD
  A[prompt split into large chunks up to 8192] --> B[for each chunk N]
  B --> C[enqueue staging for layer 0 while embed/PLE/HC run]
  C --> D[for each layer]
  D --> E[HC pre-attention + GDN/QSA attention]
  E --> F[router + top-k on device]
  F --> G[routed experts list]
  G --> H{host experts present and N >= 16?}
  H -- yes --> I[async VRAM staging: double-buffer ring + copy stream]
  I --> J[for each host expert: read/coalesce contiguous host runs, copy to VRAM stage]
  J --> K[device slab table for staged layer]
  K --> L[grouped route by unique expert]
  L --> M[grouped gate/up, activation, grouped down]
  H -- no --> N{host experts present and N <= 16?}
  N -- yes --> O[GPU computes VRAM-resident experts concurrently]
  O --> P[CPU AVX2/AVX-512 pool computes host-resident experts concurrently]
  P --> Q[combine CPU partials with GPU output]
  N -- no --> R[all experts VRAM: grouped route + grouped GEMM directly]
  M --> S[shared expert + HC post]
  Q --> S
  R --> S
  S --> T[prefetch next layer's host experts during attention/shared work]
  T --> U[next layer or next chunk]
```

Details from the source:

- `q4_moe.hpp` documents the pipeline:
  - decode `N <= 16`: `moe_gu -> moe_act -> moe_dn`, or one persistent
    `moe_experts_fused` kernel for a single token.
  - prefill/verify: `grouped_route -> grouped_gu -> moe_act -> grouped_dn`; each slab row
    block is read once per tile of up to 16 pairs of an expert.
- `q4_engine.cu` `moe_routed_rdna23` has two explicit regimes:
  - **Regime 1**: `N <= 16` or decode/MTP: GPU computes VRAM experts concurrently while
    the CPU pool computes host experts from pinned host slabs; results combined.
  - **Regime 2**: `N >= 16` / prefill: async VRAM staging ring (double-buffered) on a
    dedicated copy stream; host experts are copied into VRAM staging slots and the GPU
    computes them with the same grouped kernels. Layer 0 staging starts during embed/PLE/HC
    work.
- Large prompt chunks (up to 8192) amortize expert weight loading over many tokens.
- The host experts live in a pinned host block (full-complement mode) or are read through
  the file tier with lookahead; low-RAM modes keep a bounded working set instead.

### 2.3 Decode flow

```mermaid
flowchart TD
  A[decode token N=1] --> B[router top-k]
  B --> C{experts in VRAM?}
  C -- yes --> D[fused or grouped GPU expert path]
  C -- no, host experts --> E[CPU expert pool reads pinned host slabs in place]
  D --> F[combine GPU + CPU partials]
  E --> F
  F --> G[shared expert + HC post]
  G --> H[optional decode LRU: fill free VRAM slots with missed hosts]
  H --> I[next token]
```

- `q4_lru_bw.cu`: optional decode-only LRU pool fills VRAM from host experts; enabled only
  for `N <= 4` so it does not steal VRAM from prefill staging.
- `q4_model.cu` keeps `d_slab_ptrs` and `d_vram_slab_ptrs`; the kernel can skip host
  experts in one pass (`slab_ptrs[e] == 0`) and leave them for the CPU pool.
- `STRATA_RAM_WORKING_SET` / `STRATA_RAM_ADAPT` performs bounded in-place RAM swaps
  (max 4 experts / 8 MiB per cycle) instead of growing RAM.

---

## 3. Veltra flow (CPU MoE engine)

Reference source: `C:\Users\rr\Desktop\sources\veltra-public`.

Relevant files:

- `engine/engine.h`: `prefill_chunk` (512), model/engine state.
- `engine/batch_forward.cpp`: MoE bucketing by unique expert.
- `engine/hybrid_forward.cpp`: `moe_ffn(w, T, use_res)`, shared expert, packed prefill.
- `engine/iq_gemv.cpp`: weight-stationary K-quant prefill kernels.
- `engine/apex_moe.h/.inl`: CPU parallel region over whole experts and row chunks.
- `docs/ENGINE.md`, `docs/LBT50_LOG.md`.

### 3.1 Flow

```mermaid
flowchart TD
  A[.vlt file mmap] --> B[tokenize prompt]
  B --> C[split into chunks, default up to 512]
  C --> D[for each chunk T]
  D --> E[for each layer]
  E --> F[attention / DeltaNet / HC on CPU]
  F --> G[router top-k per token]
  G --> H[build CSR token list per UNIQUE expert]
  H --> I[for each unique expert]
  I --> J[read gate/up weights once from mmap in place]
  J --> K[weight-stationary K-quant kernel over all T rows routed to that expert]
  K --> L[down projection for that expert]
  L --> M[next expert]
  M --> N[combine route-weighted outputs]
  N --> O[shared expert + residual]
  O --> P[next layer]
  P --> Q[output head + sample]
```

Key mechanisms:

- Weights are **memory-mapped and read in place**; no duplicate full-weight RAM cache. The
  OS page cache holds the active working set and reclaims cold pages.
- `moe_ffn`: per-token routing buckets tokens per unique expert (`moe_list_` CSR), and
  every selected expert's gate/up and down are streamed once for all of its tokens.
- For `T >= 64`, prefill uses weight-stationary K-quant kernels and per-tile activation
  scales; the weight is decoded once and reused over many rows.
- Prefill chunks are large (default 512, configurable), so the expert union is amortized.
- Prompt prefix cache avoids re-prefilling identical conversation prefixes.
- `apex_moe` has a single parallel region over whole experts with row-chunk stealing and
  optional L3 prefetch; no independent per-token expert launches.
- Veltra is lossy only in opt-in research flags (`--moe-k`, screened head, etc.); the default
  route uses all top-k experts and is batch-independent.

---

## 4. llama.cpp MoE cache flow

Reference source: `C:\Users\rr\Desktop\sources\llama.cpp`.

Relevant files:

- `src/llama-moe-cache.h/.cpp`
- `docs/moe-cache.md`
- `common/common.cpp`: `common_moe_cache_fit`

### 4.1 Flow

```mermaid
flowchart TD
  A[model load] --> B{experts in host/CPU or GPU?}
  B -- host experts with cache --> C[llama_moe_cache per device/layer group]
  C --> D[allocate slot banks in device buffer or borrowed compute buffer]
  D --> E[host slot_map layer x expert -> slot or -1]
  E --> F[small ubatch <= max_in_graph?]
  F -- yes --> G[in-graph device lookup: hits read cache, misses copied inside graph]
  G --> H{CPU share > 0 and misses left?}
  H -- yes --> I[host CPU computes misses while GPU computes hits + uploads]
  H -- no --> J[GPU uploads misses into cache]
  F -- no, large batch/prefill --> K[upload active experts per ubatch]
  K --> L[direct I/O reader: 8 threads, 4*n_threads pinned ring slots]
  L --> M[pread expert extents; upload each slot on completion]
  M --> N[grouped MoE kernels over uploaded experts]
  J --> O[grouped MoE kernels]
  I --> O
  O --> P[next layer]
```

Key mechanisms from `docs/moe-cache.md`:

- Host experts stay in host memory (`-cmoe`, `-ncmoe`, `-ot`) or mmap; the GPU cache keeps the
  hottest/recent experts for small batches.
- Each layer group has a slot map; **copy callbacks upload missing experts**; for small
  ubatches the device does lookup and copy within the graph when supported.
- Large batches do not try to keep everything cached; they upload the experts they use per
  ubatch. The direct I/O reader uses **8 threads and a ring of 4*n_threads pinned slots**
  so reads overlap uploads.
- `--moe-cache-cpu-share` computes some misses on the CPU concurrently with GPU work.
- If host experts are mmap'd and not pinned, direct I/O reader reads from the model file;
  pinned host experts upload directly.
- `--moe-cache-fit` sizes cache and ubatch from free memory/CPUs; borrowing uses the
  compute buffer region that small ubatches do not touch.
- The cache warms up by filling empty slots front-to-back once; it is bounded and optional.

---

## 5. Edge0 flow

Reference source: `C:\Users\rr\Desktop\sources\Edge0`.

Two engines:

- `edge0-infer`: native streaming engine for Edge0 35B (Qwen3.6-35B-A3B + LoRA +
  trained pre-router), built on GGML backends (CPU, Metal, Vulkan). Relevant files:
  `edge0-infer/src/weights/expert_slots.{h,cpp}`,
  `edge0-infer/src/weights/storage.h`,
  `edge0-infer/src/models/edge0_35b/forward.cpp`,
  `edge0-infer/docs/architecture.md`, `edge0-infer/docs/benchmarking.md`.
- `edge0-strata`: fork of Strata for Edge0 145B/120B latent-MoE models; adds latent
  D/U projections, fused prefill/decode kernels, CPU/PCIe share, gfx11 HIP experiments.

### 5.1 Native engine: decode slot pool + prefill temporary banks

```mermaid
flowchart TD
  A[model assets] --> B[measure budget: dense resident + expert slots + session + workspace + staging]
  B --> C[if over budget refuse before reading weights]
  C --> D[decode: one ExpertPool per layer with N slots]
  D --> E[slot stores exact gate/up/down regions; LRU last_used_ eviction; group protection]
  E --> F[predicted routing default: trained pre-router predicts next token later-layer experts]
  F --> G[ExpertPool::prepare predicted ids with background priority while current token computes]
  G --> H[next token: await_ready predicted pending, map ids -> slots, bind graph, launch]
  F --> I[actual routing: per-layer router readback -> prepare ids -> wait -> launch]
  H --> J[prefill: do not use slot pool]
  J --> K[temporary full-layer banks, one or two per layer]
  K --> L[route block tokens; selected expert ids for the block]
  L --> M[read selected layer experts into temporary bank]
  M --> N[ahead mode: double-bank next layer read overlaps current layer compute]
  N --> O[grouped FFN / graph segment for the block]
  O --> P[next layer / next block]
```

Important details from Edge0 source and docs:

- **Memory budget is enforced up front** (`exec::Budget`, `Purpose::experts`, `staging`,
  `workspace`, etc.); a model that does not fit is refused before any weights are read.
- `ExpertPool` is per layer with fixed slots. Each expert has three projection regions
  (gate/up/down); `prepare()` resolves hits first, protects those slots, then chooses an
  unused or LRU victim, starts a write, and supports `urgent` vs `background` priority.
- `Weights::begin_write`/`fill_regions`/`complete` use a writer/staging path; file sources
  can be cached or direct reads. Reads run on a worker queue with background priority.
- Prefill **does not use the per-layer slot pool**. It writes the selected experts of the
  layer into temporary storage banks (`temporary_on`, two banks when ahead mode is active).
  For large blocks (`prefill_read=ahead`, auto above `prefill_ahead_min_tokens=3000`), the
  next layer's expert read overlaps the current layer compute. `prefill_read=layer` reads
  all experts of the layer; `used` reads only the routed set.
- Decode `predicted` routing uses a trained per-layer pre-router (`blk.L.prerouter_*`:
  fc1/fc2/linear_init over hidden state + selected-expert one-hot + previous routing) to
  forecast later-layer expert IDs and prefetch them in the background.
- Edge0 documents that `predicted` **changes output relative to the original router**
  (`actual`); predicted experts are executed for later layers. Under our top-k-authoritative
  rule we cannot adopt predicted execution. We can use the same slot-pool/staging/budget
  machinery with actual top-k routing, and optionally a predictor only for prefetch.
- Graph plans for decode are built once and reused (`SegmentedPlan`), with weight views
  bound to slots. Prefill segments carry residual/FFN/route transfer banks between layers.
- Edge0's native engine is GGML-based; it does not use our grouped HIP MoE kernels.

### 5.2 edge0-strata (145B/120B latent MoE)

- Fork of Strata; latent-MoE support: dense D/U projections, per-layer expert latent
  projections, fused prefill/decode kernels (CUDA; generic/MMQ on HIP), CPU/PCIe share of
  nonresident experts, expert group labels.
- On Windows HIP (RX 7900 XTX gfx1100) measured prompt ingestion ~243 tok/s default,
  ~335 tok/s with `STRATA_LATENT_MMQ=1` (4K), decode ~38-40 tok/s.
- Not directly Qwen4 TI (our model is standard `qwen4exp` routed experts, not latent-MoE),
  but its scheduling ideas match Strata: bounded VRAM cache, host/CPU share, staged
  prefill, layer split, and large prompt chunks.

---

## 5b. Basalt ExpertTier flow (for completeness)

Reference notes: `rdna2ref/BASALT_MOE_STREAMING_NOTES.md`.

```mermaid
flowchart TD
  A[expert lookup per layer] --> B{resident VRAM?}
  B -- yes --> C[return VRAM blob]
  B -- no --> D{host RAM tier?}
  D -- yes --> E[return pinned host blob; CPU may compute concurrently]
  D -- no --> F[queue file read into RAM tier; mark reading]
  F --> G[await reads or continue other experts]
  C --> H[GPU compute]
  E --> I[GPU H2D fetch into scratch or CPU compute]
  I --> J[non-evicting fetch_scratch for cold burst]
  H --> K[combine]
  J --> K
  K --> L[side-stream promotion of repeat misses]
```

Basalt's prefill stager is a ring of 32 pinned buffers with 16 IO reader threads, file
extents read ahead, per-slot DMA events, and a `STAGE - MMQ_GROUP - 1` lookahead.
It keeps a bounded host complement and never requires the full expert pool in RAM.

---

## 6. Comparison

| Dimension | RocmInfer now | Strata | Veltra | llama.cpp MoE cache | Edge0 | Basalt |
| --- | --- | --- | --- | --- | --- | --- |
| Expert source | GGUF slices, whole-expert slots | packed Qwen expert slabs | `.vlt` mmap in place | GGUF host experts + device cache | GGUF/asset expert files (`Source`) | mapped pack extents |
| Full model in RAM | no (bounded 8 GB default) | default full pinned host pool; low-RAM modes exist | no; mmap/page cache | no; host/mmap or cache | no; fixed slot pool / temp banks | optional compact host complement |
| VRAM expert cache | per-layer quota, whole slots | hottest experts in VRAM pool | none | per-device/layer-group slot banks | per-layer fixed `ExpertPool` slots (decode) + temporary layer banks (prefill) | VRAM slots + peer + host + file |
| Host tier | bounded pinned slabs, lazy + 256 MiB seed | pinned host block or file tier/working set | OS page cache | host buffer or mmap; direct I/O ring | file reads through staging; background writes to slots | pinned host tier / file cache |
| Prefill unit | outer chunk loop, often 256 | large chunk up to 8192 | chunk 512 default, configurable | ubatch size chosen by fit | prefill block; layer temporary banks; ahead double-bank above 3000 tokens | prompt groups / ring |
| Expert reuse in prefill | re-reads union per chunk; window/serial fallback | each expert loaded once per chunk; prefill staged layer-by-layer | each unique expert read once per chunk; all its rows together | upload active experts per ubatch; direct I/O overlap | selected layer experts loaded once into temp bank per block; next layer read ahead | stream prompt through expert groups |
| Staging overlap | mostly synchronous; sync per batch/window | double-buffer copy stream + layer-0 pre-stage | CPU in-place; OS reads overlap compute poorly but no duplicate copy | 8-thread direct I/O ring, uploads as reads complete | background `Weights` writes; ahead mode double-banks prefill layers | pinned ring, 16 readers, per-slot events |
| Route sync | D2H route ids/counts per layer (host path) | router+grouped on device; CPU/GPU split by host experts | CPU routing | in-graph slot lookup for small ubatch | actual routing per layer; decode prefill predicted path uses trained pre-router | lookup per layer |
| CPU expert compute | optional, previously net loss/stalled | concurrent CPU pool for host experts in decode | all expert compute on CPU | optional `--moe-cache-cpu-share` | native CPU backend or Vulkan; prefill can differ from decode backend | CPU share with cost model |
| Decode cache policy | heat/LRU, protected pins, prefetch | adaptive swaps + decode LRU | mmap page cache | LRU slot map + warmup + borrow | per-layer LRU slots with group protection; predicted background preparation | decayed heat, admit margin, scratch |
| Main bottleneck today | 23.5 GB H2D / 7 s staging for 0.48 s GPU work | solved by tier + staging + CPU split | solved by no duplicate copy + CSR expert batching | solved by ubatch sizing + direct I/O ring | solved by slot pool + temp banks + background readahead | solved by tier scheduler + staging |

### Why CPU Veltra beats us on prefill

1. Veltra reads mmap'd expert weights **in place**; it never allocates a second host copy or
   copies experts through a pinned ring for every chunk.
2. It buckets all prompt rows by unique expert and reads each selected expert once per
   chunk, using weight-stationary kernels.
3. It does not force a per-layer or per-window D2H route sync.
4. Our trace shows 23.5 GB of H2D and 6.9 s of idle gaps for 478 ms of GPU compute.

### Why Strata's prefill is fast

1. Large prompt chunk (up to 8192) amortizes each expert over many rows.
2. Expert descriptors and a device `slab_ptrs` table let a single grouped route launch
   address every expert (VRAM, host, or staged) without rebuilding per-expert host loops.
3. Prefill host experts are staged through a double-buffered copy-stream ring while the
   layer's attention runs; host experts for decode can be computed concurrently by the CPU.
4. The next layer's host experts are prefetched while the current layer computes.
5. Bounded adaptive swaps update the VRAM set without loading the full pool into RAM.

### Why llama.cpp's cache works

1. Large batches upload only the experts they use; the GPU cache is for decode/small
   ubatches.
2. The direct I/O reader has 8 threads and 32 pinned ring slots; reads overlap uploads.
3. The slot map and copy callbacks avoid per-expert host synchronization.
4. The cache size and ubatch size are fitted to the machine instead of fixed.

---

## 7. Target ROCm architecture

### 7.1 Tiers

```mermaid
flowchart LR
  A[GGUF shard extents] --> B[ExpertStore: exact plane offsets and read_at/mmap]
  B --> C[PrefillStager: pinned host ring + copy stream events]
  B --> D[Host tier: bounded pinned or pageable slots, lazy]
  C --> E[VRAM expert slots: per-layer quotas + staging slots]
  D --> E
  E --> F[Grouped MoE kernels: active-only grid, weight-stationary tiles]
  G[ExpertResidency: slot map, heat, pins, epochs] --> E
  H[Routing plan: device top-k, active mask, compact active expert list] --> F
```

### 7.2 Prefill: layer-major macro-chunk

```mermaid
flowchart TD
  A[prompt chunk up to safe macro limit] --> B[allocate hidden state for macro chunk on device/host]
  B --> C[for each layer l]
  C --> D[run attention/GDN/QSA for all tokens of macro chunk in sub-chunks]
  D --> E[router top-k for all tokens -> compact active expert list]
  E --> F[sort/pack tokens by expert: expert-major CSR]
  F --> G[for each active expert in activation order]
  G --> H[ExpertResidency lookup: VRAM hit / host hit / disk]
  H --> I[PrefillStager ring: read exact blob, H2D on copy stream, event per slot]
  I --> J[grouped gate/up + activation for all rows of this expert]
  J --> K[grouped down + weighted scatter for all rows]
  K --> L[next active expert; reuse slot after consumed event]
  L --> M[shared expert + HC post for all macro tokens]
  M --> N[next layer]
  N --> O[output/logits or next macro chunk]
```

Key rule: **each layer's active experts are loaded once per macro-chunk**, not once per
sub-chunk. The full prompt up to the safe macro limit is held only as the hidden residual
state (e.g. 3806 x 10240 x 4 bytes ~156 MB), not as a second expert copy.

### 7.3 Decode: bounded hot cache + host readahead

```mermaid
flowchart TD
  A[decode token] --> B[router top-k on device]
  B --> C[active expert list stays on device]
  C --> D[ExpertResidency: VRAM slots for hot experts]
  D --> E{all hits?}
  E -- yes --> F[grouped active-only kernels]
  E -- no --> G[host next-layer readahead plan]
  G --> H[read missing experts into bounded host slots / ring]
  H --> I[H2D into VRAM slots or non-evicting staging]
  I --> J[grouped active-only kernels]
  F --> K[deterministic route combine]
  J --> K
  K --> L[shared expert + head]
```

- No speculative VRAM copies; prediction only drives host-tier prefetch.
- Host tier stays lazy; warm seed is capped (e.g. 256 MiB).
- Active-set protection stops current-pass eviction cascades.

---

## 8. ROCm components to write from scratch

The first four are already implemented under `src/moe/` and compile/test:

### 8.1 `src/moe/expert_layout.h/.cpp` (implemented)

Exact whole-expert geometry:

- `ExpertPlaneRef`, `ExpertLayerLayout`.
- 64-byte plane alignment, 4 KiB slot alignment.
- two-bank (`gate_up`, `down`) and three-plane (`gate`, `up`, `down`) builders.
- `make_qwen_expert_layout(gguf, layer, experts, gate_up_combined)`.

Interface:

```cpp
ExpertLayerLayout make_expert_layout(int layer, int experts, bool two_bank,
                                     const GgufTensor* gate, const GgufTensor* up,
                                     const GgufTensor* down);
```

### 8.2 `src/moe/expert_store.h/.cpp` (implemented)

Disk tier:

- `ExpertStore(gguf, mapped_files, layers)`.
- `read_expert(layer, expert, dst)` reads each plane's exact stored bytes into the
  layout offsets.
- `prefetch_expert`/`prefetch_experts` page-cache hints.
- No dequantization, no alternate format.

### 8.3 `src/moe/expert_residency.h/.cpp` (implemented)

Bounded VRAM residency policy:

- Per-layer expert/slot maps and quotas.
- `begin_layer_pass(layer, active_experts, count)` marks the active set for the pass.
- `acquire(layer, expert)` returns a slot or `-1` when every slot is pinned, protected, or
  active-set-protected.
- Victim order: decayed heat, then LRU stamp.
- `pin`/`unpin`, `set_protected`, `note_use`, `decay`, `drop_all`, stats counters.
- Tests assert active-set protection, pin/protected behavior, heat/LRU eviction and
  independent per-layer quotas.

### 8.4 `src/moe/prefill_stager.h/.cpp` (implemented)

Event-gated prefill ring:

- `PrefillStagerConfig{ring_slots, io_threads}`.
- Ring of pinned host slots + VRAM staging slots.
- Worker pool reads `ExpertStore` into host slots.
- Copy stream issues H2D; per-slot `ready` event is awaited by compute stream.
- Callback receives `(expert, device_ptr)` to enqueue grouped kernels.
- Per-slot `consumed` event is recorded on compute stream; copy stream waits before
  reusing that VRAM slot.
- No global stream synchronization inside a layer.

### 8.5 `src/moe/moe_group_plan.h/.cpp` (implemented)

Host-side route/window planner (deterministic and test-covered):

- `build_grouped_route(route_ids, tokens, topk, experts)` produces:
  - `counts[E]`, `offsets[E+1]`,
  - `active_experts` ascending compact list,
  - expert-major `token_rows[routes]`,
  - `route_slot[routes]` mapping original route -> grouped slot,
  - `active_mask[E]`.
- `plan_active_windows(route, quota, dynamic_limit, vram_resident)` partitions active
  experts into bounded windows without owning pins; resident experts first, at most
  `dynamic_limit` missing experts per window, every expert exactly once.
- `make_macro_chunk_plan(prompt_tokens, macro_limit, sub_chunk)` computes layer-major
  macro-chunk and attention/GDN/QSA sub-chunk geometry.

The device-side compact active list and two-bank slot tables belong in the next
implementation step (`moe_route_plan` device wrapper); the CSR/window rules are already
fixed and tested here so the runtime does not re-invent them inline.

### 8.6 `src/moe/moe_grouped_exec.h/.cpp` (implemented and wired)

Status: `MoeGroupedExecutor` and `CompactActiveSet` exist in
`src/moe/moe_grouped_exec.{h,cpp}`. Both `run_grouped_moe_layer` (host-routed) and
`run_grouped_moe_device` (device-routed) launch through it, and the optional
resident device-routed decode path uses it directly; the runtime links `rocminfer_moe`.
Trace op records receive the resolved active-expert bytes via `Trace::update_op_metrics`.

Purpose: replace the current mixed `run_grouped_moe_device`/`run_grouped_moe_layer`
paths with one active-only grouped executor.

Requirements:

- Gate/up and down kernels take a compact active expert list (`slot_table[active_ids[i]]`).
- Expert-major CSR rows: each expert's all token rows processed in one weight-stationary
  tile pass.
- Fused gate+up+SwiGLU/GeGLU epilogue, deterministic route combine.
- No per-batch `stream.synchronize()`; callers own pin/event lifetime.
- Trace fields report launched active experts, rows, bytes and computed bandwidth.

### 8.7 `src/moe/moe_prefill_driver.h/.cpp` (implemented, unit-tested, not yet wired)

Status: `MoePrefillDriver` exists in `src/moe/moe_prefill_driver.{h,cpp}` and is covered by
`tests/moe/test_moe_streaming.cpp`. The qwen35moe runtime still processes one prefill chunk at
a time; wiring the driver into the family forward loop is the next implementation step.

Purpose: layer-major macro-chunk orchestration for Qwen4.

- Holds a macro-chunk hidden residual buffer `[T_macro, hidden]` (device FP32).
- Splits T_macro into safe sub-chunks for existing attention/GDN/QSA kernels.
- For each layer:
  1. run attention for all sub-chunks;
  2. run router and build route plan for the full macro-chunk;
  3. group by unique expert;
  4. stage/load each active expert once;
  5. grouped gate/up/down for all its rows;
  6. shared expert and HC post;
- Only then advance to the next layer.
- Fallback to the existing chunk path for MTP, multi-sequence, or unsupported states.
- Workspace reservation must account for `T_macro x hidden` and staging ring VRAM.

### 8.8 `src/moe/tiered_weight_cache.h/.cpp` (implemented and wired)

Status: `TieredWeightCache` exists in `src/moe/tiered_weight_cache.{h,cpp}` and is tested by
`tests/moe/test_tiered_cache.cpp` (`moe_tiered_cache` CTest). `WeightCache` constructs it over
the expert region of its VRAM pool when the stored layout is used verbatim and delegates its
expert-tier calls to it (`ROCMINFER_RDNA2_NO_TIERED_MOE=1` keeps the legacy inline path).

Purpose: replace ad-hoc host/disk logic in `WeightCache`.

- Owns `ExpertStore`, `ExpertResidency`, bounded host tier (pageable or pinned) and
  injected `PrefillStager`.
- Demand path:
  - VRAM hit -> return;
  - host hit -> H2D with per-slot event;
  - disk miss -> read to host slot or staging ring, then H2D.
- Host eviction:
  - skip prefetch-reserved, active-set-epoch-protected, and in-flight-copy slots;
  - protection is cleared when the expert is consumed;
  - ring-consumed experts are admitted into the bounded host tier (learns hot set).
- Default host budget remains bounded and lazy; warm-start only a small hot seed.

### 8.9 `src/moe/moe_profile.h/.cpp` (to implement)

- Load/save compact routing profile with content fingerprint.
- Separate combined and decode counts; do not mix phase rankings.
- Warm seed distributed per layer, decode-hot first.
- Lookahead prediction is **host-tier prefetch only**; never speculative VRAM copies.
- No JSON truncation rebuild of MDBX; keep full counts in MDBX.

### 8.10 `src/moe/moe_trace.h/.cpp` (to implement)

Required counters per layer/pass:

- expert requests, VRAM hits, host hits, demand disk misses/bytes;
- prefetch launched/consumed/hit-at-use;
- H2D bytes, copies, wait microseconds;
- sync count and route-sync microseconds;
- evictions of unconsumed vs consumed experts, protected skips;
- active window count, selected experts, fallback reason;
- grouped kernel grid/block/bytes/GB/s.

### 8.11 Optional: `src/moe/cpu_expert_share.h/.cpp`

For decode or low-VRAM cases, compute host-resident experts on CPU concurrently with GPU:

- Ryzen 5600X has AVX2 (no AVX-512), so implement exact AVX2 kernels for the GGUF types
  used by Qwen4 (Q4_K/Q5_K/Q6_K and any IQ types present).
- Worker pool reads mapped/pinned host expert blobs in place.
- Deterministic combine order; context-level exactness gate against GPU reference.
- Keep off by default until a measured overlap win and exactness pass.

---

## 9. Implementation order and acceptance gates

1. **Components 8.5-8.7**: route plan + active-only grouped executor + layer-major
   prefill driver.
2. Integrate `ExpertStore`/`ExpertResidency`/`PrefillStager` into the Qwen4 prefill path
   behind an internal switch first; compare against the current host path.
3. Verify greedy IDs identical (`6065 0` Task A baseline) and `ctest 12/12`.
4. Trace the exact same 333-token and 3864-token workloads:
   - no per-expert host route D2H for device path;
   - H2D bytes reduced to one expert pass per macro-chunk;
   - idle gap falls from ~6.9 s to compute-dominated;
   - grouped kernel trace counts active experts, not E.
5. Only then switch defaults and begin family-by-family rollout (qwen35moe, qwen3moe,
   deepseek2, gemma4) using the same components.

Acceptance commands (baseline and candidate):

```powershell
$env:ROCMINFER_RDNA2_DOT4='1'
$env:ROCMINFER_RDNA2_FORCE_MOE_I8='1'
$env:ROCMINFER_RDNA2_KV_INT8='1'
.\build\rocminfer_run.exe 'E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf' 'x' `
  --prompt-file C:\Users\rr\AppData\Local\Temp\opencode\taskA_q4.txt `
  --tokens 2 --context 8192 --chunk 1024 --ids --trace trace_candidate.json
```

Do not claim a prefill or decode win until:

- greedy IDs match the baseline exactly;
- all ctests pass;
- 3-run medians show lower wall time and lower H2D/sync/idle evidence;
- host RAM remains bounded (no full expert-pool preload).
