# Multi-engine MoE comparison, debate, and unified ROCm approach

Engines compared:

- **RocmInfer-Max** (this tree), Qwen4 TI `qwen4exp`
- **Strata** (`C:\Users\rr\Desktop\sources\Strata`) — Qwen4 and Qwen3.8 Flash Next
- **Veltra** (`C:\Users\rr\Desktop\sources\veltra-public`) — CPU C++20 engine
- **llama.cpp** (`C:\Users\rr\Desktop\sources\llama.cpp`) — GGML MoE cache
- **Edge0** (`C:\Users\rr\Desktop\sources\Edge0`) — native `edge0-infer` and `edge0-strata`
- **Basalt** (`C:\Users\rr\Desktop\sources\basalt`) — reference tiering notes

Scope: dense part, routing, expert execution, weights and GGUF reading, eviction, prefill,
decode, attention and kernels.

---

## Part A — Detailed comparison

### A1. Dense part / attention / kernels

| Engine | Dense weights | Dense GEMM / prefill kernels | Attention / recurrence | Decode kernels | Main kernel weakness |
| --- | --- | --- | --- | --- | --- |
| **RocmInfer** | Pinned dense tensors in VRAM when budget allows; Qwen4 `cache_pinned_bytes` ~3.28 GB, dense active bytes ~2.54 GB/token; embeddings/PLE table 29.6 GB mapped and gathered per row | `matmul_i8_tiled64` with DOT4, generic `matmul_tile8_128`, `matmul_f32_rowblock`, `fused_gate_up_silu`, `fused_down_scatter`; code path per linear issue | Qwen4 HC streams (`hc_lo`, `hc_read_combine`, `hc_post`), GDN recurrent + conv, QSA attention; QSA sparse/indexer kernels exist in headers, but earlier measurements showed dense GQA path / under-occupied small grids | `matmul_decode` ~324 GB/s on Qwen4; `matmul_q51_short` ~219 GB/s; `matmul_f32_rowblock` ~230 GB/s; `qwen4_gdn_recurrent_norm` ~386 GB/s; `fused_gate_up_silu` ~283 GB/s | Q5_K/Q5_1/short dense kernels ~219-230 GB/s vs 324; HC/GDN tiny grids and many launches; QSA attention loop is naive/not flash; PLE/embedding gather has host ms; 7,887 kernels for 333 tokens (trace) |
| **Strata** | Dense trunk resident in VRAM; latent D/U projections for edge0-strata; dense weights separate from expert stream | CUDA tensor-core `dense_gemm` with fp16 activation split for prefill; RDNA23 generic/RDNA2 grouped kernels on AMD; fused prompt kernels; HC/GDN/QSA have their own kernels and graph fusion | QSA prompt kernels, GDN WMMA/generic, HC BF16 prefill kernels; attention is integrated in the layer graph | `moe_experts_fused` for N=1; `moe_gu/moe_act/moe_dn` for N<=16; RDNA23 grouped kernels for gfx10/11 | HIP path lacks CUDA tensor-core fused kernels; gfx11 HIP prompt throughput is lower than NVIDIA; gfx1031-specific coverage limited, but architecture separates dense/attention from expert staging |
| **Veltra** | All dense weights in mmap `.vlt`; no GPU | CPU AVX2/AVX-512 K-quant weight-stationary prefill (`T>=64`); packed prefill across prompts; attention/DeltaNet/QSA CPU kernels | CPU DeltaNet/QSA attention; prefix cache/state snapshots for hybrid models | CPU per-token decode; memory-bandwidth bound | CPU memory bandwidth caps decode/prefill; AVX-512 path not on Ryzen 5600X; no GPU acceleration |
| **llama.cpp** | GGML dense tensors resident in backend VRAM or host; mmap GGUF | GGML HIP/CUDA/CPU kernels; graph scheduler; MMQ/MMVQ dequant+matmul; tensor-core paths on supported GPUs | GGML attention/GQA/KV kernels; backend-dependent flash attention options | `llama_moe_cache` slot lookup and copy; GGML MoE graph; CPU share | Kernel performance depends on ggml backend; no proprietary grouped MoE layout specific to Qwen4; expert cache is separate from kernel tuning |
| **Edge0 native** | Dense resident per budget; GGML backends (CPU, Metal, Vulkan); `Purpose::resident_weights` | GGML backend matmuls; graphs built in segments; prefill can run on a different backend from decode; graph plan reuse | GGML attention/delta kernels; segment transfer banks between layers | Decode graph plan reused; per-layer `ExpertPool` slot mapping; `ExpertPool::prepare` background reads | Native engine uses GGML kernels, not custom grouped HIP RDNA2 kernels; predicted routing changes output vs actual; Vulkan/CPU figures only |
| **Edge0-strata** | Latent MoE: dense `D`/`U` projections (Q8/Q4) with latent dimension 1792/1280; fused latent prompt kernels on CUDA, generic/MMQ on HIP | Latent dense GEMM, fused prefill/decode kernels; `STRATA_LATENT_MMQ` on HIP; gfx11 D/U kernels | Latent attention mixers from Strata fork; packed/quantized sparse experts | CPU/PCIe share of latent experts; peer GPU tier; fused latent kernels CUDA-only | Model format is latent-MoE; not Qwen4 TI; fused kernels CUDA-only, HIP uses generic/MMQ |
| **Basalt** | Dense resident; CUDA/Blackwell kernels not portable | Blackwell tensor-core / FP4/FP8 paths, not directly portable | CUDA kernels | Expert tier with CPU/GPU share and staging ring | CUDA-specific; only host-tier/staging concepts portable |

### A2. Routing part

| Engine | Router | Carrier of routing result | Prefetch prediction / knowledge | Authoritative top-k? |
| --- | --- | --- | --- | --- |
| **RocmInfer** | `route_topk_f32` on GPU; normalizes top-k weights; `route_histogram_i32` for counts | In host path: route IDs/weights D2H + `stream.synchronize()`; host builds CSR/counts/grouped IDs; in device path: histogram D2H; active mask H2D per window | JSON/MDBX profile counts and decode split; optional `q4_vram_prefetch` heuristic (measured slower, opt-in); no trained router | **Yes** |
| **Strata** | Device router top-k; grouped route/CSR on device; `slab_ptrs` address all routed experts | Route IDs/counts stay on device for grouped path; host only for scheduling/CPU share where needed | Profile/rank map hot order; adaptive swaps; next-layer routing lookahead; no top-k replacement | **Yes** |
| **Veltra** | CPU router top-k; tokens bucketed per unique expert into CSR (`moe_list_`) | CPU memory; no D2H/H2D | Prefix cache and prompt lookup; `--moe-k`/screened head are explicit lossy research flags off by default; no trained router | **Yes by default** (lossy flags opt-in) |
| **llama.cpp** | Graph router/top-k; slot map lookup | Device slot-map lookup in graph for small ubatches; host for large batch/copy callbacks; optional CPU share | Slot-map LRU; warmup; no trained router; large-batch direct upload | **Yes** |
| **Edge0 native** | Actual model router or trained pre-router (`edge0_35b` LoRA prerouter: fc1/fc2/linear_init over hidden state, selected-expert one-hot, previous routing) | Actual mode: route readback per layer. Predicted mode: predicted IDs executed for later layers; pending preparations consumed when next position matches | Trained prerouter predicts next-token later-layer experts and prefetches in background | **No in `predicted` mode** (docs: output differs from actual); **Yes in `actual` mode** |
| **Edge0-strata** | Latent MoE router; top-k with expert group labels | Device/CPU split; peer/CPU share | Strata adaptive/lookahead mechanisms | **Yes** |
| **Basalt** | Top-k authoritative; lookup per layer | Host/device lookup per expert | Decayed LFU/heat, admission margin, side-stream promotion | **Yes** |

### A3. Expert execution part

| Engine | Grouping | Expert kernel launch shape | Expert compute placement | Notes |
| --- | --- | --- | --- | --- |
| **RocmInfer** | Host CSR in host path; device grouped route in device path; active-window path uses `grid.y=E` (320) even for subset | Grouped gate/up/activation/down; `run_grouped_moe_layer` batches up to 64 experts with `stream.synchronize()` per batch; active window path can be serialized | GPU only (optional CPU share exists but was net loss earlier) | Weakest measured kernel: Qwen4 grouped gate/up ~219 GB/s vs down ~254 and decode dense ~324 |
| **Strata** | Device grouped route by unique expert; `slab_ptrs` per expert; per-code/per-format descriptor | Decode: per-pair or one persistent fused kernel (`moe_experts_fused` for 1 token); prefill: `grouped_gu -> moe_act -> grouped_dn`; each slab row block read once per tile of up to 16 pairs; RDNA23 TN=32 LDS-tiled grouped kernels | GPU VRAM experts for N>16 prefill; CPU pool for host experts in decode; GPU/CPU concurrent | Supports per-expert quant codes, exact size slabs, active/expert-major grouping |
| **Veltra** | CSR tokens per unique expert; one job per unique expert over all token rows | Weight-stationary K-quant prefill kernels for `T>=64`; jobs x row blocks spread over CPU thread pool; one parallel region per MoE | CPU only | Reads each unique expert once per chunk; no per-expert kernel launch/D2H |
| **llama.cpp** | GGML MoE graph; cache slot map; large batches upload experts per ubatch | GGML backend grouped matmul kernels; in-graph cache lookup/copy for small ubatch | GPU cache + host CPU share optional | Cache lookup/copy is part of graph; direct I/O ring overlaps |
| **Edge0 native** | Per-layer `ExpertPool` slots for decode; temporary full-layer storage bank for prefill | Decode: weight view binds slot regions into graph; Prefill: temporary bank for all selected experts in layer; ahead mode double-buffers next layer | Backend (CPU/Metal/Vulkan); prefill can use different backend from decode | Prefill does not use decode slots; memory bounded by layer banks |
| **Edge0-strata** | Latent experts; D/U dense + A expert stage; CPU/Peer/GPU split | Fused latent prefill/decode kernels (CUDA), generic/MMQ HIP | CPU/GPU/peer | Latent model format, not Qwen4 TI |
| **Basalt** | Lookup per expert, CPU/GPU cost model | CUDA kernels; per-expert fetch/scratch | GPU + CPU share | Not portable, concepts only |

### A4. Weights and GGUF / storage reading

| Engine | Format | Host/RAM storage | Reading method | Notes |
| --- | --- | --- | --- | --- |
| **RocmInfer** | GGUF standard shards; no repack, no dequant | Dense pinned VRAM; expert host tier bounded pinned slabs; JSON/MDBX profile (not weights) | `MappedFile` mapping + `read_at` positioned reads; `read_at` uses synchronous ReadFile/OVERLAPPED with per-call event; 4 prefetch workers + 16-slot ring; no direct/unbuffered option | Whole-expert exact slots; repeated per-chunk expert reads; host cache default 8.4 GB lazy; warm seed 64 experts |
| **Strata** | Qwen expert pack (Section 4) with exact expert directory; native GGUF assets for other engines | In q4lite: VRAM pool + pinned host block (full complement); low-RAM/file tier and working-set modes; Edge0-strata has latent D/U files | Load uses 64 MiB staging windows, contiguous copies by file order; prefill host experts staged via copy-stream ring; Linux prompt stream `preadv2 RWF_DONTCACHE/O_DIRECT`; low-RAM file tier lookahead | Exact blob sizes; single `slab_ptrs` table; host RAM default may be full expert pool, with explicit low-RAM modes |
| **Veltra** | `.vlt` custom pack, 64-byte header + JSON + tensor table; K-quant expert rows arranged in 4-row streams | `.vlt` mmap; no separate weight cache | mmap in-place; OS page cache is the only cache; `prefetch` hints possible | No duplicate host copy, no per-chunk H2D; memory use is page-cache working set |
| **llama.cpp** | GGUF shards; optional CPU extra buffer types/repack for specific backends | mmap GGUF; host experts in host buffer/mmap; device MoE cache banks | Direct-I/O reader: 8 threads, `4*n_threads` pinned ring slots, overlaps reads/uploads; pinned experts upload directly; cached/direct mode | `--moe-cache-fit` chooses cache/ubatch from free memory/CPU; `-lm` controls host allocation |
| **Edge0 native** | GGUF asset directory (model.json + tensors) | Dense resident; per-layer expert slot stores; two temporary layer banks for ahead prefill; staging reserved upfront | `Weights` storage/writer with `Source` path/offset/bytes/read mode; cached or direct reads; background worker queue with urgent/background priority | Budget checked before any weight read; model refused if over budget |
| **Edge0-strata** | Latent MoE pack: D/U dense files + experts; gfx11 HIP builds | Dense resident; expert cache/tier like Strata; peer GPU possible | `CreateFileMappingW`/`MapViewOfFile` on Windows for D/U; expert staging/tiers; MMQ prompt path | Distinct latent format |
| **Basalt** | Custom pack format; CUDA-oriented | VRAM/host/file tiers | DirectFile/IOCP + aligned staging ring | Format not portable |

### A5. Eviction and cache policy

| Engine | VRAM eviction | Host eviction | Profile/prediction effect | Failure mode / safety |
| --- | --- | --- | --- | --- |
| **RocmInfer** | Per-layer quota; heat/LRU; static `protected_expert_` pins from JSON profile; active-window pins; new `ExpertResidency` active-set epochs not yet integrated | Heat/LRU with active-set epoch (new), prefetch-reserved skip; ring entries admitted to cache (new); prefetch cannot evict host slots | JSON profile drives protected pins and warm seed; decode profile tiny; prefill profile drops ~28% mass outside top64 | Static pins can lock stale experts; pin leaks/event bugs; host small; prefetch sees only 16 ring slots |
| **Strata** | Hottest-by-profile in VRAM pool; adaptive swaps during serving; optional decode-only LRU (`N<=4`); peer GPU tier | Full host complement or file tier; RAM working-set swaps bounded (4 experts/8 MiB per cycle), `STRATA_RAM_ADAPT`; no full cache preload in low-RAM modes | Profile rank, live decode/prefill counters, lookahead; `STRATA_TINY_CACHE`/adapt flags measured | Host full-complement mode can be RAM-heavy; low-RAM modes trade speed; adaptive switches have measured regressions on HIP so defaults differ |
| **Veltra** | None; OS page cache | OS page cache | Prefix cache for KV/GDN state, not expert weights | Page cache misses become disk reads; no explicit prefetch/eviction policy |
| **llama.cpp** | Per-layer-group slot map LRU; warmup fills empty slots; compute-buffer borrowing | Host/mmap buffer; direct-I/O ring for unpinned; host expert copy optional | Cache size/ubatch fit from free memory; CPU share fraction | In-graph lookup only for small ubatch; large batches upload experts each ubatch |
| **Edge0 native** | Per-layer `ExpertPool` LRU slots, hit slots protected, group protection; `prepare/ready/await/abandon` explicit lifecycle | File reads staged into storage; background/urgent worker queue; temporary prefill banks released after layer; upfront budget enforcement | Trained pre-router predicts decode expert IDs; background preparations; no persistent profile pins | Predicted mode changes outputs; actual mode waits per layer; budget refusal before loading |
| **Edge0-strata** | Strata-like adaptive cache + peer GPU tier; latent experts | CPU/pinned host/peer | Latent model configs / profiles | Model format specific |
| **Basalt** | Decayed LFU + admission margin; non-evicting scratch for cold bursts; side-stream promotion | Pinned host tier; file tier | Routing profile + live heat | Staging/copy event lifecycle central |

### A6. Decode flow comparison

| Engine | Decode flow |
| --- | --- |
| **RocmInfer** | T=1: GPU route top-k -> D2H route ids/weights + spin -> host sort/acquire experts -> H2D meta pointer table -> grouped MoE kernels -> reduce -> shared expert -> HC post. Route sync per layer; host cache/prefetch weak; decode baseline around 20 tok/s, recent short runs 16.4 tok/s; non-linear small kernels significant in decode trace |
| **Strata** | Device top-k -> if N=1 and host experts exist: GPU VRAM experts + CPU AVX pool compute host experts concurrently; or fused persistent `moe_experts_fused` for one token; decode LRU may fill free VRAM slots; graph reuse; QSA/GDN mixers |
| **Veltra** | CPU top-k -> host memory in-place -> per-token expert compute; mmap page cache; optional prompt lookup speculation; output exact by default; no H2D/copy |
| **llama.cpp** | Graph router -> MoE cache lookup (in-graph for small ubatch) -> hits read cache slots; misses uploaded inside graph or computed by CPU share; GPU runs grouped MoE; graph reuse |
| **Edge0** | Router or trained pre-router -> `ExpertPool::prepare` background/urgent -> bind weight views into reused decode graph -> launch; predicted path consumes pending preparations; actual path waits per layer |
| **Basalt** | Lookup per layer -> VRAM/CPU/file tier -> GPU resident + CPU host concurrent -> side-stream promotion |

### A7. Prefill flow comparison

| Engine | Prefill flow |
| --- | --- |
| **RocmInfer** | Outer chunk loop (validation chunk 256; safe cap 1024): for each chunk all layers; host path D2H route sync per layer, host CSR/group, grouped MoE in batches with sync per batch; expert union per chunk. Trace for 333 tokens/chunk1024: device span 7.36 s, kernel sum 0.478 s, idle gaps 6.88 s, 23.5 GB H2D, 50 syncs. Host path full Task A chunk 1024: 123.4 tok/s, IDs `6065 0`; 24 GB pinned host: 138.6 tok/s but rejected; chunk 256 host: 55 tok/s |
| **Strata** | Large prompt chunk up to 8192; layer-by-layer within chunk; host experts staged via double-buffered copy stream while layer 0 attention/embed runs; CPU/GPU split for host experts; grouped/weight-stationary kernels; `slab_ptrs` device table; no per-layer host route sync for device path; gfx11 HIP ~335 tok/s 4K prompt with MMQ (805+ tok/s 5.3K/21K with tuning) |
| **Veltra** | Chunk 512 default (configurable); packed prefill across prompts; unique-expert CSR; each expert read once per chunk from mmap; weight-stationary K-quant kernels; no copy stage; CPU page cache; prefix cache |
| **llama.cpp** | Ubatch auto-sized; large batches upload experts per ubatch; direct-I/O reader 8 threads / 32 ring slots overlaps reads+uploads; graph MoE |
| **Edge0** | Prefill blocks; per-block per-layer temporary storage banks; actual routing; reads used experts (or all layer experts) into temp bank; ahead mode double-banks next layer for blocks >=3000 tokens; graph segments with transfer banks; can run prefill on different backend (Vulkan/Metal) from decode CPU |
| **Basalt** | Prompt groups streamed through expert groups; 32-slot pinned ring, 16 IO readers, lookahead `STAGE - MMQ_GROUP - 1`; GPU/CPU share |

### A8. GGUF reading / host memory details

- **RocmInfer**: `MappedFile` uses mapping and an OVERLAPPED read handle. `read_at` creates/destroys an event per read (`CreateEventW`/`CloseHandle`), so per-plane reads have extra host cost; no direct/unbuffered read; no IOCP queue; prefetch plan is global single-layer generation and gets superseded; host cache pinned slabs with WDDM memory pressure risk.
- **Strata q4lite**: expert directory from pack, exact per-expert sizes; load reads Section 4 in 64 MiB windows; placement by file order; pinned host block; low-RAM file tier with `pread`/lookahead/uncached prompt stream on Linux; Windows uses normal file cache for prompt stream.
- **Veltra**: `.vlt` file mmap, 64-byte aligned tensors, no per-read event, no secondary buffer; K-quant kernels read mapped weight streams directly; page cache is the only tier.
- **llama.cpp**: GGUF mmap; direct-I/O reader with 8 threads and 32 ring slots; `ReadFile` overlapped on Windows; `O_DIRECT`/`preadv2` on Linux; pinned host experiments upload directly; `--moe-cache-mib` and `--moe-cache-cpu-share`; optional repacked CPU extra buffer types.
- **Edge0 native**: asset files with `Source { path, offset, bytes, layout, read_mode }`; `Weights::begin_write` + `fill_regions` + `complete` with staging reserved before read; `ReadFile` worker queue urgent/background; budget enforcement; direct reads on supported platforms.
- **Edge0-strata**: latent D/U files mapped with `CreateFileMappingW`/`MapViewOfFile` on Windows; expert tiers like Strata; gfx11 HIP builds with MMQ and D/U kernels.

---

## Part B — Overlay with RocmInfer: what is actually wrong

### B1. Data movement is the dominant cost

Measured Qwen4 prefill trace (333 tokens, chunk 1024):

```text
trace_kernel_count=7887
device_span_ms=7361.61
kernel_sum_ms=477.706
idle_gap_us=6.8839e6
h2d_ops=11347
h2d_bytes=23,532,009,532
host_syncs=50
```

- GPU kernels occupy 478 ms of 7.36 s.
- 93% is waiting on host reads, H2D, and syncs.
- `gather.dequant_rows` alone reported `host_ms=316` for 333 tokens (PLE/embedding page faults/syncs).
- Current grouped active-window path is not a fix: it serializes windows, launches over all `E=320` experts even for a subset, leaks/pins slots, and falls back to host path.
- Increasing pinned host cache to 24 GB raised prefill to 138.6 tok/s, but that violates the bounded streaming design and 32 GB OOMed on WDDM.

### B2. Prefill architecture is wrong for streaming MoE

- We loop `for chunk -> for layer`. Every chunk re-reads essentially all experts of every layer (union saturates at 320 experts by ~200 tokens).
- Edge0/Strata/Veltra all load each layer’s selected experts once for the prefill block/prompt, then compute all rows of that layer.
- Our active-window path tries to patch this with small windows instead of loading a layer bank; Edge0 uses temporary layer banks; Strata uses large chunks and `slab_ptrs`; Veltra uses CSR unique-expert with mmap in place.
- We need **layer-major macro-chunk prefill**: hold the residual state for the prompt/macro-chunk; for each layer, route all rows, group by unique expert, load each active expert once into a bounded VRAM temp bank/staging ring, compute all rows, then advance layer.

### B3. Route sync and host-side grouping are in the critical path

- Host path copies route IDs/weights D2H and synchronizes per layer.
- Device path reads histogram counts D2H and uploads active masks per window.
- Strata/llama/Edge0 keep route results device-resident for the grouped path; only decode actual mode in Edge0 reads back.
- We need a stable device route plan: top-k on device, compact active expert list, device CSR/token rows, device slot table double-buffered, one small miss/active D2H only when partial residency forces host staging.

### B4. Cache/profile policy is wrong

- JSON profile stores top-64 per layer; Qwen4 profile route total 2,316,175 with `dropped_mass=658,049` (~28% missing), decode profile `route_total=480` (essentially one token).
- Static `protected_expert_` pins based on profile can lock stale experts; `hidden`/decode counts are not live.
- Warm start had loaded thousands of experts into pinned RAM; now capped to a 256 MiB / 64-expert seed, but profile should only be a hint.
- Host cache admission/prefetch: prefetch can only use free host slots (16-slot ring after fill), so the host tier does not continually learn live hot experts even with the new ring admission.
- Edge0 avoids this with per-layer fixed slot pools + LRU + explicit background writes; Strata uses adaptive swaps and bounded RAM working-set; llama.cpp uses slot-map LRU + direct I/O + fit sizing.

### B5. Kernels and attention are not yet the first bottleneck in prefill, but they are bad enough for decode and warm paths

Our measured/known kernel gaps:

- Qwen4 decode: `matmul_decode` ~324 GB/s; grouped gate/up ~219 GB/s; grouped down ~254 GB/s; `matmul_q51_short` ~219 GB/s; `matmul_f32_rowblock` ~230 GB/s.
- Grouped gate/up is the lowest-bandwidth MoE kernel across families (gemma4 184 GB/s IQ2_XS, qwen35moe 197, qwen3moe 216, qwen4 219, deepseek2 222); down is 254-333; decode GEMM 271-348.
- Attention/GDN/HC:
  - Qwen4 QSA decode attention has small grids (8 blocks at T=1 in older trace), no flash/GQA sharing, rereads KV; indexer exists in headers but earlier path was dense GQA.
  - HC/GDN kernels: `group_rmsnorm` 4 blocks, `hc_lo` 1 block, `hc_read_combine` 1 block, `gdn_controls` 1 block, `gdn_recurrent` 32 blocks; many launches (e.g., `qwen4_hc_read_combine` 18.46 ms, `group_rmsnorm` 12.99 ms, `route_topk` 11.01 ms in the earlier decode trace).
  - PLE/embedding gather: mapped row faults + sync, `gather.dequant_rows` host_ms 316 in the 333-token trace.
  - Qwen4 shared expert: `fused_gate_up_silu` ~283 GB/s; `fused_down_scatter` ~179 GB/s on DS2; shared `scale_add` separate.
- Many small kernels are not fused; graph/plan reuse is absent; route/head syncs remain.

### B6. What Edge0/Veltra/Strata/llama.cpp do that we should adopt

| Problem | Reference mechanism | Adopt? |
| --- | --- | --- |
| Prefill re-reads experts per chunk | Edge0 temporary layer banks; Strata large chunks + layer staging; Veltra unique-expert CSR | **Yes**: layer-major macro-chunk + temp layer VRAM bank/ring |
| Per-layer route sync | Strata grouped route on device; llama in-graph cache; Edge0 actual route only when needed | **Yes**: device route plan + CSR, no host route loop |
| Host staging serial | Strata copy-stream ring; llama direct I/O 8 threads x 32 slots; Edge0 background writes; Basalt 16-reader ring | **Yes**: event-gated ring + background writer queue with head room |
| Host RAM copy | Veltra mmap in place; llama mmap/host/direct ring; Strata file tier/low-RAM modes | **Yes**: mmap/page-cache default for cold data; bounded pinned ring; no full pool preload |
| Eviction thrash | Strata adaptive swaps; Edge0 per-layer LRU slot pools; Basalt admission margin; llama slot map LRU | **Yes**: per-layer LRU/heat + active-set protection; no static large profile pins |
| Decode expert pool | Edge0 per-layer fixed slot pool; Strata VRAM+CPU split; llama cache lookup | **Yes**: fixed per-layer slot pools, live LRU, optional CPU share only after exactness |
| Prefill/Decode split | Edge0 prefill temp banks vs decode slot pool; Strata prefill staging vs decode LRU | **Yes**: separate prefill path from decode cache |
| Graph reuse | Edge0 `SegmentedPlan`; llama graph; Strata graph plans | **Yes**: decode graph plan reuse once route/slot map is device-resident |
| Kernel weakness | Strata RDNA23 TN=32 LDS-tiled grouped kernels; Veltra weight-stationary; Edge0 grouped graphs | **Yes**: active-only grid, TN=32/weight-stationary tiles, fused epilogues |
| Attention weakness | Strata QSA prompt/GDN WMMA; llama GGML attention; Edge0 graph attention | **Yes**: flash/split-KV QSA, shared K/V GQA, GDN fusion, HC fusion |
| Predictor | Edge0 trained pre-router (but changes output); Strata lookahead/adaptive | **Only as host prefetch hint**; do not execute predicted experts |
| JSON profile | Edge0 has no persistent profile; Strata profile is ranking only | **Use profile only as warm seed/order hint**; live counters/LRU authoritative |

---

## Part C — Three-way, one-turn-by-turn debate

Three analysts:

- **K (Kernel/GPU maximalist):** "We need better GEMM and attention kernels."
- **S (Streaming/cache architect):** "Fix the data movement and prefill/decode tiering first."
- **X (Skeptic/measurement):** "Prove it with the trace and correctness; reject every change that cannot be measured."

### Turn 1 — K (Kernel maximalist)

Kernel time is not zero: 478 ms kernel sum in the 333-token prefill trace, 7,887
launches, grouped gate/up 219 GB/s vs decode matmul 324 GB/s, Q5_K short kernel 219 GB/s,
Q5_1 `matmul_tile8_128` ~230 GB/s, QSA attention naive GQA, HC/GDN tiny grids,
`hc_read_combine` 18.46 ms, `group_rmsnorm` 12.99 ms, `route_topk` 11.01 ms in the decode
trace, PLE/embedding mapped row gather 316 ms host time for 333 tokens.

The kernels we should fix first, in order:

1. **Grouped MoE active-only grid and tile layout.** Our active-window path launches
   `grid.y=E=320` even for 22-expert windows; grouped gate/up is 219 GB/s while down is
   254 GB/s and decode dense is 324 GB/s. Strata's RDNA23 grouped kernels use TN=32
   LDS-tiled, per-code tile lists, and per-expert slabs. We should build compact active
   lists (already planned in `moe_group_plan`) and launch only active experts, with
   weight-stationary row tiles and fused gate/up/SwiGLU.
2. **Dense kernel specialization.** Q5_K/Q5_1/short dense at 219-230 GB/s vs decode matmul
   324 GB/s. Use packed dot/tiled kernels with token tiles 8/16/32, LDS x staging, shared
   scales, and no per-8-token weight rereads. Fuse gate/up/SwiGLU and down/scatter.
3. **Attention.** QSA/GQA should share K/V across query heads and use flash/tiled prefill
   plus split-KV decode; add the QSA indexer/sparse path with deterministic block selection
   and tail handling. Qwen4 QSA currently has dense GQA behavior and under-occupied grids.
4. **Small nonlinear kernels.** Fuse `group_rmsnorm` + `hc_post`, `hc_lo` + `hc_read_combine`
   where safe, fuse QSA extract/gate/scale_add into epilogues, fuse PLE gate/conv/add,
   and reduce GDN control/prep/recurrent launches.
5. **PLE/embedding gather.** Replace mapped page faults + per-row sync with a bounded
   aligned page cache and batched async gather; this is 316 ms host time in one trace and
   is unambiguously a prefill win.

But K is clear that kernel micro-optimizations are bounded by the 6.9 s of idle staging
gaps: grouped kernels cannot fix 23.5 GB of H2D and 50 host syncs.

### Turn 2 — S (Streaming/cache architect, responding to K)

K is right that the kernels are bad, but prefill is not kernel-bound today: 478 ms kernel
inside 7.36 s span, 6.88 s idle gaps, 23.5 GB H2D. Your kernel work would raise the 478 ms
side while the 6.9 s staging side stays.

The architecture we need, using the winning mechanisms from Edge0/Strata/Veltra/llama.cpp:

1. **Two separate paths, as Edge0/Strata do:**
   - **Prefill:** layer-major macro-chunk with temporary layer VRAM banks.
     Route all tokens of the block per layer; load only that layer’s active experts once;
     compute all rows; advance layer. Use two temp layer banks to prefetch the next
     layer while the current layer computes when the block is large (Edge0's ahead mode,
     Strata's prefill staging, Basalt's ring). This cuts expert traffic from 16 chunk
     passes at chunk 256 to one pass per prompt, without loading the full pool into RAM.
   - **Decode:** per-layer fixed expert slot pools with live LRU and exact preload/evict
     lifecycle (Edge0 `ExpertPool`): hits first, protected hits, LRU victim, background
     urgent/background writes with explicit begin/ready/await/abandon. No JSON-driven
     static pins.
2. **Device-resident routing.** Keep the route/active list/CSR on device; publish a
   compact active expert list; a small D2H only if partial residency truly needs host
   staging. Our D2H route sync per layer is pure overhead (Strata/llama show it is not
   required; Edge0 actual mode only pays it because it uses live router before staging).
3. **Source and staging tiering:**
   - Default cold expert source is mmap/page cache, as Veltra/llama use; do not duplicate
     the whole expert set into pinned RAM.
   - Keep a bounded pinned staging ring and per-slot HIP events (our new `PrefillStager`);
     use background worker reads + copy-stream H2D; no global sync per batch/window.
   - Windows direct I/O is optional; otherwise use `ReadFile` with reused OVERLAPPED
     events and a real IOCP-style queue rather than per-read `CreateEventW`.
4. **Cache policy:** exact per-layer slots, per-expert geometry, active-set epoch
   protection, live heat/LRU; profile only as a small warm seed and priority hint; no
   full-pool preload, no 24 GB pinned host experiment.
5. **Route plan:** active-expert compact list + double-buffered per-layer slot tables
   (two banks with HIP events), so slot table writes never race kernels.

Only after this does K's kernel plan become the dominant remaining lever, especially for
decode and long-context QSA.

### Turn 3 — X (Skeptic/measurement, responding to both)

Both of you are partially right, but the current evidence must drive the order and forbid
more bandaids.

Evidence we have:

- Prefill 333 tokens chunk 1024: `device_span=7.36 s`, `kernel_sum=0.478 s`,
  `idle=6.88 s`, `h2d=23.5 GB`, `syncs=50`.
- Host path Task A chunk 1024: `123.4 tok/s`, IDs `6065 0`.
- Host path Task A chunk 256: `55 tok/s`, IDs `6065 0`.
- 24 GB pinned host: `138.6 tok/s` prefill, rejected because it breaks bounded streaming;
  32 GB host OOMed on this Windows/WDDM box.
- Current active-window path failed multi-window with `WeightCache: no expert slot`.
- Qwen4 profile JSON: `prefill route_total=2,316,175`, `dropped_mass=658,049` (~28% of
  mass outside top-64 hot list); `decode route_total=480` (essentially one token).
- Kernel bottlenecks: grouped gate/up 219 GB/s vs dense decode 324; Q5_1 ~219-230;
  `hc_read_combine` 18.46 ms / `group_rmsnorm` 12.99 ms / `route_topk` 11.01 ms in the
  earlier decode trace; 7,887 kernel launches for 333 prompt tokens.
- QSA/attention: under-occupied/small grid at T=1, no flash/split-KV; QSA sparse indexer
  exists in the code now, but long-context attention is not proven at 8K.

What X rejects:

1. **No more cache-size band-aids.** 24 GB pinned is not the design; default bounded lazy
   cache stays.
2. **No full-pool RAM preload and no static JSON pins** until live residency is measured.
3. **No enabling predicted routing/Edge0 pre-router execution** because it changes output
   and violates top-k authoritative.
4. **No speculative VRAM copies** (`ROCMINFER_RDNA2_VRAM_PREFETCH`) as a default; previous
   measurement was 14-25% slower.
5. **No kernel-only claim** until the trace shows staging is no longer the dominant gap.
   Conversely, no "architecture-only" claim until the kernel/attention work is measured on
   the same IDs.

What X requires for acceptance:

- All changes must preserve greedy IDs (`6065 417` Task A after the 2026-12-27
  `matmul_decode_kernel` staging fix; the earlier `6065 0` came from the buggy IQ4_NL
  single-token path) and pass `ctest` (currently
  12/12, including `moe_streaming` and `pure_rocm`).
- Each change must report 3-run medians, prefill/decode tok/s, IDs, H2D bytes/ops, syncs,
  idle gap, kernel sum, per-kernel grid/block/bytes/GB/s.
- Correctness run must include long-context KV INT8 (`ROCMINFER_RDNA2_KV_INT8=1`) and
  repeated prompt plus similar Task B for profile reuse.
- No hidden RAM/VRAM overcommit: report `host_slab_bytes`, `cache_slots`, `pinned_slots`,
  `workspace_bytes`, and WDDM-free VRAM.

### Debate consensus: unified better approach

All three analysts agree on the same ordered plan:

1. **Correctness and baseline first**
   - Keep the host path as the reference at chunk 1024 (correct IDs, 123 tok/s).
   - Do not use the broken active-window path as the benchmark baseline.
   - Keep `moe_streaming` tests and add GEMM/oracle correctness gates.

2. **Prefill architecture (S first, K second)**
   - Implement **layer-major macro-chunk prefill** with temporary layer banks:
     - for each macro-chunk `T` (e.g. up to 3806/4096 tokens, bounded by workspace),
     - for each layer: attention/GDN/QSA over all sub-chunks; router over all rows;
       active-expert list; expert-major CSR; load each active expert once into a temp
       layer bank or staging ring; grouped gate/up/down over all its rows; shared expert;
     - double-bank temp layer prefetch for the next layer when `T` is large (Edge0 ahead
       mode / Strata prefill staging).
   - Keep temp banks bounded (one/two layers), not the full expert pool.
   - Preserve existing per-layer decode/state ordering and exact output.

3. **Staging and I/O (S + X)**
   - Use the implemented `ExpertStore` + `PrefillStager` ring with per-slot ready/consumed
     events and copy stream.
   - Prefer mmap/page-cache reads for cold data; bounded pinned ring only for active
     transfers; no full host copy.
   - Reuse OVERLAPPED events per worker; queue depth >= 4-8 with coalesced plane reads;
     no per-read `CreateEventW`.

4. **Decode execution (S + K)**
   - Separate per-layer `ExpertPool` from prefill temp banks.
   - Device route plan: compact active list + slot table double buffers + per-layer slot
     map; no per-layer host route D2H for resident top-k; small miss flag only.
   - Reuse decode graph plans (Edge0/llama pattern) once slot mapping is device-stable.
   - Optional CPU expert share only after exactness and measured overlap.

5. **Kernel and attention work (K)**
   - Active-only grouped MoE launch; weight-stationary tiles; TN=32 LDS-tiled grouped
     gate/up/down; fuse gate/up/SwiGLU and down/scatter; per-code/format dispatch.
   - Fix dense Q5_K/Q5_1/short matmul kernel throughput and token tiling.
   - QSA: sparse indexer + block selection + flash/split-KV GQA sharing; determinism tests.
   - Fuse HC/GDN/RMSNorm small kernels; reduce launches.
   - PLE/embedding gather: bounded aligned page cache + async batch gather; remove per-row
     sync.

6. **Profile/cache (X)**
   - JSON/MDBX only as small warm seed/order hint; never bulk preload; never static pin
     most of a layer; live `ExpertResidency` counters + active-set epochs + LRU/heat are
     authoritative.
   - Keep host tier bounded and lazy; report hit/miss/prefetch counters at end of run.

7. **Validation gates**
   - Every stage: build `-j 9`, all ctests, Task A IDs exact, long-context KV INT8, Task B
     similar-prompt validation, 3-run medians, trace with H2D/sync/idle/kernel breakdown.
   - Only after prefill and decode both improve with identical IDs begin family-by-family
     rollout.

---

## Part D — Target file/component map

Already implemented and tested (`12/12`):

```text
src/moe/expert_layout.h/.cpp       exact expert plane/slot geometry
src/moe/expert_store.h/.cpp        stored GGUF expert reader + page hints
src/moe/expert_residency.h/.cpp    bounded per-layer slot/LRU/pin/epoch policy
src/moe/prefill_stager.h/.cpp      pinned+VRAM ring, per-slot ready/consumed events
src/moe/moe_group_plan.h/.cpp      active list, CSR, safe windows, macro plan
tests/moe/test_moe_streaming.cpp   layout/residency/route/window tests
```

Next components to write:

```text
src/moe/moe_route_plan.h/.cpp      device route/active list/slot table double buffers
src/moe/moe_grouped_exec.h/.hip    active-only grouped kernels + weight-stationary tiles
src/moe/moe_prefill_driver.h/.cpp  layer-major macro-chunk prefill using temp layer banks
src/moe/tiered_weight_cache.h/.cpp integrate ExpertStore/Residency/PrefillStager
src/moe/moe_profile.h/.cpp         warm seed / lookahead hint (never execution authority)
src/moe/moe_trace.h/.cpp           end-of-run counters and trace traps
```

The immediate next implementation should be **moe_route_plan + moe_prefill_driver +
active-only grouped executor** wired behind a switch, keeping the current host path as
the reference. That is the shortest path to moving prefill from staging-bound to
compute/kernel-bound while keeping the bounded streaming cache and exact top-k routing.
