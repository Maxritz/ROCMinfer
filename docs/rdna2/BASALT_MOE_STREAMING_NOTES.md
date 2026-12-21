# Basalt methods to adapt for disk-backed MoE streaming in ROCmInfer

Reference: `C:\Users\rr\Desktop\RocmInfer\basalt` (MIT; Basalt credits NInfer among its kernel sources).
Basalt is a CUDA/Blackwell inference engine, so its kernels, pack format and CUDA runtime calls are not
used directly. These are the host/expert-tier methods worth reimplementing in native ROCm/HIP for
ROCmInfer.

## 1. Expert homes and cache hierarchy

Basalt's `core::ExpertTier` gives every routed expert a home: a main-GPU VRAM slot, a peer/extra GPU slot,
the pinned host RAM tier, or the read-only mapped pack file. At startup, experts are dealt out in routing
order: hottest into VRAM, then RAM, remainder in the file. The main GPU also keeps movable *copies* in
the remaining VRAM, managed by per-layer LRU; GPU-resident "homes" can stay pinned through a prompt while
copies are lent/borrowed as workspace or KV grows. A compact RAM copy can mirror all experts the GPU
cache does not hold, with per-expert exact sizes (v8 layout), or top up hottest experts up to a RAM budget.

Mapping to ROCmInfer:

- Single RX 6700 XT: **VRAM expert bank/cache** = expert slots (whole-expert blobs or row-group tiles),
  with resident dense/backbone weights, shared experts, router, norms, KV and GDN state outside the cache.
- **Pinned host RAM tier** = bounded double-buffered staging slabs plus optional bounded expert cache/indexed
  slots. Dense weights are already RAM+VRAM resident and never part of this tier.
- **Disk tier** = original GGUF file regions (expert slicing offsets derived from GGUF tensor metadata; no
  conversion/repack), read with async aligned pread/ReadFile.
- Startup placement uses an expert routing profile/hotness rank; adaptive rounds during serving swap the
  most-routed nonresident experts into VRAM for the coldest resident slots, with counts decayed per round.
- Keep per-layer slot quotas so a few hot layers cannot consume the whole VRAM cache; account for
  quantization block sizes, alignment and variable-size experts per expert.

## 2. Expert source abstraction and file IO

`core::ExpertSource` separates lookup/compute from storage with: `blob(layer, expert)`, `resident_blob`,
`pinned()`, `device_alias()` (mapped pinned memory), `prefetch`/`advise_cpu`/`advise_pairs`,
`file_extent(fd, offset)` for direct reads, `copy_blob`, and per-tier read counters. Implementations:

- `FileExpertSource`: memory-maps the experts section as `[layer][expert]` contiguous blobs (fixed stride or
  per-expert exact offsets/sizes); page faults are the initial reads. Optional compact pinned RAM complement
  mirrors experts absent from the VRAM cache, with top-up by routing rank and a file-cache floor left free
  for experts still on SSD.
- `ArenaExpertSource`: loads an experts section once into an anonymous/pinned arena for RAM-resident
  operation, with large-page backing and fallback reporting.

Windows/WDDM implementation notes found in Basalt:

- `core::FileReads` + `platform::DirectFile` use aligned unbuffered reads: `FILE_FLAG_OVERLAPPED |
  FILE_FLAG_RANDOM_ACCESS` with an I/O completion port on Windows (aligned 4K offsets/lengths; aligned
  pieces land straight into destination slots, misaligned ones through a staging buffer). On a mapped pack,
  Windows reads through the OS file cache instead when configured; NTFS serializes unbuffered reads, so
  choose cached vs direct per tier and measure. Unsupported unbuffered files fall back to the file cache.
- `core::PinnedArena`/`pin_ram`: allocate large pages if available (Windows large pages / Linux huge pages),
  register with the driver before touching pages; whole-range registration may fail, so fall back to sliced
  registration then a working-set lock; report the actual backing rather than silently accepting pageable
  memory. It accounts per-page kernel tracking and VRAM page tables for pinned bytes and caps a pinned arena
  at 45% of total RAM under WDDM (and exposes the 50% WDDM host-VMM commit ceiling). Probe HIP/WDDM
  equivalents instead of assuming CUDA numbers transfer.
- Prefill `Stager` (`src/models/qwen4exp/prefill/staging.hpp`): a ring of pinned buffers (32), 16 IO reader
  threads, jobs carrying `fd/offset` for file extents, `pread` in chunks, `advise_willneed` up to 64 jobs
  ahead, and per-slot DMA-done events recycling ring entries. Compute waits on the per-slot copy event.
- `stream.cpp` records a Windows/WDDM lesson: per-layer host readbacks of routing counts cost ~32 ms each
  and serialize an active queue; it disables the readback-based streaming snapshot on Windows/WSL2. For
  ROCmInfer, avoid per-layer D2H routing/count sync in the hot path; keep routing and expert scheduling
  device-resident or asynchronous, and test this explicitly under our WDDM stack.

## 3. Lookup, miss computation and CPU/GPU sharing

Basalt's `ExpertTier::Lookup` returns, per routed expert id: VRAM device blob, peer blob, pinned host blob
(and whether a file read is filling its RAM place), plus repeat-miss history.

- `lookup()` stamps usage, starts file experts reading into RAM-tier places, and marks `reading`.
- `await_reads()` waits for those reads. `start_cpu`/`start_cpu_window`/`start_cpu_rows` run the CPU pool
  over the experts a layer does not hold on the GPU; `finish_cpu()` joins. The GPU computes its resident
  experts concurrently while the CPU pool computes host experts.
- `fetch()` copies some pinned misses over PCIe into VRAM (permanent slots when admitted, or a
  non-evicting `fetch_scratch` for cold bursts so they do not thrash warm LRU); `promote()` copies repeat
  misses to VRAM on a **side stream**, off the token path, in pieces. `mark_gap`/`pump` defer promotions and
  second-card exchanges until the main bus is idle after layer launches.
- For wide windows, `bus_by_rows` splits missed experts between CPU and bus using measured `cpu_us` vs
  `bus_us`: the GPU link takes the share `cpu_us / (cpu_us + bus_us)`, gives the most-routed rows to the
  bus, and groups multiple rows of one expert so its weights cross once.
- Admission policy: `admit_uses`/`admit_margin` avoid swapping equally hot experts; `victim_half_life`
  picks victims by decayed lookup counts rather than pure LRU; copy-count and per-row claim caps bound
  churn; `route-tail-skip` is an optional lossy flag and is not part of our default.
- `fetch`/`promote` artifacts are synced with events; `JoinWord` publishes a release fence before the
  weighted-sum kernel reads CPU/peer rows, because PCIe/CPU writer visibility must be ordered against the
  stream.

Adaptation for ROCmInfer:

- Lookup returns per routed expert: resident VRAM slot, staging-ring slot being loaded from disk, pinned
  host blob for CPU compute, or miss. Group tokens by expert (rows per expert) so one disk read + one
  H2D transfer serves all routed rows in the layer.
- Choose per miss between CPU-compute (from stored blocks in pinned buffer) and GPU-compute (stage into a
  VRAM staging slot and native RDNA2 expert kernel), using measured disk/H2D/CPU/GPU cost and row count.
- Keep a small **non-evicting staging scratch** for cold single-use misses so they do not evict a warm
  routing-profile cache; promote repeat misses on a side stream only at safe gap points.
- Use per-layer/per-expert usage counters for adaptive swap candidates; expose `--expert-profile-save`,
  RAM budget, VRAM reserve, cache size, staging ring depth and CPU-share controls.

## 4. CPU expert pool and precision

Basalt has native CPU expert kernels for its stored quant formats and a worker pool (`kernels/cpu/pool`,
`expert.cpp`, `native_expert.cpp`), with model-specific share policies (for example fixed prompt CPU share
and cost-based decode miss split). Placement can change rounding because CPU and GPU accumulation/order
differ; Basalt documents this under precision.

For ROCmInfer:

- Implement CPU reference/share kernels for our GGUF block formats (initially PTQ1_0/Q4_K/Q8_0 as needed),
  using AVX2 on the Ryzen 5 5600X and exact/independent decoders; keep CPU outputs on the Op oracle path.
- Decide explicitly whether placement-dependent CPU/GPU accumulation is acceptable under the numerical
  criterion or whether each expert needs a fixed reduction order; test both placements against the FP64
  oracle and report deltas rather than assuming bit identity.
- CPU threads compute from pinned staging while RDNA2 kernels run on resident experts; publish completion
  with a release fence/mailbox ordered before the combine kernel (WDDM-safe; no host spin flags assumed
  visible without fences).

## 5. Prefill and long-prompt flow

- Basalt streams prompt chunks through expert groups, staging up to a lookahead ring (`STAGE - MMQ_GROUP -
  1`), copying pinned blobs straight by DMA or unpinned blobs via `Stager` threads into a pinned ring;
  computes resident experts directly; skips copying experts whose route was not used when route metadata is
  safely available; frees/reuses staging slots by events.
- Long prompts may lend/borrow VRAM cache slots and reload afterwards; short prompts/tails use decode
  windows to avoid evicting hot expert cache.
- For ROCmInfer prefill: iterate expert ids in layer order, stage ahead in a bounded pinned ring, coalesce
  all prompt rows routed to an expert, overlap disk reads and H2D with native RDNA2 GEMM tiles, and reclaim
  cache slots only within a planned budget, with trace counters for streamed vs resident vs CPU experts.

## 6. What not to copy from Basalt

- Do not copy CUDA runtime/VMM/stream calls, cuBLAS/Blackwell kernels, TMA/FP4/FP8 matrix paths, `.basalt`
  pack format or its Python server. Reimplement the host tier/scheduler concepts over HIP/ROCm 10.x and
  direct stored GGUF, and write RDNA2 wave32 native expert kernels (`V_DOT4`/`V_DOT8`/`V_DOT2`, DPP/DS,
  LDS <= 64 KiB, direct-to-LDS).
- Do not assume Windows WDDM tolerates CUDA-style readbacks or full pinned arenas: use Basalt's reported
  WDDM lessons as hypotheses to probe on RX 6700 XT / ROCm 10.x, including 4K alignment, unbuffered
  concurrency, VRAM page-table cost of pinned host memory, and large-page availability.
- Preserve MIT attribution for any adapted code/methods; keep Basalt's placement-dependent rounding caveat
  visible in our accuracy reports.
