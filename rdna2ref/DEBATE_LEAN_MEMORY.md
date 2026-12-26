# DEBATE_LEAN_MEMORY

**Adversarial review: leanest VRAM+RAM load and fastest prefill/decode for the RDNA2 streaming MoE runtime**

Scope: `C:\Users\rr\Desktop\RocmInfer\ninfer-latest` (working tree, `src/rdna2/` untracked backend, reviewed read-only),
reference fork `C:\Users\rr\Desktop\RocmInfer\ninfer-all-RDNA` (the prompt's `infer-all-RDNA` path does not exist;
the working reference is `ninfer-all-RDNA`), Basalt `C:\Users\rr\Desktop\RocmInfer\basalt`.
The only file written by this review is this document.

Evidence labels used throughout:

| Label | Meaning |
|---|---|
| **[H]** | Measured from the actual GGUF headers on this host (read-only parser; scripts kept in `%TEMP%\opencode`, not in repo). |
| **[C]** | Code-verified by reading the exact file and line cited. |
| **[D]** | Documented measurement from existing repo docs (kept in `docs/rdna2/`, e.g. `STREAMING_MODELS.md`, `MOE_EXPERT_TIER_RESEARCH.md`). |
| **[G]** | H-W probe / g0 fact from `build/rdna2-dev/bin/ninfer_rdna2_g0_probe.txt`. |
| **[E]** | Derived arithmetic or projected estimate from [H]/[C]/[G], **not measured end-to-end**. |
| **[U]** | Unverified / needs a GPU experiment; stated as a hypothesis with the deciding experiment. |

Hardware/probe context **[G]**: RX 6700 XT `gfx1031`, 20 WGP / 40 CU, wave32, `vram_total=12,868,124,672 B`
(12.0 GiB = 12,272 MiB), `free=12,720,144,384 B` (12,131 MiB), L2 3 MiB, max LDS 64 KiB, large BAR off,
kernel bandwidth probe 372.5 GB/s, `pin 16 MiB=2.08 ms / 256 MiB=25.7 ms / 1 GiB=102.6 ms`,
I/O probe `64 MiB, 256 x 256 KiB reads: sync 1,033.8 MB/s, async 974.2 MB/s, overlap_enabled=0, random_access=0`,
mapped host round-trip ok. Windows 11 WDDM, 48 GB host RAM.

---

## 1. Executive verdict — what actually limits the engine

The engine is not kernel-bound. It is **host- and memory-hierarchy-bound**, and the three-tier cache added
recently solves the *wrong* unit of work (1 MiB tiles) with the wrong budgets (4 GiB host tier) and blocks
itself with a default 5 s planning phase that is billed to prefill.

The ten highest-leverage findings:

1. **DeepSeek-V2-Lite prefill regression 3 s → 8 s is explained by code**: `plan_query_cache()` runs by
   default (`query_plan_seconds = 5.0`, `include/ninfer/rdna2/engine.h:35`) **after** the prompt loop but
   **before** `prefill_end` is sampled (`src/rdna2/runtime/gguf_runtime.cpp:3837-3856`, call at `:3848`).
   Up to 5.0 s of expert preloading is counted as prefill. For the 21-token smoke prompt, DS2 touches
   ~1,432 distinct experts **[E]** (224 fewer than the ~1,400-expert VRAM capacity after dense pinning),
   so the planner loads ~8 GB and the 5 s deadline can bind. The planner also calls
   `drop_streaming_entries()` (`:1039`) and throws away the warm prefill tiles before reloading them.
   Decision tree and confirmation test in §5.1.
2. **Host RAM cache default is 4 GiB on a 48 GB host** (`engine.h:31`), with 1 MiB **pageable heap** slots
   (`gguf_runtime.cpp:448,303-306`) and pure LRU (`:342-357`). At 1 MiB tiles this holds only ~13.3% of Qwen4
   experts (1,365/10,240), ~5.6% of DS41 (433/7,680), ~12.7% of Qwen3-MoE, while DS2 would fit almost all.
   An auto budget of ~40.8 GiB (47.8 GiB visible − 6 GiB OS floor − ~1 GiB fixed) holds **100% of Qwen4,
   DS2 and Qwen3 experts and 66.3% (5,095/7,680) of DS41** with exact whole-expert slots. **[H][E]**
3. **1 MiB tiles waste 8–11 GiB of slot capacity per large model** and force per-tile kernel launches:
   Qwen4 main experts need 30,720 slots (30.0 GiB) for 19.08 GiB of payload; DS41 72,576 slots (70.9 GiB)
   for 61.50 GiB; Qwen3-MoE 37,632 slots (36.75 GiB) for 28.61 GiB; DS2 10,752 slots (10.50 GiB) for
   8.87 GiB. **[H][E]** Consequences: at the real auto budget (10,224 MiB on this card), **DS2 misses all
   experts by 1,339 tiles (~1.31 GiB), but with exact whole-expert slots all 1,664 DS2 experts (9,086 MiB)
   fit in the 9,413 free slots**; Qwen4 VRAM expert capacity rises 2,486 → 4,091 (+64.6%); DS41 495 → 592
   (+19.6%); Qwen3-MoE 2,962 → 3,316 (+12.0%). **[H][E]**
4. **DS41 dense pinning is incomplete at init and self-destructively opportunistic later.** Startup pins only
   2.372 GB of 5.626 GB per-token dense. The remaining 3.254 GB (`attn_output_b` 1.153 GB, `attn_output_a`
   0.923 GB, shared experts 0.973 GB, routers 79 MB, compressor/indexer ~122 MB) enter via
   `linear(..., want_pin=true)`, pin themselves during the first prefill (`:251`, `:254`), and — because
   `upload(..., cache_host=true)` (`:255`, `:384-403`) also copies dense misses into the host tier — **steal
   ~3.2 GB of the 4 GiB host cache with tiles that are concurrently pinned in VRAM**. At `--cache-mib 4096`
   or lower, DS41 streaming dense pinning fills `slots-2` (4,094 of 4,096) and leaves **2 slots for all
   experts** — a pathological thrash regime. **[C][E]**
5. **Every decode token and prefill chunk performs per-layer host synchronisation** to read routing ids:
   Qwen4/DS41 40 syncs, DS2 26, Qwen3 84; DS41 adds 2 syncs per indexer-source layer (8 layers → 16), plus
   per-chunk `PinnedBuffer::allocate` + `stream.synchronize()` for positions, `lookup_rows_dequant` end syncs,
   and double logits syncs. Basalt measured on Windows 11 WDDM that a per-layer host readback of routing
   counts costs **~32 ms per layer regardless of stream** (`basalt/.../prefill/stream.cpp:38-47`); on this
   stack that is a hypothesis to measure with the existing sync rows in the trace, but the current trace
   already shows 124 host syncs and 90% host/sync/IO time in a 2+2 token DS41 run **[D]**.
6. **The cache upload path copies every miss twice and reads serially**: `MappedFile::read_at` holds a
   per-file mutex, does `SetFilePointerEx` + buffered `ReadFile` per 1 MiB tile (`artifact/mapped_file.cpp:177-212`),
   reads into a 2×1 MiB pinned bounce buffer, then `memcpy`s into a pageable host slot and issues H2D
   (`gguf_runtime.cpp:374-419`). On a host-tier hit it `memcpy`s the host slot back into the bounce before H2D.
   `MappedFile::prefetch()` (`mapped_file.cpp:153-175`) is never called. No overlapped/IOCP/worker reads,
   no whole-expert extents, no overlap of expert *e+1* read with expert *e* compute.
7. **Per-tile launches**: `linear()` loops 1 MiB tiles and launches one `matmul_f32` kernel per tile
   (`gguf_runtime.cpp:968-978`, `ops/ggml_ops.hip:790-816`). DS41 touches ~5,546 dense tile launches and
   ~2,268 expert tile launches per decode token (~8,300 launches) **[E]**; whole-slab pointers cut DS41
   dense launches to one per projection (~600) and expert launches from 9.45 to 3 per expert.
8. **DeepSeek-V4-Flash (43 layers, 160 experts, 48.70 GB experts) is not implemented at all.** Its
   architecture is `deepseek4` **[H]**; `GenericRuntime` dispatches only `qwen3moe`, `deepseek2`,
   `deepseek41`, `qwen4exp` (`gguf_runtime.cpp:874-893`, `:3573-3583`) and throws otherwise. This is a
   model-implementation workstream (hash routing first 3 layers via `ffn_gate_tid2eid.weight`, REAP
   compact layout 160/256, ratios 4/128, 21 indexer layers, compressor APE, etc.), not a cache tweak.
   Also note the local "DeepSeek-V4.1" has **192 experts**, not 160 **[H]**.
9. **Eviction is O(slots) with a hash lookup per slot per miss** (`WeightCache::alloc_slot`,
   `:308-334`, `heat_of` at `:321`), and host LRU is O(host_slots) per miss (`:342-357`). With 1 MiB
   fragmentation, a 64-token DS41 chunk can trigger ~52k evictions × ~4,678 slots ≈ 243M hash lookups;
   Qwen4 64-token ~19k × ~7,458 ≈ 142M **[E]** — seconds of pure CPU hidden inside "linear" host time.
10. **Profile seeding is dead code.** `EngineOptions::expert_profile_path` exists (`engine.h:37`) but is
    never read anywhere in `src/rdna2`; `WeightCache::seed_heat` (`gguf_runtime.cpp:193-197`) is never
    called; a ready-made Qwen4 routing profile sits on disk at
    `E:\Qwen4-...-00001-of-00002.gguf.krakenexperts.json` (40 layers × 256 experts with `mass` and `hits`,
    62 positions; top-106/layer = 41.4% slots captured 99.7% mean routed hits in the doc's unaudited probe
    **[D]**). The planner instead re-derives a global hottest set from the single current prompt.

No conventional C++ memory leak was found: `DeviceBuffer`, `PinnedBuffer`, `unique_ptr<uint8_t[]>` and both
index maps are RAII-managed and `index_.erase`/`host_index_.erase` are paired with eviction. The "leaks" are
logical: unbounded OS page cache from mapped PLE/Engram tables, host slots camping on dense/stale prefill
tiles, a hidden 5 s planning phase, and startup-only cache counters that are never refreshed.

---

## 2. Exact artifact ledger (from GGUF headers on this host) [H]

Parsed each shard header directly (GGUF v3; `split.no/count/tensors.count`, per-tensor dims/type/offset;
no inference was executed). All byte counts are exact file bytes; GiB = 2^30, MiB = 2^20.

| Model (local file) | arch | layers | experts / top-k | hidden / FF | expert blob classes (per expert) | expert pool | dense per decode token (excl. `token_embd`) | table / notes |
|---|---|---|---:|---|---|---:|---:|---|
| **Qwen4-35B-A3B-Uncensored Q4_K_M** (`E:\...-00001/00002-of-00002.gguf`, 38,576,714,016 + 14,080,315,584 B) | `qwen4exp` | 40 main (+ blk.40 MTP, ignored by runtime) | 256 / 8 | 2048 / 512 | 10 layers Q5_K/Q5_K/Q6_K **2,301,952 B**; 30 layers Q4_K/Q4_K/Q5_K **1,900,544 B**; (MTP Q8_0 3,342,336 B) | main **20,489,175,040 B (19.082 GiB)**, 10,240 experts; MTP 855,638,016 B | pinned-dense payload **2,533,572,608 B (2.360 GiB)** + small F32 conv/norm copies; `token_embd` 540,344,320 B row-read; output head 540,344,320 B | `per_layer_token_embd.weight` Q5_0 **14,080,315,392 B (13.113 GiB)**, 160,003,584 rows × 88 B; **duplicate copy in shard 1 and shard 2**; runtime redirects to shard 2 only when filename ends `-00001-of-00002.gguf` (`gguf.cpp:438-470`) |
| **DeepSeek-V4-Flash-0731-K160** (`E:\DeepSeek-V4-Flash-...imatrix.gguf`, 57,468,758,784 B) | **`deepseek4` (UNSUPPORTED)** | 43 | 160 / 6 | 4096 / 2048 | all 43 layers IQ2_XXS/IQ2_XXS/Q2_K **7,077,888 B (6.750 MiB)** | **48,695,869,440 B (45.352 GiB)**, 7,680 experts | dense 8,767,552,860 B total incl. `token_embd` F16 1,059,061,760 B; per-token excl embd **7,708,491,100 B (7.179 GiB)** = output Q8_0 562,626,560 + shared 1,149,763,584 (3×383 MB) + routers 56,360,960 + trunk 5,939,739,996 | separate drafter `...REAP-MTP...gguf` 1,311,598,048 B (experts 1,132,462,080 B, dense 179,135,968 B); main metadata: `hash_layer_count=3`, `reap.layout=ds4-compact-v1`, keep 160 of 256, `compress_ratios` 4/128 alternating, 21 indexer layers, `ffn_gate_tid2eid` ×3 |
| **DeepSeek-V4.1-Flash-Coder IQ2_XXS** (`C:\models\...-00001..00006-of-00006.gguf`, shard sizes 5.78 MB meta + 19.776/19.940/19.683/12.719/110.595 GB) | `deepseek41` | 40 | **192** / 6 | 5120 / 2304 | 8 classes **[H]**: 14 L IQ1_M/IQ1_M/IQ1_M 7,741,440; 2 L 8,202,240; 9 L 8,663,040; 5 L 9,123,840; 5 L 9,400,320; 3 L 9,492,480; 1 L 9,861,120; 1 L 10,229,760 B | **66,036,695,040 B (61.501 GiB)**, 7,680 experts, avg **8,598,528 B (8.20 MiB)** | **5,625,958,848 B (5.240 GiB)**: output 455,065,600; `token_embd` 455,065,600 (row-read); engram_kv 216,268,800 (2×108 MB); shared experts 973,209,600 (3×8,110,080 per layer); attn_q_b 1,153,433,600; attn_output_b 1,153,433,600; attn_output_a 922,746,880; attn_q_a 278,528,000; attn_kv 111,411,200; routers 78,643,200; indexer/compressor ~124 MB | Engram table shard 6 **110,595,290,400 B (103.000 GiB)**, IQ4_NL 768,022,850 rows × 144 B, 48 row reads/token; shard 1 metadata-only |
| **Qwen3-Coder-53B-A3B** (`C:\models\Qwen3-Coder-53B...Q4_K_M.gguf`, 32,147,036,800 B) | `qwen3moe` | 84 | 128 / 10 | 2048 / 768 | 42 L Q4_K/Q4_K/Q6_K **3,059,712 B**; 42 L Q4_K/Q4_K/Q4_K **2,654,208 B** | **30,718,033,920 B (28.608 GiB)**, 10,752 experts, avg 2,856,959 B | pinned-dense payload **1,246,500,864 B (1.161 GiB)** incl. output Q6_K 255,252,480; `token_embd` 175,030,272 row-read; routers 88,080,384; remaining small/dense ~1.5 MB | 3D expert tensors; per-expert slices |
| **DeepSeek-Coder-V2-Lite Q4_K_M** (`C:\models\DeepSeek-Coder-V2-Lite...gguf`, 10,364,416,768 B) | `deepseek2` | 27 (1 dense + 26 MoE) | 64 / 6 | 2048 / 1408 (shared 2816, dense 10944) | 14 L Q4_K/Q4_K/Q5_0 **5,226,496 B**; 12 L Q4_K/Q4_K/Q8_0 **6,307,840 B** | **9,527,361,536 B (8.873 GiB)**, 1,664 experts, avg 5,725,578 B | pinned-dense payload **682,737,664 B** incl. output Q6_K 172,032,000 + shared 270,876,672 + routers 13,631,488; `token_embd` Q4_K 117,964,800 row-read; ~32 MB dense linears stream/pin at first touch; resident `attn_kv_b` Q4_K ~32 MB copied directly | dense layer 0 FF 10944; MLA latent cache `[layer][context][576]` BF16 |

**Qwen4 duplicate table**: shard 1 carries `per_layer_token_embd.weight` at offset 544,833,536 and shard 2 at
offset 0 (both 14,080,315,392 B). `GgufFile` special-cases only a filename matching `-00001-of-00002.gguf`
and swaps the tensor to part 1; otherwise shard 1's copy is used (also valid) **[C][H]**. The mapped shard 1
adds 38.5 GB of virtual address space with 14.08 GB never touched.

**DeepSeek4 vs DeepSeek41**: the `deepseek4` local file cannot be loaded by the runtime; `tokenizer.ggml.pre`
is `joyai-llm` and the pre-tokenizer branch exists (`src/rdna2/text/gguf_tokenizer.cpp:54`) and the GGUF has
its own chat template, but no model executor, geometry validation, ops path or draft path exists for
`deepseek4`. Its geometry differs from `deepseek41`: hidden 4096 vs 5120, FF 2048 vs 2304, 43 vs 40 layers,
160 vs 192 experts, hash routing layers 0-2 (`ffn_gate_tid2eid.weight`), REAP compaction (kept rows at
compacted indices, router over 160 kept experts), compression ratios alternating 4/128 vs 0/1/2, indexer
64 heads vs 32, 21 indexer layers vs 8, compressor APE tensor, etc.

---

## 3. Current runtime: exact behavior and function map

### 3.1 Function map (all in `src/rdna2/runtime/gguf_runtime.cpp` unless noted)

| Function / entity | Lines | Role today | Observed issue |
|---|---|---|---|
| `WeightCache` constants | 33-34 | `kSlotBytes=1 MiB`, `kRowStageBytes=16 MiB` | Fixed tile unit, no per-expert slab |
| `WeightCache::WeightCache` | 131-153 | `slots=max(3,budget/1MiB)`, one `hipMalloc(slots*1MiB)`; 2×1 MiB pinned bounce + 2 events; `host_slots=host_budget/1MiB` | One shared pool for pinned dense + streaming dense + experts; host budget fixed default 4 GiB |
| `note_expert` / `heat_of` / `seed_heat` | 180-198 | decayed heat map `layer*1024+expert`; decay ×0.95 every 1024 notes; min 0.05 | `seed_heat` never called; raw counts, no layer-normalized share, no decay per decode pass |
| `pin_tensor` | 202-229 | whole-tensor pin if all tiles fit (`pinned+tiles <= slots-2`), `upload(...,pin=true,cache_host=false)` | all-or-nothing per tensor; failed big tensor doesn't stop smaller lower-priority pins; no priority separation from expert pool |
| `acquire` | 234-257 | lookup by `key=t.file_offset+offset`; on miss `alloc_slot`; `can_pin` if `want_pin && pinned+1 <= slots-2`; upload with `cache_host=true` | key omits `t.part` (latent multi-shard alias bug); dense misses populate host tier; `want_pin` lets dense eat all but 2 slots |
| `prefetch_host` / `host_has` | 259-275 | explicit host prefetch by tile | only used by plan phase 2; cannot trigger when host full (see plan) |
| `drop_streaming_entries` | 278-286 | drops all non-pinned VRAM slots before plan | discards warm prefill entries every request; O(slots) |
| `alloc_slot` | 308-334 | scan all slots; evict min `heat_of(ek)` with LRU tie-break; dense (`ek<0`) heat = 1e9 protected | O(slots × hash lookup) per miss; dense unpinned entries shield themselves over experts |
| `alloc_host_slot` | 342-357 | scan host_slots for free else oldest `host_stamps_` | O(4096) per miss; pure LRU, no heat, no protection; prefill/dense pollution stays |
| `host_slot_ptr` | 303-306 | lazy `new uint8_t[1 MiB]` per host slot | pageable heap; 1 MiB object per partial tile; commit/page-fault cost on first touch |
| `upload_host` | 359-372 | sync `files_.read_at` into slot | serial; blocks caller |
| `upload` | 374-419 | sync into bounce; if `cache_host` hit host slot → memcpy slot→bounce, else sync read → bounce → memcpy bounce→new/existing host slot; async H2D bounce→VRAM; event record; updates maps | 2-3 host copies per tile; read and H2D serial; only 2 bounce slots; no overlap across tiles |
| `plan_query_cache` | 994-1143 | rank experts by prompt counts + 0.25×heat; `drop_streaming_entries`; load whole hottest experts into free VRAM slots while capacity/deadline; phase 2 host prefetch `prefetch_host` | runs inside prefill timing; wipes warm cache; global ranking (no per-layer quotas); `break` when `missing>host_free_slots` (`:1122`); `last_plan_*` never reported |
| `linear` | 954-980 | per 1 MiB tile `acquire` + `matmul_f32` launch | per-tile syscall/copy/launch; slab not supported |
| `lookup_rows_dequant` | 1145-1189 | gather rows from `MappedFiles::at` (mapped file view) per row → memcpy to 16 MiB pinned `row_pin` → H2D → dequant; unconditional syncs at batch end and function end | mapped page faults per 88/144 B row; sync at end even for single batch |
| `init_qwen4` / `qwen4_forward_chunk` | 1533-1866 / 1868-2232 | qwen4exp executor, all dense pinned at init; per-layer route D2H + sync; per-expert `linear` loop; PLE lookup layer 1 | 40 route syncs + lookup syncs; per-chunk pos pin alloc+sync; all 8 experts × 3 tiles; 2D `plan_query`; `max_context<=2048` throw (`:1595`) |
| `init_deepseek41` / `deepseek41_forward_chunk` | 2241-2677 / 2885-3327 | pins output, engram_kv, hc fns, attn_q_a/kv/q_b only; dense `want_pin=true`; indexer D2H/H2D + host top-k; route D2H+sync; expert loop; Engram rows via lookup | 3.254 GB dense unpinned init; 40+16+extra syncs/token; host top-k; 9.45 tiles/expert; 3-extent read split into 1 MiB tiles |
| `init_deepseek2` / `deepseek2_forward_chunk` | 1313-1521 / 2679-2883 | pins output/attn q,kv_a,out + shared/dense + routers; resident kv_b; route D2H; expert loop | 1 MiB tile slot waste is exactly the margin that prevents full residency; prefill includes plan |
| `init_qwen3moe` / `qwen3moe_forward_chunk` | 1191-1311 / 3347-3528 | pins output + attn k/v/q/out + routers; route D2H; expert loop | 84 route syncs/token; 3-4 tiles/expert |
| `generate_tokens` | 3808-3889 | `reset_state`; prefill loop; `plan_query_cache`; head logits; decode loop | prefill timer includes planning (`:3837-3856`) |
| `write_metadata` / `startup_report` | 3669-3718 / 3732-3769 | writes cache counters into trace metadata at construction | metadata snapshot is **startup-only** (`engine.cpp:134`); end-of-run counters invisible |
| `MappedFile::open/read_at/prefetch` (`artifact/mapped_file.cpp`) | 78-212 | maps entire shard; second sync handle `FILE_FLAG_RANDOM_ACCESS`; `read_at` mutex + `SetFilePointerEx` + `ReadFile`; `prefetch` exists | serialized per shard, buffered, 2 syscalls/tile; `prefetch` unused |
| `DeviceBuffer/PinnedBuffer` (`core/device.cpp`) | 130-197 | `hipMalloc`/`hipHostMalloc` RAII | per-chunk `PinnedBuffer` alloc/free for positions; per-small-tensor pin+sync at init |

### 3.2 WeightCache state, units and invariants

```
VRAM pool: slots = max(3, floor(budget / 1MiB))
  budget_auto (vram_weight_cache_mib=0):
    by_total = total_vram - 2 GiB           = 12,868,124,672 - 2,147,483,648 = 10,720,641,024 B (10,224 MiB)
    by_free  = free_vram  - 512 MiB         = 12,720,144,384 -   536,870,912 = 12,183,273,472 B (11,619 MiB)
    budget   = min = 10,224 MiB  [G][C lines 846-864]
  per slot: key u64 = tensor.file_offset + offset (NO part!), stamp u64, expert_key i32 (-1 dense),
            pinned/valid bits, index unordered_map<u64, slot>
  pinned slots are never evictable; unpinned dense gets heat 1e9; experts get heat >= 0.05
HOST tier: host_slots = host_budget_mib, default 4096 (4 GiB), lazy pageable 1 MiB heap objects
  keys/stamps/valid + unordered_map<u64,slot>, pure LRU eviction
BOUNCE: 2 x 1 MiB hipHostMalloc + 2 events; upload uses next bounce, syncs its event if pending
DATA: every cache miss is exactly one positioned 1 MiB read (tail tiles smaller), optionally
      copied into host slot, then one async H2D; matmul launched immediately per tile
```

**Cache key bug (latent correctness)** [C]: `key = t.file_offset + offset` at `:215`, `:240`, `:267`,
`:400` ignores `t.part`. Two tensors at the same within-shard byte offset in different shards would alias and
return the wrong tensor's bytes. I checked all linear tile keys of the four runnable local artifacts
(23,345 / 68,606 / 9,998 / 30,862 keys for Qwen4 / DS41 / DS2 / Qwen3): **0 collisions today** [H], but
split-shard files can produce one with a different quant mix. Fix: hash/compare `(part, offset)`.

### 3.3 Per-model launch and sync inventory (per chunk or decode token) [C][E]

| Model | Forward chunk launch drivers | Host full-stream syncs per T=1 decode step | Expert tile slots touched/token (`top_k × layers × tiles/expert`) |
|---|---|---:|---|
| Qwen4 | ~475 dense slab linears (currently ~2,766 dense tile launches after cached) + 320 active experts × (3 linear + silu + scatter) 1,600 + shared 3 linears (~6 tiles) | ~45: 1 pos + 1 token_embd lookup + 40 route D2H + 1 PLE lookup + 2 logits | 8×40×3 = 960 tiles (720.9 MB capacity for 640.3 MB payload) |
| DeepSeek41 | ~5,546 dense tile launches/token (including 434 output-head tile launches, 928 shared-expert, ~206 engram_kv, 1,156 output_a/b, etc.) + 240 active experts × 9.45 tiles = 2,268 tile launches (+240 swiglu + 240 scatter) | ~61+: 1 token_embd + 2 engram lookups + 40 route D2H + 2×~8 indexer D2H/H2D + 2 logits (plus pos none) | 6×40×9.45 = 2,268 tiles (2,268 MiB capacity for 1,922 MiB payload) |
| DeepSeek2 | dense ~811 tile launches (780 pinned init + ~31 streamed) + 156 active experts × ~6.7 tiles ≈ 1,045 tiles + silu/scatter | ~30: 1 pos + 1 token_embd + 26 route D2H + 2 logits | 6×26×6.46 ≈ 1,008 tiles/token avg |
| Qwen3-MoE | dense ~1,336 tile launches + 840 active experts × (3-4 tiles + silu + scatter) ≈ 2,940 tile launches + 1,680 elementwise | ~88: 1 pos + 1 token_embd + 84 route D2H + 2 logits | 10×84×3.5 = 2,940 tiles |

(Elementwise `silu_mul`/`moe_scatter_add` launches are per active expert too: Qwen4 +640, DS41 +480,
DS2 +312, Qwen3 +1,680 per token [C loops]. These counts exclude attention/norm/rope/route kernels.)

### 3.4 Flowcharts

**Current tile-miss path (`linear` → `WeightCache::acquire` → `upload`)**:

```mermaid
flowchart TD
    A[linear call: rows, k, slice_off, expert_key] --> B{tile loop row0 += rows_per_tile}
    B --> C["acquire(t, off, bytes, want_pin, ek)"]
    C --> D{"key = t.file_offset+off<br/>in index_? (part ignored)"}
    D -- hit --> E["stamp=++clock; return slot_ptr"]
    E --> F["launch matmul_f32 per tile"]
    D -- miss --> G["alloc_slot: scan ALL slots,<br/>heat_of(hash) each, evict coldest</br/>O(slots) per miss"]
    G --> H["upload: pick bounce b (sync event b if pending)"]
    H --> I{"cache_host && host slot key?"}
    I -- yes --> J["memcpy 1MiB host_slot -> bounce<br/>(host_hits++)"]
    I -- no --> K["mutex + SetFilePointerEx + ReadFile 1MiB<br/>into bounce (sync)"]
    K --> L["alloc_host_slot O(4096) LRU<br/>memcpy 1MiB bounce -> pageable heap 1MiB slot"]
    J --> M["hipMemcpyAsync H2D bounce -> VRAM slot"]
    L --> M
    M --> N["event record; index_ insert; return"]
    N --> F
    F --> B
```

**Current `generate_tokens` timeline (note where the 5 s planner sits)**:

```mermaid
sequenceDiagram
    participant H as Host thread
    participant G as GPU stream
    H->>G: prefill chunk: forward(ids) [route D2H+sync every layer]
    G-->>H: x_buf hidden
    H->>H: plan_query_cache()  <-- up to query_plan_seconds=5.0 s, default ON
    H->>G: drop_streaming_entries(); load hottest whole experts tile-by-tile
    G-->>H: stream.synchronize()
    Note over H,G: prefill_start..prefill_end includes planner (gguf_runtime.cpp:3848)
    H->>G: logits linear + D2H + argmax
    loop decode tokens
        H->>G: forward({token}) [route D2H+sync per layer, indexer syncs]
        H->>G: logits + D2H
    end
```

---

## 4. Pinning and capacity arithmetic at the real auto budget [H][C][E]

Auto budget derivation on this host: `vram_total = 12,868,124,672 B`; `free = 12,720,144,384 B`
**[G]** → `by_total = total - 2 GiB = 10,224 MiB`, `by_free = free - 512 MiB = 11,619 MiB`, so
`budget = 10,224 MiB` (10,720,641,024 B), `slots = 10,224`.

Simulated `pin_tensor` + `acquire(..., want_pin=true)` exactly as coded (all tile counts use
`rows_per_tile = floor(1 MiB / row_bytes)`, per-expert slice boundaries, per-tensor tail tiles):

| Model | Init pinned tensors / slots / payload | Dense after first full chunk | Free slots for streaming | Current 1 MiB expert capacity | Exact-blob expert capacity (dense exact too) | Slot waste today (experts) | Dense slot tail waste |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4** | 475 / 2,766 / 2,533,572,608 B (2.360 GiB) | all dense pinned at init (no streamed dense) | 7,458 | 2,486 experts (24.3% of 10,240) | **4,091 experts (40.0%)** | slots 30,720 (30.0 GiB) for payload 19.082 GiB = **10.92 GiB waste** | 366,788,608 B (350 MiB) in 2,766 slots |
| **DeepSeek41** | 203 / 2,324 / 2,371,993,600 B (2.209 GiB) | streaming dense pins to **5,546 slots** (5.42 GiB; payload 5,625,958,848 B) | **4,678** | 495 experts (6.4% of 7,680) | **592 experts (7.7%)** | 72,576 slots (70.9 GiB) for 61.501 GiB = **9.37 GiB waste** | 189,443,648 B (181 MiB) after full dense |
| **DeepSeek2** | 189 / 780 / 682,737,664 B | ~811 slots (dense ~32 MB streams/pins) | ~9,413 | ~1,405 experts (84.4%); **1,339 tiles overflow (1.31 GiB)** | **1,664 experts (100%): 9,090 MiB slots in 9,413 free** | 10,752 slots (10.50 GiB) for 8.873 GiB = **1.63 GiB waste** | 152.5 MiB across dense tiles |
| **Qwen3-MoE** | 421 / 1,336 / 1,246,500,864 B (1.161 GiB) | all 2D dense pinned at init | 8,888 | 2,962 experts (27.6% of 10,752) | **3,316 experts (30.8%)** | 37,632 slots (36.75 GiB) for 28.608 GiB = **8.14 GiB waste** | 147.2 MiB |

Host tier at default 4 GiB vs auto-sized ~40.8 GiB (exact slabs, disjoint from VRAM):

| Model | Host 4 GiB, current 1 MiB tiles | Host 4 GiB, exact slabs | Host auto ~40.8 GiB exact slabs | Distinct experts VRAM+host (auto) | On disk after warm (auto) |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 1,365 experts (13.3%) | 2,147 (21.0%) | **10,240 (100%)**; needs only 19.08 GiB | 100% | 0 |
| DeepSeek41 | 433 experts (5.6%) | 499 (6.5%) | **~5,095 (66.3%)** = 43.8 GB | ~74% (592 VRAM + 5,095 host) | 1,955 experts, 15.66 GiB (25.5%) |
| DeepSeek2 | ~610 experts (36.7%) | 748 (44.9%) | **1,664 (100%)** | 100% (already 100% VRAM with exact slabs) | 0 |
| Qwen3-MoE | 1,365 experts (12.7%) | 1,503 (14.0%) | **10,752 (100%)**; needs 28.61 GiB | 100% | 0 |

Notes on the arithmetic:
- Qwen4 exact expert fit: `(10,720,641,024 − 2,533,572,608) / 2,000,896 avg B = 4,091.7`; average assumes
  proportional per-layer quota; a exact per-layer greedy fill may move ±tens of experts because blob sizes
  are 2,301,952 B (10 layers) vs 1,900,544 B (30 layers). Current 2,486 = `floor(7,458 / 3)`.
- DS2 exact fit: expert bytes `9,527,361,536 B = 9,086.1 MiB`; rounding each expert blob to 4 KiB adds
  <= 1,664 × 4 KiB = 6.5 MiB → ~9,093 MiB < 9,413 free slots (dense pinned after streaming) or 9,410 with
  exact dense. This is the single cleanest win: **DS2 becomes 100% VRAM-resident at default budget with zero
  expert disk traffic after the initial load**.
- DS41 exact fit: `(10,720,641,024 − 5,625,958,848) / 8,598,528 = 592.5`. Per-layer class rounding/quotas
  will land near 585–592.
- Host auto formula used here: visible 47.8 GiB − 6 GiB OS floor − 1 GiB engine fixed (staging/page
  cache/buffers) = 40.8 GiB; expose as `host_expert_cache_mib=0` auto with explicit `ram_reserve_mib=6144`.
- DeepSeek4 (if implemented): dense per token 7.708 GB = 7,351 MiB; at 10,224 MiB budget only 2,873 MiB
  remain → **425 experts (5.5% of 7,680)** exact; host 40.8 GiB fits ~6,189 experts (80.6%); remaining
  1,066 experts (7.0 GiB) disk. Needs the new `deepseek4` model path first.

**Per-model dense after-init trap**: on DS41, `init_deepseek41` pins 2.372 GB at startup
(`:2656-2676`), but every other dense linear is called with `want_pin=true`. On first prefill,
`acquire` sees `can_pin = want_pin && slots_ > 4 && pinned_count_ + 1 <= slots_ - 2` (`:251`) and pins
each tile one by one until `pinned_count_ == slots_ - 2`; at 4 GiB `--cache-mib 4096` this means 4,094
pinned dense tiles and **2 slots for experts**. At 2048 MiB, init pinning itself only fits 2,044 slots
(output head 434 + part of engram_kv), then dense streaming pins to 2,046 → 2 expert slots. Any dense
`want_pin=true` call on a cache where dense ≈ cache size is a thrash generator. This also explains why
the old 512 MiB trace in `STREAMING_MODELS.md` reported 17,431 H2D copies/16.78 GB for a 2+2 token run.

---

## 5. Defect and gap register

### 5.1 DeepSeek2 prefill 3 s → 8 s: causal analysis

Reported observation: DS2 prefill regressed ~3 s → ~8 s (+~5 s). Code evidence:

1. `query_plan_seconds = 5.0` default **[C engine.h:35]**; `generate_tokens` calls
   `im.plan_query_cache()` after the prefill loop **[C gguf_runtime.cpp:3848]** and before
   `prefill_end = now_seconds(); result.prefill_seconds = prefill_end - prefill_start;`
   **[C :3855-3856]**. `plan_query_cache` runs while `now_seconds() < deadline = t0 + 5.0` and calls
   `stream.synchronize()` at the end **[C :1038, :1140]**. So the planner contributes **0 to 5.0 s inside
   the reported prefill time, plus one expert's overshoot**.
2. `plan_query_cache` immediately calls `drop_streaming_entries()` **[C :1039]**, invalidating all non-pinned
   VRAM tile entries from prefill, then re-acquires the hottest whole experts. The prefill-spent H2D work for
   evicted expert tiles is thrown away and partly repeated (from host tier if hit, else disk).
3. For the 21-token chat prompt used by `test_smoke`/typical e2e: DS2 has 26 MoE layers, 64 experts,
   top-6 → 126 routes/layer; expected distinct experts per layer `64*(1-(63/64)^126) = 55.1`, total
   **~1,432 experts** **[E]**. After dense pinning ~9,413 slots are free; at 6.72 tiles/expert average
   capacity is ~1,400 experts. The planner therefore wants to read ~8.1 GB of experts (4 GB from the 4 GiB
   host LRU filled with the tail of prefill, 4.1 GB from disk), through 8,100 sequential 1 MiB
   read+memcpy+H2D operations with 2-bounce event waits. At observed/useful SSD rates (0.5–2.5 GB/s
   depending on page-cache state) this consumes 2–5 s; if it reaches the deadline it stops at exactly
   `t0 + 5.0 s` **[C :1078]**, matching 3 s → 8 s.
4. Secondary contributing costs added by the same change (even with planning off):
   - every host-cache miss copies the 1 MiB tile from bounce into a pageable `new uint8_t[1 MiB]` slot and
     later copies it back to bounce for H2D (`:395-402`, `:387`) — for a 21-token DS2 prefill with ~8.3 GB
     unique tiles, up to 4 GiB fills the host heap and every later miss memcpys 1 MiB;
   - host slot first-touch commits 4,096 × 1 MiB pages (page faults, zeroing by OS);
   - `alloc_slot` scans O(slots) with `unordered_map` `heat_of` per slot once 9,413 slots fill; with ~1,432
     experts × 6.7 tiles ≈ 9,600 tiles only ~200 evictions occur on 21 tokens, so this is small for DS2
     21-token, but large for the 64-token chunks of Qwen4/DS41/Qwen3 (§5.2 F9);
   - `plan_query_cache` phase 2 stops for the rest of the process once `host_free_slots()==0` because of
     `break` **[C :1122]** (not continue/evict) and `prefetch_host` isn't reached.
5. Confirmation experiment (no code change needed if a temporary harness sets options; otherwise a 3-line
   option exposure in `test_e2e`): run the exact same DS2 prompt twice with `query_plan_seconds=5.0` and
   `query_plan_seconds=0.0` (same cache/host settings, cold then warm). Prediction: prefill drops by
   multiple seconds with 0; `decode_s` may rise slightly on the first token unless the prefill tile cache is
   preserved (which the planner currently destroys). Trace `SyncRecord.host_us` around the planner and
   `weight_uploads/host_cache_*` end counters should be added (see §5.2 F15) because current trace metadata
   snapshots them at startup.
   - If the regression workload is the 2-token `test_e2e gen` (ids `{9419,0}`), only ~250–312 experts are
     routed, so the planner reads ~1.7 GB and fills capacity; its cost is ~0.5–1 s, not 5 s; then the
     remaining ~+3.5 s must come from host-tier memcpy/alloc + I/O path changes and must be isolated with the
     same A/B plus end-of-run byte counters. The decision tree below distinguishes the cases.

```mermaid
flowchart TD
    A["DS2 prefill measured ~8s (was ~3s)"] --> B{"Is prompt ~20 tokens or 2 tokens?"}
    B -- "~20 tokens (smoke)" --> C["distinct experts ~1,432 > VRAM cap ~1,400"]
    C --> D["plan_query_cache loads ~8GB / hits 5.0s deadline"]
    D --> E["prefill_seconds includes +5.0s -> matches +5s exactly"]
    B -- "2 tokens (test_e2e gen)" --> F["~250-310 experts; plan ~0.5-1s"]
    F --> G["residual ~3s from: host slot 1MiB memcpy+alloc per miss,<br/>serial read_at, bounce copies, plan drop+reload"]
    E --> H["Confirm: query_plan_seconds=0 A/B + end-of-run counters"]
    G --> H
```

### 5.2 Register (F1–F20)

| ID | Finding | Evidence | Impact / bytes | Disposition |
|---|---|---|---|---|
| **F1** | Query planner default 5 s is billed to `prefill_seconds` and runs after prefill | `engine.h:35`, `gguf_runtime.cpp:3837-3856`, `:3848`, `:1038`, `:1140` [C] | +0–5 s per request; DS2 3→8 s; DS41/Qwen4/DS2 2-token tests all pay ≥ planner load time | Default 0 or explicit opt-in; always measure/count as separate `plan_seconds` outside prefill; never run on tiny prompts or when cache already warm |
| **F2** | Planner wipes warm streaming entries then reloads | `:1039` [C] | repeats prefill H2D; first decode cold | Don't drop; admission/eviction handles replacement; preserve hot tiles |
| **F3** | Planner phase 2 only prefetches while host slots are free; `break` on first full | `:1122`, `:1101-1139` [C] | after first prefill, host tier never receives hottest experts again | Use `prefetch_host` with eviction + heat policy; remove `break`; rank by normalized share |
| **F4** | Host cache fixed 4 GiB on 48 GB RAM, pageable heap, 1 MiB tiles, pure LRU | `engine.h:31`, `:865-867`, `:146-152`, `:303-306`, `:342-357` [C] | Qwen4 13.3%, DS41 5.6%, Qwen3 12.7% host capacity vs 100%/66%/100% auto; pageable slots can be trimmed; copies duplicate OS cache | Auto-size (GlobalMemoryStatusEx − OS floor − fixed); per-expert host arenas; heat+decay LRU; direct H2D from host slot |
| **F5** | 1 MiB tile slots waste 8–11 GiB and break DS2 residency | header arithmetic §4 [H][E] | Qwen4 30.0 GiB slots / 19.08 GiB payload; DS41 70.9/61.5; DS2 10.5/8.87; Qwen3 36.75/28.61; DS2 overflow 1,339 tiles | Exact whole-expert blobs `[gate|up|down]` (aligned 4 KiB) in per-size slot pools; exact dense slabs |
| **F6** | DS41 init leaves 3.254 GB per-token dense unpinned; `want_pin=true` then pins it opportunistically and copies it to host tier too | `:2656-2676`, `:251-255`, `:384-403`, DS41 dense calls `:3001,3047,3049,3066,3080,3087,3169,3178,3203,3291-3298` [C][H] | first prefill pins extra 3,222 slots, fills ~3.2 GB of host tier with VRAM-pinned duplicates; at ≤4 GiB cache leaves only 2 expert slots | Pin explicit full per-token dense list at init in priority order; reserve an expert slot floor; never `cache_host` for `want_pin` dense; keep streaming dense only for optional cold tensors with `want_pin=false` |
| **F7** | `deepseek4` architecture unsupported | `gguf_runtime.cpp:874-893`, `:3573-3583`; header arch `deepseek4` [H][C] | local DeepSeek-V4-Flash (57.47 GB, 48.70 GB experts) cannot run at all | New `deepseek4` model executor (see §10.6); prerequisite for that target |
| **F8** | Serial sync I/O per 1 MiB tile with mutex + `SetFilePointerEx` + buffered `ReadFile`; no IOCP/overlapped; `prefetch` dead | `mapped_file.cpp:94-97`, `:153-175` (unused), `:177-212`; `gguf_runtime.cpp:359-419` [C]; g0 io probe overlap=0 [G] | all disk latency is exposed on the host thread; 2 syscalls + lock per tile; DS41 9.45 reads/expert | Port `FileReadQueue` (reference fork `src/core/file_read_queue.cpp:100-120, 286+`: IOCP, `FILE_FLAG_OVERLAPPED|RANDOM_ACCESS`, optional `NO_BUFFERING`, depth 16) or 8–16 worker threads; batch 3 expert extents per expert and all layer misses per batch; staging ring 16–32 slabs with events |
| **F9** | Eviction O(slots) with hash lookup per slot; host LRU O(4096) | `:308-334` (`heat_of` `:321`), `:342-357` [C] | DS41 64-token ≈ 243M hash lookups, Qwen4 ≈ 142M [E]; host scan 4,096/miss; seconds of CPU in host time | Maintain per-pool min-heap/bucketed heat order; per-layer quotas; O(1)/O(log n) victim; host LRU list + heat |
| **F10** | Per-tile kernel launches | `:968-978`, `ops/ggml_ops.hip:790-816` [C] | DS41 ~8,300 launches/decode token (~4,950 dense); Qwen4 ~4,400; Qwen3 ~5,450 [E] | Whole-slab `linear_slab` (one launch per dense tensor, one per expert projection; fuse gate+up later); grouped expert job table as phase 2 |
| **F11** | Per-layer routing D2H + full stream sync on every layer; DS41 adds 2 indexer syncs per indexer layer; host top-k | Qwen4 `:2112-2116`; DS2 `:2789-2795`; DS41 `:3211-3215`, `:3108-3112`, `:3132-3144`; Qwen3 `:3440-3444`; Basalt WDDM 32 ms/layer readback warning `basalt/.../stream.cpp:38-47` [C][D] | 30–88 syncs/token; WDDM serializes working queues on readback [D] | Move indexer top-k/candidate select to GPU kernel; write routes to mapped pinned memory with release fence/flag (probe visibility on WDDM); at minimum remove all redundant syncs; long term: GPU-side expert job table + host only services misses |
| **F12** | Per-chunk `PinnedBuffer` alloc/free + sync for positions; redundant `lookup_rows_dequant` end sync; double logits sync | Qwen4 `:1896-1906`; DS2 `:2700-2710`; Qwen3 `:3369-3379`; lookup `:1182,:1186`; logits `:2234-2239/:3559-3571` (and ds41 `:3329-3334`, ds2 `:3336-3345`, qwen3 `:3530-3539`) [C] | ~3–5 extra full syncs + 1 hipHostMalloc/Free per chunk/token; ~2–5 s? no — low ms each but serializes WDDM | Persistent pinned `pos_pin` member or device-side positions; remove final sync when single batch; remove first logits sync; init-time small tensors batched into one pinned block |
| **F13** | DeepSeek4/DS41/DS2/Qwen4 dense pin list priority wrong at low cache budgets: a failed big tensor doesn't stop later smaller tensors; all-or-nothing per tensor | `:202-229` (returns false per tensor, loop continues in init) [C] | at `--cache-mib 512` DS2 pins output+attn etc into ~510 slots leaving 2 for experts (same collapse as DS41) | Static priority list; separate dense budget (must fit exactly) vs expert budget with minimum; refuse/warn when cache too small instead of silently pinning `slots-2` |
| **F14** | DS41 dense refuses to pin `attn_output_b` etc at init while pinning `attn_q_b` first; `engram_kv` is pinned but `engram_kv` `linear` uses `want_pin=false` (fine) | `:2673-2676` vs `:3169/3178` [C] | misses at init mean these tensors stream on prefill and are only pinned because `want_pin=true`; if load order changes or cache smaller, they miss | Include all per-token dense in init order: output, engram_kv, shared experts, attn_output_b/a, routers, attn_q_b/a, attn_kv, hc, compressor/indexer |
| **F15** | Trace metadata cache counters are startup snapshots; planner not an op row; no cache/sync per-phase trap; dependency trap hard-codes single stream | `engine.cpp:134` calls `write_metadata` once; `gguf_runtime.cpp:3711-3716`; `trace.cpp:653-705`, `:694-696` [C] | after-run `weight_hits/misses/uploads/host_hits/read_bytes` in trace are ~startup values; 5 s planner shows only as one sync; cannot verify hit rates from trace | Refresh metadata at `trace.finish()` (end-of-run counters) or emit `cache` trap row per phase; add planner op scope (`plan.query`) with bytes/reads/deadline; add per-layer sync readback count/ms |
| **F16** | Profile seeding dead; planner uses raw global prompt counts no per-layer quota or per-byte normalization | `engine.h:37` unused; `seed_heat` `:193-197` unused; `plan_query_cache` `:1002-1037`; local Qwen4 `.krakenexperts.json` [H][C] | VRAM hot set arbitrary under skew; Qwen4 top-106/layer probe coverage 99.7% vs current 24.3% capacity with no quotas [D] | Parse `.krakenexperts.json` / `.prof`; seed per `(layer,expert)` heat at steady sum; rank by share/bytes; per-layer slot quotas |
| **F17** | PLE/Engram table rows read via mapped file page faults serially; MappedFile::prefetch unused; 4 KiB page per 88/144 B row | `lookup_rows_dequant` `:1169-1171`; Qwen4 16 rows/token; DS41 48 rows/token `:2954-2995` [C][H] | Qwen4 64 KB page traffic/token; DS41 192 KB/token; 64-token chunk 1024/3072 row faults; unbounded OS file cache growth toward 14/110 GB, evicting host slabs / causing pagefile trimming | Bounded 4 KiB page cache (64 MiB Qwen4 / 128–256 MiB DS41) with aligned reads; batch/prefetch all rows for chunk via IOCP; or at least `MappedFile::prefetch` ranges in parallel |
| **F18** | Cache key ignores shard part | `:215,:240,:267,:400` [C]; 0 collisions in 4 local artifacts [H] | silent wrong-weight alias if two shards have same file offset for hot tensors | Key = `(part, file_offset)` |
| **F19** | Startup does hundreds of per-tensor pinned alloc+copy+sync; per-chunk small std::vector allocations | `copy_tensor_f32_to_device` `:919-950` (called per norm/norm tensor in all inits), `upload_vector_f32` `:1523-1531`; forward per-layer vectors `:2127-2146, :2802-2811, :3220-3245, :3451-3468` [C] | startup 100s of ms (1 GiB pin 102 ms [G], each sync ~ms); per-layer heap churn | Batch all small tensors into one pinned staging buffer + async copies; Impl scratch vectors reused |
| **F20** | Dead/unreported state: `last_plan_seconds/vram/host/experts` never surfaced; `q3_routed_tokens/expert_calls` only startup; MTP/Qwen4 blk40 ignored; no CLI for cache/host/plan/profile | `:745-747`, `:769-770`, `:3669-3718`; tests expose only `--cache-mib` (`test_e2e.cpp:25-26`) [C] | no way to tune/compare host budget/planning/profile from binaries; user cannot see planner cost | Expose fields on `GenerationResult`/trace; add CLI flags; document; optional MTP later |

---

## 6. Waterfalls

### 6.1 Baseline measured waterfall (DS41, 2-token prompt + 2 decode rows, ctx 256, chunk 64, cache 512 MiB) [D]

From `STREAMING_MODELS.md` §5 (measured on this host with the pre-host-tier runtime; same structural
bottleneck, now worse in planner/host-copy terms):

```
 device span 6,408.49 ms
 |############################################################################################|
 kernel sum 610.33 ms (9.5%)
 |####|
   linear.ggml 577.3 ms (94.6% of kernel), hc_split 18.3, route 7.0, sparse_attention 3.1, rest <1 ms
 host staging + disk/page-cache reads + host sync + launch gaps = 5,798.16 ms (90.5%)
   17,431 H2D copies, 16,783,921,856 B
   98 D2H copies, 1,040,176 B
   124 host synchronisations
   weight_bytes 17,315,962,880 B; read_bytes 19,417,813,312 B; 0 invalid timestamps
```

The trace does not split host time into read vs memcpy vs sync; by code, 124 syncs = per-layer routing /
indexer / lookup / head, plus 17,431 per-tile captures. Rough attribution (inferred, total exact):

| Band | ms | % of span | Source |
|---|---:|---:|---|
| Kernel execution | 610.3 | 9.5 | [D] trace `kernel_sum_ms` |
| Disk / OS page-cache reads + bounce/host memcpy (16.98 GB H2D total, ~17.4k tiles) | ~3,500–4,500 [E] | ~55–70 | 1 MiB per tile, serial `read_at`, 2–3 copies |
| Host syncs (124) + per-chunk pinned alloc + planner/queue drain | ~700–1,800 [E] | ~11–28 | routing D2H per layer; WDDM serialization [D Basalt] |
| Launch gaps (20,519 kernel rows at 2+2 tokens) | remainder | ~5–10 | per-tile launches |

### 6.2 DeepSeek2 prefill regression waterfall [C][E]

```
 old ~3.0 s : [====== prefill reading ~8.3 GB (some OS page-cache warm) ======][kernels/syncs ~0.5 s]
 new ~8.0 s : [====== same prefill I/O ======][host slot heap + 1MiB memcpy every miss ~0.3-0.8s]
              [======== query_plan_cache up to 5.0 s: drop warm entries, reload up to ~1,400 experts ~4-5s ======]
              [head]
 delta      : +5.0 s planning cap (identical 3 -> 8 shape) + 0.3-0.8 s host tier copies + O(slots) scans when full
```

(Exact per-band split is not measured; the +5 s cap is the only code-guaranteed additive term and matches
the reported delta. Confirmation A/B in §12.)

### 6.3 Target waterfall (projected after redesign, not measured) [E]

Qwen4 decode with exact slabs + auto host + profile + no per-layer sync stalls:

```
 total ~20-35 ms/token (projection)
 dense trunk 2.0 GB VRAM @ ~250-300 GB/s      ~7-8 ms   (whole-slab launches ~475)
 routed experts 640 MB: ~95-99% VRAM hits      ~2-3 ms   (whole-expert 3 launches)
 host-RAM misses (H2D) + any disk (0 after warm) ~1-5 ms
 launch/host/sync overhead (~2,100 launches)   ~6-12 ms  (requires mapped route path; 40 WDDM
                                                         route syncs alone can add 40-1200 ms [D])
```

DS2 decode (all experts VRAM-resident exact): dense 715 MB + routed ~0.9-1.0 GB / 300 GB/s ≈ 6 ms +
kernels/launches/syncs → dominated by per-layer route sync unless F11 fixed.

DS41 decode: dense 5.63 GB VRAM ≈ 18.8 ms floor; expert traffic 1.92 GiB/token: ~7.7% VRAM (148 MB),
~66% host (1.28 GiB; H2D ~50-60 ms at 22-25 GB/s or less on WDDM), ~25.5% disk (525 MB; QD parallel
~130-210 ms at 2.5-4 GB/s, overlapped); per-layer syncs and launches remain the risk → target 3-8 tok/s
if sync/readback is solved, otherwise sync dominates.

---

## 7. Fishbone (Ishikawa) diagram

```
                                  HIGH VRAM+RAM LOAD / SLOW PREFILL+DECODE
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
   |                            |                             |                        |
   | 1. CACHE UNIT & BUDGETS    | 2. I/O PATH                 | 3. SYNC & DISPATCH     | 4. MEMORY / COPIES
   |----------------------------|-----------------------------|------------------------|----------------------------
   | - 1 MiB tile slots         | - serial `read_at` mutex    | - route D2H+sync per   | - pageable 1 MiB host
   |   (8-11 GiB slot waste)    |   SetFilePointerEx+ReadFile |   layer (30-88/token)  |   slots (4 GiB), copy
   | - one pool for dense+exp   | - buffered reads; no IOCP  | - WDDM readback stalls |   host->bounce->VRAM
   | - all-or-nothing tensor pin|   /overlapped; prefetch dead|   (~32 ms/layer note)  | - bounce->host copy on
   | - want_pin steals slots    | - 2x 1 MiB bounce only      | - indexer D2H + host   |   every miss (2-3 copies)
   | - dense not all pinned     | - no whole-expert extents   |   topk + H2D sync      | - dense pinned in VRAM
   |   (DS41 -3.25 GB)          | - no read/compute overlap   | - per-chunk PinnedBuf  |   AND copied to host
   | - O(slots) eviction scan   | - 9.45 tiles/expert reads   |   alloc + sync         | - mapped PLE/Engram
   |   hash per slot per miss   | - serial 1 MiB H2D          | - lookup end syncs     |   page faults, unbounded
   | - host 4 GiB fixed vs 48GB | - plan wipes warm tiles     | - double logits sync   |   OS file cache (110 GB)
   | - no per-layer quotas      | - plan phase2 `break` when  | - per-tile matmul      | - token/PLE rows copied
   | - no profile seeding       |   host full                 |   launches (~8,300 DS41|   per row into row_pin
   |   (seed_heat/profile dead) |                             |   per token)           |
   |----------------------------|-----------------------------|------------------------|----------------------------
   |                            |                             |                        |
   | 5. PLANNER / METRICS       | 6. MODEL COVERAGE           | 7. HOST / OS           | 8. LAUNCHES / KERNELS
   |----------------------------|-----------------------------|------------------------|----------------------------
   | - query_plan 5 s default   | - deepseek4 absent (57GB    | - OS floor not sub-    | - 1 tile = 1 launch,
   |   counted inside prefill   |   DS4 cannot run)           |   tracted from host    |   no slab/fused/grouped
   | - per-query plan chosen    | - DS41 192 exp (not 160)    |   budget               | - gate/up/down separate
   |   from single prompt only  | - Qwen4 MTP blk40 ignored   | - page cache + private | - many tiny elementwise
   | - trace metadata startup-  | - DS41 no DSpark draft      |   host cache double-   |   launches per expert
   |   only; no cache trap/op   | - max_context Qwen4 2048    |   cache same pages     | - no CPU share / hybrid
   | - CLI lacks host/plan/prof | - candidate mask path only  | - WDDM shared mem cap  |   for cold experts
   |                            |   for long context         |   / pinned limits      |
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
```

---

## 8. What-if comparisons (byte-exact where [H]/[E])

| # | What-if | Qwen4 | DeepSeek41 | DeepSeek2 | Qwen3-MoE | DeepSeek4 |
|---|---|---|---|---|---|---|
| W0 | **Today** (auto 10,224 MiB VRAM; host 4 GiB; 1 MiB tiles) | dense pinned 2.360 GiB; 7,458 free slots; 2,486 experts (24.3%); host 1,365 experts (13.3%); ~63% expert routes to disk under uniform (some OS cache) | dense 5.240 GiB pinned only after prefill (5,546 slots); 4,678 free; 495 experts (6.4%); host 433 (5.6%); ~88% expert bytes to disk under uniform | dense 0.64 GiB; 9,413 free; 1,405 experts (84.4%); 1,339 tiles overflow; host 4 GiB ~610 | dense 1.161 GiB; 8,888 free; 2,962 (27.6%); host 1,365 (12.7%) | **cannot run** |
| W1 | **Planner off/out of prefill** (`query_plan_seconds=0` default; `plan_seconds` separate) | saves planner prefill cost; preserves prefill tiles | saves up to 5 s/request | prefill 8→~3 s (confirm A/B); decode first-token slight cost because planner no longer preloads, mitigate with warm cache | saves up to 5 s | n/a |
| W2 | **Exact dense slabs + exact whole-expert slots** (VRAM 10,224 MiB, same pinned payload) | 4,091 experts (40.0%), +64.6%; dense slot tail −350 MiB | 592 experts (7.7%), +19.6%; dense slot tail −181 MiB | **1,664 (100%) in 9,093 MiB < 9,413 free**; overflow 1,339→0; dense tail −~100 MiB | 3,316 (30.8%), +12.0%; dense tail −140 MiB | 425 (5.5%) if dense 7.35 GiB pinned |
| W3 | **Host auto ~40.8 GiB + exact per-expert host arenas + heat LRU + direct H2D** | **100% host** (10,240 experts, 19.08 GiB) + 40% VRAM → 0 disk after warm | **66.3% host (5,095) + 7.7% VRAM = 74% distinct**; 25.5% disk (15.66 GiB, 1,955 experts) | **100% host** too (but VRAM already 100% by W2 → set host small) | **100% host** (10,752, 28.61 GiB) → 0 disk after warm | ~80.6% host (6,189) + 5.5% VRAM = 86% distinct; 13.9% disk (7.0 GiB) |
| W4 | **Whole-expert 3-extent reads + IOCP QD 16 + staging ring 16–32 + prefetch overlap** | disk after warm 0; host-hit H2D from pinned host slot, no bounce copy | 3 reads/expert instead of 9.45; disk 525 MB/token overlapped at 2.5–4 GB/s → 130–210 ms hidden under GPU/CPU; host 1.28 GiB H2D at 20–25 GB/s (50–65 ms) | first load 9.5 GB at 2–4 GB/s (2.4–4.8 s) once, then 0 expert I/O | first-touch 30.7 GB → host; decode 0 disk | 13.9% disk/token (uniform ~0.24 GiB) overlapped |
| W5 | **Per-launch reduction via whole slabs** | ~2,766 dense tile launches → 475; total ~4,400→~2,100/token | dense 5,546→~600, expert 2,268→720 (3/ext, or 480 fused gate/up); total ~8,300→~1,800/token | dense 811→~190, expert ~1,045→470 (3/ext? 156×3=468) | dense 1,336→421; total ~5,450→~4,500 (experts already 1 tile/projection; fuse elementwise) | n/a |
| W6 | **Sync cleanup: persistent pos pin, remove lookup end sync & double logits sync, GPU indexer topk, mapped route readback/event** | ~45→~41 syncs (if route stays D2H) → 3 with GPU job table | ~61→~41 (drop 16 indexer + 4 redundant) → 3 | ~30→~27 → 3 | ~88→~84 → 3 | n/a |
| W7 | **Profile seeding + per-layer quotas + admission rounds** (basalt expert_tier constants) | top-106/layer (41.4% slots) captured 99.7% mean hits in 62-pos probe [D]; at 4,091 exact ≈ 102/layer → near-saturates probe; Qwen4 profile already on disk | port reference built-in `deepseek-v4.1` profile (`builtin.inc:5308-5309`); per-layer hot slots | port/profile or prompt-independent warm; with 100% VRAM less critical | profile for Qwen3 not built-in; prompt-based quotas + adaptive | needs profile |
| W8 | **Bounded PLE/Engram table page cache + batch row reads** | 16 rows/tok × 4 KiB = 64 KiB page traffic/tok (payload 1,408 B); 64 MiB cache | 48 rows/tok × 4 KiB = 192 KiB/tok (payload 6,912 B); 128–256 MiB cache; prevents OS cache eating 20+ GB | n/a (token rows only) | n/a | n/a |
| W9 | **Lower VRAM reserve from 2 GiB to measured workspace+KV+700 MiB WDDM floor** | budget +~1 GiB → +~530 exact experts (4,091→~4,620) | +~120 experts | already 100% via W2 | +~400 experts | +~150 experts (still small) |
| W10 | **CPU AVX2 share of host experts** (reference `gguf_expert_cpu`, basalt bus_by_rows) | up to 40-70% host experts on 6-core 5600X if 100-150 GFLOP/s unverified; removes H2D for those | likely GPU H2D wins for IQ1/IQ2 unless AVX2 fast; use CPU only for cold disk misses while GPU computes warm | n/a | potential; not first-order | potentially needed |

Projection of ideal discrete footprint (W2+W3+W8):

| Model | VRAM cache (exact) | Host slab footprint | Disk after warm | Table cache |
|---|---:|---:|---:|---:|
| Qwen4 | ~10.0 GiB (dense 2.36 GiB + 4,091 experts ≈ 7.6 GiB) | 19.08 GiB (all main experts) | 0 | 64 MiB |
| DeepSeek41 | ~9.98 GiB (dense 5.24 GiB + 592 experts ≈ 4.74 GiB) | up to 40.8 GiB (5,095 experts; tunable down to leave OS room) | 15.66 GiB (25.5% experts) | 128–256 MiB |
| DeepSeek2 | ~9.8 GiB incl. dense/workspace (all 1,664 experts 8.87 GiB) | 0 (optional small spare) | 0 | n/a |
| Qwen3-MoE | ~9.98 GiB (dense 1.16 GiB + 3,316 experts 8.82 GiB) | 28.61 GiB (all experts) | 0 | n/a |
| DeepSeek4 (once supported) | ~10.0 GiB (dense 7.35 GiB + 425 experts 2.80 GiB) | ~40.8 GiB (6,189 experts) | ~7.0 GiB (1,066 experts) | n/a |

---

## 9. Reference methods worth porting (and what not to copy)

### 9.1 `ninfer-all-RDNA` (working reference fork; note path is `ninfer-all-RDNA`)

| Reference artifact | What it does | Map to our engine |
|---|---|---|
| `src/core/expert_tier.h:38-120`, `.cpp:40-240` | Per-layer pools; decode passes add 1 per (token,expert); every 4 passes swap ≤64 most-routed missing experts into least-routed held ones, decay 0.95, `count >= 1.5*victim+2` and `min_count>=2`; `steady(per_pass) = per_pass*every/(1-decay)`; `seed()` scales profile counts to steady sum; `prompt()` adds prompt counts scaled down to steady; `admission_victim` scans 32 cold; `settle()` swaps all after prompt; O(log) prefix-ordered cold list up to 512 | Replace `WeightCache` raw decayed `unordered_map` heat + O(slots) scan with per-layer/per-pool tier; prevents a prompt's thousands of routes outweighing decode; gives per-layer quotas automatically when `pools[l]` = layer for per-layer quota, or slot-size pools |
| `src/models/expert_profile.h/.cpp:34-160` | Artifact-identity-checked JSON profile (`version, artifact_id, counts[layer][expert]`), embedded v4 counts, built-in family profiles (`builtin.inc:5304-5311` incl. `deepseek-v4.1` at lines 5308-5309); `pinning_order(counts, cached)` ranks experts by falling share of their layer's routes: first past device cache (most routed first), then cached ones, rarest last in files | Wire `expert_profile_path`; parse local `.krakenexperts.json` (`arch=qwen4exp, n_layer=40, n_expert=256, positions_scanned=62, layers[l].experts[{e,mass,hits}]`, full 256 per layer); port `pinning_order` for host slab filling |
| `src/models/expert_banks.h/.cpp`, `expert_delivery.h:192-314` | Whole-expert pieces `[gate; up]` and `down` runs as `ExpertPieces`; `ExpertDelivery` pools of slots by exact size class (`pools`, line 201), 1–2 whole-layer banks for wide calls, slot pools per layer/size, free→coldest; CPU share; fault-tolerant reads | Use exact per-layer blob geometry instead of 1 MiB tiles; `[gate|up|down]` contiguous slot; per-size pools avoid 9.45-tile rounding; optional layer-bank for prompt chunks (prefill) |
| `src/core/file_read_queue.h/.cpp:100-120, 286-350` | `FileReadQueue`: Windows IOCP + `FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS`, optional `FILE_FLAG_NO_BUFFERING`, 4096 alignment/bounce, depth 16; Linux io_uring; batch of reads, one caller serializes, overlapped with device work | Port to `rdna2/artifact/` (no CUDA deps): replace `MappedFile::read_at` hot path and bounce loop; queue all 3 extents per expert and all missed experts of a layer; direct/unbuffered option |
| `src/core/expert_delivery.cu:403-409, 626, 1218-1230, 1290-1342` | Batch reads for a layer, reads in flight 16, striped reads for drive mirror (`--expert-mirror`), wide calls use armed banks; preload/promote sweeps | Layer-batched reads with staging ring and per-slot events; optional mirror across E:/C: drives if both hold the same artifact (note local C: DS41 vs E: others) |
| `src/models/qwen4_exp/expert_stream.cpp:79-192, ...` | `ReadPool{kReadThreads-1}` + caller thread, two staging halves with events, per-layer slots with `share` (route weighs 1/256, call half at most), evict least-share subject to per-layer quotas, `slot_bytes` exact | Model for staging halves + normalized share counter; avoid raw prompt counts |
| `docs/flash-experts.md` §Slots/§Cache/§Long prompts/§Host not fit; `docs/expert-disk-reads.md`; `configs/*-host.ini`, `configs/edge0-145b-nvfp4-disk.ini` | Measured practices: 8 reads in flight + 256 MB pinned staging ring; slot order prefers layers that already ran past 3/4 equal share then upcoming layers last-first; prompt routes scaled to steady; host block pins most-routed past device cache first; under WDDM page-locked memory is capped (~half of 48 GB) and copy-engine copies may serialize — use copy kernel/mapped memory for WDDM | Adopt slot-ordering for prompt spans (do not let layer k's old experts evict layer k+1's needed ones); honest WDDM design; keep per-layer quota; use pageable host slabs or bounded pinned subset — do not attempt 40 GiB pinned under WDDM |
| Edge0 configs/docs | `expert-residency = host` / `disk` modes; built-in expert profiles; disk mode reads through OS page cache with 8 in-flight reads into 256 MB pinned ring | Provide both modes; DS41 needs explicit host slabs + unbuffered; Qwen4 could rely on OS cache in a lean mode if RAM tight; default auto picks explicit host tier |

### 9.2 Basalt

| Reference | What it does | Map |
|---|---|---|
| `basalt/src/models/qwen4exp/prefill/staging.hpp:37-190` | `Stager`: pinned ring 32 buffers (fallback pageable), 16 IO reader threads, `kAhead=64` `advise_willneed`, per-slot DMA events; jobs carry `fd/offset` for file extents; reader threads block in `pread` so threads = in-flight reads; launching thread queues DMA and records event | Blueprint for staging ring + overlapped prefetch; port with HIP pinned buffers + events; on Windows use IOCP or 8–16 threads with overlapped reads (g0 probe `overlap_enabled=0` in HIP events probe does not preclude OS overlapped IOCP) |
| `basalt/src/models/qwen4exp/prefill/stream.cpp:38-47` | Measured WDDM: per-layer host readback of routing counts ~32 ms on RTX 5060 Ti, regardless of stream; readback stalls working queue; snapshot disabled on Windows/WSL2 | Strong warning for our per-layer route D2H + sync design (F11); must probe on RX 6700 XT/ROCm, eliminate or minimize readbacks |
| `basalt/src/models/qwen4exp/serve/tiers.cpp:200-330, 616+`; `tier_rank.hpp` | `rank_ahead`, `apply_pending`, `xq_round`: side-stream staged swaps/promotions, pending residency published only after copy lands, once-bar/base share caps, `SwapRanker` thresholds 1.5 margin, protected experts, profile save due timer | Side-stream promotion between tokens; avoid counting a candidate resident before its H2D event completes; per-layer caps |
| `basalt/src/models/qwen4exp/prefill/stream.cpp`/`staging.hpp` | Lookahead ring staged ahead of launches; jobs ordered in launch order | Overlap disk read of expert e+1..e+N with kernels of expert e; in decode, after route D2H, sort/batch all expert extents and let GPU run cached experts while I/O fills ring |
| `basalt/docs/` routed/cache docs | 2-bank/loan/borrow, profile placement, cached experts stripped of extra copies | Keep idea of borrowed banks for prompt chunks; avoid lending complexity on first pass |

**Windows/WDDM cautions** [D] [G]: g0 probe `canMap=1, same_ptr=1`, mapped host roundtrip works; pinned
1 GiB allocation costs ~103 ms; WDDM pinned/ shared-memory cap ~45–50% of RAM (Basalt caps auto pinned at
45%; reference docs note WDDM charges page-locked memory against ~half of Windows memory). Therefore the
40.8 GiB host tier must be **pageable per-layer arenas** (2 MiB-aligned VirtualAlloc) with only a bounded
pinned staging ring (~256–512 MiB), or a small pinned hot subset (`--pin-expert-gib`, default ≤1 GiB).
Unbuffered aligned reads into pageable arenas are fine (no DMA from them); direct H2D from a pinned hot
subset/ring skips the bounce copy.

---

## 10. Redesign blueprint — lean tiers, exact units, overlapped I/O

### 10.1 Tier budgets and slot geometry

```
VramBudget:
  free = hipMemGetInfo(); total = facts.vram_total
  reserve = measured_workspace_kv(chunk, max_context) + 700 MiB WDDM floor   // replace hardcoded 2 GiB after probe
  budget = min(total - reserve, free - 512 MiB) rounded down to 4 KiB (or 1 MiB for reporting)

DenseResident (VRAM):
  static ordered list per model of every per-token dense tensor:
    output head, engram_kv, shared experts (gate/up/down), zproj/attn_output_b/a, routers,
    attn_q_b/a, attn_kv, hc fns, compressor/indexer, PLE key/value ...
  allocate exact-size device slab per tensor (align 64/4 KiB), load once via read queue -> pinned
  staging -> H2D (no host copy), never evict, never populate host tier, never set want_pin
  Qwen4: 2.36 GiB (475 tensors)  DS41: 5.240 GiB (472 tensors, 7,351 MiB exact)
  DeepSeek2: 681 MiB + kv_b 32 MiB  Qwen3: 1.188 GiB
  token_embd + PLE/Engram tables: NEVER resident; row lookups through bounded page cache

ExpertVRAM (VRAM) = budget - dense_resident - 2-slot safety
  Per-layer pool: slot_bytes_l = align_up(blob_bytes_l, 4096)
  Slot layout: [gate rows | up rows | down rows] (3 extents; internal offsets recorded)
    Qwen4 L3-32 1,900,544 B (464 4K pages); L0-2/33-39 2,301,952 B (562 pages)
    DS41 7,741,440..10,229,760 B (round to 4K, <= +2 KiB)
    DS2 5,226,496 / 6,307,840 B; Qwen3 2,654,208 / 3,059,712 B; DS4 7,077,888 B (if added)
  Per-layer quotas q_l = min(E_l, floor(B_e * w_l / (sum w * s_l))), w_l from profile share or 1/E
  Fill greedily by share/bytes; fixed q_l for run; swaps only inside quota (or pool by size class)
  Capacity ledger: Qwen4 4,091; DS41 592; DS2 1,664 (all); Qwen3 3,316; DS4 425

HostExpert (RAM, pageable per-layer arenas, optional pinned hot subset):
  TotalPhys = GlobalMemoryStatusEx().ullTotalPhys
  OS_floor = max(6 GiB, min(8 GiB, 0.125 * TotalPhys))  (config --ram-reserve-mib=6144)
  fixed = staging ring + table page cache + host misc (<=1 GiB)
  B_host = min(expert_pool_bytes, max(0, TotalPhys - OS_floor - fixed))   // ~40.8 GiB on 48 GB
  per-layer h_l slots of slot_bytes_l (same exact layout), disjoint hotset ranking from VRAM
  (VRAM = hottest, host = next hottest) so distinct coverage is maximized; when pool fits wholly in
  host (Qwen4/DS2/Qwen3), host may hold bytes also present in VRAM (eviction free)
  heat+decay tier (basalt constants), not pure LRU; prompt routes scaled to steady()
  default host_expert_cache_mib = 0 (auto); 0-disabled only via explicit flag?
  Direct H2D from host slot if pinned subset/registered, else read queue from file for disk misses

Table cache:
  Qwen4 PLE 64 MiB LRU of 4 KiB pages (16 rows/token = 1,408 B payload / 64 KiB page traffic)
  DS41 Engram 128-256 MiB LRU of 4 KiB pages (48 rows/token = 6,912 B / 192 KiB)
  batch all rows for chunk; aligned reads via read queue, overlapped; bypass OS cache with
  FILE_FLAG_NO_BUFFERING or at minimum PrefetchVirtualMemory in parallel

Staging ring (pinned host, 256-512 MiB):
  16-32 slots of max_slot_bytes (DS41 max 10.23 MB -> 24 slots = 246 MB; Qwen4 2.30 MB -> 64 slots = 147 MB)
  per-slot event; jobs are [gate_off, up_off, down_off] extents from file or host slot;
  read workers fill ring ahead of launch order; H2D on copy stream or same stream ordered by event
```

### 10.2 Data structures / API sketch

```cpp
struct BlobGeom {                 // per layer (uniform within layer)
  uint32_t gate_off, up_off, down_off; // relative to slot base
  uint32_t gate_rows, up_rows, down_rows, k_in, k_down;
  uint32_t blob_bytes, slot_bytes; // align_up(blob, 4096)
};
struct ExpertPool {               // one per (tier, slot size class) or per layer
  DeviceBuffer slab;              // count * slot_bytes
  std::vector<int32_t> slot_of;   // [layer*E+expert] or per-layer -> slot index (-1)
  std::vector<int32_t> owner;     // slot -> global expert id
  std::vector<float> share;       // normalized per-layer route share, decayed per pass
  std::vector<int32_t> free_slots;
  min_heap heat_order;            // lazy invalidation => O(log n) eviction
};
struct ReadBatch { std::vector<QueuedFileRead> reads; std::vector<CopyOp> copies; };
class ReadQueue {                 // port of reference FileReadQueue
  static std::unique_ptr<ReadQueue> open(paths, bool direct, size_t depth /*16*/);
  void read(std::span<const QueuedFileRead>); // batches all extents; caller serialized
};
struct StagingRing {              // basalt Stager analog over ReadQueue/IOCP
  std::vector<PinnedBuffer> slots; std::vector<Event> slot_done;
  void submit(std::vector<ExpertJob> jobs);   // ordered in launch order
  const void* wait_and_acquire(int job);      // returns pinned slab; H2D from it
  void release_after_copy(int job);
};
```

### 10.3 Target flowcharts

**Target whole-expert miss + overlap (decode/prefill per layer)**:

```mermaid
flowchart TD
    A["route ids/weights on device"] --> B["mapped pinned route buffer<br/>(kernel writes ids+ready flag, release fence)<br/>NO hipMemcpyAsync+full sync"]
    B --> C["host reads layer routes (flag/event)"]
    C --> D["tier.lookup: for each active expert -><br/>VRAM slot / host slot / disk job"]
    D --> E["enqueue GPU kernels for VRAM-hit experts immediately<br/>(slab pointers; 3 launches/expert)"]
    D --> F["ReadQueue.read(batch of disk extents)<br/>3 extents/expert -> staging ring slots<br/>depth 16, QD 8-16"]
    F --> G["copy stream: H2D staging -> VRAM slot/host-miss scratch<br/>per-slot event; compute waits only on that expert"]
    E --> H["elementwise + scatter add"]
    G --> H
    H --> I["tier.end_pass(): decay/prompt scale; every 4 passes<br/>swap <=64 best-gain experts inside quota (side stream)"]
    I --> J["heat-predicted prefetch of next layer's likely experts<br/>into staging ring while current layer computes (optional)"]
```

**Target VRAM tier + host tier + staging**:

```
         +---------------------------- VRAM (10.0 GiB usable) -----------------------------+
         | DenseResident slabs (exact bytes, never evicted, 1 launch per linear)            |
         |   Qwen4 2.36 GiB | DS41 5.24 GiB | DS2 0.68 GiB | Qwen3 1.16 GiB | DS4 7.35 GiB  |
         | ExpertVRAM per-layer pools of exact whole-expert slots [gate|up|down]            |
         |   Qwen4 4,091 | DS41 592 | DS2 1,664 (100%) | Qwen3 3,316 | DS4 425               |
         | KV / state / workspace (computed, not guessed)                                   |
         +---------------------------------------------------------------------------------+
                    ^ H2D from pinned staging/host-hot slot (one copy, no bounce round-trip)
                    |
    +---------------pinned staging ring (16-32 slabs, 256-512 MiB) <-- ReadQueue/IOCP QD16 ---+
    |                                                                                        |
    |  +----------------------- HostExpert (pageable arenas, auto <=40.8 GiB) -----------+   |
    |  | per-layer exact slots [gate|up|down]; next-hottest disjoint set; heat LRU;     |---+-- disk misses
    |  | direct H2D if pinned hot subset, else memcpy only on miss (never on hit)       |   |   (DS41 ~25.5%,
    |  +--------------------------------------------------------------------------------+   |    DS4 ~13.9%)
    |                                                                                        |
    +--- PLE/Engram bounded 4 KiB page cache (64/128-256 MiB) <-- batch row reads ----------+
```

### 10.4 Exact function-level changes

| # | File / function (current lines) | Change |
|---|---|---|
| 1 | `include/ninfer/rdna2/engine.h:31-37` | Defaults: `host_expert_cache_mib = 0` (auto), `query_plan_seconds = 0.0` (opt-in) or keep 0 and rename; add `ram_reserve_mib=6144`, `vram_reserve_mib=0` (measured), `expert_profile_path` used; expose in CLI (`tests/rdna2/test_e2e.cpp:25-26` and smoke) |
| 2 | `gguf_runtime.cpp::Impl` `:840-867` | Compute budget with measured workspace/KV (call after init allocations or estimate function) + WDDM reserve; log `budget_bytes`, `dense_bytes`, `expert_slots`, `host_bytes` in `startup_report` |
| 3 | `WeightCache::pin_tensor` `:202-229` → `DenseResident::pin_exact` | Allocate one exact device slab per tensor (`rows*row_bytes`); load via `ReadQueue`+pinned staging to device; no host tier; order fixed per model; fail loudly if dense does not fit (never leave partial dense for expert pool); remove `pin_tensor` per-1MiB loop |
| 4 | `init_deepseek41` pin block `:2656-2676` | Full per-token dense list in priority order: `output`, `engram_kv`, shared experts ×3, `attn_output_b`, `attn_output_a`, `ffn_gate_inp`, `attn_q_b`, `attn_q_a`, `attn_kv`, `hc_*_fn`, `compressor_kv/gate`, `index_attn_k/q_b`, `index_proj`. Total 5,625,958,848 B. Call all dense linears with `want_pin=false` (slab pointer instead of cache) |
| 5 | `init_qwen4` `:1836-1865`, `init_deepseek2` `:1500-1520`, `init_qwen3moe` `:1300-1310` | Same exact-slab dense resident; keep `token_embd`/PLE/Engram out of cache; reserve `row_src`/staging outside budget |
| 6 | `WeightCache` class `:129-458` → split `DenseResident` + `ExpertTier` + `HostTier` + `ReadQueue` | ExpertTier: per-layer `BlobGeom`, exact slot pools, `slot_of`, normalized share, `seed/prompt/end_pass` (basalt constants: every 4, swaps 64, decay .95, min_gain 2, min_count 2, gain_ratio 1.5); min-heap cold order (remove `alloc_slot` O(slots) scan `:308-334`); key `(t.part, offset)` (fix `:215,:240,:267,:400`) |
| 7 | `HostTier::alloc_host_slot/upload_host/prefetch_host` `:265-275, :342-372` | Per-layer arenas of exact `slot_bytes_l` (VirtualAlloc 2 MiB aligned, lazily committed per slot), heat+decay eviction LRU list, O(1) free list; `prefetch_host` evicts instead of requiring free; never cache dense/pinned tiles (`upload` `cache_host=false` for `want_pin`, `:254-255`); direct H2D from pinned hot slots/staging |
| 8 | `MappedFile::read_at` `mapped_file.cpp:177-212` + new `FileReadQueue` | Replace hot-path read with IOCP `ReadQueue` (port `ninfer-all-RDNA/src/core/file_read_queue.cpp`): `FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS` (+ optional `NO_BUFFERING`, 4 KiB aligned bounce), depth 16, batch API; add `MappedFile` read handle without per-file mutex for queued handle or per-slot OVERLAPPED |
| 9 | `linear()` `:954-980` | Split into `linear_slab(t, slab_ptr, rows, k, ...)` one launch per whole dense tensor/expert projection; keep tracing one op row with `launches=1`; expert path calls `linear_slab(gate_slab, EF, H)` etc.; later fuse gate+up or grouped job table (`ggml_ops.hip:790-816` add slab variant with grid over all rows) |
| 10 | `plan_query_cache` `:994-1143` | Default disabled; when enabled run **outside** prefill timer (`generate_tokens` `:3837-3856` sample `prefill_end` before planning or add `plan_seconds` separate); never `drop_streaming_entries()` (`:1039`); rank by normalized layer share/bytes from profile+prompt `prompt()` scaled to steady; per-layer quotas; host phase uses `prefetch_host` with eviction (remove `break` `:1122`); report counters |
| 11 | `lookup_rows_dequant` `:1145-1189` | Remove unconditional end `stream.synchronize()` `:1186` (batch loop syncs before reuse only); add `TablePageCache` for `per_layer_token_embd` rows with 4 KiB aligned batch reads via `ReadQueue` (parallel prefetch all rows of a chunk before dequant); keep mmap path as fallback (or use `MappedFile::prefetch` batch) |
| 12 | Position staging in `qwen4_forward_chunk:1896-1906`, `deepseek2:2700-2710`, `qwen3moe:3369-3379` | Persistent `PinnedBuffer pos_pin` sized chunk_capacity*4 in `Impl`; fill and async H2D without per-chunk `hipHostMalloc`/sync (or compute positions on device from `pos0`); remove sync after H2D |
| 13 | Logits `qwen4_logits:2234-2239`, `deepseek41_logits:3329-3334`, `deepseek2_logits:3336-3345`, `qwen3moe_logits:3530-3539` + `copy_logits_to_host:3559-3571` | Remove first `stream.synchronize()` after linear (D2H on same stream is ordered); keep single sync after D2H; consider GPU argmax writing one int (removes full logits D2H of 1 MB+ and CPU argmax? outputs need logits for scoring but generation only needs argmax) |
| 14 | Route readback: Qwen4 `:2112-2116`, DS2 `:2789-2795`, DS41 `:3211-3215`, Qwen3 `:3440-3444`; DS41 indexer `:3108-3144` | DS41: move `select_candidates`/`select_topk` to a GPU kernel (operate on `scores`/`candidate_mask` device buffers; remove scores D2H + topk H2D + 2 syncs per indexer layer); route: write ids/weights to mapped pinned buffer from routing kernel (probe coherence on WDDM; release fence; host spin/event wait) or use event-query instead of full stream sync; place route kernel after independent dense work; long-term device-side expert job table with host servicing misses only |
| 15 | `init_*` small tensor copies `copy_tensor_f32_to_device:919-950`, `upload_vector_f32:1523-1531` | Batch all small F32/BF16 tensors into one pinned staging buffer, convert on host, one H2D burst, one sync at end of init |
| 16 | `write_metadata:3732-3769`, `trace.cpp:645-723`, `startup_report:3669-3718` | Add end-of-run cache counters + `cache` trap row (vram hits/misses/evicts, host hits/misses/evicts, disk reads/bytes, host read bytes, plan seconds, per-layer quota table) at `trace.finish()`; add `plan.query` op scope; add `last_plan_seconds` into `GenerationResult`/trace; don't snapshot counters only at construction (`engine.cpp:134`) |
| 17 | Per-layer vectors `:2127-2146, :2802-2827, :3220-3250, :3451-3474` + PLE row_ids `:1920, :2961` | Reuse scratch vectors in `Impl` (`counts/offsets/cursor/grouped_ids/w`, `row_ids`) sized max(layers, experts, chunk*cols) per call; avoid per-layer heap churn |
| 18 | `init_deepseek41` geometry `:2304-2309` + new `deepseek4` path | Add `deepseek4` config/init/forward (separate file `gguf_runtime_ds4.cpp` or arch switch): hidden 4096, 43 layers, FF 2048, 160 experts top-6, hash layers 0-2 via `ffn_gate_tid2eid.weight`, REAP layout ds4-compact-v1, compress ratios 4/128 + compressor APE, 21 indexer layers/64 heads/128 dim/topk 512, shared count 1, HC 4 streams/Sinkhorn 20, clamped SwiGLU limit 10, scale 1.5, YaRN rope factor 16; map to existing `ds41` kernels where math matches after oracle validation |

### 10.5 CLI / telemetry

Add/expose on test binaries and `Rdna2Engine`:
`--cache-mib N|auto`, `--host-expert-cache-mib N|auto|0`, `--query-plan-seconds S` (default 0),
`--expert-profile PATH`, `--ram-reserve-mib`, `--vram-reserve-mib`, `--direct-io on|off`,
`--staging-mib`, `--pin-expert-mib`.
Expose in `GenerationResult`: `plan_seconds`, `plan_vram_bytes`, `plan_host_bytes`, `plan_experts`,
`load_seconds`, `cache_stats` end-of-run. Trace trap `cache` + `plan.query` op + sync readback breakdown.

---

## 11. Top 10 actions ranked by ROI

Ranked by benefit per engineering hour on the three runnable targets (Qwen4, DS41, DS2/Qwen3); DeepSeek4
is a separate prerequisite (see action 10 note).

| Rank | Action | Concrete change | Expected gain [E] | Effort / risk |
|---:|---|---|---|---|
| **1** | **Take query planning out of prefill and fix its defaults** | `engine.h:35` default `query_plan_seconds=0`; sample `prefill_end` before planning (`gguf_runtime.cpp:3848`); when enabled, keep warm tiles (remove `drop_streaming_entries()` at `:1039`), scale per-layer prompt counts, evict host LRU instead of `break` at `:1122`; report `plan_seconds` separately | DS2 prefill **8 s → ~3 s**; up to 5 s/request saved on DS41/Qwen4; no stale cache wipe. Validate with 3-run A/B `query_plan_seconds=0/5` on DS2 smoke prompt | 1–2 h, low risk (behavior-only; same tokens) |
| **2** | **Auto-size host tier + exact whole-expert host arenas + heat LRU** | `engine.h:31` default 0=auto; compute from `GlobalMemoryStatusEx` minus 6 GiB OS floor minus ~1 GiB; replace 1 MiB pageable heap slots (`:448,:303-306,:342-357`) with per-layer arenas of exact `slot_bytes_l`, O(1) free list + heat/decay eviction; `prefetch_host` with eviction; don't cache dense; direct H2D from pinned hot subset/staging | Qwen4 host 13.3%→**100%** (19.08 GiB), DS41 5.6%→**66.3%** (40.8 GiB), Qwen3 12.7%→**100%** (28.61 GiB), DS2 →100%; zero disk after warm on Qwen4/DS2/Qwen3; removes 1 MiB tail waste and OS-cache duplicate copies; DS41 disk traffic 1.92 GiB/token → ~0.49 GiB/token uniform (before profile skew) | 1–2 days; medium (memory budgeting under WDDM: keep pageable arenas, pin only staging/hot subset; test RAM trim) |
| **3** | **Exact whole-expert VRAM slots + exact dense slabs** | Replace 1 MiB `WeightCache` tile pool (`:129-458`) with per-layer `BlobGeom` slots `[gate|up|down]` aligned 4 KiB + per-size pools; `acquire` returns slab pointers; exact dense resident slabs (action 4) | DS2 **100% VRAM resident** (1,664 experts 9,093 MiB < 9,413 free; removes 1,339-tile overflow/1.31 GiB); Qwen4 2,486→**4,091** (+64.6%); DS41 495→**592** (+19.6%); Qwen3 2,962→**3,316** (+12.0%); recovers 350/181/100/140 MiB dense tail and 10.9/9.4/1.6/8.1 GiB expert slot waste | 2–4 days; medium-high (touches every linear call; keep oracle/token parity tests) |
| **4** | **Fix dense pinning and isolate dense from expert budget** | Full priority list at init (DS41 all 5.626 GB incl. output_a/b, shared, routers, compressor/indexer; Qwen4/DS2/Qwen3 already near-complete); remove `want_pin` from streaming dense calls (`:3001..3298`), never `cache_host` pinned/streaming dense (`:254-255`); enforce dense budget + minimum expert reserve; never allow pinned dense to reach `slots-2` (`:251`); warn/refuse too-small cache | Eliminates DS41 3.2 GB duplicate host fill and 3.22 GB per-request reloads; prevents 2-slot expert collapse at 512 MiB–4 GiB caches (fixes old 512 MiB thrash regime); frees host 4 GiB for ~400 more DS41 experts / all Qwen4 etc. | 4–8 h; low-medium |
| **5** | **Parallel overlapped I/O: IOCP/ReadQueue + staging ring + whole-expert 3-extent reads** | Port `FileReadQueue` (reference `file_read_queue.cpp:100-120,286-350`) replacing `MappedFile::read_at` sync path; batch all missed experts of a layer as 3 extents each; staging ring 16–32 slabs (256–512 MiB pinned) with per-slot events; prefetch next experts in launch order; read from host slot directly to VRAM on hits; no `SetFilePointerEx` mutex per tile | 3 reads/expert vs 9.45; disk latency overlapped with kernels/H2D; DS41 525 MB/token disk (uniform) hidden; 2–3x on cold first-load; unlocks host/disk split | 2–4 days; medium-high (Windows overlapped I/O + HIP event correctness; test drive cache/direct; verify prefetch accuracy) |
| **6** | **Slab kernels: one launch per dense tensor / expert projection** | Add `linear_slab` in `ops/ggml_ops.hip` (`matmul_f32` 790-816 already takes row counts; call once with full rows and slab pointer); change `linear()` `:954-980` and all dense/expert calls to pass slab base + offsets; trace one op with launch count 1 | DS41 ~8,300→~1,800 launches/token (~4.5x fewer); Qwen4 ~4,400→~2,100; Qwen3 dense 1,336→421; removes per-tile acquire loop/host overhead; 1-kernel bandwidth utilization for output head/attn_output_b/sheexp; phase 2 fuse gate+up or grouped expert table | 2–3 days; medium (kernel grid sizing for 129k rows, register/occupancy; keep per-type routes) |
| **7** | **Remove sync stalls and per-chunk allocations** | Persistent `pos_pin` member/no sync (Qwen4 `:1896-1906`, DS2 `:2700-2710`, Qwen3 `:3369-3379`); remove `lookup_rows_dequant` end sync `:1186`; remove first logits sync (`:2237` etc.); DS41 indexer top-k/candidate select on GPU (remove `:3108-3144` D2H/H2D syncs); route ids via mapped pinned memory + release fence/flag or event query (probe WDDM) instead of `hipMemcpyAsync` + full `stream.synchronize()`; reuse scratch vectors | Removes ~20 syncs/token DS41 (16 indexer + pos/logits/engram), ~4–5 others; removes per-chunk `hipHostMalloc/Free`; if per-layer route sync costs even a fraction of Basalt's ~32 ms/layer WDDM measurement, decode jumps dramatically; 3 syncs/token possible with GPU-side job table | 1–3 days first phase (GPU indexer topk + redundant syncs + scratch); mapped route readback 1–2 days with probe; medium risk (visibility/fences, WDDM) |
| **8** | **Profile seeding + per-layer quota heat tier + O(log n) eviction** | Parse `.krakenexperts.json` (Qwen4 40×256 mass/hits; full 256 entries/layer, 62 positions) and port `read_expert_profile`/builtin `deepseek-v4.1` counts; call `seed_heat` at steady sum; implement basalt `ExpertTier` policy (per-layer quota `q_l`, prompt counts scaled to steady, every-4-pass swaps ≤64, decay .95, gain 1.5×+2, min_count 2) and min-heap cold order replacing `alloc_slot` scan `:308-334` | Qwen4 exact 4,091 experts ≈102/layer sits near probe's top-106 (99.7% mean routed hits, min 94.8% [D]); removes 142–243M hash lookups per 64-token chunk (O(slots) scan); DS41 gets built-in profile prior; stops cold prompt routes from evicting decode hot set | 1–2 days; medium (policy tuning; probe data caveat: external, 62 positions, not audited; verify with live traces) |
| **9** | **Bounded PLE/Engram table page cache + parallel row reads** | Add 4 KiB page cache (Qwen4 64 MiB, DS41 128–256 MiB) filled by aligned reads via `ReadQueue`; batch all row ids for a chunk and prefetch in parallel before `dequant_rows_f32`; bypass OS page cache or at least `PrefetchVirtualMemory` ranges; fallback to existing `host_ptr` path | Qwen4 16 rows/token (1,408 B payload; 64 KiB page traffic), DS41 48 rows/token (6,912 B; 192 KiB page traffic) no longer serial page faults; stops 110 GB table access from filling/trimming OS page cache and evicting host expert slabs; removes per-row 4 KiB disk latency spikes | 1 day; low-medium (row correctness exact; handle Eof/row bounds; benchmark hit rate) |
| **10** | **DeepSeek4 model path + end-of-run telemetry/CLI (parallel workstream)** | (a) Implement `deepseek4` executor (§10.6) so the local 57.47 GB model runs; (b) refresh trace metadata at `trace.finish()` + add `cache` trap and `plan.query` op + `GenerationResult` cache/plan stats; (c) expose CLI flags (`--host-expert-cache-mib`, `--query-plan-seconds`, `--expert-profile`, `--direct-io`, reserves) | Unblocks DeepSeek-V4-Flash (45.35 GiB experts; at 10,224 MiB VRAM only 5.5% fits, host auto holds 80.6%, disk 7.0 GiB remains → expects 2-4x slower per token than Qwen4/DS2, needs parallel I/O + host tier to be usable); telemetry makes every future claim measurable (currently end-of-run counters are invisible) | Model path: 1-2 weeks high risk; telemetry/CLI: 0.5-1 day low risk; do telemetry first (part of actions 1-3 evidence) |

**If DeepSeek-V4-Flash is a must-ship target**, swap action 10a to the top of a separate model roadmap:
without it the 43-layer/160-expert model cannot load at all; its geometry and hash/REAP semantics are in §2
and §10.6.

---

## 12. Verification plan and evidence gaps

1. **Planner A/B (action 1)**: using a test harness that sets `EngineOptions` (add CLI
   `--query-plan-seconds` to `test_e2e`/`test_smoke`), run DS2 smoke prompt and 2-token `gen` with
   `query_plan_seconds=0` vs `5.0`, cache default and 512 MiB, cold and warm, 3 repeats; compare
   `prefill_s`, `decode_s`, token ids. Prediction: ~3 s vs ~8 s on the 21-token prompt; identical token
   IDs (cache policy must not change results). Also verify `plan_query_cache` currently causes
   `prefill_seconds` inflation by instrumenting `t_before_plan/t_after_plan`.
2. **VRAM capacity checks (actions 3–4)**: extend `startup_report` to print per-tier slot bytes, dense
   bytes, quota per layer, and free bytes; assert on DS2 at default cache: exact-slot expert bytes
   9,093 MiB <= free 9,413 MiB → `expert_disk_misses == 0` after first load; on DS41 at 512/1024/2048/4096
   MiB assert `free_expert_slots >= 2*k` (never 2); Qwen4 2,486→4,091 experts.
3. **I/O microbenchmark (action 5)**: replicate g0 probe's 64 MiB read test at tile sizes 1 MiB (current)
   vs 5–10 MiB extents, buffered vs `NO_BUFFERING`/aligned, QD 1/4/8/16, OS cache warm/cold; measure
   GB/s and latency p50/p95 on the actual SSD(s) (E: and C:); validate IOCP fallback/error paths.
   Note g0 probe reported `overlap_enabled=0, random_access=0` for that probe; do not infer real device
   queue depth from it.
4. **Numeric equivalence**: every optimization here is placement/staging only; keep bit-for-bit same tokens
   and `score_tokens` values as current (test_e2e `gen` IDs and `scores`); the reference `ExpertDelivery`
   notes placement changes rounding only if CPU computes an expert — GPU paths remain exact (byte-for-byte
   weights). If CPU share is added later, run FP64 oracle + KLD/token agreement per reference docs.
5. **Cache/perf telemetry**: add end-of-run metadata + cache trap rows before claiming hit rates; include
   `plan_seconds`, `vram_dense_bytes`, `vram_expert_bytes`, `host_expert_bytes`, `disk_read_bytes`,
   `host_read_bytes`, evictions, swaps, syncs, launches. Today's trace metadata is a startup snapshot.
6. **WDDM route readback probe**: measure one route D2H+`stream.synchronize()` cost per layer and 40-layer
   total on RX 6700 XT/ROCm 10.x with a microbenchmark (like g0 probe) and with existing trace `sync`
   rows (`host_us`). Basalt's 32 ms/layer is a CUDA/WDDM data point, not a ROCm measurement; if ROCm is
   cheap, priority 7 changes; if similar, mapped-readback/GPU job table becomes #1 decode fix.
7. **Not executed in this review**: no GPU inference runs, no builds, no code edits. All byte counts are
   from headers; capacity/pin results are exact simulations of `pin_tensor`/`acquire` logic; timing
   improvements marked [E] are projections and must be measured. The reported 3 s→8 s DS2 regression is
   taken from the task statement; the +5 s mechanism is code-verified, the exact contribution on the
   target prompt needs the A/B in (1).

---

## Appendix D — DeepSeek4 model-path notes (referenced as §10.6)

Local `deepseek4` file header facts **[H]**:
- 43 blocks `blk.0..blk.42`, hidden 4096, 64 attention heads, `head_count_kv=1`, key/value length 512,
  q_lora_rank 1024, output_group_count 8, output_lora_rank 1024, sliding_window 128, YaRN factor 16,
  original context 65536, compress_rope_freq_base 160000.
- `compress_ratios` length 44: `[0,0,4,128,4,128,...]` alternating; 41 layers have compressor tensors
  (`attn_compressor_{ape,gate,kv,norm}`); 21 layers have indexer (`indexer.attn_q_b`, `indexer.proj`,
  `indexer_compressor_{ape,gate,kv,norm}`), indexer 64 heads × 128 dim, top_k 512.
- Experts: 43 layers × 160 kept experts (REAP keep_count 160 of 256, layout `ds4-compact-v1`,
  `reap.layer.expert_count=[256...]`), top-6, FF 2048, `ffn_gate_exps/up/down` IQ2_XXS/IQ2_XXS/Q2_K 7,077,888 B
  per expert; shared count 1 (3×~383 MB total 1,149,763,584 B); routers 56,360,960; 3 hash layers carry
  `ffn_gate_tid2eid.weight` (first 3 layers, `hash_layer_count=3`), no `exp_probs_b.bias` for those 3
  (40 biases present).
- Hyper-connections 4 streams, sinkhorn 20, epsilon 1e-6; SwiGLU clamp 10; expert_weights_scale 1.5;
  expert_weights_norm true; output_hc_{base,fn,scale} at output.
- Token embedding F16 1,059,061,760 B; output Q8_0 562,626,560 B; vocab 129,280; tokenizer `gpt2` with
  `pre=joyai-llm` already mapped to `kDeepseek3Pattern` in `gguf_tokenizer.cpp:54`; chat_template present.
- Separate DSpark drafter file has `deepseek4-dspark`, 1 stage, `block_size=5`, target layers [40,41,42],
  `markov_rank=256`, 160 experts same 7,077,888 B (1,132,462,080 B) + 179,135,968 B dense.

This is a substantial new family; `deepseek41`'s geometry checks (`gguf_runtime.cpp:2304-2309`) and
attention/compressor/indexer math are not compatible. Implement in a separate file with its own validation
and FP64 oracle tests for hash routing, REAP mapping, compression ratios 4/128, indexer with 64 heads, and
clamped SwiGLU; reuse only generic GGUF helpers and HC/sparse-attention kernels after re-qualification.

---

## Appendix A — exact parser output summary (representative) [H]

- Qwen4 shard 1: 912 tensors; shard 2: 1 tensor (`per_layer_token_embd.weight`, 14,080,315,392 B);
  duplicate name exists across shards (handled only by `gguf.cpp:438-470`). Expert tensors 123 (40 main
  layers ×3 + blk.40 ×3) totaling 21,344,813,056 B (main 20,489,175,040 + MTP 855,638,016).
- DeepSeek4: 1,328 tensors, 129 expert tensors totaling 48,695,869,440 B; 43 layers all class
  7,077,888 B/expert; dense 8,767,552,860 B.
- DS41: 1,043 tensors across shards 1–6 (0+307+294+277+164+1); 120 expert tensors totaling
  66,036,695,040 B; 40 layers; dense non-expert incl. Engram table 116,676,314,848 B (of which 110.6 GB is
  table); dense per-token excl. token_embd/table = 5,625,958,848 B.
- DS2: 377 tensors; 78 expert tensors (26 MoE layers ×3) totaling 9,527,361,536 B; dense 833,058,816 B.
- Qwen3-MoE: 1,011 tensors; 252 expert tensors (84×3) totaling 30,718,033,920 B; dense 1,423,001,600 B.

## Appendix B — simulation method

Temporary Python scripts in `C:\Users\rr\AppData\Local\Temp\opencode\` (not in repo):
`gguf_audit.py` (GGUF v3 header/offset/type parser), `summarize.py` (category rollups),
`pin_sim.py` (exact `pin_tensor` all-or-nothing tile accounting and init order per model),
`dense_tiles.py` (streaming dense `want_pin` growth, dense tile totals, budget sweep),
`collide.py` (cross-shard key collision check for every linear tile key),
`stats.py` (per-layer blob tile counts, dense group breakdown). All read-only against model files.

## Appendix C — exact paths and docs cross-reference

- Current runtime: `src/rdna2/runtime/gguf_runtime.cpp` (3,891 lines), `engine.h` (`include/ninfer/rdna2/engine.h`),
  `artifact/mapped_file.cpp`, `artifact/gguf.cpp`, `core/device.cpp`, `core/trace.cpp/h`, `ops/ggml_ops.hip`,
  `text/gguf_tokenizer.cpp`.
- Local models: `E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001/00002-of-00002.gguf` (+ `.krakenexperts.json`);
  `E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf` (+ `...REAP-MTP...gguf`);
  `C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001..00006-of-00006.gguf`;
  `C:\models\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf`;
  `C:\models\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`.
- Existing docs: `STREAMING_MODELS.md` (baseline trace/measurements; note its §3 says default cache 2048 MiB
  while code/engine.h now default `vram_weight_cache_mib=0` auto = 10,224 MiB on this card; `gr_rt` source
  has since gained host cache/qwen4exp not reflected there), `MOE_EXPERT_TIER_RESEARCH.md`
  (design/estimates; its "no Qwen4 path yet" is stale), `RDNA2_FUNCTION_TABLE.md`,
  `BASALT_MOE_STREAMING_NOTES.md`, `DEEP_TRACE_MAP.md` (qwen35 dense path), `RDNA2_FIRST_INFERENCE_FLOW.md`.
- Reference fork `C:\Users\rr\Desktop\RocmInfer\ninfer-all-RDNA`: `src/core/expert_tier.{h,cpp}`,
  `src/models/expert_profile.{h,cpp}`, `src/models/expert_banks.{h,cpp}`, `src/models/expert_pinning.{h,cpp}`,
  `src/core/expert_delivery.{h,cu}`, `src/core/file_read_queue.{h,cpp}`, `src/models/qwen4_exp/expert_stream.cpp`,
  `src/models/expert_profiles/builtin.inc`, `docs/flash-experts.md`, `docs/expert-disk-reads.md`, `docs/edge0.md`,
  `configs/*-host.ini`, `configs/edge0-145b-nvfp4-disk.ini`.
- Basalt `C:\Users\rr\Desktop\RocmInfer\basalt`: `src/models/qwen4exp/prefill/staging.hpp`,
  `src/models/qwen4exp/prefill/stream.cpp`, `src/models/qwen4exp/serve/tiers.cpp`,
  `src/models/qwen4exp/serve/tier_rank.hpp`, `src/models/qwen4exp/serve/tier_profile.hpp`.
