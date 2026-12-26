# Family gap analysis: reference engines vs RocmInfer (pure ROCm/RDNA2)

Date: 2026-12-26
Scope: Qwen families and other model families in
`C:\Users\rr\Desktop\RocmInfer-Max` vs
`C:\Users\rr\Desktop\sources\{llama.cpp,basalt,Strata,veltra-public}`.
This is the research record; the actionable, status-tracked checklist is
`rdna2ref/FIX_CHECKLIST.md`.

## 0. Method

Four parallel read-only audits:
1. Qwen-family implementations in reference engines.
2. Qwen-family implementations in our code.
3. Non-Qwen family implementations in reference engines vs ours.
4. Qwen-family literature (Qwen3.8 report, vLLM/SGLang/llama.cpp, FLA/FlashQLA, RDNA docs).

Legend: **GAP** = reference has a concrete mechanism we lack or have behind
an opt-in/env switch; **BUG** = correctness/loader issue; **WIN** = our engine
already matches or has a stronger mechanism.

---

## 1. Qwen families

### 1.1 Cross-family Qwen gaps

| Area | Reference | Ours | Gap |
|---|---|---|---|
| GDN decode | Fused single-launch conv1d+norm+beta/alpha+recurrence+gated norm (`basalt gdn.cu`, `llama.cpp gated_delta_net.cu`, `Strata fused_gdn.dp.cpp`) | `gdn_prep_f32` + serial `gdn_recurrent_norm_f32` separate; `qwen4_ops.hip:463` | **GAP: M — fuse prologue+recurrence+epilogue** |
| GDN prefill | Chunked WY/UT (C=16–64) in `Strata gdn_chunk.cu`, `basalt gdn_prompt.cu`, `llama.cpp gated-delta-net-mma.cu` | Chunk path exists (`gdn_chunk_prefill_f32`) but env-gated `ROCMINFER_RDNA2_CHUNK_GDN`; default serial | **GAP: M — make chunked prefill default after parity** |
| GDN state bytes | FP16/FP8/lazy state options in veltra `deltanet.h:42-53`; exactness gated | fp32 state, ~216 MiB/token decode on Qwen3.8 | **GAP: M — optional BF16/FP16 state, exactness gate** |
| QSA indexer | Dense exact path + skip indexer until QSA threshold (`veltra qsa_dead`); radix block top-k; SIMT FP32 scorer on RDNA2 (`Strata qsa_select.dp.cpp`); early-exit valid column (vLLM PR #73048) | `qsa_indexer_select_kernel` serial thread-0 emit (`qwen4_ops.hip:1802-1815`); `idx_k_proj` unconditional per QSA layer | **GAP: H — indexer skip + parallel select + early-exit** |
| QSA paged path | Device-built page/range lists; capacity-sized grids for graph capture | D2H + `stream.synchronize()` + host page-list per QSA layer (`gguf_runtime_impl.h:12333-12393`) | **GAP: H — remove per-layer D2H/sync** |
| MoE routing | One kernel/layer: block per token, parallel exp, k-pass block argmax (O(k·n)); fused route+group T<=8; no host sync (`basalt router_top10.cu`, `Strata q36_engine.cu:893-909`) | `route_topk_f32` good, but route D2H+sync per layer in T=1 (`:12741-12761`) and multi-token (`:13008-13016`); device path opt-in and currently slower | **GAP: H — device grouping without host sync; tune batching** |
| MoE shared expert | Fused into routed pipeline; shared gate is scalar `sigmoid(x·gate)` applied after SwiGLU, not router weighted (`basalt shared_expert.cu:1-20,72-85`) | Qwen4 shared expert runs after route wait (`:13234-13279`); qwen35moe uses 3 linears for T<=8 | **GAP: M — overlap with route wait; fuse T<=8** |
| MoE gate/up layout | Pack gate_up as merged matrix at load (`llama.cpp create_tensor_gate_up_exps`, `build_moe_ffn:2642-2656`) | Separate gate/up expert tensors; grouped kernel reads both, split gate/up slower on Qwen4 (37→25 tok/s) | **GAP: L — loader merge or repack-only-at-stage** |
| HC pipeline (Qwen4) | Fused HC pre/post kernels (`basalt hc_fused.cu`, `llama.cpp dsv4_hc_pre_gated`); `STRATA_HC_PERSIST` −2.8..−4.2% verify window on RX6900XT | 6+ elementwise kernels per HC site (`group_rmsnorm→hc_lo→hc_read_combine→hc_post`); `q4_hc_proj` two linears when no fused inject | **GAP: M — fuse HC pre/post epilogues** |
| PLE (Qwen4) | Device-side n-gram gather (`basalt ple_dev.cu`), history advance, runtime streaming of huge table | Row ids computed on CPU each forward (`:11700-11742`); `lookup_rows_dequant` cold path allocs device buffers + host memcpy + H2D per call (`:7071-7153`) | **GAP: H — device n-gram/row gather, persistent buffers, page cache** |
| Dense A8/dot4 | Standard int8 path; no env gate | Gated behind `ROCMINFER_RDNA2_DOT4` (`:6689-6693`, `:12859-12863`) | **GAP: M — default after oracle check** |
| Decode multirow Q5_K/Q6_K | Shape-general | Only special-cases `k=2816/8192` (`ggml_ops.hip:2879-2903`) | **GAP: L** |
| Launch/host overhead | Graph-captured decode windows (`basalt session_graphs.cpp`, `Strata hy4_graph.hip.h`) | `std::getenv` in forward hot path, per-layer vectors, no graph capture | **GAP: M** |

### 1.2 Per-family specifics

#### qwen3moe
- **GAP**: `init_qwen3moe` does not call `configure_quant_i8`/`configure_device_moe`, so A8 MoE down and device grouping are unreachable.
- **GAP**: no early next-layer expert prefetch (qwen4 pattern `:13215-13231`).
- **GAP**: partial RoPE throws (`qwen3moe/forward.cpp:30-31`); `chunk_capacity` not clamped to 1024 as qwen35/qwen35moe.
- **WIN**: attention prefill dispatch fixed (`attention_gqa_prefill_kernel`; device 42.7s→6.68s, prefill 190.8→258.2 tok/s).

#### qwen35moe
- **GAP**: GDN uses `gdn_prep_f32` + `gdn_recurrent_norm_f32` serial; `qwen35_ops` fused decode/chunk kernels (`:2257,2317`) not used; QKV+gate and beta+alpha are separate launches.
- **GAP**: no early prefetch / `configure_device_moe`; shared expert not fused for T<=8.

#### qwen35 dense
- **GAP**: per-layer 4-byte H2D `decode_pos_dev` instead of `rope_pos_f32(..., pos0)` (`:9252-9257`).
- **GAP**: 8 separate rotate/rotate-producer launches per layer (no producer fusion); `configure_quant_i8` absent in init; GDN not using `qwen35_ops` decode/chunk.
- Literature ceiling for registered 2B PTQ1_0 kernels: prefill T=24 14.6ms → ~8.5-9.5ms; decode 2.55ms → ~1.9-2.0ms.

#### qwen4exp / Qwen3.8 Flash Next
- **GAP (largest measured)**: per-layer route D2H + busy-wait/sync; measured ~8.81 ms/step gap after `shared_gate` (48×~184us), 451-638 ms/run route syncs; device path currently opt-in and was slower due launch/batching (we fixed experts>256 grouping bug in `moe_group_routes_kernel`, but still need active batching).
- **GAP**: shared expert should overlap route wait (~1.0ms/step hideable).
- **GAP**: PLE row gather host-side per-forward alloc + mmap memcpy; no page cache.
- **GAP**: HC fuse; QSA parallel select + paged range device build; chunked GDN default; A8 default.
- **WIN/known**: `qwen4exp` geometry, sparse QSA codecs, MTP/DFlash exist; MTP/DFlash default off due measured net loss (`diagnose-6700xt.m:135-142`).

---

## 2. Non-Qwen families

### 2.1 Concrete bugs / loader-drift gaps in our code

- **DeepSeek4**:
  - `src/families/registry.cpp:13-19` returns wrong family for `"deepseek4"`; `gguf_runtime_impl.h:6461-6464` dispatches `deepseek41`/`deepseek4` through wrong init; duplicate branches `:19536-19539,19575,19600`. The hash-routing branch itself exists at `:14235-14255`.
  - Shared expert width/clamp metadata hard-coded: `expert_shared_count` and `swiglu_clamp_shexp` not read; `EF` used at `:16281-16288,14365-14369`; per-layer `w.swiglu_limit` ignored in `deepseek41_forward_chunk`.
- **Inkling2**:
  - Registry/geometry/prefix: `inkling2\forward.cpp:7,60-70` hard-codes `inkling2_loop` metadata and geometry; `inkling2_ops` per-visit extents hard-coded at `:329,840`; architecture name `"inkling2"` missing from registry. Vocab padded/unpadded differs in metadata (`llama.cpp inkling2.cpp:17-19,87-89`).
- **K2**:
  - Per-head q/k norm metadata not loaded/applied (`k2\forward.cpp:101-130`, `gguf_runtime_impl.h:9360-9434`); assumes MoE (`experts>0`), fixed `expert_ff`, ignores `wo_b`/norm placement; dense fallback broken.
- **Laguna**:
  - Per-element attention gate unsupported (`laguna\forward.cpp:235-237`); SWA pattern hard-coded period-4 instead of metadata (`:225`, `gguf_runtime_impl.h:5861`).
- **Flint**:
  - Router bias/scale/norm/gating metadata ignored (`flint\forward.cpp:94-98`; `gguf_runtime_impl.h:11225-11228`); no KV quant/host; missing output bias/rope scaling.
- **Hy4**:
  - Shared-row MLA + split-K missing; KV FP8/Q8 cache codecs not wired; routed experts use generic linears not grouped kernel; `wk_b`/`wv_b` not pre-transposed (`hy4\forward.cpp:488-507`); no grouped/deferred apply.
- **DeepSeek2**:
  - Split-K MLA attention absent (serial note loop at `deepseek2\forward.cpp:269-293`); KV quant/host cache absent (`:279-282`); host-side route grouping/sync (`gguf_runtime_impl.h:15594-15606`).
- **Gemma4**:
  - `k_eq_v` single cache (derive V on read) missing (`gemma4\forward.cpp:299-330`); shared-KV layers missing; loader does not accept separate gate/up or fused qkv/per-layer FF variants (`:749` checks); FP8 KV missing.
- **Dense/llama**:
  - `lookup_rows_dequant` host mmap row gather/memcpy/H2D; no batched read-ahead; per-family tokenizer pre-tokenizers missing for Inkling2/Hy4 (`src\text\gguf_tokenizer.cpp:150-152` only special-cases DeepSeek41).

### 2.2 Family-specific reference mechanisms worth borrowing

| Family | Reference mechanism | Where |
|---|---|---|
| Gemma4 | `k_eq_v` single KV cache, derive V on read; shared KV layers | `basalt gemma4\pack.hpp:25,36,45`, `kernels\attn.cu:238`; `basalt gemma4.md:64-68` |
| DeepSeek2/4 MLA | Compressed MLA cache codecs (FP8/Q8/INT8 + RoPE), split-K MLA attention, tree-8 compact KV | `Strata hy4flash\run\mla_attn.hip.h:28-32,44-47`; `basalt hy4flash\kernels\mla.cu:50-85`; `Strata ds4_hip_kernels.hip` |
| DeepSeek4.1 | Engram batched read-ahead, lazy read-only table, prompt row pruning/skip | `basalt deepseek41\prefill.cpp:690-747`, `llama.cpp deepseek41.cpp:282-329,364-372` |
| Hy4 | Shared-row MLA + split-K + Q8/FP8 cache + grouped MoE; DFly2 drafter | `Strata hy4flash\run\{mla_attn,sk_rdna2}.hip.h`; `basalt hy4flash\session_*` |
| Inkling2 | NVFP4 KV after normalized Hadamard; per-row attention slices; decayed lookup expert policy | `basalt inkling2\kernels\attn.cu`, `kv_nvfp4_parity.cu`, `docs inkling2.md:52-55,106-111` |
| K2 | Device-side route+group; MoVA fused grouped kernel; loader metadata parity | `llama.cpp k2-horizon.cpp:184-206,307-330`; `basalt models\k2*` |
| Laguna | Reference gate/norm/pattern metadata; device route+group | `llama.cpp laguna.cpp:273-296` |
| Flint | Loader metadata (router bias/scale/norm), device grouped dispatch | `llama.cpp flint.cpp:151-176` |
| Dense | Device-resident embeddings/gather, graph execution, tuned tiles | `llama.cpp ggml`; `FLOWCHART_Function_comparisons.md` |

### 2.3 Cross-family structural gaps

- **CPU expert share** exists only in Qwen4 (`gguf_runtime_impl.h:16896-16966`, `run_cpu_moe_share:7634-7716`); reference engines have `--pcie-frac`-style split and peer/CPU tiers (`Strata AMD_HIP.md:594-610`: +15%/+13% decode on RX6900XT). Generalize per-miss cost-model CPU share to all MoE families (measured-gated).
- **Device-side routing/grouped dispatch** exists for gemma4/inkling2/deepseek2, missing in k2/laguna/hy4/flint/deepseek41/deepseek4/dense (`:9000-9009,9412-9428,11050-11092,11229-11266,16071-16220`).
- **Expert cache policy**: our `WeightCache` has heat/LRU/Least-Stale, but reference engines use timestamped lookup counters with half-life and copy-by-use promotion (`basalt expert_tier.hpp:114,323-325`; `inkling2` decayed lookups / visit^0.75). Adopt to stop one-shot expert thrash. Host cache now dynamic 2-16GB; revisit with measured target policy.
- **Graph capture/replay**: reference captures decode/verify windows (`Strata hy4_graph.hip.h:1184-1212,2926-2948`; `basalt session_graphs.cpp`); ours has no graph path and several host-sync route loops.
- **Large-table/Engram/PLE reads**: our `lookup_rows_dequant` fallback uploads whole table to VRAM when one batch exceeds pin size (`:7105-7129`), and does host memcpy/H2D per row; reference batches read-ahead and marks lazy tables read-only (`llama.cpp deepseek41.cpp:364-372`; `basalt deepseek41\prefill.cpp:690-747`).
- **Deterministic batched/spec accumulation**: reference groups experts and combines in deterministic order independent of batch/window (`veltra transformer.cpp:250-254`; `basalt gemma4.md:64-68`); our per-expert fallbacks order by expert id and can vary with T (`:9835-9865,9092-9137`). Add deterministic reduce order before enabling more speculation.
- **Prefix/state snapshots**: our `prefix_snaps` exists (`:9956-10122`) but disabled for host/paged KV or MTP/drafter and lacks stateful family regions (`ds41_history`, `hy4_history`, Inkling visit caches/histories, GDN states). Extend snapshot region lists; reference has `HybSnapshot` + fork slices (`veltra transformer.h:76-90,144-181`) and basalt checkpoints.
- **Family tokenizers**: `src\text\gguf_tokenizer.cpp:150-152` only special-cases DeepSeek41; missing Inkling2/Hy4 pre-tokenizers; validate parity before trusting speed comparisons.

---

## 3. RDNA2-specific engineering rules from the reference audits

- **No WMMA/MFMA on gfx1031**. Use wave32, `v_dot4_i32_i8` / `__builtin_amdgcn_sdot4` (signed dot4) and `v_dot2_f32_f16`; do not port CDNA WMMA kernels.
- **No hipBLASLt / tuned fp16-in-fp32-out rocBLAS** on gfx1030 (`Strata AMD_HIP.md:575-587`). A custom tiled GEMM or fp16-in/fp16-out with fallback is required.
- **LDS ≤64 KiB/workgroup**, VGPR pressure bounded; Strata's per-arch GDN tuning (vLLM PR #62909) shows bit-exact 1.5–1.67× gains from tile/stage selection; avoid >64KiB configs.
- **GDN state**: veltra FP16 state halves footprint and is bit-exact; llama.cpp RDNA3 showed register-state vs LDS is chip-dependent; measure on gfx1031.
- **QSA on RDNA2**: FP32 SIMT scorer is the measured default on gfx103x; radix top-k over blocks; early-exit valid width; dense exact path until QSA budget threshold.
- **Launch overhead** matters on Windows/WDDM; fuse/ graph-capture decode; avoid per-layer `std::getenv`, vector allocation, and blocking route D2H.
- **Host-memory staging**: pinned host mapped arena caused AMD failures elsewhere (`AMD_HIP.md:428-439`); use bounded pinned staging buffers and explicit copy streams/events.

---

## 4. Prioritized fix list — actionable checklist

Full working tracker (all findings, acceptance gates, BPW baseline):
`rdna2ref/FIX_CHECKLIST.md`. The P0–P2 summary below is the checklist view.

### P0 — correctness/unblockers
- [ ] **DeepSeek4/4.1 wiring**: registry mapping + init dispatch + remove
      duplicate branches; ensure hash routing reachable.
      `registry.cpp:13-19`, `gguf_runtime_impl.h:6461-6467,19536-19600`.
- [ ] **Inkling2 loader**: metadata prefix selected by arch, geometry from
      metadata, per-visit extents, `"inkling2"` registry entry.
- [ ] **Qwen4 route-sync removal**: device-side routing/grouping with
      active-slot table and no per-layer D2H/sync; overlap shared expert with
      route wait. (Measured 8.81 ms/step gap.)
- [ ] **Qwen4/qwen35 GDN**: fused decode kernel + chunked prefill default
      after parity; keep FP32 state for exactness, optional FP16 state later.
- [ ] **Qwen4 QSA**: skip indexer until QSA threshold; parallel radix
      selection; remove per-layer paged D2H/sync.

### P1 — big measured wins
- [ ] **Qwen4 HC/PLE**: fuse HC pre/post; device n-gram gather; persistent
      buffers; bounded page cache for PLE table.
- [ ] **Grouped MoE prefill**: persistent dynamic tile scheduler, fused
      gate+up, active-expert batching (device grouped path parity-valid after
      `moe_group_routes_kernel` experts>256 fix but slower due launch shape;
      tune/bench).
- [ ] **qwen3moe/qwen35moe**: configure_quant_i8/device_moe, early next-layer
      prefetch, fused GDN/QKV+gate/beta+alpha, shared expert fusion.
- [ ] **qwen35 dense**: `rope_pos_f32(..., pos0)` instead of 4-byte H2D;
      producer fusions; use qwen35_ops GDN decode/chunk.
- [ ] **Cross-family CPU expert share + device routing** for
      k2/laguna/hy4/flint/deepseek families, measured on RX6700XT before
      default.

### P2 — memory/graph/scale
- [ ] **Prefix/state snapshots** per family; deterministic batched decode
      accumulation.
- [ ] **Graph capture** for decode/verify windows after removing host syncs.
- [ ] **Engram/PLE batched read-ahead** and lazy-table handling; stop
      whole-table VRAM fallback.
- [ ] **Family-specific cache codecs** (Gemma4 `k_eq_v`, Hy4 FP8/Q8 MLA,
      Inkling NVFP4) and loader flexibilities.
- [ ] **Expert-policy upgrade**: timestamped lookup counters/half-life/
      copy-by-use across all MoE families.
- [ ] **BPW assessment**: finish per-family `bpw_total`/experts/other/embd and
      residency-fit table (see §0 of `FIX_CHECKLIST.md`).

---

## 5. What to verify before claiming parity/speed

- Greedy token IDs identical to baseline for fixed prompt/seed/settings; for family-specific changes compare against reference engine output.
- Three-run medians per config; report prefill/decode tok/s and trace: H2D bytes/transfers, syncs, per-kernel ms/GB/s.
- Never enable lossy routes/tail skipping by default; keep top-k authoritative. Tail-skipping benchmarks are separate and quality-gated.
- Family-specific metadata/tokenizer parity must be verified before trusting numbers.
