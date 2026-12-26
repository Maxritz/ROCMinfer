# RocmInfer fix checklist (RDNA2-first, pure ROCm)

Working tracker for the findings in `FAMILY_GAP_ANALYSIS.md`. Every box must
be closed only with a correctness result and a measured before/after trace
(three-run median; one model / one process at a time). Back up source before
each change batch; keep the two previous backups.

Targets: prefill **> 2000 tok/s**, decode **> 200 tok/s**. Do not change
top-k routing, do not dequantize weights, do not move token/kernel hot-path
work to the CPU. MTP/speculation stays deferred until the core path is
correct.

---

## 0. Baseline, evidence and BPW assessment

- [ ] Freeze one-process baselines (greedy IDs, prefill/decode tok/s, trace
      H2D GB/transfers, sync count, per-kernel ms and GB/s) for every family.
      - Current recorded: Qwen4 TI `116.1 / 36.06` (short `27-31 / 34-37`),
        qwen3moe `258.2 / ~39`, qwen35moe recorded, deepseek2 recorded,
        gemma4 recorded. Fill missing families.
- [ ] BPW per model/family: record `bpw_total`, `bpw_experts`, `bpw_other`,
      `bpw_embd`, per-layer expert bytes, and residency budget assumptions.
      - Known: Qwen4 TI `4.07009` (`experts_gb=34.6685`, `other_gb=2.71633`,
        `embd_gb=29.5793`, 320 experts/top-10); Qwen4 IQ3 `3.42838`
        (`experts_gb=42.913`, 512 experts/top-10); gemma4 `3.34`; qwen35
        dense `5.10`; qwen35moe `5.10`; qwen3moe `4.85`; deepseek2 `5.28`.
- [ ] Mark model-fit class per model (full-fit vs over-budget) and expected
      weight/state bytes per token. BPW assessment is not complete while any
      MoE family lacks its own row.
- [ ] Record a trace schema check: per-op device/idle/host time, launches,
      grid/block, bytes, syncs, H2D/D2H, allocations, and correctness diff.

## 1. P0 correctness and unblockers

**Priority note (2026-12-26): DeepSeek4/4.1 is deferred to last.** Its models are
very large and may be capped around ~600 prefill / ~70 decode; do not spend
Qwen4/prefill/decode time on it. The minimal wiring fix is kept compiling and
the rest moves to the end of the queue.

### 1.1 DeepSeek4 / DeepSeek4.1 wiring
- [ ] `family_kind("deepseek4")` returns `FamilyKind::deepseek4` and
      `family_kind("deepseek41")` returns `FamilyKind::deepseek41`
      (`src/families/registry.cpp:13-19`).
- [ ] Init dispatch calls `init_deepseek41()` for `deepseek41` and
      `init_deepseek4()` for `deepseek4` (`gguf_runtime_impl.h:6461-6467`).
- [ ] Remove duplicate/dead `deepseek41` branches in forward dispatch,
      logits, vocab, cache reset and describe (`:19536-19600`, `:19725`,
      `:19759`, `:20041-20048`, `:6990`, `:18694`); add explicit
      `deepseek4` branches where the family needs its own path.
- [ ] Re-enable `ds4_mtp_use` gates consistently
      (`gguf_runtime.cpp:340,382,630,762,885-886,918`), verify only after the
      core path is correct.
- [ ] Confirm hash routing is reachable in `deepseek4_forward_chunk`
      (`:14235-14255`); no-nan/no-sentinel check on a hash layer.
- [ ] Read `expert_shared_count` and `swiglu_clamp_shexp`;
      replace hard-coded `EF` shared widths (`:16281-16288,14365-14369`) and
      scalar clamp use with per-layer `w.swiglu_limit`.
- [ ] Acceptance: both architectures load, describe geometry matches GGUF,
      greedy IDs match reference/scalar oracle, `ctest` 11/11.

### 1.2 Inkling2 loader
- [ ] Register `"inkling2"` (alongside `"inkling2_loop"`) in
      `registry.cpp:12`.
- [ ] Select metadata prefix by architecture (`inkling2.` vs
      `inkling2_loop.`), not hard-coded loop prefix
      (`inkling2/forward.cpp:7`).
- [ ] Read all geometry from metadata rather than the hard-coded constants
      (`inkling2/forward.cpp:60-70`); support variable loop counts.
- [ ] Pass per-visit/per-layer relative extent to attention kernels instead
      of fixed values (`inkling2_ops.hip:329,840`).
- [ ] Accept padded/unpadded vocab metadata
      (`llama.cpp inkling2.cpp:17-19,87-89`).
- [ ] Acceptance: both inkling2 variants load; minimum-shape parity check.

### 1.3 Qwen4 route-sync removal and MoE residency
- [ ] Remove per-layer route D2H + busy-wait/sync from the hot path:
      T=1 `gguf_runtime_impl.h:12741-12761`, multi-token `:13008-13016`,
      and the shared-route wait.
- [ ] Extend `moe_prepare_active_slot_table` / grouped device path to partial
      residency: device route counts/offsets, active-slot table, stage only
      missing active experts, upload slot metadata only, never route IDs.
- [ ] Fix `run_grouped_moe_device` launch shape: active-expert grid
      (`grid.y = active_experts`, skip zero-count CTAs), avoid `E` CTAs and
      fixed `max_count=48`; keep the measured-correct `moe_group_routes_kernel`
      (`ggml_ops.hip:10016`) for experts >256.
- [ ] Overlap shared-expert compute with route D2H wait instead of running it
      after the wait (`:13234-13279`); shared gate remains scalar
      `sigmoid(x·gate)` applied after SwiGLU, not router-weighted.
- [ ] Delete the debug `ROCMINFER_RDNA2_DEVICE_MOE_COMPARE` harness once the
      default path is validated.
- [ ] Acceptance: Qwen4 TI greedy IDs unchanged, trace shows zero per-layer
      route D2H/sync on grouped path, H2D bytes/token falls, grouped gate/up
      and down bandwidth rises; 3-run median improves over `116.1 / 36.06`;
      qwen3moe A/B IDs unchanged.

### 1.4 Qwen4 / Qwen35 GDN
- [ ] Make chunked GDN prefill the default after parity (`gdn_chunk_prefill_f32`,
      `gdn_chunk.cu`/`gdn_prompt.cu` reference), removing the
      `ROCMINFER_RDNA2_CHUNK_GDN` requirement.
- [ ] Use/fuse the `qwen35_ops` decode path (single-launch conv1d update +
      norm + beta/alpha + recurrence + gated norm/gate), keeping separate
      prologue/epilogue only where parity requires.
- [ ] Verify FP32 state exactness; evaluate optional FP16/BF16 state only with
      an exactness gate (veltron `step16/chain16`, state ~216 MiB/token on
      Qwen3.8).
- [ ] Handle head pairing by index arithmetic (`h % h_k`) for GGUF ordering.
- [ ] Acceptance: prefill and decode IDs bit-identical to current path;
      chunked path default; per-kernel trace shows reduced launches/time.

### 1.5 Qwen4 QSA indexer and paged sparse path
- [ ] Skip indexer/`idx_k_proj` while `(pos+1) < (budget/R+1)*R` (dense exact
      attention until QSA threshold) and make `idx_k_proj` conditional.
- [ ] Replace serial thread-0 block emission in `qsa_indexer_select_kernel`
      (`qwen4_ops.hip:1802-1815`) with parallel/radix select preserving
      lowest-index tie rule.
- [ ] Remove per-layer D2H + `stream.synchronize()` + host page-list build in
      the paged sparse path (`gguf_runtime_impl.h:12333-12393`); build
      page/range lists on device capacity-sized for graph capture.
- [ ] Evaluate early-exit valid column and split-K/online-softmax for long
      decode attention.
- [ ] Acceptance: greedy IDs match dense path when QSA active, lower select
      kernel time and sync count, trace shows device-built page lists.

## 2. P1 measured wins

### 2.1 Qwen4 HC and PLE
- [ ] Fuse HC pre/post pipelines (`hc_pre`, `hc_post`, stream mean/write-back)
      from 6+ elementwise launches into dedicated kernels; support fused
      inject tensor instead of `q4_hc_proj` two linears
      (reference: `basalt hc_fused.cu`, `dsv4_hc_pre_gated`).
- [ ] Move PLE n-gram row-id gather/history advance to device
      (`basalt ple_dev.cu`).
- [ ] Replace `lookup_rows_dequant` cold path (`gguf_runtime_impl.h:7071-7153`)
      per-call device allocation + host mmap memcpy + H2D with persistent
      buffers and bounded page cache/streaming; never upload the whole PLE
      table.
- [ ] Acceptance: Qwen4 trace shows reduced HC launches and PLE host time,
      IDs unchanged.

### 2.2 Grouped MoE prefill
- [ ] Stop falling back to host route sorting/readback when the layer is
      partially resident; use the device active-slot grouped path.
- [ ] Persistent dynamic tile scheduler, active-expert-major packing aligned
      to the GEMM tile, fused gate+up (or loader-merged gate_up) layout,
      inverse route map scatter.
- [ ] Keep `ROCMINFER_RDNA2_MOE_SPLIT_GATE_UP` opt-in unless a family-specific
      measurement wins (currently slower on Qwen4, faster on qwen35moe/
      deepseek2).
- [ ] Acceptance: long-prefill trace shows matmul/grouped bandwidth well above
      current 14-25 GB/s (decode already 220-325 GB/s); prefill median
      increases with identical IDs.

### 2.3 qwen3moe
- [ ] Call `configure_quant_i8` / `configure_device_moe` in `init_qwen3moe`
      so A8 MoE down and device grouping are reachable.
- [ ] Add early next-layer expert prefetch (Qwen4 pattern `:13215-13231`).
- [ ] Fix partial-RoPE throw and clamp chunk capacity to 1024 if required.
- [ ] Keep the validated attention GQA prefill dispatch
      (`attention_gqa_prefill_kernel`, 42.7s→6.68s device, 190.8→258.2 tok/s).
- [ ] Acceptance: prefill/decode IDs unchanged; 3-run median and trace.

### 2.4 qwen35moe
- [ ] Switch GDN decode/prefill from generic `gdn_prep` +
      `gdn_recurrent_norm` to `qwen35_ops` fused decode/chunk kernels.
- [ ] Fuse QKV+gate and beta+alpha launches.
- [ ] Add early prefetch and `configure_device_moe`; fuse shared expert for
      `T <= 8`.
- [ ] Acceptance: greedy IDs fixed; decode trace launch count and time drop.

### 2.5 qwen35 dense
- [ ] Replace per-layer 4-byte H2D `decode_pos_dev` with
      `rope_pos_f32(..., pos0)` (`:9252-9257`).
- [ ] Fuse the 8 rotate/rotate-producer launches per layer where profitable.
- [ ] Add `configure_quant_i8` in init and use `qwen35_ops` GDN decode/chunk.
- [ ] Acceptance: IDs unchanged; trace H2D transfers drop; compare against
      2B PTQ1_0 literature ceiling (prefill 14.6ms→~8.5-9.5ms, decode
      2.55ms→~1.9-2.0ms).

### 2.6 Cross-family CPU expert share and device routing
- [ ] Generalize Qwen4 CPU expert share (`:16896-16966`,
      `run_cpu_moe_share:7634-7716`) to all MoE families using per-miss
      cost-model and measured-gated defaults.
- [ ] Add device route+group+dispatch for k2/laguna/hy4/flint/deepseek41/
      deepseek4/dense (reuse gemma4/inkling2/deepseek2 pattern).
- [ ] Replace busy-wait/host grouping at `:9000-9009`, `:9412-9428`,
      `:11050-11092`, `:11229-11266`, `:16071-16220`.
- [ ] Acceptance: per-family A/B on RX 6700 XT; no regression default.

## 3. P2 memory, graph and scale

### 3.1 Family correctness/loader follow-ups
- [ ] **K2**: load/apply per-head `attn_q_norm`/`attn_k_norm`; support
      dense-only (`experts==0`), per-layer `expert_ff`,
      `moe_every_n_layers`, `wo_b`/norm placement.
- [ ] **Laguna**: per-element attention gate; read SWA pattern metadata
      instead of period-4 (`laguna/forward.cpp:225,235-237`,
      `gguf_runtime_impl.h:5861`).
- [ ] **Flint**: read router bias/scale/norm/gating metadata; add KV
      quant/host paths, output bias, rope scaling.
- [ ] **Hy4**: shared-row MLA attention + split-K; FP8/Q8 cache codecs;
      pre-transpose `wk_b`/`wv_b`; grouped/device MoE; per-layer
      `indexer.types`; optional M-RoPE/vision and DFly2 drafter.
- [ ] **DeepSeek2**: split-K MLA attention; KV quant/host cache;
      device-side route grouping; `expert_gating_func`, per-layer FF, nextn.
- [ ] **Gemma4**: implement `k_eq_v` single cache with derive-V-on-read;
      shared-KV layers; loader acceptance of separate gate/up, fused qkv,
      per-layer FF; FP8 KV.
- [ ] **Dense/llama**: remove host mmap row gather/memcpy/H2D in
      `lookup_rows_dequant`; add batched read-ahead.
- [ ] **Tokenizers**: add/verify Inkling2 and Hy4 pre-tokenizers
      (`src/text/gguf_tokenizer.cpp:150-152` only special-cases DeepSeek41).

### 3.2 State, determinism and snapshots
- [ ] Extend `prefix_snaps` (`:9956-10122`) region lists to `ds41_history`,
      `hy4_history`, Inkling visit caches/histories, GDN conv/recurrent
      state; re-enable for host/paged KV where safe.
- [ ] Ensure deterministic batched/spec accumulation independent of batch
      width/window: sort expert routes and reduce in stable order
      (`:9835-9865,9092-9137`; veltron `transformer.cpp:250-254`).
- [ ] Add hybrid state rollback/snapshot tests before any speculation.

### 3.3 Graph capture
- [ ] Remove host-sync route loops first; then capture decode/verify windows
      (`Strata hy4_graph.hip.h:1184-1212,2926-2948`, per-shape cache) with
      clean eager fallback on OOM.
- [ ] Acceptance: graph replay vs eager identical IDs, lower host span and
      sync count.

### 3.4 Engram/PLE and prompt pruning
- [ ] Stop whole-table VRAM fallback for large tables; use bounded page cache
      + aligned unbuffered reads + batched read-ahead
      (`lookup_rows_dequant:7105-7129`; basalt DeepSeek41/Hy4 patterns).
- [ ] Mark lazy Engram table rows read-only; prefetch all Engram rows for a
      chunk before the first gather.
- [ ] Add per-row active masks/compaction for long DeepSeek/MLA prefill
      (llama.cpp pruning `:282-329`, basalt layer-20 cutoff
      `:371-383,706-719`), compatible with existing T-row buffers.
- [ ] Acceptance: long-prompt prefill trace shows skipped row work and no
      whole-table H2D; quality parity on gating prompts.

### 3.5 Cache codecs and expert policy
- [ ] Wire compact MLA/sparse KV codecs (FP8/Q8/INT8 + RoPE, NVFP4 after
      normalized Hadamard) to hy4/deepseek2/gemma4/k2/flint/inkling2.
- [ ] Replace pure LRU/heat with timestamped lookup counters + half-life +
      copy-by-use promotion across MoE families (basalt expert_tier.hpp:114,
      323-325; Inkling decayed lookups/visit^0.75).
- [ ] Acceptance: measured hit rate, H2D bytes/token and tok/s improve on
      over-budget models; no regressions on fit models.

## 4. RDNA2 rules to enforce in every kernel change

- [ ] Wave32; no WMMA/MFMA on gfx1031.
- [ ] Use `v_dot4_i32_i8` / `__builtin_amdgcn_sdot4` and
      `v_dot2_f32_f16` where applicable.
- [ ] LDS <= 64 KiB/workgroup; bound VGPR pressure.
- [ ] No hipBLASLt / fp16-in-fp32-out rocBLAS path on gfx1030; use custom
      tiled GEMM or fp16-in/fp16-out.
- [ ] Avoid per-layer `std::getenv`, vector allocation, blocking route D2H.
- [ ] Use bounded pinned staging buffers; avoid host mapped arena failure
      mode.
- [ ] Measure per-chip (gfx1031) state layout (registers vs LDS).

## 5. Verification gate before closing any item

- [ ] Greedy token IDs identical to baseline (fixed prompt/seed/settings);
      for family-specific changes compare against reference engine output.
- [ ] Three-run medians per config; report prefill/decode tok/s and trace:
      H2D bytes/transfers, syncs, per-kernel ms/GB/s, launches/grid/block.
- [ ] Build exits 0 with `-j 9`; all 11 `ctest` tests pass, including
      `pure_rocm`.
- [ ] Backup zip created before the change batch; n-2 kept.
- [ ] No lossy routing/tail skipping default; top-k authoritative.
- [ ] Family-specific metadata/tokenizer parity verified before trusting
      speed numbers.

## 6. Progress log

- 2026-12-26: Checklist created. DeepSeek4/4.1 deferred to last per user;
  minimal registry/init-dispatch/duplicate-branch wiring fix kept; build green,
  ctest 11/11.
- 2026-12-26: Qwen4 wide-prefill fixes: raised grouped-MoE meta slot to 512 KiB
  (T<=4096 x top-10) and fixed Block32 matmul_decode_kernel double-buffer read
  (`s_x + (g&1)*NT*256`). Qwen4 chunk cap raised 1024 -> 4096; validation pending.

- 2026-12-26: Adaptive/routing store rebuilt to schema 2:
  - New `RoutingStore` (`src/adaptive/routing_store.*`) uses `nlohmann::json` for
    escaping/parsing; removed exponential `model_id` backslash doubling.
  - JSON sidecar is now a compact top-N hot-expert dataset (Qwen4 cold short
    run: 9.5 KB) with fingerprint/arch/perf/generation; no full count matrix or
    path repetition.
  - MDBX is the central bounded store (`meta`, `route_counts`, `route_decode`,
    `hot_experts`, `slot_order`; fixed binary keys/values, 1 MiB initial map,
    8 MiB hard cap; Qwen4 cold run: 1.0 MiB `mdbx.dat`, stable on second run).
  - `GenericRuntime` route profile load/save unified onto the adaptive sidecar;
    `AdaptiveEngine` hot-load/finalize use the same compact store and preserve
    GenericRuntime route counts (no double count).
  - Tests: Windows-path 20x round-trip, Qwen4-shaped 48x320 top-64 JSON/MDBX
    20-cycle size plateau, JSON->MDBX rebuild, fingerprint mismatch rejection;
    build exit 0, ctest 11/11.
- 2026-12-26: Qwen4 prefill experiments recorded in this session:
  - Wide-prefill fixes (512 KiB grouped-MoE meta slot + Block32 matmul
    double-buffer read fix) raised chunk cap to 4096; long prompt 3806 tok
    prefill 116.1 -> 128.8 tok/s at chunk 1024 (same binary),
    135.5 at chunk 2048, 140.9 at chunk 4096 (all ids `32 0`).
  - DOT4 dense i8: 135.5 -> 144.0 tok/s; + FORCE_MOE_I8: -> 174.1 tok/s.
  - Host cache small (`--host-mib 256` vs default 8.6 GB): 174.1 -> 239.2
    tok/s on long prefill (idle gaps 13.2s -> 7.3s; page-cache/pinned-tier
    thrash).
  - Tiled SiLU i8 MoE kernel for IQ2_XS/IQ3_XXS: gate/up device time
    2.56s -> 1.51s; long prefill 245.6 tok/s (no trace) with DOT4+FORCE_MOE_I8+
    host256, same ids; QSA vectorized K/V staging not yet independently A/B'd.
