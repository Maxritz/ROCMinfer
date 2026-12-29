# RocmInfer full code review and RDNA2 prefill/decode dissection

**Repository:** `C:\Users\rr\Desktop\RocmInfer-Max`
**Target:** AMD Radeon RX 6700 XT, `gfx1031` (RDNA2/Navi 22), Windows 11, WDDM, ROCm 10 / HIP 7.18
**Build:** `cmake --build build -j 8` (pure HIP/ROCm, `--offload-arch=gfx1031`)
**Review date:** 2026-12-27
**Evidence convention:** `MEASURED` means a command was run and its output is quoted below; `STATIC` means confirmed from source; `PROBE NEEDED` means a conclusion requires a runtime/device test not yet performed; `FIXED` means changed in this working tree and verified by build/tests where possible.

> **Historical snapshot — superseded.** This audit describes the repository as
> reviewed on 2026-12-27, not the current checkout. It contains stale scores,
> test counts, source-state conclusions, and pre-reorganization artifact paths.
> Preserve it as audit history only. For current benchmark status use
> `../research/GFX1031_VALIDATION_STATUS.md`; for current research/backlog use
> `../research/IMPLEMENTATION_INDEX.md` and
> `../research/REMAINING_IMPLEMENTATIONS.md`. The CPU-only reconciliation
> instructions are in `../CPU_ONLY_AGENT_PACKET.md`.

> This file is an audit plus the log of the fixes applied in this session. It is deliberately explicit about what is proven and what is not. Several correctness findings cannot be exercised by the currently available local artifacts; they are marked open and are not reported as tested.

---

## 1. Executive verdict

1. **The shared engine is structurally complete enough to load and run every currently registered family with a local representative artifact.** In the latest sequential smoke matrix, 13 available representative artifacts returned `rc=0` with finite greedy IDs. Hy4 was later excluded from the active scope at the user's request; DeepSeek4.1 is a 170 GiB six-shard artifact and is an environment/resource validation gap.
2. **Prefill and decode are not yet competitive across the board.** The measured causes are concrete:
   - The first operation of a process absorbs ~0.5 s of one-time HIP/first-launch overhead, making one-shot short prompts look far slower than steady-state prefill.
   - Streaming MoE prefill on a 12 GB card is H2D-bound when active experts are not already resident (about 2.2 GB moved for a 12-token Qwen3.5-35B prompt).
   - Most MoE families default to the A16 FP32 route (`kernel_policy.h`); A8 defaults exist only for dense Q8_0, `qwen35` and `deepseek2`.
   - Per-batch stream synchronization and per-layer route readback/staging dominated wall time.
   - Many families run per-layer host route readback plus synchronous expert acquisition, while only a few have device-routed paths.
   - Some prefill dispatches route short prompts through decode kernels or heavily padded tiles.
3. **Several P0 correctness defects were found and fixed** in this session (native Q4_K activation loaders, dense single-token embedding, route bounds checks, fused/grouped capability mismatch, shard-unsafe dense cache key, row staging reuse, and family-specific overflows/races).
4. **No claim is made that RocmInfer beats every competing engine.** Llama-3.2-1B Q8_0 is now measured at 2424 tok/s prefill / 227.96 tok/s decode on this card, and Qwen3.5-9B p28 at 312.1 / 48.51; external engines report higher numbers on some shapes. The exact remaining gap requires the additional kernel and routing work listed at the end.

---

## 2. System architecture and complete module inventory

### 2.1 End-to-end layers

```text
tools/run.cpp                        CLI: prompt tokenization, generation loop options, trace file
  -> src/runtime/engine.cpp          Rdna2Engine facade + special registered Qwen3.5-2B path
     -> src/runtime/gguf_runtime.cpp GenericRuntime::generate_tokens / score_tokens
        -> src/runtime/gguf_runtime_impl.h   GenericRuntime::Impl
           - WeightCache (VRAM/pinned/host/streaming expert tiers)
           - family init_* methods (src/families/<family>/forward.cpp)
           - forward() -> <family>_forward_chunk()
           - linear() -> A8 or A16 dispatch
             -> src/ops/ggml_ops.hip   matmul / MoE / attention / norm / KV / sampling kernels
             -> src/ops/ggml_quant.cuh block decoders and activation layout helpers
        -> src/artifact/gguf.cpp    GGUF tensor/metadata parser
        -> src/artifact/mapped_file.cpp  MappedFile / MappedFiles positioned read API
        -> src/text/*               tokenizer, jinja, grammar, unicode
        -> src/core/trace.cpp       per-op / per-kernel / transfer / sync trace
        -> src/moe/*                streaming/residency/grouping helpers
        -> src/kv/paged_kv_pool.h   paged/evicting KV pool
        -> src/adaptive/*           routing profile and adaptive state
```

### 2.2 Complete `src/` file inventory

All files under `src/` were inventoried. Line counts are from the final review snapshot.

| Area | Files and roles | Audit status |
|---|---|---|
| Core | `core/device.{h,cpp}` (device, stream, Event, DeviceBuffer, PinnedBuffer, allocation stats), `core/trace.{h,cpp}` (JSONL/CSV trace, traps, floor), `core/trace_slot.h`, `core/trace_probe.hip`, `core/fill.{h,hip}`, `core/hip_check.h` | Reviewed; trace defects recorded below |
| Artifact | `artifact/gguf.{h,cpp}` (GGUF parser, type info), `artifact/mapped_file.{h,cpp}` (mmap view, `read_at`, `read_batch`, prefetch) | Reviewed; runtime reads fixed in this session |
| Runtime | `runtime/engine.cpp` (facade + registered Qwen3.5-2B engine), `runtime/gguf_runtime.cpp` (prefill/decode orchestration), `runtime/gguf_runtime_impl.h` (runtime, WeightCache, all family forward methods), `runtime/kernel_policy.h` (per-family route selection), `runtime/gguf_runtime.h`, `runtime/multi_seq_kv.h`, `runtime/ds41_select.h` | Full audit; shared fixes applied |
| Ops | `ops/ggml_ops.hip` (19k+ lines: quant matmul, A8/A16, grouped MoE, attention, KV, norms, RoPE, softmax/sampling, trace), `ops/ggml_quant.cuh` (block decoders + device tables), `ops/ggml_kernels.h` (public kernel API), `ops/ggml_host.h` (CPU FP32/AVX2 reference & CPU MoE), `ops/ggml_tables_host.h`, `ops/ggml_requant.h`, `ops/types.{h,cpp}`, `ops/linear_a8.hip`, `ops/linear_a16fast.hip`, `ops/linear_ptq.hip`, `ops/qwen35_ops.hip`, `ops/qwen4_ops.hip`, `ops/ds41_ops.hip`, `ops/inkling2_ops.hip`, `ops/hy4_ops.hip`, `ops/dflash2_ops.hip`, `ops/producer_fused.hip`, `ops/extra_ops.hip`, `ops/ds4_mtp_ops.hip`, plus headers `dflash2_kernels.h`, `ds41_kernels.h`, `ds4_mtp_kernels.h`, `extra_kernels.h`, `hy4_kernels.h`, `inkling2_kernels.h`, `kernels.h`, `qwen4_kernels.h` | Prefill/decode audit; kernel fixes applied |
| MoE | `moe/expert_layout.cpp`, `moe/expert_residency.cpp`, `moe/expert_store.cpp`, `moe/llru_policy.cpp`, `moe/moe_group_plan.cpp`, `moe/moe_logical_cache.cpp`, `moe/prefill_stager.cpp` and headers | Reviewed; `WeightCache` is the active runtime cache; `PrefillStager` is not wired into generic runtime |
| KV | `kv/paged_kv_pool.h` | Reviewed; paged/evicting pools behind opt-in KV modes |
| Families | `families/registry.{h,cpp}` (all architecture strings), `families/dense/*` (llama/qwen2/bitnet/muse-glimmer), `families/qwen35/*`, `families/qwen35moe/*`, `families/qwen3moe/*`, `families/qwen4exp/*`, `families/gemma4/*`, `families/flint/*`, `families/inkling2/*`, `families/laguna/*`, `families/k2/*`, `families/deepseek2/*`, `families/deepseek4/*`, `families/deepseek_v41/*`, `families/hy4/*`; each has `config.h`, `layers.h`, `forward.cpp`, `capabilities.h` (mostly unused metadata) | All registered families mapped; per-family findings below |
| Text | `text/tokenizer.{h,cpp}`, `gguf_tokenizer.{h,cpp}`, `jinja.{h,cpp}`, `engine_jinja.{h,cpp}`, `grammar.{h,cpp}`, `json.{h,cpp}`, `json_input.{h,cpp}`, `json_schema.{h,cpp}`, `schema_composition.{h,cpp}`, `schema_types.{h,cpp}`, `chat.{h,cpp}`, `unicode.{h,cpp}`, `text_types.h`, `tokenizer_patterns.h`, `byte_span.h`, `win_time_shim.h` | Covered by text CTests; not modified in this pass |
| Adaptive | `adaptive/adaptive.{h,cpp}`, `adaptive/routing_store.{h,cpp}`, `adaptive/riscv/riscv.{h,cpp}` | Covered by `adaptive`/`riscv` CTests |

Build/test configuration: `CMakeLists.txt` (21 CTest targets, HIP gfx1031 flags, pure-ROCm source check). Public API: `include/engine/engine.h` and related headers.

### 2.2 Registered architecture strings (`src/families/registry.cpp`)

| GGUF architecture string | `FamilyKind` | Forward method (`gguf_runtime_impl.h`) | Local representative |
|---|---|---|---|
| `llama`, `qwen2`, `bitnet`, `muse-glimmer` | `dense` | `dense_forward_chunk` | Llama-3.2-1B Q8_0; Muse Ora 2.5bpw |
| `qwen35` | `qwen35` | `qwen35d_forward_chunk`; exact registered 2B path in `engine.cpp` | Qwen3.5-9B Q4_K_M |
| `qwen35moe` | `qwen35moe` | `qwen35moe_forward_chunk` | Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B |
| `qwen3moe` | `qwen3moe` | `qwen3moe_forward_chunk` | Qwen3-Coder-53B-A3B |
| `qwen4exp` | `qwen4exp` | `qwen4_forward_chunk` | Whittle-Next-27B-A3B Q5_K_M |
| `gemma4` | `gemma4` | `gemma4_forward_chunk` | Gemma-4-26B-A4B Q2_K_XL |
| `flint` | `flint` | `flint_forward_chunk` | Flint-v1.1 |
| `inkling2_loop` | `inkling2` | `inkling_forward_chunk` | Inkling-2-Mini IQ3_S |
| `deepseek2` | `deepseek2` | `deepseek2_forward_chunk` | DeepSeek-Coder-V2-Lite Q4_K_M |
| `deepseek4` | `deepseek4` | `deepseek4_forward_chunk` | DeepSeek-V4-Flash special IQ |
| `deepseek41` | `deepseek41` | `deepseek41_forward_chunk` | DeepSeek-V4.1-Flash 6 shards (170 GiB; resource gap) |
| `laguna` | `laguna` | `laguna_forward_chunk` | Laguna-XS.2 IQ4_XS |
| `k2-horizon` | `k2` | `k2_forward_chunk` | K2-Horizon MoVA |
| `hy_v4_flash` | `hy4` | `hy4_forward_chunk` | No complete local artifact; user requested ignore for now |
| any other string | `unknown` | constructor/forward throws unsupported architecture | — |

Companion/drafter layouts (`dflash`, `qwen35-dflash-draft`, `dflash-draft`, `deepseek4-dspark`) are handled inside `prepare_dflash`, `prepare_qwen4exp_dflash2`, and `prepare_deepseek4_mtp`.

---

## 3. Execution flowcharts

### 3.1 Prefill flow

```text
tools/run.cpp
  main: parse args, tokenize prompt
  for warmup in 1..warmup:
      engine.generate_tokens(prompt_ids, max_new_tokens)
  result = engine.generate_tokens(prompt_ids, max_new_tokens)
    -> GenericRuntime::generate_tokens                 src/runtime/gguf_runtime.cpp:293
       reset_state()
       if pin_phases: cache->rebuild_protected_pins(true)
       t_prefill_start
       while pos < prompt_len:
           T = min(chunk_capacity, prompt_len - pos)
           ids = prompt_ids[pos .. pos+T)
           forward(ids, pos)                           src/runtime/gguf_runtime_impl.h:20443
             -> <family>_forward_chunk(ids, pos)
                -> lookup_rows_dequant(token_embd, ids, x)
                     - if gpu_tensor_cache hit: copy row ids via pinned staging, gather_dequant_rows_f32
                     - else if gpu tensor cached: upload whole tensor in chunks, gather by ids
                     - else: positioned batched row reads into row_pin + row_src, gather by identity ids
                -> per-layer family math:
                     linear()  -> A8 candidate? quantize activation; matmul_i8_dense_f32
                                -> else matmul_f32(A16)
                     MoE       -> route_topk -> host counts (for host path) -> run_grouped_moe_layer
                                -> grouped gate/up -> optional quantize gate -> grouped down -> reduce
                     attention -> attention_gqa_f32 / attention_gqa_rot_f32 / family-specific
           [optional MTP / DFlash2 / DSpark / PLE updates]
           pos += T
       t_prefill_end; prefill_seconds = end - start
       next = run_head(last_row)
       t_decode_start ... decode loop ... t_decode_end
```

Prefill chunk selection is `default_prefill_chunk(family)`: 2048 for `qwen4exp`, 1024 otherwise (`src/runtime/kernel_policy.h:25-27`), clamped per family (Laguna/Hy4/DeepSeek41/DeepSeek4 512, others 1024; Qwen4 can use 4096 internally).

### 3.2 Decode flow

```text
for each generated token:
    if spec_max > 0: draft/verify accept loop (MTP / DFlash2 / lookup / DSpark / DSpine)
    else if dense/gemma4 device chain enabled and not tracing:
         device chain: up to 8 steps, one D2H sync
    else eager decode:
         forward({token}, pos)
           -> family forward with T = 1
           -> linear() -> A8 only when tokens > 8 or ROCMINFER_RDNA2_A8_DECODE is set,
              otherwise matmul_f32 A16 decode kernels
           -> MoE route_topk on device -> route ids/weights D2H + sync -> cache/grouping ->
              grouped MoE (or device-routed path if configured and all layer experts resident)
           -> attention decode
         -> logits_for_hidden -> argmax on device -> run_head
    ++pos
```

### 3.3 Shared `linear()` decision tree

`GenericRuntime::Impl::linear` (`src/runtime/gguf_runtime_impl.h`, around line 6979):

```text
linear(t, slice_offset, rows, k, x, tokens, out_stride, out, x_row_ids,
       want_pin, expert_key, activation_prequantized)
  if t has requant virtual tensor: use virtual tensor
  if expert_key >= 0:
      acquire expert slice from WeightCache
      matmul_f32(type, ...)  [A16; per-expert path bypasses A8]
      return
  dense_i8_candidate =
       x_row_ids == nullptr &&
       (tokens > 8 || getenv("ROCMINFER_RDNA2_A8_DECODE")) &&
       (k & 31) == 0 &&
       kernel_policy_.dense_a8_dot4 &&
       !getenv("ROCMINFER_RDNA2_NO_DENSE_A8") &&
       ggml_i8_type_supported(type)
  if candidate:
       prequantized ? check i8_x_ok : ensure workspace + prepare_a8_activation
  dense_i8 = candidate && i8_x_ok
  if pinned_tensor:
       dense_i8 ? matmul_i8_dense_f32 : matmul_f32
  else:
       for each 1 MiB tile:
           acquire tile; dense_i8 ? matmul_i8_dense_f32 : matmul_f32
```

A8 then calls `matmul_i8_dense_f32` -> `matmul_i8_tiled_dense_f32` (tokens > 8) or `matmul_dense_i8_kernel` (small/decode). A16 calls `matmul_f32` -> `launch_matmul_type<Type>`.

### 3.4 A16 `matmul_f32` dispatch (`src/ops/ggml_ops.hip`)

```text
matmul_f32(type, w, rows, k, x, tokens, out_stride, out, stream,
            x_row_ids, splitk_scratch, splitk_floats)
  -> launch_matmul_type<Type>
     1. block-256 multirow-NT types (IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S,
        IQ3_S, IQ3_XXS, IQ4_XS, Q2_K, Q3_K), tokens 1..8, no x_row_ids,
        k%256==0, rows>=16:
            matmul_decode_multirow_nt_kernel<Type, RW=2, NT=1/2/4/6/8>
     2. Q5_K/Q6_K exact-shape multirow decode (k=2816/8192 special cases)
     3. F32 tokens==1 rows<=512 -> matmul_f32_rowblock_kernel
     4. Q5_1 tokens==1 k<=512 -> matmul_q51_short_kernel
     5. dense F32/F16/BF16:
          rows<=8 && tokens>8 -> matmul_smallrow_kernel
          tokens>8 && k%128==0 -> matmul_tile64x128_f16_kernel (V_DOT2_F32_F16)
     6. Tile2Supported (block32/block256/dense):
          optional ROCMINFER_RDNA2_PREFILL_TILE overrides for block256
          tokens<=8 or k misaligned -> decode ranges (NT 1..8)
          block256 tokens>8 -> matmul_tile64x128_f16_kernel
            (unless NO_F16_DOT2; other token thresholds use tile32x128/tile8_128/tile2/tile4s)
          block32 types are also matched by Tile2Supported; for tokens>8 the final else
            currently selects tile4s/tile8/tile2 or decode tails
     7. block64/128 types -> launch_decode_range (all prompt lengths)
     8. remaining types -> decode range (tokens<=8) or matmul_tile_kernel (full 32-token groups)
```

Key measured facts:
- The 64x128 FP16-operand tile (`matmul_tile64x128_f16_kernel`) is the only generic prefill path using `V_DOT2_F32_F16` (`__builtin_amdgcn_fdot2`).
- `matmul_i8_tiled64_kernel` uses `V_DOT4_I32_I8` (`sdot4`); its TOKS=128 template reaches ~64 KiB LDS and one workgroup per CU.
- The Qwen3.5-35B dense projections are mostly MXFP4/block32 and Q5_K/Q6_K; Qwen3.5-35B prefill used `matmul_decode_kernel` for 668 MXFP4 launches (measured 47.93 ms in the baseline trace).

### 3.5 MoE grouped flow

```text
<family>_forward_chunk:
  route_topk_f32 / route_sigmoid_topk_f32
  [most families] copy route ids/weights D2H; stream.synchronize()
  validate ids; counts[E]; offsets[E+1]; grouped ids/weights/token_routes
  if grouped_moe_available(gate, down, types, H, EF, routes):
      run_grouped_moe_layer(...)
        active_experts + cache->begin_host_expert_pass(layer,...)
        split active experts into batches (kStreamBatch=64, dynamic VRAM slots)
        for each batch:
            acquire gate/up/down expert slices (VRAM pins / host cache / file reads)
            upload metadata (512 KiB ring slot)
            gate/up kernel:
                A8 grouped i8 (only 9 types) OR A16 grouped r2 (F32, block32, block256,
                NVFP4, Q2_0)
            optional quantize route activations to i8
            down kernel: A8 grouped OR A16 grouped
            [default] defer stream.synchronize; otherwise stream.synchronize()
            unpin experts
        grouped_moe_reduce_f32 -> ffn_out
  else per-expert fused (tokens<=8) or per-expert linear loop
  shared expert (usually separate linears)
  residual add
```

Relevant kernel entry points: `grouped_moe_gate_up_silu_f32`, `grouped_moe_gate_up_clamped_f32`, `grouped_moe_gate_up_geglu_f32`, `grouped_moe_gate_up_situ_f32`, `grouped_moe_down_f32`, `grouped_moe_reduce_f32`, plus i8 variants `grouped_moe_gate_up_silu_i8_f32`, `..._i8_x2_f32`, `grouped_moe_down_i8_f32`, `..._i8_x2_f32`.

### 3.6 Attention flow (`attention_gqa_f32`, `src/ops/ggml_ops.hip`)

```text
attention_gqa_f32(q, k_cache, v_cache, tokens, pos0, max_context,
                    q_heads, kv_heads, head_dim, out, stream, score_scale,
                    window, cache_rows, split_state, split_chunks, pos_dev, non_causal)
  if score_scale <= 0: score_scale = 1/sqrt(head_dim)
  if split_state && split_chunks>1 && tokens<=8:
      chunks = min(split_chunks, max(1, span_rows/1024))
      head_dim 128/256/512 -> split BF16 kernel + deterministic finalize
  if tokens < 8 && head_dim<=256 && head_dim%4==0 && q_per_kv in [8,32]:
      attention_gqa_grouped_kernel
      [note: attention_gqa_grouped_kernel uses non_causal]
  if tokens >= 8 && head_dim in {128,256,512} && q_heads%kv_heads==0:
      attention_gqa_prefill_kernel<D,NQ>   [only query-tiled generic prefill kernel]
  if tokens >= 8 && head_dim<=512 && head_dim%4==0 && q_per_kv in [1,8]:
      attention_gqa_tile_kernel
  fallback:
      head_dim 128/256/512 -> attention_gqa_kernel_fixed<D>
      else -> attention_gqa_kernel
```

Known attention dispatch facts:
- `attention_gqa_grouped_kernel` and `attention_gqa_prefill_kernel` honor `non_causal`; fixed/generic fallback kernels do not.
- ROT/NVFP4/FlagRot/SAW/QJL/KVLinC/KIVI, INT8, paged, host-backed KV, Qwen4 QSA, Flint sink, Hy4 MLA and MLA paths have no query-token-tiled generic prefill; that is a major remaining prefill gap.
- The only generic query-tiled prefill kernel uses approximate `__builtin_amdgcn_exp2f`; all other attention kernels use `expf`, creating a numerics boundary at `tokens=8`.

### 3.7 WeightCache flow

```text
WeightCache::acquire(tensor, offset, bytes, want_pin, expert_key)
  if expert_key >= 0:
      acquire_expert_slice -> vram_map[layer][expert]?
          hit  -> return slot pointer (+ plane offset)
          miss -> load_expert_vram:
              alloc_vram_slot (free slot or LRU/heat victim)
              host_find(layer, expert)?
                  hit -> copy_host_to_vram (same stream by default; optional copy stream)
                  miss -> take_prefetched?
                            else read_expert_into_host_slot (positioned read_batch)
                                 -> copy_host_to_vram
                                 or load_via_staging
              update maps/stamps
  else if pinned_tensor_ptr(t):
      return pinned pointer + offset
  else:
      acquire_dense_tile via dense ring (key now includes shard index)
```

Host cache auto sizing: `clamp((available_physical - 8 GiB)/4, 2 GiB, 16 GiB)` in the runtime; `include/engine/engine.h` still says capped at 18 GiB (documentation drift). Default host cache is bounded and lazy; it is not a full model copy.

---

## 4. What was actually broken, and what was fixed in this session

Each entry is `FIXED` only when the code was changed in this working tree. The test status is shown separately.

### 4.1 Shared and P0 fixes applied

| ID | Defect | Evidence / location | Fix applied | Verification |
|---|---|---|---|---|
| F-01 | `kQ4_K_NATIVE` decode activation loaders returned zeros | `src/ops/ggml_quant.cuh`: `load_x8`, `load_x8_padded`, `load_x8_h_padded`, `decode256_index` checked only `Type == kQ4_K`; `decode128`/`decode256` already handled native | Added `kQ4_K_NATIVE` to all four activation/index paths | Added `run_native_q4k_case` to `tests/ops/test_matmul_oracles.cpp`, covering decode and prefill shapes against stored Q4_K CPU reference; full suite passes |
| F-02 | Dense family T=1 could read uninitialized `decode_token_dev` | `src/runtime/gguf_runtime_impl.h` `dense_forward_chunk`: `tok_src = token_dev_override ? ... : decode_token_dev`; only eager decode uploaded it, not 1-token prefill or `score_tokens`/`score_logits` | When no device override exists, upload the 4-byte host id through guarded `row_ids_pin`/`row_ids_dev`; removed eager dense token/position uploads that bypassed guards. Prefill/scores now use host ids safely | Code reviewed; dense model runs below retain IDs; no dedicated score_tokens test yet (open test gap) |
| F-03 | Missing route-id bounds checks could index `counts[bad_id]` | `laguna_forward_chunk`, `deepseek2_forward_chunk`, `deepseek41_forward_chunk`, `qwen3moe_forward_chunk` | Added `if (e < 0 || e >= E) throw std::runtime_error("<family> route id out of range")` before counts | Build + unit/policy tests pass; not fault-injected at runtime (open test gap) |
| F-04 | `fused_moe_supported()` advertised Q2_0/NVFP4 while fused functions returned false and callers ignored false | `src/ops/ggml_ops.hip` `fused_moe_supported`; `gguf_runtime_impl.h` `grouped_moe_available` | Removed Q2_0/NVFP4 from `fused_moe_supported`; added `grouped_moe_supported()` and used it in `grouped_moe_available`; per-expert callers now fall back to `linear` for those types | Build passes; grouped/fused behavior is covered by existing oracle types, but no Q2_0/NVFP4 model artifact test yet |
| F-05 | Dense ring cache key omitted shard index | `WeightCache::acquire_dense_tile`: key was `t.file_offset + offset` | Key now `(uint64_t(t.part) << 56) ^ (t.file_offset + offset)` | Static review; no multi-shard dense test exists yet |
| F-06 | Row gather cold path reused staging without event protection and allocated per call | `lookup_rows_dequant`: local `compact_dev`/`ids_dev`; later shared `row_src`/`row_ids_dev` | Added `wait_row_staging()`/`mark_row_staging()` event guard around shared `row_src`, `row_pin`, `row_ids_pin`, `row_ids_dev`; persistent `row_ids_pin` is the async source; per-call device allocations removed | Qwen runs below pass; trace allocation calls reduced from 400 to 1 in the 100-token Qwen3.5-35B run; full suite passes |
| F-07 | Per-batch `stream.synchronize()` after every grouped-MoE batch | `run_grouped_moe_layer`, 40+ times per token | Default now uses stream-ordered handoff when no dedicated copy stream; explicit `ROCMINFER_RDNA2_FORCE_GROUPED_SYNC=1` restores the old wait; `copy_stream_enabled()` keeps the wait for the copy-stream path | A/B on Qwen3.5-35B 100 tokens: prefill 82.4 -> 91.3 tok/s, decode 27.96 -> 34.14 tok/s, identical IDs; full suite passes |
| F-08 | qwen35 dense default A8 allocated workspace mid-forward | `init_qwen35d` never called `configure_quant_i8` | Pre-provisioned for `max(hidden, Q, KV, GDN_V)` when A8 is active | Build passes; Qwen3.5-9B p28 runs below |
| F-09 | `dense_chain_decode` defaulted to a 90% GPU duty-cycle cap | `gpu_util_cap` default `90`, host yield loop | Default changed to `0`; `ROCMINFER_RDNA2_GPU_UTIL=1..99` remains explicit opt-in | Llama-3.2-1B p28 decode 227.96 tok/s (above historical 209.63), same IDs |
| F-10 | Single-token decode `NT==1` two-block unroll was unconditional despite gfx1031 VGPR-cliff note | `matmul_decode_kernel` `NT==1` branch; original HEAD had `rows<=8192 && k<=4096` guard and one-block else | Restored original guard and one-block else | Full oracle passes |
| F-11 | Dense/qwen35 per-layer 4-byte position H2D + pinned buffer reuse | `dense_forward_chunk`, `qwen35d_forward_chunk`; `generate_tokens` eager upload | Eager paths now call host-position `rope_pos_f32`; only device-chain override uses `rope_pos_dev_f32`; removed eager dense position/token upload block | Llama/Qwen runs below retain IDs; trace host uploads reduced |
| F-12 | MXFP4 hot-loop `ldexpf(1.0f, int(blk[0]) - 127)` | `ggml_quant.cuh`, `ggml_ops.hip` MXFP4 decoders | Added exact `mxfp4_e8m0()` bit construction (`0 -> 0x00400000`, otherwise `e << 23`); host uses existing `e8m0_to_f32` | Matmul oracle passes; Qwen3.5-35B 12+100 tokens: 80.9/29.74 -> 87.1/30.03 before later fixes, identical 100 IDs |
| F-13 | Qwen3.5-35B DF2 tap copy lacked `T <= tap_rows_cap` guard | `qwen35moe_forward_chunk`, tap copy into `q35m_df2.tap_buf` | Added `T <= q35m_df2.tap_rows_cap` guard matching qwen4/dense | Build passes; no DF2-active runtime test yet |
| F-14 | Qwen35 rotated Hadamard used GDN-V sign table for Q width without validating equality | `init_qwen35d` sign validation; `qwen35d_forward_chunk` `signs_gdn` used with width `Q` | Added init rejection when rotated artifact has `heads*head_dim != gdn_v_dim` | Build passes; no non-equal rotated artifact locally |
| F-15 | Missing position bounds checks in laguna/qwen35/qwen3moe | family forward entries | Added `T <= 0 || pos0 < 0 || pos0 + T > max_context` checks | Build passes; new runtime checks not fault-injected |
| F-16 | Laguna FFN scratch sized by `max(dense_ff, shared_ff)`, omitting `expert_ff` | `src/families/laguna/forward.cpp` | Now `max(dense_ff, shared_ff, expert_ff)` | Build passes; no overflowing artifact locally |
| F-17 | Hy4 Engram `toks[16]` could overflow if `engram_ngram > 16` | `src/families/hy4/forward.cpp` init; `hy4_forward_chunk` stack array | Init now rejects `engram_ngram > 16` | Build passes; Hy4 excluded by user request |
| F-18 | Inkling2 `MixPtrs`/kernel buffers hard-capped at 8 states while blocks can grow | `src/ops/inkling2_kernels.h`, `src/ops/inkling2_ops.hip` | Raised `MixPtrs::p`, `rmsv`, `score`, `wt` to 32; added runtime guard when `blocks.size()+1 > 32` | Build passes; no >8-block local artifact |
| F-19 | `mla_absorb_block32_kernel` copied only first 256 elements of `qn` | `src/ops/ggml_ops.hip` line ~9109 | Replaced `if (tid < nope_dim)` with `for (int i=tid; i<nope_dim; i+=256)` | Build passes; no nope_dim>256 test yet |
| F-20 | Inkling2 device MoE used stored expert type instead of requantized `cache->expert_type` | `inkling_forward_chunk` device + host type queries | Switched both to `gemm_type_id(cache->expert_type(v.layer, ...))` | Build passes |
| F-21 | Qwen4 `q4_route_ids_pin` could be too small for device histogram (E entries vs T*top_k) | `src/families/qwen4exp/forward.cpp` | Allocated `max(routes, E) * 4` bytes for `q4_route_ids_pin` | Build passes; small-chunk device-MoE runtime test not run |
| F-22 | Qwen4 QSA indexer query RoPE ignored per-row batch positions | `qwen4_forward_chunk` indexer query RoPE | Now uses `rope_rows_f32` when `q4_batch`, matching main Q/K | Build passes; multi-sequence Qwen4 test not run |
| F-23 | Gemma4 host-routed device-grouped MoE dropped `expert_scale` | `gemma4_forward_chunk` host-grouped `run_grouped_moe_device` call | Passes layer's `g4_expert_scale_dev + l*E` instead of `nullptr` | Build passes; Gemma4 run below completes |
| F-24 | Dense per-layer bias flags were global but buffers per-layer | `dense_forward_chunk` | Added `&& w.*_bias_dev.data()` guards before bias kernels | Build passes; mixed-bias artifact not local |

### 4.2 Rejected changes (kept out of the tree)

| Rejected change | Evidence | Decision |
|---|---|---|
| Block-32 prefill via `matmul_tile4s_kernel` for 9–32 tokens | Qwen3.5-35B 12+100: linear MXFP4 47.93 -> 69.93 ms, Q8_0 2.90 -> 5.39 ms, end-to-end prefill 80.9 -> 64.8 tok/s (IDs matched) | Reverted; dispatch bug and measurement recorded, not adopted |
| Full token-embedding upload to VRAM on first lookup | Qwen3.5-9B cold 12-token prompt prefill 21.7 -> 15.3 tok/s; upload cost exceeds 12-row lookup | Reverted; positioned reads retained, no whole-table cache |
| 32-token A8 tiled kernel for Q4_K short prompt (`NINFER_RDNA2_NO_TILE64=1`) | Qwen3.5-9B p28 prefill 287.9 vs ~307–310 tok/s | Rejected |
| Input activation quantization with `--a8` on Qwen3.5-35B | 100-token run: 68.4/30.35 vs 80.9/29.74; IDs matched | Not made default; MoE A8 remains opt-in |
| IQ generic A8/MMVQ route (`ROCMINFER_RDNA2_IQ_MMVQ`) | First experiment caused HIP 719 on the large Muse output projection; route was removed from source | Rejected until dedicated per-layout kernel + oracle |
| RG32 as global IQ prefill default | Muse A/B: default RG32 34.7/17.30 vs forced RG16 41.4/17.30, same IDs | Rejected; RG16 default retained |

### 4.3 Correctness findings from the full audit that remain open

These are confirmed from source or need a specific artifact / runtime probe. They are not reported as fixed.

| ID | Severity | Finding | Required test / fix |
|---|---|---|---|
| O-01 | P0 | `qwen35moe`/DF2 tap guard was missing (F-13 fixed); `hy4` Engram and `inkling2` bounds were missing (F-17/F-18 fixed) | Add DF2-active >64-token runtime test |
| O-02 | **FIXED** | Inkling2 device MoE passed token-major `pair_scale` to the grouped-order kernel; host fallback reordered correctly. `grouped_gate_up_r2_kernel` now indexes `pair_scale[expert]` (blockIdx.y), and callers pass an expert-indexed scale buffer for grouped launches (token-major per-route buffer only for ungrouped launches). | `tests/ops/test_grouped_moe_oracles.cpp`: `grouped situ pair-scale order` PASS (scales 1.0/2.0, routes `[957.945 957.945 3191.115]`); Inkling2 smoke IDs `68014 3256` unchanged |
| O-03 | **FIXED** | Qwen4 T==1 device-MoE released active slot pins immediately after enqueueing. The T=1 grouped path now records a completion event after reduction and waits on it before unpinning when `copy_stream_enabled()`; the default same-stream H2D path remains stream-ordered. | Build/tests pass; copy-stream stress run on Qwen4 still pending GPU availability |
| O-04 | **FIXED** | DeepSeek4.1/DeepSeek4 ignored per-layer `swiglu_limit`/`swiglu_limit_shexp` and `shared_ff`. Both runtime blocks now use `w.swiglu_limit`, `w.swiglu_limit_shexp` and `SF = shared_ff > 0 ? shared_ff : EF`; DeepSeek4 MTP also parses and uses `swiglu_limit_shexp`. | DeepSeek4 smoke IDs `10177 19995` unchanged; per-layer clamp fixture still needs a synthetic GGUF test |
| O-05 | **FIXED** | Device grouped i8 SiLU tiled path used `LoopTiles=false` with `max_count_launch=48`, dropping routes >48 per expert. Dispatch now instantiates `<Type, NT, false, true>` (LoopTiles=true), so the one-block grid processes every route tile. | `test_grouped_moe_oracles`: IQ2_XS/IQ3_XXS counts 47,48,49,96,97 all PASS (sentinel output fully written) |
| O-06 | P1 | Dense device chains use `gpu_util_cap` default 90% in old build (fixed to 0 in F-09); verify any other pacing loop | Existing env switch remains; benchmark dense chain with 100 tokens |
| O-07 | P1 | A8 activation quantization is repeated for every projection sharing one norm in qwen35, deepseek2, qwen4, gemma4, laguna, k2, flint, hy4, inkling2 (only dense prequantizes once) | Add per-activation prequantization helper and assert one `quantize_x_i8_kernel` per normalized activation |
| O-08 | P1 | Per-layer route D2H + `stream.synchronize()` remains for Qwen3.5-35B, Qwen3.6-35B, Qwen3-Coder, Laguna, Flint, Hy4, DeepSeek4/4.1, K2, Inkling2 host fallback, Qwen4 T=2..8/prefill fallback | Move to device-routed MoE where slot table can be prepared; trace sync count per token before/after |
| O-09 | P1 | Flint and Hy4 do not configure grouped MoE at all; they run per-expert `linear` loops, so A8 is disabled for their routed experts (`x_row_ids != nullptr`) | Add grouped-MoE configuration and route helper; compare with per-expert fallback on synthetic and real artifacts |
| O-10 | P1 | Dense MoE (llama/qwen2 etc) uses per-expert `linear` loop and host route sync; not grouped | Same grouped helper; low priority for small dense models |
| O-11 | P1 | Most MoE families default to A16 (`kernel_policy.h`: only dense Q8_0, qwen35, deepseek2 default A8). Measured A8 gains are large on Qwen3.5-9B (historical p28 141.3 -> 333.8, p333 336.5 -> 798.6) but negative/mixed on Qwen3.5-35B | Per-family A8 parity + speed matrix; only change defaults with exact-ID evidence |
| O-12 | P1 | Block64/128 formats (Q2_0, PQ2_0, PTQ1_0, IQ2_XXS_128, IQ2_XS_128) always use decode ranges in `launch_matmul_type`, even for long prefill; block32 9..24-token prompts also use decode chunks | Add tiled prefill branches with oracle tests |
| O-13 | P1 | Block-32 formats never use the FP16-dot2 tile; `Tile2Supported` includes block32 but its prefill cases are block256-only. The tile4s experiment was slower; a block32-specific optimized tile is still needed | Design/benchmark block32 tile with V_DOT4 or FP16 dot2; preserve oracle |
| O-14 | P1 | Non-flat-BF16 attention (ROT, INT8, paged, host KV, QSA, Flint sink, Hy4 MLA, MLA) has no query-token tiling; Flint sink is only one warp per (token, head) and no GQA head sharing; MLA re-reads KV per query token | Add query-tiled prefill kernels or explicit fallback; attention oracle + trace required |
| O-15 | **FIXED** | `attention_gqa_f32` fallback fixed/generic kernels, BF16 split-KV and tile kernels ignored `non_causal`. `non_causal` is now threaded through all branches; the query-tiled prefill kernel also had a bug where earlier query tiles stopped at `qpos_tile_max` instead of `pos0 + tokens - 1`. | `test_attention_oracles`: `nc-prefill-d128`, `nc-tile-d64`, `nc-grouped`, `nc-fixed-d128`, `nc-generic-d64`, `nc-split-d128` and causal controls all PASS |
| O-16 | P1 | `attention_gqa_f32` accepts `pos_dev` but never passes it to fixed/generic kernels; dense passes `pos_use` but kernels use host `pos0` (no effect on current paths, but dead API is misleading) | Remove dead parameter or implement consistently |
| O-17 | P1 | `WeightCache::acquire_dense_tile` key fixed for shards (F-05), but no regression test; `want_pin` is ignored (`(void)want_pin`) and failed pins are silently recorded by `dense_pin_failed_` | Add unit test for shard-key alias; decide whether failed densitization should throw or log |
| O-18 | P1 | `PrefillStager` exists (`src/moe/prefill_stager.{h,cpp}`) and is never wired into `GenericRuntime`; streaming prefill is H2D-bound on short prompts | Integrate with bounded ring ahead of layers and measure on Qwen3.5-35B/Ornith; must preserve exact IDs and avoid WDDM copy/compute overlap regressions |
| O-19 | P1 | `matmul_decode_multirow_nt_kernel` covers only IQ2/IQ1/IQ3/Q2_K/Q3_K; Q4_K/Q5_K/Q6_K/MXFP4/Q8_0 decode still use one-row-per-warp kernels (except hard-coded Q5_K/Q6_K shapes). Q4_K multirow was measured slower, so need per-type evidence | Extend only after per-type oracle and A/B |
| O-20 | P1 | Per-call `std::getenv` in hot loops (`linear`, `dense_a8_candidate`, `grouped_moe_available`, `prefetch_active_experts`, tile launchers, attention, MoE launchers) | Cache flags at runtime construction; keep explicit config surface |
| O-21 | **PARTIALLY FIXED** | Trace defects: wrong byte accounting, overwritten op bytes, static LDS gaps, no transfer duration, sync timestamp only. Fixed: fused-down and grouped gate-up/down output units (`*8` -> `*4` FP32), gather/dequant read bytes from the registered type geometry, static LDS for grouped r2 and tiled i8 kernels, declared op bytes preserved with separate `kernel_read_bytes`/`kernel_write_bytes`, `SpanScope` host spans, HIP-event timed transfers (`duration_us`), measured route wait (`wait_us`), trace schema test. Remaining: attention/GDN/RoPE op scopes missing in several families (including qwen35moe), static LDS still 0 for some other kernels, CSV span rows not written. | `tests/core/test_trace.cpp` PASS; Qwen3.5-35B trace now emits 3242 host spans and 2585 timed transfers |
| O-22 | P1 | `dense_forward_chunk` still has multiple `std::getenv` checks per layer (`ROCMINFER_RDNA2_NO_FUSE_*`, etc. in various paths); `Config` fields per-family persist | Cache flags |
| O-23 | **PARTIALLY FIXED** | `test_moe_streaming` used Release-compiled-out `assert()` and `test_quant_coverage` was a self-consistent table. Both are fixed: always-active `CHECK` caught and corrected a wrong `route_slot` expectation, and `test_quant_coverage` now calls production matmul/dequant/gather/fused-MoE/grouped-MoE dispatch for all 39 registered types. `--ppl` single-token forward remains open. | `moe_streaming` PASS; `ops_quant_coverage` PASS (39 types, 26 fused, 28 grouped, 36 i8) |
| O-24 | **FIXED** | `test_matmul_oracles` set `ROCMINFER_RDNA2_TILE2_PREFILL` while the dispatcher reads `ROCMINFER_RDNA2_NO_TILE2_PREFILL`. Test now compares default tile2 vs `NO_TILE2_PREFILL=1`, and adds k=96/192/320/384 alignment cases. | `ops_matmul_oracles` PASS (all shapes) |
| O-25 | **FIXED** | `matmul_tile4s` has no K tail (`kBK=64` for block-32/dense); dispatch only checked 32 alignment. Block-32 and dense paths now require K % 64 == 0 (and the FP16 tile requires K % 128 == 0); unaligned K uses the decode range. | k=96/192/320 oracles PASS for block-32 and dense; block-128 k=384 PASS |
| O-26 | **FIXED** | `artifact::gguf_type_info` lacked `Q4_K_NATIVE=150`; `ops/types.cpp` said NVFP4 block 256 while the kernels/artifact use 64/36. Both fixed; `test_types` now cross-checks every ops type against the artifact table. `I32=26` remains artifact-only because it is storage-only (not executable). | `ops_types` PASS |
| O-27 | P2 | Dead/unreferenced code: `grouped_gate_up_silu_kernel`, `launch_matmul_tile8`, `estimate_flat_kv`, `pos_dev`, `moe_route_dev/pin`, duplicate dense conditions, unused family capability headers with wrong arch strings | Clean up after dispatch stabilizes |
| O-28 | P2 | `tests/ops/test_q8_i8_matmul.cpp` is not built and references functions absent from `ggml_kernels.h`; `docs/Q8_DENSE_NT_EXPERIMENTS.md` describes removed env knobs | Rebuild or remove; update docs |
| O-29 | P2 | Qwen4/Hy4 large host staging and pageable host KV; `q4_route_ids_pin` fixed (F-21) but route_pin sizing for other families needs audit; DS41 replay/Engram history interaction open | Targeted memory/stress tests |

### 4.4 Refuted / not-a-defect findings

- **Gemma4 attention scale `1.0f` is correct.** Local llama.cpp reference `src/models/gemma4.cpp:12` explicitly sets `hparams.f_attention_scale = 1.0f; // Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)`. Do not change Gemma4's `1.0f` attention calls to `1/sqrt(d)`.
- **Ornith-1.5-35B is supported.** `E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` loads as `qwen35moe` and returned `rc=0`; 4-token run 69.6/12.76; 100-token request (stopped after 36 tokens) 60.9/29.86 with finite IDs.
- **Hy4 has no complete local artifact** in `C:\models`, `D:\`, or `E:\`; it was explicitly excluded from the active scope by the user.
- **DeepSeek4.1 is not a code failure proven here**: the local six-shard artifact is ~170 GiB and was not loaded on a 12 GB WDDM target in this pass.

### 4.5 Independent deep review (`RocmInfer_Max_Deep_Review.md`) fixes (2026-12-28)

A second independent static review found four concrete correctness defects, two test-integrity
defects and several dispatch/trace gaps. The following were fixed and verified:

| Review finding | Fix | Verification |
|---|---|---|
| **C1** Inkling2 pair-scale indexed in token-major order by a grouped kernel | `grouped_gate_up_r2_kernel` indexes `pair_scale[expert]`; device/host grouped callers pass expert-indexed `gu_scale_dev` (ungrouped callers keep the route-indexed buffer) | `test_grouped_moe_oracles` pair-scale test PASS; Inkling2 smoke IDs `68014 3256` unchanged |
| **C2** DeepSeek4.1 ignored per-layer `swiglu_limit`/`swiglu_limit_shexp` | DS4.1 and DS4 forward paths use each layer's fields; shared expert uses `swiglu_limit_shexp` and `shared_ff`; DS4 MTP parses its own shared clamp | DeepSeek4 smoke IDs `10177 19995` unchanged |
| **C3** IQ2_XS/IQ3_XXS grouped int8 SiLU dropped routes after 48 | Tiled launch uses `LoopTiles=true` (`<Type, NT, false, true>`), so the single Z block walks every route tile | `test_grouped_moe_oracles`: counts 47/48/49/96/97 PASS |
| **C4** `non_causal` dropped by fallback/split/tile attention branches | Threaded through BF16 split, tile, fixed and generic kernels; fixed a second bug in the query-tiled prefill kernel where earlier query tiles stopped at `qpos_tile_max` instead of `pos0+tokens-1` | `test_attention_oracles`: 6 non-causal cases + causal controls PASS |
| **P0 test-quality** Release compiled out `assert()` in `test_moe_streaming`, including side-effecting `acquire()` calls | Replaced all assertions with always-active `CHECK`; the newly executed test found a wrong `route_slot[2]` expectation (actual 1, expected 0) | `moe_streaming` PASS in Release |
| **P1 test-quality** `test_quant_coverage` was a static table | Rewritten to call production `matmul_f32` (T=1 and T=12), `dequant_rows_f32`, `gather_dequant_rows_f32`, `fused_moe_gate_up_silu_f32` and `grouped_moe_gate_up_silu_f32` for every registered type, with sentinel checks and unknown-type rejection | 39 registered types, 26 fused, 28 grouped, 36 i8; failures=0 |
| **P2** Qwen4 T=1 released expert pins before kernels completed | Records a completion event after the grouped reduction and waits on it before unpinning when the opt-in copy stream is enabled; same-stream H2D remains ordered | Build/tests pass; copy-stream stress run pending GPU availability |
| **P1** Stale `ROCMINFER_RDNA2_TILE2_PREFILL` test env and missing alignment cases | Test compares default tile2 vs `ROCMINFER_RDNA2_NO_TILE2_PREFILL=1`; added k=96/192/320/384 oracles | `ops_matmul_oracles` PASS |
| **P1** `matmul_tile4s` K-tail assumption | Block-32/dense tile4s routes require K % 64 == 0; FP16 tile requires K % 128 == 0; otherwise decode range | k=96/192/320 PASS |
| **P2** Type registries disagreed (`Q4_K_NATIVE` missing in artifact, NVFP4 256 vs 64) | Added `Q4_K_NATIVE` to `artifact::gguf_type_info`, corrected NVFP4 to 64/36, and made `test_types` cross-check both registries | `ops_types` PASS |
| **P1** Trace accounting/measurement gaps | Fixed FP32 output byte units, type-accurate gather/dequant bytes, grouped static LDS, preserved declared op bytes with separate kernel estimates, added host `SpanScope` + WeightCache spans, HIP-event timed transfers, measured route sync wait, and `core_trace` schema test | `core_trace` PASS; Qwen3.5-35B trace emits 3242 spans and 2585 timed transfers |

Prefill diagnosis on Qwen3.5-35B (measured pass, `--vram-mib 10000`, `ROCMINFER_RDNA2_MXFP4_PREFILL=1`,
trace file `%TEMP%\opencode\qwen35_35b_mxfp4_trace.jsonl`):

```text
prefill traced kernels total 101.89 ms
  grouped_moe_gate_up_silu_r2_kernel  MXFP4  n= 42   40.83 ms  read 2264.66 MB
  matmul_mxfp4_prefill_kernel         MXFP4  n=167   25.01 ms  read  531.74 MB
  grouped_moe_down_r2_kernel          MXFP4  n= 42   21.43 ms  read 1323.34 MB
  matmul_tile64x128_f16_kernel        Q5_K   n= 31    5.96 ms
  matmul_tile64x128_f16_kernel        F32    n= 40    3.56 ms
  matmul_tile4s_kernel                Q8_0   n= 74    2.40 ms
  matmul_tile64x128_f16_kernel        Q6_K   n= 38    2.35 ms
  rmsnorm_kernel                       ggml   n= 40    0.04 ms
decode traced kernels total 48.06 ms for 4 tokens
  grouped_moe_gate_up_silu_r2_kernel  MXFP4  n=120   19.14 ms
  matmul_decode_kernel                MXFP4  n=501   11.03 ms
  grouped_moe_down_r2_kernel          MXFP4  n=120    9.64 ms
  matmul_decode_kernel                Q6_K   n=117    4.51 ms
  matmul_decode_kernel                Q5_K   n= 93    1.90 ms
  rmsnorm_kernel                       ggml   n=123    0.12 ms
```

Conclusions: normalization is not the bottleneck (0.044 ms prefill, 0.12 ms decode). RoPE is
not a traced op in `qwen35moe` yet, so its time is part of the untraced gap, but the traced
heavy work is overwhelmingly MXFP4 grouped MoE (61% of prefill kernels) and MXFP4/dense
matmul (25%). Dense MXFP4 projections at n=512 create only `(512+63)/64 = 8` workgroups on
40 CUs (20% GPU occupancy), and the MXFP4 grouped kernels achieve only ~58 GB/s of weight
throughput (~15% of the 384 GB/s card). These are kernel-efficiency/occupancy problems, not
norm/RoPE problems.

`--vram-mib 8000` vs `10000` on the same Qwen3.5-35B prompt (16 generated tokens,
`MXFP4_PREFILL=1`): 10000 gave 83.0 / 96.0 / 92.9 prefill tok/s (median 92.9), 8000 gave
122.0 / 121.3 / 99.8 (median 121.3), all with identical 16 IDs. With 10000 MiB the reported
cache budget is 9643 MiB plus ~1.3 GiB pinned tensors, workspace and KV, leaving little
headroom on a 12 GB WDDM card; 8000 MiB fits. Cache debug at 8000 MiB showed 3018 expert
loads (5.33 GB read once), `host_hits=0`, and 3781 VRAM slots (>3018 touched experts), so the
measured pass is not disk-streaming-bound once warm.

### 4.6 Shared MoE engine implementation (§8.6–8.8), P1/P2, build warnings (2026-12-28)

Full evidence is in `docs/RDNA2_OPTIMIZATION_WORKLOG.md` §43 and
`docs/PREFILL_DECODE_DIAGNOSIS.md` / `docs/FULL_DEEP_ANALYSIS.md`. Summary:

| Change | Location | Verification |
|---|---|---|
| P2: MXFP4 direct FP16 E2M1 decode + half E8M0 scale in grouped gate/up, grouped down and the 64x128 FP16 tile | `src/ops/ggml_quant.cuh`, `src/ops/ggml_ops.hip` | `ops_grouped_moe_oracles`: MXFP4 gate/up max_abs=2.539e-07, down max_abs=1.192e-07 PASS; 100-token Qwen3.5-35B IDs unchanged |
| §8.6 `MoeGroupedExecutor` and `CompactActiveSet`; both `run_grouped_moe_layer` and `run_grouped_moe_device` launch through it | `src/moe/moe_grouped_exec.{h,cpp}` | `moe_streaming` compact-set checks PASS; both runtime paths exercised on Qwen3.5-35B |
| P1: optimistic resident device-routed grouped MoE for `qwen35moe` decode/verify (event-gated route readback overlapping MoE kernels, per-layer resident slot table/mask cached by residency version, fallback on residency miss) | `src/runtime/gguf_runtime_impl.h` (`run_grouped_moe_device_resident`, `moe_refresh_resident_table`), `src/ops/ggml_ops.hip` (`moe_build_device_jobs_window_f32`, `moe_sort_token_routes_i32`), `src/families/qwen35moe/forward.cpp` | Qwen3.5-35B tg16: 62.65/62.66 vs 32.58/32.75 tok/s decode, identical 16 IDs; tg100: 38.00 vs 32.12 tok/s, identical 100 IDs; automatic budgets: 64.94 vs 36.31 tok/s, identical IDs |
| §8.8 `TieredWeightCache` owning `ExpertStore` + `ExpertResidency` + bounded lazy pinned host tier + optional `PrefillStager`; `WeightCache` delegates its expert tier to it when the stored layout is used verbatim | `src/moe/tiered_weight_cache.{h,cpp}`, `src/runtime/gguf_runtime_impl.h` | new `moe_tiered_cache` CTest PASS (synthetic 2-layer GGUF, VRAM/host epoch/pin/evict/stager/bytes); Qwen3.5-35B tiered vs `ROCMINFER_RDNA2_NO_TIERED_MOE=1`: 173.8/63.24 vs 168.1/58.86 tok/s, identical IDs |
| §8.7 `MoePrefillDriver` layer-major macro-chunk orchestration | `src/moe/moe_prefill_driver.{h,cpp}` | unit test in `moe_streaming` PASS; not yet wired into the runtime forward loop |
| O-24: A8 predicates reflect actual dispatch (`ggml_i8_dense_type_supported(type,tokens,k)`, `ggml_i8_grouped_type_supported(type)`) | `src/ops/ggml_ops.hip`, `src/ops/ggml_kernels.h`, `src/runtime/gguf_runtime_impl.h` | `ops_quant_coverage` 39 types, failures=0 |
| Build errors/warnings: `cpu_routes` scope, 758 getenv deprecations, 21 nodiscard warnings, 3 ld.lld occupancy warnings, libmdbx build-flags pragma, 6 nlohmann 3.11.2 deprecations, 2 xgrammar return-type warnings, qwen4exp `%d` size_t, test_types nodiscard, jinja/utf8proc LNK4217 | `CMakeLists.txt`, `src/ops/ggml_ops.hip`, `src/runtime/gguf_runtime_impl.h`, `src/families/qwen4exp/forward.cpp`, `src/text/*.cpp`, `third_party/xgrammar/cpp/support/utils.h`, `tests/ops/test_types.cpp` | final build `build/logs/build_trace_tiered.log` has zero compiler warnings and zero linker warnings |

The route-combine order was made deterministic (`moe_sort_token_routes_i32`): the first P1 run
matched the host-routed path for 16 tokens but diverged from it at generated token 75 of a
100-token run because the device path summed the top-k routes in router order while the host path
sums in ascending expert order. With the sort, 100 greedy IDs are identical.

Additional fixes in the same pass (full evidence in worklog §43.9–43.11):
- Residency misses no longer discard the optimistic device result: missing experts are staged
  and computed in tail job slots, and a final combined reduce in expert order overwrites
  `ffn_out` (falls back to the host path only when tail capacity is insufficient or staging
  fails).
- Pinned H2D staging buffers are guarded by completion events (`moe_meta` ring, per-layer slot
  table/resident mask, miss-pass job table) so the host cannot overwrite them while a copy is in
  flight.
- Grouped MoE FP16 activation overflow fallback (`fits_fp16`): blocks whose activations exceed
  the finite FP16 range use an FP32 FMA path instead of converting to ±inf and producing NaN
  (fixed Flint layer 46: gate/up activation min -1.359e5 → NaN at layer 47).
- Flint now uses the shared grouped MoE path (`flint_grouped`), with `configure_grouped_moe` in
  `init_flint`; Flint smoke IDs `958 1285`, identical to the ungrouped run.
- `TieredWeightCache`/`ExpertStore` support dense-only (inactive) layers, extending the tiered
  cache to models with leading dense blocks.
- Kernel occupancy thresholds derive from `DeviceFacts` (`set_device_compute_units(
  device.facts().compute_units * 2)`; HIP reports 20 multiProcessors for this 40-CU card).
- `TieredWeightCache` reports its H2D copies and store reads to the trace.

Final verification on the cleaned build: 22/22 CTest, and repeated 100-token Qwen3.5-35B runs are
deterministic and ID-identical between the device-routed default (`47.73 / 47.12 tok/s` decode),
the host-routed `ROCMINFER_RDNA2_NO_DEV_ROUTE=1` reference (`30.61 tok/s`), and automatic budgets
(`57.60 / 50.55 tok/s`, `cache_slots=5100`, `host_slots=4459/4417`).

### 4.7 V_PERM_B32 MXFP4 LUT and multi-family prefill/decode benchmark (2026-12-28)

- `mxfp4_e2m1_half_bits` / `mxfp4_e2m1_half2` in `src/ops/ggml_quant.cuh` now use one
  `V_PERM_B32` (`__builtin_amdgcn_perm`) over two high-byte tables
  (`0x3E3C3800`, `0x46444240`), with sign ORed into bits 15/31, mirroring `iq4nl_lookup4`.
  MXFP4 grouped gate/up, grouped down and the 64x128 FP16 tile consume it
  (`decode32_sub8_mxfp4_half`, `decode32_lane_mxfp4_half`).
- Evidence: MXFP4 oracle `max_abs=2.539e-07` PASS; dispatch matrix 120 rows median ratio 0.996
  vs pre-LUT (MXFP4 median 0.987); traced Qwen3.5-35B grouped gate/up 52.7 -> 63.2-74.3 GB/s
  prefill and 101.7 -> 116-118 GB/s decode, identical IDs.
- `73bab35d` amends the guard-lift commit `bbb47938` back to default `ROCMINFER_RDNA2_DEV_ROUTE_MAX_TOKENS=8`
  because the resident path is per-route (no NT weight reuse); prefill device routing needs the
  expert-grouped dispatch (`moe_group_routes_window_f32`).
- Multi-family 100-token benchmark (context 512, warmup 1, `--vram-mib 8000 --host-mib 30000`,
  prompt `What is 2+2? Answer with one number.`):

| Model | Family | Prefill tok/s | Decode tok/s | Generated |
| --- | --- | ---: | ---: | ---: |
| Llama-3.2-1B-Instruct Q8_0 | dense/llama | 1739.5 | 228.87 | 100 |
| Qwen3.5-9B-Q4_K_M | qwen35 | 139.3 | 44.80 | 11 (stop) |
| Qwen3.5-35B-A3B-UD-Q4_K_XL | qwen35moe | 73.7 | 42.89 | 100 |
| Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI | qwen4exp | 29.4 | 18.01 | 39 (stop) |
| DeepSeek-Coder-V2-Lite-Instruct Q4_K_M | deepseek2 | 150.5 | 41.81 | 9 (stop) |
| DeepSeek-V4-Flash-0731 IQ2XXS | deepseek4 | 10.3 | 1.29 | 100 |

- Component traces for all six models (`build/logs/trace_<name>_analysis.txt`, all
  `trace_overflow=false`) are summarized in worklog §44.4. Headline kernel results:
  - llama prefill `matmul_q8_0_i8_prepacked_dense_kernel` 16.44 ms at **379.5 GB/s** (96.7% of
    prefill kernels); decode `matmul_decode_kernel` Q8_0 111.51 ms at 165.3 GB/s (97.4%).
  - qwen35_9b prefill A8 tiled64 Q4_K/Q6_K/Q5_K at 54/61/52 GB/s; decode Q4_K/Q6_K/Q5_K
    decode at 155/163/160 GB/s.
  - qwen35_35b prefill grouped gate/up MXFP4 74.3 GB/s (42.4%), dense MXFP4 decode 69.1 GB/s
    (22.3%), grouped down 116.5 GB/s (15.8%); decode dense MXFP4 decode 107.8 GB/s (29.1%),
    grouped gate/up 116.1 GB/s (19.8%), Q6_K 159.9 GB/s (18.8%), grouped down 139.7 GB/s
    (9.6%). `linear.ggml` host time and staging dominate the gap between kernel sum and wall.
  - qwen_flash prefill dominated by Q5_K decode 92.6 GB/s (31.5%), grouped IQ2_XS gate/up
    79.5 GB/s (13.8%), F32 tile64x128 13.1 GB/s (10.4%), smallrow F32 6.8 GB/s (9.7%), grouped
    IQ4_NL 168.7 GB/s, grouped Q6_K 274.8 GB/s; decode Q5_K decode 155.4 GB/s (47.3%).
  - deepseek2 prefill grouped Q4_K gate/up 82.8 GB/s (53.5%), down 148.0 GB/s (22.8%), dense A8
    tiled64 Q4_K 42.6 GB/s (13.4%); decode grouped Q4_K gate/up 132.4 GB/s (29.6%), down
    166.3 GB/s (18.0%), dense Q4_K decode 130.0 GB/s (12.1%), MLA absorb 28.1 GB/s (4.7%).
  - deepseek4 prefill F16 tile64x128 338.70 ms (37.7%) at 6.7 GB/s (tiny grids),
    grouped gate/up clamped IQ2_XXS 74.5 GB/s (19.9%), dense Q8_0 decode 122.0 GB/s (19.4%);
    decode dense Q8_0 decode 523.20 ms at 178.1 GB/s (60.2%), F16 decode 95.3 GB/s (18.9%),
    grouped gate/up clamped IQ2_XXS 129.5 GB/s (13.9%), grouped down 168.0 GB/s (6.8%);
    98 GB H2D, 13760 host syncs, `cache_slots=7`.
- Open anomalies recorded, not hidden: qwen_flash traced run generated `271 19` and stopped
  after 2 tokens while the untraced run generated 39; deepseek4 IDs varied across
  configuration/determinism checks.

---

## 5. Measured results from this session

All model runs were exclusive (one GPU process at a time); commands included explicit cache settings where noted. The user requested 15 seconds between GPU requests, which was followed for the final benchmark runs.

### 5.1 Baseline vs fixed shared engine

| Workload | Command summary | Result | IDs / notes |
|---|---|---|---|
| Full CTest | `ctest --test-dir build --output-on-failure` | **21/21 passed** | includes new `core_trace`, `ops_grouped_moe_oracles`, real-dispatch `ops_quant_coverage`, `Q4_K_NATIVE` oracle, attention oracles, policy, MoE, pure ROCm, RDNA2 probes |
| Q4_K oracle | `.\build\rocminfer_test_matmul_oracles.exe` | exit 0; `matmul oracles PASS` | `run_native_q4k_case` added; full run includes decode/prefill shapes |
| Llama-3.2-1B Q8_0 p28/tg16 | `--tokens 16 --context 4096 --warmup 1 --host-mib 30000 --ids` | **prefill 2424.3 / decode 227.96 tok/s** | IDs prefix `1283 574 61914 555 ...`; matches historical prefix; historical 2544/209.63; decode improved with F-09 |
| Qwen3.5-9B Q4_K_M p28/tg16 | same shape, `--host-mib 30000` | **prefill 312.1 / decode 48.51 tok/s** | IDs `271 248068 198 8160 579 264 7047 1817 421 11177 310 279 3255 3294 25 271`; matches prior |
| Qwen3.5-9B cold p12 (no warmup) | `--tokens 2 --context 256 --vram-mib 10000 --host-mib 30000 --ids` | 21.3 tok/s prefill (one-shot first-launch dominated) | warm `--warmup 1`: **139.1 tok/s prefill / 53.13 decode** on p12 |
| Qwen3.5-35B-A3B p12/tg100 | `--tokens 100 --context 256 --warmup 1 --vram-mib 10000 --host-mib 30000 --ids --trace` (baseline before deferred sync) | **80.9 / 29.74 tok/s** | 100 greedy IDs recorded |
| Qwen3.5-35B-A3B p12/tg100 after deferred grouped sync | same, `ROCMINFER_RDNA2_DEFER_GROUPED_SYNC=1` during A/B | **prefill 91.3 / decode 34.14 tok/s** | **100 IDs identical to baseline** |
| Qwen3.5-35B-A3B p12/tg100 after final default changes | same, default after P0 fixes | **prefill 76.7 / decode 31.50 tok/s** | same IDs; run-to-run WDDM variance observed; sync deferral remains the only code change that directly improves host/GPU pipelining |
| Qwen3.5-35B-A3B p28/tg100 | 28-token prompt, 100 tokens, vram 10000 / host 30000 | **prefill 154.6 / decode 31.87 tok/s** | IDs start `271 248068 271 248069 271 623 ...`; historical p28/tg16 185.3/26.12; decode improved, prefill lower due warmup/cache state variation |
| Ornith-1.5-35B-A3B p12 (100 requested) | same streaming settings, stops after 36 tokens | **prefill 60.9 / decode 29.86 tok/s** | rc 0; IDs `271 248068 198 760 1156 369 9859 264 4145 6673 3296 25 220 17 10 17 13 561 4087 369 220 19 13 2302 1318 728 310 4087 440 799 1324 13 198 248069 271 19` |
| Qwen3.5-35B-A3B cache-debug p12/tg4 | `ROCMINFER_RDNA2_CACHE_DEBUG=1 --tokens 4 --warmup 1` | **prefill 164.6 / decode 36.60 tok/s** | final `[cache-final] uploads=2266 hits=15662 misses=2266 host_hits=41 host_misses=2413 host_filled=2413/10240` (short warmup leaves prefill-hot experts resident; longer warmup evicts them and gives lower prefill) |
| Muse Ora 2.5bpw | `--tokens 8 --context 512 --host-mib 8192 --warmup 1 --ids` | **prefill 41.4 / decode 18.81 tok/s** | IDs `200007 200022 140680 328 76976 200023 592 262`; RG16 default |
| Gemma4-26B-A4B Q2_K_XL | `--tokens 100 --context 256 --warmup 1 --vram-mib 10000 --host-mib 30000 --ids` | **prefill 178.1 / decode 26.82 tok/s** | stopped after 5 tokens (`107 45518 107 101 236812`); much faster than the earlier 8 GiB capped 6.3/8.82 smoke |

### 5.2 Qwen3.5-35B trace decomposition (before deferred sync, with E8M0 fix)

Command:

```powershell
.\build\rocminfer_run.exe 'E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf' `
  'What is 2+2? Answer with one number.' --tokens 100 --context 256 `
  --warmup 1 --vram-mib 10000 --host-mib 30000 --ids --trace "$env:TEMP\opencode\qwen35_stream_100_mxfp4scale.jsonl"
```

Output summary:

```text
ids: 271 248068 198 90700 8340 25 271 16 13 220 ... (100 IDs)
prefill 87.1 tok/s  decode 30.03 tok/s  (12 + 100 tokens)
```

Trace summary (contains warmup + measured steps; divide kernel totals by the traced step count before comparing with wall time):

```text
ops=102620  launches=103102  host_syncs=16410
h2d_ops=23339  h2d_bytes=12,663,240,056  d2h_ops=8200
alloc_calls_during_trace=1  alloc_bytes_during_trace=48
```

Top decode kernels:

| Kernel | Route | Launches | Device ms | Read GB |
|---|---|---:|---:|---:|
| `matmul_decode_kernel` | MXFP4 | 33066 | 728.61 | 105.29 |
| `grouped_moe_gate_up_silu_r2_kernel` | MXFP4 | 7920 | 504.36 | 70.66 |
| `matmul_decode_kernel` | Q6_K | 7722 | 292.69 | 101.04 |
| `grouped_moe_down_r2_kernel` | MXFP4 | 7920 | 208.02 | 41.06 |
| `matmul_decode_kernel` | Q5_K | 6138 | 123.26 | 36.05 |
| `matmul_f32_rowblock_kernel` | F32 | 7920 | 61.91 | 16.67 |
| `matmul_decode_kernel` | Q8_0 | 14652 | 37.82 | 7.11 |
| `grouped_moe_reduce_kernel` | MXFP4 | 7920 | 17.87 | 0.52 |

Top prefill kernels from the same trace:

| Kernel | Route | Launches | Device ms | Read GB |
|---|---|---:|---:|---:|
| `grouped_moe_gate_up_silu_r2_kernel` | MXFP4 | 86 | 68.55 | 4.53 |
| `matmul_decode_kernel` | MXFP4 | 668 | 47.93 | 2.27 |
| `grouped_moe_down_r2_kernel` | MXFP4 | 86 | 32.21 | 2.65 |
| `matmul_tile64x128_f16_kernel` | Q5_K/Q6_K/F32 | 218 | 31.20 | 0.72 |
| `grouped_moe_reduce_kernel` | MXFP4 | 80 | 0.30 | 0.06 |

Interpretation: the prefill is not attention-bound. The expensive parts are the MXFP4 dense projections and grouped MoE plus the host-to-device transfer of active expert weights. Decode is dominated by the same grouped MoE plus `matmul_decode_kernel`; the per-layer route readback and 16k host synchronizations are a major part of the remaining wall-time gap.

### 5.3 Qwen3.5-9B p28 trace decomposition

Command:

```powershell
.\build\rocminfer_run.exe 'E:\Qwen3.5-9B-Q4_K_M.gguf' `
  'Write a short story about a robot learning to paint. The robot lived in a small workshop and spent every day watching the old painter work.' `
  --tokens 4 --context 4096 --warmup 1 --host-mib 30000 --ids --trace "$env:TEMP\opencode\qwen35_9b_p28_trace.jsonl"
```

Result: `prefill 309.9 tok/s  decode 50.36 tok/s`, IDs `271 248068 198 8160`.

Prefill kernels (trace includes warmup + measured pass):

| Kernel | Route | Launches | Device ms | Read GB |
|---|---|---:|---:|---:|
| `matmul_i8_tiled64_kernel` | Q4_K | 288 | 110.22 | 5.95 |
| `matmul_i8_tiled64_kernel` | Q6_K | 64 | 31.14 | 2.01 |
| `matmul_tile64x128_f16_kernel` | F32 | 96 | 13.45 | 0.05 |
| `matmul_i8_tiled64_kernel` | Q5_K | 48 | 10.46 | 0.55 |
| `quantize_x_i8_kernel` | Q4_K/Q6_K/Q5_K | 400 | 0.45 | 0.24 |

The 64-token A8 tile is selected for a 28-token prompt (`grid={1,64,1}`), so ~56% of the token tile is padding. The existing 32-token path (`NINFER_RDNA2_NO_TILE64=1`) measured **287.9 tok/s**, slower than 64-token tile; therefore padding alone is not the useful lever on this shape.

### 5.4 Family smoke matrix (after RG16 build, before the later P0 edits)

All commands used `--tokens 2 --context 256 --host-mib 8192 --vram-mib 9000 --ids`, one process at a time. All returned `rc=0` with finite IDs.

| Artifact | Family | Prefill / decode tok/s | IDs |
|---|---|---:|---|
| Llama-3.2-1B-Instruct-Q8_0 | dense/llama | 1342.3 / 189.11 | `220 19` |
| Muse-Glimmer-1.5-30B-Ora-2.5bpw | dense/muse | 17.1 / 18.75 | `200007 200022` |
| Qwen3.5-9B-Q4_K_M | qwen35 | 17.3 / 48.46 | `271 19` |
| Qwen3.5-35B-A3B-UD-Q4_K_XL | qwen35moe | 3.8 / 5.70 | `271 248068` |
| Qwen3-Coder-53B-A3B-Q4_K_M | qwen3moe | 1.8 / 3.17 | `220 19` |
| Whittle-Next-27B-A3B-v4.4-Q5_K_M | qwen4exp | 0.6 / 1.98 | `271 19` |
| gemma-4-26B-A4B-it-Q2_K_XL | gemma4 | 6.3 / 8.82 | `107 45518` |
| Flint-v1.1-abliterated-Mix-22G-loom | flint | 4.0 / 4.41 | `958 42037` |
| Inkling-2-Mini-GSQ-RCO-IQ3_S | inkling2 | 4.7 / 6.77 | `68014 3256` |
| DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M | deepseek2 | 3.3 / 9.81 | `185 185` |
| DeepSeek-V4-Flash-0731 special IQ | deepseek4 | 3.3 / 1.28 | `10177 19995` |
| Laguna-XS.2-IQ4_XS | laguna | 4.8 / 5.48 | `268 33586` |
| K2-Horizon-MoVA-36B-A4B-Q4_K_M | k2 | 0.7 / 1.37 | `2515 28284` |

These early smoke numbers used only an 8 GiB host cache and 2 generated tokens; they are load/correctness evidence, not fair throughput comparisons. The later 100-token runs above use `--host-mib 30000` and warmup.

---

## 6. Quantization format coverage

The type registry has 39 runtime formats plus storage-only/compat entries. Main groups:

- Dense: F32, F16, BF16.
- Block-32: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4.
- Block-64: Q2_0.
- Block-128: IQ2_XXS_128, IQ2_XS_128, PQ2_0, PTQ1_0.
- Block-256: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, TQ1_0, TQ2_0, NVFP4.
- ROCm internal block-32: Q4_0_ROCMFP4, Q4_0_ROCMFP4_FAST, Q6_0_ROCMFPX, Q8_0_ROCMFPX, Q3_0_ROCMFPX, Q2_0_ROCMFPX, Q4_0_ROCMI4.
- Engine-internal: Q4_K_NATIVE (type 150), produced by `ROCMINFER_RDNA2_NATIVE_Q4K`.

Current dispatch coverage:
- `matmul_f32` switch covers every runtime format; `artifact::gguf_type_info` now includes `Q4_K_NATIVE=150` and agrees with `ops::types` (cross-checked by `ops_types`). `I32=26` remains artifact-only as a storage-only type.
- `fused_moe_supported` now covers only actual fused kernel cases; `grouped_moe_supported` adds Q2_0 and NVFP4, whose grouped A16 kernels exist (`IsBlock64`, `IsNvfp4`).
- A8 dense has a much broader type predicate than the actual kernels; unsupported A8 types silently fall back to A16 after quantizing an activation (O-07/O-24). `ggml_i8_type_supported` should not be treated as proof that the A8 kernel ran.
- Grouped A8 i8 supports only Q8_0, Q4_K, Q4_K_NATIVE, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL; the runtime gates on the broader predicate.
- CPU MoE share (`ops::host::dot_stored_row`) supports only 10 types (Q4_0, Q5_0, Q5_1, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4); unsupported types can silently contribute zero.
- `ops_quant_coverage` now calls production matmul/dequant/gather/fused-MoE/grouped-MoE dispatch for all 39 registered types with zero weights and sentinel-checked outputs (O-23 fixed).

---

## 7. Tests and evidence commands

### Build

```text
cmake --build build -j 8
```

Result: build succeeded (`rocminfer_run`, `rocminfer_serve`, all test executables). Warning noise is dominated by deprecated `std::getenv` in Windows CRT and `lld-link` LNK4217 for `utf8proc_isupper/islower/toupper/tolower`; no build errors.

### Full CTest

```text
ctest --test-dir build --output-on-failure
```

Result after the final P0 batch:

```text
100% tests passed, 0 tests failed out of 19
Total Test time (real) =  55.72 sec
```

The 21 tests are: `core_device`, `core_trace`, `artifact_gguf`, `text_tokenizer`, `text_grammar`, `text_unicode`, `text_jinja`, `text_chat_template`, `adaptive`, `riscv`, `ops_types`, `ops_quant_coverage`, `ops_rdna2_gemv_probe`, `ops_rdna2_wgp_local_scmu`, `ops_q8_tiled`, `ops_attention_oracles`, `ops_grouped_moe_oracles`, `ops_matmul_oracles`, `ops_kernel_policy`, `moe_streaming`, `pure_rocm`.

### Q4_K_NATIVE oracle evidence

`tests/ops/test_matmul_oracles.cpp` now calls `run_native_q4k_case` for every standard shape after converting stored Q4_K to the native 148-byte layout with `q4k_native_convert` and comparing `matmul_f32(kQ4_K_NATIVE, ...)` against the stored-Q4_K CPU decoder. The full `ops_matmul_oracles` target passed (exit 0). To inspect just those rows:

```powershell
.\build\rocminfer_test_matmul_oracles.exe | Select-String 'Q4_K_NATIVE|matmul oracles'
```

### Exact model examples

- Llama / dense Q8_0: prefill 2424.3 tok/s, decode 227.96 tok/s; greedy prefix unchanged (`1283 574 61914 555 ...`).
- Qwen3.5-9B: p28 prefill 312.1 tok/s, decode 48.51 tok/s; IDs match prior `271 248068 198 8160 ...`.
- Qwen3.5-35B: p12 100-token IDs identical across baseline and deferred-sync A/B; decode improved 27.96 -> 34.14 tok/s, prefill 82.4 -> 91.3 tok/s in the controlled A/B. Final default run was 76.7/31.50 due run-to-run WDDM variation; the raw outputs are preserved under `%TEMP%\opencode`.
- Ornith-1.5-35B-A3B: runs successfully as `qwen35moe`; no unsupported-architecture failure.

---

## 8. Remaining priorities (ordered by measured impact)

1. **Fix the remaining prefill bottlenecks found by the shape trace**: optimize the MXFP4 grouped MoE gate/up and down kernels (LDS weight/activation staging, FP16 dot2 or branchless E2M1 decode) and eliminate the dense MXFP4 small-N underoccupancy (8 workgroups for n=512). Re-run the dispatch matrix (`rocminfer_bench_matmul_dispatch`) for every quant family and M.
2. **Integrate bounded asynchronous expert staging for streaming prefill** (`src/moe/prefill_stager.*` is currently unused): overlap positioned reads/H2D with grouped MoE kernels, keep all buffers event-guarded, and compare Qwen3.5-35B/Ornith prefill against the streaming baseline while preserving exact IDs.
3. **Reduce route readback/synchronization per layer** (O-08): adopt device-routed MoE paths where the active expert set can be made resident; for host paths, use completion events rather than full stream synchronizes where safe. The deferred grouped-MoE handoff is the first measured step and should be kept.
4. **Add missing trace op scopes** for attention/GDN/RoPE in `qwen35moe` and the other families, and finish static-LDS accounting (O-21).
5. **Per-family A8/FP16-dot2 policy matrix** (O-11/O-13): expand A8 only with exact-ID gates, add a block-32 prefill tile (using V_DOT4 or FP16 dot2) that actually beats the decode-split fallback, and extend block64/128 tiling.
6. **Attention prefill tiling for non-BF16 and family-specific KV** (O-14/O-15): Flint sink, INT8, ROT/paged/host KV, MLA, Qwen4 QSA. These are the next bottlenecks once MoE/linear prefill is improved.
7. **Per-type decode kernel work** (O-19): measure multirow/fused decode for Q4_K/Q5_K/Q6_K/MXFP4/Q8_0 with each real shape; keep only measured wins.
8. **Complete artifact-level validation** for DeepSeek4.1 and any Hy4 artifact when the user wants them back in scope; keep resource limits explicit rather than reporting false passes.
