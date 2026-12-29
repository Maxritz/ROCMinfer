# ROCmInfer Codebase Flowchart + HIP Execution Path Trace

**Date:** 2026-12-29
**Purpose:** Full function trace from CLI entry to HIP kernel dispatch, mapped to
optimization opportunities. This is the reference for assessing what to fix in HIP.

---

## 1. Top-level request flow

```
┌─────────────────────────────────────────────────────────────────┐
│  CLI / HTTP Entry                                                │
│                                                                  │
│  tools/run.cpp          tools/serve.cpp                          │
│  rocminfer_run          rocminfer_serve                          │
│     │                      │                                     │
│  parse args              parse args + httplib server             │
│     │                      │                                     │
│  EngineOptions           EngineOptions                           │
│     │                      │                                     │
│  Rdna2Engine(opt)        Rdna2Engine(opt)                        │
│     │                      │                                     │
│  engine.generate_text()  engine.generate_tokens() (per request) │
│     │                      │                                     │
│  engine.tokenize()       engine.tokenize() + render_chat()       │
│     │                      │                                     │
│  engine.generate_tokens(prompt_ids, go)                          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  Engine Layer (src/runtime/engine.cpp)                            │
│                                                                   │
│  Rdna2Engine::generate_tokens()                                   │
│    → Impl::generate_tokens(prompt_ids, options)                   │
│                                                                   │
│  Impl::generate_tokens:                                           │
│    1. Inner-loop autotune (if ROCMINFER_RDNA2_INNER_LOOP)         │
│    2. Prefill phase: chunk loop                                   │
│       for each chunk of `chunk_capacity` tokens:                  │
│         forward_chunk(ids, pos, 0, "prefill", chunk_idx, ...)     │
│    3. Decode phase: token loop                                    │
│       for each generated token:                                   │
│         forward_chunk({token}, pos, 0, "decode", step, ...)       │
│         argmax → next_token_id                                    │
│         decode_single(id) → text piece (streaming)                │
│    4. Speculative decode (if enabled): DSpark/DFlash/MTP/lookup   │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  Family Dispatch (gguf_runtime_impl.h:23440-23475)               │
│                                                                   │
│  forward_chunk(ids, pos0):                                        │
│    switch (family_kind(arch)):                                    │
│      laguna       → laguna_forward_chunk()                        │
│      qwen3moe     → qwen3moe_forward_chunk()                      │
│      qwen35moe    → qwen35moe_forward_chunk()                     │
│      qwen35       → qwen35d_forward_chunk()                       │
│      k2           → k2_forward_chunk()                            │
│      inkling2     → inkling_forward_chunk()  ← Neutrino-2         │
│      deepseek2    → deepseek2_forward_chunk()                     │
│      deepseek41   → deepseek41_forward_chunk()                    │
│      deepseek4    → deepseek4_forward_chunk()                     │
│      qwen4exp     → qwen4_forward_chunk()                         │
│      gemma4       → gemma4_forward_chunk()                        │
│      flint        → flint_forward_chunk()                         │
│      hy4          → hy4_forward_chunk()                           │
│      dense        → dense_forward_chunk()   ← Llama/Qwen/Mistral  │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  Per-Family Forward (each in src/runtime/gguf_runtime_impl.h)     │
│                                                                   │
│  For each layer (0..N-1):                                         │
│    1. Embedding lookup (gather_dequant_rows_f32)                  │
│    2. RMSNorm (rmsnorm_f32)                                      │
│    3. QKV projection (linear → matmul dispatch)                  │
│    4. RoPE (rope_pos_f32 / rope_pos_dev_f32)                     │
│    5. KV store (kv_store_bf16 / kv_store_rot / kv_store_kivi)    │
│    6. Attention (attention_gqa_f32 / attention_gqa_rot_f32)      │
│    7. Output projection (linear)                                 │
│    8. Residual add (add_inplace_f32)                              │
│    9. FFN RMSNorm                                                 │
│   10. Gate+Up projection (linear × 2 or fused)                    │
│   11. SiLU(gate)×up (silu_mul_f32)                               │
│   12. Down projection (linear)                                    │
│   13. Residual add                                                │
│                                                                   │
│  MoE families add: route_topk → group_routes → grouped_gate_up   │
│    → grouped_down → moe_scatter_add                              │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  HIP Kernel Layer (src/ops/ggml_ops.hip + per-family ops)        │
│                                                                   │
│  146 __global__ kernels across 12 .hip files                     │
│  Host wrappers launch kernels on stream.handle()                  │
│  Each traced via trace_begin_kernel/trace_end_kernel             │
└──────────────────────────────────────────────────────────────────┘
```

---

## 2. Dense forward path (Llama / Qwen2 / Mistral) — full kernel trace

This is the hottest path. `dense_forward_chunk` at line 12067.

### Per-layer kernel sequence (T > 1 = prefill, T = 1 = decode)

```
LAYER LOOP (l = 0 .. c.layers-1):
│
├── [DFlash tap capture] hipMemcpyAsync (D2D) — if df2 active
│
├── RMSNorm
│   ├── A8 path: prepare_a8_rmsnorm → rmsnorm_quantize (fused)
│   └── F32 path: rmsnorm_f32  →  rmsnorm_kernel / rmsnorm_kernel_fixed
│
├── QKV Projection (3× linear dispatch)
│   linear(*w.attn_q, ...) → see §3 matmul dispatch
│   linear(*w.attn_k, ...)
│   linear(*w.attn_v, ...)
│
├── [Q/K bias] add_bias_rows_f32  (if has_q_bias / has_k_bias)
│
├── [Muse: per-head QK RMSNorm] rmsnorm_heads_f32
│
├── RoPE
│   ├── Device pos: rope_pos_dev_f32 → rope_pos_dev_kernel
│   └── Host pos:   rope_pos_f32     → rope_kernel / rope_rows_kernel
│
├── KV Store
│   ├── ROT4 path:  kv_store_rot     → kv_store_rot_kernel
│   ├── BF16 path:  kv_store_bf16    → kv_store_kernel / row_store_bf16_kernel
│   ├── KIVI path:  kv_store_kivi    → kv_store_kivi_kernel
│   └── Paged path: kv_store_paged   → kv_store_paged_kernel
│
├── Attention
│   ├── ROT4 path:  attention_gqa_rot_f32     → attention_gqa_rot_kernel
│   ├── BF16 path:  attention_gqa_f32         → attention_gqa_kernel / attention_gqa_kernel_fixed
│   ├── Paged path: attention_gqa_paged_f32   → attention_gqa_paged_kernel
│   ├── KV_HOST:    attention_gqa_rot_stream_chunk_f32 (chunked, double-buffered)
│   └── Prefill:    attention_gqa_prefill_f32 → attention_gqa_prefill_kernel
│
├── [Muse: attention gate] attn_gate_sigmoid_mul_f32
│
├── Output Projection
│   linear(*w.attn_output, ...) → see §3
│
├── Residual Add
│   ├── Muse: rmsnorm_add_inplace_f32 (fused norm+add)
│   └── Standard: add_inplace_f32 → add_inplace_kernel
│
├── FFN RMSNorm
│   rmsnorm_f32 (or prepare_a8_rmsnorm for A8 path)
│
├── Gate + Up Projection (dense, non-MoE)
│   linear(*w.ffn_gate, ...) → matmul dispatch
│   linear(*w.ffn_up, ...)   → matmul dispatch
│
├── Activation
│   ├── Bitnet: relu2_mul_f32 → relu2_mul_kernel
│   └── Standard: silu_mul_f32 → silu_mul_kernel
│
├── Down Projection
│   linear(*w.ffn_down, ...) → matmul dispatch
│
├── Residual Add
│   add_inplace_f32
│
└── next layer
```

### Decode fast path (T = 1)

When T == 1, the decode path uses `dense_chain_decode` which can optionally use
HIP graph capture (`ROCMINFER_RDNA2_GRAPH_CAPTURE=1`). The kernel sequence is
the same but the position comes from `decode_pos_dev` (device-side) and the
entire layer loop is captured into a HIP graph for zero-launch-overhead replay.

---

## 3. Matmul dispatch (`linear()` → `matmul_f32()`)

The `linear()` function at line 7705 is the **critical dispatch point**. It selects
the GEMM kernel based on tensor type, token count, and A8 eligibility:

```
linear(tensor, ..., tokens, out):
│
├── Expert path (expert_key >= 0):
│   cache->acquire(expert) → matmul_f32(type, w, ...)
│
├── Dense A8 path (tokens > 8, k%32==0, A8 enabled):
│   ├── prepare_a8_activation → quantize_x_i8_kernel (per-token G32 quantize)
│   ├── Q8_0 + prepacked: matmul_q8_0_i8_prepacked_dense_f32
│   │   → matmul_q8_0_i8_prepacked_dense_kernel
│   ├── Q8_0 + x2: matmul_q8_0_i8_x2_f32
│   │   → matmul_q8_0_i8_x2_kernel
│   └── Other types: matmul_i8_dense_f32
│       → matmul_dense_i8_kernel (DP4A: v_dot4_i32_i8)
│
├── Q8_0 tiled path (tokens >= 512, auto-promoted):
│   matmul_q8_0_i8_mmq_f32 → matmul_q8_0_i8_mmq_kernel
│   (tile64, the best prefill kernel: 5,799.9 tok/s)
│
├── Tile paths (diagnostic):
│   ├── matmul_tile2  → matmul_tile2_kernel
│   ├── matmul_tile4  → matmul_tile4_kernel
│   ├── matmul_tile4s → matmul_tile4s_kernel
│   ├── matmul_tile32x128 → matmul_tile32x128_kernel
│   ├── matmul_tile64x128 → matmul_tile64x128_kernel
│   └── matmul_tile64x128_f16 → matmul_tile64x128_f16_kernel
│
├── Decode path (T == 1):
│   matmul_decode_f32 → matmul_decode_kernel / matmul_decode_multirow_kernel
│
└── Fallback: matmul_f32 → dequant + matmul (generic, slowest)
```

### Key insight: the bottleneck

From `GFX1031_VALIDATION_STATUS.md`: **94.22 ms of a 512-token prompt is Q8 dense
GEMM** (112 Q8 tiled GEMMs), vs 9.65 ms for attention. The Q8 tiled path
(`matmul_q8_0_i8_mmq_kernel`) is the best at 5,799.9 tok/s prefill, but still
8.9% below the llama.cpp reference (6,369 tok/s) and 24.1% below the +20% target
(7,642.8 tok/s).

---

## 4. Inkling2 / Neutrino-2 forward path — full kernel trace

`inkling_forward_chunk` at line 17896. This is the Neutrino-2 path.

### Loop architecture

Neutrino-2 has 24 layers, but layers 6–17 loop 3 times (visits = 24 + 12×2 = 48
total layer visits). Each visit is one attention + MoE pass.

```
inkling_forward_chunk(ids, pos0):
│
├── Embedding + norm
│   lookup_rows_dequant(*ink_tok_embd, ids, x_buf)
│   rmsnorm_rows_f32(x, ink_tok_norm, T, H, eps, state[0])
│
├── VISIT LOOP (vi = 0 .. ink_visits.size()-1):
│   For each visit v (layer = v.layer, pass = v.pass):
│   │
│   ├── Loop control (if v.core && v.layer == loop_start):
│   │   ├── Pass 0: save prelude blocks
│   │   └── Pass > 0: restore bank slots (depth mixing)
│   │
│   ├── State management:
│   │   ├── control_inputs_kernel (loop control gates)
│   │   ├── shortconv_kernel (short convolution mixing)
│   │   └── mix_kernel (state mixing between visits)
│   │
│   ├── RMSNorm
│   │   rmsnorm_rows_f32(state[cur], ink_norm[layer], T, H, eps, ffn_normed)
│   │
│   ├── Attention
│   │   ├── route_kernel (router → expert IDs + weights)
│   │   ├── Full attention: attention_f32 / attention_rot_f32
│   │   │   (inkling2_ops.hip: attention_kernel / attention_rot_kernel)
│   │   ├── SWA (sliding window): attention with window param
│   │   ├── KV: kv_finalize_f16 / kv_finalize_rot
│   │   └── Control: control_apply_kernel
│   │
│   ├── MoE Expert Forward:
│   │   ├── ROUTE: route_kernel → route_topk → ink_route_ids_dev, ink_route_weights_dev
│   │   │
│   │   ├── TRELLIS PATH (if w.trellis_experts && ink_has_trellis && GPU):
│   │   │   Step 1: trellis_rotate_quant_f32(ffn_normed → tb_y_gu)
│   │   │     → trellis_rotate_quant_kernel<2304, 9>
│   │   │     (rotate R^T + quantize to int8, 256 threads/tile)
│   │   │   │
│   │   │   Step 2+3 (FUSED): trellis_mul_mat_id_tb_fused_silu
│   │   │     → trellis_mul_mat_id_tb_fused_silu_kernel
│   │   │     (gate_up matmul: decode tiles on-the-fly + DP4A + SiLU inline)
│   │   │     (grid: (EF, n_groups), one WG per row×expert-group)
│   │   │   │
│   │   │   Step 4: trellis_rotate_quant_f32(activation → tb_y_dn)
│   │   │     → trellis_rotate_quant_kernel<1152, 9>
│   │   │   │
│   │   │   Step 5+6 (FUSED): trellis_mul_mat_id_tb (down + scatter)
│   │   │     → trellis_mul_mat_id_tb_kernel
│   │   │     (down matmul + atomicAdd scatter into ink_moe_out)
│   │   │     (hipMemsetAsync zeros ink_moe_out first)
│   │   │
│   │   ├── STANDARD MoE PATH (non-trellis):
│   │   │   moe_group_routes → grouped_gate_up_silu → grouped_down → moe_scatter_add
│   │   │
│   │   └── CPU FALLBACK (ROCMINFER_CPU_BACKEND=1):
│   │       trellis_moe_matmul_host (AVX2 dot product)
│   │
│   ├── Down projection + residual
│   │   linear(*w.down_proj, ...) or trellis down
│   │   add_inplace_f32
│   │
│   └── History commit: history_commit_kernel
│
├── Output head
│   ├── Native-bit: nf_data path (if present)
│   └── Standard: linear(*output, ...) → argmax_rows_f32
│
└── argmax → next_token_id
```

### Trellis pipeline (final state: 4 kernel launches)

```
trellis_rotate_quant_kernel<2304,9>     ← rotate+quant input (shared)
         │
         ▼
trellis_mul_mat_id_tb_fused_silu_kernel ← gate_up + SiLU (fused)
         │                                 decodes tiles during DP4A
         ▼                                 never dequants to F32
trellis_rotate_quant_kernel<1152,9>     ← rotate+quant activation (per-route)
         │
         ▼
trellis_mul_mat_id_tb_kernel           ← down + scatter (fused atomicAdd)
```

### Neutrino-2 geometry

| Param | Value |
|---|---|
| H (hidden) | 2304 |
| EF (expert FF) | 1152 |
| E (experts) | 128 |
| TOPK (active) | 8 |
| Tile size | 576 floats (144×4) |
| Gate_up tiles | 4 (n_q=9) |
| Down tiles | 2 (n_q=9) |
| Layers | 24 (6–17 loop ×3 = 48 visits) |
| Codebook | 65536×4 int8 values |
| Scramble | `m ^= m>>8; m *= 0x88B5; m ^= m>>7; m *= 0xDB2D; m ^= m>>9` |

---

## 5. MoE path (Qwen3.5-35B / qwen35moe) — kernel trace

```
qwen35moe_forward_chunk(ids, pos0):
│
├── [Same attention path as dense — see §2]
│
├── MoE Expert Forward:
│   ├── Route: route_topk_f32 → route_topk_kernel
│   ├── Elbow routing (optional): host-side post-filter on route weights
│   ├── Group routes: moe_group_routes_f32 → moe_group_routes_kernel
│   │   (or moe_group_routes_window_kernel for windowed MoE)
│   ├── Sort: moe_sort_token_routes_i32 → moe_sort_token_routes_kernel
│   ├── Build device jobs: moe_build_device_jobs_f32 → moe_build_device_jobs_kernel
│   │
│   ├── Device-routed path (default):
│   │   ├── grouped_gate_up_geglu_i8_tiled_kernel (MXFP4/i8, tiled)
│   │   │   (V_PERM_B32 E2M1 LUT for MXFP4)
│   │   ├── grouped_down_i8_tiled_kernel
│   │   └── grouped_moe_reduce_kernel (scatter-add)
│   │
│   ├── Host-routed path (fallback, ROCMINFER_RDNA2_NO_DEV_ROUTE=1):
│   │   ├── H2D: route IDs → host
│   │   ├── Host: acquire experts from tiered cache
│   │   ├── grouped_gate_up_silu_kernel
│   │   ├── grouped_down kernel
│   │   └── moe_scatter_add_kernel
│   │
│   ├── FreeToken path (ROCMINFER_RDNA2_FREE_TOKEN=1):
│   │   ├── CPU MoE share: run_cpu_moe_share (std::async, overlaps with GPU)
│   │   ├── GPU routed experts: grouped_gate_up + grouped_down
│   │   ├── GPU shared expert: standard matmul
│   │   └── Merge: GPU routed → GPU shared → CPU add (same merge order = same IDs)
│   │
│   └── N-gram prefetch (ROCMINFER_RDNA2_MOE_PREFETCH=1):
│       Records active experts each step → prefetches into host tier next step
│       (disk read overlaps with GPU attention)
│
└── [Down projection + residual — same as dense]
```

### Tiered expert cache (WeightCache → TieredWeightCache)

```
Expert acquisition:
│
├── VRAM slot (hot tier): O(1) if resident
│   cache->acquire(tensor) → slot_ptr
│
├── Host RAM (warm tier): H2D copy on acquire
│   prefetch_experts_async → copy_stream → event → wait_layer_vram_prefetch
│
├── Disk (cold tier): file read → pinned → H2D
│   PrefillStager ring: async I/O workers → pinned ring → copy stream
│
└── Mira hot-set (ROCMINFER_RDNA2_HOT_SET=K):
    Per-layer top-K experts protected from eviction
```

---

## 6. Full HIP kernel catalog (146 kernels across 12 files)

### Core GEMM/matmul kernels (`ggml_ops.hip`)

| Kernel | Purpose | RDNA2 instruction |
|---|---|---|
| `matmul_q8_0_i8_mmq_kernel` | Q8_0 tiled GEMM (best prefill) | DP4A (v_dot4_i32_i8) |
| `matmul_q8_0_i8_prepacked_dense_kernel` | Q8_0 prepacked dense | DP4A |
| `matmul_q8_0_i8_x2_kernel` | Q8_0 dual-activation | DP4A |
| `matmul_dense_i8_kernel` | Generic int8 dense GEMM | DP4A |
| `matmul_i8_tiled_kernel` | Int8 tiled (32/64) | DP4A |
| `matmul_decode_kernel` | Single-token decode GEMV | VALU |
| `matmul_decode_multirow_kernel` | Multirow decode GEMV | VALU |
| `matmul_tile64x128_kernel` | 64×128 tiled GEMM | VALU |
| `matmul_tile64x128_f16_kernel` | 64×128 FP16-operand | fdot2 (v_dot2_f32_f16) |
| `matmul_smallrow_kernel` | Small-row GEMM | VALU |

### Attention kernels

| Kernel | Path |
|---|---|
| `attention_gqa_kernel` | Standard BF16 GQA |
| `attention_gqa_rot_kernel` | ROT4 quantized KV |
| `attention_gqa_prefill_kernel` | Prefill (multi-token) |
| `attention_gqa_rot_stream_chunk_kernel` | KV_HOST streaming (double-buffered) |
| `attention_gqa_paged_kernel` | Paged KV |
| `attention_gqa_kivi_kernel` | KIVI quantized KV |
| `attention_gqa_nvfp4_kernel` | NVFP4 KV |
| `attention_gqa_sink_kernel` | Attention with sinks |
| `attention_gqa_saw_kernel` | Sliding-window attention |

### MoE kernels

| Kernel | Purpose |
|---|---|
| `grouped_gate_up_geglu_i8_tiled_kernel` | Fused gate+up+GeGLU (MXFP4/i8) |
| `grouped_down_i8_tiled_kernel` | Grouped down projection |
| `grouped_moe_reduce_kernel` | Scatter-add reduction |
| `moe_group_routes_kernel` | Route grouping |
| `moe_sort_token_routes_kernel` | Token route sorting |
| `moe_build_device_jobs_kernel` | Device-side job building |
| `fused_gate_up_silu_kernel` | Fused gate+up+SiLU (non-MoE) |
| `fused_down_scatter_kernel` | Fused down+scatter |

### Trellis kernels (Neutrino-2)

| Kernel | Purpose |
|---|---|
| `trellis_rotate_quant_kernel<2304,9>` | Rotate+quant gate_up input |
| `trellis_rotate_quant_kernel<1152,9>` | Rotate+quant down input |
| `trellis_mul_mat_id_tb_kernel` | Tile decode + DP4A matmul + scatter |
| `trellis_mul_mat_id_tb_fused_silu_kernel` | Tile decode + DP4A + SiLU (fused) |

### KV store/load kernels

| Kernel | Format |
|---|---|
| `kv_store_kernel` / `row_store_bf16_kernel` | BF16 |
| `kv_store_rot_kernel` | ROT4/ROT8 |
| `kv_store_kivi_kernel` | KIVI (int8 + FP32 window) |
| `kv_store_paged_kernel` | Paged BF16 |
| `kv_store_nvfp4_kernel` | NVFP4 |

### Per-family kernels

| File | Kernels |
|---|---|
| `inkling2_ops.hip` | attention, attention_rot, route, shortconv, mix, control_apply, situ_mul, kv_finalize, history_commit |
| `qwen4_ops.hip` | attention_gqa_paged_rot, gate_mul, gated_norm_gate, gdn_chunk_prefill, gdn_controls |
| `hy4_ops.hip` | mla_attention, mla_absorb, engram_apply, expand_streams, ihc_collapse |
| `ds41_ops.hip` | attention_output, clamped_swiglu, compress |
| `dflash2_ops.hip` | attention, conv2, pack_features, selector_step, store_block_kv |
| `ds4_mtp_ops.hip` | add_stream_broadcast |
| `extra_ops.hip` | add_ape_rows, silu_inplace, softplus_beta_mul |

### Utility kernels

| Kernel | Purpose |
|---|---|
| `rmsnorm_kernel` | RMSNorm |
| `rope_kernel` / `rope_pos_dev_kernel` | Rotary position embedding |
| `silu_mul_kernel` | SiLU(gate)×up |
| `add_inplace_kernel` | Residual add |
| `argmax_rows_kernel` | Token sampling (greedy) |
| `gather_dequant_rows_kernel` | Embedding lookup |
| `quantize_x_i8_kernel` | Per-token int8 quantize (A8 path) |
| `prepack_q8_0_kernel` | Offline Q8_0 prepacking |
| `route_topk_kernel` | MoE top-K routing |
| `route_histogram_kernel` | Routing frequency histogram |

---

## 7. HIP optimization opportunities — what to fix

Ranked by expected impact on the Q8 GEMM bottleneck (94.22 ms / 512-token prompt).

### Priority 1: W4A8 GEMM via sdot4 (the RDNA2 kit proposal)

**Problem:** Q8_0 dense GEMM uses `v_dot4_i32_i8` (49.64 TOPS peak) but reads
Q8 weights (8 bits/element). The weights are actually Q4-class (4-bit codes +
6-bit scale per group of 32), so 50% of the read bandwidth is wasted unpacking
4-bit codes into 8-bit before the dot.

**Fix:** Implement W4A8 GEMM — widen 4-bit codes to int8 at register/LDS level,
then sdot4. Expected ~25-35 TOPS at W4A16 quality (2-2.5× over the current
13.8 TFLOPS effective). This is the single highest-impact kernel change.

**Architecture:**
```
codes fit [-8,7]  (Q4_0/Q4_K/Q3_K)  → sdot8 tier (v_dot8_i32_i4, 99.29 TOPS)
codes to ±127      (Q5_*/Q6_K/Q8_0)  → sdot4 tier (widen at staging)
```

**Status:** Design complete in the user's RDNA2 kit findings. Needs HSACO
compilation + exactness test + quality gate.

### Priority 2: Better tile scheduling for matmul_q8_0_i8_mmq

**Problem:** The best prefill kernel (`matmul_q8_0_i8_mmq_kernel`, tile64) reaches
5,799.9 tok/s but is still 8.9% below llama.cpp's 6,369. The gap is likely
tile scheduling and LDS reuse, not the dot instruction itself.

**Fix:** Profile with `--trace` to find which tiles have low occupancy. The
current tile64 may not be optimal for all K dimensions. Consider:
- Group-M swizzle (from bloodplugs audit) for better LDS bank conflict avoidance
- Issue-slot decomposition to maximize VALU utilization
- ds_read_b128 for coalesced 128-byte loads

### Priority 3: Decode GEMV coalescing

**Problem:** Decode (T=1) uses `matmul_decode_kernel` which was measured at
221 tok/s for Llama-3.2-1B. The target is 163.13 tok/s (+50% over llama.cpp's
108.75), which ROCmInfer exceeds, but the absolute decode rate is memory-bound
(weight streaming). The GEMV reads weights non-coalesced.

**Fix:** Ensure weight rows are laid out for sequential VRAM access. The
prepacked Q8_0 path helps but isn't used for decode (T=1 skips prepack).
Consider a decode-specific prepack that stores weights in row-major order
for single-token GEMV coalescing.

### Priority 4: Fused mega-kernel for MoE

**Problem:** The MoE path launches 4-6 kernels per layer:
route → group_routes → sort → build_jobs → grouped_gate_up → grouped_down → reduce.

**Fix:** Fuse into 1-2 kernels (MonoMoE-style). The trellis path already
achieved 4 launches (fused SiLU + fused scatter); apply the same to the
standard MoE path.

### Priority 5: HipCUB for argmax/reduction

**Problem:** `argmax_rows_kernel` is a custom reduction. HipCUB (from
rocm-libraries-1031) provides optimized device-level reductions that may be
faster, especially for large vocabulary sizes (128K+).

**Fix:** Replace `argmax_rows_kernel` with hipCUB::DeviceReduce for the
argmax over logits. Low effort, potential 10-20% improvement on the sampling
step.

### Priority 6: HIP graph for MoE decode

**Problem:** HIP graph capture (`ROCMINFER_RDNA2_GRAPH_CAPTURE=1`) exists for
dense decode but not for MoE decode (device-routed MoE has host dependencies
that prevent capture).

**Fix:** Make the device-routed MoE path fully device-side (no host sync for
route readback) so it can be graph-captured. The event-gated route readback
already overlaps; extending it to full graph capture would eliminate
~5-10µs/launch × 6 launches/layer × 40 layers = ~1.2-2.4ms/decode step.

---

## 8. Execution path summary — file/line reference

| Component | File | Line | Function |
|---|---|---|---|
| CLI entry | `tools/run.cpp` | 34 | `main()` |
| HTTP entry | `tools/serve.cpp` | 76 | `main()` |
| Engine API | `include/engine/engine.h` | 146 | `Rdna2Engine` |
| generate_tokens | `src/runtime/engine.cpp` | 1354 | `Rdna2Engine::generate_tokens` |
| Impl::generate_tokens | `src/runtime/gguf_runtime_impl.h` | 1154 | `Impl::generate_tokens` |
| Prefill loop | `src/runtime/gguf_runtime_impl.h` | 1205 | `forward_chunk("prefill")` |
| Decode loop | `src/runtime/gguf_runtime_impl.h` | 1237/1292 | `forward_chunk("decode")` |
| Family dispatch | `src/runtime/gguf_runtime_impl.h` | 23440 | switch on `family_kind(arch)` |
| Dense forward | `src/runtime/gguf_runtime_impl.h` | 12067 | `dense_forward_chunk` |
| Inkling2 forward | `src/runtime/gguf_runtime_impl.h` | 17896 | `inkling_forward_chunk` |
| Qwen35moe forward | `src/runtime/gguf_runtime_impl.h` | ~11115 | `qwen35moe_forward_chunk` |
| linear() dispatch | `src/runtime/gguf_runtime_impl.h` | 7705 | `linear()` |
| matmul_f32 dispatch | `src/ops/ggml_ops.hip` | (various) | `matmul_f32()` |
| Trellis dispatch | `src/runtime/gguf_runtime_impl.h` | 18177 | trellis expert path |
| KV_HOST attention | `src/runtime/gguf_runtime_impl.h` | 3522 | `RotHostKv::attention_layer` |
| Expert cache | `src/moe/tiered_weight_cache.h` | (various) | `TieredWeightCache` |
| Trace | `src/core/trace.cpp` | 207 | `trace_begin_kernel`/`trace_end_kernel` |
