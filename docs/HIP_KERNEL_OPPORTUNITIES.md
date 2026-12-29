# HIP Kernel Opportunities & N/A Paper Review

> **Purpose:** Deep review of the 34 "not applicable" papers for extractable runtime ideas,
> plus a trace of every HIP kernel in the codebase identifying what can be made faster.
> The core thesis: **chunks of data processed in specialized kernel variants ("extensions")
> should speed things up** — each data chunk (token batch, expert weight, KV position) gets
> routed to the kernel variant that is optimal for its characteristics.

---

## Part 1: N/A Paper Review — 5 Have Extractable Runtime Ideas

Of the 34 papers marked 🚫, 5 contain runtime-relevant concepts despite the paper itself
being training-only, wrong-hardware, or model-architecture. These are ideas we can extract
and implement as HIP kernels or runtime policies:

### 1.1 ExaGEMM (arXiv:2607.14622) — In-Register Bit-Packed GEMM 🎯 HIGH VALUE

**Why marked N/A:** Modelled on gem5 simulator, not measured on real silicon.

**Extractable idea:** Associative in-register 1/2/4-bit GEMM. Instead of decoding weights
to FP16 in LDS and doing FMA, keep weight bits packed in VGPRs (registers) and do bit-shift
extraction + FMA entirely in registers. **Eliminates LDS bottleneck for low-bit weights.**

**Why it matters for RDNA2:** LDS is 128 KB per CU and shared across 4 SIMDs. For 2-bit
weights, the weight tile is 4× smaller — but if we still stage it through LDS, we waste the
LDS bandwidth on dequant. ExaGEMM's insight: for very low bit-widths (1-2 bit), the decoded
weight is so small it fits in registers. We can do the entire GEMV without touching LDS.

**Concrete kernel:** `bitpacked_register_gemv_kernel<Type, Bits>` — pack N 2-bit weights
into a single `uint32_t` (16 weights per register), extract via bit-shift + scale, FMA into
accumulator. No LDS for weights at all. Only activations use LDS (and they're reused).

### 1.2 CascadeLUT (arXiv:2608.00720) — LUT Streaming 🎯 HIGH VALUE

**Why marked N/A:** FPGA-only implementation.

**Extractable idea:** LUT streaming for low-bit GEMM. Instead of storing the full LUT in
LDS (which is 128 KB and can't fit a large LUT), stream LUT entries on-demand: only the
entries needed for the current activation values are loaded. For ternary weights {-1,0,+1},
the LUT is tiny (3 entries per activation column), but for 4-bit weights it's 16 entries
per column — streaming avoids loading unused entries.

**Why it matters for RDNA2:** RDNA2 doesn't have PSHUFB (x86 LUT instruction), but it has
shared memory + `__builtin_amdgcn_mfma` + indexed LDS loads. A HIP LUT kernel stages the
LUT in LDS and does indexed lookups. The streaming variant loads only the active LUT rows.

**Concrete kernel:** `ternary_lut_gemv_kernel` — pack 8 ternary weights into 13 bits
(3^8 = 6561 < 2^13), use a 3-entry per-column LUT in LDS, do `__ldshared` lookups.

### 1.3 CoMoE (arXiv:2610.09424) — Host-Side Gate Computation 📋 MEDIUM VALUE

**Why marked N/A:** Multi-card only (host routes between multiple GPUs).

**Extractable idea:** Compute the MoE gate (router) on the CPU/host while the GPU processes
the previous layer's attention. The gate is a small GEMV (hidden × n_experts) that is
compute-cheap but latency-sensitive. Moving it to the CPU overlaps it with GPU attention,
hiding its latency entirely.

**Why it matters for single-GPU RDNA2:** Even on a single GPU, the gate GEMV is a small
kernel launch that serializes with attention. If the CPU computes the gate (using the
existing `dot_stored_row` AVX2 kernel) while the GPU does attention, the gate latency is
hidden. The routing decision arrives before the expert GEMM needs it.

**Concrete implementation:** Runtime policy `ROCMINFER_RDNA2_HOST_GATE=1` — computes the
gate matmul on CPU (AVX2), transfers routing decisions to GPU while attention runs.

### 1.4 H-Spec (arXiv:2609.24197) — Drafter-KV-Free Speculation 📋 MEDIUM VALUE

**Why marked N/A:** Hybrid Mamba model needed.

**Extractable idea:** The draft model in speculative decoding doesn't need to maintain its
own KV cache — it can predict the next token from the target model's KV + the draft token
embeddings alone. This eliminates the memory and compute overhead of a separate draft KV
cache, which is significant for long contexts.

**Why it matters for RDNA2:** Our MTP drafter maintains a separate KV cache. If we eliminate
it, we save VRAM (critical for 8 GB cards) and reduce the draft forward pass to just an
embedding lookup + a few weight multiplies (no attention in the drafter).

**Concrete implementation:** Runtime policy `ROCMINFER_RDNA2_DRAFTER_KV_FREE=1` — the
drafter uses a simple n-gram + embedding-only model, no KV attention.

### 1.5 BitMTP (arXiv:2610.28500) — Bit-Packed Joint NTP+MTP 📋 MEDIUM VALUE

**Why marked N/A:** Low-bit backbone needed.

**Extractable idea:** Joint next-token-prediction (NTP) + multi-token-prediction (MTP) with
bit-packed weights. The MTP head shares the backbone's weight memory at low precision,
reducing the memory overhead of the draft head. The key: the MTP head can run at 2-bit
precision because it only needs to produce approximate draft tokens (the target verifies).

**Why it matters for RDNA2:** Our MTP head uses full-precision weights. Running it at 2-bit
would cut its memory footprint by 8× and its compute by 4× (via the bit-packed GEMV kernel
from §1.1), making speculation nearly free.

**Concrete implementation:** Runtime policy `ROCMINFER_RDNA2_BITMTP=1` — MTP head weights
quantized to 2-bit, runs through the bitpacked_register_gemv kernel.

---

## Part 2: HIP Kernel Landscape — What Exists and What's Missing

### 2.1 Current Kernel Inventory

| Category | Kernels | Key Types | Tile Sizes |
|---|---|---|---|
| Decode GEMV | `matmul_decode_kernel` | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4, Q4_K, Q5_K, Q6_K | NT={1,2,4,6,8}, SK={1,4} |
| Multirow decode | `matmul_decode_multirow_kernel` | Q5_K, Q6_K | NT={2,3} |
| Multirow NT | `matmul_decode_multirow_nt_kernel` | Block256 types | NT={1,2,4,6,8} |
| Prefill tiled | `matmul_tile64x128_f16` | FP16-operand V_DOT2 | TOKS={16,32,64,128} |
| MoE gate/up | `grouped_gate_up_r2_kernel` | Q8_0, IQ4_NL, etc. | 2×2 register tiles |
| MoE down | `grouped_down_r2_kernel` | same | 2×2 register tiles |
| MoE i8 tiled | `grouped_gate_up_i8_tiled_kernel` | INT8 | 64-row tiles |
| MoE reduce | `grouped_moe_reduce_add_window_kernel` | — | windowed |
| Attention decode | `attention_gqa_kernel` | BF16 | 4 warps, 128 threads |
| Attention prefill | `attention_gqa_prefill_kernel` | BF16 | 256 threads, BK=8 |
| Attention sink | `attention_gqa_sink_kernel` | BF16 | 32 threads |
| Attention grouped | `attention_gqa_grouped_kernel` | INT8 | 1024 threads |
| KV store (quant) | `kv_store_rot`, `kv_store_nvfp4`, `kv_store_saw`, `kv_store_kvlinc`, `kv_store_kivi` | ROT, NVFP4, SAW, KV-LinC, KIVI | per-head |
| Attention (quant) | `attention_gqa_rot`, `attention_gqa_nvfp4`, `attention_gqa_saw`, `attention_gqa_kvlinc`, `attention_gqa_kivi` | matching | per-head |
| MLA | `launch_mla_absorb_block32` | Block32 | block-32 |
| MonoMoE | `monomoe_fused_forward_f32` | type-dispatched | 3-stage fused |

### 2.2 The #1 Opportunity: V_DOT2_F32_F16 in Attention

**Status:** `__builtin_amdgcn_fdot2` (V_DOT2_F32_F16) is used in:
- ✅ Prefill tiled GEMM (`matmul_tile64x128_f16`) — 2.06× FP32 FMA rate
- ✅ MoE gate/up/down kernels (`grouped_gate_up_r2_kernel`, `grouped_down_r2_kernel`)
- ❌ **Attention QK dot product** — still uses `fmaf(qreg[r], bf16_to_f32(krow[d]), dot)`

**The problem:** The decode attention kernel (`attention_gqa_kernel`) loads BF16 K cache,
converts each element to FP32 (`bf16_to_f32`), then does FP32 FMA. This wastes the V_DOT2
instruction that can do 2 BF16 multiplies + accumulate in one cycle at 2× the FP32 rate.

**The fix:** Store Q in FP16 (or BF16 packed as FP16), load K as raw BF16, use
`__builtin_amdgcn_fdot2(qpair, kpair, acc, false)` to compute the QK dot product. This
halves the instruction count for the QK phase of attention.

**Expected impact:** Decode attention is ~30% of decode time for long contexts. 2× on the
QK dot (which is ~50% of attention) → ~15% decode speedup for long contexts.

### 2.3 Opportunity Matrix: New Kernels by Category

| Kernel | Priority | Expected Speedup | Complexity | Depends On |
|---|---|---|---|---|
| `attention_bf16_dot2_kernel` | P0 | 1.5-2× QK | Low | Existing attention structure |
| `bitpacked_register_gemv` | P1 | 2-4× for 2-bit | Medium | New weight format |
| `ternary_lut_gemv_kernel` | P1 | 1.5× for ternary | Medium | BITCOS format |
| `stream_k_matmul_kernel` | P1 | 1.3× for MoE | Medium | Atomic counter |
| `fused_attn_gate_expert_megakernel` | P2 | 1.4× (1 launch) | High | MonoMoE + attention |
| `async_double_buffer_attn` | P2 | 1.2× latency hide | Medium | `__builtin_amdgcn_ds_*` |
| `split_bf16_kv_dot2_attention` | P2 | 2× for long ctx | Medium | dot2 + split-K |
| `host_gate_overlap` | P2 | hide gate latency | Low | CPU AVX2 gate |
| `moe_expert_stream_kernel` | P3 | hide SSD reads | High | NvmePagedTier |

---

## Part 3: The "Extensions" Thesis — Specialized Kernel Dispatch

The user's core idea — **chunks of data processed in different extensions should speed
things up** — maps to **specialized kernel dispatch**: each chunk of data (token batch,
expert weight set, KV position range) is routed to the kernel variant that is optimal
for its specific characteristics.

### 3.1 Current Dispatch (What Already Works)

The codebase already has a sophisticated dispatch system:

1. **Type dispatch:** `launch_matmul_type<Type>` instantiates 14 quant types (Q4_0 through
   F32), each with type-specific dequant logic. Template specialization means the compiler
   generates a separate kernel binary for each type.

2. **Shape dispatch:** `launch_matmul_type` selects between decode (M≤16), multirow NT
   (M=1-8, Block256), tiled prefill (M>16), and smallrow paths based on `tokens` and `rows`.

3. **Tile size dispatch:** Decode kernels are instantiated with NT={1,2,4,6,8} and SK={1,4},
   picking the tile that fills the GPU best for the batch size.

4. **Attention dispatch:** Separate kernels for decode (single-token, 4 warps), prefill
   (multi-token, 256 threads, BK=8), sink (32 threads), grouped (1024 threads), and each
   KV quant format (ROT, NVFP4, SAW, KV-LinC, KIVI).

This already implements the "extensions" idea for **data type** and **batch shape**.

### 3.2 Missing Dispatch Dimensions (What We Should Add)

The dispatch is missing several chunk-characteristic dimensions:

#### A. KV Temperature Dispatch (hot/warm/cold/cached)

Currently, attention treats all KV positions identically. But KV positions have different
"temperatures":
- **Hot:** last 512 positions, in VRAM L2 cache (full precision BF16)
- **Warm:** 512-4096 positions, in VRAM but not L2 (still BF16)
- **Cold:** 4096+ positions, paged to host RAM (BF16 or quantized)
- **Frozen:** evicted to SSD (quantized, needs async prefetch)

Each temperature has a different optimal attention kernel:
- Hot → `attention_bf16_dot2_kernel` (fast, L2-cached, dot2)
- Warm → `attention_bf16_split_kernel` (split-K, streaming)
- Cold → `attention_rot_stream_kernel` (already exists, quantized)
- Frozen → `attention_prefetch_wait_kernel` (async, double-buffered)

**Implementation:** The HiSparse state machine already classifies positions. We need a
dispatch wrapper that splits the attention range by temperature and launches the right
kernel for each chunk.

#### B. Expert Weight Precision Dispatch

MoE experts have different optimal kernels based on their weight precision:
- **INT8 experts** → `grouped_gate_up_i8_tiled_kernel` (already exists)
- **Q4_0 experts** → `grouped_gate_up_r2_kernel` (already exists)
- **2-bit experts** → `bitpacked_register_gemv_kernel` (NEW)
- **Ternary experts** → `ternary_lut_gemv_kernel` (NEW)

The DuoRate/GAMMA state machines already allocate different bits per layer. We need the
dispatch to route each expert to the kernel matching its allocated precision.

#### C. Token Difficulty Dispatch

The WIDE state machine classifies tokens as "easy" (low gate entropy) or "hard" (high
entropy). Easy tokens need fewer experts; hard tokens need more. Currently all tokens get
the same top-K. With difficulty dispatch:
- Easy tokens → `grouped_gate_up_kernel` with top-K=1 (1 expert)
- Hard tokens → `grouped_gate_up_kernel` with top-K=8 (8 experts)

This requires per-token routing, which the MoE infrastructure already supports (per-token
route_ids). The dispatch just needs to split tokens by difficulty and launch separate
kernels.

#### D. Phase Dispatch (prefill/decode/warmup/steady)

The TransitionDispatch state machine already classifies phases. We need kernels specialized
for each phase:
- Prefill → tiled GEMM (compute-bound, dot2)
- Decode warmup → multirow decode (KV loading, cache miss heavy)
- Decode steady → single-row decode (hot cache, minimal latency)
- Decode long → CPU offload attention (KV overflowed to RAM)

### 3.3 The Chunked Parallelism Model

The deeper insight: **different chunks can run in parallel on different parts of the GPU**.

On RDNA2 gfx1031, the GPU has 40 CUs, each with 4 SIMDs (160 SIMDs total). Each SIMD can
run a different kernel. Currently, all kernels are launched one at a time on the same
stream, so only one kernel runs at a time.

With **chunked parallelism**, we split the work into independent chunks and launch them on
**separate HIP streams** that run simultaneously:

```
Stream 0: attention for hot KV positions (BF16 dot2, 20 CUs)
Stream 1: attention for cold KV positions (quantized stream, 12 CUs)
Stream 2: MoE gate computation (small GEMV, 4 CUs)
Stream 3: expert weight prefetch (DMA, 4 CUs)
```

This requires:
1. Multiple HIP streams (the runtime already supports this via `Stream` class)
2. Work partitioning across CUs (via `__attribute__((launch_bounds))` + grid sizing)
3. Independent output buffers that are reduced at the end

**For attention:** Split the KV range into hot (VRAM) and cold (host) chunks. The hot chunk
runs the fast BF16 dot2 kernel on most CUs. The cold chunk runs the quantized streaming
kernel on fewer CUs. Results are combined via the online softmax merge (already implemented
in `attention_gqa_rot_split_finalize_kernel`).

**For MoE:** Split experts by precision. INT8 experts run on one stream, 2-bit experts on
another. The reduce kernel combines them. Since different experts have different compute
density, this balances load better than running them all on one stream.

---

## Part 4: Concrete New HIP Kernels

### 4.1 attention_bf16_dot2_kernel — P0, Highest Impact

```hip
// QK dot product using V_DOT2_F32_F16 instead of FP32 FMA.
// Packs Q and K into FP16 pairs, issues __builtin_amdgcn_fdot2.
// 2× throughput on the QK phase of attention.
__launch_bounds__(128) __global__ void attention_gqa_bf16_dot2_kernel(
    const float* __restrict__ q,         // Q in FP32
    const __bf16* __restrict__ k_cache,  // K in BF16 (native, no conversion)
    const __bf16* __restrict__ v_cache,  // V in BF16
    int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim,
    float* __restrict__ out, float score_scale,
    int window, int cache_rows);
```

**Key change:** Instead of `fmaf(qreg[r], bf16_to_f32(krow[d]), dot)`, pack Q+K into FP16
pairs and do `__builtin_amdgcn_fdot2(qpair, kpair, acc, false)`. This does 2 multiplies per
instruction instead of 1.

### 4.2 bitpacked_register_gemv_kernel — P1, For 2-bit Weights

```hip
// In-register 2-bit GEMV: weights packed 16-per-uint32, no LDS for weights.
// Each thread processes 16 weight rows × K columns, all in VGPRs.
// Extract: weight = ((packed >> (2*slot)) & 3) - 1.5;  // maps {0,1,2,3}→{-1.5,-0.5,0.5,1.5}
__launch_bounds__(256) __global__ void bitpacked_gemv_2bit_kernel(
    const uint32_t* __restrict__ w_packed,  // [rows/16][k] packed 2-bit
    const float* __restrict__ scales,        // [rows] per-row scale
    const float* __restrict__ x,             // [tokens][k]
    int rows, int k, int tokens,
    float* __restrict__ out);
```

**Key insight:** For 2-bit weights, 16 weights fit in one `uint32_t` register. A 4096×4096
weight matrix is only 4 MB packed (vs 16 MB at FP16). The entire weight row for one thread's
16 output rows fits in ~256 registers — well within RDNA2's 256 VGPR limit. No LDS needed.

### 4.3 ternary_lut_gemv_kernel — P1, For Ternary (BITCOS) Weights

```hip
// Ternary {-1,0,+1} weight GEMV via shared-memory LUT.
// Packs 8 ternary values into 13 bits. LUT[3] per activation column.
__launch_bounds__(256) __global__ void ternary_lut_gemv_kernel(
    const uint16_t* __restrict__ w_packed,  // [rows][k/8] packed ternary (13-bit groups)
    const float* __restrict__ x,             // [tokens][k]
    int rows, int k, int tokens,
    float* __restrict__ out);
// LDS: __shared__ float lut[3][k_block];  // 3 entries per column
// Per weight group: decode 8 ternary values, LUT-lookup partial products, accumulate
```

### 4.4 stream_k_matmul_kernel — P1, For Irregular MoE Shapes

```hip
// Stream-K matmul: workgroups claim atomic work items from a global counter.
// Balances load when expert sizes are irregular (some experts get more tokens).
__launch_bounds__(256) __global__ void stream_k_matmul_kernel(
    const uint8_t* __restrict__ w, int rows, int k,
    const float* __restrict__ x, int tokens,
    float* __restrict__ out,
    int* __restrict__ work_counter,  // atomic global counter
    float* __restrict__ splitk_out);  // partial outputs, reduced later
```

### 4.5 fused_attn_gate_expert_megakernel — P2, Single-Launch MoE Layer

```hip
// Fuses attention + gate + expert GEMM + reduce into ONE kernel launch.
// Each workgroup processes one token through the full pipeline.
// Eliminates 4 intermediate global memory round-trips.
__launch_bounds__(256) __global__ void fused_attn_moe_megakernel(
    // attention inputs
    const float* q, const __bf16* k_cache, const __bf16* v_cache,
    // gate inputs
    const void* gate_w, const void* up_w, const void* down_w,
    // routing
    const int* route_ids, const float* route_weights,
    // dimensions
    int head_dim, int hidden, int inter, int n_experts, int topk,
    // output
    float* __restrict__ out);
```

### 4.6 async_double_buffer_attention — P2, Latency Hiding

```hip
// Double-buffered attention: while computing attention for chunk N,
// prefetch K/V for chunk N+1 into a second LDS buffer.
// Uses __builtin_amdgcn_ds_copy_* for async LDS staging.
__launch_bounds__(128) __global__ void attention_gqa_async_doublebuf_kernel(
    const float* q, const __bf16* k_cache, const __bf16* v_cache,
    int tokens, int pos0, int head_dim,
    float* out, float score_scale);
// __shared__ __bf16 kv_buf[2][CHUNK_SIZE][head_dim];  // double buffer
// Stage 0: async load chunk 0 into buf[0]
// Loop: compute buf[N] while async-loading buf[N+1]
```

---

## Part 5: Summary — What to Build First

### Immediate (P0) — Biggest Bang for Buck
1. **`attention_gqa_bf16_dot2_kernel`** — Use V_DOT2_F32_F16 for QK dot. ~2× on QK phase.
   This is the single highest-impact kernel change. The instruction exists, is proven in
   the GEMM path, and just hasn't been applied to attention yet.

### Near-Term (P1) — New Weight Formats
2. **`bitpacked_register_gemv_2bit_kernel`** — In-register 2-bit GEMV (ExaGEMM concept).
   Enables FORGE/DropByDrop/BITCOS weight formats at full speed.
3. **`ternary_lut_gemv_kernel`** — LUT-based ternary GEMV (CascadeLUT concept).
   Enables BITCOS ternary weights on GPU.
4. **`stream_k_matmul_kernel`** — Load-balanced MoE GEMM for irregular expert sizes.

### Medium-Term (P2) — Fusion & Overlap
5. **`fused_attn_moe_megakernel`** — Single-launch MoE layer (extends MonoMoE).
6. **`async_double_buffer_attention`** — Hide KV load latency.
7. **Host-side gate overlap** — CPU computes gate while GPU does attention (CoMoE concept).
8. **Multi-stream chunk dispatch** — Hot/cold KV chunks on separate streams.

### Long-Term (P3) — Architecture
9. **`moe_expert_stream_kernel`** — Expert GEMM overlapped with SSD weight prefetch.
10. **Per-token difficulty dispatch** — Easy tokens get top-K=1, hard tokens get top-K=8.

---

*Analysis traces `src/ops/ggml_ops.hip` (20,785 lines), `src/runtime/gguf_runtime_impl.h`,
and the 34 N/A papers from `docs/CONSOLIDATED_PAPER_ANALYSIS.md`. All kernel signatures are
designed for RDNA2 gfx1031 (40 CUs, 128 KB LDS/CU, V_DOT2_F32_F16 support).*
