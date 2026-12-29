# Performance Enhancement Methodology — HIP and CPU

> **Purpose:** systematic optimization methodology for the HIP (GPU/RDNA2) and CPU (Zen3 AVX2)
> backends. This is the decision framework for "how do I make kernel X faster?" — from
> measurement through ISA selection to validation.

---

## Part A: HIP (GPU) Performance Methodology

### A1. Measurement first — never optimize without a trace

**Rule:** Every optimization starts with a measured trace and ends with a measured comparison.
No "I think this will be faster."

```powershell
# Step 1: Section timers (coarse — where is time spent?)
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"

# Step 2: Full kernel trace (fine — which kernel, how many bytes, how many ms?)
$env:ROCMINFER_RDNA2_TRACE = "1"
# → %TEMP%\rocminfer_trace.jsonl: {kernel, grid, block, bytes_read, bytes_written, device_ms}

# Step 3: Cache debug (is the WeightCache hitting or missing?)
$env:ROCMINFER_RDNA2_CACHE_DEBUG = "1"

# Step 4: Kernel bench harness (isolated kernel timing — no model needed)
.\build\bin\rocminfer_bench_kernel --kernel all --json
```

**The three questions every trace answers:**

1. **Is wall time ≈ device kernel time?** → Kernel-bound. Go to A2 (kernel optimization).
2. **Is wall time >> device kernel time?** → Host-coupled. Go to A3 (host coupling).
3. **Is bandwidth ≈ peak (256 GB/s for gfx1031)?** → At the wall. Go to A4 (ISA acceleration).

### A2. Kernel optimization decision tree

```
Kernel is slow. Is it bandwidth-bound or compute-bound?
│
├─ Compute-bound (TFLOPS/TOPS << peak)
│  ├─ Is it a dot-product GEMM? → Use V_DOT4/V_DOT8/V_DOT2 (A4)
│  ├─ Is it elementwise (norm, silu, rope)? → Use V_PK_FMA_F16 packed (A5)
│  └─ Is it reduction? → Use wave-level reduce (ds_swizzle, dpp) (A6)
│
├─ Bandwidth-bound (GB/s ≈ peak)
│  ├─ Are reads coalesced? → Fix access pattern (A7)
│  ├─ Is LDS used for reuse? → Tile into shared memory (A8)
│  └─ Is launch overhead dominant? → Batch launches (A9)
│
└─ Latency-bound (low occupancy, high stall)
   ├─ Register pressure? → __launch_bounds__ + spill tuning (A10)
   ├─ Memory latency? → Prefetch with ds_read2 / v_accvgpr (A11)
   └─ Branch divergence? → Remove per-lane conditionals (A12)
```

### A3. Host coupling elimination

The GPU is idle during D2H transfers, syncs, and host-side computation. Eliminate each:

| Stall source | Fix | Env switch |
| --- | --- | --- |
| D2H route readback | Device-side routing (`route_histogram_i32`) | `ROCMINFER_RDNA2_DEVICE_MOE=1` |
| `stream.synchronize()` | Remove sync — use events or async staging | — |
| Host-side grouping | Device-side sort + group (`moe_group_routes_f32`) | `ROCMINFER_RDNA2_DEVICE_MOE=1` |
| H2D expert staging | Keep experts resident (FATE/SAKI prefetch) | `ROCMINFER_RDNA2_FATE_PREFETCH=1`, `_SAKI=1` |
| Cold expert load | Predictive prefetch from historical routing | `ROCMINFER_RDNA2_SAKI=1` |

**WDDM constraint:** On Windows (WDDM), there is **no copy/compute overlap** — the GPU
serializes all work. This means host coupling is even more expensive on Windows than on Linux.
Device-side routing is mandatory for acceptable decode performance on Windows.

### A4. ISA acceleration — the RDNA2 dot-product instructions

gfx1031 (RX 6700 XT / RX 6600) has three hardware dot-product instructions:

| Instruction | Operation | Peak | Speedup | When to use |
| --- | --- | --- | --- | --- |
| `V_DOT4_I32_I8` | 4× INT8 → INT32 | 49.64 TOPS | 4.39× | Q8_0 GEMM, A8 activations, W4A8 MoE |
| `V_DOT8_I32_I4` | 8× INT4 → INT32 | 99.29 TOPS | 8.59× | INT4 weights (lossy A4 policy — needs oracle) |
| `V_DOT2_F32_F16` | 2× FP16 → FP32 | 24.82 TFLOPS | 2.06× | FP16/BF16 GEMM, attention QK/PV |

**Currently used:** `V_DOT4_I32_I8` in dense A8 path only. `V_DOT2_F32_F16` in ternary
kernels. **NOT used** in grouped MoE — this is the biggest opportunity.

**How to add V_DOT4 to a kernel:**
```cpp
// 1. Ensure inputs are INT8 (quantize activations to A8)
// 2. Use __builtin_amdgcn_dot4 or the hip intrinsics:
int acc = 0;
acc = __builtin_amdgcn_dot4(a_int4x8, b_int4x8, acc);  // 4 INT8 dots in 1 instruction
// 3. Accumulate in INT32 (exact), convert to FP32 only at the end
```

**Validation:** Must check output parity against the FP32 reference. A8 activations change
some token IDs (greedy decoding diverges). Use the oracle/ID-gate pattern:
1. Run A8 and A16 paths in parallel for the first N tokens.
2. If IDs match → A8 is safe for this model. If they diverge → fall back to A16.

### A5. Packed FP16 elementwise — `V_PK_FMA_F16`

For elementwise operations (RMSNorm, SiLU, RoPE, softmax epilogue), use packed FP16 FMA:

```cpp
// Instead of: out[i] = gate[i] * up[i];  (1 FLOP/cycle)
// Use:        v_pk_fma_f16 — 2 FP16 FMA per cycle
```

**Constraint:** Only safe for non-contract math. RMSNorm variance, softmax max, attention
scores MUST stay FP32 (per the RDNA2 function table). Only the epilogue (multiply by weight,
residual add) can use packed FP16.

### A6. Wave-level reduction

Use `ds_swizzle_b32` and DPP (data parallel primitives) for reductions instead of shared
memory + atomic:

```cpp
// Warp-level reduce using shuffle (lowers to ds_swizzle):
float val = my_value;
for (int off = 16; off >= 1; off >>= 1)
    val += __shfl_xor(val, off, 32);
// This is 5 instructions vs 32+ for shared-memory reduce.
```

Already used in `route_sigmoid_topk_kernel`. Extend to MoE reduction and attention softmax.

### A7. Memory coalescing

gfx1031 has 256-byte memory transactions. A wave of 64 threads reading consecutive 4-byte
floats = 256 bytes = 1 transaction (coalesced). Reading strided = 64 transactions (12.5%
efficiency).

**Check:** Use the trace `bytes_read` vs `device_ms`. If `bytes_read / device_ms << 256 GB/s`
but the kernel is bandwidth-bound, the access pattern is strided.

**Fix:** Reorder weight layouts. Q8_0 blocks should be contiguous in the K dimension. Expert
weights should be laid out as `[expert, route_slot, K_block]` not `[K_block, expert, route_slot]`.

### A8. LDS tiling

Shared memory (LDS) is 64 KB per CU on gfx1031, ~10 TB/s bandwidth. Use it to reuse loaded data:

```
Without LDS: each thread loads its own weight tile → N loads
With LDS:    one wave loads a tile to LDS, all threads read from LDS → N/64 loads
```

**Pattern:** Already used in `matmul_q8_mmq_kernel` (272-byte padded strides). Extend to
grouped MoE: tile the activation across expert routes so the activation is loaded once per
wave, not once per expert.

### A9. Launch batching

Each HIP kernel launch has ~5–10µs overhead. With 48 layers × 8 routes × 2 GEMMs = 768
launches per decode token, that's 3.8–7.7ms of pure launch overhead.

**Fix:** Batch multiple expert GEMMs into a single launch. The grouped MoE kernel already
supports a route-index dimension — extend it to process multiple experts in one launch.

### A10. Register pressure and occupancy

RDNA2 has 256 registers per wave. High register usage → low occupancy → latency stalls.

```cpp
__launch_bounds__(256, 2)  // 256 threads, 2 waves per CU → forces register budget
```

**Tuning:** Use `amdgpu_waves_per_eu` attribute. Start at 2 waves/CU, measure, adjust.
If spilling occurs (register pressure > 256), the compiler writes to VRAM — catastrophic.

### A11. Memory prefetch

Use `ds_read2_b32` (two reads in one instruction) and `v_accvgpr` (accumulator VGPRs) to
hide memory latency:

```cpp
// Prefetch next iteration's data while computing current:
__local float tile_next[...];
ds_read2_b32(tile_next, addr_next);  // async load
// ... compute on current tile ...
// tile_next is now ready
```

### A12. Branch divergence

If threads in a wave take different branches, the wave executes BOTH branches serially.
This is 2× slower.

**Fix:** Remove `if` conditions inside kernels. Use predication (multiply by a mask) instead
of branching. For MoE, sort routes so all tokens for one expert are contiguous — then the
kernel has no per-token expert branch.

---

## Part B: CPU (Zen3 AVX2) Performance Methodology

### B1. The CPU performance equation

```
CPU throughput = (FMA throughput) × (cache hit rate) × (quantization density)
```

- **FMA throughput:** Zen3 has 2× 256-bit FMA units → 16 FP32 FLOP/cycle, 32 FP16 FLOP/cycle.
  At 3.7 GHz: 59.2 GFLOPS FP32, 118.4 GFLOPS FP16.
- **Cache hit rate:** L1 = 32 KB/core, L2 = 512 KB/core, L3 = 32 MB (shared). Weight matrices
  are >> L3 → L2/L1 reuse is critical.
- **Quantization density:** Q4_0 = 4 bits/weight → 8× density vs FP32. Q8_0 = 8 bits → 4×.
  More density = fewer cache misses = higher throughput.

**Rule:** The CPU backend must KEEP QUANTS. Never fully dequantize weight matrices to FP32.
Use `dot_stored_row()` which computes the dot product directly on quantized data via AVX2.

### B2. CPU kernel optimization decision tree

```
CPU kernel is slow. Where is the bottleneck?
│
├─ Compute-bound (FMA throughput saturated)
│  ├─ Using FP32? → Switch to quantized dot (Q4_0 = 8× density) (B3)
│  ├─ Already quantized? → Check AVX2 intrinsic usage (B4)
│  └─ MoE routing? → Cache routing decisions across tokens (B5)
│
├─ Memory-bound (cache misses dominant)
│  ├─ Weight >> L3? → Stream weights in tiles, never full dequant (B6)
│  ├─ Activation reused? → Tile activation across experts (B7)
│  └─ KV cache thrashing? → LRU eviction + prefetch (B8)
│
└─ Dispatch-bound (function call overhead)
   ├─ Per-token switch? → Cache type dispatch at model load (B9)
   └─ Per-expert loop? → Batch experts, amortize activation load (B10)
```

### B3. Quantized dot products — `dot_stored_row()`

The core CPU kernel. For each GGUF quant type, it computes `sum(weight[i] * x[i])` directly
on quantized data without dequantizing the full row:

```cpp
// Q8_0: 32 weights per block, 2-byte scale + 32 int8 quants = 34 bytes/block
// AVX2: 4 blocks per iteration (128 weights) using _mm256_maddubs + _mm256_add_epi32
float dot_stored_row_q8_0(const uint8_t* row, const float* x, int k) {
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < k; i += 128) {
        // Load 4 blocks (4 scales + 128 int8 weights)
        // Dequant: weight = scale * int8
        // Dot: sum(weight * x) via _mm256_maddubs_epi16 → _mm256_madd_epi16
        // Accumulate in INT32 (exact), convert to FP32 at end
    }
    return _mm256_cvtsi256_ps32(acc);  // horizontal sum + convert
}
```

**Key:** The activation `x` is FP32 (dequantized once), but the weights stay quantized.
This gives 4× (Q8_0) to 8× (Q4_0) cache density vs FP32 weights.

**Currently supported:** Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, IQ3_XXS, IQ4_XS, TQ2_0,
BF16, F16. All with AVX2 intrinsics, 4.8–10.6× over scalar.

### B4. AVX2 intrinsic audit

For each quant type, verify the optimal intrinsic is used:

| Operation | Scalar | AVX2 | Speedup |
| --- | --- | --- | --- |
| INT8 multiply-add | 1 op/cycle | `_mm256_maddubs` (16 ops) | 16× |
| INT16 multiply-add | 1 op/cycle | `_mm256_madd_epi16` (8 ops) | 8× |
| FP32 FMA | 1 op/cycle | `_mm256_fmadd_ps` (8 ops) | 8× |
| Gather (strided load) | N loads | `_mm256_i32gather_ps` | ~3× |
| Byte shuffle (LUT) | 32 ops | `_mm256_shuffle_epi8` | 32× |

**Check:** Run `.\build\bin\rocminfer_bench_kernel --kernel cpu_dot_q8 --json` to measure
the actual AVX2 throughput. Compare to the theoretical peak (59.2 GFLOPS for FP32 FMA).

### B5. MoE routing cache

In MoE, the routing decision (which experts, which weights) is computed once per token but
used for all layers. Currently, routing is recomputed per layer in some paths.

**Fix:** Cache the routing decision for the token's lifetime. The `moe_swiglu_host()` function
should receive pre-computed route indices, not recompute them.

### B6. Weight tiling (never full dequant)

For a 4096×11008 weight matrix at Q4_0:
- Full dequant: 4096 × 11008 × 4 bytes = 180 MB >> L3 (32 MB) → cache thrashing.
- Tiled: Load 4096 × 256 tile (256 KB), compute dot with activation, advance → L2 resident.

**Rule:** `dot_stored_row()` already does this correctly — it processes 128 weights at a time.
Never call `dequant_row_host()` for the full row then multiply — that's 4× slower.

### B7. Activation tiling across MoE experts

In MoE, the same activation `x` is dotted with multiple expert weight rows. Load `x` once
into L1/L2, then iterate over experts:

```cpp
// Bad: for each expert, reload activation
for (int e : active_experts)
    dot_stored_row(weight[e], x, ...);  // x reloaded from L3/RAM each time

// Good: tile activation, iterate experts within the tile
for (int tile = 0; tile < K; tile += TILE) {
    __m256 x_tile = load_activation(x + tile);  // L1 cached
    for (int e : active_experts)
        accumulate(dot_stored_row_tile(weight[e] + tile, x_tile, ...));
}
```

### B8. KV cache management

For long contexts on CPU, KV cache can exceed RAM. Use the KVFetch disk tier:

```cpp
// KVFetch cold tier (DiskKVCache):
// VRAM/host RAM → disk for oldest layers
// Prefetch back async before attention needs them
// ROCMINFER_RDNA2_KVFETCH=1 (Linux only, Windows deferred)
```

For CPU-only mode, the KV cache is in system RAM (F32, 4 bytes/element). For 4096 dim,
32 layers, 4096 context: 32 × 4096 × 4096 × 4 × 2 (K+V) = 4 GB. Manage with LRU eviction
+ disk spill when RAM is constrained.

### B9. Dispatch caching

The `dot_stored_row()` function has a `switch(type)` that dispatches on the quant type.
For a given model, the type never changes — cache the function pointer at model load:

```cpp
// At load time:
auto dot_fn = select_dot_fn(weight_type);  // one-time dispatch
// At inference time:
dot_fn(row, x, k, out);  // no switch, no branch
```

This is already partially done (the `fn` pointer in `dot_stored_row`), but the switch still
runs per call. Hoist it to the caller.

### B10. Expert batching

For MoE on CPU, batch expert computation to amortize the activation load:

```cpp
// Instead of: for each expert, call moe_swiglu_host (each loads activation)
// Use: moe_swiglu_host_batch(active_experts, n_experts, activation, ...)
// which loads activation once into L2, iterates experts
```

The `moe_swiglu_host_expert()` function already exists — extend it to process multiple
experts in one call with activation tiling.

---

## Part C: Validation Framework

### C1. Before/after measurement protocol

```powershell
# 1. Baseline (before optimization)
.\build\bin\rocminfer_bench_kernel --kernel all --json > baseline.json
.\build\bin\rocminfer_cli --model model.gguf --prompt "Standard test prompt" --vram-mib 8000

# 2. Apply optimization
# (edit kernel code)

# 3. After (with optimization)
.\build\bin\rocminfer_bench_kernel --kernel all --json > optimized.json
.\build\bin\rocminfer_cli --model model.gguf --prompt "Standard test prompt" --vram-mib 8000

# 4. Compare
# - Kernel bench: compare median_ms, bandwidth_gbs, tops/tflops
# - End-to-end: compare tok/s for prefill and decode
# - Output parity: verify token IDs match (unless intentional behavior change)
```

### C2. Output parity check

For lossless optimizations (kernel rewrite, dispatch caching, launch batching):
```powershell
# Generate reference output
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test" --seed 42 > ref.txt
# After optimization
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test" --seed 42 > opt.txt
# Compare
Compare-Object (Get-Content ref.txt) (Get-Content opt.txt)
```

For lossy optimizations (A8 quantization, A4 policy):
- Run A8 and A16 in parallel for N tokens.
- If greedy token IDs diverge → the optimization changes model behavior.
- Accept divergence only with explicit user approval + per-model KLD evidence.

### C3. Regression tracking

The kernel bench harness `--json` output is machine-readable. Track over time:

```json
{"kernel":"matmul_q8_mmq","shape":"T=512 K=2048 N=8192","median_ms":3.2,"bandwidth_gbs":287.5,"tops":12.4}
```

Compare `baseline.json` vs `optimized.json` to verify no kernel regressed.

---

## Part D: Optimization Priority Matrix

| Effort | HIP optimization | Expected gain | CPU optimization | Expected gain |
| --- | --- | --- | --- | --- |
| **Low** | Enable `DEVICE_MOE=1` (env switch) | 2–3× decode | Dispatch caching (hoist switch) | 1.05–1.1× |
| **Low** | Enable `FATE_PREFETCH=1` + `SAKI=1` | 1.3–1.5× decode | KV LRU + disk spill | Enables long ctx |
| **Medium** | Launch batching (grouped MoE) | 1.5–2× | Activation tiling across experts | 1.3–1.5× |
| **Medium** | `V_PK_FMA_F16` for elementwise | 1.2× | Expert batching in `moe_swiglu_host` | 1.2–1.3× |
| **High** | `V_DOT4_I32_I8` in grouped MoE | 2–4× prefill | New quant type support (IQ4_NL AVX2) | 1.5× density |
| **High** | `V_DOT2_F32_F16` in MLA attention | 1.5–2× | AVX-512 path (if Zen4 available) | 2× FMA width |
| **Very high** | `V_DOT8_I32_I4` (A4 policy) | 4–8× | Custom AMX path (if available) | 4–8× |

---

## Part E: Anti-patterns (what NOT to do)

1. **Never fully dequantize weights on CPU.** `dequant_row_host()` then FP32 multiply is 4–8×
   slower than `dot_stored_row()`. Only use dequant for unsupported types as a fallback.

2. **Never use `atomicAdd` in GPU kernels when a deterministic reduction exists.** The
   trellis MoE reduction kernel was rewritten to avoid this (commit `e7b5368`).

3. **Never convert FP32 → FP16 for contract math** (softmax scores, RMSNorm variance,
   attention QK^T). These need FP32 precision. Only epilogues can use packed FP16.

4. **Never optimize without measuring.** "I think this is faster" is wrong 80% of the time.
   Always use the bench harness or section timer.

5. **Never break output parity without explicit approval.** A8 quantization changes token IDs.
   Document the divergence and require per-model oracle validation.

6. **Never use `hipMemsetAsync` per-layer when a kernel can zero in-flight.** The trellis
   MoE path eliminated 48 `hipMemsetAsync` calls per decode step (commit `e7b5368`).

7. **Never assume Linux behavior on Windows.** WDDM has no copy/compute overlap. Host coupling
   is 2× more expensive on Windows. Always test with the Windows toolchain (`C:\Rocm10`).
