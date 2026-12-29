# Performance and Optimization — HIP and CPU

> **Consolidated reference** — performance methodology (HIP + CPU), prefill/decode trace for
> all model families, RDNA2 ISA opportunities, kernel optimization, CPU backend design, and
> benchmarking. Deep-dive source docs are in `docs/archive/`.

## Table of Contents

1. [HIP Performance Methodology](#part-a-hip-gpu-performance-methodology)
2. [CPU Performance Methodology](#part-b-cpu-zen3-avx2-performance-methodology)
3. [Validation Framework](#part-c-validation-framework)
4. [Optimization Priority Matrix](#part-d-optimization-priority-matrix)
5. [Anti-patterns](#part-e-anti-patterns-what-not-to-do)
6. [Prefill/Decode Trace — All Model Families](#prefilldecode-trace--all-model-families)
7. [RDNA2 ISA Opportunities](#rdna2-isa-opportunities)
8. [CPU Backend Design Summary](#cpu-backend-design-summary)
9. [Benchmark Reference](#benchmark-reference)

---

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

---

## Prefill/Decode Trace — All Model Families

> families, using the existing trace infrastructure (`trace_begin_kernel`/`trace_end_kernel`,
> section timers, `ROCMINFER_RDNA2_SECTION_TIMER`). This supersedes the qwen35moe-only
> `PREFILL_DECODE_DIAGNOSIS.md` with an engine-wide per-family breakdown.

---

## 1. The two killers (engine-wide)

Every family hits the same two bottlenecks, just at different magnitudes:

| Killer | Phase | Root cause | % of wall time |
| --- | --- | --- | --- |
| **Kernel inefficiency** | Prefill + Decode | Grouped MoE kernels at 61–76 GB/s vs 271–348 GB/s dense; W4A8 dot4 underutilization; launch overhead | Prefill: ~100%. Decode: ~40% |
| **Host coupling stall** | Decode only | D2H route readback → `stream.synchronize()` → host-side grouping → H2D expert staging. GPU idle during all of this. | Decode: ~60% (cold: ~84%) |

**Key insight:** Prefill is purely kernel-bound (device kernel time ≈ wall time, no host stall).
Decode is 60% host stall + 40% the same kernel inefficiency. Fixing kernels helps both; fixing
host coupling helps decode only.

---

## 2. How to trace any family

### Section timers (per-layer breakdown)

```powershell
# Windows PowerShell — enables per-section timing (attention, MoE, PLE, host-coupling)
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"
.\build\bin\rocminfer_cli --model model.gguf --prompt "Hello" --vram-mib 8000
```

Output (per layer):
- `sec_attn_ms` — attention (QK^T, softmax, AV)
- `sec_moe_ms` — MoE (routing + gate/up/down expert GEMM)
- `sec_ple_ms` — post-layer elements (norm, RoPE, residual)
- `sec_hc_ms` — host-coupling (route readback, sync, grouping, staging)

### Full kernel trace

```powershell
$env:ROCMINFER_RDNA2_TRACE = "1"  # enables trace_begin_kernel/end_kernel ring buffer
# Writes JSONL to %TEMP%\rocminfer_trace.jsonl — one line per kernel launch
```

Each trace line contains: kernel name, grid dims, block dims, bytes read/written, device ms.
Compare `sum(device_ms)` to wall time to isolate host stall.

### Per-family env switches

```powershell
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"     # section timers (all families)
$env:ROCMINFER_RDNA2_TRACE = "1"             # full kernel trace (all families)
$env:ROCMINFER_RDNA2_CHUNK_DIAG = "1"        # prefill chunking diagnostics
$env:ROCMINFER_RDNA2_CACHE_DEBUG = "1"       # weight cache hit/miss logging
$env:ROCMINFER_RDNA2_FORCE_GROUPED_SYNC = "1" # force sync after each grouped MoE (isolation)
$env:ROCMINFER_RDNA2_DEVICE_MOE = "1"        # device-side MoE routing (bypasses host coupling)
```

---

## 3. Per-family diagnosis matrix

### Smoke matrix (measured, `--vram-mib 8000`, gfx1031)

| # | Family | Architecture | MoE? | Prefill tok/s | Decode tok/s | Prefill bound | Decode bound |
| --- | --- | --- | :---: | ---: | ---: | --- | --- |
| 1 | **dense** | llama, qwen2, bitnet | No | 1342 | 189 | Q8 GEMM (prefill), weight streaming (decode) | Weight streaming ~3.3ms/tok |
| 2 | **dense** | muse-glimmer | No | 17 | 18 | SWA + global hybrid attention | Per-head QK norm overhead |
| 3 | **qwen35** | qwen3.5 dense (24L) | No | 80 | 22 | Large head_dim=256 attention | KV streaming |
| 4 | **qwen35moe** | qwen3.5-35B-A3B | Yes (64E/8k) | 3.8 | 5.7 | Grouped MoE 61 GB/s | 60% host coupling + 40% MoE kernel |
| 5 | **qwen3moe** | qwen3 MoE | Yes | 1.8 | 3.2 | Grouped MoE 61 GB/s | Host coupling + MoE kernel |
| 6 | **qwen4exp** | qwen4 expert | Yes (16Q/2KV) | 0.6 | 2.0 | MLA attention + MoE | Host coupling (severe) |
| 7 | **gemma4** | gemma4 MoE | Yes | 6.3 | 8.8 | Grouped MoE 184 GB/s | Host coupling + MoE |
| 8 | **flint** | flint MoE | Yes (shared expert) | 4.0 | 4.4 | Grouped MoE | Host coupling + MoE |
| 9 | **inkling2** | inkling2 MoE | Yes | 4.7 | 6.8 | Grouped MoE | Host coupling + MoE |
| 10 | **deepseek2** | deepseek v2 MLA | Yes | 3.3 | 9.8 | MLA + MoE | Host coupling + MoE |
| 11 | **deepseek4** | deepseek v4 | Yes | 3.3 | 1.3 | MLA + MoE | Host coupling (severe cold) |
| 12 | **deepseek41** | deepseek v4.1 | Yes | 5.0 | 3.0 | MLA + MoE | Host coupling + MoE |
| 13 | **laguna** | laguna MoE | Yes (sigmoid route) | 4.8 | 5.5 | Grouped MoE | Host coupling + MoE |
| 14 | **k2** | k2 horizon MoE | Yes | 0.7 | 1.4 | RotHostKv + MoE | Host coupling (severe) |
| 15 | **hy4** | hy4 flash | Yes (MLA+indexer) | 3.0 | 2.5 | Hyper-connect + MLA + MoE | Host coupling + MoE |

**Pattern:** Every MoE family is slow (0.6–6.8 tok/s decode). Every dense family is fast
(18–189 tok/s decode). The bottleneck is MoE, not attention, not RoPE, not norm.

---

## 4. The four shared chokepoints (fix these → fix all MoE families)

All 12 MoE families route through the same four chokepoints. Fixing them fixes every family
at once. Per-family tuning is the last 10%.

### Chokepoint 1: Grouped MoE entry pair — `run_grouped_moe_layer` / `run_grouped_moe_device`

- **Location:** `gguf_runtime_impl.h`, **11 call sites**
- **Serves:** qwen35moe, qwen3moe, qwen4exp, gemma4, inkling2, k2, laguna, deepseek2,
  deepseek4, deepseek41, flint
- **Problem:** Each call does D2H route readback → `stream.synchronize()` → host-side
  grouping → H2D expert staging. GPU is idle during all of this.
- **Fix:** `ROCMINFER_RDNA2_DEVICE_MOE=1` routes on-device, bypassing host grouping entirely.
  Already implemented (`route_histogram_i32`, device-side `route_topk_f32`). Enable it.

### Chokepoint 2: Grouped r2 kernel pair — `grouped_gate_up_r2_kernel` / `grouped_down_r2_kernel`

- **Location:** `ggml_ops.hip`, defined once, launched for every family
- **Problem:** Lowest-bandwidth MoE kernel for every family:
  - gemma4: 184 GB/s, qwen35moe: 197, qwen3moe: 216, qwen4: 219, deepseek2: 222
  - vs down kernel: 254–333 GB/s
  - vs dense decode: 271–348 GB/s
- **Root cause:** Per-expert launch granularity is too fine. One kernel launch per expert
  per route group. With 8 routes × 64 experts, that's 512 launches per layer.
- **Fix:** Batch expert launches — `v_dot4_i32_i8` supports 49.64 TOPS but only if the
  pipeline stays fed. Merge adjacent expert tiles into a single launch with a route-index
  dimension. Also: use `__launch_bounds__` + register pressure tuning for the W4A8 path.

### Chokepoint 3: `launch_matmul_type` dispatch

- **Location:** `ggml_ops.hip`, shared by all families
- **Problem:** Dispatch overhead for T=1 decode — each token goes through a full type-switch
  and launch-parameter computation. With 48 layers × 3 GEMMs = 144 dispatches per token.
- **Fix:** Cache the dispatch decision per layer (the type doesn't change between tokens).
  Pre-compute launch parameters at model load.

### Chokepoint 4: `WeightCache` (expert staging)

- **Location:** `gguf_runtime_impl.h`, shared by all families
- **Problem:** Expert weights are staged host→VRAM per decode step. Cold decode is 84% host
  stall because experts aren't resident. Warm decode is 60% because even resident experts
  need an acquire check.
- **Fix:** FATE prefetch (`ROCMINFER_RDNA2_FATE_PREFETCH=1`) — prefetches next layer's
  experts using current layer's routing (~99% inter-layer correlation). SAKI calibration
  (`ROCMINFER_RDNA2_SAKI=1`) — predicts active experts from historical routing frequency EMA.
  Both now wired at all 11 MoE call sites.

---

## 5. Per-family specific notes

### Dense families (fast — kernel-bound only)

**dense (llama/qwen2/bitnet):**
- Prefill: Q8_0 tiled GEMM at 271–348 GB/s — near bandwidth wall for gfx1031.
- Decode: weight streaming bound (~3.3ms/token for 1B model). No host coupling.
- Trace: `sec_attn_ms` ≈ `sec_moe_ms` (dense SwiGLU counted as MoE section).
- No fix needed unless targeting >200 tok/s decode (would need W4A8 quantization).

**dense (muse-glimmer):**
- Hybrid SWA/global attention. Per-head QK norm adds ~0.2ms/layer.
- Decode at 18 tok/s is limited by the QK norm kernel (element-wise, bandwidth-bound).

**qwen35 (dense, 24 layers):**
- head_dim=256 makes attention KV-heavy. `sec_attn_ms` dominates.
- Decode at 22 tok/s — KV streaming from host (`RotHostKv`) is the bottleneck.

### MoE families (slow — host coupling + kernel inefficiency)

**qwen35moe (qwen3.5-35B-A3B):**
- Best-measured family. 64 experts, top-8 routing, shared expert.
- Prefill: 94.22ms for 512-token prompt (Q8 GEMM) + grouped MoE at 61 GB/s.
- Decode: 30.2ms/token = 11.8ms kernel + 18.4ms host stall.
- **Trace:** `ROCMINFER_RDNA2_SECTION_TIMER=1` shows `sec_hc_ms` ≈ 60% of total.
- **Fix priority:** Enable `ROCMINFER_RDNA2_DEVICE_MOE=1` + `FATE_PREFETCH=1`.

**qwen3moe:**
- Similar to qwen35moe but smaller. Grouped MoE at 216 GB/s.
- Decode at 3.2 tok/s — host coupling is severe (smaller model = host overhead is larger
  fraction of total).
- **Fix:** Same as qwen35moe.

**qwen4exp:**
- MLA attention (head_dim=256, kv_heads=2) + MoE. The slowest family (0.6/2.0).
- MLA absorption + latent MoE compounds the host coupling — two D2H sync points per layer
  (one for MLA routing, one for MoE routing).
- **Fix:** Device-side routing for BOTH MLA and MoE paths.

**gemma4:**
- MoE with SWA + global hybrid attention. Grouped MoE at 184 GB/s (lowest of all families).
- The hybrid attention means `sec_attn_ms` is split across two kernel launches per layer.
- **Fix:** Grouped MoE batching (chokepoint 2) + device routing.

**flint:**
- MoE with shared expert + leading dense SwiGLU blocks. 4.0/4.4 tok/s.
- The dense blocks add `sec_ple_ms` overhead (extra norm + residual per dense block).
- **Fix:** Grouped MoE batching. Dense blocks are already fast.

**inkling2:**
- MoE with v-route (separate routing for value path). Two routing syncs per layer.
- 4.7/6.8 tok/s — the v-route readback doubles the host coupling.
- **Fix:** Device-side routing for both main and v-route paths.

**deepseek2 (v2 MLA):**
- MLA attention + MoE. 3.3/9.8 tok/s — decode is relatively fast because MLA compresses KV
  (fewer bytes to stream). But prefill is slow (MLA absorption is compute-heavy).
- **Fix:** MLA absorption kernel optimization (use `v_dot2_f32_f16` for the latent dot).

**deepseek4 / deepseek41:**
- DeepSeek v4 architecture — MLA + MoE with shared expert. deepseek4 at 3.3/1.3 (cold decode
  is severe). deepseek41 at 5.0/3.0.
- The cold decode stall (84%) is the WeightCache acquire — experts aren't resident.
- **Fix:** FATE prefetch + SAKI calibration to warm the cache before decode starts.

**laguna:**
- Sigmoid-routed MoE. 4.8/5.5 tok/s. Routing uses `route_sigmoid_topk_f32` (biased top-k).
- The sigmoid routing adds ~0.05ms/layer vs softmax, but the host coupling is the same.
- **Fix:** Device-side routing (`ROCMINFER_RDNA2_DEVICE_MOE=1`).

**k2 (horizon):**
- RotHostKv (host-backed flat ROT KV cache) + MoE. 0.7/1.4 tok/s — the slowest.
- The RotHostKv path does D2H KV writeback + H2D KV readback per layer — double host coupling.
- **Fix:** This is the only family where attention host coupling (not just MoE) is a major
  factor. The RotHostKv streaming attention needs to overlap KV readback with compute.

**hy4 (flash):**
- Hyper-connections (4 parallel streams) + absorbed MLA + latent MoE + Engram blocks.
  3.0/2.5 tok/s.
- The most complex family — 4 parallel streams means 4× the launch overhead per layer.
- **Fix:** Launch batching across the 4 streams (fuse where possible). Grouped MoE batching.

---

## 6. Decode host-coupling timeline (per token, any MoE family)

```
Token N decode:
  ┌─ Attention (sec_attn_ms) ─────────────────────── ~3-5ms (kernel) ─┐
  ├─ MoE route launch (device) ──────────────────── ~0.1ms (kernel) ──┤
  ├─ D2H route readback ─────────────────────────── ~0.5ms (transfer) ┤ ← GPU IDLE
  ├─ stream.synchronize() ───────────────────────── ~0.1ms (sync) ────┤ ← GPU IDLE
  ├─ Host-side grouping (sort, offsets) ─────────── ~0.3ms (CPU) ──────┤ ← GPU IDLE
  ├─ H2D expert staging (grouped_ids, grouped_w) ── ~0.5ms (transfer) ─┤ ← GPU IDLE
  ├─ Grouped gate/up GEMM ───────────────────────── ~2-4ms (kernel) ──┤
  ├─ SiLU*Up activation ─────────────────────────── ~0.3ms (kernel) ──┤
  ├─ Grouped down GEMM ──────────────────────────── ~2-3ms (kernel) ──┤
  ├─ MoE reduction ──────────────────────────────── ~0.2ms (kernel) ──┤
  └─ PLE (norm, RoPE, residual) ─────────────────── ~0.5ms (kernel) ──┘
                                                    Total: ~11-15ms kernel + ~18ms stall
```

The ~18ms stall (boxed) is the 60% host coupling. It happens **per layer, per token**. With
48 layers, that's 48 × 18ms = 864ms of pure GPU-idle time if not overlapped.

**Fix:** `ROCMINFER_RDNA2_DEVICE_MOE=1` eliminates the D2H→sync→grouping→H2D chain entirely.
The route ids never leave the device. The grouped MoE kernels read routes from VRAM directly.

---

## 7. Action plan (priority order)

| Priority | Fix | Families affected | Expected decode speedup |
| --- | --- | --- | --- |
| **P0** | Enable `ROCMINFER_RDNA2_DEVICE_MOE=1` (device-side routing) | All 12 MoE | 2–3× (eliminates 60% host stall) |
| **P1** | Enable `ROCMINFER_RDNA2_FATE_PREFETCH=1` (inter-layer prefetch) | All 12 MoE | 1.3–1.5× (reduces cold decode stall) |
| **P1** | Enable `ROCMINFER_RDNA2_SAKI=1` (routing calibration) | All 12 MoE | 1.1–1.2× (predictive prefetch) |
| **P2** | Batch grouped MoE expert launches (chokepoint 2) | All 12 MoE | 1.5–2× (kernel efficiency) |
| **P2** | Cache `launch_matmul_type` dispatch per layer (chokepoint 3) | All families | 1.05–1.1× (dispatch overhead) |
| **P3** | W4A8 `v_dot4_i32_i8` path for gate/up/down | All MoE (W4A8 models) | 2–4× prefill (49.64 TOPS vs current ~12) |
| **P3** | `v_dot2_f32_f16` for MLA absorption | deepseek2/4/41, hy4, qwen4exp | 1.5–2× attention |
| **P4** | k2 RotHostKv overlap (KV readback with compute) | k2 only | 1.5–2× (k2-specific) |
| **P4** | hy4 4-stream launch batching | hy4 only | 1.2–1.3× (hy4-specific) |

---

## 8. Trace recipe (Windows PowerShell)

```powershell
# Full diagnostic trace for any model:
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"    # per-section timing
$env:ROCMINFER_RDNA2_TRACE = "1"            # full kernel trace → %TEMP%\rocminfer_trace.jsonl
$env:ROCMINFER_RDNA2_CACHE_DEBUG = "1"      # cache hit/miss
$env:ROCMINFER_RDNA2_CHUNK_DIAG = "1"       # prefill chunking

# Run:
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test prompt" --vram-mib 8000

# Analysis — compare device kernel time to wall time:
# 1. Sum all "device_ms" fields in the trace JSONL
# 2. Compare to total wall time (from section timer summary)
# 3. If wall >> device_ms → host coupling (enable DEVICE_MOE)
# 4. If wall ≈ device_ms → kernel-bound (need MoE batching / W4A8)

# Quick A/B test — device MoE on vs off:
$env:ROCMINFER_RDNA2_DEVICE_MOE = "1"
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test" --vram-mib 8000
Remove-Item Env:\ROCMINFER_RDNA2_DEVICE_MOE
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test" --vram-mib 8000
```

---

## RDNA2 ISA Opportunities

gfx1031 (RX 6700 XT / RX 6600) hardware dot-product instructions:

| Instruction | Operation | Peak | Speedup | Status |
| --- | --- | --- | --- | --- |
| `V_DOT4_I32_I8` | 4× INT8 → INT32 | 49.64 TOPS | 4.39× | Used in dense A8 path only. **NOT in grouped MoE — biggest opportunity.** |
| `V_DOT8_I32_I4` | 8× INT4 → INT32 | 99.29 TOPS | 8.59× | Not used (needs lossy A4 policy + oracle) |
| `V_DOT2_F32_F16` | 2× FP16 → FP32 | 24.82 TFLOPS | 2.06× | Used in ternary kernels only. **Opportunity in MLA attention.** |
| `V_PERM_B32` | Byte permute | 2,998 Gops | — | Used in IQ4_NL nibble LUTs |
| `DS_SWIZZLE_B32` | LDS swizzle | 2,875 Gops | — | Used in warp shuffles |

**Key findings:**
- A8 dense path already wins: Qwen3.5-9B dense p333 813.5 tok/s (A8) vs ~336 tok/s (A16).
- Grouped MoE is still scalar/row-stationary — no tiled A8 grouped kernel. Adding one cuts
  MoE instruction count 2–4×.
- `V_PK_FMA_F16` (packed FP16 FMA) gives 2.44× for epilogues (RMSNorm, SiLU, softmax, V acc).
  Must respect contract boundaries — only non-contract elementwise math is safe.
- WDDM on Windows has **no copy/compute overlap** — host coupling is 2× more expensive.

> Full ISA analysis: `docs/archive/RDNA2_ISA_OPPORTUNITIES.md`
> Kit findings (HSACO, bloodplugs, W4A8): `docs/archive/RDNA2_KIT_FINDINGS.md`
> ROCm libraries assessment: `docs/archive/ROCM_LIBRARIES_1031_ASSESSMENT.md`

---

## CPU Backend Design Summary

The CPU backend (`ROCMINFER_CPU_BACKEND=1`) runs models on CPU-only machines without a
ROCm-capable GPU. Tuned for AMD Zen 3 (Family 19h) using AVX2 intrinsics.

**Core principle: KEEP QUANTS.** Never fully dequantize weight matrices to FP32. Use
`dot_stored_row()` which computes the dot product directly on quantized data.

**Device abstraction:** `DeviceBuffer` allocations become aligned host memory
(`std::aligned_alloc(64, ...)`), `Stream` is a no-op, `PinnedBuffer` is plain host memory.
No HIP calls are made.

**Host compute kernels (`src/ops/ggml_host.h`):**
- `dot_stored_row()` — dot product for every GGUF quant type (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0,
  IQ2_XXS, IQ3_XXS, IQ4_XS, TQ2_0, BF16, F16) with AVX2 intrinsics, 4.8–10.6× over scalar.
- `moe_swiglu_host()` / `moe_swiglu_host_expert()` — SwiGLU FFN on host.
- `dequant_block_host()` / `dequant_row_host()` — per-block and full-row dequantization.
- `linear_host()` — host linear layer using `dot_stored_row` with dequant fallback.

**Dense forward path:** `dense_forward_chunk_cpu()` implements the full transformer forward
pass on host: embedding lookup → RMSNorm → Q/K/V linear → RoPE → KV cache → GQA attention
→ output projection → FFN (SiLU/ReLU²) or MoE FFN → residual. Handles prefill (T>1) and
decode (T=1).

**CPU KV cache:** F32 (4 bytes/element) in system RAM. For long contexts, use the KVFetch
disk tier (`DiskKVCache`) for overflow.

**Supported:** Only the dense family (llama, qwen2, bitnet, muse-glimmer) has a CPU forward
path. Other families need host forward implementations.

> Full design: `docs/archive/CPU_BACKEND_DESIGN.md`

---

## Benchmark Reference

**Kernel test harness** (`tools/bench_kernel.cpp`, target `rocminfer_bench_kernel`):

```powershell
# Run all kernel benchmarks
.\build\bin\rocminfer_bench_kernel --kernel all

# JSON output for regression tracking
.\build\bin\rocminfer_bench_kernel --kernel all --json

# Specific kernel
.\build\bin\rocminfer_bench_kernel --kernel matmul_q8_mmq --json
```

**Available benchmarks (10 kernels, 18 shape configs):**

| Kernel | Description | Metric |
| --- | --- | --- |
| `matmul_q8_mmq` | Q8_0 tiled GEMM (prefill) | TOPS, GB/s |
| `matmul_decode` | Decode GEMV (T=1) | TOPS, GB/s |
| `rmsnorm` | RMSNorm | TFLOPS, GB/s |
| `attention_gqa` | GQA BF16 attention | TFLOPS, GB/s |
| `trellis_rotate` | Trellis rotate+quant (Neutrino-2) | GB/s |
| `trellis_reduce` | Trellis MoE reduction | TOPS, GB/s |
| `silu_mul` | Fused SiLU×Up (SwiGLU) | TFLOPS, GB/s |
| `route_topk` | MoE router sigmoid+top-k | TOPS, GB/s |
| `grouped_reduce` | Grouped MoE weighted reduction | TOPS, GB/s |
| `cpu_dot_q8` | CPU AVX2 Q8_0 dot product | TOPS, GB/s |

**Standard shapes:**
- Llama-3.2-1B: H=2048, heads=32, kv_heads=8, head_dim=64
- Qwen3.5-9B: H=4096, heads=32, kv_heads=8, head_dim=128
- Neutrino-2: T=1/8, cols=2304/1152, q=9, TOPK=8

**Smoke matrix (gfx1031, `--vram-mib 8000`):**

| Family | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| dense (llama) | 1342 | 189 |
| dense (muse) | 17 | 18 |
| qwen35moe | 3.8 | 5.7 |
| qwen3moe | 1.8 | 3.2 |
| qwen4exp | 0.6 | 2.0 |
| gemma4 | 6.3 | 8.8 |
| flint | 4.0 | 4.4 |
| inkling2 | 4.7 | 6.8 |
| deepseek2 | 3.3 | 9.8 |
| deepseek4 | 3.3 | 1.3 |
| laguna | 4.8 | 5.5 |
| k2 | 0.7 | 1.4 |

> Full benchmark data: `docs/archive/benchmark.md`, `docs/archive/Q8_DENSE_NT_EXPERIMENTS.md`
> Engine comparison: `docs/archive/ENGINE_COMPARISON_DEBATE.md`
> Optimization worklog: `docs/archive/RDNA2_OPTIMIZATION_WORKLOG.md`
