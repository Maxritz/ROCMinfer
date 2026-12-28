# CPU Backend Design — Zen3 AVX2

Design for a standalone CPU LLM engine backend (`ROCMINFER_CPU_BACKEND=1`)
that runs models on CPU-only machines without a ROCm-capable GPU. Tuned for
AMD Zen 3 (Family 19h) using the Software Optimization Guide.

## What's done

### Device abstraction layer (complete)
`src/core/device.cpp` now supports a CPU backend mode:
- `ROCMINFER_CPU_BACKEND=1` — all `DeviceBuffer` allocations become aligned
  host memory (`std::aligned_alloc(64, ...)`), `Stream` is a no-op (everything
  synchronous), `PinnedBuffer` is plain host memory, and all `memcpy_*`
  functions use `std::memcpy`. No HIP calls are made.
- `Device::Device` populates a virtual "CPU (Zen3 AVX2)" device with facts
  (48 GB virtual VRAM = system RAM, warp_size=64).
- `cpu_backend_enabled()` is the global check used throughout.

### Host compute kernels (already exist, Zen3-tuned)
`src/ops/ggml_host.h` (800 lines) has:
- `dot_stored_row()` — dot product for every GGUF quant type (Q4_0, Q4_K, Q5_K,
  Q6_K, Q8_0, IQ2_XXS, IQ3_XXS, IQ4_XS, TQ2_0, BF16, F16, etc.) with AVX2
  intrinsics behind runtime dispatch (4.8-10.6x over scalar).
- `moe_swiglu_host()` / `moe_swiglu_host_expert()` — SwiGLU FFN on host.
- `host_has_avx2()` — runtime CPU feature detection.

## What's needed (implementation plan)

### 1. Dense forward path (in progress)
The `dense_forward_chunk_cpu()` method is stubbed. It needs:

1. **Embedding dequant**: dequant token embedding rows from mapped file → F32
   buffer. Need a `dequant_row()` host function (the dot functions take a query
   vector, but embedding lookup needs pure dequant). For Q4_0/Q8_0 this is
   straightforward; for IQ types it needs the lookup tables.

2. **RMSNorm** (host): `x[i] = x[i] / sqrt(mean(x²) + eps) * weight[i]`. Trivial
   AVX2: horizontal sum of squares, broadcast, FMA.

3. **Linear layer** (host): for each output row, compute `dot_stored_row()`
   against the quantized weight row. This IS already implemented — `dot_stored_row`
   handles all quant types with AVX2.

4. **RoPE** (host): rotate Q/K by position-dependent angle. Per-pair rotation,
   AVX2 friendly.

5. **Attention** (host): for each query head, compute scores against all cached
   K vectors (dot product), softmax, weighted sum of V vectors. For decode (T=1),
   this is O(context_length) per head — the bottleneck. Optimize with:
   - Q8_0 quantized KV cache (dot against Q8_0 blocks, not F32)
   - SIMD-parallel score computation across 8 positions at once

6. **FFN SwiGLU** (host): `moe_swiglu_host()` already exists for this.

7. **Residual add**: simple FMA.

### 2. MoE forward path (dense MoE: Qwen3, DeepSeek, etc.)
The host MoE path needs:
- Router gate computation (dot_stored_row against gate_inp weights)
- Top-K selection + softmax
- Expert dispatch: `moe_swiglu_host_expert()` already exists
- Scatter-add back to output

### 3. Zen3-specific tuning (Family 19h optimization guide)

From the AMD Software Optimization Guide for Family 19h:

**Key Zen3 characteristics:**
- 256-bit AVX2 (no AVX-512 — that's Zen4/Family 19h model 1)
- FMA throughput: 2 per cycle (2 FMA ports)
- L1: 32 KB, L2: 512 KB, L3: 32 MB (shared across CCX)
- L1 bandwidth: ~2 loads + 1 store per cycle
- Gather instructions are slow — avoid, use manual shuffle loads

**Tuning targets for the dot-product kernel:**
1. **Use FMA** (`_mm256_fmadd_ps`): 2 FMA units, 8 floats/cycle → 16 FLOP/cycle
2. **L1 residency**: keep the query vector (x) in registers (ymm), stream the
   weight blocks from L1/L2. 32-element blocks fit in 1 ymm pair.
3. **Avoid gather**: the existing kernel already avoids `_mm256_i32gather_ps`.
   Use unpack/shuffle for Q4_0/Q4_K dequant instead.
4. **L2 prefetch**: `_mm_prefetch` weight blocks 2-4 ahead to hide L2 latency.
   The mapped-file `prefetch()` API exists for this.
5. **Alignment**: 64-byte aligned allocations (already done) for AVX2 aligned loads.
6. **Thread parallelism**: for multi-token prefill, parallelize across tokens
   with std::thread or OpenMP. Zen3 has 8-16 cores; for decode (T=1) the
   parallelism is across the K-dimension or attention heads.

**Instruction latency reference (Family 19h, cycles):**
- `vfmadd231ps ymm`: latency 4, throughput 0.5 (2/cycle)
- `vmovaps ymm`: latency 3 (load), throughput 0.5
- `vhaddps ymm`: latency 11 — avoid, use manual horizontal reduction
- `vmulps/vaddps ymm`: latency 4, throughput 0.5

**Recommended kernel structure for dot_q8_0 (the hottest kernel):**
```cpp
// Q8_0 block: 32 int8 values + 1 f16 scale = 34 bytes
// Dequant: values[i] * scale → 32 floats in 4 ymm registers
// Dot: 4 FMA operations (8 floats each) → 32 MACs in 4 cycles
// Total: ~6 cycles per block, ~5.3 FLOP/cycle → near peak
```

### 4. Multi-threading
- Decode (T=1): parallelize across attention heads (Q/K/V projections can be
  done in parallel, attention scores per head are independent).
- Prefill (T>1): parallelize across tokens.
- Use `std::thread` with a fixed thread pool (avoid per-call thread creation).

## Model family coverage

| Family | CPU forward status | Quant support (host kernels) |
|--------|-------------------|------------------------------|
| dense (llama, qwen2, bitnet, muse) | In progress | All K-quants, IQ, TQ, BF16, F16 |
| qwen3moe | Needs host MoE path | All (dot_stored_row covers experts) |
| qwen35moe | Needs GDN host kernels | All (GDN kernels don't exist on host) |
| inkling2_loop | Needs loop host path | All |
| deepseek2/4/41 | Needs host MoE + MLA path | All |
| laguna | Needs host DFlash path | All |
| k2 | Needs host path | All |
| gemma4 | Needs host path | All |
| qwen4exp | Needs host MTP path | All |
| flint | Needs host path | All |

## Usage
```bash
ROCMINFER_CPU_BACKEND=1
ROCMINFER_MODEL=path/to/model.gguf
# No GPU required — everything runs on host
```
