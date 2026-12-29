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
- `Event` class is CPU-safe (constructor, record, synchronize, ready, elapsed_ms
  all no-op when `cpu_backend_enabled()`).

### Host compute kernels (complete, Zen3-tuned)
`src/ops/ggml_host.h` has:
- `dot_stored_row()` — dot product for every GGUF quant type (Q4_0, Q4_K, Q5_K,
  Q6_K, Q8_0, IQ2_XXS, IQ3_XXS, IQ4_XS, TQ2_0, BF16, F16, etc.) with AVX2
  intrinsics behind runtime dispatch (4.8-10.6x over scalar).
- `moe_swiglu_host()` / `moe_swiglu_host_expert()` — SwiGLU FFN on host.
- `host_has_avx2()` — runtime CPU feature detection.
- `dequant_block_host()` — per-block dequantization for Q4_0, Q8_0, Q5_0, Q4_K,
  Q6_K, Q5_K, F16, BF16, F32 (returns element count written).
- `dequant_row_host()` — full-row dequantization using `dequant_block_host`,
  handles all supported types including F16/BF16/F32 direct paths.
- `linear_host()` — host linear layer using `dot_stored_row` with
  `dequant_row_host` fallback for types not in `dot_stored_row`.

### Dense forward path (complete)
`dense_forward_chunk_cpu()` implements the full transformer forward pass on host:
- Embedding lookup via `dequant_row_host` (all quant types).
- Muse embedding RMSNorm (weightless).
- Per-layer: RMSNorm → Q/K/V linear → Q/K biases (Qwen2) → Muse per-head QK
  norm → RoPE (using precomputed `inv_freq_dev` with scaling/rope_freqs) →
  KV cache store (F32) → GQA attention (causal, with sliding window for Muse
  SWA layers) → Muse attention gate (sigmoid) → attn_sub_norm → output
  projection → Muse post-attn norm / residual → FFN RMSNorm → FFN
  (SiLU or ReLU² for BitNet, with sub_norm) or MoE FFN (softmax routing,
  top-k, renormalize, per-expert SwiGLU) → Muse post-FFN norm / residual.
- Handles both prefill (T>1) and decode (T=1).
- The Q8_0 batched linear path parallelizes independent output rows through a
  persistent worker pool. `ROCMINFER_CPU_THREADS` sets the total number of
  participating threads (including the calling thread), clamped to 1..64;
  unset defaults to at most 16 and approximately the physical-core count.
  Smaller workloads and uncommon quantization fallbacks remain serial.
- The Q8_0 output-vocabulary projection uses the same pool across independent
  vocabulary rows, including the per-token decode projection. The Q8 path has
  no shared dequant scratch; non-Q8 fallback remains serial.
- MoE routing matches GPU `route_topk_kernel` (softmax over all experts,
  top-k selection, renormalize selected).

### CPU logits path (complete)
- `dense_logits_rows()` has CPU branch: host RMSNorm + linear projection +
  optional Muse logit_scale and tanh softcap.
- `copy_logits_rows_to_host()` uses `std::memcpy` in CPU mode.
- `argmax_logits_rows_to_host()` does host argmax in CPU mode.

### CPU KV cache (complete)
- `init_dense()` allocates F32 KV caches (`max_context * KV * 4` bytes) when
  `cpu_backend_enabled()`, vs bf16 (`* 2`) for GPU.
- `reset_state()` uses `std::memset` for dense KV cache in CPU mode.

### CPU-safe init (complete)
- `copy_tensor_f32_to_device()` uses `std::memcpy` in CPU mode.
- `fill_ones_to_device()` uses `std::memcpy` in CPU mode.
- `WeightCache::pin_tensor()` uses `std::memcpy` in CPU mode.
- `inv_freq_dev` fill in `init_dense()` uses `std::memcpy` in CPU mode.
- `dense_chain_ready()` returns false in CPU mode (device chain requires GPU).

## Prefill/decode analysis

The prefill→decode transition in `generate_tokens()` (gguf_runtime.cpp) was
audited for both HIP and CPU paths:

**Prefill:** chunks of `chunk_capacity` tokens; `pos` advances by T each chunk;
`last_row = T-1` from the final chunk; `next = run_head(x_buf[last_row])`.

**Decode:** `forward({token}, pos)` with T=1; `++pos`; `next = run_head(x_buf[0])`.

**Findings:**
- Position tracking is correct: prefill fills KV cache at positions 0..prompt_len-1;
  decode stores at position prompt_len, prompt_len+1, etc.
- KV cache `pos0` indexing matches between `kv_store_bf16` (GPU) and `std::memcpy`
  (CPU): both use `pos = pos0 + token_index`.
- `token_dev_override`/`pos_dev_override` null checks are correct: eager decode
  (T=1, both null) uses host-provided `pos0`; device-chained decode uses device
  position.
- `decode_phase_active` flag timing is correct: set before decode loop, cleared
  after.
- Chunk boundary at prefill→decode is correct: `last_row` always refers to the
  last row of the final prefill chunk.
- Attention scale matches: GPU uses `1/sqrt(head_dim)` when `score_scale <= 0`;
  CPU uses `1/sqrt(head_dim)` explicitly.

No correctness bugs found in the prefill/decode flow for either path.

## What's needed (future work)

### Other architecture families
Only the dense family (llama, qwen2, bitnet, muse-glimmer) has a CPU forward
path. Other families (qwen3moe, qwen35moe, laguna, etc.) throw in CPU mode.
Implementing them requires porting their family-specific forward functions.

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

The dense Q8_0 batched projection and Q8_0 output-vocabulary projection now use
the existing persistent pool across independent rows. These changes are
source/build and worker-pool regression-test validated, but a CPU model benchmark and multi-thread
numerical comparison have not yet been run; no speedup is claimed. The remaining
Q/K/V and FFN quantization fallback paths and host attention are still largely
serial. CPU decode performance therefore remains an open item.

## Model family coverage

| Family | CPU forward status | Quant support (host kernels) |
|--------|-------------------|------------------------------|
| dense (llama, qwen2, bitnet, muse-glimmer, MoE) | **Complete** | All K-quants, F16, BF16, F32 |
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
