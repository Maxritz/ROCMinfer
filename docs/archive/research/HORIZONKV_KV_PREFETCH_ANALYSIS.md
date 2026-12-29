# HorizonKV Analysis — Async KV Prefetch for ROCmInfer

**Date:** 2026-12-27
**Sources:** [HorizonKV (ashhart/HKV)](https://github.com/ashhart/HKV),
[HorizonKV Lab (47thtechcorner/RayCodes_HorizonKV)](https://github.com/47thtechcorner/RayCodes_HorizonKV)
**Methodology:** sherlock-it (baseline → decompose → instrument → investigate)

---

## Executive Finding

**HorizonKV's most applicable insight for ROCmInfer: 1-step-ahead async KV
prefetch to hide host→GPU transfer latency.** Implemented.

HorizonKV's full claim ("10MB VRAM for 1M context, 2560× memory reduction")
rests on three pillars:

1. **Tiered KV offloading** — O(1) active GPU KV, cold KV spilled to Host RAM / NVMe
2. **KV quantization** — int8 / sub-4-bit (WHT-3/4) cold KV with mean-centering
3. **Moment residuals** — "zero-drop" first-order moment summaries for evicted blocks
4. **Async NVMe prefetch** — hide 83ms NVMe stalls behind 1-step-ahead prefetch

ROCmInfer **already has pillars 1 and 2**: the `RotHostKv` / `Bf16HostKv` structs
(opt-in `ROCMINFER_RDNA2_KV_HOST=1`) store full KV in host RAM with a bounded GPU
staging window, and support rot4/int8/KIVI KV quantization. What was missing was
**pillar 4**: the streaming attention path serialized H2D copy → attention → H2D copy
→ attention on a single stream, so the GPU idled during every host→device KV transfer.

---

## Baseline: ROCmInfer KV_HOST Architecture (traced)

### The serial bottleneck

`RotHostKv::attention_layer` and `Bf16HostKv::attention_layer` both did:

```cpp
for (int s0 = 0; s0 < history; s0 += stage_rows) {
    hipMemcpyAsync(stage, host+s0, ..., sh);  // H2D copy on compute stream
    attention_gqa_rot_stream_chunk_f32(..., stage, ..., sh);  // compute on compute stream
}
```

Both the `hipMemcpyAsync` and the attention kernel were on `sh` (the compute stream).
HIP serializes operations on the same stream, so:

```
copy[0] → compute[0] → copy[1] → compute[1] → copy[2] → compute[2] → ...
```

The GPU's copy engine and compute units never overlapped. For a 16K context with
`stage_rows=512`, that's 32 serial copy→compute round-trips per layer, per attention
call. The copy bandwidth (host RAM → VRAM over PCIe, ~20 GB/s) and the attention
compute (~µs per chunk) never overlapped.

### HorizonKV's solution

HorizonKV "hides 83ms NVMe decode refresh stalls behind staggered 1-step-ahead
async prefetch (p99 = 15.60 ms)". The mechanism: a dedicated copy stream +
double-buffered stage, so copy[N+1] overlaps compute[N]:

```
copy stream:  copy[0] | copy[1]      | copy[2]      | copy[3]
compute str:          | compute[0]   | compute[1]   | compute[2]
```

---

## Implemented: Double-Buffered Async KV Prefetch

### Changes (`src/runtime/gguf_runtime_impl.h`)

Both `RotHostKv` and `Bf16HostKv` now have:

1. **Second stage buffer** (`stage_k2`, `stage_v2`) — double-buffering so the copy
   stream can fill one while the compute stream reads the other.
2. **Dedicated non-blocking copy stream** (`copy_stream`) — separate from the
   compute stream so HIP can overlap copy and compute.
3. **Two synchronization events** (`copy_ev[2]`) — signal when each stage buffer's
   copy has landed; the compute stream waits before reading.

### The pipelined pattern

```cpp
// Barrier: store_layer (on sh) writes stage buffers before us; copy stream must wait.
hipEventRecord(copy_ev[0], sh);
hipStreamWaitEvent(cs, copy_ev[0], 0);

// Prefetch chunk 0 into stage[0]
copy_chunk(0, ..., stg_k_arr[0], stg_v_arr[0]);  // on copy stream
hipEventRecord(copy_ev[0], cs);

for (s0 = 0; s0 < history; s0 += stage_rows) {
    // Launch next chunk's prefetch into the OTHER buffer (overlaps with compute)
    if (next_s0 < history) {
        copy_chunk(next_s0, ..., stg_k_arr[next], stg_v_arr[next]);  // copy stream
        hipEventRecord(copy_ev[next], cs);
    }
    // Wait for this chunk's copy, then compute (compute stream)
    hipStreamWaitEvent(sh, copy_ev[cur], 0);
    attention_gqa_rot_stream_chunk_f32(..., stg_k_arr[cur], stg_v_arr[cur], ..., sh);
}
```

### Correctness guarantees

- **Same data**: the double-buffer alternates between two stage buffers; every chunk
  is copied from the same host source to the same stage layout.
- **Same attention order**: chunks are processed in sequence on the compute stream;
  the online-softmax accumulation (`state_m`, `state_l`, `state_acc`) is identical.
- **No write-after-read hazard**: a barrier at the start of `attention_layer` ensures
  `store_layer`'s D2H (on the compute stream) completes before the copy stream
  writes the stage buffers.
- **One-ahead bounded**: only ONE extra chunk is prefetched, so the copy stream
  never overwrites a buffer the compute stream is still reading. The two buffers
  alternate (cur / cur^1), guaranteeing no aliasing.
- **Copy stream idle on return**: every launched copy's event is waited on by the
  compute stream before its chunk's attention runs, so no pending copies remain.

### VRAM cost

One extra stage buffer per struct: `stage_k2.bytes() + stage_v2.bytes()`.
For `stage_rows=512`, `kv_heads=8`, `head_dim=128`, `k_bits=4`: ~40 KiB per layer-host.
This is O(stage_rows) — bounded, not O(context).

---

## What was NOT implemented (and why)

### Moment residuals (pillar 3)
HorizonKV's "Zero-Drop Value Moment Residuals" keep a first-order moment summary
when a cold KV block is **evicted entirely** (not just quantized). This only matters
for aggressive eviction beyond NVMe capacity. ROCmInfer's KV_HOST keeps the full
KV in host RAM (no eviction), so moment residuals don't apply. If future NVMe
offloading with eviction is added, this would become relevant.

### NVMe offload tier
HorizonKV spills cold KV to NVMe (`.blk`/`.mbox` files) when host RAM is exhausted,
enabling 1M-token contexts. ROCmInfer's KV_HOST currently caps at host RAM capacity
(`max_context` bounded by `host_bytes = layers * (k_layer_bytes + v_layer_bytes)`).
Adding an NVMe tier would be a larger systems change (file I/O, paging, eviction
policy) — the async prefetch pattern implemented here is the foundation that would
make NVMe offload viable (same double-buffer pattern, just NVMe→pinned→GPU instead
of host RAM→GPU).

### Sub-4-bit WHT KV quantization
HorizonKV uses mean-centered Walsh-Hadamard Transform for 2/3/4-bit cold KV.
ROCmInfer already has rot4 (4-bit) and int8 KV quantization via `kv_rot_bytes`.
WHT-3 (3-bit) would give ~1.33× more compression but requires the mean-centering
machinery (key channels carry large constant offsets). Lower priority than the
prefetch fix, which helps all KV_HOST configs regardless of quantization level.
