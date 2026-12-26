# ROCmInfer RDNA2 deep trace map and optimization record

Workload: `E:\\Ternary-Bonsai-2-2B-PTQ1_0.gguf` (dense Qwen3.5-2B PTQ1_0, 418,184,448 B tensor payload,
415 MB dense projections), prompt 24 tokens, decode 32 tokens, chunk 64, context 256.
Hardware: AMD Radeon RX 6700 XT (`gfx1031`, 40 CU / HIP reports 20 multiprocessors, wave32, 12 GB VRAM,
3 MB L2, 96 MB Infinity Cache, 64 KiB LDS), Windows 11 WDDM, ROCm 10.3 / HIP 7.18, clang 24.
Each trace holds two generations (warmup + measured); tables below use the measured generation
(last prefill T=24 chunk, last 31 decode T=1 steps), averaged per decode token. Raw evidence:
`profiles/rdna2/traces/trace_final_{a16,a8}_prompt24_decode32.jsonl`; detailed per-op/kernel
listing: `profiles/rdna2/baselines/trace_map_final.txt`.

## 1. Result summary (median of 5 in-process warm runs, identical 24/32 workload)

| Route | Metric | Original baseline | Previous fast state (session start) | Final | Speedup vs original |
|---|---|---:|---:|---:|---:|
| A16Only default | prefill 24 tokens | 88.115 ms (272.4 tok/s) | 16.46 ms | **14.620 ms** (1,641.6 tok/s) | **6.03x** |
| A16Only default | decode ms/token | 7.154 ms (139.8 tok/s) | 3.535 ms | **2.549 ms** (392.3 tok/s) | **2.81x** |
| A8 opt-in | prefill 24 tokens | 88.115 ms | 9.72 ms | **9.393 ms** (2,555.0 tok/s) | **9.38x** |
| A8 opt-in | decode ms/token | 7.154 ms | 3.066 ms | **2.204 ms** (453.8 tok/s) | **3.25x** |

512-token prefill (chunk 512, context 1024): A16 **268.59 ms** (1,906.2 tok/s), A8 **165.01 ms**
(3,102.9 tok/s). Model scores and generated token IDs match the prior route outputs at the tested
prompt (`scores -6.73554707 -12.9865961` A16, `-6.7291975 -12.9700184` A8, `next_after_three=0`;
benchmark generated IDs identical to baseline). Independent Python FP64/CPU reference log-probabilities
for `[9419,0,1814]` are `-6.726511999, -13.004672477` (max observed logprob delta ~0.035 on token 2;
A16-fast/A8 rounding/reduction-order difference, not bitwise equality; see Accuracy trap).

### Measured ceilings and calibration
- `probe_g0` sustained read: 371.97 GB/s (official RX 6700 XT peak 384 GB/s; user-cited peaks:
  FP32 13.21 TFLOP/s, FP16 26.43 TFLOP/s, INT8 52.86 TOPS, INT4 105.72 TOPS).
- `bench_isa` final measured issue anchors: FMA32 5.477 TFLOP/s, HFMA2 12.107 TFLOP/s,
  V_DOT2_F32_F16 11.389 TFLOP/s, V_DOT4_I32_I8 22.701 TOPS, V_DOT8_I32_I4 48.510 TOPS.
- `bench_components` clock calibration under 64-block load: 2,511.727 MHz (reported 2,424 MHz).
  Cycles below = dev us x 2,511.727.
- `probe_wallclock`: `wall_clock64` = 100 MHz global steady clock (10 ns/tick), cross-block start
  spread 4 ticks (0.04 us), rate samples 99.3-99.5 ticks/us; atomic last-block and per-block end
  capture validated against event elapsed.

## 2. Instrumentation design, floor and rejected event tracing

**Current trace (always compiled, CLI `--trace <path> [jsonl|csv]`):** per-launch `TraceSlot`
(wall_clock64 start written by block0 thread0) + a recycled per-launch slice of 32-bit low-tick
per-block end timestamps written by each active block thread0 (no atomics, no event records).
Host takes the max wrap-safe delta per kernel. Slots/ends are recycled only at `reset_state()`/
`write_trace()` (or explicit flush), so the decode timing loop performs no per-token trace copy.
Rows: metadata (toolchain/GPU/policy/sizes/timestamp method/slot capacity), `op` (phase, step,
op, route, shape, launches, bytes, FLOPs, host ms, device ms, span ms, idle ms), `kernel` (stable
template name, grid, block, dynamic LDS bytes, bytes, slot, start/end/duration/gap us, host
submit ms), `transfer`, `sync`, eight `trap` rows (dispatch, memory, synchronization, allocation,
transfer, dependency, accuracy, regression), `floor` and `summary`. Trace memory overhead is 1 MiB
slots + 16 MiB block-end pool (trace-only; allocation trap records 0 calls during trace). A
reset-state interval holds up to 65,536 launch slots and 4,194,304 block-end entries (~64 decode
steps at 58,233 blocks/step); exceeding it sets `trace_overflow` and flags invalid timestamps
rather than wrapping silently.

- **Instrumentation floor:** 256 empty kernels through the same begin/end slot path:
  0.04 us device slot span, 0.5-0.6 us host launch, 0.6 us median between-kernel gap.
- **WDDM event floor (why events were rejected):** `probe_trace_floor` shows one pooled event
  pair adds 24-29 us elapsed / 41-54 us host wall per timed op; creating/destroying events per op
  costs ~53 us wall/op; 512 blocked empty launches cost 1.45 us each. `test_e2e --trace` with the
  old per-op event path inflated decode to ~26 ms/token. The per-op/per-kernel event design was
  discarded in favor of device `wall_clock64` timestamps. Graph event-record nodes were also
  probed: replay wall is 1.78 us/op but event timestamps are not updated by graph replay (stale).
- **Trace-on/off floor, interleaved in-process A/B (`bench_trace_floor`, 5 rounds, same engine
  workload):** prefill 14.621 vs 14.691 ms (+0.48%), decode 2.5378 vs 2.5602 ms/token (+0.88%);
  off MAD 0.0305 ms prefill / 0.0023 ms decode, on MAD 0.0162/0.0047 ms; output-ID parity PASS.
  Trace adds host bookkeeping/one per-block store; it does not switch the decode path.

## 3. Component mapping

### 3.1 A16 route (`A16Only default a16-fast`)

Trace device totals: prefill T=24 **dev 13787.8 us**, span 14106.6 us, gap 318.8 us
(420 kernels; per-kernel gap median 0.64 us); decode T=1 **dev 2160.9 us**, span 2458.2 us,
gap 297.2 us (366 kernels, 365 ops; median positive gap 0.68 us, mean 0.85 us;
host submit sum ~308 us/token, overlapped; untraced wall 14.620 ms / 2.549 ms/tok; wall includes
first-launch/read_argmax/final output-copy sync outside the kernel timeline). Linear projections are 1,734.9 us (A16) in the decode table below;
non-linear kernels plus dispatch make up the remaining 426.0 us of device time.

#### Decode T=1 per-token op table (A16)

| Component | Calls | dev us | cycles | host us | read MB | write MB | GB/s | TFLOP/s | read/372GB/s us | Why the gap / bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `linear.ffn_gate_up` | 24.0 | 514.19 | 1291514 | 30.3 | 132.225 | 1.180 | 259.4 | 2.35 | 355.5 | Walk/LUT decompression + x LDS + weight stream |
| `linear.head_tied` | 1.0 | 358.27 | 899879 | 0.9 | 111.252 | 0.993 | 313.3 | 2.84 | 299.1 | Walk/LUT decompression + x LDS + weight stream |
| `linear.ffn_down` | 24.0 | 335.23 | 842002 | 38.2 | 66.473 | 0.098 | 198.6 | 1.80 | 178.7 | Walk/LUT decompression + x LDS + weight stream |
| `linear.gdn_qkv_z` | 18.0 | 300.56 | 754928 | 19.1 | 66.139 | 0.516 | 221.8 | 2.01 | 177.8 | Walk/LUT decompression + x LDS + weight stream |
| `linear.gdn_output` | 18.0 | 116.03 | 291445 | 15.9 | 16.667 | 0.074 | 144.3 | 1.30 | 44.8 | Walk/LUT decompression + x LDS + weight stream |
| `gdn.recurrent` | 18.0 | 77.44 | 194498 | 15.7 | 19.245 | 18.948 | 493.2 | 0.37 | 51.7 | FP32 state 2 MB/layer; 493 GB/s > DRAM probe (Infinity-Cache resident) |
| `linear.attn_qkv` | 6.0 | 74.86 | 188017 | 8.2 | 13.789 | 0.061 | 185.0 | 1.68 | 37.1 | Walk/LUT decompression + x LDS + weight stream |
| `rotate.ffn_intermediate` | 24.0 | 42.26 | 106137 | 21.3 | 0.885 | 0.903 | 42.3 | 0.03 | 2.4 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `gdn.norm_control` | 18.0 | 39.85 | 100093 | 19.9 | 4.940 | 0.076 | 125.9 | 0.00 | 13.3 | 32 blocks/token recompute RMSNorm; latency/launch |
| `attention.causal_gqa` | 6.0 | 38.96 | 97863 | 5.8 | 1.991 | 0.025 | 51.7 | 0.05 | 5.4 | short-context grid 1x8; KV latency + launch floor |
| `linear.attn_output` | 6.0 | 35.79 | 89894 | 5.3 | 5.556 | 0.025 | 155.9 | 1.41 | 14.9 | Walk/LUT decompression + x LDS + weight stream |
| `rotate.ffn_input` | 24.0 | 31.84 | 79973 | 25.3 | 0.295 | 0.301 | 18.7 | 0.01 | 0.8 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rotate.gdn_output` | 18.0 | 27.11 | 68089 | 17.0 | 0.221 | 0.226 | 16.5 | 0.01 | 0.6 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.post_attention` | 24.0 | 26.52 | 66621 | 20.3 | 0.295 | 0.098 | 14.8 | 0.01 | 0.8 | elementwise/norm latency + ~0.6 us launch floor |
| `gdn.gated_norm_silu` | 18.0 | 24.78 | 62232 | 19.0 | 0.157 | 0.074 | 9.3 | 0.01 | 0.4 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.gdn_input` | 18.0 | 23.01 | 57783 | 16.0 | 0.221 | 0.226 | 19.4 | 0.01 | 0.6 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `gdn.conv_silu_split` | 18.0 | 20.67 | 51920 | 18.6 | 2.875 | 0.885 | 181.9 | 0.00 | 7.7 | 24-block channel grid; latency |
| `attention.norm_rope` | 6.0 | 17.36 | 43613 | 5.0 | 0.068 | 0.031 | 5.7 | 0.00 | 0.2 | elementwise/norm latency + ~0.6 us launch floor |
| `swiglu.ffn_activation` | 24.0 | 8.26 | 20745 | 17.8 | 1.180 | 0.295 | 178.5 | 0.07 | 3.2 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.attn_output` | 6.0 | 8.08 | 20301 | 5.5 | 0.074 | 0.075 | 18.4 | 0.01 | 0.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `gdn.normalize_qk` | 18.0 | 7.59 | 19060 | 16.2 | 0.147 | 0.295 | 58.3 | 0.03 | 0.4 | small-grid latency/launch |
| `embedding.gather_inverse` | 1.0 | 7.28 | 18285 | 1.0 | 0.009 | 0.004 | 1.7 | 0.00 | 0.0 | 1-block/two-kernel launch-latency bound |
| `rotate.attn_input` | 6.0 | 6.85 | 17196 | 4.7 | 0.074 | 0.075 | 21.8 | 0.02 | 0.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.attn_input` | 6.0 | 6.38 | 16023 | 5.3 | 0.074 | 0.025 | 15.4 | 0.01 | 0.2 | elementwise/norm latency + ~0.6 us launch floor |
| `argmax.logits` | 1.0 | 5.91 | 14850 | 1.6 | 0.994 | 0.002 | 168.5 | 0.00 | 2.7 | 1-block/two-kernel launch-latency bound |
| `sigmoid_mul.attn_gate` | 6.0 | 2.05 | 5160 | 5.3 | 0.049 | 0.025 | 35.9 | 0.02 | 0.1 | elementwise/norm latency + ~0.6 us launch floor |
| `kv.append` | 6.0 | 1.54 | 3857 | 5.3 | 0.012 | 0.012 | 16.0 | 0.00 | 0.0 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.head_input` | 1.0 | 1.21 | 3030 | 0.8 | 0.012 | 0.013 | 20.6 | 0.02 | 0.0 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.final` | 1.0 | 1.07 | 2683 | 0.7 | 0.012 | 0.004 | 15.3 | 0.01 | 0.0 | elementwise/norm latency + ~0.6 us launch floor |

#### Prefill T=24 op table (A16)

| Component | Calls | dev us | cycles | host us | read MB | write MB | GB/s | TFLOP/s | read/372GB/s us | Why the gap / bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `linear.ffn_down` | 24.0 | 2769.64 | 6956580 | 32.4 | 406.269 | 2.359 | 147.5 | 5.23 | 1092.2 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.ffn_gate` | 24.0 | 2644.72 | 6642815 | 23.7 | 398.878 | 14.156 | 156.2 | 5.48 | 1072.3 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.ffn_up` | 24.0 | 2633.48 | 6614583 | 25.7 | 398.878 | 14.156 | 156.8 | 5.50 | 1072.3 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.gdn_qkv` | 18.0 | 1976.96 | 4965584 | 18.4 | 299.158 | 10.617 | 156.7 | 5.50 | 804.3 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.gdn_output` | 18.0 | 745.92 | 1873547 | 276.6 | 102.747 | 1.769 | 140.1 | 4.86 | 276.2 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.gdn_z` | 18.0 | 716.84 | 1800506 | 17.7 | 100.977 | 1.769 | 143.3 | 5.06 | 271.5 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.attn_q_gate` | 6.0 | 460.28 | 1156098 | 8.1 | 66.689 | 1.180 | 147.5 | 5.25 | 179.3 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `gdn.recurrent` | 18.0 | 360.28 | 904925 | 16.4 | 27.777 | 20.644 | 134.4 | 1.89 | 74.7 | FP32 state 2 MB/layer; 493 GB/s > DRAM probe (Infinity-Cache resident) |
| `linear.head_tied` | 1.0 | 354.80 | 891161 | 1.3 | 111.252 | 0.993 | 316.4 | 2.87 | 299.1 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.attn_output` | 6.0 | 249.00 | 625420 | 10.5 | 34.249 | 0.590 | 139.9 | 4.85 | 92.1 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `gdn.conv_silu_split` | 18.0 | 139.04 | 349231 | 16.8 | 13.050 | 5.972 | 136.8 | 0.00 | 35.1 | 24-block channel grid; latency |
| `gdn.norm_control` | 18.0 | 129.72 | 325821 | 17.7 | 118.555 | 1.825 | 928.0 | 0.00 | 318.7 | 32 blocks/token recompute RMSNorm; latency/launch |
| `rotate.ffn_intermediate` | 24.0 | 100.40 | 252177 | 22.0 | 7.668 | 21.676 | 292.3 | 0.32 | 20.6 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `linear.attn_v` | 6.0 | 78.52 | 197221 | 8.4 | 8.887 | 0.147 | 115.1 | 3.85 | 23.9 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `linear.attn_k` | 6.0 | 78.44 | 197020 | 8.3 | 8.887 | 0.147 | 115.2 | 3.85 | 23.9 | GEMM 4-token tiles x6 weight reread + Walk/LUT issue; VGPR/occupancy cap |
| `swiglu.ffn_activation` | 24.0 | 55.84 | 140255 | 22.9 | 28.312 | 7.078 | 633.8 | 0.25 | 76.1 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.ffn_input` | 24.0 | 41.00 | 102981 | 22.5 | 2.556 | 7.225 | 238.6 | 0.26 | 6.9 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rotate.gdn_output` | 18.0 | 34.24 | 86002 | 17.0 | 1.917 | 5.419 | 214.3 | 0.23 | 5.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rotate.gdn_input` | 18.0 | 34.24 | 86002 | 21.9 | 1.917 | 5.419 | 214.3 | 0.23 | 5.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.post_attention` | 24.0 | 34.00 | 85399 | 20.4 | 2.556 | 2.359 | 144.6 | 0.17 | 6.9 | elementwise/norm latency + ~0.6 us launch floor |
| `attention.causal_gqa` | 6.0 | 31.80 | 79873 | 4.9 | 14.746 | 0.590 | 482.2 | 0.89 | 39.6 | short-context grid 1x8; KV latency + launch floor |
| `gdn.gated_norm_silu` | 18.0 | 28.44 | 71434 | 16.9 | 3.548 | 1.769 | 187.0 | 0.16 | 9.5 | elementwise/norm latency + ~0.6 us launch floor |
| `attention.norm_rope` | 6.0 | 19.44 | 48828 | 5.6 | 1.339 | 0.737 | 106.8 | 0.00 | 3.6 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.attn_output` | 6.0 | 13.28 | 33356 | 5.8 | 0.639 | 1.806 | 184.1 | 0.20 | 1.7 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rotate.attn_input` | 6.0 | 12.80 | 32150 | 5.7 | 0.639 | 1.806 | 191.0 | 0.21 | 1.7 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `gdn.normalize_qk` | 18.0 | 11.24 | 28232 | 14.7 | 3.539 | 7.078 | 944.6 | 0.47 | 9.5 | small-grid latency/launch |
| `rmsnorm.attn_input` | 6.0 | 8.24 | 20697 | 4.3 | 0.639 | 0.590 | 149.1 | 0.18 | 1.7 | elementwise/norm latency + ~0.6 us launch floor |
| `embedding.gather_inverse` | 1.0 | 7.88 | 19792 | 4.0 | 0.019 | 0.098 | 14.9 | 0.00 | 0.1 | 1-block/two-kernel launch-latency bound |
| `argmax.logits` | 1.0 | 6.28 | 15774 | 2.3 | 0.994 | 0.002 | 158.7 | 0.00 | 2.7 | 1-block/two-kernel launch-latency bound |
| `sigmoid_mul.attn_gate` | 6.0 | 5.96 | 14970 | 9.1 | 1.180 | 0.590 | 296.9 | 0.20 | 3.2 | elementwise/norm latency + ~0.6 us launch floor |
| `kv.append` | 6.0 | 1.80 | 4521 | 6.2 | 0.295 | 0.295 | 327.7 | 0.00 | 0.8 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.head_input` | 1.0 | 1.76 | 4421 | 4.1 | 0.106 | 0.301 | 231.6 | 0.25 | 0.3 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.final` | 1.0 | 1.52 | 3818 | 0.8 | 0.106 | 0.098 | 134.7 | 0.16 | 0.3 | elementwise/norm latency + ~0.6 us launch floor |

#### Decode kernel rows by kernel type (A16, per token)

| Kernel | calls/tok | avg us | dev us/tok | cycles/tok | grid | block | dyn LDS B | read MB/tok | write MB/tok |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| `linear_a16fast_gemv_fused_kernel<M0,M0,M0>` | 24.0 | 21.42 | 514.19 | 1291514 | [(256, 1, 1)] | [(256, 1, 1)] | [14976] | 132.225 | 1.180 |
| `linear_a16fast_gemv_kernel<G16,M0,NB16,L1>` | 1.0 | 358.27 | 358.27 | 899879 | [(256, 1, 1)] | [(256, 1, 1)] | [14976] | 111.252 | 0.993 |
| `linear_a16fast_gemv_kernel<G16,M2,NB48,L1>` | 24.0 | 13.97 | 335.23 | 842002 | [(128, 1, 1)] | [(256, 1, 1)] | [24192] | 66.473 | 0.098 |
| `linear_a16fast_gemv_fused_kernel<M0,M1,M0>` | 18.0 | 16.70 | 300.56 | 754928 | [(256, 1, 1)] | [(256, 1, 1)] | [14976] | 66.139 | 0.516 |
| `linear_a16fast_gemv_kernel<G16,M2,NB16,L1>` | 24.0 | 6.33 | 151.82 | 381338 | [(128, 1, 1)] | [(256, 1, 1)] | [14976] | 22.223 | 0.098 |
| `rotate_bf16_fused_a16fast_kernel` | 97.0 | 1.45 | 140.35 | 352510 | [(4, 1, 1), (12, 1, 1)] | [(256, 1, 1)] | [0] | 1.782 | 1.819 |
| `gdn_recurrent_decode_alpha_kernel` | 18.0 | 4.30 | 77.44 | 194498 | [(256, 1, 1)] | [(256, 1, 1)] | [0] | 19.245 | 18.948 |
| `linear_a16fast_gemv_fused_kernel<M1,M1,M1>` | 6.0 | 12.48 | 74.86 | 188017 | [(256, 1, 1)] | [(256, 1, 1)] | [14976] | 13.789 | 0.061 |
| `gdn_norm_control_parallel_alpha_kernel` | 18.0 | 2.21 | 39.85 | 100093 | [(32, 1, 1)] | [(256, 1, 1)] | [0] | 4.940 | 0.076 |
| `attention_forward_default_kernel` | 6.0 | 6.49 | 38.96 | 97863 | [(1, 8, 1)] | [(256, 1, 1)] | [0] | 1.991 | 0.025 |
| `rmsnorm_bf16_f32_gain_kernel` | 31.0 | 1.10 | 33.97 | 85327 | [(1, 1, 1)] | [(256, 1, 1)] | [0] | 0.381 | 0.127 |
| `gdn_gated_norm_silu_kernel` | 18.0 | 1.38 | 24.78 | 62232 | [(2, 1, 1)] | [(256, 1, 1)] | [0] | 0.157 | 0.074 |
| `gdn_conv_silu_split_kernel` | 18.0 | 1.15 | 20.67 | 51920 | [(24, 1, 1)] | [(256, 1, 1)] | [0] | 2.875 | 0.885 |
| `attention_norm_rope_kernel` | 6.0 | 2.89 | 17.36 | 43613 | [(2, 1, 1)] | [(256, 1, 1)] | [0] | 0.068 | 0.031 |
| `swiglu_f32_to_bf16_kernel` | 24.0 | 0.34 | 8.26 | 20745 | [(24, 1, 1)] | [(256, 1, 1)] | [0] | 1.180 | 0.295 |
| `gdn_normalize_qk_kernel` | 18.0 | 0.42 | 7.59 | 19060 | [(4, 1, 1)] | [(256, 1, 1)] | [0] | 0.147 | 0.295 |
| `embedding_gather_kernel` | 1.0 | 7.28 | 7.28 | 18285 | [(1, 1, 1)] | [(256, 1, 1)] | [0] | 0.009 | 0.004 |
| `argmax_partial_kernel` | 1.0 | 4.64 | 4.64 | 11645 | [(256, 1, 1)] | [(256, 1, 1)] | [0] | 0.992 | 0.002 |
| `sigmoid_mul_gate_kernel` | 6.0 | 0.34 | 2.05 | 5160 | [(8, 1, 1)] | [(256, 1, 1)] | [0] | 0.049 | 0.025 |
| `append_kv_default_kernel` | 6.0 | 0.26 | 1.54 | 3857 | [(2, 1, 1)] | [(256, 1, 1)] | [0] | 0.012 | 0.012 |
| `argmax_final_kernel` | 1.0 | 1.28 | 1.28 | 3205 | [(1, 1, 1)] | [(256, 1, 1)] | [0] | 0.002 | 0.000 |

### 3.2 A8 route (`AllowA8 opt-in a8-dot4`)

Trace device totals: prefill T=24 **dev 8595.4 us**, span 8906.8 us, gap 311.4 us
(420 kernels; per-kernel gap median 0.64 us); decode T=1 **dev 1848.1 us**, span 2124.4 us,
gap 276.2 us (366 kernels, 365 ops; median positive gap 0.64 us, mean 0.79 us;
host submit sum ~318 us/token, overlapped; untraced wall 9.393 ms / 2.204 ms/tok; wall includes
first-launch/read_argmax/final output-copy sync outside the kernel timeline). Linear projections are 1,432.1 us (A8) in the decode table below;
non-linear kernels plus dispatch make up the remaining 416.0 us of device time.

#### Decode T=1 per-token op table (A8)

| Component | Calls | dev us | cycles | host us | read MB | write MB | GB/s | TFLOP/s | read/372GB/s us | Why the gap / bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `linear.ffn_gate_up` | 24.0 | 440.79 | 1107137 | 30.3 | 132.182 | 1.180 | 302.6 | 2.74 | 355.4 | Walk + int8 dot4 issue + x LDS + weight stream |
| `linear.head_tied` | 1.0 | 352.51 | 885405 | 1.0 | 111.250 | 0.993 | 318.4 | 2.89 | 299.1 | Walk + int8 dot4 issue + x LDS + weight stream |
| `linear.ffn_down` | 24.0 | 245.10 | 615636 | 38.6 | 66.344 | 0.098 | 271.1 | 2.46 | 178.4 | Walk + int8 dot4 issue + x LDS + weight stream |
| `linear.gdn_qkv_z` | 18.0 | 230.67 | 579382 | 19.5 | 66.106 | 0.516 | 288.8 | 2.62 | 177.7 | Walk + int8 dot4 issue + x LDS + weight stream |
| `linear.gdn_output` | 18.0 | 81.57 | 204886 | 19.6 | 16.635 | 0.074 | 204.8 | 1.85 | 44.7 | Walk + int8 dot4 issue + x LDS + weight stream |
| `gdn.recurrent` | 18.0 | 77.20 | 193905 | 16.1 | 19.245 | 18.948 | 494.7 | 0.37 | 51.7 | FP32 state 2 MB/layer; 493 GB/s > DRAM probe (Infinity-Cache resident) |
| `linear.attn_qkv` | 6.0 | 55.68 | 139856 | 6.1 | 13.778 | 0.061 | 248.5 | 2.26 | 37.0 | Walk + int8 dot4 issue + x LDS + weight stream |
| `gdn.norm_control` | 18.0 | 40.99 | 102948 | 19.5 | 4.940 | 0.076 | 122.4 | 0.00 | 13.3 | 32 blocks/token recompute RMSNorm; latency/launch |
| `attention.causal_gqa` | 6.0 | 38.61 | 96988 | 5.7 | 1.991 | 0.025 | 52.2 | 0.05 | 5.4 | short-context grid 1x8; KV latency + launch floor |
| `rotate.ffn_intermediate` | 24.0 | 36.43 | 91505 | 23.2 | 0.885 | 0.774 | 45.5 | 0.04 | 2.4 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rotate.ffn_input` | 24.0 | 29.50 | 74104 | 23.6 | 0.295 | 0.258 | 18.7 | 0.01 | 0.8 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.post_attention` | 24.0 | 26.34 | 66154 | 20.4 | 0.295 | 0.098 | 14.9 | 0.01 | 0.8 | elementwise/norm latency + ~0.6 us launch floor |
| `linear.attn_output` | 6.0 | 25.73 | 64615 | 6.2 | 5.545 | 0.025 | 216.5 | 1.96 | 14.9 | Walk + int8 dot4 issue + x LDS + weight stream |
| `rotate.gdn_input` | 18.0 | 24.79 | 62275 | 18.3 | 0.221 | 0.194 | 16.7 | 0.01 | 0.6 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `gdn.gated_norm_silu` | 18.0 | 24.28 | 60975 | 17.0 | 0.157 | 0.074 | 9.5 | 0.01 | 0.4 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.gdn_output` | 18.0 | 24.23 | 60855 | 17.9 | 0.221 | 0.194 | 17.1 | 0.01 | 0.6 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `gdn.conv_silu_split` | 18.0 | 20.81 | 52280 | 15.5 | 2.875 | 0.885 | 180.7 | 0.00 | 7.7 | 24-block channel grid; latency |
| `attention.norm_rope` | 6.0 | 17.32 | 43493 | 7.4 | 0.068 | 0.031 | 5.7 | 0.00 | 0.2 | elementwise/norm latency + ~0.6 us launch floor |
| `swiglu.ffn_activation` | 24.0 | 8.31 | 20868 | 18.9 | 1.180 | 0.295 | 177.5 | 0.07 | 3.2 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.attn_output` | 6.0 | 7.88 | 19799 | 6.2 | 0.074 | 0.065 | 17.5 | 0.01 | 0.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `embedding.gather_inverse` | 1.0 | 7.36 | 18496 | 0.8 | 0.009 | 0.004 | 1.7 | 0.00 | 0.0 | 1-block/two-kernel launch-latency bound |
| `gdn.normalize_qk` | 18.0 | 7.08 | 17790 | 16.9 | 0.147 | 0.295 | 62.5 | 0.03 | 0.4 | small-grid latency/launch |
| `rotate.attn_input` | 6.0 | 6.53 | 16399 | 6.0 | 0.074 | 0.065 | 21.2 | 0.02 | 0.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.attn_input` | 6.0 | 6.37 | 16001 | 5.0 | 0.074 | 0.025 | 15.4 | 0.01 | 0.2 | elementwise/norm latency + ~0.6 us launch floor |
| `argmax.logits` | 1.0 | 6.29 | 15787 | 1.8 | 0.994 | 0.002 | 158.5 | 0.00 | 2.7 | 1-block/two-kernel launch-latency bound |
| `sigmoid_mul.attn_gate` | 6.0 | 2.00 | 5030 | 5.8 | 0.049 | 0.025 | 36.8 | 0.02 | 0.1 | elementwise/norm latency + ~0.6 us launch floor |
| `kv.append` | 6.0 | 1.56 | 3925 | 6.3 | 0.012 | 0.012 | 15.7 | 0.00 | 0.0 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.head_input` | 1.0 | 1.12 | 2803 | 0.8 | 0.012 | 0.011 | 20.6 | 0.02 | 0.0 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.final` | 1.0 | 1.06 | 2667 | 0.8 | 0.012 | 0.004 | 15.4 | 0.01 | 0.0 | elementwise/norm latency + ~0.6 us launch floor |

#### Prefill T=24 op table (A8)

| Component | Calls | dev us | cycles | host us | read MB | write MB | GB/s | TFLOP/s | read/372GB/s us | Why the gap / bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `linear.ffn_down` | 24.0 | 1591.92 | 3998468 | 26.3 | 403.172 | 2.359 | 254.7 | 9.11 | 1083.9 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.ffn_gate` | 24.0 | 1531.52 | 3846760 | 33.7 | 397.846 | 14.156 | 269.0 | 9.46 | 1069.6 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.ffn_up` | 24.0 | 1514.16 | 3803157 | 23.7 | 397.846 | 14.156 | 272.1 | 9.57 | 1069.6 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.gdn_qkv` | 18.0 | 1139.24 | 2861460 | 24.8 | 298.384 | 10.617 | 271.2 | 9.54 | 802.2 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.gdn_output` | 18.0 | 436.76 | 1097022 | 282.8 | 101.973 | 1.769 | 237.5 | 8.30 | 274.1 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.gdn_z` | 18.0 | 428.64 | 1076627 | 18.7 | 100.203 | 1.769 | 237.9 | 8.45 | 269.4 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `gdn.recurrent` | 18.0 | 361.84 | 908843 | 16.5 | 27.777 | 20.644 | 133.8 | 1.88 | 74.7 | FP32 state 2 MB/layer; 493 GB/s > DRAM probe (Infinity-Cache resident) |
| `linear.head_tied` | 1.0 | 345.28 | 867249 | 4.8 | 111.250 | 0.993 | 325.1 | 2.95 | 299.1 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.attn_q_gate` | 6.0 | 269.16 | 676056 | 9.4 | 66.431 | 1.180 | 251.2 | 8.98 | 178.6 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.attn_output` | 6.0 | 144.84 | 363799 | 7.3 | 33.991 | 0.590 | 238.8 | 8.34 | 91.4 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `gdn.conv_silu_split` | 18.0 | 139.36 | 350034 | 19.5 | 13.050 | 5.972 | 136.5 | 0.00 | 35.1 | 24-block channel grid; latency |
| `gdn.norm_control` | 18.0 | 129.32 | 324817 | 17.6 | 118.555 | 1.825 | 930.9 | 0.00 | 318.7 | 32 blocks/token recompute RMSNorm; latency/launch |
| `rotate.ffn_intermediate` | 24.0 | 111.40 | 279806 | 26.7 | 7.668 | 18.579 | 235.6 | 0.29 | 20.6 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `swiglu.ffn_activation` | 24.0 | 56.16 | 141059 | 22.7 | 28.312 | 7.078 | 630.2 | 0.25 | 76.1 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.ffn_input` | 24.0 | 45.72 | 114836 | 29.1 | 2.556 | 6.193 | 191.4 | 0.23 | 6.9 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `linear.attn_v` | 6.0 | 45.36 | 113932 | 6.0 | 8.628 | 0.147 | 193.5 | 6.66 | 23.2 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `linear.attn_k` | 6.0 | 45.28 | 113731 | 5.4 | 8.628 | 0.147 | 193.8 | 6.67 | 23.2 | GEMM 4-token tiles x6 weight reread + Walk + sdot4 issue; VGPR/occupancy cap |
| `rotate.gdn_output` | 18.0 | 37.68 | 94642 | 16.8 | 1.917 | 4.645 | 174.1 | 0.21 | 5.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rotate.gdn_input` | 18.0 | 37.68 | 94642 | 17.6 | 1.917 | 4.645 | 174.1 | 0.21 | 5.2 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.post_attention` | 24.0 | 32.84 | 82485 | 18.6 | 2.556 | 2.359 | 149.7 | 0.18 | 6.9 | elementwise/norm latency + ~0.6 us launch floor |
| `attention.causal_gqa` | 6.0 | 31.48 | 79069 | 4.8 | 14.746 | 0.590 | 487.1 | 0.90 | 39.6 | short-context grid 1x8; KV latency + launch floor |
| `gdn.gated_norm_silu` | 18.0 | 29.20 | 73342 | 15.0 | 3.548 | 1.769 | 182.1 | 0.15 | 9.5 | elementwise/norm latency + ~0.6 us launch floor |
| `attention.norm_rope` | 6.0 | 19.36 | 48627 | 5.1 | 1.339 | 0.737 | 107.3 | 0.00 | 3.6 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.attn_output` | 6.0 | 13.92 | 34963 | 5.5 | 0.639 | 1.548 | 157.1 | 0.19 | 1.7 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rotate.attn_input` | 6.0 | 13.84 | 34762 | 5.6 | 0.639 | 1.548 | 158.0 | 0.19 | 1.7 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `gdn.normalize_qk` | 18.0 | 9.36 | 23510 | 15.0 | 3.539 | 7.078 | 1134.3 | 0.57 | 9.5 | small-grid latency/launch |
| `rmsnorm.attn_input` | 6.0 | 8.40 | 21099 | 6.7 | 0.639 | 0.590 | 146.3 | 0.18 | 1.7 | elementwise/norm latency + ~0.6 us launch floor |
| `embedding.gather_inverse` | 1.0 | 8.04 | 20194 | 3.9 | 0.019 | 0.098 | 14.6 | 0.00 | 0.1 | 1-block/two-kernel launch-latency bound |
| `argmax.logits` | 1.0 | 6.56 | 16477 | 2.3 | 0.994 | 0.002 | 151.9 | 0.00 | 2.7 | 1-block/two-kernel launch-latency bound |
| `sigmoid_mul.attn_gate` | 6.0 | 5.80 | 14568 | 8.5 | 1.180 | 0.590 | 305.1 | 0.20 | 3.2 | elementwise/norm latency + ~0.6 us launch floor |
| `kv.append` | 6.0 | 1.96 | 4923 | 6.3 | 0.295 | 0.295 | 300.9 | 0.00 | 0.8 | elementwise/norm latency + ~0.6 us launch floor |
| `rotate.head_input` | 1.0 | 1.96 | 4923 | 1.0 | 0.106 | 0.258 | 186.0 | 0.23 | 0.3 | latency-bound small grid (4/12/24 blocks), FWHT+quant serial; launch floor |
| `rmsnorm.final` | 1.0 | 1.36 | 3416 | 0.8 | 0.106 | 0.098 | 150.6 | 0.18 | 0.3 | elementwise/norm latency + ~0.6 us launch floor |

#### Decode kernel rows by kernel type (A8, per token)

| Kernel | calls/tok | avg us | dev us/tok | cycles/tok | grid | block | dyn LDS B | read MB/tok | write MB/tok |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| `linear_a8_gemv_fused_kernel<M0,M0,M0>` | 24.0 | 18.37 | 440.79 | 1107137 | [(256, 1, 1)] | [(256, 1, 1)] | [2816] | 132.182 | 1.180 |
| `linear_a8_gemv_kernel<G16,M0,NB16>` | 1.0 | 352.51 | 352.51 | 885405 | [(256, 1, 1)] | [(256, 1, 1)] | [2816] | 111.250 | 0.993 |
| `linear_a8_gemv_kernel<G16,M2,NB48>` | 24.0 | 10.21 | 245.10 | 615636 | [(128, 1, 1)] | [(256, 1, 1)] | [8448] | 66.344 | 0.098 |
| `linear_a8_gemv_fused_kernel<M0,M1,M0>` | 18.0 | 12.82 | 230.67 | 579382 | [(256, 1, 1)] | [(256, 1, 1)] | [2816] | 66.106 | 0.516 |
| `rotate_bf16_fused_a8_kernel` | 97.0 | 1.35 | 130.48 | 327740 | [(4, 1, 1), (12, 1, 1)] | [(256, 1, 1)] | [0] | 1.782 | 1.559 |
| `linear_a8_gemv_kernel<G16,M2,NB16>` | 24.0 | 4.47 | 107.30 | 269500 | [(128, 1, 1)] | [(256, 1, 1)] | [2816] | 22.180 | 0.098 |
| `gdn_recurrent_decode_alpha_kernel` | 18.0 | 4.29 | 77.20 | 193905 | [(256, 1, 1)] | [(256, 1, 1)] | [0] | 19.245 | 18.948 |
| `linear_a8_gemv_fused_kernel<M1,M1,M1>` | 6.0 | 9.28 | 55.68 | 139856 | [(256, 1, 1)] | [(256, 1, 1)] | [2816] | 13.778 | 0.061 |
| `gdn_norm_control_parallel_alpha_kernel` | 18.0 | 2.28 | 40.99 | 102948 | [(32, 1, 1)] | [(256, 1, 1)] | [0] | 4.940 | 0.076 |
| `attention_forward_default_kernel` | 6.0 | 6.44 | 38.61 | 96988 | [(1, 8, 1)] | [(256, 1, 1)] | [0] | 1.991 | 0.025 |
| `rmsnorm_bf16_f32_gain_kernel` | 31.0 | 1.09 | 33.77 | 84822 | [(1, 1, 1)] | [(256, 1, 1)] | [0] | 0.381 | 0.127 |
| `gdn_gated_norm_silu_kernel` | 18.0 | 1.35 | 24.28 | 60975 | [(2, 1, 1)] | [(256, 1, 1)] | [0] | 0.157 | 0.074 |
| `gdn_conv_silu_split_kernel` | 18.0 | 1.16 | 20.81 | 52280 | [(24, 1, 1)] | [(256, 1, 1)] | [0] | 2.875 | 0.885 |
| `attention_norm_rope_kernel` | 6.0 | 2.89 | 17.32 | 43493 | [(2, 1, 1)] | [(256, 1, 1)] | [0] | 0.068 | 0.031 |
| `swiglu_f32_to_bf16_kernel` | 24.0 | 0.35 | 8.31 | 20868 | [(24, 1, 1)] | [(256, 1, 1)] | [0] | 1.180 | 0.295 |
| `embedding_gather_kernel` | 1.0 | 7.36 | 7.36 | 18496 | [(1, 1, 1)] | [(256, 1, 1)] | [0] | 0.009 | 0.004 |
| `gdn_normalize_qk_kernel` | 18.0 | 0.39 | 7.08 | 17790 | [(4, 1, 1)] | [(256, 1, 1)] | [0] | 0.147 | 0.295 |
| `argmax_partial_kernel` | 1.0 | 5.02 | 5.02 | 12598 | [(256, 1, 1)] | [(256, 1, 1)] | [0] | 0.992 | 0.002 |
| `sigmoid_mul_gate_kernel` | 6.0 | 0.33 | 2.00 | 5030 | [(8, 1, 1)] | [(256, 1, 1)] | [0] | 0.049 | 0.025 |
| `append_kv_default_kernel` | 6.0 | 0.26 | 1.56 | 3925 | [(2, 1, 1)] | [(256, 1, 1)] | [0] | 0.012 | 0.012 |
| `argmax_final_kernel` | 1.0 | 1.27 | 1.27 | 3189 | [(1, 1, 1)] | [(256, 1, 1)] | [0] | 0.002 | 0.000 |


### 3.3 Cross-route linear roofline and root causes

| Route / phase | Linear dev | Weight bytes counted | Weight-stream floor at 371.97 GB/s | Achieved weight bandwidth | Useful TFLOP/s | Measured dot anchor |
|---|---:|---:|---:|---:|---:|---|
| A16 decode T=1 | 1,734.9 us/token | 411.3 MB | 1,105.7 us | 237.1 GB/s (63.7% probe) | 2.17 | 19.1% of 11.389 TFLOP/s dot2; 8.2% of official FP16 26.43 |
| A8 decode T=1 | 1,432.1 us/token | 411.3 MB | 1,105.7 us | 287.2 GB/s (77.2% probe) | 2.63 | int8 dot4 path; 77.2% of probe bandwidth |
| A16 prefill T=24 | 12,708.6 us | 6 tiles x 411.3 MB = ~2.47 GB linear read | 6.63 ms weight floor; 5.87 ms dot2 compute floor | 147-157 GB/s op-level | linear 5.26, whole prefill 4.85 dev / 4.57 wall | linear 46.2% of measured dot2 11.389 TFLOP/s; whole 42.6% |
| A8 prefill T=24 | 7,492.2 us | same 6-tile dispatch | 6.63 ms weight floor; 2.94 ms dot4 compute floor | 237-272 GB/s op-level | linear 8.92, whole prefill 7.78 dev / 7.12 wall | linear 39.3% of measured dot4 22.701 TOP/s; whole 34.3% |

Root-cause attribution (evidence-backed):
1. **Decode linear is memory + Walk/LUT instruction-issue bound, not dot throughput.** Achieved
   weight stream is 64% (A16) / 77% (A8) of the measured 372 GB/s read probe. Head (111 MB) reaches
   310 GB/s (83% of probe, 299 us floor vs 358 us). Small/medium projections have lower effective
   bandwidth because per-block LUT copy (10,368 B, interleaved conflict-free layout) and activation
   staging are amortized over only 1-3 row tiles: gdn_output 6.33 us per 0.92 MB call (128 blocks,
   1 tile/block), attn_qkv 12.5 us per 2.3 MB call. Fused decode GEMV (FFN gate+up, GDN qkv+z,
   attention q/k/v) shares one activation/LDS load and launch across matrices and raised FFN
   gate+up from separate ~27.6 us to 21.4 us/call; A16 ffn_down remains 13.97 us/call because
   k=6144 needs 24,192 B dynamic LDS (lower residency). The block walk/LUT decompression dominates
   issued instructions (measured ~0.7-0.8 warp instructions per weight byte; dot2 is only 8/46
   instructions in the main inner iteration); the conflict-free interleaved LUT layout cut LUT address
   arithmetic from 6 to 2 instructions/lookup and delivered ~5% decode / prefill gain.
2. **Prefill linear is dot2/dot4 issue + 6x weight reread + VGPR occupancy bound.** A16 dispatch uses
   MaxCols=4 GEMM (grid.y=6 for T=24) because Cols8/Cols16 regressed from VGPR pressure/spills
   (Cols8 87 VGPR + private spill, Cols16 141 VGPR + 80 B spill); Cols4 with the read-only global
   648 B LUT beat LDS-copy LUT (14.62 vs 16.10 ms). A8 Cols4 (80 VGPR, no spill) beat Cols8 (97-103
   VGPR) and Cols16 (156 VGPR) despite higher weight reread. Prefill reads each weight tile 6 times,
   so memory floor is 6.65 ms for 24 tokens; measured dot2/dot4 instruction overhead adds ~1.9-2.2x
   over the pure dot2 floor. Per-kernel weight-stream bandwidth is only 147-157 GB/s A16 and
   237-272 GB/s A8 because decompression/issue saturates before DRAM.
3. **Decode nonlinear kernels are latency/launch bounded, not bandwidth bounded.** Rotate producers
   (97 calls/token, 140 us A16 / 130 us A8) launch only 4 or 12 small blocks at T=1; after the
   8-warp parallel slice-quantization rewrite they average 1.35-1.45 us/call with dynamic LDS 0
   and read/write <0.02 MB/call. GDN recurrent decode kernel (256 blocks x 256 threads, one block
   per 8 dv rows sharing q/k/v/alpha/beta) moves 38.2 MB/token in 77.4 us = 493 GB/s, above the
   372 GB/s DRAM probe because the 18 MB state working set is Infinity-Cache resident. Every
   norm/elementwise op is ~0.3-1.4 us per call near the 0.6 us host launch / 0.64 us kernel gap
   floor; total non-linear device time is 426 us A16 / 416 us A8, with 297/276 us more spent in
   per-kernel dispatch gaps.
4. **Host/device synchronization and dispatch.** The decode loop is a device-token chain: head argmax
   writes the next token into the next embedding input and device history; when no configured stop
   token can occur, the host enqueues all 31 decode steps with zero per-token H2D/D2H/sync and
   copies the bounded output history once (trace transfer trap: 2 H2D ops / 192 B total for the two
   generations' prompt ids, 4 D2H ops / 272 B, 0 D2D; allocation trap: 0 calls/bytes during trace).
   A stop-checkable path batches 8 device-chained steps per host copy; this preserves exact stop,
   max-token and context semantics (verified output IDs identical). Kernel launch count dropped
   from 420 to 366 per token via fused projections; the remaining 297 us decode gap is per-kernel
   WDDM dispatch (~0.68-0.81 us/kernel) plus 0.15 ms prefill-to-decode/final output boundary outside
   the kernel span.
5. **Traps (from final traces, two generations including warmup; raw rows in the JSONL files):**
   - Dispatch: A16 23,532 kernels / 23,468 ops, `host_submit_sum_ms=31.96`, `max_gap_us=5996.5`
     (generation/reset boundary), `sum_positive_gap_us=26,062`; A8 23,532 kernels,
     `host_submit_sum_ms=32.68`, `max_gap_us=6113.9`. Per decode token: 366 kernels, 365 ops,
     ~0.87-0.90 us host submit/kernel (overlapped).
   - Memory: A16 total read 31.99 GB / write 1.87 GB, 174.8 GB/s aggregate over 193.6 ms trace
     span (includes prefill rereads + warmup); A8 read 31.95 GB / 1.84 GB, 207.7 GB/s. Linear decode
     component mapping above gives 237.1 GB/s A16 / 287.2 GB/s A8 on 411.3 MB/token.
   - Synchronization: 6 host syncs across two generations (prefill argmax read + decode final
     output copy per generation, plus state reset), 0 per decode token inside the chain.
   - Allocation: 0 calls / 0 bytes during trace; 21 startup allocations, 473,062,928 B live at trace
     start (model 418,184,448 B + state 19,537,920 B + KV/workspace/decode-output/trace buffers).
   - Transfer: H2D 2 ops/192 B (prompt ids), D2H 4 ops/272 B (8 B prefill argmax + 128 B output
     history per generation), D2D 0; copy device time is not separately timestamped and appears in
     adjacent kernel gaps (stated in the transfer trap row).
   - Dependency: single-stream eager serial chain; per-token decode spine is 366 ordered kernels;
     prefill 420 kernels; no overlap claimed (earlier dual-stream/high-priority probe gave 0.88x
     speedup, rejected).
   - Accuracy: `test_ops` PASS (FP64/CPU oracles for embedding inverse, rotation, exact linear
     lanes8/16, RMSNorm, GDN normalize/gated/conv/recurrent, attention norm/RoPE/default);
     `test_optimized` PASS (bitwise fused A16/A8 linear vs separate GEMV for FFN/GDN/attention
     shapes, extreme-range flags=1 fallback bitwise vs exact for A16/A8, alpha-precomputed GDN
     chunk/decode output+state bitwise vs old g+expf pipeline, argmax device history).
   - Regression: preserved original cycle baseline and all intermediate outputs under
     `profiles/rdna2/baselines/`; trace-off/on floor above; worst rejected regressions recorded in
     section 5.

## 4. Accepted optimization sequence (A16 / A8 decode ms/token and prefill ms)

| Step | A16 prefill | A16 decode | A8 prefill | A8 decode | Evidence / effect |
|---|---:|---:|---:|---:|---|
| Original cycle baseline | 88.115 | 7.154 | 88.115 | 7.154 | exact route saved baseline |
| Session-start optimized (fused rotate prep/multi-block initial) | 16.46 | 3.535 | 9.72 | 3.066 | flag gate fix, generic read-only LUT swapped for interleaved conflict-free LUT later |
| Remove redundant forward sync + device-written decode token ids + single 8B argmax D2H | 16.34 | 3.429 | 9.68 | 2.967 | -3% decode |
| Pre-expanded vector LUT copy from read-only image (instead of integer div/mod init) | 16.33 | 3.383 | - | - | removes dominant small-GEMV init loop |
| Branch-free Walk (`walk_step`, drop t==4 ternary) | 16.25 | 3.326 | 9.48 | 2.613 | removes per-word exec branches; A8 walk also applied |
| Raw `__shfl_xor` DPP instead of `_sync` mask-check branches across ops | 16.24 | 3.320 | 9.48 | 2.61 | removed 80-100 scalar branches per FWHT/reduction kernel |
| 4-warp/8-warp parallel slice quantization rotate producers (no LDS scratch, no atomics) | 16.16 | 3.137 | 9.58 | 2.731 | rotate 3.6 -> 1.45 us/call (A16), 354 -> 140 us/token total; 8-warp best |
| Fused T=1 k=2048 GEMV pairs/triples (A16) | 16.15 | 2.944 | - | - | 24+18+6=48 fewer launches/token; reuses x/LDS/LUT; 54 launches saved total |
| Fused T=1 A8 GEMV + A8 Walk branch removal | 16.15 | 2.944 | 9.51 | 2.491 | A8 decode -13% combined |
| Interleaved [idx][copy] LDS LUT (address mul648 -> shift127) | 16.10 | 2.797 | 9.51 | 2.491 | -4.8% A16 decode; prefill later benefited via global LUT |
| Device-token async decode chain + bounded output history copy | 16.13 | 2.500 | 9.47 | 2.202 | removes per-token host sync/D2H; 31 tokens in one stream chain |
| Stop-checkable 8-step batching (general stop path) | - | default gen 45.4 -> 41.2 ms/16 tok | - | - | exact stop/max/context semantics; output IDs unchanged |
| Read-only global 648 B LUT for multi-token GEMM + A16 Cols4 dispatch | **14.62** | **2.549** | **9.39** | **2.204** | prefill A16 -9.2%; 3-tile weight streams / LDS footprint cut; A8 Cols4 retained |
| Final trace floor + evidence capture | 14.62 | 2.549 | 9.39 | 2.204 | trace-on +0.48% prefill / +0.88% decode |

## 5. Rejected experiments / negative results (kept visible)

- Full unroll of A16 block dot (`#pragma unroll` on t=0..4): regressed decode 3.43 -> 3.58 ms,
  prefill 16.34 -> 16.59 ms (code size/VGPR pressure); reverted to looped branch-free Walk.
- Single-block fused RMSNorm+rotate (4 warps FWHT, 8 warps quantize 64 slices on one CU): A16
  decode 2.504 -> 2.547 ms, A8 2.220 -> 2.233 ms; lost 4x CU parallelism of grid-4 rotate blocks;
  reverted (source restored from backup).
- k=6144 streaming-LDS GEMV (three 16-block chunks to cut 24 KiB smem to 15 KiB): ~25 us decode64
  speedup but changed accumulation/next token (next_after_three 0 -> 220), failing exact route
  expectation; kernel and launcher removed rather than ship a silent numeric change.
- Global read-only LUT for all routes: prefill improved 16.1 -> 15.08 ms but decode regressed
  2.50 -> 2.93 ms (+17%) from per-lookup cache latency; split as LutMode1 (LDS swizzle GEMV) and
  LutMode2 (global GEMM LUT).
- Cols16/MaxCols16 prefill GEMM: A16 16.07 -> 19.68 ms (141 VGPR + spills), A8 9.48 -> 11.49 ms;
  Cols8 with LDS LUT slower than Cols4+global LUT for A16; kept Cols4 global A16 / Cols4 A8.
- Rebuilding the LUT from 648 B base scalar copy instead of vector expanded copy: slightly slower
  decode (2.57 vs 2.56 ms/token decode64), reverted to vector copy.
- Fused linear projection grid caps (128/160/192) and small-GEMV grid divisors: no reproducible
  improvement vs grid=min(row_blocks,256); removed env controls.
- Dual-stream/high-priority overlap probe from prior cycle: no overlap speedup (0.88x), not adopted.
- Per-op HIP event tracing and WDDM event-record nodes: 24-54 us host/event floor; replaced by
  device wall_clock64 slot timestamps.

## 6. Unresolved gaps / next actions

1. A16 logprob deltas vs independent FP64 reference (~0.035 on token 2) remain a documented
   A16-fast/A8 numeric quality delta; need broader perplexity/top-1/KLD sweeps and a decision on
   tightening scaled-FP16/fallback thresholds without losing speed. No cross-route bitwise claim.
2. Decode linear still 1.56x (A16) / 1.29x (A8) above the 1.108 ms weight-stream floor; the main
   residual is Walk/LUT instruction issue and k=6144 LDS residency. The streaming k=6144 idea needs
   a bitwise-correct implementation/root-cause fix before reconsidering; a lower-register Cols8-16
   GEMM or wider LUT/issue reduction could improve prefill toward the 5.9 ms dot2 floor.
3. Non-linear kernels are ~0.42 ms/token in 350+ tiny launches; grid-4 redundant-norm fused
   producers, GDN norm/control sharing, attention KV/gate fusion, and launch-count reduction remain
   opportunities, but earlier single-block producer fusions regressed and must keep CU parallelism.
4. CUDA target no-regression compile is unverified on this Windows box (no nvcc/Linux host).
   ROT4 KV profile, HIP graph/StepArgs capture (the async token chain already gives zero per-token
   H2D/sync for decode but uses the eager stream), and G7 MoE disk streaming (no named target yet)
   are not implemented. G0 direct-to-LDS raw copy probe still reads zeros on this toolchain (ordinary
   LDS staging used). Against the provisional gate: at the measured 371.97 GB/s weight-stream floor
   (1.1057 ms/token for 411.3 MB linear weights), A8 decode 2.204 ms is 1.99x (meets <=2.0x; at the
   official 384 GB/s 1.071 ms anchor it is 2.06x / the 1.089 ms payload anchor 2.02x), while A16
   decode 2.549 ms is 2.30x measured / 2.34x official; P1's >=200 tok/s end-to-end anchor is met by
   both. The <=1.25x stretch (~1.36-1.39 ms) is not met.
