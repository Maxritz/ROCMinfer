# Prepacked native weight ABI - design

Status: design (2026-12-23). No implementation yet. Register: TODO.md.

## Why

Measured on the RX 6700 XT: decode is bandwidth-bound overall, but the
per-format kernels are often *instruction*-bound first:

- Q4_K decode measured 87 GB/s effective in the Qwen4 verify trace
  (Q5_K 155, Q6_K 177, Q8_0 193 on fragmented matrices, 325-368 on dense
  whole-tensor GEMV, sustained DRAM probe 372).
- IQ3_XXS decode measured 75-90 GB/s in isolation with weights that fit the
  96 MB Infinity Cache (q8_0 sees 521 GB/s on the same harness).
- The A8/dot4 route is kept opt-in because the current scalar-scale
  implementation is slower than the optimised FP32 decode path on some
  shapes (163 vs 148 us per grouped gate/up launch on DS2 decode).

The gap is instruction issue per byte, not memory. The GGML block formats
are storage formats: every token pays their bit extraction again.

## Principle

Convert once, read many. A tensor is converted when it enters a cache tier
(dense at startup before pinning, experts when admitted to the host/VRAM
tier) into a layout that the hot kernels consume with plain aligned loads
and no bit unpacking. The stored artifact format stays authoritative on
disk; the native copy lives only in the tiers.

This is the same site as the existing opt-in conversions (`-RQ` requant
converts dense tensors at pin time; the MTP companion remaps tensor names at
load), so the ABI conversion reuses that admission plumbing and its
accounting.

## Layout per format

Each native block carries everything the row loop needs for one 32-value
slice, aligned to 16 bytes:

| Format | Stored block | Native block | What is removed |
|---|---|---|---|
| Q4_K | 144 B per 256 values: d, dmin (2x f16), 12 B packed 6-bit scales/mins, 128 B codes | 8 x (f16 scale, f16 min) = 32 B + 128 B codes, codes unchanged | `scale_min_k4` unpack, per-row float multiplies of d*sc / dmin*mn |
| Q5_K | 176 B | same split: pre-decoded 8 x (sc, mn) pairs + codes | as Q4_K |
| Q6_K | 210 B | pre-decoded 16 x f16 sub-scales + codes | per-value scale selection |
| Q8_0 | 34 B per 32 values: f16 d + 32 int8 | 32 B codes + separate f16 scale plane | interleaved scale stalls; enables 16 B aligned code loads |
| IQ3_XXS | 98 B | unchanged (grid + signs already LDS-staged; the decode is the codebook and stays) | - |

Special blocks (Q2_K/Q3_K IQ1/IQ2 families) keep their stored layout until
their kernels are similarly profiled.

## Conversion sites

- Dense tensors: at startup, on the host, before pinning - one pass over the
  tensor, same place `-RQ` requants today. Startup cost measured in seconds,
  outside run timers.
- Expert tensors: at admission into the host tier (and for VRAM-resident
  experts at their first upload). Bounded, cached, counted - a full host
  quota becomes native exactly once. The measured lesson from `-RQ` is that
  per-fill conversion on every disk miss is too expensive; conversion must
  happen once per expert lifetime, not per fill.
- Conversion is skipped for tensors that never enter a tier.

## Consumption

- A native type id per format (e.g. `kQ4K_NATIVE`) dispatched by the same
  kernel templates; the dot functions gain a branch reading the native
  block instead of the stored one.
- `dot4_rows_partial` Q4_K branch after conversion: per row-block 2 table
  loads (f16x2 pairs) + 1 code load + 2 masks, replacing the 6-bit unpack and
  float multiplies. The measured setup:dot ratio at NT=1 is about 1:1, so the
  expected decode gain is up to ~1.5-2x on the Q4_K row; at NT>=32 the setup
  amortizes and the gain shrinks - the ABI is a decode lever.
- `hfma2` consumes the f16 scale pairs directly (they are already f16x2 in
  one register), which is why the pair layout is chosen over fp32.

## Memory cost

Q4_K: 144 -> 160 B (+11%) per superblock. Q8_0: 34 -> ~34 B (codes 32 B +
scale plane 2 B, no change if the plane is separate). Host tiers are 30 GiB
by default, so +11% on Q4_K-heavy artifacts costs ~3 GiB of host quota -
acceptable, and the quota is explicit. VRAM slots grow by the same ratio;
that trade must be measured against the hit-rate loss of fewer slots.

## Oracle plan

- Bitwise: the native path must equal the stored path exactly for every
  format (`max_abs=0`) - the native block is a lossless re-layout, so any
  difference is a bug. Extend `test_gguf_formats` with a native-vs-stored
  comparison per format, multi-token and decode shapes.
- The existing format oracles (host FP64 reference per format) stay as the
  outer check - they qualify the stored path the native path must match.
- Conversion round-trip: convert -> read back -> compare against the stored
  block field by field.

## A/B plan

1. `bench_ggml` rows before/after for Q4_K (T1/T4/T8/T64) - the isolated
   kernel number.
2. 512-context e2e on Qwen3.8 and Qwen4 with `--trace`: per-op ms for
   `linear.ggml` and the grouped MoE ops.
3. Accept only if the decode tok/s improves beyond run noise (the Q4_K
   control row in the same run).

## Risks

- Conversion cost at admission (the `-RQ` lesson: measure it, keep it out of
  run timers).
- VRAM inflation reduces expert slots; the net is a hit-rate x bytes trade.
- Layout churn: each format needs its own conversion and dot branch; start
  with Q4_K only, and only add formats whose kernels are measured
  instruction-bound.
