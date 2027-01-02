# Performance Chase Guide

Three tools for systematically finding and measuring optimization opportunities in
ROCmInfer. Use them together to go from "where is the time going?" to "did my
optimization help?"

| Tool | Binary | Level | Needs model? | What it answers |
|------|--------|-------|--------------|-----------------|
| **Perf Chase** | `rocminfer_perf_chase` | Kernel | No | Which kernel is farthest from the device roofline? Where are the scaling cliffs? |
| **Perf A/B** | `rocminfer_perf_ab` | Engine (E2E) | Yes | Did this env-var optimization actually improve tok/s? |
| **Trace Analyzer** | `scripts/analyze_trace.py` | Trace (E2E) | Yes (trace file) | Where does each op spend time? What's idle? What's the bottleneck? |

---

## 1. Perf Chase — kernel-level roofline & sweeps

Standalone — no model file required. Generates synthetic inputs.

### Roofline: print the device's theoretical peaks

```
rocminfer_perf_chase roofline
rocminfer_perf_chase roofline --json
```

Outputs peak bandwidth (GB/s), INT8 TOPS, FP16/FP32 TFLOPS derived from the
hardware constants (CU count, clocks, bus width). These are the denominators for
all "fraction of peak" numbers.

### Scan: bench all kernels, rank by roofline gap

```
rocminfer_perf_chase scan
rocminfer_perf_chase scan --json
```

Runs every benchmarkable kernel (matmul, attention, rmsnorm, silu_mul, route_topk,
moe_reduce, cpu_dot) and ranks them by **fraction of peak** — lowest fraction =
most optimization headroom. This tells you which kernel to work on first.

Output (human-readable):
```
kernel                        shape                 achieved        peak   fraction
matmul_q8_0                   T=1 K=2048 N=8192       180.0        512.0      35.2%  [bandwidth]
attention_gqa                 T=1 ctx=256 H=32 D=64     2.3          8.0      28.8%  [fp16_tflops]
rmsnorm                       T=1 H=2048             120.0        512.0      23.4%  [bandwidth]
...
```

The `[bandwidth]` or `[fp16_tflops]` tag tells you whether the kernel is
memory-bound or compute-bound, which determines what kind of optimization to try.

### Sweep: find scaling cliffs

```
rocminfer_perf_chase sweep matmul_decode K 512 8192 512
rocminfer_perf_chase sweep attention ctx 256 4096 256
rocminfer_perf_chase sweep matmul_q8 N 1024 16384 1024 --json
```

Sweeps one dimension (K, N, T, ctx, D, E, or k) across a range. Look for:
- **Cliffs**: where bandwidth/TOPS drops sharply at a threshold (e.g., when data
  stops fitting in L2 cache).
- **Plateaus**: where increasing the dimension doesn't improve performance
  (saturation).
- **Inflection points**: where the kernel switches internal dispatch paths.

Sweepable kernels and dimensions:

| Kernel | Dims |
|--------|------|
| `matmul_q8` | K, N, T |
| `matmul_decode` | K, N |
| `attention` | ctx, T, D |
| `rmsnorm` | H, T |
| `silu_mul` | H, T |
| `route_topk` | E, T, k |

### A/B: kernel-level env-var comparison

```
rocminfer_perf_chase ab ATTN_DOT2 attention_decode
rocminfer_perf_chase ab ROCMINFER_RDNA2_A8_DECODE matmul_decode
rocminfer_perf_chase ab PREFILL_TILE matmul_q8_prefill --json
```

Runs a kernel with env=0 (baseline) vs env=1 (optimized) and reports the delta.
**Note:** this only works for env vars read by the kernel wrapper functions in
`ggml_ops.hip` (e.g., `ROCMINFER_RDNA2_EXAGEMM`, `ROCMINFER_RDNA2_PREFILL_TILE`,
`ROCMINFER_RDNA2_NO_F16_DOT2`, `ROCMINFER_RDNA2_MUSE_GEMM_128X64`). For runtime-level
env vars (attention modes, KV strategies, MoE policies), use Perf A/B instead.

### Single kernel

```
rocminfer_perf_chase kernel matmul_decode
rocminfer_perf_chase kernel attention_decode --json
```

---

## 2. Perf A/B — end-to-end engine comparison

Measures the real tok/s impact of any runtime-level optimization knob by running
the full engine with env=0 vs env=1. This is the tool for optimizations that only
take effect in the runtime dispatch layer (attention modes, KV strategies, expert
prefetch, MoE policies, etc.).

```
rocminfer_perf_ab model.gguf --env ATTN_DOT2 --text "Hello world" --tokens 128
rocminfer_perf_ab model.gguf --env A8_DECODE --env2 A8_X2 --tokens 64 --json
rocminfer_perf_ab model.gguf --env SPARSE_ATTN --prompt 1,2,3,4,5 --tokens 256 --runs 5
```

Options:
- `--env`, `--env2`, `--env3`: env vars to toggle (up to 3 simultaneously; prefix
  `ROCMINFER_RDNA2_` is added automatically if not given).
- `--text TEXT`: prompt text to tokenize.
- `--prompt IDS`: comma-separated token IDs (for reproducible prompts).
- `--tokens N`: decode tokens to generate (default 128).
- `--context M`: max context (default 4096).
- `--chunk C`: prefill chunk size.
- `--runs R`: median over R runs (default 3).
- `--warmup W`: warmup generations before measuring (default 1).
- `--json`: machine-readable output.

Output:
```
=== A/B: ROCMINFER_RDNA2_ATTN_DOT2 ===
  prefill: base=512.3  opt=548.1  tok/s  speedup=1.070x
  decode:  base=45.20  opt=48.90  tok/s  speedup=1.082x
  >> optimization HELPS decode (+8.2%)
```

**Important:** env vars consumed at engine construction time (like VRAM cache
sizing, `ROCMINFER_RDNA2_VRAM_RESERVE_MIB`) won't see the toggle because the
engine is constructed once. For those, run the tool twice with the env var set
externally before each run.

---

## 3. Trace Analyzer — bottleneck finder

Parses a trace JSONL file (produced by `rocminfer_run --trace FILE`) and reports
where time is spent, where the GPU is idle, and what the biggest bottleneck is.

```
python3 scripts/analyze_trace.py trace.jsonl
python3 scripts/analyze_trace.py trace.jsonl --top 20 --json
```

To produce a trace:
```
rocminfer_run model.gguf benchmark --seed 1,2,3,4 --tokens 128 --context 4096 \
    --chunk 512 --warmup 1 --bench-runs 1 --ids --trace trace.jsonl
```

The analyzer reports:
- **Totals**: device time, span time, idle %, host time, total I/O, avg bandwidth/TFLOPS.
- **Top ops by device time**: which ops consume the most GPU time, with per-op
  bandwidth, TFLOPS, and % of total device time.
- **Idle breakdown**: which ops have the most GPU idle gaps (host starvation).
- **Transfer overhead**: H2D/D2H/D2D bytes, time, and achieved bandwidth.
- **Host spans**: where host-side work goes (file reads, route planning, etc.).
- **Sync stalls**: count and measured wait time.
- **Instrumentation floor**: host launch floor, device slot floor, median kernel gap.
- **Bottleneck verdict**: the single biggest opportunity, automatically identified.

---

## 4. Automated workflow (PowerShell)

`scripts/perf-chase.ps1` runs all stages in sequence and saves results to
`artifacts/perf_chase/`:

```powershell
scripts\perf-chase.ps1 -Model model.gguf -Stages roofline,scan,trace,ab `
    -AbEnvs ATTN_DOT2,A8_DECODE,SPARSE_ATTN -Tokens 128 -Json
```

Stages:
- `roofline`: device theoretical peaks.
- `scan`: all kernels ranked by roofline gap.
- `sweep`: parameter sweep (configurable via `-SweepKernel`, `-SweepDim`, etc.).
- `trace`: end-to-end trace + automatic bottleneck analysis.
- `ab`: A/B comparison for each env var in `-AbEnvs`.

All outputs are timestamped JSONL files in `artifacts/perf_chase/`.

---

## Recommended workflow for chasing an optimization

1. **Find the target**: `rocminfer_perf_chase scan` → identify the kernel with the
   lowest fraction of peak. That's where the headroom is.

2. **Understand the shape sensitivity**: `rocminfer_perf_chase sweep <kernel>
   <dim> <lo> <hi> <step>` → find cliffs and plateaus that hint at the bottleneck
   (L2 spill, register pressure, dispatch path switch).

3. **Trace the real workload**: `rocminfer_run ... --trace trace.jsonl` then
   `python3 scripts/analyze_trace.py trace.jsonl` → see where time actually goes
   in the full model, including idle gaps and host overhead.

4. **Implement the optimization.**

5. **Measure the impact**: `rocminfer_perf_ab model.gguf --env <KNOB> --tokens 128`
   → did it actually improve tok/s? Also re-run `rocminfer_perf_chase scan` to
   confirm the fraction-of-peak improved for the target kernel.

6. **Regression check**: run the full benchmark suite
   (`scripts\benchmark-gfx1031.ps1`) to ensure no other shape regressed.

---

## Roofline model notes

The peak numbers are derived from the device capabilities reported by HIP:

- **Peak bandwidth** = GDDR6 data rate x bus width. HIP reports the memory
  command clock (1 GHz on RX 6700 XT); GDDR6 transfers 16 bits per pin at that
  clock (8n prefetch, WCK = 2x CK), i.e. 16 Gbps/pin x 192 bit / 8 = 384 GB/s.
  Measured sustained read is ~372 GB/s; a D2D copy kernel measures ~303 GB/s.
- **Peak FP32 TFLOPS** = CUs x 64 lanes x 2 FLOPs (1 FMA) x clock.
  RX 6700 XT: 40 CUs x 64 x 2 x 2.424 GHz = 12.41 TFLOPS (measured 12.03).
- **Peak FP16 TFLOPS** = CUs x 64 lanes x 4 FLOPs (HFMA2) x clock = 24.82 TFLOPS.
- **Peak INT8 TOPS** = CUs x 64 lanes x 8 ops (V_DOT4_I32_I8 = 4 MACs) x clock
  = 49.64 TOPS. Measured with a dedicated microbenchmark: 40.09 TOPS for
  sdot4 (32 chains), 81.63 TOPS for sdot8 (INT4).

A kernel at 80%+ of peak bandwidth is well-optimized (memory-bound, near the
roofline). A kernel at <50% has significant headroom. For compute-bound kernels,
compare TOPS/TFLOPS to the compute peaks instead.

The "fraction of peak" is the primary metric for prioritization: lower fraction =
more headroom = higher optimization priority.
