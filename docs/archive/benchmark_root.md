# RocmInfer benchmarks

All timings below were measured on the same machine, one GPU process at a time
(no concurrent model runs). Unless noted, each number is the value printed by the
tool for that run; three-run medians are labelled as such.

## Test rig

- GPU: AMD Radeon RX 6700 XT, `gfx1031` (RDNA2, Navi 22), 12 GB VRAM, 3 MiB L2,
  96 MiB Infinity Cache, ReBAR/SAM enabled.
- CPU / RAM: AMD Ryzen 5 5600X (6 cores / 12 threads), ~48 GB visible RAM.
- OS / stack: Windows 11, ROCm 10 (`C:\Rocm10`), HIP 7.18.
- Reference engine: `E:\rocm10\llama-bench.exe` / `llama-completion.exe`
  (llama.cpp `0.5.0-dev`, build 11146, commit `7fe450e19`, ROCm backend `ggml-hip.dll`).
- Date of measurements: 2026-12-27.

## How to reproduce

```powershell
# Build
cmake --build build -j 9
ctest --test-dir build --output-on-failure

# DeepSeek-Coder-V2-Lite (p333 prompt is the 332-token text used in taskA/taskA_short.txt)
.\build\rocminfer_run.exe 'E:\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf' $prompt `
  --tokens 16 --context 512 --host-mib 8192 --warmup 1 --ids

# Trace
.\build\rocminfer_run.exe 'E:\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf' $prompt `
  --tokens 4 --context 512 --host-mib 8192 --warmup 1 --ids --trace "$env:TEMP\trace.jsonl"

# Laguna-XS.2
.\build\rocminfer_run.exe 'E:\Laguna-XS.2-IQ4_XS.gguf' 'Write a short story about a robot learning to paint.' `
  --tokens 32 --context 512 --host-mib 20480 --warmup 1 --ids

# Muse-Glimmer
.\build\rocminfer_run.exe 'E:\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf' 'Write a short story about a robot learning to paint.' `
  --tokens 8 --context 512 --host-mib 8192 --warmup 1 --ids

# llama.cpp reference
& 'E:\rocm10\llama-bench.exe' -m 'E:\Laguna-XS.2-IQ4_XS.gguf' -p 12,333 -n 32 -ngl 99 -r 2 -fa 1
& 'E:\rocm10\llama-bench.exe' -m 'E:\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf' -p 12 -n 8 -ngl 99 -r 1 -fa 1
```

The short prompt used for `p29` is:
`Write a short story about a robot learning to paint. The robot lived in a small workshop and spent every day watching the old painter work.`

## DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M (architecture `deepseek2`)

Measured with `--tokens 16 --context 512 --host-mib 8192 --warmup 1 --ids`.
Baseline IDs for p333:
`13628 5700 11 285 2985 8979 13 429 13628 5700 14431 3947 9281 1108 372 7832`.
Baseline IDs for p29:
`3474 1492 11 254 1712 32840 5079 2302 11 285 254 19585 6143 276 1529 581`.

### Optimization history

| Configuration | p333 prefill tok/s | p333 decode tok/s | p29 prefill tok/s | p29 decode tok/s | IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline A16 | 565.9 | 51.99 | 247.5 | 90.31 | match |
| + head-shared MLA prefill (HPB=8) | 615.1 | 36.73 (forced shared) | — | — | match |
| + dense-only A8 + MLA shared | 711.4 (repeat 718.9) | 50.33 (repeat 48.73) | 281.0 (repeat 293.8) | 89.01 (repeat 81.63) | match |
| + head-shared MLA decode HPB=4 | 715.9 | 55.18 | 292.5 | 91.78 | match |
| + split-KV decode, split=0 | 709.9 (3-run median) | 54.54 (3-run median) | 281.1 (3-run median) | 89.70 (3-run median) | match |
| + split-KV decode, split=16 (default) | **712.7** (3-run median) | **82.32** (3-run median) | 275.5 (3-run median) | **90.98** (3-run median) | match |
| + batched MLA absorb, shared IQ tables, fast IQ decode, f16 dot2 prefill/MoE | **744.9** (3-run median) | **94.20** (3-run median) | — | — | match |
| + grouped-MoE dot2 (single run) | **751.1** | **94.78** | **296.7** | **109.44** | match |

Split-KV individual runs (all identical IDs):

| Prompt | split | Run 1 | Run 2 | Run 3 |
| --- | ---: | --- | --- | --- |
| p333 | 0 | 699.6 / 53.57 | 709.9 / 54.54 | 712.4 / 54.97 |
| p333 | 16 | 712.5 / 82.32 | 712.9 / 82.31 | 712.7 / 82.18 |
| p29 | 0 | 281.1 / 89.79 | 282.1 / 89.70 | 274.0 / 86.86 |
| p29 | 16 | 271.5 / 87.69 | 278.4 / 90.98 | 275.5 / 91.48 |

Head-shared decode ablation (single runs):
p333 decode 51.00 (`DECODE_SHARE=0`), 48.35 (`DECODE_HEADS=2`), 55.18 (`DECODE_HEADS=4`);
p29 decode 90.77 / 88.68 / 91.78.

### llama.cpp ROCm reference (same card)

| Workload | RocmInfer | llama.cpp ROCm |
| --- | ---: | ---: |
| pp29 / tg16 | 296.7 / 109.44 (single run after latest changes) | 530.60 / 103.12 |
| pp333 / tg16 | 744.9-751.1 / 94.2-94.8 | 1569.01 / 104.97 |
| pp512 / tg128 | not run | 1881.18 / 104.59 |

DeepSeek2 remains slower than llama.cpp on prefill (712.7 vs 1569.01) because grouped MoE is
still the A16 FP32 path (73% of prefill time).

### Per-kernel trace (split-KV build, `--tokens 4 --context 512 --host-mib 8192 --warmup 1`)

Trace file: `$env:TEMP\trace_ds2_b43.jsonl` (2 prefill passes and 6 decode steps because
warmup plus measured each run; prefill totals are halved for one pass, decode totals divided
by 6 for one step).

Prefill (878.6 ms total over 2 passes = 439.3 ms/pass):

| Kernel | Total ms | Per pass | Notes |
| --- | ---: | ---: | --- |
| `grouped_moe_gate_up_silu_r2_kernel` | 442.44 | 221.2 | 52 launches, 10,879 MB read |
| `grouped_moe_down_r2_kernel` | 205.45 | 102.7 | 52 launches, 8,214 MB read |
| `matmul_i8_tiled64_kernel` | 89.43 | 44.7 | 322 launches |
| `mla_attention_shared_kernel` | 64.14 | 32.1 | 54 launches |
| `mla_absorb_q4k_kernel` | 30.34 | 15.2 | 54 launches |
| `matmul_tile32x128_kernel` | 28.38 | 14.2 | 864 launches |
| everything else | ~18.4 | ~9.2 | norms/rope/routes/softmax |

Decode (99.5 ms over 6 steps = 16.6 ms/step device time):

| Kernel | Total ms | Per step | Launches |
| --- | ---: | ---: | ---: |
| `mla_attention_decode_shared_kernel` | 45.67 | 7.61 | 162 |
| `grouped_moe_gate_up_silu_r2_kernel` | 16.10 | 2.68 | 156 |
| `matmul_decode_kernel` | 11.63 | 1.94 | 510 |
| `grouped_moe_down_r2_kernel` | 9.87 | 1.65 | 156 |
| `fused_gate_up_silu_kernel` | 5.39 | 0.90 | 156 |
| `fused_down_scatter_kernel` | 4.18 | 0.70 | 156 |
| `mla_absorb_q4k_kernel` | 2.97 | 0.50 | 162 |
| `mla_v_q4k_batched` | 1.56 | 0.26 | 162 |

The split-KV change targeted the 7.61 ms/step decode MLA kernel: with HPB=4 there were only
`tokens * groups = 4` blocks per layer on a 40-CU GPU; split=16 gives 64 blocks per layer and
moves the decode total to ~82 tok/s.

### Rejected / measured MoE experiments

- A16 grouped-MoE token tile (`ROCMINFER_RDNA2_MOE_NT`): p333 prefill 566.2 (NT=8),
  580.4 (NT=16), 482.2 (NT=32); decode 48.80 / 47.72 / 38.62; IDs identical. NT=32
  regresses from register/occupancy pressure; NT=16 is +2.5% prefill and -2% decode.
  Experiment reverted, kernels stay at NT<=8.
- A8 grouped MoE on DeepSeek2: 430.9 prefill / 44.30 decode, IDs diverged at token 12
  (`... 14431 245 6265 280 9281 1108`). Rejected.

## Laguna-XS.2 (`E:\Laguna-XS.2-IQ4_XS.gguf`, architecture `laguna`)

### DFlash speculative decoding (opt-in, `--dflash FILE [--dflash-tokens N]`)

The drafter GGUFs `E:\laguna-xs21-dflash-q4.gguf` and
`E:\Laguna-XS-2.1-DFlash-ik_llama-Q8_0.gguf` load with the official-style layout
(`qwen35-dflash-draft`, `dflash.fc.weight`, `dflash.aux_hidden_norm.<i>`,
`dflash.hidden_norm.weight`, `post_attention_norm.weight` as the FFN norm), and the
drafter attention runs non-causal over the block. Target outputs remain exact, but with
the Laguna-XS.2 target acceptance is 0 (`accepted=1` every step) and speculative decode
is slower (~25 tok/s vs ~42 tok/s without DFlash). A PyTorch re-implementation of the
drafter from the GGUF matches our implementation; sweeping RoPE base (10000/500000),
interleaved vs half-split RoPE, gate mode (softplus/sigmoid/none), target-layer shift
(0/1), target layers `1,9,17,36,39`, and skipping the context KV injection all still
give 0 acceptance. The drafter metadata names Laguna-XS 2.1 while the target is XS.2, so
the likely cause is a draft/target artifact mismatch. DFlash stays opt-in and disabled by
default.

Artifact: 18.09 GB, 40 layers, hidden 2048, per-layer heads 48 (every 4th) / 64 (SWA),
8 KV heads, head 128, 256 experts top-8, shared expert 512, window 512, 100,352 vocab.

First run (default 8 GiB host cache, no warmup):
prefill **4.3 tok/s**, decode **6.07 tok/s**, IDs `350 378 29653 17218`.
This includes first-time expert reads from disk.

Warm runs (`--context 512 --warmup 1 --ids`):

| Prompt / tokens | Host cache | Prefill tok/s | Decode tok/s | IDs |
| --- | ---: | ---: | ---: | --- |
| p12 / 8 | 20480 MiB | 118.5 | 42.01 | `350 378 29653 17218 350 110 1919 4433` |
| p12 / 32 | 20480 MiB | 118.9 | 40.37 | `350 378 29653 17218 350 110 1919 4433 405 330 5996 462 13885 11051 377 25445 81 22317 17114 81 372 340 12164 377 5684 372 3896 83 524 8433 1013 445` |
| p12 / 32 | auto (7811 MiB) | 119.7 | 39.30 | same IDs as above |
| p333 / 16 | 20480 MiB | 271.9 | 32.12 | `78055 5804 372 901 5747 83 14173 78055 9520 367 2409 340 956 377 4820 6153` |
| p333 / 4 (after f16 dense/MoE changes, NT=8) | 20480 MiB | 338.9 | 35.90 | `78055 5804 372 901` |
| p333 / 4 (same build, NT=16) | 20480 MiB | 316.6 | 34.08 | `78055 5804 372 901` |

Correctness: greedy text matches llama.cpp ROCm exactly:
RocmInfer output: `## Submission Guidelines\n\nI'm looking` for the 12-token prompt.
`llama-completion.exe -no-cnv` raw completion prints the same text.

llama.cpp ROCm reference (`llama-bench -fa 1`):

| Test | llama.cpp ROCm | RocmInfer (warm) |
| --- | ---: | ---: |
| pp12 | 121.85 ± 4.37 | 118.5-119.7 |
| pp333 | 494.48 ± 25.27 | 271.9-338.9 |
| tg32 | 36.65 ± 0.11 | 39.3-40.4 |

Warm trace (`--tokens 4 --host-mib 20480 --warmup 1`), kernel totals over the traced
prefill/decode work:
prefill kernels 160.0 ms (`linear.ggml` 114.47 ms = `matmul_tile2_kernel` 111.35 ms,
`grouped_moe_gate_up_silu_r2_kernel` 26.05 ms, `grouped_moe_down_r2_kernel` 16.50 ms);
decode kernels 60.9 ms over 6 steps, dominated by `matmul_decode_kernel` 34.39 ms
(1.04 GB of dense weights read per decode step), `grouped_moe_gate_up_silu_r2_kernel`
10.75 ms, `grouped_moe_down_r2_kernel` 6.22 ms.

## Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S (`E:\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`)

Artifact: 13.44 GB, architecture `muse-glimmer`, 52 layers, hidden 6656, FFN 19968,
32 Q heads / 2 KV heads / head 128, vocab 202048, tokenizer pre `llama4`.
Dense (no MoE), SWA window 2048 on 3 of 4 layers, global layers no RoPE.

llama.cpp ROCm (`llama-bench -fa 1`): pp12 **90.76 tok/s**, tg8 **19.47 tok/s**.
`llama-completion.exe` raw completion: prompt eval 21.08 tok/s, eval 19.53 tok/s,
greedy text `<|start|>assistant to=user<|message|>In a` (leading `<|eom|>` EOG hidden by llama.cpp).

RocmInfer after support and subsequent kernel fixes (`--context 512 --warmup 1 --ids`):

| Configuration | Prefill tok/s | Decode tok/s | IDs |
| --- | ---: | ---: | --- |
| Support commit (tile2 FP32, old IQ decode) | 17.6 | 14.60 | `200007 200022 140680 328 76976 200023 592 262` |
| Fast decode256/128 + shared IQ tables + f16 dot2 tile (`TOKS=16, TPT=1` for p12; `TOKS=128, TPT=8` for p333) | **47.3** (p12) / **184.9** (p333) | **16.5-16.7** | identical |
| Debug overrides for the FP16 tile | 39.1 (`TOKS=16, TPT=2`), 41.7 (`TOKS=32, TPT=2`), 32.2 (`TOKS=64, TPT=4`), 25.2 (`TOKS=64, TPT=8`) | 16.5-16.7 | identical |

llama.cpp ROCm reference: pp12 99.27 ± 3.17, pp333 181.84 ± 0.59, tg32 24.01 ± 0.03.
RocmInfer now matches/beats llama.cpp on Muse p333 prefill (184.9 vs 181.84) but is still
behind on p12 prefill (47.3 vs 99.27) and decode (16.5 vs 24.01).

Muse decode trace after the IQ decode optimizations (`--tokens 4 --warmup 1`): decode device
time 346.0 ms over 6 steps (57.7 ms/step), of which `matmul_decode_kernel` is 326.83 ms
(54.5 ms/step, reading 64,484 MB over 6 steps = 10.7 GB per decode token at ~196 GB/s).
Prefill device time 496.8 ms over 2 passes (248 ms per 12-token pass), all in
`matmul_tile64x128_f16_kernel` (482.83 ms, 241 ms/pass = 3.70 TFLOPs padded work).

Per-quant decode matmul bandwidth on Muse (before -> after shared IQ tables + fast decoders):

| Type | Before GB/s | After GB/s |
| --- | ---: | ---: |
| IQ3_S | 182.9 | 224.6 |
| IQ3_XXS | 171.1 | 218.0 |
| Q3_K | 179.9 | 174.4 |
| IQ2_S | 119.5 | 179.1 |
| IQ4_XS | 241.1 | 281.1 |
| IQ2_XS | 88.3 | 102.8 |
| IQ2_XXS | 81.5 | 88.3 |
| Q2_K | 202.5 | 200.5 |
| Q8_0 | 314.1 | 310.6 |
| Q4_K | 244.1 | 246.5 |

Startup reason for the original slow speed:
`pinned_slots=10416 cache_slots=0 cache_budget_mib=10480`; the 13.44 GB of weights do
not fit the VRAM cache budget, so the overflow is served by the 16 MiB dense fallback ring
(disk read + H2D per token). After deferring the 2.5 GiB `token_embd` table from VRAM
pinning, all 52 layers + `output.weight` are pinned in VRAM and only per-token embedding row
lookups read from the host mapping.

## Dense Qwen3.5-9B Q4_K_M (architecture `qwen35`)

| Workload | RocmInfer | llama.cpp ROCm |
| --- | ---: | ---: |
| p28 / tg16 | 333.8 prefill / 48.75 decode | 451.03 / 58.76 |
| p333 / tg16 | 813.5 prefill / 38.87 decode (after Q6_K/Q8_0 stride fix; 814.6 / 38.50 after all changes) | 788.13 / 60.23 |

IDs for p333:
`7314 7673 1440 321 1970 9191 13 561 27510 12669 369 264 4618 5792 12669 314`.

Rejected: shared-memory activation staging in `matmul_decode_kernel` for block-256 types
(two `__syncthreads()` per block) gave p333 prefill 825.2 tok/s but decode 37.10 tok/s
(3-run median, identical IDs) vs 47.69 tok/s before; Muse p12 decode 12.63 vs 16.5-16.7.
Reverted; after revert Qwen3.5-9B p333 measured 825.9 / 47.96 tok/s.

## Llama-3.2-1B-Instruct Q8_0

Long prompt: 1393.5 prefill / 63.96 decode, IDs
`9842 264 2875 3446 922 264 12585 6975` (after the Q6_K/Q8_0 stride fix).

## Other measured families

| Model | arch | Result |
| --- | --- | --- |
| Qwen3.5-35B-A3B-UD-Q4_K_XL | qwen35moe | p28 185.3 / 26.12 (llama.cpp CPU 47.81 / 13.06) |
| Qwen3-Coder-53B-A3B | qwen3moe | p28 32.2 / 13.51 (llama.cpp CPU 8.52 / 5.16) |
| Qwen3.6-35B-A3B-Q4_K_L | qwen35moe | p28 170.7 / 35.00; p333 212.5 / 28.25 |
| DeepSeek-V4-Flash-0731-K160 | deepseek4 | PASS, 0.5 prefill / 1.58 decode tok/s, 9.2 s wall, IDs `42498 123191 438 5062` |
| DeepSeek-V4.1-Flash-1017 | deepseek41 | PASS, 0.5 prefill / 2.23 decode tok/s, 8 s wall, IDs `223 45948 21390 70544` |

## Verification gates

- `cmake --build build -j 9`: RC=0.
- `ctest --test-dir build --output-on-failure`: 16/16 passed (includes
  `ops_attention_oracles` with 14 MLA oracle cases and `ops_matmul_oracles`).
- All accepted DeepSeek2 changes kept the exact greedy IDs listed above.
