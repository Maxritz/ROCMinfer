# NInfer-all-RDNA — native ROCm/HIP RDNA2 backend

Native **AMD RDNA2 (gfx1031, RX 6700 XT)** GGUF inference engine implemented with
HIP/ROCm and custom handwritten kernels. This branch is **RDNA2-first**: the
`rdna2` target does not compile, translate, or emulate CUDA kernels. It uses a
separate native runtime under `src/rdna2/` and the upstream CUDA tree is left
inert (`cmake/Rdna2.cmake` returns before the CUDA build).

Measured host: Windows 11 WDDM, AMD Radeon RX 6700 XT 12 GB (gfx1031, 20 WGPs,
40 CUs, 96 MB Infinity Cache), Ryzen 5 5600X, 48 GB DDR4, AMD driver
32.0.21045.29003, HIP runtime 71826491, `HSA_OVERRIDE_GFX_VERSION=10.3.1`.
ReBAR/SAM enabled. **Power plan matters:** set Windows High performance
(`powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`) before every GPU
run; Balanced measured 322.1 GB/s VRAM read and roughly 2x slower model kernels
versus 379.2 GB/s on High performance. All benchmark jobs were run sequentially;
full logs, methodology, and caveats live in [`benchmark-6700xt.m`](benchmark-6700xt.m)
and [`diagnose-6700xt.m`](diagnose-6700xt.m).

## Build

Requirements: Windows x86-64, CMake 3.28+, Ninja, Clang/HIP from ROCm (default
`C:/Rocm10`), and the runtime DLLs staged automatically by CMake.

```powershell
cd <repo>
cmake -S . -B build/rdna2-dev -G Ninja `
  -DNINFER_TARGET=rdna2 `
  -DNINFER_ROCM_ROOT=C:/Rocm10 `
  -DCMAKE_BUILD_TYPE=Release `
  -DBUILD_TESTING=ON
cmake --build build/rdna2-dev -j 8
$env:HSA_OVERRIDE_GFX_VERSION = '10.3.1'
```

The engine library is `build/rdna2-dev/bin/ninfer_rdna2_engine.dll`; test and
benchmark executables are `build/rdna2-dev/bin/ninfer_rdna2_*.exe`. The public
header is `include/ninfer/rdna2/engine.h`.

## Run

Greedy chat smoke test (model, prompt, output tokens):

```powershell
$bin = 'build\rdna2-dev\bin\ninfer_rdna2_test_smoke.exe'
$env:NINFER_RDNA2_MAX_CONTEXT = '1024'
$env:NINFER_RDNA2_CHUNK = '64'
$env:NINFER_RDNA2_RUNS = '1'
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' `
  'What is 2+2? Answer with one number.' 2
```

Large-context / paged-KV example at declared 1,048,576 context:

```powershell
$env:NINFER_RDNA2_MAX_CONTEXT = '1048576'
$env:NINFER_RDNA2_CHUNK = '64'
$env:NINFER_RDNA2_KV_ROT_MODE = 'rot4'
$env:NINFER_RDNA2_KV_POOL_MIB = '16'   # host-backed 4 KiB evict pool
& $bin 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' `
  'What is 2+2? Answer with one number.' 2
```

Useful environment controls:

| Variable | Purpose |
|---|---|
| `NINFER_RDNA2_MAX_CONTEXT` | Max context up to 1,048,576 |
| `NINFER_RDNA2_CHUNK` | Prefill chunk size (64/512/1024) |
| `NINFER_RDNA2_RUNS` | Repeats in one process |
| `NINFER_RDNA2_CACHE_MIB` | Explicit VRAM weight-cache budget |
| `NINFER_RDNA2_HOST_CACHE_MIB` | Explicit pinned host expert-cache budget (`16000`/`30000`/`40000` tested) |
| `NINFER_RDNA2_KV_INT8` | Opt-in flat INT8 KV cache |
| `NINFER_RDNA2_KV_ROT_MODE` | `rot2`, `rot4`, `rot8`, `k4v8`, `k8v4`, `nvfp4`, `flagrot`, `flagrot-qw`, `saw`, `qjl`, `kvlinc`, `kvlinc-qjl`, `kivi` |
| `NINFER_RDNA2_KV_PAGED` | Lazy 4 KiB slab-paged KV |
| `NINFER_RDNA2_KV_POOL_MIB` / `NINFER_RDNA2_KV_POOL_PAGES` | Host-backed evict pool size (`tpp=7` for Qwen4 ROT4 pages, 2 for BF16) |
| `NINFER_RDNA2_KV_HOST` | Host-backed KV staging: ROT KV for `k2-horizon`/`qwen3moe`, host-backed BF16 sparse latent KV for `hy_v4_flash` (`hy4_host_kv_bytes`, selected blocks staged per chunk; SWA rings stay in VRAM), and host-backed BF16 full-attention KV for Gemma 4 (`gemma4`; sliding rings stay in VRAM) |
| `NINFER_RDNA2_MTP_TOKENS` | Opt-in speculative drafting depth (1..7; default off) |
| `NINFER_RDNA2_MTP_FILE` | Explicit MTP/DSpark/DFlash2 companion GGUF |
| `NINFER_RDNA2_DS41_REPLAY` | Opt-in DeepSeek-V4.1 decoder SWA bounded replay |
| `NINFER_RDNA2_INK_DS_HOST_KV` | 0/1 override for Inkling2 DSpark host-backed draft KV |
| `NINFER_RDNA2_INK_LOOM` | Opt-in LooM loop-invariant KV sharing for `inkling2_loop` (default 0/off; approximate/not lossless on checkpoints trained with per-visit KV; reduces unique layer caches and, in the default `publish` mode, skips K/V work on later core passes; see `benchmark-6700xt.m` section 1.13) |
| `NINFER_RDNA2_INK_LOOM_MODE` | LooM cache-sharing mode: `publish` (paper publish-once, default), `pair_first`, `pair_last`, `pair_outer`, `overwrite`, `mid` (research variants; `mid` measured best on the local per-visit-KV checkpoint: mean NLL +0.126 vs +0.679 for `publish`, ROT4 KV +0.032) |
| `NINFER_RDNA2_INK_LOOM_LAYERS` | LooM layer filter: `all` (default), `swa`, `full`, or a comma list of core layer ids (e.g. `11,17`); lets the memory/quality trade be tuned per layer |
| `NINFER_RDNA2_MOE_K` | Opt-in lossy cap on routed experts per token (e.g. `6`/`4`); renormalizes selected weights, default off/lossless. Measured Qwen4-35B warm decode tool tok/s: 52.86 off, 54.95 k=6, 56.52 k=4; output ids diverge (k=6 at token 7, k=4 at token 5 in the cat-prompt sweep). Also applies to Gemma4/Flint/Qwen3.5/Qwen3moe/Laguna/K2/DeepSeek2 configs |
| `NINFER_RDNA2_MOE_DEBUG` | Per-MoE-visit stderr timing: layer, visit, tokens, whether the device grouped path ran, milliseconds, and grouped-path geometry |
| `NINFER_RDNA2_PREFIX_CACHE` | Opt-in exact prompt prefix cache for `gemma4`, `qwen35`, `qwen35moe`, `qwen4exp` and `inkling2_loop`: snapshots the per-layer KV or conv/recurrent state buffers after prefill and restores them when a later prompt shares the cached prefix, skipping that prefill. Keeps up to 4 entries (LRU; a snapshot over 1 GiB is kept alone) |
| `NINFER_RDNA2_DOT4` | Opt-in RDNA2 dot4 dense/MoE path (set to `1`). For Qwen4-Exp MoE, also set `NINFER_RDNA2_FORCE_MOE_I8=1` to force MoE i8; the i8 path is force-disabled by default on qwen4exp. Measured Qwen3.8 warm 2048-token prefill: **269.8 → 365.4 tok/s (+35%)**, ids identical on the measured decode (opt-in; longer-generation id check still pending). |
| `NINFER_RDNA2_FORCE_MOE_I8` | Force MoE i8 path on qwen4exp when `NINFER_RDNA2_DOT4=1` (opt-in; default off). |

`bench_e2e` CLI switches (see `--help`): `--requant <bits>` (`2/3/4/5/6/8/16`, opt-in lossy runtime re-encode of pinned dense tensors at load; Qwen3.8 warm 2048-token prefill: `-RQ 4` + `MOE_K=6` **269.8 → 327.7 tok/s (+21%)**, short prompt 115.9 → 175.0 tok/s; ids diverge as expected for lossy requant), `--lookup <n>` (n-gram lookup drafter, lossless; n=2/4 decode 37.1/41.2 vs ~38 tok/s on Qwen3.8).

## Currently supported models and measured results

All timings below are from the RX 6700 XT test host; `prefill` is tokens/s,
`decode` is decode steps/s (`tool` = output tokens / decode seconds as printed
by the smoke binary). Default KV is BF16; quantized modes are opt-in.
See `benchmark-6700xt.m` for exact commands and unfavorable results.

### Main verified models

| Model (GGUF) | Architecture | Size | Declared / tested context | KV mode and VRAM | Host RAM / host cache | Prefill / decode scores |
|---|---|---:|---:|---|---|---|
| `E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf` | Qwen3.8-Flash-Next (`qwen4exp`, 48L, 320E top-10) | 62.4 GB | 262,144 / **262,144** | BF16 flat; auto cache **4,727 MiB**, `kv_bytes=6.963 GB` | 48 GB host, auto cap 30 GiB; 16/30/40 GiB tested | Cat prompt 20 tok / 32 out: **51.6 prefill**, **29.3 decode** (30.3 tool). 15,027-tok prompt: **185.2 tok/s prefill**; 16/30/40 GiB warm **54.0-57.1 prefill, 32.9-33.7 decode** (37.2-38.5 tool). Warm 2048-token prefill (same host): baseline **269.8 tok/s**, opt-in `DOT4`+`FORCE_MOE_I8` **365.4 tok/s (+35%, ids identical on measured decode)**, opt-in `-RQ 4`+`MOE_K=6` **327.7 tok/s (+21%)**. Short 32-token prompt: decode **38.2 → 41.7 (MOE_K=6) → 42.8 (MOE_K=4)** and prefill **115.9 → 150.2 → 161.2** (ids identical at k=6, divergent at k=4; lossy), `-RQ 4` alone prefill **122.8 → 143.1 (+16.5%)**, `-RQ 4`+`MOE_K=6` **115.9 → 175.0 (+51%)**; MTP k=2/3 neutral (38.33/38.43). Lookup drafter: decode **46.5/50.6/54.0/57.8 tok/s at n=4/5/6/7** vs 34.0 plain at a 128-token horizon (width sweep monotone to the cap; generated ids identical there). At 512 tokens n=7 is 28.7 vs 23.5 (+22%) and ids eventually diverge from plain: speculation is lossless by algorithm, but the verify batch uses the prefill-style kernels whose reduction order differs from single-token decode (the documented batch variance). Split-K dense GEMM (short prompt) **80.6 → 121.0 tok/s (1.50x)**. Answers `4` at full context. |
| `E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf` (+ `-00002-of-00002.gguf`) | Qwen4-35B-A3B (`qwen4exp`, 40L + MTP, 256E top-8) | 49 GB | 1,048,576 / **1,048,576** | ROT4 flat: auto cache **4,149 MiB**, `kv_bytes=7.448 GB`; BF16 paged evict (16/64 MiB pool): auto **9,799 MiB**, `kv_bytes=1.450 GB`; paged ROT4 (16 MiB pool): auto **9,876 MiB**, `kv_bytes=1.420 GB` | Auto host cache cap 30 GiB; 16/30/40 GiB tests: slots/budget 8,354/15,999, 10,240/19,540, 10,240/19,540 MiB | Cat prompt 31 tok / 32 out, MTP off: **48.3 decode** (49.8 tool); host cache 16/30/40 GiB warm **49.2/50.2/49.9 decode** (50.8/51.8/51.5 tool). 3,227-token prompt at 1M, paged ROT4 pool 16 MiB: **22.68 s / 142.3 tok/s prefill**, **0.1197 s / 33.4 tool decode**, 19,167 evictions / 18,643 host loads / 18.0 MiB pinned host KV, ids match flat ROT4 (`2064 5686 1040 488`). Flat ROT4 same prompt: 35.06 s / 92.05 tok/s prefill, 0.1734 s decode. Answers `4` at 1M in all flat ROT modes (`rot2` 6,706 MiB/4.76 GB KV; `rot8`/hybrids; `nvfp4`/`flagrot`/`flagrot-qw` 4,149 MiB/7.45 GB; `qjl` 3,430 MiB/8.20 GB; `saw` 4,469 MiB/7.11 GB; `kvlinc` 7,026 MiB/4.43 GB; `kvlinc-qjl` 6,307 MiB/5.19 GB). |
| `E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf` | Qwen3.5 MoE (`qwen35moe`) | 19.7 GB | 262,144 / **262,144** | BF16 flat; auto cache **5,124 MiB**, `kv_bytes=5.435 GB`; MTP k=1 at 262K cache **5,031 MiB**, `q35m_mtp_vram_mib=1116` | 48 GB host; 10,240 expert slots auto host cache 17,208 MiB | Cat prompt 20 tok / 32 out: off **2.659 s** decode (12.04 tool); MTP k=1 **1.372 s** (23.32 tool), k=2 1.707 s. 128-tok output: off 7.345 s (17.43 tool), k=2 **4.238 s** (30.21 tool), k=1 4.470 s; ids identical to off. Full 262,144 with k=1 answers `4` (prefill 1.65 s). |
| `E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf` | Qwen3.5 MoE + embedded `blk.40` nextn MTP | 26.7 GB | 262,144 / **262,144** | ROT4/BF16; embedded MTP `q35m_mtp_vram_mib=1466`, cache **4,681 MiB**, `kv_bytes=5.435 GB` | Auto host cache | 198-tok prompt / 32 out: off 1.354 s (23.64 tool), embedded k=1 **1.324 s** (24.17 tool), k=2 1.428 s, k=3 1.660 s; ids identical. Full 262,144 k=1 answers `4` (prefill 6.11 s). |
| `E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf` | Qwen3.5 MoE (`qwen35moe`, 48L) | 40 GB | 262,144 / **262,144** | ROT4 flat: auto cache **9,526 MiB**, `kv_bytes=1.968 GB`; + embedded MTP k=1: **6,635 MiB**, `q35m_mtp_vram_mib=2890`; + DFlash2 Q4_K_M opt-in: **8,734 MiB**, `q35m_df2_vram_mib=791` | Automatic host cache; DFlash2 Q4_K_M/Q2_0 slow on short prompts vs off | 16-token cat: off 3.009 s (5.32 tool), embedded MTP k=1 **2.643 s** (6.05 tool); full 262,144 ROT4 answers `4`. DFlash2 Q4_K_M attaches (ids identical) but 2.433 s vs 2.080 s off; Q2_0 5.35 s vs 3.64 s. |
| `E:\Laguna-S-2.1-PS-IQ2_XXS.gguf` | Poolside Laguna (`laguna`) | 31 GB | 262,144 / **262,144** | ROT4 opt-in: auto cache **6,781 MiB**, `kv_bytes=3.666 GB` | Automatic host cache | Answers `4` at 262,144. DFlash companion `E:\laguna-s-2.1-DFlash-Q4_K_M.gguf` supported opt-in. |
| `E:\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf` | Qwen3-MoE (`qwen3moe`, 53B) | 32.1 GB | 262,144 / **262,144** | ROT2 flat: auto cache **4,554 MiB**, `kv_bytes=7.046 GB`; ROT4 + `KV_HOST`: **11,248 MiB** VRAM + **12.684 GB** host KV | Host cache 18,621 MiB (ROT4+KV_HOST); auto host cache 30 GiB cap | 1K BF16: prefill 4.43 s, decode 1.16 s; ROT4 flat 4.10 s/1.10 s; ROT2 flat 4.09 s/0.89 s. 262,144 ROT2 flat: **7.88 s prefill / 0.704 s decode (4 tok)**, ids match 1K ROT2. 262,144 ROT4+KV_HOST: **4.20 s / 1.155 s (8 tok)**, ids identical to 1K ROT4. |
| `E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf` | K2-Horizon (`k2-horizon`) | 21 GB | 524,288 / **524,288** | ROT4+`KV_HOST`: auto **11,248 MiB** + **28.991 GB** host KV; ROT2+`KV_HOST`: **11,248 MiB** + **16.106 GB** host KV; BF16 flat tested 32,768 (**4,272 MiB**, `kv_bytes=6.442 GB`) | Auto host cache 3,070 MiB (ROT4) / 15,255 MiB (ROT2) on 48 GB host; flat ROT at 1,024 = 10,224 MiB | 1K BF16: 5.07 s/1.42 s; ROT4 2.44 s/0.98 s; ROT2 2.36 s/1.05 s. 524,288 ROT4+KV_HOST: **1.78 s prefill / 0.927 s decode (8 tok)**; ROT2+KV_HOST: **2.36 s / 0.891 s**; both ids match 1K runs. |
| `E:\Inkling-2-Mini-UD-Q2_K_XL.gguf` | Inkling2 (`inkling2_loop`, 24 layers / 48 visits) | 8.5 GB | 1,048,576 / **1,048,576** | ROT4 opt-in: auto cache **2,038 MiB**, `kv_bytes=9.754 GB`; DSpark k=1 at 1M: cache **1,505 MiB**, `ink_ds_vram_mib=532`, host draft KV **4,097 MiB**; opt-in LooM (`INK_LOOM=1`) halves unique layer caches: 1K BF16 `kv_bytes` 242,221,056->141,557,760, 262K BF16 8.809->4.425 GB, 1M ROT4 9.754->4.898 GB | 48 GB host; DSpark host KV subtracted from host cache (7,529 MiB budget in that run) | 1,048,576 ROT4: **1.30 s prefill / 0.23 s decode**, ids match 1K run (`The user`). 1K cat / 48 tok: off **3.239 s** (14.82 tool), DSpark Q8_0 k=1 **2.743 s** (17.50 tool), all ids identical. 262,144 DSpark k=2: 0.854 s vs 1.014 s off, cache 7,392 MiB, `ink_ds_vram_mib=1557`. LooM opt-in (1K BF16 15.49->16.68 tok/s; 262K BF16 17.99->21.01; 1M ROT4 14.88->19.64; DSpark k=1 1K 21.34 tool) is faster and halves cache, but output diverges from the per-visit-KV checkpoint after ~12 tokens on a 48-token prompt (48/48 ids differ; approximate/not lossless; see section 10). |
| `C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-0000[1-6]-of-00006.gguf` | DeepSeek-V4.1-Flash (`deepseek41`, 6 shards) | 130 GB | 1,048,576 / **1,048,576** | Compressed latent/indexer; auto cache **9,078 MiB**, `kv_bytes=0.939 GB` + 256 MiB score buffer | Automatic host cache; explicit 2,048 MiB VRAM cache tested for replay | Answers `4` at 1M. Opt-in `DS41_REPLAY=1`: 352-tok prompt prefill **34.80 -> 25.24 s** (10.11 -> 13.94 tok/s), 3,294-tok needle **278.60 -> 126.71 s** (11.82 -> 26.00 tok/s), identical ids (`MERIDIAN-742`). |
| `E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf` + `E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf` | DeepSeek-V4-Flash (`deepseek4`) + preview MTP companion (`deepseek4-dspark`) | 53.5 / 57.5 GB + 1.31 GB companion | 1,048,576 / **1,048,576** | Compressed latent/indexer; auto cache **8,056 MiB** (target) / **7,773 MiB** (with MTP, `ds4_mtp_vram_mib=1306`), `kv_bytes=2.025 GB` | Automatic host cache | Answers `4` at 1M. Prime prompt 16 tok / 16 out: off decode 4.13589 s cold / 1.75026 s warm; MTP k=1 3.51485 s / 1.75724 s (8 batches, 16 verified, 14 accepted per run); ids identical. k=2/k=3 slower; default off. |
| `E:\GLM-4.7-Flash-Q4_K_M.gguf` | GLM-4.7 (`deepseek2` split MLA) | 16.9 GB | 202,752 / **202,752** | BF16 MLA latent; auto cache **831 MiB**, `kv_bytes=10.978 GB` | Automatic host cache | Answers `4` at full 202,752 context (after split-MLA resident fix). |
| `C:\models\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` | DeepSeek-V2 (`deepseek2`) | 9.7 GB | 163,840 / **163,840** | BF16 MLA latent; auto cache **6,418 MiB**, `kv_bytes=5.096 GB` | Automatic host cache | Coherent output (`The answer`) at full 163,840 context. |
| `E:\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf` | Gemma 4 26B-A4B (`gemma4`, 30L, 128E top-8) | 10.55 GB | declared 262,144; 262,144 and **1,048,576** tested in `KV_HOST` mode | BF16 KV flat+sliding rings (`kv_bytes=398,458,880` at 4K; device KV quantized modes `rot2/4/8`, `k4v8/k8v4`, `nvfp4`, `flagrot`, `flagrot-qw`, `saw-int4`, `qjl`, `kvlinc`, `kvlinc-qjl`, and flat INT8 all tested; `KV_HOST=1` backs full-layer BF16 KV in pageable host RAM) | 48 GB host; 32 GiB reference budget; host cache auto cap 30 GiB; `HOST_CACHE_MIB=16000/30000/40000` at 1M report configured `host_cache_budget_cfg_mib=0/9520/19520` (20,480 MiB host-KV reserve; Gemma 4 weights fit VRAM, so host cache slots=0) | **Warm prefill 614 tok: 0.4005 s = 1,533 tok/s** (device KV, `MAX_CONTEXT=2048`, `CHUNK=1024`, `DOT4=1`; final rerun 1533.13/1532.45/1532.38, cold first run 0.667 s / 920.3; earlier pass 0.4058 s / 1,513), output `1509`; `KV_HOST=1`: 0.4131 s = 1,486 tok/s at 262,144 and 0.4137 s = **1,484 tok/s at 1,048,576**, output `1509`. 1,215-token chunked prompt (`CHUNK=1024`): device KV 1.079 s / 1,126 tok/s, host KV 1.116 s / 1,088 tok/s, both `1509 5724`. Warm decode (prompt `Hello`, 9 new tokens, 8 decode steps; 8 warm runs across two builds): 70.2-70.7 ms per 8 steps = **~127.8 tool tok/s / ~113.6 decode steps tok/s** median (range 127.2-128.2 tool), output ids `9259 236888 2088 740 564 1601 611 3124 236881`; traced decode 8.066 ms/step device, 635 kernels/step. |
| `D:\gemma-4-26B_q4_0-it.gguf`, `D:\gemma-4-31B_q4_0-it.gguf` | Gemma 4 26B-A4B MoE / 31B dense (`gemma4`, Q4_0) | 14.44 GB / 17.65 GB | both declared **262,144**; 26B tested 4,096 and 262,144 (host KV, 1,215-token prompt), 31B tested 1,024 and 262,144 (host KV, short prompt) | BF16 / host-backed full-layer KV; 26B: `kv_bytes=398,721,024` device part, workspace `209,155,072`, `vram_weight_cache_mib=10162`, host cache 3,840 slots / 12,255 MiB (cfg 16,000 honored); 31B: `kv_bytes=1,426,587,648` device part, workspace `312,737,872`, cache 10,000 MiB, `host_cache_budget_cfg_mib=10240` at 262,144 | 48 GB host; host cache 16/30/40 GiB config accepted (26B); both load and generate `9259` (`Hello`, 1 token) at declared 262,144. 26B 1,215-token prompt at 262,144 host KV: prefill 17.42 s, output `1509 5724`; 31B short prompt prefill 3.88 s, wall 30.4 s (weights streamed; dense layers). |
| `E:\flint-q4_1.gguf` | Flint (`flint`) Q4_1 real artifact | 24.96 GB | declared **262,144** / tested 2,048, 8,192, 16,384, 32,768, 65,536, 131,072 and **262,144** | BF16 KV, `CHUNK=64`; at 262,144 `kv_bytes=7,571,243,008`, workspace `32,401,408`, `vram_weight_cache_mib=4108` (auto cache shrinks to fit KV in 12 GB) | Host cache auto; OS page cache warm after first load | Loads, tokenizes and generates at every tested context through declared 262,144; prompt `Hello` (3 tok) -> `150006`; warm prefill **0.676 s** at 262,144 (~4.4 tok/s, weights streamed), earlier cold 1.373 s at 2,048. 2 output tokens 0.354 s (tool 5.65 tok/s) at 2,048. |

### Also verified during the model sweep

Small/dense, ternary and extra GGUF targets load and generate: Ternary-Bonsai
2B/27B PTQ1/PQ2/Abliterated-PTQ1-MTP, `Llama-3.2-1B-Instruct-Q8_0.gguf`,
`MiniCPM5-2B-Q4_K_M.gguf`, `caden-sql-1.5b-q4_k_m.gguf`,
`camne-1.5b-Q4_K_M.gguf`, `smolcode-coder-cpp-1.5b-q4_k_m.gguf`,
`Bitnet-SmolLM-135M` Q3_K_M/Q8_0, `bitnet-b1.58-2B-4T-TQ2_0.gguf`,
`tinyllama-15M-stories-Q3_K_M.gguf`, `Tiny-Moe.Q4_K_M.gguf`,
`Whittle-Next-27B-A3B-v4.4-Q5_K_M.gguf`, `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf`,
Inkling2 `AH-Inkling-2-Mini-IQ2_M.gguf` / `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` /
`26B-A1.5B-Inkling-The-Deckard4-GLM-ps1-HERE2-Q4_K_M.gguf`.

### Text runtimes implemented in this cycle (synthetic + real verification)

| Model (GGUF) | Architecture | Runtime | Verified evidence | Pending |
|---|---|---|---|---|
| `gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf`, `gemma-4-26B_q4_0-it.gguf`, `gemma-4-31B_q4_0-it.gguf` | `gemma4` | `init_gemma4` / `gemma4_forward_chunk`: sliding-window ring + full-attention caches, per-layer KV heads/dims, K=V full layers, proportional RoPE (`rope_freqs.weight`), QK/V RMS norms, GeGLU MLP + softmax top-k MoE with expert output scales/two-bank gate_up experts, sandwich norms, layer scale, tied head + logit soft cap; `gemma4` BPE tokenizer (U+2581, merges, `<0xXX>` byte fallback); BF16 KV + opt-in INT8/ROT/NVFP4/FlagRot/SAW/QJL/KVLINC KV; `KV_HOST=1` BF16 full-layer host KV; fused RMSNorm/scale/add, `gemma4_post_norms_f32` (post pair+add+layer scale) and `gemma4_qkv_norm_rope_f32` (Q/K/V head norms + Q/K RoPE), shared-cos/sin Q/K RoPE; on-the-fly i8 dot4 dense (Q5_K 64x64 or 64x128 tile) and routed MoE paths (`DOT4=1`) | Synthetic 4-layer MoE (sliding+full, Q8_0, 4 experts top-2): greedy `12 12 26 26` matches independent FP64 reference; top-1 `2.8380` vs `2.839584` (BF16 KV); synthetic dense `12 12 12 12` matches; chunked prefill matches; `test_families` PASS. Real 26B-A4B Q2_K_XL: final warm prefill **1,533 tok/s** at 614 tokens (0.4005 s; earlier pass 1,513), decode **~127.8 tool / ~113.6 steps tok/s** median across 8 warm runs at prompt `Hello` (127.2-128.2 tool); outputs `1509` (614 tok) / `1509 5724` (1,215 tok) and `9259 ...` after every optimization; all 13 KV modes load/generate `9259` at 4K; INT8/ROT2/ROT4/NVFP4/QJL pass at 262,144; host-KV 262,144 and 1,048,576 load/generate `1509` with 614-token chunks (1,486/1,484 tok/s); prompt >1024 chunked (1,215 tok) outputs match BF16 device KV (`1509 5724`; ROT4/QJL match, NVFP4 diverges as expected lossy); 1,215-token host-KV prompt also yields `1509 5724`. Real Q4_0 26B MoE and 31B dense load/generate `9259` at declared 262,144 with host KV (26B 1,215-token prompt `1509 5724`). New oracles: Q5_K/Q6_K decode rows=64/1024 tokens1/2 max_err <= 1.6e-4 vs FP64 host dequant; fused ops including post-norms and QKV norm+RoPE match unfused sequences; routed i8 non-tiled and tiled (counts > launch cap 48) PASS | Assistant MTP, DFlash/DSpark, vision tower, Gemma 4 E2B/E4B/12B unified architecture; host-backed KV only for BF16 (KV_HOST + quantized KV rejected), quantized KV is device-resident; `kvlinc` requires flat full-context caches (sliding layers allocated flat); long host-KV decode re-streams history per token (functional, not fast); performance targets >2500 prefill / >140 decode steps not yet met (measured 1,533 prefill / ~127.8 tool, ~113.6 steps) |
| `flint-q4_1.gguf` (24.96 GB) | `flint` | `init_flint` / `flint_forward_chunk`: GQA with per-head QK RMS norms and learned attention sinks (`attention_gqa_sink_f32`), sliding-window mask + NeoX RoPE on `rope_pattern` layers, no positional encoding on full layers, leading dense SwiGLU blocks, sigmoid top-k MoE + ungated shared expert, final norm and untied `output.weight`; `flint` BPE split pattern | Synthetic 3-layer (dense full no-rope, MoE sliding+RoPE, MoE full no-rope, Q8_0, BF16 router): greedy `29 29 29 29` matches independent FP64 reference; top-5 matches; chunked prefill matches; `test_families` PASS. Real `E:\flint-q4_1.gguf` loads and generates at every tested context through declared **262,144** (`Hello` -> `150006`; at 262,144 KV 7.57 GB, weight cache 4,108 MiB, warm prefill 0.676 s; 2 outputs 0.35 s at 2,048) | Real `Flint-UD-Q4_K_XL` (23.4 GB) not separately present; tool-call/typed-decision output parsing, KV codecs, context-lookup drafting, serving |
| `Hy4-flash-dondon-Q2_K_M-00001-of-00002.gguf` + Engram table (~56 GB + 36 GB), synthetic 3-layer fixture verified | `hy_v4_flash` (Hy4-Flash) | `init_hy4` / `hy4_forward_chunk`: 4-stream identity hyper-connections with learned pre/post gates and output collapse, hybrid absorbed gated MLA with per-head learned sinks in BF16 `[kv_lora, k_pe]` caches (sliding-window ring and sparse layers; opt-in `NINFER_RDNA2_KV_HOST=1` moves sparse latent KV to pageable host and stages selected blocks/tails per chunk via `mla_attention_staged_f32`), compressed k-pool indexer (`kpool=4`, top-k block selection plus tail, pooled F32 cache; pooled row loaded once per warp across indexer heads), leading dense SwiGLU layer, latent clamped-SwiGLU MoE (`top_k` renormalized sigmoid scores + shared expert), Engram hash table lookup/norm/residual update (`per_layer_token_embd` Q4_0/IQ4_NL/Q8_0), batched pinned MLA absorption (`mla_absorb_wk_f32`) and value projection (`mla_v_batched_f32`), context-budget reserve including pooled/indexer/staging state | Synthetic 3-layer (2 sparse + 1 SWA, H=256, 4 experts top-2, 4 Engram cols, window 16, Q8_0/BF16): `ab` greedy `3 407 335 493` matches reference, first top-5 `3(1.0182) 414(0.8865) 345(0.7943) 303(0.7897) 407(0.7575)` vs FP64 `3(1.014727) 414(0.885703) 345(0.795216) 303(0.793302) 407(0.753315)`; `ababab` chunk=2 and chunk=8 both `329 393 401 369` and match the BF16-KV-rounded reference exactly (`369(0.7983) 114(0.7891) 319(0.7753) 311(0.7685) 151(0.7647)`); 32-token prompt at declared 1,048,576 context: normal and `KV_HOST=1` both output `303 398 430 101` with identical logits (`diff_count=0`), host mode frees 384 MiB VRAM (`kv_bytes` 402,702,336 -> 49,152; auto cache 10,728 -> 11,112 MiB); `hy4_q_fast=6`, `hy4_v_fast=6` active on 6 layer-forward passes; 16 new Hy4 op/sink/indexer/Engram/attention/staged/batched oracle checks PASS | Real Hy4-Flash GGUF not on E:/C: (56 GB weights + 36 GB Engram); tokenizer metadata/dialect and real load/prefill/decode/score unverified; KV is BF16 only (host-backed or VRAM; no quantized/paged KV for Hy4 yet), per-layer host staging syncs, single-sequence only, no context cache/serving/TP/vision/drafting |

To reach this verification, the smoke runtime on the target host ran:

```powershell
$env:NINFER_RDNA2_MAX_CONTEXT = '64'
$env:NINFER_RDNA2_CHUNK = '2'
& .\ninfer_rdna2_test_smoke.exe <synthetic-gemma4-flint-or-hy4.gguf> 'ababab' 4
# Hy4 long SWA-window check: prompt ('ab' * 12), 3 output tokens, chunk 8
```

Full details, paper table and pending model items are in [`TODO.md`](TODO.md).

Supported families/architectures in the RDNA2 runtime: `qwen3_5`/`qwen35`,
`qwen35moe`, `qwen3moe`, `qwen4exp`, `gemma4`, `flint`, `hy_v4_flash`,
`inkling2_loop`, `deepseek2`, `deepseek4`, `deepseek41`, `k2-horizon`,
`laguna`, `llama`, `qwen2`, `bitnet`, plus GGUF companion paths for
Qwen35-MoE MTP/embedded nextn, DFlash, DFlash2, Inkling2 DSpark, and
DeepSeek-V4 preview MTP.

## Large-context and KV features

- **Sparse QSA KV** for Qwen4/Qwen3.8: flat INT8 and every flat ROT codec
  (`rot2/4/8`, `k4v8/k8v4`, `nvfp4`, `flagrot`, `flagrot-qw`, `qjl`, `saw`,
  `kvlinc`, `kvlinc-qjl`) with exact full/suffix dense parity.
- **Paged ROT KV** for Qwen4/Qwen3.8: `rot2/4/8` and hybrids in packed 4 KiB
  token slots (Qwen4 ROT4 geometry `576 B/token`, `tpp=7`) for both the
  host-backed evict pool and lazy slab tables. Paged INT8 and paged
  NVFP4/FlagRot/QJL/SAW/KVLinC remain rejected.
- **Host-backed ROT KV** for `k2-horizon`/`qwen3moe` (`NINFER_RDNA2_KV_HOST=1`):
  4-aligned streaming chunks with online-softmax state in the rotated domain.
- **Host-backed Hy4-Flash sparse KV** (`NINFER_RDNA2_KV_HOST=1`):
  sparse-layer BF16 latent rows move from VRAM to pageable host memory
  (`hy4_host_kv_bytes`; ~13.5 GiB for 12 layers × 1M tokens at real geometry),
  SWA layers stay in VRAM rings, and each chunk stages only the early causal
  rows, unique selected complete kpool blocks and per-token tail rows into a
  reusable device cache for `mla_attention_staged_f32`. Automatic VRAM reserve
  excludes the sparse KV cache and includes staging; configured host expert
  cache budget subtracts `hy4_host_kv_bytes` (`host_cache_budget_cfg_mib`).
  Synthetic 1,048,576-context check: normal vs host outputs/logits identical
  (`diff_count=0`), VRAM KV `402,702,336 -> 49,152` bytes, auto cache
  `10,728 -> 11,112` MiB. Explicit budgets 16000/30000/40000 MiB minus a
  384 MiB synthetic host KV report configured budgets 15616/29616/39616 MiB.
- **Batched pinned Hy4 MLA and indexer scoring**: when `attn_k_b`/`attn_v_b`
  are pinned, `mla_absorb_wk_f32` absorbs all heads in one launch and
  `mla_v_batched_f32` performs the per-head value projection across all tokens
  in one launch (with scalar-linear fallback for unpinned/unsupported types);
  the indexer score kernel loads each pooled row once per warp and reuses it
  across all indexer heads (up to 16× less pooled bandwidth).
- **Context cap** raised to **1,048,576**. Automatic VRAM budgeting reserves
  KV/indexer/state growth before sizing the weight cache (including Gemma 4
  sliding rings + full caches, Flint sliding/full caches, and Hy4-Flash BF16
  latent caches + indexer pooled/tail/score buffers); host-cache
  budget reserves full-context host KV backing (BF16 or packed ROT bytes) and
  caps automatic pinned experts at 30 GiB.
- **Drafting** (all opt-in, default off): Qwen35-MoE MTP companion/embedded,
  Inkling2 DSpark, Ornith DFlash2 Q4_K_M/Q2_0, Laguna DFlash, DeepSeek-V4
  preview MTP with auto-discovery.

- Lossy opt-in MoE top-k cap (`NINFER_RDNA2_MOE_K`): clamps the
  artifact's top-k (renormalized over the kept experts) at init for
  Qwen4exp, Qwen35-MoE, Qwen3-MoE, Laguna, K2, DeepSeek2, DeepSeek4,
  DeepSeek4.1, Inkling2, Gemma4, Flint and Hy4-Flash; lossless artifact top-k
  remains the default. Qwen4-35B cat-prompt warm
  sweep: 52.86 / 54.95 / 56.52 tool tok/s at off / k=6 / k=4 with output ids
  diverging at token 7 / 5 (see `benchmark-6700xt.m` §7).

## Tests and verification

```powershell
$env:HSA_OVERRIDE_GFX_VERSION = '10.3.1'
cd build\rdna2-dev\bin
.\ninfer_rdna2_test_families.exe
.\ninfer_rdna2_test_gguf_formats.exe
.\ninfer_rdna2_test_paged_multi.exe
.\ninfer_rdna2_test_e2e.exe 'E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf' scores
```

Current gate status (2026-12-22, High performance plan): build exit 0;
`test_families` exit 0; `test_gguf_formats` exit 0 (includes `decode oracle
q5_k/q6_k` rows=64/1024 tokens=1/2 max_err <= 1.6e-4 vs independent FP64 host
dequant, `grouped_moe_i8_nt1`, `grouped_moe_i8_tiled` counts=100 against a
48-route launch cap, `gemma4 fused norm/scale/rope ops PASS` including exact
`gemma4_post_norms_f32` and `gemma4_qkv_norm_rope_f32` vs unfused sequences,
paged-ROT and sparse-QSA checks); `test_paged_multi` exit 0; PTQ1 gate exit 0
with `scores -6.73554707 -12.9865961`, `next_after_three=0`; `git diff --check`
exit 0. Gemma 4 real-artifact gates: `E:\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf`,
`D:\gemma-4-26B_q4_0-it.gguf`, `D:\gemma-4-31B_q4_0-it.gguf` and
`E:\flint-q4_1.gguf` all load and generate deterministic ids; all 13 Gemma 4
KV modes (off/rot2/rot4/rot8/k4v8/k8v4/nvfp4/flagrot/flagrot-qw/saw-int4/qjl/
kvlinc/kvlinc-qjl) pass at 4K and INT8/ROT2/ROT4/NVFP4/QJL pass at 262,144;
host-KV reaches declared 262,144 and the 1,048,576 override (26B Q4_0/31B at
declared 262,144, Flint at declared 262,144).

## Not supported yet / known gaps

- Missing model families: **dense Qwen4** (`Qwen4ForCausalLM`),
  **Edge0-145B/120B**, and **Dexter-1** (`DexterPolicy`/ActionEngine).
  **Hy4-Flash (`hy_v4_flash`) text runtime is synthetic-verified** and its real
  artifacts are not on E:/C:; **Gemma 4 and Flint now have real-artifact
  load/prefill/decode verification on this host** (see table above and
  `benchmark-6700xt.m`).
- Hy4-Flash extras not implemented: real tokenizer metadata/dialect and
  tool-call/Engram checks on a release GGUF, quantized/paged KV or packed
  KV codecs for the BF16 latent cache, async overlapped host staging (current
  host KV path synchronizes once per sparse layer per chunk), packed/grouped
  projections for unpinned attention weights, prefix cache/serving, and tensor
  parallelism (the runtime is single-sequence and supports one dense layer
  plus latent MoE layers with one shared expert).
- LooM (§10): opt-in `NINFER_RDNA2_INK_LOOM=1` implements loop-invariant KV
  sharing for `inkling2_loop` (later passes read an earlier visit's cache;
  `INK_LOOM_MODE` = `publish` paper default, `pair_first`, `pair_last`,
  `pair_outer`, `overwrite`, `mid`; `INK_LOOM_LAYERS` filters layers). It
  reduces unique layer caches (24 vs 48 visits: 1K BF16 242,221,056 ->
  141,557,760 B; 262K BF16 8,809,086,976 -> 4,424,990,720 B; 1M ROT4
  9,754,705,920 -> 4,897,800,192 B) and passed kernel oracles plus real e2e
  runs including chunked prompts and DSpark. Measured NLL on an 85-token
  prose prompt: default 2.35785; `publish` 3.03709 (+0.679); best LooM mode
  `mid` 2.48388 (+0.126); ROT4 KV without LooM 2.38984 (+0.032) at smaller
  memory. It is **approximate on the existing Inkling2 checkpoint** (trained
  with per-visit KV), not lossless; greedy ids can match while NLL degrades,
  and KV quantization dominates it on this checkpoint. Default remains off.
  Authors' random-depth training/path search, skipped-layer publication
  reuse, learned planner, grouped memory, and SWA replay prefill are not
  implemented.
- Gemma 4 companion components not implemented: Assistant MTP drafter,
  DFlash/DSpark drafters, vision tower, Gemma 4 E2B/E4B/12B unified
  architecture (per-layer input embeddings/shared KV layers/audio). Gemma 4
  performance measured 1,533 tok/s warm prefill (614 tokens) and ~127.8 tool /
  ~113.6 decode-steps tok/s (8-run range 127.2-128.2 tool) on 26B-A4B UD-Q2_K_XL, short of the >2500 / >140
  goals; trace attribution and remaining gaps are in `benchmark-6700xt.m`
  (dense i8 ~149 ms prefill: Q5_K ~95, Q6_K ~38, Q8_0 ~18; routed gate/up
  ~128 ms tiled plus one IQ3_XXS layer ~11 ms at ~10.9 ms; down ~66 ms;
  attention ~28 ms per prefill; decode 8.066 ms/step, 635 kernels/step).
  Gemma 4 host-backed KV is BF16-only (quantized
  + KV_HOST is rejected explicitly); quantized KV is device-resident; `kvlinc`
  needs flat caches (sliding layers are allocated flat); long-context host-KV
  decode re-streams history per token. Q4_0 26B/31B and Flint reached declared
  262,144 in short/1,215-token checks; 31B long prompt still streams dense
  weights per forward and Flint has no host-KV/quantized KV path.
- Flint extras not implemented: tool-call/typed-decision output parsing,
  KV quantization/paging, context lookup drafting.
- Artifact format: GGUF only; upstream `.ninfer` v3/v4 package loading is not
  implemented in the RDNA2 runtime (also blocks `.ninfer`-only Edge0,
  Dexter-1 and official releases).
- Paged INT8 and paged NVFP4/FlagRot/QJL/SAW/KVLinC KV are rejected; only ROT
  paged modes are supported.
- TQ1/TQ2 GGUF artifacts on disk are misquantized/missing tokenizer metadata
  (diagnosis in `diagnose-6700xt.m` §2.5); the codec kernels themselves pass
  real-shape oracle tests.
- No serving stack (HTTP/OpenAI/Anthropic/WebSocket), vision tower, video,
  tensor parallelism, pipeline stages, or distributed multi-GPU in this RDNA2
  tree. The runtime is single-sequence except explicit `max_sequences > 1`
  paths for Laguna/Qwen4.
- DeepSeek-V4 preview MTP is neutral warm and slower at k>=2; only the first
  draft is accepted. DFlash2 is slower than off on the short Ornith prompts.
  All drafting defaults remain off.
- Long-active-context host-KV attention is PCIe/host-bandwidth bound and only
  short prompts at declared context were measured (e.g. K2 524K host KV,
  Inkling2 DSpark 1M host KV).

## Repository layout

- `src/rdna2/` — native HIP kernels, GGUF artifact loader, streaming weight
  cache, paged KV pool, tokenizer adapters, runtime (`~55k` lines)
- `tests/rdna2/` — smoke, format/codec/oracle, paged, optimized and E2E tests
- `docs/rdna2/` — long-context/KV research notes, trace maps, benchmark context
- `cmake/Rdna2.cmake`, `cmake/NinferPlatform.cmake` — `NINFER_TARGET=rdna2`
- `benchmark-6700xt.m`, `diagnose-6700xt.m` — measured run log and diagnosis

Based on NInfer (Apache-2.0); RDNA2/HIP implementation and this branch's engine
are an independent native backend.

## Acknowledgements and references

Thanks to the people, projects and authors whose open-source work, specifications,
models and research made this engine possible. This RDNA2 backend is independent
code, but it builds on their interfaces, formats, data and ideas.

### Engines, libraries and tools

- **NInfer upstream** — [Neroued/ninfer](https://github.com/Neroued/ninfer)
  (Neroued and contributors), Apache-2.0. The original engine architecture,
  documentation, model-math references, tooling and benchmark methodology.
- **llama.cpp / ggml** — [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
  (Georgi Gerganov and contributors, MIT): GGUF format and schema, ggml block
  quantization formats and reference decode formulas (Q2_0, Q4_K, Q5_K, Q6_K,
  Q8_0, IQ formats, TQ1_0/TQ2_0), and model-conversion conventions. The device
  codec comments cite `ggml-quants` / llama.cpp commit
  `a25c9865fe03c954c93fd755b5d79ae86ba99750`.
- **Nibbler** — Helge Keck (MIT): the NVFP4 format notes
  (`docs/spec/05-nvfp4.md`) referenced for E2M1/UE4M3 decode math in
  `src/rdna2/ops/ggml_quant.cuh`.
- **llama-jinja / Jinja** — derived in NInfer from llama.cpp's `common/jinja`
  (commit `7609846557c50f9d984719a9e1e8c5f3d02f807b`, MIT, Copyright The ggml
  authors): chat-template rendering. Unicode case tables come from Unicode
  17.0.0 `SpecialCasing.txt`/`DerivedCoreProperties.txt` under their license.
- **utf8proc** — Jan Behrens and the Public Software Group; Steven G. Johnson,
  Jiahao Chen, Tony Kelman, Jonas Fonseca, JuliaStrings and contributors (MIT):
  Unicode normalization/UTF-8 support used by the text/tokenizer path.
- **nlohmann/json** — Niels Lohmann (MIT): JSON parsing used in the runtime and
  GGUF metadata tooling.
- **Bundled upstream components** (present in `third_party/` for the inherited
  NInfer build; not linked into the RDNA2 runtime): cpp-httplib (yhirose, MIT),
  spdlog (Gabi Melman and contributors, MIT), tomlplusplus (Mark Gillard, MIT),
  XGrammar (XGrammar Contributors, see `third_party/xgrammar/LICENSE`).
- **AMD ROCm / HIP** — AMD and the ROCm/HIP contributors: HIP runtime, AMD clang
  compiler, ROCm tooling and GPUOpen RDNA2 ISA/performance documentation. The
  native gfx1031 build relies directly on this stack.

### Model authors, quantizers and artifact publishers

- **Qwen team (Alibaba)** — Qwen3.5, Qwen3.8-Flash-Next and Qwen4 model
  architectures, tokenizer and chat-template definitions; Qwen2, Qwen3-MoE and
  Qwen3-Coder model families. **Unsloth** and other GGUF quantizers for the
  Qwen GGUF releases tested here.
- **Google** — Gemma 4 26B-A4B and 31B model architecture, tokenizer and QAT
  GGUF releases (`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`); Gemma 4 runtime
  loader, tokenizer and synthetic parity work in this cycle.
- **RecursiveSI** — Flint (`FlintForCausalLM`) model architecture and GGUF
  release (`unsloth/flint-GGUF`); Flint runtime, attention-sink kernel and
  `flint` pre-tokenizer work in this cycle.
- **Tencent HY team** — Hy4-Flash (`HYV4FlashForCausalLM`) architecture,
  technical report and model release; community GGUF quantizers
  (`kaitchup/Hy4-flash-dondon-GGUF`, `Xylolabs/Hy4-flash-GGUF`); Hy4-Flash
  runtime, Engram/indexer kernels and synthetic parity work in this cycle.
- **Poolside** — Laguna model family (`Laguna-S-2.1`) and the Laguna DFlash
  companion artifact.
- **Thinking Machines** — Inkling 2 Mini architecture and model card; the
  Inkling 2 GGUF quantizers and DSpark companion publishers.
- **DeepSeek-AI** — DeepSeek-V2, DeepSeek-V4 and DeepSeek-V4.1-Flash model
  architecture and the DeepSeek-V4.1-Flash technical report
  ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).
- **ISTA-DASLab** — GSQ-RCO DeepSeek-V4.1-Flash GGUF artifacts and Engram table.
- **PrismML / ProCreations / Qwen** — Ternary Bonsai model weights, MTP head and
  DFlash2 adapter components.
- **K2-Horizon, Ornith, Tiel, BitNet and all other model/card authors and GGUF
  quantizers** whose artifacts are listed in `benchmark-6700xt.m`. Check each
  model card and license for weight usage terms; model weights are not included
  in this repository.

### Research papers, codecs and project references

- Full literature and feasibility review: `docs/rdna2/ARXIV_RDNA2_OPTIMIZATION_PLAN.md`,
  `docs/rdna2/MOE_EXPERT_TIER_RESEARCH.md`, and `diagnose-6700xt.m` section 4.
- **MFlashKV** — [arXiv:2612.09588](https://arxiv.org/abs/2612.09588): checked
  KV streaming pattern referenced by the paged/host-backed KV design.
- **Tideway** — [arXiv:2611.14848](https://arxiv.org/abs/2611.14848): 3-tier
  expert storage, heat/pin policies (practical subset implemented).
- **Speculating Experts** — [arXiv:2603.19289](https://arxiv.org/abs/2603.19289):
  online cross-layer route prediction/prefetch (evaluated; default off).
- **MoEpic** — [arXiv:2509.08342](https://arxiv.org/abs/2509.08342) and
  **MoE-SpeQ** — [arXiv:2511.14102](https://arxiv.org/abs/2511.14102): expert
  offload/quantization ideas evaluated against measured host/PCIe limits.
- **Seppia** — [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia):
  3-tier cache, heat pinning and speculative-verification references.
- **Strata** — [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT,
  Copyright 2026 Niko1221 and contributors): n-gram hash, expert-cache and
  CPU-miss-share reference design for the NInfer family.
- **Basalt** — [jesdga95/basalt](https://github.com/jesdga95/basalt):
  MoE streaming/cache references in `docs/rdna2/BASALT_MOE_STREAMING_NOTES.md`.
- **KV cache codecs** — KVLinC, SAW-INT4, TurboQuant/QJL, FlagRot/FlagRot-QW,
  NVFP4 and KVLinC-QJL definitions and measurements are documented in
  `docs/rdna2/QWEN4_MTP_AND_CACHE.md` and captured in the upstream NInfer cache
  research/implementation this branch follows.
- **JEPA / world-model references** (reviewed and evaluated; not imported as
  runtime code, except the optional verification-gating principle used by the
  DeepSeek-V4 preview MTP drafter):
  INTACT ([arXiv:2607.26056v2](https://arxiv.org/abs/2607.26056)) and
  `vanwayplus/open_solved_jepa`; SADL
  ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596)) and
  `zju3dv/SADL`; LeJEPA
  ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)); LeWorldModel
  ([arXiv:2603.19312](https://arxiv.org/abs/2603.19312)); V-JEPA 2
  ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)); Platonic
  representations ([arXiv:2610.39302](https://arxiv.org/abs/2610.39302));
  LeVJEPA scaling laws ([arXiv:2612.06223](https://arxiv.org/abs/2612.06223));
  Chen ([arXiv:2612.26987](https://arxiv.org/abs/2612.26987)); 360-JEPA
  ([arXiv:2612.22573](https://arxiv.org/abs/2612.22573)).
- **Reference implementations consulted for model support** — Hugging Face
  `transformers`, vLLM, llama.cpp, z-lab DFlash/DSpark and associated model
  cards for the architectures and companion formats listed above.

### Licenses

This repository's original code and NInfer-derived tree are Apache-2.0
(`LICENSE`). Third-party licenses and notices remain in `third_party/*/LICENSE`
and `third_party/xgrammar/NOTICE`; model weights and artifacts are governed by
their own model cards and licenses.
