# NInfer-all-RDNA — native ROCm/HIP RDNA2 backend

Native **AMD RDNA2 (gfx1031, RX 6700 XT)** GGUF inference engine implemented with
HIP/ROCm and custom handwritten kernels. This branch is **RDNA2-first**: the
`rdna2` target does not compile, translate, or emulate CUDA kernels. It uses a
separate native runtime under `src/rdna2/` and the upstream CUDA tree is left
inert (`cmake/Rdna2.cmake` returns before the CUDA build).

Measured host: Windows 11 WDDM, AMD Radeon RX 6700 XT 12 GB (gfx1031, 20 WGPs,
80 CUs, 96 MB Infinity Cache), Ryzen 5 5600X, 48 GB DDR4, AMD driver
32.0.21045.29003, HIP runtime 71826491, `HSA_OVERRIDE_GFX_VERSION=10.3.1`.
ReBAR/SAM enabled. All benchmark jobs were run sequentially; full logs,
methodology, and caveats live in [`benchmark-6700xt.m`](benchmark-6700xt.m)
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
| `NINFER_RDNA2_KV_ROT_MODE` | `rot2`, `rot4`, `rot8`, `k4v8`, `k8v4`, `nvfp4`, `flagrot`, `flagrot-qw`, `saw`, `qjl`, `kvlinc`, `kvlinc-qjl` |
| `NINFER_RDNA2_KV_PAGED` | Lazy 4 KiB slab-paged KV |
| `NINFER_RDNA2_KV_POOL_MIB` / `NINFER_RDNA2_KV_POOL_PAGES` | Host-backed evict pool size (`tpp=7` for Qwen4 ROT4 pages, 2 for BF16) |
| `NINFER_RDNA2_KV_HOST` | Host-backed ROT KV staging (`k2-horizon`, `qwen3moe`) |
| `NINFER_RDNA2_MTP_TOKENS` | Opt-in speculative drafting depth (1..7; default off) |
| `NINFER_RDNA2_MTP_FILE` | Explicit MTP/DSpark/DFlash2 companion GGUF |
| `NINFER_RDNA2_DS41_REPLAY` | Opt-in DeepSeek-V4.1 decoder SWA bounded replay |
| `NINFER_RDNA2_INK_DS_HOST_KV` | 0/1 override for Inkling2 DSpark host-backed draft KV |

## Currently supported models and measured results

All timings below are from the RX 6700 XT test host; `prefill` is tokens/s,
`decode` is decode steps/s (`tool` = output tokens / decode seconds as printed
by the smoke binary). Default KV is BF16; quantized modes are opt-in.
See `benchmark-6700xt.m` for exact commands and unfavorable results.

### Main verified models

| Model (GGUF) | Architecture | Size | Declared / tested context | KV mode and VRAM | Host RAM / host cache | Prefill / decode scores |
|---|---|---:|---:|---|---|---|
| `E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf` | Qwen3.8-Flash-Next (`qwen4exp`, 48L, 320E top-10) | 62.4 GB | 262,144 / **262,144** | BF16 flat; auto cache **4,727 MiB**, `kv_bytes=6.963 GB` | 48 GB host, auto cap 30 GiB; 16/30/40 GiB tested | Cat prompt 20 tok / 32 out: **51.6 prefill**, **29.3 decode** (30.3 tool). 15,027-tok prompt: **185.2 tok/s prefill**; 16/30/40 GiB warm **54.0-57.1 prefill, 32.9-33.7 decode** (37.2-38.5 tool). Answers `4` at full context. |
| `E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf` (+ `-00002-of-00002.gguf`) | Qwen4-35B-A3B (`qwen4exp`, 40L + MTP, 256E top-8) | 49 GB | 1,048,576 / **1,048,576** | ROT4 flat: auto cache **4,149 MiB**, `kv_bytes=7.448 GB`; BF16 paged evict (16/64 MiB pool): auto **9,799 MiB**, `kv_bytes=1.450 GB`; paged ROT4 (16 MiB pool): auto **9,876 MiB**, `kv_bytes=1.420 GB` | Auto host cache cap 30 GiB; 16/30/40 GiB tests: slots/budget 8,354/15,999, 10,240/19,540, 10,240/19,540 MiB | Cat prompt 31 tok / 32 out, MTP off: **48.3 decode** (49.8 tool); host cache 16/30/40 GiB warm **49.2/50.2/49.9 decode** (50.8/51.8/51.5 tool). 3,227-token prompt at 1M, paged ROT4 pool 16 MiB: **22.68 s / 142.3 tok/s prefill**, **0.1197 s / 33.4 tool decode**, 19,167 evictions / 18,643 host loads / 18.0 MiB pinned host KV, ids match flat ROT4 (`2064 5686 1040 488`). Flat ROT4 same prompt: 35.06 s / 92.05 tok/s prefill, 0.1734 s decode. Answers `4` at 1M in all flat ROT modes (`rot2` 6,706 MiB/4.76 GB KV; `rot8`/hybrids; `nvfp4`/`flagrot`/`flagrot-qw` 4,149 MiB/7.45 GB; `qjl` 3,430 MiB/8.20 GB; `saw` 4,469 MiB/7.11 GB; `kvlinc` 7,026 MiB/4.43 GB; `kvlinc-qjl` 6,307 MiB/5.19 GB). |
| `E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf` | Qwen3.5 MoE (`qwen35moe`) | 19.7 GB | 262,144 / **262,144** | BF16 flat; auto cache **5,124 MiB**, `kv_bytes=5.435 GB`; MTP k=1 at 262K cache **5,031 MiB**, `q35m_mtp_vram_mib=1116` | 48 GB host; 10,240 expert slots auto host cache 17,208 MiB | Cat prompt 20 tok / 32 out: off **2.659 s** decode (12.04 tool); MTP k=1 **1.372 s** (23.32 tool), k=2 1.707 s. 128-tok output: off 7.345 s (17.43 tool), k=2 **4.238 s** (30.21 tool), k=1 4.470 s; ids identical to off. Full 262,144 with k=1 answers `4` (prefill 1.65 s). |
| `E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf` | Qwen3.5 MoE + embedded `blk.40` nextn MTP | 26.7 GB | 262,144 / **262,144** | ROT4/BF16; embedded MTP `q35m_mtp_vram_mib=1466`, cache **4,681 MiB**, `kv_bytes=5.435 GB` | Auto host cache | 198-tok prompt / 32 out: off 1.354 s (23.64 tool), embedded k=1 **1.324 s** (24.17 tool), k=2 1.428 s, k=3 1.660 s; ids identical. Full 262,144 k=1 answers `4` (prefill 6.11 s). |
| `E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf` | Qwen3.5 MoE (`qwen35moe`, 48L) | 40 GB | 262,144 / **262,144** | ROT4 flat: auto cache **9,526 MiB**, `kv_bytes=1.968 GB`; + embedded MTP k=1: **6,635 MiB**, `q35m_mtp_vram_mib=2890`; + DFlash2 Q4_K_M opt-in: **8,734 MiB**, `q35m_df2_vram_mib=791` | Automatic host cache; DFlash2 Q4_K_M/Q2_0 slow on short prompts vs off | 16-token cat: off 3.009 s (5.32 tool), embedded MTP k=1 **2.643 s** (6.05 tool); full 262,144 ROT4 answers `4`. DFlash2 Q4_K_M attaches (ids identical) but 2.433 s vs 2.080 s off; Q2_0 5.35 s vs 3.64 s. |
| `E:\Laguna-S-2.1-PS-IQ2_XXS.gguf` | Poolside Laguna (`laguna`) | 31 GB | 262,144 / **262,144** | ROT4 opt-in: auto cache **6,781 MiB**, `kv_bytes=3.666 GB` | Automatic host cache | Answers `4` at 262,144. DFlash companion `E:\laguna-s-2.1-DFlash-Q4_K_M.gguf` supported opt-in. |
| `E:\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf` | Qwen3-MoE (`qwen3moe`, 53B) | 32.1 GB | 262,144 / **262,144** | ROT2 flat: auto cache **4,554 MiB**, `kv_bytes=7.046 GB`; ROT4 + `KV_HOST`: **11,248 MiB** VRAM + **12.684 GB** host KV | Host cache 18,621 MiB (ROT4+KV_HOST); auto host cache 30 GiB cap | 1K BF16: prefill 4.43 s, decode 1.16 s; ROT4 flat 4.10 s/1.10 s; ROT2 flat 4.09 s/0.89 s. 262,144 ROT2 flat: **7.88 s prefill / 0.704 s decode (4 tok)**, ids match 1K ROT2. 262,144 ROT4+KV_HOST: **4.20 s / 1.155 s (8 tok)**, ids identical to 1K ROT4. |
| `E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf` | K2-Horizon (`k2-horizon`) | 21 GB | 524,288 / **524,288** | ROT4+`KV_HOST`: auto **11,248 MiB** + **28.991 GB** host KV; ROT2+`KV_HOST`: **11,248 MiB** + **16.106 GB** host KV; BF16 flat tested 32,768 (**4,272 MiB**, `kv_bytes=6.442 GB`) | Auto host cache 3,070 MiB (ROT4) / 15,255 MiB (ROT2) on 48 GB host; flat ROT at 1,024 = 10,224 MiB | 1K BF16: 5.07 s/1.42 s; ROT4 2.44 s/0.98 s; ROT2 2.36 s/1.05 s. 524,288 ROT4+KV_HOST: **1.78 s prefill / 0.927 s decode (8 tok)**; ROT2+KV_HOST: **2.36 s / 0.891 s**; both ids match 1K runs. |
| `E:\Inkling-2-Mini-UD-Q2_K_XL.gguf` | Inkling2 (`inkling2_loop`, 24 layers / 48 visits) | 8.5 GB | 1,048,576 / **1,048,576** | ROT4 opt-in: auto cache **2,038 MiB**, `kv_bytes=9.754 GB`; DSpark k=1 at 1M: cache **1,505 MiB**, `ink_ds_vram_mib=532`, host draft KV **4,097 MiB** | 48 GB host; DSpark host KV subtracted from host cache (7,529 MiB budget in that run) | 1,048,576 ROT4: **1.30 s prefill / 0.23 s decode**, ids match 1K run (`The user`). 1K cat / 48 tok: off **3.239 s** (14.82 tool), DSpark Q8_0 k=1 **2.743 s** (17.50 tool), all ids identical. 262,144 DSpark k=2: 0.854 s vs 1.014 s off, cache 7,392 MiB, `ink_ds_vram_mib=1557`. |
| `C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-0000[1-6]-of-00006.gguf` | DeepSeek-V4.1-Flash (`deepseek41`, 6 shards) | 130 GB | 1,048,576 / **1,048,576** | Compressed latent/indexer; auto cache **9,078 MiB**, `kv_bytes=0.939 GB` + 256 MiB score buffer | Automatic host cache; explicit 2,048 MiB VRAM cache tested for replay | Answers `4` at 1M. Opt-in `DS41_REPLAY=1`: 352-tok prompt prefill **34.80 -> 25.24 s** (10.11 -> 13.94 tok/s), 3,294-tok needle **278.60 -> 126.71 s** (11.82 -> 26.00 tok/s), identical ids (`MERIDIAN-742`). |
| `E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf` + `E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf` | DeepSeek-V4-Flash (`deepseek4`) + preview MTP companion (`deepseek4-dspark`) | 53.5 / 57.5 GB + 1.31 GB companion | 1,048,576 / **1,048,576** | Compressed latent/indexer; auto cache **8,056 MiB** (target) / **7,773 MiB** (with MTP, `ds4_mtp_vram_mib=1306`), `kv_bytes=2.025 GB` | Automatic host cache | Answers `4` at 1M. Prime prompt 16 tok / 16 out: off decode 4.13589 s cold / 1.75026 s warm; MTP k=1 3.51485 s / 1.75724 s (8 batches, 16 verified, 14 accepted per run); ids identical. k=2/k=3 slower; default off. |
| `E:\GLM-4.7-Flash-Q4_K_M.gguf` | GLM-4.7 (`deepseek2` split MLA) | 16.9 GB | 202,752 / **202,752** | BF16 MLA latent; auto cache **831 MiB**, `kv_bytes=10.978 GB` | Automatic host cache | Answers `4` at full 202,752 context (after split-MLA resident fix). |
| `C:\models\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` | DeepSeek-V2 (`deepseek2`) | 9.7 GB | 163,840 / **163,840** | BF16 MLA latent; auto cache **6,418 MiB**, `kv_bytes=5.096 GB` | Automatic host cache | Coherent output (`The answer`) at full 163,840 context. |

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

Supported families/architectures in the RDNA2 runtime: `qwen3_5`/`qwen35`,
`qwen35moe`, `qwen3moe`, `qwen4exp`, `inkling2_loop`, `deepseek2`,
`deepseek4`, `deepseek41`, `k2-horizon`, `laguna`, `llama`, `qwen2`, `bitnet`,
plus GGUF companion paths for Qwen35-MoE MTP/embedded nextn, DFlash, DFlash2,
Inkling2 DSpark, and DeepSeek-V4 preview MTP.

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
- **Context cap** raised to **1,048,576**. Automatic VRAM budgeting reserves
  KV/indexer/state growth before sizing the weight cache; host-cache budget
  reserves full-context host KV backing (BF16 or packed ROT bytes) and caps
  automatic pinned experts at 30 GiB.
- **Drafting** (all opt-in, default off): Qwen35-MoE MTP companion/embedded,
  Inkling2 DSpark, Ornith DFlash2 Q4_K_M/Q2_0, Laguna DFlash, DeepSeek-V4
  preview MTP with auto-discovery.

## Tests and verification

```powershell
$env:HSA_OVERRIDE_GFX_VERSION = '10.3.1'
cd build\rdna2-dev\bin
.\ninfer_rdna2_test_gguf_formats.exe
.\ninfer_rdna2_test_paged_multi.exe
.\ninfer_rdna2_test_e2e.exe 'E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf' scores
```

Current gate status: build exit 0; `test_gguf_formats` exit 0 (includes
paged-ROT `qwen4_paged_rot` 20 checks `max_abs=0`, flat sparse-QSA full/suffix
`max_abs=0`); `test_paged_multi` exit 0; PTQ1 gate exit 0 with
`scores -6.73554707 -12.9865961`, `next_after_three=0`.

## Not supported yet / known gaps

- Missing model families: **Gemma4** (26B-A4B/31B; target GGUF absent on this
  host, only MTP/DFlash companion files present), **Flint**, **Hy4-Flash**
  (Tencent `HYV4FlashForCausalLM`; Poolside Laguna is separate and supported),
  **dense Qwen4** (`Qwen4ForCausalLM`), **Edge0-145B/120B**, and **Dexter-1**
  (`DexterPolicy`/ActionEngine).
- Artifact format: GGUF only; upstream `.ninfer` v3/v4 package loading is not
  implemented in the RDNA2 runtime.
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
  (Neroued and contributors) and the NInfer-3090/NInfer-all contributors
  (including Don-Chad, ashalliants, WarlaxZ, iamwavecut and everyone credited in
  upstream `CONTRIBUTORS.md`), Apache-2.0. The original engine architecture,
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
