# RDNA2 (gfx1031) Kit Findings — Distilled

**Date:** 2026-12-28 (provided by user, integrated 2026-12-29)
**Target:** RX 6700 XT / Navi 22 (gfx1031), Windows 11, ROCm 10, device LTO OFF.
**Relation to ROCmInfer:** Q8 HSACO family already exists; this kit generalises
it to Q1–Q8 storage tiers. Bottleneck addressed: Q8 dense GEMM in prefill
(94.22 ms of a 512-token prompt).

---

## 1. ROCm on Windows — what "first class" means for gfx1031

- Official HIP SDK: gfx1031 = Runtime only; gfx1030 = full SDK. Not fixable in
  library source (closed driver qualification).
- TheRock: gfx1031 Build Passing / Sanity Tested / Release Ready; most math/ML
  libs build on Windows (rocBLAS, hipBLASLt, MIOpen, CK, hipFFT, rocRAND...).
  Unsupported on Windows regardless: RCCL, rocprofiler-*, amdsmi, hipFile.
- Remaining gap is arch kernel selection, not Windows porting: hipBLASLt has
  no RDNA2 logic trees (no MFMA/WMMA on RDNA2); `torch._int_mm` fails on gfx1031.

## 2. RDNA2 has no tensor cores — diversion, not emulation

Software WMMA on gfx1031 emits the same VOP3P instructions as a native layout,
plus fragment shuffling, and hides the scale splash. Peak is VALU issue:
80 SIMD32 × 32 lanes × 2.424 GHz.

| Instruction | Throughput | Notes |
|---|---|---|
| `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`) | 24.82 TFLOPS | FP32 accumulate |
| `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) | 49.64 TOPS | DP4A equivalent |
| `v_dot8_i32_i4` (`__builtin_amdgcn_sdot8`) | 99.29 TOPS | Int4 dot |

No bf16 dot, no fp8, no mixed-sign dot4 (iu8 is gfx11+). bf16/fp8 inputs must
be converted (to fp16/fp32 or int8) before the dot — never bit-reinterpreted.

## 3. bloodplugs audit

**KEEP:** c8 INT4 kernel (81 TOPS, 81.5% peak, bit-exact incl. ragged),
LOP3 nibble→fp16 dequant + pair-interleaved packing, LDS stride-132 trick,
`ds_read_b128`, group_m swizzle, issue-slot decomposition method, 489 profiles.

**REMOVE:** Blood layer entirely. Kernels were always plain HIP C++; Blood only
wrapped a `hipModuleLoadData`. Costs: cdylib keeps every `@export` (upstream
bug: 2KB→107KB), trap-at-export leaks (upstream bug #950), `GetProcAddress`
chain, hardcoded `C:\Rocm10 amdhip64_7.dll` (two-runtimes-in-one-process
hazard), no stream parameter, launch→sync→copy in hot path, committed
generated blobs that can't be diffed.

**CORRECTNESS WARNING:** c8 end-to-end as naive W4A4 is kernel-exact but
model-destroying (PPL 4.87 → 651). Kernel exactness ≠ quantisation correctness.
W4A16 research line in bloodplugs is frozen after E1–E5 failed quality gates.

## 4. The unified tensor (Q1–Q8 on one core)

Storage formats are not compute formats. Unpack in-register per K-group to
canonical signed codes, then dispatch by code range:

| Code range | Quant types | Dot tier |
|---|---|---|
| codes fit [-8, 7] | Q1, Q2_K, Q3_K, Q4_* | sdot8 (99.29 TOPS) |
| codes to ±127 | Q5_*, Q6_K, Q8_0 | sdot4 (49.64 TOPS, widen at staging) |
| fp16 | — | dot2 (24.82 TFLOPS) / rocBLAS |

Per-group affine math, exact in INT32 before the splash:
```
sum_k qa*(u-z) = sum qa*q_signed  -  (z-8)*sum(qa)     [group sums precomputed]
acc_f32 += scale_a[m,g]*scale_w[n,g]*partial_g          [splash per G=32]
```

Overflow safe: W8A8 worst case K=11008 → 1.8e8 ≪ 2³¹; splash bounds partials.
IQ codebook quants break the affine assumption: LUT-decode at load, then
canonical.

**Expected:** W4A8 ~25–35 TOPS at W4A16 quality (2–2.5× W4A16 GEMM's 13.8 TFLOPS);
W4A4's 81 TOPS is not usable quality without rotation/clipping research.

## 5. Kit design (HSACO, no LTO)

- **Kernels:** device-only compile, ONE arch, no RDC/LTO/fatbin. Seconds, not
  minutes.
- **Host:** links amdhip64 directly, `hipModuleLoadData` once, launches on
  caller's stream, no sync/copy, HIP-graph capturable. DLL-dir/env HSACO path;
  rebuild kernels without relinking host.
- **`--strip-debug` only** (strip-all breaks `hipModuleGetFunction` by name).
- **Verify:** `llvm-objdump -d rdk_gfx1031.hsaco | grep v_dot` (1 instr per
  intrinsic).
- **Build:**
  ```
  clang++ --offload-arch=gfx1031 --cuda-device-only -O3 -std=c++17
    -mllvm -amdgpu-skip-cache-invalidations
  → clang-offload-bundler --unbundle --type=o
      --targets=amdgcn-amd-amdhsa--gfx1031
  → llvm-strip --strip-debug
  ```
- **Kernels shipped** (nothing rocBLAS does better):
  - `gemm_i4` (sdot8), `gemm_i8` (sdot4), `gemm_w4a8` (sdot4+widen+splash-lite)
  - `gemv_w4a16` (decode), `gemv_i8` (decode), `quantize_i8` (per-token G32,
    shfl reduce)

## 6. Integration into ROCmInfer

- Option `ROCMINFER_RDNA2KIT=OFF` default; env `ROCMINFER_RDNA2KIT=1` to route.
- Load-time GGUF repack → canonical G32 (`scale_fp16`, `zero_i`, `codes`);
  pair-interleaved emit for the W4A16 decode path (permutation is a load-time
  transform, never per-invocation).
- **Prefill graph:** `rmsnorm → quantize_i8 → gemm_w4a8/gemm_i8`.
- **Decode graph:** `gemv_w4a16` (Q4-class) / `gemv_i8` (Q6/Q8-class).
- **Trellis/MoE:** reuse `quantize_i8` shape (rotate+quant already exists there).

## 7. Validation gates (all must pass before promotion)

1. **`ops_rdna2kit_exactness`:** bit-exact vs int64 CPU ref (i4/i8/w4a8 integer
   part), ragged shapes, determinism. W4A16 vs fp64-dequant ref, tol documented.
2. **`ops_rdna2kit_w4a8`:** PPL/KL vs W4A16 baseline on Llama-3.2-1B (the c8-W4A4
   PPL-651 failure is the regression this gate exists to catch).
3. **Matched `llama-bench` pp512/tg128,** same command/context as
   `GFX1031_VALIDATION_STATUS.md`; targets 7642.8 / 163.13 tok/s.
4. **ISA audit:** dot-instruction fraction in hot loop from `.s`/objdump.
5. **DRAM-resident (>96 MiB) decode bandwidth** on a healthy host (bloodplugs
   host collapsed to ~25 GB/s; cache-resident numbers don't count).

## 8. Open risks

- Splash register pressure (dual int32+fp32 accumulators) may force 8×4 tile.
- W4A8 quality unproven until gate 2.
- K-quants repack is a re-quantisation (<0.5 LSB new-scale error — measure PPL,
  don't assume).

## 9. Current ROCmInfer performance context

From `GFX1031_VALIDATION_STATUS.md` (user-reported, same-command):

| Route | pp512 (tok/s) | tg128 (tok/s) |
|---|---:|---:|
| Fast reference `06a0bf671` | 6,851.34 | 109.40 |
| ROCmInfer OFF route | **7,082.61** | **108.58** |
| Target (+20% / +50%) | 7,642.8 | 163.13 |

The prefill gap (7,082 vs 7,643) is 7.9%. The Q8 GEMM kernel is 94.22 ms of the
512-token prompt. W4A8 GEMM (widening 4-bit to int8 before sdot4) is the
proposed fix — it would 2–2.5× the effective GEMM throughput, closing the gap.
