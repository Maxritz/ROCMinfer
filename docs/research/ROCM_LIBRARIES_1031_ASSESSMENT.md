# rocm-libraries-1031 Assessment — What Can ROCmInfer Use?

**Date:** 2026-12-29
**Source:** [Maxritz/rocm-libraries-1031](https://github.com/Maxritz/rocm-libraries-1031)
(the ROCm libraries super-repo, a fork/clone of ROCm/TheRock consolidating all
ROCm math/ML libraries into one repo for unified build/CI)
**Target:** RX 6700 XT (gfx1031, RDNA2, Windows 11, WDDM)

---

## Executive finding

**Most of rocm-libraries-1031 is CDNA-optimized (MI300/MI250) and will not
provide tuned kernels for gfx1031 (RDNA2).** The super-repo contains
composablekernel, hipBLAS, hipBLASLt, hipCUB, hipFFT, hipRAND, hipSOLVER,
hipSPARSE, hipSparseLT, MIOpen, and mxDataGenerator. Of these, only **three**
are directly useful to ROCmInfer, and ROCmInfer **already links two of them
as optional dependencies**.

The fundamental constraint (from the RDNA2 kit findings): **gfx1031 has no
tensor cores (MFMA/WMMA)**. hipBLASLt has no RDNA2 logic trees. CK's GEMM
kernels are written for MFMA. On RDNA2, the only dot-product instructions are
VOP3P scalar dots: `v_dot4_i32_i8` (DP4A), `v_dot8_i32_i4`, `v_dot2_f32_f16`.
No library in this super-repo provides tuned kernels for those instructions.

**Bottom line: the performance gap is in custom RDNA2 VOP3P GEMM kernels
(W4A8/sdot4), not in linking vendor libraries.** The super-repo is useful for
hipCUB (reductions) and hipRAND (RNG), both already optional deps. Nothing
else provides a gfx1031-tuned path that beats ROCmInfer's existing kernels.

---

## Component-by-component assessment

### 1. composablekernel (CK) — ❌ Not useful for gfx1031

**What it is:** AMD's template-based GEMM/convolution kernel library. Provides
highly tuned GEMM kernels for CDNA architectures (MI300X, MI250) using MFMA
instructions.

**Why it doesn't help:** CK's GEMM implementations are built around WMMA/MFMA
tensor core instructions. RDNA2 (gfx1031) has no tensor cores — it uses VOP3P
scalar dot products (DP4A). CK has no RDNA2 logic tree:
- No `gfx1031` backend in CK's tuned kernel selection
- CK's int8 GEMM targets MFMA int8, not DP4A
- CK's GEMM shapes assume tensor-core tile sizes (128×128, 256×128)

**What we'd need instead:** Custom DP4A GEMM kernels — which ROCmInfer already
has (`matmul_q8_0_i8_mmq_kernel`, `matmul_dense_i8_kernel`). The gap is in
W4A8 (widening 4-bit to int8 before DP4A), not in CK.

**Verdict:** Do not link. Would add build complexity with zero gfx1031 benefit.

### 2. hipBLAS / hipBLASLt — ❌ Not useful for gfx1031

**What it is:** BLAS wrapper around rocBLAS/Tensile. hipBLASLt provides
heuristic-tuned GEMM with auto-selection of best kernel per (M,N,K,arch).

**Why it doesn't help:** From the RDNA2 kit findings: "hipBLASLt has no RDNA2
logic trees (no MFMA/WMMA on RDNA2)". The heuristic table for gfx1031 is empty.
hipBLASLt would fall back to a generic path that's slower than ROCmInfer's
custom DP4A kernels.

ROCmInfer already has `ROCMINFER_USE_ROCBLAS` and `ROCMINFER_USE_HIPBLASLT` as
OFF-by-default options (CMakeLists.txt). They were evaluated and left off.

**Verdict:** Already optional, already OFF. No change needed.

### 3. hipCUB — ✅ Useful (already optional dep)

**What it is:** Device-level parallel primitives (reduce, scan, sort) — the
HIP equivalent of CUDA's CUB. Header-only, works on any HIP target including
gfx1031.

**Where ROCmInfer could use it:**
- `argmax_rows_kernel` → `hipcub::DeviceReduce::ArgMax` for logits argmax
  (128K+ vocab). hipCUB's radix-based reductions are highly optimized for
  any architecture.
- `route_histogram_kernel` → `hipcub::DeviceHistogram`
- `moe_sort_token_routes_kernel` → `hipcub::DeviceRadixSort`

**Status:** `ROCMINFER_USE_HIPCUB` is already an option in CMakeLists.txt
(default OFF). Enabling it and replacing the custom reductions could give
10-20% improvement on the argmax/sorting steps.

**Verdict:** Enable and integrate into argmax + MoE sort. Low effort, real benefit.

### 4. hipRAND — ✅ Useful (already optional dep)

**What it is:** Random number generation (Philox, MTGP32, etc.). Works on any
HIP target.

**Where ROCmInfer could use it:** Stochastic sampling (temperature > 0).
Currently ROCmInfer's sampler is CPU-side; hipRAND would enable device-side
RNG for graph-captured decode.

**Status:** `ROCMINFER_USE_ROCRAND` is already an option (default OFF).

**Verdict:** Enable for device-side sampling. Low effort.

### 5. MIOpen — ❌ Not relevant

**What it is:** AMD's deep learning convolution kernel library (DNN primitives).

**Why it doesn't help:** ROCmInfer is an LLM inference engine — no convolutions.
MIOpen's GEMM is routed through CK/rocBLAS (same gfx1031 gap as above).

**Verdict:** Not relevant. Do not link.

### 6. hipSPARSE / hipSparseLT — ❌ Not relevant

**What it is:** Sparse matrix operations.

**Why it doesn't help:** LLM inference uses dense GEMM (weights are dense, even
if quantized). Sparse attention is handled by ROCmInfer's own SWA/paged kernels.

**Verdict:** Not relevant.

### 7. hipFFT — ❌ Not relevant

**What it is:** Fast Fourier Transform.

**Why it doesn't help:** No FFT operations in LLM inference. (The Hadamard
transform in HorizonKV's WHT KV quant is a radix-2 butterfly, not an FFT.)

**Verdict:** Not relevant.

### 8. hipSOLVER — ❌ Not relevant

**What it is:** Linear algebra solvers (LU, QR, SVD).

**Why it doesn't help:** No matrix factorization in the inference path. SAKI's
score-aware KV compression needs SVD, but that's an offline calibration step
(on CPU), not a GPU inference kernel.

**Verdict:** Not relevant for inference. Could be useful for future SAKI
calibration, but that's CPU-side.

### 9. mxDataGenerator — ❌ Not relevant

**What it is:** Test data generation for MX format validation.

**Verdict:** Not relevant.

---

## What the super-repo IS useful for (indirectly)

The super-repo's real value to ROCmInfer is **not its kernels** but its
**build system and CI patterns**:

1. **TheRock build system** — demonstrates how to build ROCm libraries on
   Windows for gfx1031. ROCmInfer already has this (`C:/Rocm10` toolchain,
   Q8 HSACO pattern), but TheRock's CMake patterns could inform the RDNA2
   kit's HSACO compilation pipeline.

2. **Component CI patterns** — the super-repo's multi-arch CI shows how to
   test on gfx1031 specifically. ROCmInfer's CTest suite could adopt similar
   arch-gated test selection.

3. **HSACO compilation recipe** — the super-repo builds device-only HSACO
   for specific arches. The RDNA2 kit proposal (from the user's findings)
   follows this exact pattern: `clang++ --offload-arch=gfx1031
   --cuda-device-only -O3` → `clang-offload-bundler --unbundle` →
   `llvm-strip --strip-debug`.

---

## Comparison: super-repo kernels vs ROCmInfer's custom kernels

| Operation | Super-repo (gfx1031) | ROCmInfer custom | Winner |
|---|---|---|---|
| Int8 GEMM (prefill) | CK: no gfx1031 path | `matmul_q8_0_i8_mmq_kernel` (DP4A, 5799 tok/s) | **ROCmInfer** |
| Int8 GEMM (decode) | CK: no gfx1031 path | `matmul_decode_kernel` (221 tok/s) | **ROCmInfer** |
| FP16 GEMM | hipBLASLt: no gfx1031 tree | `matmul_tile64x128_f16_kernel` (fdot2) | **ROCmInfer** |
| Argmax | hipCUB: works on gfx1031 | `argmax_rows_kernel` (custom) | **hipCUB** (potentially) |
| Radix sort | hipCUB: works on gfx1031 | `moe_sort_token_routes_kernel` (custom) | **hipCUB** (potentially) |
| RNG | hipRAND: works on gfx1031 | CPU-side sampler | **hipRAND** (for graph capture) |
| Attention | MIOpen: conv-only | `attention_gqa_*` family (custom) | **ROCmInfer** |
| Quantized attention | None | `attention_gqa_rot/kivi/nvfp4` | **ROCmInfer** |

---

## Recommendation

1. **Enable hipCUB** (`ROCMINFER_USE_HIPCUB=ON`) and replace `argmax_rows_kernel`
   with `hipcub::DeviceReduce::ArgMax`. This is the single highest-value change
   from the super-repo. Test with `--trace` to measure the improvement.

2. **Enable hipRAND** (`ROCMINFER_USE_ROCRAND=ON`) for device-side sampling,
   enabling graph-captured decode with stochastic sampling.

3. **Do NOT link CK, hipBLAS, hipBLASLt, MIOpen** — they have no gfx1031-tuned
   paths that beat ROCmInfer's custom DP4A kernels.

4. **The performance gap is in custom VOP3P kernels, not vendor libraries.**
   The W4A8 GEMM (widening 4-bit codes to int8 before sdot4) is the highest-
   impact change. No library in the super-repo provides this — it must be
   custom-written for RDNA2's DP4A instruction.

5. **Borrow the HSACO build pattern** from TheRock/super-repo for the RDNA2
   kit's kernel compilation pipeline (device-only, no LTO, single arch,
   strip-debug only).
