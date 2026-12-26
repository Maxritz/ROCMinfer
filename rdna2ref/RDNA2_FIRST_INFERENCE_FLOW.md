# ROCmInfer: native RDNA2-first inference flow

Status: converged design (2026-12-20), ready for G0 probe + implementation
Target: AMD Radeon RX 6700 XT (`gfx1031`, RDNA2 Navy Flounder), Windows 11 WDDM,
ROCm 10.x (10.3 line) / HIP 7.18.26491-24f2d5fc1e, AMD clang 24.0.0git
Host: Ryzen 5 5600X, 48 GB DDR4-3000
Upstream reference: `Neroued/ninfer` `master` `06013e643` (2026-12-16), cloned at
`C:\Users\rr\Desktop\RocmInfer\ninfer-latest`
Deliverable: **ROCmInfer** — a pure native ROCm/AMDGPU execution engine built in the fresh tree,
with no CUDA toolkit, CUDA headers/shadow headers, PTX translation, or WMMA/Volta emulation in its
build; dense direct-GGUF Qwen3.5-2B first, then disk-backed routed-expert MoE streaming.

Companion references:
[`CUDA_INFERENCE_FLOW.md`](CUDA_INFERENCE_FLOW.md) (fresh upstream CUDA flow),
[`RDNA2_FUNCTION_TABLE.md`](RDNA2_FUNCTION_TABLE.md) (fresh CUDA-to-RDNA2 function map),
[`BASALT_MOE_STREAMING_NOTES.md`](BASALT_MOE_STREAMING_NOTES.md),
[`LONG_CONTEXT_KV_NOTES.md`](LONG_CONTEXT_KV_NOTES.md) (Strata, MFlashKV and ROT4 KV).

## 0. Executive decision

1. **Pure ROCmInfer, not a CUDA-compat port.** The new target has its own HIP/ROCm Core
   (`src/core/rdna2` or equivalent), backend-neutral execution view, native wave32 kernels and
   target-private Ops routes. Host-side model/frontend/session/executor ownership boundaries from
   fresh NInfer are retained as architecture contracts, but the CUDA device/runtime/kernel layer is
   replaced rather than aliased. The existing `.ninfer`/CUDA targets stay source-intact for their
   platforms; the ROCm target compiles no CUDA sources and requires no CUDA Toolkit.
2. **Native RDNA2 program model.** 20 WGPs / 40 CUs (80 SIMD32), wave32, 12 GB GDDR6, 3 MB L2 +
   96 MB Infinity Cache, 64 KiB LDS/workgroup (128 KiB/WGP), 128 KiB VGPR file/SIMD32.
   Verified native instructions: `V_PERM_B32`, `V_DOT4`/`V_DOT8` (`sdot4`/`udot4`/`sdot8`/`udot8`),
   `V_DOT2_F32_F16`/`V_DOT2C_F32_F16`, `V_FMA_MIX_F32` (baseline mixed-FMA emission verified; OPSEL/NEG variants documented-only/probe), `V_PK_FMA_F16`/`V_PK_MAX_F16` (verified; other packed forms documented-only/probe), DPP, `ds_bpermute`/`ds_swizzle`,
   `v_mbcnt`, `raw_ptr_buffer_load_lds` (`buffer_load_dword ... lds`, 1/2/4 B/lane), `s_barrier`/
   `s_waitcnt`. No matrix cores, BF16 dot, mixed-sign `sudot*`, hardware FP8/FP4, TMA, PDL,
   clusters, cooperative launch, `DS_READ_TR`, unaligned 16 B block loads, or usable wave64.
3. **Direct GGUF as stored.** Dense Qwen3.5-2B (429,183,456 B file = 409.3 MiB; header 10,998,978 B;
   payload 418,184,448 B = 151 PTQ1_0 tensors 411,271,168 B + 169 F32 tensors 6,913,280 B) is
   parsed/validated and uploaded verbatim. Folded PTQ1_0 blocks stay in their 28 B/128-value stored
   layout with embedded FP16 scales; F32 norms/controls/conv are consumed in stored F32; no BF16/FP16
   matrix expansion and no `.ninfer` conversion prerequisite is allowed.
4. **Dense resident in RAM + VRAM; disk streaming only for MoE routed experts.** Dense tensors load
   once into host RAM and device VRAM and stay resident for the process lifetime. For a concrete MoE
   model, backbone/shared experts/router/norms/attention/GDN/embeddings/head/dense MLP/KV/state stay
   resident; only routed-expert stored blocks are tiered across a VRAM expert cache/bank, bounded
   pinned host staging/cache, the original GGUF file (aligned async reads), and a CPU expert share,
   adapting Basalt's methods natively over HIP/ROCm.
5. **Precision policy is explicit:** `LinearPolicy::A16Only` is the default for direct-GGUF folded
   PTQ1_0 projections; A8/q8 is explicit opt-in (`--linear-policy allow-a8` / TOML
   `linear_activation_policy` → `LinearPolicy::AllowA8`); `AllowA4` is rejected until an A4 route
   exists. Default attention/KV follows the upstream contract (BF16 K, `FP16_RNE(BF16 input)` V;
   BF16 Q/K/V boundaries) with FP32 FMA from exact BF16 widening as the baseline; range-safe
   power-of-two scaled FP16 `V_DOT2` is an optional qualified fast path. No cross-route bitwise
   equality claims.
6. **Every change ships with instrumentation and evidence:** always-compiled-in CLI `--trace` with
   full per-op/per-kernel grid/block/bytes/device-idle-host data, all eight traps, instrumentation
   floor, preserved baselines, independent FP64/CPU oracles, and before/after runs on identical
   workloads with correctness re-run.

## 1. Three-engine internal debate record and resolution

The external Poolside debate endpoint was unavailable (deployed model versions returned HTTP 400),
so three internal engines ran two debate rounds plus a final convergence review over the fresh tree,
RDNA2 ISA docs, MOAT references, Basalt and KV sources, writing independent answers then critiquing
and revising each other:

- **Engine A — RDNA2 ISA / microarchitect.** Verified/documented ISA inventory, per-lane
  microkernel shapes, register/LDS budgets, PTQ1_0 `Walk` decode, register-only FWHT512, attention
  and GDN layouts, origin of the 16-lane coalescing variant. Corrected in round 2: A16 default,
  one-lane-one-block ownership, BF16/default KV contract, stored F32 conventions, dense vs disk
  policy, toolchain/MOAT facts.
- **Engine B — model/runtime/dataflow architect.** Direct-GGUF provider integration, folded
  producer-fusion map, tied embedding/head strategy, `StepArgs` graph replay and async token ring,
  actual tokenizer/template binding, and adoption of the Basalt-adapted MoE flow. Corrected in round
  2: A16 default, stored F32 conventions, actual file bytes, q8 scale consistency and dense host
  residency.
- **Engine C — verification / Windows ROCm / measurement skeptic.** Independent FP64 oracles,
  fail-closed GGUF/metadata/tokenizer validation, A16-default/opt-in policy, always-on trace/traps/
  floor/baseline, Windows/ROCm/WDDM probes, exact file/byte accounting and no-cross-route-bitwise
  discipline. Corrected in round 2: A16 concrete route, actual byte table, current toolchain,
  block-per-lane ownership (fixing slice-split decode), FP32 q8 scale (range-safe), upstream KV
  contract, graph timing honesty, MoE tier verification and fault injection.

Resolved disagreements (final authority for this flow):

| Disagreement | Final resolution |
|---|---|
| Default A16 vs q8/A8 folded projections | **A16Only default**; A8 explicit opt-in via `LinearPolicy::AllowA8`. A16-exact FP32-FMA folded route always exists; A16-fast (power-of-two scaled FP16 + ternary LUT + `V_DOT2_F32_F16`, exact FP32 fallback) is probe-gated and used only if it passes the A16 extreme-range oracle and beats A16-exact. A8 uses FP32 scale + exact int32 sum correction (`{f32 scale, i32 sum}` per 32-slice) so BF16-range activations cannot overflow a FP16 scale; report accuracy/perf separately. |
| PTQ1 block ownership / GEMM tile | **One lane owns a whole 128-value PTQ1_0 block** (A/C owners; block bytes are staged 5-trit chunks, so 32-slice lane splitting without shared staging duplicates/amplifies loads). No weight LDS staging for PTQ1 decode. GEMV lanes-per-row 8 or 16 (K=2048: 2 blocks/lane at 8 lanes, 1 at 16; K=6144: 6 blocks/lane at 8 lanes, 3 at 16) and GEMM N=8/16 column tiles are tuning variants behind selectors; same Walk/decode core, fixed reductions, no split-K/atomics. |
| Stored GGUF norm/control conventions | Stored F32 zero-centred norm gains are **already `1+w`**; apply directly with `unit_offset=false` (never add 1 again). `ssm_norm`, `attn_q_norm`, `attn_k_norm` are direct F32 gains. `ssm_a` is stored `-exp(A_log)` and used directly as `g = ssm_a * softplus(a + dt_bias)` (no log/exp roundtrip). `ssm_conv1d.weight` consumed natively as stored F32 `[C,4]`; no transpose/BF16 cast. `attn_q` consumed in stored head-interleaved q/gate order via descriptors; gate/up remain separate descriptors; no weight-byte moves. |
| Attention / KV default precision | Follow the upstream contract: BF16 Q/K/V boundaries, BF16 K cache + `FP16_RNE(BF16 input)` V cache; Q/K widen BF16->FP32 exactly and cached V widens FP16->FP32 exactly, with FP32 FMA/softmax/accumulation; deterministic fixed-order split-KV merge. Optional range-safe scaled FP16 `V_DOT2` attention route is separately probed/qualified. FP16 K cache or rotated 4-bit KV (ROT4) are explicit profiles, never silent switches. |
| Dense vs disk storage | Dense tensors **resident host RAM + VRAM**; disk streaming **only** routed MoE experts, adapted from Basalt methods on native HIP/ROCm. No dense offload; no generic uncompiled MoE machinery without a named target model for implementation, but the tier design is part of the flow now. |
| Toolchain/Windows facts | Current tuple HIP 7.18.26491-24f2d5fc1e / clang 24.0.0git (ROCm 10.3/HIP 7.18; `C:\Rocm10` is a path, gate on feature/HIP_VERSION); Windows CMake/HIP one clang driver (GNU-style clang++ CMake 3.29+ including 4.3+; all-clang-cl requires CMake 4.3+); MOAT traps are G0 probes. |
| Graph replay control | Stable device `StepArgs` block + graph topology; host uploads only at request/prompt/context boundaries and decode-round batch-membership/row-slot rebinding/bucket crossings (counted as boundary transfers); fixed-composition steady-state decode writes tokens/positions/next-token on device and has zero H2D, zero device sync, zero allocations, and exactly one bounded async output-ring write/copy per step (the sole permitted steady-state transfer, traced); no persistent/cooperative megakernel. |
| MFlashKV | Not adopted directly: Windows/RDNA2 unsupported (Linux ROCm XIO/RoCEv2 + RDMA NIC + DMA-BUF + Linux kernel module owning dedicated NVMe; sparse-attention two-layer lookahead model co-design). Only later optional native Windows KV-tier ideas (page-aligned blocks, global LRU, prefill warming) after disk-MoE is proven. |
| ROT4 KV | Add existing upstream rotated 4-bit `nvfp4` (E2M1 + UE4M3 per 16, D256 H) as an explicit opt-in KV profile with a strict coherence contract and quality gates, after G4 dense-2B baseline and without delaying G4/G7; upstream default BF16/FP16-contract profile remains unchanged. |

Remaining open probes/decisions (owner, exit):

1. **A16-fast vs A16-exact performance** (A/C): LUT bank conflicts/`V_DOT2` rounding/range tests; choose
   fastest route that passes A16 oracle including extreme exponents/subnormals; FP32-FMA fallback remains.
2. **A8 quality/perf** (B/C): FP32-scale q8 criterion, logits/perplexity/greedy agreement vs A16 and FP64;
   user/opt-in policy default stays A16Only.
3. **GGUF metadata completeness and tokenizer/RoPE mapping** (B/C): dump all header keys; verify
   `pre=qwen35` BPE mapping, 7,756 B template render parity, `rope.dim=64, sections [11,11,10,0]` vs
   upstream MRoPE mapping; missing required fields only from explicit sidecar, never checkpoint-keyed defaults.
4. **Windows CMake/HIP + runtime DLL staging** (build/C): clean configure/build/run, one-clang-driver rule,
   full ROCm runtime vs cut-down HIP SDK, DLL import/load provenance, pinned/large-page/file I/O caps.
5. **HIP graph/StepArgs gaps and trace timing** (C/B): node-gap distribution, boundary upload vs device
   write, `wall_clock64` calibration vs labeled eager-replay timing; zero per-token H2D/sync/alloc with only the bounded async output-ring transfer allowed.
6. **Attention internal FP16 dot2 route** (A/C): range-safe scaling/fallback tests; default stays BF16/FP32.
7. **ROT4 quality/perf and layout** (A/B/C): implement upstream rotated 4-bit codec (`nvfp4` E2M1+E4M3/16
   after D256 Hadamard) natively first; evaluate optional symmetric INT4 profile only if justified; verify
   coherence tests and KLD/perplexity/long-context recall before exposing opt-in `--kv rot4`.
8. **Named MoE target model and block formats** (product/B/A/C) before G7 code; then Basalt-tier probes
   and placement-rounding policy.
9. **CUDA target no-regression compile**: unavailable on this Windows box (no nvcc/Linux host); keep
   target gated/additive and report the evidence gap honestly or run in available CI.

## 2. Hard facts and native instruction substrate

### 2.1 Device / toolchain facts

| Fact | Value / consequence |
|---|---|
| GPU | RX 6700 XT `gfx1031`, unofficial on Windows ROCm; `HSA_OVERRIDE_GFX_VERSION=10.3.1`; 40 CUs = 20 WGPs = 80 SIMD32; warpSize 32 |
| Memory/cache | 11.98 GB reported VRAM; 192-bit GDDR6 @ 1000 MHz (≈384 GB/s theoretical); reported 3 MB L2 + 96 MB Infinity Cache; layer working set 11–13 MB fits IC but whole 418 MB weights do not |
| LDS / VGPR | 64 KiB LDS/workgroup, 128 KiB/WGP (64 banks × 4 B); 256 VGPR/thread max, 16-DWORD allocation granularity; 2048 threads/WGP; 106 user SGPRs/wave |
| Capability flags | `cooperativeLaunch=0`, `hasDynamicParallelism=0`, `isLargeBar=0`, `canMapHostMemory=1`, `hostNativeAtomicSupported=1`, `hasThreadFenceSystem=1`, `hasDoubles=1`; no grid sync, no kernel-side child launches, no large-BAR assumptions |
| Host | Ryzen 5 5600X (AVX2), 48 GB DDR4-3000, Windows 11 WDDM; 48 GB RAM supports dense host copy + bounded MoE staging/cache |
| Toolchain | HIP 7.18.26491-24f2d5fc1e, AMD clang 24.0.0git, ROCm 10.3 line; directory `C:\Rocm10` is not a version; run from `C:\Rocm10\bin` or explicitly stage runtime DLLs; ROCm CMake/HIP on Windows needs one clang driver across C/C++/HIP (Release build before `project()`, explicit `CMAKE_HIP_ARCHITECTURES=gfx1031`) |

### 2.2 Verified vs documented-only vs rejected

**Verified by probes/emitted ISA on this toolchain (must be re-run inside G0 probe suite before
release evidence):** `v_perm_b32`; `v_dot4c_i32_i8` (`sdot4`), `v_dot4_u32_u8` (`udot4`),
`v_dot8_i32_i4` (`sdot8`), `v_dot8_u32_u4` (`udot8`); `v_dot2c_f32_f16`/`V_DOT2_F32_F16`-class
(`fdot2`, `fdot2_f16_f16`); `v_fma_mix_f32` from mixed FP16/FP32 FMA pattern; `v_pk_fma_f16`
(`__hfma2`); `v_pk_max_f16` (elementwise max on half2); `v_mov_b32_dpp`; `ds_bpermute_b32`;
`ds_swizzle_b32`; `v_mbcnt_lo_u32_b32`; `ds_read_b32`/`ds_write_b32`; `s_waitcnt`;
`buffer_load_dword ... lds` via `__builtin_amdgcn_raw_ptr_buffer_load_lds` (1/2/4 B/lane, not 16 B);
`v_permlane16/x16` accepted (arg order to confirm); wave-reduce add builtin; BF16/FP16 conversions.

**Documented-only, probe before hot default:** `V_DOT2_I32_I16/U32_U16`, non-C `V_DOT4` encoding,
`DS_PERMUTE_B32`/raw `DS_BPERMUTE_B32` variants, cache-policy modifier syntax/semantics on
global/MUBUF loads (GLC/DLC/SLC), scalar prefetch, `S_MEMREALTIME`, V_FMA_MIX OPSEL/NEG variants,
FP16 denormal/subnormal modes, `wall_clock64` rate and clock calibration.

**Absent/rejected:** WMMA/MFMA/HMMA, BF16 dot (`fdot2_bf16` rejected; `V_FMA_MIX` 16-bit sources are
FP16, not raw BF16), `sudot4/sudot8` rejected, FP8/FP4 hardware, TMA/tensor maps, mbarrier/cluster
fences, PDL, clusters, cooperative grid launch, `DS_READ_TR` transposed LDS reads (does not exist in
RDNA2 ISA), 16 B/lane buffer-load-to-LDS, wave64 choices, `clock64`-based cycle waits.

## 3. Direct GGUF loading and folding semantics

### 3.1 Verified Bonsai 2B facts and loading rules

- File: **429,183,456 B** (409.3 MiB / 429.18 MB); metadata/header 10,998,978 B; `data_offset`
  10,999,008 B; payload **418,184,448 B** ending exactly at EOF.
- 320 tensors: **151 PTQ1_0 = 411,271,168 B; 169 F32 = 6,913,280 B; no BF16/F16 tensors.**
  `token_embd.weight` = 111,247,360 B = 248,320 rows × 448 B (16 × 28 B); tied head, no
  `output.weight`. 18 GDN layers 13,222,528 B each; 6 full-attention layers
  (indices 3,7,11,15,19,23) 11,487,232 B each.
- Geometry: 24 layers, H=2048, I=6144, V=248,320, 8 Q / 2 KV heads, D=256 (GQA group 4), GDN
  16 key/16 value heads × 128, conv taps 4, inner width 2048, full_attention_interval=4, rope
  dimension_count 64 with sections `[11,11,10,0]`.
- Header: `general.architecture=qwen35`, `prism.hadamard.version=2`, block_size=512,
  normalized-sylvester-walsh-hadamard, axis input-last-dimension, explicit signs, sign_widths
  `[2048,6144]`, 8192 ±1 sign values, 150 rotated tensors, inverse list `["token_embd.weight"]`,
  `tied_output=true`; tokenizer `gpt2`/`pre=qwen35`, 248,320 tokens/types, 247,587 merges,
  7,756 B embedded chat_template; RMS eps 1e-6, rope freq base 1e7.
- Loader ownership: `artifact/gguf` owns framing/KV/tensor directory/extent validation and generic
  block views; `models/qwen3_5/load/gguf` owns `qwen35` metadata→`TextConfig` binding, exact
  tensor-set/row descriptors, folded rotation Use descriptors, tied embedding/head sharing;
  frontend builds native tokenizer/chat-template resources from embedded KV (optional explicit
  sidecar only when a field/resource is missing; reject conflict; never checkpoint-keyed defaults).
- Validation fails closed: magic/version, bounds/overflow/alignment, unique names, exact shapes/
  types, whole blocks, exact Hadamard set/inverse list, absent `output.weight`, strictly negative
  finite `ssm_a`, `pre=qwen35` mapping recognized, template/markers consistent, no truncated/
  overlapping extents. Trusted model values are not whole-file swept for finiteness; optional
  debug verification only.
- **Dense storage:** read tensor payload once into a host RAM arena kept for process lifetime;
  upload verbatim once to a device VRAM arena (keep original tensor byte offsets/strides; blocks
  are only 4 B aligned → seven 32-bit loads per 28 B block; never assume 8/16 B block alignment).
  Report file bytes/payload bytes/device bytes in startup and trace; device allocation must be
  ~418.2 MB + declared state/KV/workspace, never 3.5 GiB. For MoE models later, only routed-expert
  extents remain file-backed; everything dense stays resident.

### 3.2 PTQ1_0 codec and folded Hadamard math

- PTQ1_0 block = 28 B: `qs[24]` (five base-3 trits per byte, values 0..119),
  `qh[2]` (four trits per byte, values 120..127), binary16 little-endian `d` at bytes 26..27.
  Value = `(digit − 1) * d`; digit t of byte q = `floor(3^(t+1) q / 256) mod 3`; exact index
  mapping: `j=16t+i` for t=0..4,i=0..15 from `qs[i]`; `j=80+8t+i` for t=0..4,i=0..7 from
  `qs[16+i]`; `j=120+2t+h` for t=0..3,h=0..1 from `qh[h]`.
- Let `F_512` be the unnormalized 9-stage add/sub Sylvester transform and `H_512 = F_512 / sqrt(512)` (orthonormal). Stored folded row: `z = w D H_512`; logical row `w = (z H_512) D`.
- **Canonical normalization convention (one factor, applied once):** forward producers emit the normalized rotated activation `R(x) = (x D) H_512`, i.e. signs D first, then 9-stage Sylvester transform, with the single `1/sqrt(512)` factor applied inside the producer/FWHT512 (or folded once into the producer's quantization scale when it quantizes immediately). The consuming folded linear/head NEVER multiplies by `1/sqrt(512)` again: A16-exact postscale is `d_f32` only; A16-fast prep scales by `2^p` and postscale is `d_f32 * 2^-p`; A8 postscale is `scale_f32 * d_f32` where the producer scale already includes normalization. Using unnormalized `F_512` output in the workspace is forbidden unless the linear postscale is explicitly `d_f32 / sqrt(512)`; choose the normalized-producer convention everywhere.
- Forward projection: `y = R(x) * z^T`. Embedding gather inverse: decode four 128-blocks with their own FP16 `d` to FP32, run `F_512` blockwise, then multiply by `D/sqrt(512)` (equivalently compute normalized `H_512` then multiply by `D` only - no second factor), round once to BF16 - **H then D**; never factor one per-128 block scale outside the 512 FWHT.
- Tied head: final norm -> forward normalized `R(h)` (D then H) and dot stored `token_embd` rows; no weight materialization.
- Oracle test: a lone basis vector must scale by exactly `1/sqrt(512)` (never `1` or `1/512`); test both missing and double normalization fail.
- Stored conventions: F32 zero-centred norms already store `1+w` → use directly with
  `unit_offset=false`; `ssm_norm`/qk norm direct F32 gains; `ssm_a` used directly negative;
  `ssm_alpha/beta` F32 controls on primal hidden in FP32 FMA; conv used as stored F32 `[C,4]`;
  `attn_q` stored head-interleaved q/gate rows read by descriptor; separate gate/up descriptors.
- Exact oracle gates: PTQ1_0 decode bit-exact over all byte/trit/scale cases; folded inverse
  transform compared bit-exact (matching converter FP32 stage order then BF16 RNE) against the
  converted BF16 artifact rows as orientation reference; FP64 identity `dot((xD)H,z)=dot(x,(zH)D)`;
  non-constant signs with swapped-order negative test; tied-head identity; fusion equivalence
  (fused vs standalone producers both pass full-formula oracle).

## 4. Precision policy and folded linear routes

### 4.1 Policy

- Direct-GGUF folded PTQ1_0 Uses default to `LinearPolicy::A16Only`. `--linear-policy allow-a8`
  or TOML `linear_activation_policy` selects `AllowA8`; startup report/trace record policy, source,
  and every route; `AllowA4` rejected until an A4 route exists. Public activations/outputs stay
  BF16 (or private FP32 where op contract permits); no silent activation quantization.
- **A16-exact baseline (always available, initial default):** producer widens BF16 input to FP32 exactly, applies sign XOR, runs 9-stage `F_512`, and emits normalized `R(x) = (x D) H_512` (`1/sqrt(512)` applied once inside producer/FWHT512); linear postscale is `d_f32` only. Linear route: one lane owns whole 128-value PTQ1 blocks; decode with `Walk` (`v_mul_lo_u32`, `v_and_b32`, `v_perm_b32`); convert 4 trit digits via an 81-entry x 16 B FP32 `{-1,0,+1}` LDS LUT (index `((trit_word * 0x0103091B) >> 24)`, 1,296 B; probe vs convert/subtract) and accumulate with 128 `V_FMA_F32` per column/block in fixed block/slice order; multiply block contribution by `d_f32`. Fixed reduction matching the compile-time lanes-per-row variant: 8-lane row group = 3 `ds_bpermute` steps xor 1,2,4; 16-lane = 4 steps xor 1,2,4,8; K=2048 -> 2 blocks/lane at 8 lanes, 1 at 16; K=6144 -> 6 blocks/lane at 8 lanes, 3 at 16. No split-K/atomics for PTQ projections; BF16 epilogue/fusion (`linear_add`, paired gate/up SwiGLU, conv+SiLU+history). Decode-once-reuse-across-T for T>1; no weight LDS staging; seven dword loads/block; T=1 target HBM-bound (estimate ~440-460 warp instructions per 32 lane-blocks vs ~527-580 memory-cycle budget at 300-330 GB/s; probe). Prefill compute-issue-bound; report measured TFLOP/s, not peak.
- **A16-fast candidate (probe-gated, per-T-regime selector):** producer emits normalized `R(x)` (choose and record private rounding boundary: BF16 RNE of rotated FP32 or direct FP32->scaled FP16), then per-32-slice multiplies by a power-of-two scale `2^p` in prep so scaled max is in FP16 normal range and records per-slice metadata `(exponent p, fallback flag)`; exact +/-1/0 FP16 weights are formed via an 81-entry x 8 B half4 LDS LUT (`idx=(trit_word*0x0103091B)>>24`, 648 B; verify no collision with weight `d`); 16 `V_DOT2_F32_F16` per 32-slice/column accumulate FP32; postscale is `d_f32 * 2^-p` (recover with `2^-p`). Flagged slices (too-wide exponent span/subnormal/extreme/non-finite) use exact FP32 fallback. Adopt only if it passes A16 extreme-range oracle and beats A16-exact for the measured T regime (selector may choose A16-exact at T=1 and A16-fast at prefill); otherwise optional.
- **A8 fast route (opt-in via `AllowA8`):** producer emits normalized `R(x)` and quantizes each 32-slice to symmetric signed int8 with **FP32 scale and int32 exact sum** (`{f32 scale, i32 sum}` = 8 B/slice; 4 slices = 32 B per 128-block => 512 B metadata/token at K=2048 and 1,536 B at K=6144; codes quantized consistently against stored scale; zero slice -> zero codes/scale/sum; clamp [-127,127]). Normalization is already included: `scale_f32 = amax(normalized_rotated)/127` (equivalently unnormalized `amax/(127*sqrt(512))`); linear postscale is `scale_f32 * d_f32` only. Dot: decoded trit bytes 0..2 via `V_DOT4_I32_I8` (`v_dot4c_i32_i8`) on two accumulator chains; `net = acc - sum_i32`; `contrib = float(net) * scale_f32 * d_f32`; FP32 accumulation, fixed order. Plane layout is a private producer/consumer layout (test both natural and plane layouts by measurement). Criterion is A8 policy criterion against independent FP64 oracle; report A16 vs A8 logits/perplexity/tokens and performance separately.
- **Attention/KV default:** BF16 Q/K/V boundaries; Q/K widen BF16->FP32 exactly; cached V is `FP16_RNE(BF16 input)` and widens FP16->FP32 exactly; compute uses FP32 FMA/softmax for QK/PV; split-KV merge fixed order; BF16 output. Optional range-safe scaled-FP16 `V_DOT2` route or explicit FP16/ROT4 KV profile only after separate qualification; no silent conversion or FP16 default switch.
- **No bit-exact cross-route claims:** each route tested against independent FP64/FP32 oracle using
  the criterion selected by public policy/representation; A16 vs A8 vs converted BF16 artifact
  differences reported as measured distributions, never forced equal.

## 5. RDNA2-first dense Qwen3.5-2B flow

```mermaid
flowchart TD
    G["GGUF file on disk<br/>429,183,456 B / payload 418,184,448 B"] --> V["Parse + validate header/KV/tensor table<br/>qwen35 geometry, prism.hadamard.*, tokenizer/template"]
    V --> H["Host RAM dense arena (resident once)<br/>151 PTQ1_0 + 169 F32 verbatim"]
    H --> D["VRAM dense arena (resident once)<br/>stored offsets/strides preserved"]
    V --> F["Native GGUF tokenizer + chat template<br/>248,320 tokens / 247,587 merges / 7,756 B template"]
    F --> P["Engine PreparePrompt / ids / positions / cache rows"]

    P --> E["folded_embedding<br/>decode row -> FP32 -> F512 (unnorm) -> x D/sqrt512 -> BF16 h"]
    E --> L["For layers 0..23<br/>18 GDN, 6 full attention"]
    L --> N["RMSNorm from stored F32 gain (1+w)<br/>producer rotate + pack (A16 FP32 / A8 q8)"]
    N --> MIX{"layer type"}
    MIX -->|GDN| GDN1["GDN controls (primal F32 FMA): a,b -> g,beta<br/>qkv+z folded projections (A16/A8)<br/>conv+SiLU fused epilogue / prefill conv<br/>causal conv state update"]
    GDN1 --> GDN2["Gated DeltaNet recurrence<br/>FP32 state [16,128,128] per layer (18 MiB)<br/>norm_qk, alpha, beta, deterministic reduction"]
    GDN2 --> GDN3["Silu-gated RMSNorm (F32 ssm_norm) + rotate/pack<br/>ssm_out folded linear_add -> residual"]
    MIX -->|Full attention| A1["Q/K/V/Gate folded projections in stored order<br/>q/gate interleaved descriptors, K/V 2 heads"]
    A1 --> A2["FP32 Q/K norm (F32 gains) + partial RoPE dim64<br/>BF16 Q/K/V boundary; append BF16 K + FP16_RNE V"]
    A2 --> A3["Native causal GQA attention 8 Q / 2 KV, D=256<br/>decode split-KV / prefill flash tile <=64 KiB LDS<br/>default FP32 FMA; optional range-safe dot2"]
    A3 --> A4["Sigmoid gate × attention -> rotate/pack<br/>attn_output folded linear_add -> residual"]
    A4 --> POST
    GDN3 --> POST["Post-attention RMSNorm (stored F32 gain)<br/>MLP gate/up folded projections (separate descriptors)<br/>SwiGLU -> rotate/pack -> down folded linear_add"]
    POST --> L
    L -->|done| FN["Final RMSNorm (stored F32 gain) + rotate/pack"]
    FN --> HEAD["Tied head folded projection against token_embd rows<br/>logits for consumed positions; native sampling/argmax"]
    HEAD --> OUT["Next token id written device-side into decode input<br/>async output ring -> Engine/Session commit"]
```

### 5.1 Kernel/dataflow decisions

- **PTQ projections:** decode/small-T GEMV and prefill GEMM with one lane owning whole 128-value
  blocks; 8 or 16 lanes/row and N=8/16 column tile selected/tuned by probe; fixed reduction order;
  no weight LDS staging; persistent/capped grids for giant rows/head (grid × block per axis
  < 2^32); fused epilogues (`linear_add`, paired gate/up SwiGLU without merging stored weights,
  conv+SiLU+history for decode qkv) preserve documented observable boundaries. Workspace capacity
  queries cover all routes; no hidden allocations.
- **Warp FWHT512:** one warp per 512-block, 16 FP32 values/lane in registers, no LDS allocation;
  sign XOR then 4 in-lane stages + 5 cross-lane `ds_bpermute` + sign-butterfly stages; exact
  normalization placement per route; fused producers `norm_rotate_pack`, `swiglu_rotate_pack_6144`,
  `gdn_gate_norm_rotate_pack`, `final_norm_rotate_pack`, attention merge+gate+rotate. Producer
  fusions are policy-templated (A16 FP32 vs A8 q8); trace proves zero extra rotation launches vs
  claimed fusion.
- **GDN:** FP32 state 18 layers × 16 × 128 × 128 = 18 MiB/request; state resident in VGPRs across
  token/sequence loop; compare 512-thread/4-lanes-per-row (~50–60 VGPR) vs 128-thread/one-row-per-lane
  (~160–180 VGPR) using actual `.vgpr_count`/spills/occupancy (no invented cross-wave Sk/Sq
  reductions; only within-vector q/k norms and gated-norm sums need cross-lane reductions).
  Decode conv+SiLU+history fused in qkv epilogue; prefill separate ragged conv on stored `[C,4]`
  F32 weights; control projections on primal normed hidden in FP32 FMA; gated norm direct F32 gain;
  state prefill-chunk vs token-step equivalence test. Occupancy split/row-split variants tuned by
  trace if 16 blocks/20 WGPs underfills.
- **Attention:** D=256, Hq=8, Hkv=2 (group 4); decode split-KV over 32/64-key blocks with
  deterministic fixed-order merge fused with gate+rotate/pack; prefill flash tile Bq=16 × Bkv=32,
  4–8 waves, LDS budget ≤64 KiB (Q 8 KiB + K/V 16+16 KiB + scores 2 KiB; explicit static+dynamic
  check and 64-bank swizzle; no `DS_READ_TR`); GQA shares K/V once across 4 query heads; causal/
  ragged masks from device metadata; paged KV layout respects upstream profiles; optional ROT4
  storage template (see §6.3) built in from the start without default switch.
- **Graph/StepArgs:** capture unconditional decode graphs per `(W,B,ContextBucket,route policy)` with stable addresses; no conditional graph nodes; eager path retained for correctness/trace. `StepArgs` device block holds ids/positions/valid columns/table rows/state offsets/masks/sampling params/bucket descriptors. Host updates `StepArgs` only at request/prompt/context boundaries and decode-round batch-membership/row-slot rebinding or context-bucket crossings (boundary transfers counted separately); for fixed-composition steady-state decode sampling writes next token/positions device-side into the graph input and there is **zero per-token H2D, zero device sync, zero allocations, and exactly one bounded async output-ring write/copy per step** (device write to mapped pinned ring with fence probe, or async `hipMemcpyAsync` D2H polled by `hipEventQuery`); that output-ring transfer is the sole permitted steady-state transfer, explicitly classified by the transfer trap, and any other H2D/D2H in the decode loop fails. Probe node gaps, `hipGraphExecKernelNodeSetParams` boundary route, graph retained-memory accounting from device snapshots; no allocations inside capture. Fusions reduce nodes only where producer owns full data and contracts permit; no software global-barrier/persistent megakernel.
- **WDDM:** event waits poll `hipEventQuery` with backoff (no blocking sync in decode), mapped host
  memory only with system-scope fences, no busy-spin unfenced flags, no library handle creation
  inside capture, one-time dense upload via bounded pinned staging, explicit initialization of all
  fresh allocations before first read-modify-write, CLI trace not env-gated.

## 6. Disk-backed MoE tier, ROT4 KV and long-context notes

### 6.1 Storage hierarchy (Basalt-adapted, native HIP/ROCm)

Dense/backbone tensors are loaded once into host RAM and device VRAM and never streamed. For a
named MoE GGUF model, expert extents derive directly from its GGUF tensor metadata (per
`(layer, expert, role)` block type/shape/byte range; no conversion or hidden repack; variable-size
safe). Routed-expert tiers:

| Tier | Content / behavior |
|---|---|
| VRAM expert bank/cache | Per-layer quota slots (whole expert or row-group tiles), exact per-expert size/alignment; admission hysteresis, decayed-usage victim policy, claim caps, hotness profile seed; small non-evicting fetch scratch for cold one-use misses; side-stream promotion of repeat misses at safe bus-idle gaps |
| Pinned host RAM | Bounded multi-buffered staging ring + optional bounded pinned expert RAM cache (top-up by hotness rank); probe HIP/WDDM pinned caps, sliced registration fallback, working-set lock, large-page availability, per-page tracking and VRAM page-table cost; report actual backing |
| Disk (GGUF file) | Only routed-expert extents. Windows aligned async reads: `FILE_FLAG_OVERLAPPED \| FILE_FLAG_RANDOM_ACCESS` + I/O completion port, 4 KiB-aligned offsets/lengths with small staging for misaligned ends; cached-vs-unbuffered NTFS measured and chosen per tier; Linux pread/async equivalent later |
| CPU expert pool | AVX2 workers on 5600X decode stored blocks from pinned buffers; compute a share of misses while GPU runs resident experts; per-miss CPU-vs-GPU choice from measured disk/H2D/CPU/GPU cost and row count; publish completion with release fence/ordered mailbox before combine; fixed-order combine independent of worker completion; placement-dependent rounding quantified vs FP64 oracle |

Flow rules: all-resident layers may remain in the captured decode graph with zero host routing readback. When a layer routes to expert misses, do not pause a captured HIP graph for host I/O: break the graph at the layer (or run a host-scheduled eager MoE segment) after routing IDs are safely visible to host via a non-blocking async ring/event. Host issues disk->pinned->VRAM staging copies on the copy stream, records per-slot HIP events, and launches GPU expert compute/weighted-sum combine only after copy-event/stream ordering; the GPU never waits on unmapped host flags. Group all prompt/decode rows by expert so one disk read + H2D serves them; prefill uses bounded pinned staging ring with lookahead IO worker threads and overlaps disk/H2D with RDNA2 expert kernels; short tails avoid evicting warm cache; LRU/usage counters and profile save/load are deterministic given routing history; only routed experts appear in runtime disk reads (trace asserts storage policy). G7 requires a named concrete MoE GGUF target and native expert block routes; no generic expert machinery before that. P3 zero-steady-state-transfer gate applies to dense 2B/all-resident layers only; MoE miss request-ring/H2D async traffic is expected and counted in G7 trace.

### 6.2 Strata / Basalt operational takeaways

Strata's 1M-context RTX 5090 report (Basalt's upstream; CUDA evidence only, methods transferable):
prefill chunk size trades fresh prefill against decode/cache refill (larger chunks borrow expert
cache slots then refill; expose configurable chunk and borrow/refill budget; benchmark jointly);
native NVMe SAVE/RESTORE of long sessions works but 1M INT8 KV needed ~13.4 GiB pinned host RAM and
restore temporarily doubled memory; an external supervisor write-overlap experiment (not a shipped
engine feature; aligned 16 MiB direct-I/O blocks + fsync + atomic publish) reduced combined
worker+durable-checkpoint time 15.2% but still required a transient full RAM capture;
learned expert profile persistence (~197 KB) improved one uncontrolled trial (must be measured
properly); raw records/provenance/failure reporting adopted for ROCmInfer baselines. Also confirms
Basalt-style tier concepts (pinned host experts, PIN pool, staging, profiles) and motivates
avoiding full-host snapshots for our KV/state checkpoints.

### 6.3 Optional ROT4 rotated 4-bit KV profile (quality-gated, "where possible")

Fresh upstream already implements rotated 4-bit `nvfp4` KV (E2M1 codes + E4M3 scale per 16 after
fixed normalized D256 Hadamard; also `k8v4` rotated FP8 K + NVFP4 V) with rotation-aware oracle and
merge inversion. ROT4 plan:

- Implement the existing rotated 4-bit codec natively on RDNA2 first; only add a separate symmetric
  INT4 group32/64 profile if a model contract change is explicitly justified/measured. Never alias
  byte-different formats.
- Coherence contract: K rotated after norm/RoPE then quantized once; Q rotated with same H256;
  V rotated, PV accumulated rotated, inverse H256 applied exactly once after full/split merge;
  all writers/readers (prompt/ragged, decode masked/unmasked, replay/graph, context/prefix copy,
  cached/context attention) use matching paths; split partials merged in rotated domain; graph/
  workspace profiles keyed by storage profile; raw cache copies preserve format; snapshot/restore
  rejects mismatched rotated/unrotated format IDs; scale/codec zero/rounding rules match oracle.
- RDNA2 kernels: wave32 H256 rotation (in-register + DPP/ds_bpermute), nibble pack/unpack via `V_PERM_B32`, coalesced packed K/V cell loads. Stored E2M1 x UE4M3 K/V dequant values are FP16-exact, but Q is BF16-range: default ROT4 attention arithmetic widens Q exactly to FP32 and uses FP32 FMA with FP32 softmax/accumulation (or a separately qualified range-safe power-of-two-scaled FP16 Q path with explicit fallback). FP16 `V_DOT2`, optional integer-Q `V_DOT4/V_DOT8`, and FP32 FMA are explicit arithmetic policies independent of the ROT4 storage codec; never use unchecked BF16->FP16 Q. Fused decode epilogue order: merge split partials in rotated V domain -> normalize O -> apply inverse H256 exactly once -> multiply by sigmoid(gate) in primal space -> apply hidden-width D then normalized FWHT512 and pack for attn_output; gate is never multiplied in rotated V space, and hidden-width rotation is separate from H256 inverse. <=64 KiB LDS.
- Memory benefit for 2B (6 full-attention layers, 2 KV heads, D=256): 6144 values/token -> 2-byte/value contract (12,288 B/token; BF16 K / FP16_RNE V). Upstream ROT4 (`nvfp4`, `Nvfp4Group16Ue4m3`): E2M1 4-bit codes = 3,072 B/token + UE4M3 1-byte scales per 16 values (6144/16=384 groups) = 384 B/token -> **3,456 B/token** (3.56x reduction); exact `kv_cache_format.h` quantize/zero/nibble-order rules and fixed H256 rounding matching upstream `normalized_hadamard_d256_inplace`; add byte-for-byte codec test vs upstream reference for identical BF16 inputs. A separate symmetric INT4 per-32 FP16-scale profile also totals 384 B of scales but is a different byte layout/format ID and must never be conflated with `nvfp4`. 8K (8192 tokens) ~28.3 MB vs 100.7 MB; 1,048,576 tokens: ROT4 ~3.62 GB (3.38 GiB) vs default ~12.88 GB (12.0 GiB), fitting 12 GB VRAM with dense weights/state; "fits Infinity Cache" is capacity only, retention under weight streaming is a probe. GDN state constant 18 MiB/request and unaffected. Scope: ROT4 implementation begins only after dense-2B G4 baseline and must not delay G4/G7. Quality gates: independent FP64 oracle on represented stored bytes, exact rotation/coherence tests, KLD/perplexity/top-1/long-context recall vs default/FP16 KV; upstream default BF16/FP16-contract profile unchanged until opt-in `rot4` passes gates; do not claim speedup before measured bytes/bandwidth/accuracy/trace evidence.
### 6.4 MFlashKV disposition

MiniMax MFlashKV (MIT, arXiv 2612.09588v1) is an SSD KV engine with sparse-attention model-storage
co-design: trained two-layer lookahead indexer (MSA2), Softmax Pool FP4 index keys, shared-KV
16-token FP8 4 KiB pages, global exact-LRU HBM pool warmed from prefill, GPU-driven NVMe/RDMA
submit/finish `IoBatch`. Its AMD HIP path is Linux ROCm XIO RoCEv2 requiring an RDMA NIC and
DMA-BUF registration; local GPU NVMe uses a Linux kernel module owning a dedicated controller
(CUDA-only local path in repo). No Windows/WDDM/gfx1031 support; our Qwen models lack the trained
sparse lookahead indexer and 2B KV fits VRAM at normal context. Do not adopt code/transport/kernel
module. Future optional (after G7 MoE): borrow page-aligned KV block sizing, one global LRU pool,
prefill tail warming, and split submit/finish overlapping via our own aligned Windows file I/O.

## 7. Windows/ROCm/MOAT probe obligations (G0 gate)

| Topic | Requirement / probe | Exit / fallback |
|---|---|---|
| Toolchain/runtime identity | Record `hipcc --version`, `hipconfig --full`, `hipInfo`, driver DLL versions/paths, GPU PCI, `HSA_OVERRIDE_GFX_VERSION`; use full ROCm distribution (not cut-down HIP SDK); stage runtime DLLs beside exe; inspect import table; verify first launch + `hipMemGetInfo` under staged runtime | Exact tuple + DLL provenance in every report; clean first launch; no mixed System32 DLL errors |
| CMake/compiler | One clang driver for C/C++/HIP (GNU-style clang++ works CMake 3.29+ including 4.3+; all-clang-cl requires CMake 4.3+); set compilers before `project()`; Release default before `project()`; explicit `CMAKE_HIP_ARCHITECTURES=gfx1031`; `CMAKE_HIP_COMPILER_ROCM_ROOT`; target-conditional project languages so the ROCm target needs no CUDAToolkit; scoped dependencies (`NINFER_BUILD_APPS=OFF` engine text/ops/tests/minimal CLI) | Clean configure/build from scratch without CUDA toolkit; CUDA targets untouched source-wise and compile status honestly reported |
| ISA/numerics probes | Compile+disassemble+run devices tests for dot4/dot8/fdot2/v_fma_mix/packed/permute/DPP/DS/direct-to-LDS/conversions; `Walk` decode count; FWHT512 vs FP64; exp/rsqrt/sin/cos edge accuracy; `-ffp-contract` chosen/recorded; LUT index exhaustive; fdot2 rounding/subnormal/issue rate; clock calibration | Every claimed native instruction has disassembly + device oracle; measured issue/bandwidth anchors in roofline with provenance |
| LDS/occupancy | Check `static (hipFuncGetAttributes.sharedSizeBytes) + dynamic <= hipDeviceAttributeMaxSharedMemoryPerBlock` (64 KiB); dynamic `__shared__` aligned 16; never trust occupancy query >64 KiB; `__launch_bounds__(actual_block_threads)`; inspect `.vgpr_count`, `.vgpr_spill_count`, `.private_segment_fixed_size`, `.group_segment_fixed_size` via `llvm-readelf --notes`/`-Rpass-analysis`; disassembler path | No accepted launch >64 KiB total LDS; hot kernels target VGPR/no unexpected spills; alignment sweep passes |
| Fresh memory | Explicit memset/init kernel before any read-modify-write (states, counters, workspace, KV padding, sampling/StepArgs); poison-memory test | Dirty-allocator/poison test passes; capture warms/initializes outside capture |
| WDDM events/overlap | Probe `hipEventQuery` polling with backoff vs blocking, event granularity/overhead, stream/device sync, real kernel overlap, pinned H2D, mapped-host system-scope visibility/fences, `wall_clock64`/rate vs `clock64` | No blocking sync/spin in decode; event query polling; overlap only claimed with probe; clock calibration bounded |
| HIP graphs/StepArgs | Probe capture/instantiate/replay of multi-kernel decode DAG, node metadata/gaps, StepArgs upload/device-write path, node param update, repeat buckets/widths, memory snapshots, no library handles/malloc inside capture | Graph vs eager parity; zero per-token H2D/sync/alloc with one bounded async output-ring transfer per step (sole permitted steady-state transfer, classified in trace); P3 launch gate; eager fused fallback documented if graphs unstable |
| File I/O/pinning | Probe aligned overlapped+random-access IOCP vs cached NTFS reads for random expert blobs, 4 KiB alignment/staging, reader concurrency/depth, `hipHostRegister`/pinned caps/large pages/sliced fallback, VRAM page-table cost | Measured tier parameters + fallbacks; no unbuffered/pinned assumption copied from CUDA |
| CUDA no-regression | Keep CUDA target sources additive/gated; compile on available Linux/nvcc host/CI | Evidence recorded or explicitly reported gap (not claimed passing on this Windows box) |

## 8. Instrumentation, verification and performance gates

- **Always-compiled CLI `--trace <path> [--format jsonl|csv]`:** single flag requests the full
  trace; no env-only gate or special build. Metadata: toolchain/DLL provenance, GPU/override,
  CMake/build type, model GGUF file/payload/tensor bytes/hash, policy/routes, workspace sizes,
  warmup/cache mode, correctness recheck. Per-op table: op/route/policy(A16/A8/A16-fast),
  shape/geometry/T, launch count, device total/min/max, device idle at op boundaries, host
  enqueue/sync, bytes read/written by class (stored weights incl. scales, activations, KV, state),
  useful FLOPs, effective GB/s/TFLOP/s, % step, workspace peak. Per-kernel: stream/graph node,
  stable kernel ID (demangled symbol+route template), grid/block, static+dynamic LDS, cached
  VGPR/SGPR/scratch/occupancy, bytes, device timestamps/gap, host submit, cache policy. Graph
  capture records node metadata; graph-internal per-kernel timing is either verified device
  timestamps (`wall_clock64`/verified mechanism) or a labeled identical eager-replay lane; never
  fabricated. Measure trace-off/on floor (goal <1–2%; a gain below floor+variance rejected).
- **Evidence method:** warm up in-process, interleave A/B variants in rounds, take median of per-run medians, include an identical-code noise-floor metric, and never compare cold idle-GPU processes; measure trace-off/on floor with the same method. **GPU-test dispatch proof:** every GPU test asserts launch count > 0 via trace/runtime dispatch audit (or deterministic dispatch-table comparison) so skipped or CPU-fallback tests cannot PASS.

- **Traps:** dispatch (launch count/grid/block/host submit/gaps), memory (bytes vs theoretical min,
  28 B/block amplification check, effective bandwidth, cache-policy A/B), synchronisation (waits,
  barriers, idle gaps, no decode-step host sync), allocation (startup vs steady-state zero, peak,
  hidden expansions, graph-prep), transfer (H2D/D2H pinned/pageable/async/ring; zero per-token H2D/sync/alloc, exactly one bounded async output-ring transfer per step classified as the sole permitted steady-state transfer), dependency (serial chain/critical path/recapture/node gaps), accuracy
  (oracle validation on real tensors/inputs per policy; model logits/perplexity; placement deltas
  for MoE), regression (baseline JSON with provenance/warmup/repeats/variance; before/after
  identical workload + correctness rerun; worst regressions reported). MoE adds per-step/layer
  expert ids/rows, tier hits (VRAM/RAM/disk/CPU), disk bytes/latency/queue depth, pinned ring
  waits/occupancy, H2D bytes/time, VRAM hits/evictions/promotions/victims/claim counts, admission
  swaps, CPU vs GPU time, combine order, storage-policy proof dense never disk-read.
- **Oracle methodology:** independent FP64/CPU naive decoders/formulas from represented public
  inputs; exact codecs/metadata/tokenizer/index maps bitwise; floating Ops tested directly against
  FP64 oracle with criterion selected by public policy/representation (A16 vs A8; A16-fast must
  pass A16 criterion including extreme exponents/subnormals/non-finite policy); fused routes vs
  full-formula oracle; no cross-route bitwise equality; control-flow/state/invariants tested
  (prefill chunk vs step GDN/KV, split vs non-split attention, graph vs eager, prefix reuse,
  cancellation, fault injection/short reads/truncated file/delayed I/O/error propagation, zero
  hidden allocations, placement determinism; fault injection only test executables).
- **Roofline/gates (anchors provisional until G0):** dense 2B payload 418,184,448 B; theoretical
  weight-only floor 1.089 ms at 384 GB/s; expected sustained 280–330 GB/s → ~1.27–1.49 ms floor
  (probe); GDN FP32 state 18 MiB read+write ~36 MiB/token; default 2-byte/value KV 12,288 B/position (4K 50.3 MB,
  8K 100.7 MB). Stopgap baseline to beat/report honestly: 24-token prefill ~0.101 s (237 tok/s),
  decode 44–46 tok/s (~21–23 ms/token). Gates:
  - G0 probes: sustained read on >96 MB / 418 MB buffer, FP32 FMA/dot2/dot4 issue rates, PTQ
    Walk+dot instruction count, FWHT512, launch latency distribution, graph capture/replay, event
    granularity, LDS boundary, zero-init, pinned/IO probes; anchors recorded in code with provenance.
  - P1 decode: initial correctness route ≤6 ms/token; tuned GPU decode step median ≤2.0× measured
    weight-stream floor and end-to-end ≥200 tok/s median (≥4.4× stopgap), 5× repeats distribution;
    stretch <=1.25x measured weight-stream floor (~1.6-1.9 ms) if issue/graph overhead permits; report A16-exact/A16-fast/A8 separately.
  - P2 prefill: 24-token ≤25 ms initial (stretch ≤12 ms), 512/2048-token chunk reported with
    effective TFLOP/s and roofline %, A16/A8 separately; correctness vs oracle.
  - P3 graph/launch: host enqueue < GPU busy and no gap >50 us inside step, or measured graph launch
    <=200 us; zero per-token steady-state H2D/sync/alloc for dense 2B/all-resident layers (the single async output-ring copy per step is the sole allowed steady-state transfer, classified in trace; MoE miss request-ring/H2D async traffic counted in G7).
  - P4 footprint/load: device peak ≈stored payload 418.2 MB + declared state/KV/workspace
    (<~1 GB short context); no 3.5 GiB expansion; load time recorded.
  - P5 regression: no unexplained per-op regression >max(measured variance,5%); accuracy trap
    passes; baseline JSON preserved; before/after identical workload + correctness rerun.
  - MoE (G7): all-resident vs disk-tier correctness per placement/FP64 oracle; storage-policy
    trace; placement deltas quantified; fault-injection/cancellation clean; cache hit/overlap
    and profile save/load gains measured against baseline, no invented gains.

## 9. Gated implementation sequence for pure ROCmInfer

Each gate needs committed evidence (raw probe outputs, disassembly, oracles, trace/baseline JSON)
and no CUDA shadow/emulation in the RDNA2 build.

| Stage | Deliverable | Exit evidence |
|---|---|---|
| **G0 - Toolchain, probes, build mechanism** | Exact tuple + DLL staging; pure Windows ROCm CMake/one-driver configure for `NINFER_TARGET=rdna2` (`gfx1031`, Release, scoped deps); ISA/numeric/LDS/occupancy/`launch_bounds`/zero-memory/WDDM event/graph/pinning/file-IO probes; measured anchors; probe suite scripts committed | Reproducible clean configure/build/run without CUDA toolkit; exact tuple/provenance; disassembly + device oracle per claimed instruction; measured bandwidth/issue/launch anchors; graph/StepArgs/IO verdicts; probe report; probe suite proves GPU dispatch counts >0 for GPU tests |
| **G1 — Native target + Core/HIP skeleton** | `NINFER_TARGET=rdna2` conditional languages/target validation; own Core device/stream/event/timeline/arena/pinned transfer/graph abstraction/backend-neutral execution view; `DeviceFacts` from `gcnArchName`; LDS guard/launch-bounds/initialization discipline; include audit; CUDA targets untouched | Pure build succeeds without CUDA toolkit; core lifetime/stream/event/arena/copy/graph tests pass with dirty allocations; no CUDA headers/PTX in RDNA2 TUs; CUDA target compile status reported |
| **G2 — Direct GGUF + representations + oracles** | GGUF v3 reader/validator (artifact ownership); `qwen35` Bonsai2B config/tensor binding (model ownership); native tokenizer/template builder + parity corpus; `QType` PTQ1_0 stored views + F32 direct operands; dense host RAM + VRAM verbatim upload; PTQ1 decode/FWHT/order/tied-head oracle + artifact orientation cross-check; malformed fixtures; startup byte report | Actual file validates/loads; exact byte table 429,183,456/418,184,448; PTQ1 bit-exact; orientation/FP64 identity/mis-order negative/tied-head tests; tokenizer/template parity; negative fixtures fail closed; memory ~418 MB not 3.5 GiB; no hidden allocations/expansion |
| **G3 - Ops + 2B geometry (A16 default, A8 opt-in)** | Contract/geometry extensions for F32-gain RMSNorm (`unit_offset=false`), D256/H8/KV2 attention, GDN 16/16x128 conv4, paired gate/up linear_swiglu, 2B linear shapes, row descriptors; native A16-exact folded GEMV/GEMM (LUT/scaled-FP16 only after probe), A8 opt-in FP32-scale dot4, attention default BF16/FP32 + optional range-safe dot2, embedding/head, RoPE/QK norm, conv/GDN/gated norm, sampling; workspace capacity queries; policy plumbing (`--linear-policy`/TOML) and route trace; KV profile templates ready for ROT4 | Each Op suite + 2B geometry cases green vs independent FP64 oracle by policy; A16 works without activation quantization; A8 opt-in passes A8 criterion; extreme-range/zero/tail/non-finite/repeatability tests; no hidden alloc; disassembly evidence; policy recorded; GPU-test dispatch counts >0 |
| **G4 - End-to-end dense 2B eager** | `GgufQwen35Definition`/folded `Parameters`/TextRun via Engine direct-GGUF path (explicit path/magic detect) beside `.ninfer`; CausalScoring; chat/greedy minimal CLI; prefill/decode state continuity; memory report; A16 vs AllowA8 accuracy/perf report; reject unsupported MTP/vision flags cleanly | Fixed prompts logits/perplexity within criteria vs FP64 oracle and sanity vs BF16 artifact; coherent chat/template/EOS; tokenizer parity; session/cancel/prefix/capacity tests; no `.ninfer` prerequisite; memory gate; A16/A8 reports; GPU-test dispatch counts >0 |
| **G5 - Graph/StepArgs, trace/traps/baseline, tuning (+ optional ROT4 KV after G4)** | HIP graph decode catalog + StepArgs + device-written next token/positions + async output ring; zero per-token H2D/sync/alloc except designated output ring; full always-compiled CLI trace schema/floor/traps; preserved baseline; tuning kernels/fusions/attention LDS/GDN occupancy/cache-policy A/B/head experiment (negative results recorded); optional ROT4 rotated-4-bit KV profile after G4 baseline without delaying G7: codec/rotation/coherence/quality/perf gates | Trace schema/accounting/trap tests + floor; graph vs eager parity; P1-P5 gates with A16/A8 separate; correctness rerun after each change; ROT4 only if byte-for-byte codec vs upstream, rotation/coherence tests, oracle, split/prefix/snapshot coherence, quality and measured bytes/throughput pass |
| **G6 — Pure ROCmInfer product surface/docs** | CLI/TOML/`--help` for GGUF path, linear policy, frontend sidecar; startup report; Windows launcher/DLL staging docs; README/AGENTS/weights/loading/op/bench docs updates; product/media dependency scope decision explicitly reported | Clean from-scratch pure Windows build/run; help/docs/link checks; no env-only hidden controls; honest supported-scope report; CUDA target evidence or gap |
| **G7 — Disk-backed MoE tier (Basalt-adapted, after named target)** | Select concrete MoE GGUF target + tiny synthetic MoE fixtures; implement expert manifest from GGUF extents; VRAM expert bank/quota cache + admission/victim decay/claim caps; bounded pinned staging ring/cache + Windows aligned IOCP reads/cached fallback; non-evicting fetch scratch; side-stream promotions; grouped per-expert prefill staging ring/lookahead; device-resident/async routing with no hot D2H; CPU AVX2 share with release-fence combine; dense backbone resident; full MoE trace counters + fault-injection/cancellation/determinism/storage-policy tests; profile save/load | Named target validates without conversion; MoE FP64 oracle green per placement/policy; placement rounding deltas reported; storage trace proves dense never disk-read; zero steady-state alloc/readback blocking sync; fault/cancel clean; cold/warm profile and resident/streamed/CPU perf measured vs baseline; dense 2B regression suite still green |
| **G8 — Explicitly deferred optional** | Native Windows KV disk tier inspired by MFlashKV/Strata after G7; additional GGUF formats (PQ2_0 etc.), other model families, speculative/MTP/vision/serving/multi-GPU | Separate scope + contract + gates; not started implicitly; no scope creep into GPU-driven NVMe/RDMA/sparse lookahead on this target |

## 10. Rejected approaches and risks

**Rejected:** CUDA shadow headers/PTX translation/Volta emulation in the ROCm build; mandatory
`.ninfer` conversion or BF16 expansion/hidden PTQ repack; q8 A8 as default without
`LinearPolicy::AllowA8`; naive "decoded weights are free" as the only A16 plan; BF16 dot/raw BF16
`V_FMA_MIX`/mixed-sign `sudot`/`DS_READ_TR`; direct `V_DOT8` on PTQ1/PQ2 without unpack + int4
accuracy gate; FP16 global switch for BF16-range activations/KV; unaligned `dwordx2/dwordx4` on
28 B blocks; slice-split PTQ GEMM decode without shared staging; cooperative/persistent software
grid barrier mega-kernels; disk-streaming dense weights or dense offload under pressure; `.basalt`
pack/CUDA calls in MoE tier; per-layer blocking MoE routing D2H in hot path; unfenced host spin
flags; speculative generic MoE machinery without named target; MFlashKV direct adoption/XIO/RDMA
dependency; RGP/NVTX-only instrumentation; fabricated graph per-node timings; claiming artifact
bit-parity/peak TOPS/Infinity Cache achieved bandwidth; silently treating rotated/unrotated cache
formats as interchangeable.

**Key risks:** A16 LUT bank conflicts/latency and scaled-FP16 range edge cases; A8 quality delta;
GDN occupancy/register tradeoffs; attention BF16 default FP32 FMA cost at long context; HIP
graph/StepArgs behavior under WDDM; pinned memory/large-page caps and NTFS unbuffered I/O;
MoE disk throughput/overlap and route lookahead latency; ROT4 accuracy at 4-bit long context;
Windows CMake/toolchain gaps and CUDA-path no-regression unverified on this box; scope creep and
preserving the working dense 2B path while adding MoE/KV tiers.


## 11. Implementation status (2026-12-20)

The dense Qwen3.5-2B direct-GGUF engine, A16Only default route, opt-in A8 route, default
BF16-K/FP16_RNE-V attention, always-compiled `--trace` and the native RDNA2 build/run path are
implemented in the fresh upstream tree. Current measured state on RX 6700 XT (`gfx1031`, Windows 11
WDDM) for the 24-token prefill / 32-token decode workload (chunk 64, context 256, median of 5 warm
in-process runs): A16Only prefill **14.620 ms** (1,641.6 tok/s), decode **2.549 ms/token**
(392.3 tok/s), from the original-cycle 88.115 ms / 7.154 ms/token (6.03x / 2.81x); A8 opt-in
prefill **9.393 ms** (2,555.0 tok/s), decode **2.204 ms/token** (453.8 tok/s) (9.38x / 3.25x).
Prompt 512 / chunk 512: A16 268.59 ms, A8 165.01 ms. Output IDs match baseline; scores are
`-6.73554707 -12.9865961` (A16) and `-6.7291975 -12.9700184` (A8), not bitwise-equal to each other
or the FP64 reference (see accuracy trap in `docs/rdna2/DEEP_TRACE_MAP.md`).

Instrumentation uses always-compiled device `wall_clock64` (100 MHz) per-kernel start slots and
per-block 32-bit low-tick end entries, resolved at `reset_state()`/`write_trace()` (no per-token
trace copy); the old per-op HIP-event path was rejected after measuring a 24-54 us host/event
floor. Trace-on/off floor is +0.48% prefill / +0.88% decode with output-ID parity; raw traces,
floor, baselines, test outputs, clock/ISA/wallclock probes are under `profiles/rdna2/traces/` and
`profiles/rdna2/baselines/`. Full component mapping (cycles, us, bytes, achieved vs ceiling, gap
root causes), accepted/negative optimization record and traps are in
`docs/rdna2/DEEP_TRACE_MAP.md`.

Verified: `test_ops` PASS (FP64/CPU oracles), `test_optimized` PASS (fused A16/A8 bitwise vs
separate, extreme-range fallback flags, alpha-precomputed GDN equivalence, device argmax history),
generated-ID parity and trace-on/off parity. Unresolved: CUDA-target no-regression compile not
available on this Windows host; ROT4 KV, HIP graph/StepArgs capture, G7 MoE disk tier (no named
target), direct-to-LDS raw copy probe still reads zeros (ordinary LDS staging used); A8/A16 model
logprob delta vs FP64 reference ~0.035 on one token needs broader quality sweeps; P1 <=1.25x
weight-floor stretch and prefill <=12 ms stretch are not met yet.
