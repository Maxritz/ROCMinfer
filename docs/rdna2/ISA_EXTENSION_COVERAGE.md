# RDNA2 ISA utilization in ROCmInfer

Measured 2026-12-22 on the RX 6700 XT (`gfx1031`, RDNA2 Navy Flounder) with
`tests/rdna2/bench_isa.hip`, a source scan of `src/rdna2`, the AMD RDNA2 ISA reference
(`rdna2-shader-instruction-set-architecture.txt`) and gfx1031 disassembly from the local
ROCm 10 clang (`llvm-objdump`).

Four questions per instruction family:

- **Documented** - listed in the AMD ISA reference.
- **Available** - actually present on gfx1031 (some documented forms are absent or
  unusable here: no matrix cores, no BF16 dot, no FP8/FP4, no TMA, no clusters, no
  cooperative launch; and the local compiler crashes on `-mwavefrontsize64`, section 2).
- **Emitted** - what the compiler actually produces for our code today (verified by
  disassembly where stated, otherwise by source scan).
- **Action** - what must change to get more performance.

## 1. Summary

| Family | Documented | Available on gfx1031 | Emitted by our kernels | Action |
|---|---|---|---|---|
| VALU FP32 (FMA/ADD/MIN/MAX) | V_* 490 | yes | yes - the bulk of the work | measured 5.45-5.59 TFLOPs; already the fastest single-lane form |
| Packed FP16 (`V_PK_*`) | 40 `V_PK_*` of the VALU set | yes | **no** (`__hfma2`/`v_pk_*` 0 uses) | use for norms/SiLU/softmax/attention accumulators - 2.44x the FP32 rate |
| `V_DOT2_F32_F16` | 9 `V_DOT*` forms | yes | 1 use | 2.06x FP32 FMA; expand in attention QK and dense GEMV |
| `V_DOT4_I32_I8` | included above | yes | 2 uses | 4.4x FP32 FMA on integer paths |
| `V_DOT8_I32_I4` | included above | yes | **no** | 46.8 TOPs, 8.6x FMA - grouped MoE integer paths |
| `V_PERM_B32` | included above | yes | 26 uses | 2,998 Gops; keep, it is 2.8x `ds_bpermute` |
| `V_MBCNT` | included above | yes | **no** | 3,701 Gops; ballot-to-index |
| `V_FMA_MIX_F32` | included above | yes | **no** | mixed FP32/FP16 FMA for dequant |
| LDS / `DS_*` | 128 | yes | via `__shfl` lowering | `ds_swizzle` 2,875 Gops, `ds_bpermute` 1,060 Gops - prefer swizzle |
| Warp shuffle (`__shfl*`) | n/a (source form) | n/a | 141 uses | **verified already native** (DPP + swizzle, section 5) - no change |
| Buffer/global memory | BUFFER 79, GLOBAL 61, FLAT 57, SCRATCH 27 | yes | yes | measure vector widths (dwordx4) per kernel |
| Image | IMAGE 98 | yes | no | unused by an LLM engine |
| Scalar `S_*` | 243 | yes | yes - control flow, addresses | separate issue port: 8 scalar ops beside 8 FMA chains cost 1.20x (80% hidden), so keep uniform arithmetic scalar |
| Export | 1 | yes | no | not needed |

Documented inventory, parsed from the ISA reference's instruction entries: **1,200 unique
mnemonics** - VALU 490, scalar 243, LDS/DS 128, image 98, buffer 79, global 61, flat 57,
scratch 27, tbuffer 16, export 1. The reference also lists what RDNA2 added over RDNA1:
ray tracing, the `V_DOT*` product ALU ops (`V_DOT2_F32_F16/C`, `V_DOT2_I32_I16`,
`V_DOT2_U32_U16`, `V_DOT4_I32_I8/C`, `V_DOT4_U32_U8`, `V_DOT8_I32_I4/U32_U4`), image load
MSAA, global loads with Add-TID, atomic clamped subtract, doubled VGPR/LDS allocation
units, and `S_GETREG_B32 SHADER_CYCLES` replacing `S_MEMTIME`.

The engine explicitly uses **four** native AMDGCN builtins (`v_perm` 26, `v_dot4` 2,
`v_dot2` 1, `exp2` 1) and **zero** inline assembly. Everything else is generic C++/HIP that
the compiler lowers.

## 2. Card and compiler facts (measured)

Card (`hipInfo`/`clinfo`, RX 6700 XT, gfx1031):

- 20 multiprocessors (Navi 22's WGP count - 40 CUs in pairs), 2048 threads each,
  1024 threads per block, 32-wide warp reported by HIP.
- LDS: 64 KiB per block, 128 KiB per CU (matching the doubled allocation unit above).
- 256 VGPRs per thread, 131,072 registers per block.
- 12 GB at 192-bit, 3 MiB L2, 2424 MHz, 11.85 GB free at idle.
- `cooperativeLaunch: 0`, `concurrentKernels: 1` - no cooperative launch, matching the
  ISA availability. Warp vote/ballot/shuffle supported; `hasFunnelShift: 0` is a runtime
  flag even though the ISA has `V_ALIGNBIT_B32`-class forms; FP64 present.
- `clinfo`: OpenCL 2.1 AMD-APP 3652.0, `cl_khr_fp16`, `cl_khr_subgroups`, no
  fine-grain system SVM (no unified host/device memory) - host data must be copied.

Compiler (AMD clang 24.0.0git, `C:\Rocm10\lib\llvm\bin\clang++.exe`):

- gfx1031 is in the supported CPU list (`gfx1010..gfx1036` and `gfx10-x-generic`).
- Target features come from the CPU name alone: the cc1 line carries
  `-target-cpu gfx1031` with no `-target-feature` overrides, and this distribution ships
  no `llc`, so there is no attribute-table dump (`-mattr=help` is rejected). What the
  backend enables must be inferred from the ISA reference plus emitted code.
- **Default wavefront size is 32**: the default assembly is byte-identical to
  `-mno-wavefrontsize64` output (only the CUID differs). The hardware supports wave64,
  but `-mwavefrontsize64` **crashes the compiler** (LLVM stack dump) on gfx1031 in this
  build, so wave64 codegen is unusable here and all kernels must be wave32-correct.
- `llvm-objdump`, `llvm-readelf`, `llvm-mc`, `llvm-as`/`llvm-dis` are present -
  disassembly and MC probing work; there is no `llvm-mca`, so static scheduling
  analysis comes from the ISA doc and measured microbenchmarks only.

## 3. Measured throughput (bench_isa, 512 blocks x 256 threads, independent accumulators)

| Extension | Native instruction | Measured | Ratio to FP32 FMA |
|---|---|---|---|
| fma32 | `V_FMA_F32` | 5.45 TFLOPs | 1.00x |
| hfma2 | `V_PK_FMA_F16` | 13.30 TFLOPs | 2.44x |
| dot2f16 | `V_DOT2_F32_F16` | 11.23 TFLOPs | 2.06x |
| dot4i8 | `V_DOT4_I32_I8` | 23.89 TOPs | 4.39x |
| dot8i4 | `V_DOT8_I32_I4` | 46.77 TOPs | 8.59x |
| perm | `V_PERM_B32` | 2,998 Gops | - |
| swizzle | `DS_SWIZZLE_B32` | 2,875 Gops | - |
| bpermute | `DS_BPERMUTE_B32` | 1,060 Gops | - |
| mbcnt | `V_MBCNT_LO_U32_B32` | 3,701 Gops | - |
| pkmax | `V_PK_MAX_F16` | 5,986 Gops | - |

Medians of 7 repetitions. Run-to-run spread on this card is 10-25%, so treat small
differences as noise; across two runs hfma2 measured 11.0-13.3 TFLOPs, dot8i4 46.8-48.5
TOPs and mbcnt 2.85-3.70 Tops.

## 4. Multi-issue and launch batching

- **VALU hides under LDS.** Eight FMA chains alone: 1.59 ms. Eight `ds_bpermute` chains
  alone: 4.06 ms. Both interleaved: 4.09 ms - an **overlap of 1.38x**. The FMA stream is
  almost entirely hidden. Schedule dequant/scale arithmetic next to LDS traffic instead of
  separating them.
- **SALU is a separate issue port.** Eight uniform integer chains alone: 1.54 ms. Eight
  FMA chains alone: 1.55 ms. Both together: 1.86 ms - only **1.20x** over the vector
  stream (serial would be 2.0x), so about 80% of scalar work is free. Keep loop counters,
  indices and uniform addresses scalar (let the compiler's uniformity analysis do it) and
  spend VALU slots only on per-lane data.
- **Launch batching.** 1,024 launches of 4 blocks: 2.59 ms. The same work as one
  4,096-block launch: 0.186 ms - **13.9x** overhead for small submissions. Merge small
  per-layer launches (split-KV finalize, KV store, norms) into fewer launches.

## 5. Verified emissions

`__shfl_xor` butterfly in a warp reduction, compiled `-O3` for gfx1031:

```
v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] ...
v_add_f32_dpp v1, v1, v1 row_xmask:4  ...
v_add_f32_dpp v1, v1, v1 row_ror:8    ...
ds_swizzle_b32 v2, v2 offset:swizzle(SWAP,16)
ds_swizzle_b32 v2, v2 offset:swizzle(SWAP,8)
...
```

xor 1/2/4 lower to fused DPP adds; xor 8/16 to `ds_swizzle_b32` plus an add. A hand-written
`ds_swizzle` reduction emitted the identical instruction stream, so the shuffle-heavy code
is already using the native constructs. This is the one row where the source looked
CUDA-shaped but the SASS is pure RDNA2.

## 6. Priorities for more performance

0. **Decode on a memory-constrained model is weight-traffic-bound, not launch-bound.**
   Measured on Qwen3.8-Flash-Next decode: the per-token GEMM shapes sum to ~3.9 G MACs
   (~7.9 GFLOP) in 33 ms, about 4% of this card's 5.6 TFLOPs, while the active weights
   read per token are ~2 GB. 590 launches per token at ~2.5 us is at most ~5% of the
   time, so launch batching is not the lever here; VRAM/host residence and bytes per
   weight are. Measured cache knobs (host 30 vs 38 GB, VRAM up, pin source, LRU vs heat)
   all land within noise of 29.7 tok/s, consistent with that bound.
   The same trace shows the sharper split: decode kernels total only ~17 ms/token of
   device time while the wall is ~90 ms/token, so most of the time the GPU waits on
   expert host-to-VRAM copies, which `copy_host_to_vram` issues on the compute stream
   itself. Overlapping those copies (a copy stream with per-slot dependencies, or
   prefetch) is the open lever - the earlier VRAM-prefetch variant measured a regression,
   so the overlap, not the prediction, is what has to change.
   A host section timer (`NINFER_RDNA2_SECTION_TIMER=1`) settles where it goes: per decode
   token the MoE section takes 73.8 ms, attention 0.93 ms, hyper-connections 0.24 ms and
   PLE 0.07 ms. Inside MoE only ~6 ms is traced kernels, so ~68 ms/token is expert H2D
   copies and waits - 244 MB/token at ~3.6 GB/s effective, serialized on the compute
   stream. `probe_h2d` shows the hardware sustains 27.6 GB/s on pinned copies (9.8
   pageable) and that concurrent streams add no overlap on this machine. The copies
   themselves are not the cost: back-to-back on one stream, 64 KB pinned copies sustain
   21.8 GB/s (3 us each), 256 KB 25 GB/s and 1 MB 26.4 GB/s, so per-transfer overhead is
   ~3 us and the remaining ~68 ms/token is the serialized kernel<->copy dependency chain
   plus host-side miss handling (disk reads when the host cache misses), not DMA
   inefficiency - batching copies into larger transfers was measured pointless and was
   not implemented. The concrete next change is pipelining the independent copies on a
   copy stream with one per-layer guard event and per-slot completion events, so copies
   overlap each other (and compute) while the compute stream waits only on the slot it
   consumes. That
   pipeline is implemented (`NINFER_RDNA2_COPY_STREAM=1`) and measured slower - 20.8 vs
   29.7 tok/s - because concurrent streams do not overlap on this machine, so it stays
   opt-in and the default path is unchanged. `probe_h2d` quantifies that: a 12.5 ms
   compute kernel plus a 19.2 ms H2D copy take 31.8 ms on concurrent streams (exact serial
   sum), so the WDDM stack serializes copy and compute and no event design can overlap
   them; fewer bytes and fewer copies are the only remaining levers.
   A second measured gap sits in the same trace: at short token counts the dense GEMM
   grid (rows/64 x tokens/32) can be as small as 5 blocks on 40 CUs, and those launches
   ran at 3 GB/s (0.28 TFLOPs). Split-K over the reduction dimension (`matmul_f32`
   `splitk_scratch`, deterministic fixed-order reduce) lifted the worst shape
   3.0 -> 20.4 GB/s and short-prompt prefill 80.6 -> 121.0 tok/s (1.50x) on
   Qwen3.8-Flash-Next with identical ids; the full-chunk 64x128/8x128 tile kernels are
   the next split target.
1. **Packed FP16 math** (2.44x): RMSNorm, SiLU, softmax and attention accumulators are
   FP32 everywhere. Apply in `rmsnorm_*`, `silu_mul_f32`, softmax and the attention
   kernels' V accumulation.
2. **`V_DOT8_I32_I4`** (8.59x): the grouped MoE integer paths only use `v_dot4` twice.
3. **`V_DOT2_F32_F16`** (2.06x): attention QK and dense GEMV.
4. **Launch batching** (13.9x for tiny launches): still worth it for kernels with a few
   blocks (KV store, norms, split finalize), but not the decode GEMM stream.
5. **VALU/LDS interleaving** (1.38x overlap): restructure dequant loops.
6. **`V_FMA_MIX_F32`, `V_MBCNT`**: niche; apply where the algorithm already has the mix.

Each item is a kernel-level change measured with the full instrumentation rule
(per-kernel trace, before/after on identical workloads, correctness re-run).

## 7. Re-measuring

- Throughput: `build/rdna2-dev/bin/ninfer_rdna2_bench_isa.exe` (all rows above).
- Emissions: `clang++ -x hip --offload-arch=gfx1031 -nogpulib -I C:/Rocm10/include -O3
  --cuda-device-only -S probe.hip`, then inspect the `v_*`/`ds_*` lines.
- Usage scan: count `__builtin_amdgcn_*`, `__shfl*`, `__ballot`, inline `asm` in
  `src/rdna2`.
