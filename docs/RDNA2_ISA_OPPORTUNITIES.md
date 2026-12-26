# RDNA2 ISA / ROCm 10 opportunities for RocmInfer kernels

Hardware: AMD Radeon RX 6700 XT, `gfx1031` (RDNA2, Navi 22 / Navy Flounder), Windows 11
WDDM, **ROCm 10 installed at `C:\Rocm10` (HIP 7.18)** - gfx1031 compiles and runs on this
installation. The older `rdna2ref/6700xt box and ref.txt` note quoting HIP SDK 7.2.0's
unsupported-GPU table is historical and does not describe the active toolchain.

The same RDNA2 ISA feature set applies to the sibling `gfx1030` (Navi 21) parts, which have
more CUs (60/72/80 vs 40 on this Navi 22 card). The engine's device query currently reports
20 HIP multiprocessors (40 CUs) here; a few heuristics in `src/ops/ggml_ops.hip` still use
the literal 40 (`matmul_tile4s` split-K threshold and the `blocks64 >= 40` tile64x128 gate)
and `src/core/device.cpp` checks the reported architecture string. `HSA_OVERRIDE_GFX_VERSION`
is accepted by the installed ROCm 10 runtime on this machine, and `DeviceFacts` records the
override string; native gfx1030 support should derive the CU count from device facts instead
of the hard-coded 40.

Measured anchors in `rdna2ref/ISA_EXTENSION_COVERAGE.md` (RX 6700 XT, gfx1031, 512 blocks x
256 threads, medians of 7):

| Feature | gfx1031 instruction | Measured | Ratio vs FP32 FMA |
| --- | --- | ---: | ---: |
| FP32 FMA | `V_FMA_F32` | 5.45 TFLOPs | 1.00x |
| Packed FP16 | `V_PK_FMA_F16` | 13.30 TFLOPs | 2.44x |
| FP16 dot2 -> FP32 | `V_DOT2_F32_F16` | 11.23 TFLOPs | 2.06x |
| INT8 dot4 -> INT32 | `V_DOT4_I32_I8` | 23.89 TOPs | 4.39x |
| INT4 dot8 -> INT32 | `V_DOT8_I32_I4` | 46.77 TOPs | 8.59x |
| Byte permute | `V_PERM_B32` | 2,998 Gops | - |
| LDS swizzle | `DS_SWIZZLE_B32` | 2,875 Gops | - |

Hardware limits: 40 CUs (HIP reports 20 WGPs), wave32, 256 VGPRs/thread, 2048 threads/WGP,
LDS 64 KiB/workgroup and 128 KiB/WGP (64 banks x 4 B), 3 MiB L2, 96 MiB Infinity Cache,
12 GiB VRAM. Measured FP32 peak is ~5.45 TFLOPs, not the marketing 13 TFLOPs; a dense FP32
kernel at 4.2 TFLOPs is already ~77% of the measured FP32 ceiling.

## What the generic runtime already uses

- `__builtin_amdgcn_sdot4` in the A8 tiled64/dense/tile kernels and `linear_a8.hip`
  (`V_DOT4_I32_I8`). Measured effect: Qwen3.5-9B dense p333 813.5 tok/s with A8 vs ~336 tok/s
  A16; DeepSeek2 dense-only A8 649.9 tok/s vs 566.2 tok/s A16 with identical IDs.
- `__builtin_amdgcn_perm` in `iq4nl_lookup4` (`V_PERM_B32`) for IQ4_NL nibble LUTs.
- `__builtin_amdgcn_fdot2` (`V_DOT2_F32_F16`) only in the dense Qwen3.5 ternary kernels
  (`src/ops/linear_a16fast.hip`, `linear_a8.hip`, `linear_ptq.hip`).
- Warp shuffles (`__shfl_xor`) lower to DPP/ds_swizzle; LDS tiling uses padded strides
  (272/132/36) and `__launch_bounds__`/`amdgpu_waves_per_eu` where tuned.

## What is still on the table

| ISA / ROCm capability | Applicability to the current bottlenecks | Default-safe? |
| --- | --- | --- |
| `V_DOT4_I32_I8` in grouped MoE and Q2_K/Q3_K dense | The A8 dense path already wins; A8 grouped MoE is still scalar/row-stationary (`dot4_rows_partial`, no LDS token tile). Adding a tiled A8 grouped kernel or extending `grouped_gate_up_geglu_i8_tiled_kernel` to Q4_K/Q5_K/Q6_K/Q8_0 would cut MoE instruction count 2-4x. Activation quantization changes some greedy IDs on DeepSeek2 MoE (p333 diverges at token 12), so it must remain opt-in until parity is proven or accepted explicitly. | No for default MoE; yes for dense Q8_0/Q4_K/Q5_K/Q6_K with oracle + ID gate |
| `V_DOT8_I32_I4` | 8.59x FMA but requires INT4 activations (A4 policy). Current A8 route is already 4x; INT4 activations are a new lossy route and need an explicit policy, oracle and per-model KLD/top-1 evidence. Not usable as a lossless default. | No (lossy A4 policy absent) |
| `V_PK_FMA_F16` / packed FP16 | 2.44x for epilogues, RMSNorm, SiLU, softmax, attention V accumulation. Must respect contract boundaries (FP32 accumulation for softmax/norm/attention scores per `RDNA2_FUNCTION_TABLE.md`); only packed non-contract elementwise math is safely substitutable. | Only with ID parity per model |
| `V_DOT2_F32_F16` in attention | Could accelerate MLA QK/PV or GQA QK, but Q is FP32 and converting to FP16 loses mantissa bits (BF16 KV -> FP16 is exact for in-range values; FP32 Q is not). Needs a scaled-FP16 qualification route and oracle; not default. | No without parity |
| `V_FMA_MIX_F32` | Mixed FP16 operand + FP32 FMA for epilogues; no measured need yet. | Probe first |
| Direct-to-LDS buffer loads | Verified emission (`__builtin_amdgcn_raw_ptr_buffer_load_lds`), but an earlier probe on this toolchain read zeros (`DEEP_TRACE_MAP.md`); ordinary vector load + LDS store is used instead. | Not yet |
| `V_MBCNT` / ballot compaction | Useful for active-route compaction/prefill staging; not a measured bottleneck in the current grouped path. | Probe first |
| LDS 128 KiB/WGP occupancy | Per-block limit is 64 KiB; our MLA head-shared kernel uses only 4.6 KiB and the A8 tiled64 uses 52-60 KiB. The NT=32 grouped-MoE drop (566 -> 482 tok/s) was register/occupancy pressure, not an LDS overflow. | Keep tile LDS modest |
| Launch batching | Microbenchmark: 1,024 launches of 4 blocks = 2.59 ms vs one 4,096-block launch = 0.186 ms (13.9x). DeepSeek2 p333 still has ~20k kernels in the traced run; small RMSNorm/rope/reduce launches are candidates, but WDDM event/launch floor must be measured. | Yes when fused kernels stay equivalent |
| WDDM copy/compute overlap | Prior measurement (`ISA_EXTENSION_COVERAGE.md`, `ROCMINFER_RDNA2_COPY_STREAM=1`): concurrent streams do not overlap on this WDDM stack (20.8 vs 29.7 tok/s on Qwen4); fewer bytes and fewer copies, not more streams, is the lever. | Do not re-try copy streams without new evidence |

## Kernel-specific opportunities from the engine traces

1. **MLA attention** (`mla_attention_kernel`, `src/ops/ggml_ops.hip`): 79.5 ms per prefill
   pass and 271.2 ms of the traced decode total on DeepSeek2. The current kernel launches one
   4-warp block per `(token, head)`, so 16 heads re-read the same latent KV row 16x and read
   the first 512 values twice (K dot + V). The new head-shared kernel stages each KV row once
   per position in a double-buffered 4.6 KiB shared row and processes 4/8 heads per block.
   This is the same GQA KV-sharing lesson already applied to dense GQA and QSA.
2. **MLA absorb** (`mla_absorb_q4k_kernel`): one block per `(token, head)` re-reads the same
   `attn_kv_b` Q4_K rows for every token; batching 4-8 tokens per block should cut its
   15.2 ms prefill pass and 14.8 ms decode total by the same factor (planned, oracle-gated).
3. **Grouped MoE A16** (`grouped_moe_gate_up_silu_r2_kernel` 221.3 ms/pass,
   `grouped_moe_down_r2_kernel` 102.6 ms/pass on DeepSeek2 p333): NT=8 -> 16/32 was measured:
   NT=8 566.2 tok/s, NT=16 580.4, NT=32 482.2 (p333, identical IDs). NT=32 is rejected;
   NT=16 gives +2.5% prefill with ~-2% decode (47.72 vs 48.80), so it is not a default win.
   Larger wins need either a better A16 schedule (FP32 ceiling 5.45 TFLOPs; currently ~2.8
   TFLOPs) or a tiled A8 integer grouped kernel (4.4x MAC throughput).
4. **Dense DeepSeek2** (`matmul_tile64x128_kernel` 114.9 ms/pass): dense-only A8 is
   parity-safe and faster (649.9 vs 566.2 tok/s with MOE_NT=8). Enable dense A8 for
   deepseek2 in `KernelPolicy` while keeping MoE A16. Further A16 dense gains are limited by
   the 5.45 TFLOPs FP32 ceiling.
5. **Split GGUF / I32 / Engram**: DeepSeek-V4 uses I32 `ffn_gate_tid2eid.weight` tensors
   (fixed with `try_gemm_type_id` so startup scans skip non-GEMM storage). DeepSeek-V4.1's
   103 GiB Engram table is shard 6; it must stay mapped/read on demand, never copied.

## ROCm 10 notes

- `clang++` in `C:\Rocm10` targets gfx1031 and accepts signed/unsigned `sdot4`/`udot4` and
  `sdot8`/`udot8` builtins; `sudot4/sudot8` and `fdot2_bf16` are rejected by the compiler.
  Wave32 is the default and wave64 crashes this compiler on gfx1031.
- ROCm 10/HIP 7.18 is installed and supported on this machine (user-confirmed); the
  historical HIP SDK 7.2.0 compatibility table in `rdna2ref/6700xt box and ref.txt` does not
  apply to the installed runtime.
