# Vulkan backend (RX 9070 XT / RDNA4 first-class, UMA included)

`ROCMINFER_VULKAN_BACKEND=1` runs the **dense family** (llama, qwen2, bitnet,
muse-glimmer) on a Vulkan compute device through SPIR-V compute shaders.
The backend now targets **discrete GPUs** — the reference target is the
**Radeon RX 9070 XT (RDNA4)** on the Windows AMD Vulkan driver
(Vulkan SDK **1.4.370.0** line, driver exposes Vulkan 1.3/1.4) — as well as
unified-memory devices (Intel Arc iGPUs/APUs, which the v1 backend was
built for). No ROCm/HIP GPU is required for this path, and no Vulkan SDK is
needed to build (entry points are resolved dynamically, headers vendored).

## Requirements

- A Vulkan 1.1+ loader/driver (1.3 requested when offered). Windows:
  `vulkan-1.dll` from the AMD/Intel/NVIDIA driver (SDK 1.4.370.0 installed
  is fine but not needed to build or run). Linux: Mesa RADV/ANV +
  `libvulkan1`.
- A compute queue and `VK_KHR_push_descriptor` on the chosen device.
  `ROCMINFER_VK_DEVICE=<n>` picks among usable devices (enumeration order
  of the usable ones; default: largest device-local heap — on a desktop
  with both an iGPU and a 9070 XT that selects the 9070 XT).
- Building shaders (only after editing GLSL): `glslangValidator`
  (Vulkan SDK / glslang release; `$GLSLANG_VALIDATOR`, PATH, or
  `tools/glslangValidator`).

At startup the backend prints one diagnostic line, e.g. on a 9070 XT:

```
[rocminfer-vk] AMD Radeon RX 9070 XT | api 1.4.320 (requested 1.3.0) driver ...
| subgroup 64 | discrete | local heap 16304 MiB | coop_matrix ... -> tiled-FMA GEMM/GEMV fallback (prefill/decode)
```

## Memory model (discrete GPUs included)

| Buffer | UMA device | Discrete GPU (9070 XT) |
|---|---|---|
| Weight pool (pinned tensors) | mapped unified memory | **device-local VRAM**, uploaded once through a staging window; never host-read. Chunked into ≤1 GiB allocations when the budget exceeds the driver's single-allocation cap (see below) |
| Activations, KV cache, norms | mapped unified memory | host-visible coherent (BAR/ReBAR) mapping, so host fallback kernels keep working |
| Staging window (32 MiB) | host-visible | host-visible |

Consequences to know:

- Host fallback kernels (unpinned tensors, unsupported types, MoE experts)
  read weights from the GGUF mmap and activations from the mapped buffers,
  exactly as in CPU mode — they never touch the device-local pool.
- Pinned-tensor lookup on the Vulkan path is by **pool offset** (64-bit),
  not host pointer, so pools past 4 GiB address correctly.
- A tensor stays on the GPU path only while it fits the device's probed
  `maxStorageBufferRange` (the old hard-coded 128 MiB cap is only the
  fallback when the driver reports 0).
- KV cache currently lives in the mapped (BAR) allocation. Moving KV to
  device-local memory is future work (attention reads it every token).

## Cooperative matrix: probed, not required

RDNA4 has matrix cores, but `VK_KHR_cooperative_matrix` support varies
wildly by driver (advertised-but-partial shapes, Windows AMD driver
quirks). This backend therefore **does not depend on it**:

- Startup probes the extension, its feature, and its shape list
  (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`). Only a
  subgroup-scoped **16×16×16 FP16×FP16→FP32** shape counts as "usable".
- `ROCMINFER_VK_COOP_MATRIX=off|auto|on` controls policy. Default `auto`
  never enables it on AMD discrete GPUs; `on` records the request. No
  cooperative-matrix kernel ships yet — the extension is **not enabled**
  on the device (enabling a buggy driver feature is how pipelines hang),
  and quantized GEMM/GEMV run the portable paths below on every driver.
- The alternative that ships: prefill uses a **tiled dequantize-to-shared
  FMA GEMM** (`gemm_<type>.comp`, 32×32 tiles, 128-thread workgroups) and
  decode an **element-parallel GEMV** (`gemv_<type>.comp` v2). Neither
  needs any optional extension; subgroup size is probed, never assumed.
- On the RX 9070 XT Windows driver, cooperative-matrix paths crash
  (`amdvlk64.dll` access violation at ubatch ≥ 64, upstream llama.cpp
  issue #32447) — do not enable it there. The decode fast path is
  instead **SDOT4/DP4A integer dot** (`gemv_sdot_*`, probed via
  `shaderIntegerDotProduct`; see Decode below): the practical
  matrix-free alternative on RDNA4.

## 9070 XT on Windows: verified limits (gpuinfo.org report 40974)

From the Vulkan Hardware Database Windows report for this exact card
(driver 2.0.353, API 1.4.315) — the kind of data the LunarG
*AI-Assisted Vulkan* tutorial's GPUInfo MCP idea is meant to surface:

| Limit / property | Windows AMD driver | Implication here |
|---|---|---|
| `maxMemoryAllocationSize` | **2147483648 (2 GiB)** | Weight pool is chunked (≤1 GiB chunks, tensors never span chunks) instead of one giant allocation |
| `maxComputeSharedMemorySize` | 32768 (hardware is 64 KiB; driver under-reports) | Attention tile (17792 B) and GEMM (~8 KiB) fit with margin; probed value gates the host-attention fallback |
| `maxComputeWorkGroupInvocations` | 1024 | GEMM's 128-thread workgroup fits |
| `maxStorageBufferRange` | 4294967295 (4 GiB−1) | Large embeddings/lm heads stay on the GPU path (probed, not the old 128 MiB cap) |
| `subgroupSize` | 64 (RADV/Linux reports 32) | Probed, never assumed by shaders |
| `VK_KHR_cooperative_matrix` | advertised, `cooperativeMatrix=true` | **Still not used**: llama.cpp hits an access violation in `amdvlk64.dll` on this card/driver for coopmat prefill batches ≥64 tokens (ggml-org/llama.cpp#32447); `GGML_VK_DISABLE_COOPMAT=1` is its workaround. Our FMA fallback is the equivalent policy |

## Prefill and decode paths

### Prefill (tokens ≥ threshold, default 8)

`op_linear` dispatches the tiled GEMM. Each workgroup computes a
32-token × 32-row block: weights are dequantized into shared memory once
per (row-block × K-block) and reused by all 32 tokens, instead of v1's
GEMV-per-token loop which re-read **every weight from VRAM for every
token** (weight traffic = tokens × weights — the main prefill bug).
Knobs: `ROCMINFER_VK_PREFILL_GEMM=0` forces GEMV,
`ROCMINFER_VK_GEMM_MIN_TOKENS=<n>` moves the threshold.

### Decode (tokens < threshold)

Default path when the device exposes `shaderIntegerDotProduct` (the
RX 9070 XT does): **integer-dot GEMV (`gemv_sdot_*`)** — activations are
quantized to per-32-element int8 blocks (`act_q8_0`: one float scale +
packed codes), weights expand to int8 codes in-register, and each lane
runs one packed 4-wide integer dot (`dotEXT` → RDNA4 `V_DOT4_I32_I8` /
DP4A) per 4 elements, with the weight-block and activation-block scales
applied in float. This is the cooperative-matrix-free replacement for
the coopmat decode path (which crashes in `amdvlk64.dll` on the 9070 XT
Windows driver at ubatch ≥ 64 — see the cooperative-matrix section).
Available for Q8_0, Q4_0 and the Bonsai/ternary types (`BONSAI.md`);
requires `in_dim % 256 == 0`. `ROCMINFER_VK_SDOT=0` forces the exact
float GEMV below (bit-exact vs the host kernels, useful for A/B).

Float fallback `gemv_*` v2: one 64-lane workgroup per output row
(strided), lanes stride over K **elements** consecutively — a warp
touches ~2 weight cache lines instead of v1's 32 block-strided lines —
with the activation tile staged in shared memory. The whole token records into **one batched command
buffer** (one submit+wait per token, with compute→compute barriers
between dispatches) instead of v1's submit+wait **per op**; on Windows
that submit/WaitForFences round-trip per op was the dominant decode
overhead. `ROCMINFER_VK_BATCH=0` restores per-op synchronous submits for
A/B debugging. Host fallbacks flush the batch before touching mapped
memory and resume it after (see `vk_stream.h`).

### Correctness fixes that came with the port

- **Attention (v1 bug):** each lane owned one position and added only
  `w_p·V[p][d]` into `sacc[d]` for its own `d` subset, so every output
  dimension collected a single position's contribution per 64-tile.
  v2 stages Q in shared memory, tiles K/V coalesced through a padded
  shared tile (32 positions), and sums `w_p·V[p][d]` over the tile per
  dimension. Online-softmax math unchanged. Host fallback when
  `head_dim > 256` or shared memory is below the variant's need
  (17792 B for `head_dim ≤ 128`; the 16-position-tile `attention256`
  variant covers `head_dim ≤ 256` — Qwen3.5/Bonsai — in 18752 B).
- **RoPE (v1 bug):** the global stride was `NumWorkGroups` instead of
  `NumWorkGroups * 64`, so lanes revisited and re-rotated the same
  elements many times. Fixed; every element is rotated exactly once.
- **UMA-only rejection removed:** discrete devices no longer throw at
  startup (see memory model above).
- **>4 GiB pools:** binding offsets are 64-bit end-to-end (descriptor
  offset carries the high bits; shaders index relative to the binding),
  and the pool is chunked when a driver's single-allocation cap (2 GiB on
  Windows AMD) is below the pool budget.
- **API version:** requests min(driver, 1.3) instead of forcing 1.1, and
  probes Float16Int8 / IntegerDotProduct / cooperative-matrix features
  and `maxStorageBufferRange` / `maxMemoryAllocationSize` / subgroup
  properties instead of assuming Intel-iGPU values.

`scripts/vulkan_logic_check.py` mirrors the GEMM/GEMV/attention/RoPE
indexing on the CPU and checks it against naive references (including a
reproduction of the v1 attention bug, which it must distinguish).
Run it after shader changes: `python3 scripts/vulkan_logic_check.py`.

## What runs where

GPU (SPIR-V compute, `src/core/vulkan/shaders/`):

- GEMM (prefill) + GEMV (decode) + dequant for Q4_0, Q5_0, Q5_1, Q8_0,
  Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4, F16, BF16, F32 and the
  Bonsai/ternary family TQ1_0, TQ2_0, Q1_0, PQ1_0, Q2_0, PQ2_0, PQ2_0M,
  PTQ1_0 (`BONSAI.md`) — byte-identical block decode to
  `src/ops/ggml_host.h` (shared `dequant_elem`).
- Integer-dot (DP4A) decode GEMV for Q8_0, Q4_0, TQ1_0, TQ2_0, Q1_0,
  PQ1_0, Q2_0, PQ2_0, PTQ1_0 when probed (see Decode above).
- Embedding dequant gather, RMSNorm (incl. Muse per-head QK norm), RoPE
  (interleaved + half-split), F32 KV scatter, tiled causal GQA attention
  with sliding window (`head_dim ≤ 256`), SiLU / ReLU² FFN activation,
  Muse sigmoid gate, residual adds, logit scale + tanh softcap.
- **qwen35 family** (incl. Prism Bonsai GGUFs): full forward via
  `qwen35d_forward_chunk_vulkan` — linears/norms/RoPE/attention on GPU;
  the GDN causal conv + gated-delta-rule scan and the Hadamard
  sign-rotations run on the host over the mapped buffers (exact mirrors
  of the HIP kernels; prefill-heavy GDN work is therefore CPU-bound for
  now — see `BONSAI.md`).

Host (`ggml_host.h` kernels): MoE routing/experts, QKV/FFN biases,
tensors not pinned in the weight pool, tensors without a shader,
tensors larger than the device SSBO range, and attention with
`head_dim > 256`. Other families throw a clear error.

## Environment knobs (Vulkan)

| Variable | Default | Effect |
|---|---|---|
| `ROCMINFER_VULKAN_BACKEND` | off | Enable the Vulkan backend (dense + qwen35 families) |
| `ROCMINFER_VK_DEVICE` | largest heap | Index among usable Vulkan devices |
| `ROCMINFER_VK_BATCH` | on | Batched command buffer per chunk/token (`0` = per-op submit+wait) |
| `ROCMINFER_VK_PREFILL_GEMM` | on | Tiled GEMM for prefill (`0` = always GEMV) |
| `ROCMINFER_VK_SDOT` | on | Integer-dot (DP4A) decode GEMV when probed (`0` = exact float GEMV) |
| `ROCMINFER_VK_GEMM_MIN_TOKENS` | 8 | Token count at/above which GEMM is used |
| `ROCMINFER_VK_COOP_MATRIX` | auto | `off`/`auto`/`on` cooperative-matrix policy (probed + logged; not enabled — FMA fallback is the shipping path) |

## Rebuilding the shaders

Shader sources are generated by `scripts/gen_vk_shaders.py` into
`src/core/vulkan/shaders/`. After editing, recompile and re-embed:

```sh
python3 scripts/gen_vk_shaders.py
./scripts/build_vulkan_shaders.sh        # PowerShell: scripts/build_vulkan_shaders.ps1
python3 scripts/vulkan_logic_check.py    # CPU-side indexing check
```

This needs `glslangValidator` (`$GLSLANG_VALIDATOR`, PATH, or
`tools/glslangValidator`) and regenerates `src/core/vulkan/spirv/*.spv`
plus `src/core/vulkan/vk_spirv_blobs.h`. Commit all of them.

## Windows quick start (9070 XT)

```powershell
$env:ROCMINFER_VULKAN_BACKEND = "1"
.\build\rocminfer_run.exe 'model-Q4_K_M.gguf' 'prompt' --tokens 32
# force the discrete card if an iGPU is also enumerated:
# $env:ROCMINFER_VK_DEVICE = "1"
# A/B the prefill/decode fixes:
# $env:ROCMINFER_VK_BATCH = "0"; $env:ROCMINFER_VK_PREFILL_GEMM = "0"
```
