# Bonsai / ternary formats

Support for PrismML Bonsai (and related ternary) GGUF types across all
three backends (host, HIP, Vulkan), plus the Hadamard rotation handling
the rotated artifacts require — without it the output is gibberish.

## Stored types

| Type id | Name    | Elems/block | Bytes/block | Value encoding | Vulkan |
|--------|---------|-------------|-------------|----------------|--------|
| 34     | TQ1_0   | 256         | 54          | trits {-1,0,1}·d, rescaled base-3 bytes, `d` at byte 52 | GEMM/GEMV/SDOT |
| 35     | TQ2_0   | 256         | 66          | 2-bit codes {0,1,2}→{-1,0,1}·d, `d` at byte 64 | GEMM/GEMV/SDOT |
| 41     | Q1_0    | 128         | 18          | sign bit ±d, `d` first | GEMM/GEMV/SDOT |
| 42     | Q2_0    | 64          | 18          | 2-bit codes {0,1,2,3}→{-1,0,1,2}·d, `d` first | GEMM/GEMV/SDOT |
| 142    | PQ2_0   | 128         | 34          | same codes as Q2_0, group-128 packing | GEMM/GEMV/SDOT |
| 143    | PTQ1_0  | 128         | 28          | trits, rescaled base-3, `d` at byte 26 | GEMM/GEMV/SDOT |
| 144    | PQ1_0   | 64          | 10          | sign bit ±d, `d` first | GEMM/GEMV/SDOT |
| 145    | PQ2_0M  | 128         | 36          | affine m + code·d (KV-cache variant) | GEMM/GEMV (host-dequant fallback ok) |

Trit packing (TQ1_0/PTQ1_0) is the gguf-py rescaled form: digit
`((S·3^k) & 0xFF)·3 >> 8` for stored byte `S = (P·256+242)//243` where
`P = Σ code_j·[81,27,9,3,1][j]`. A naive base-3 byte does **not** decode
with this trick — the rescale is load-bearing. Reference:
`gguf-py/gguf/quants.py` (`quantize/dequantize_{tq1_0,ptq1_0}`); CPU
parity: `src/ops/ggml_host.h`, HIP: `src/ops/ggml_quant.cuh`,
Vulkan: `DEQUANT_PERELEM`/`SDOT_DECODE` in `scripts/gen_vk_shaders.py`.
Validated pack→decode round-trips in `scripts/vulkan_logic_check.py`
and against the host decoder (0 mismatches).

Formats notes (PrismML Bonsai-demo `MODEL-FORMATS.md`): official Q2_0
(group-64) and fork PQ2_0 (group-128) are different packings under
different type ids; legacy group-128 files stored as type 42 are
deprecated and must not be read as official Q2_0.

## Rotated artifacts (Hadamard)

Prism "rotated" GGUFs fold a sign/Hadamard rotation into the weights;
the runtime must rotate activations around every matmul
(`prism.hadamard.*` metadata). Two generations exist and both are
supported by the generic qwen35 path:

| Generation | `block_size` | `sign_widths` | Sign tables |
|------------|--------------|---------------|-------------|
| Bonsai-2B (registered file) | 512 | `[hidden, inter]` | 2 — GDN-V aliases the hidden table (GDN_V == Q == hidden there) |
| Block-1024 Prism qwen35 | 1024 | `[hidden, gdn_v, inter]` | 3 |

Transform per segment: forward `H/sqrt(block) · (signs ⊙ x)`, inverse
`signs ⊙ (H/sqrt(block) · x)` (embedding lookup only). HIP kernel:
`ops::qwen4::hadamard_f32(..., block, ...)`.

Which engine runs a Bonsai-2B file:

- **HIP (default):** the byte-exact registered engine
  (`GgufQwen35Model`, `src/runtime/engine.cpp` gate) with its fused
  rotate producers.
- **Vulkan:** the registered engine is bypassed (the gate checks
  `vulkan_backend_enabled()`) and the same file runs through the
  generic qwen35 Vulkan forward, which accepts the block-512 two-table
  form. Expected quality: mathematically identical rotations; the
  generic path computes in F32 throughout instead of the registered
  engine's BF16 fused kernels, so logits can differ in low bits from
  the HIP registered run — both are "correct" within their numeric
  paths.
- **CPU backend:** no qwen35 forward (throws) — use HIP or Vulkan.

## Speculative / MTP

`-mtp` Bonsai files carry a one-layer MTP draft head
(`qwen35.nextn_predict_layers`). The generic runtime parses `nextn`
and excludes the MTP block from the main layer count; draft-head
speculative verification for qwen35 is **not wired up** in the generic
runtime yet, so `-mtp` files run as plain models (head inert). The
Bonsai-demo enables MTP by default on CUDA/ROCm and leaves it off on
Vulkan/CPU — matching this behavior.

## Vulkan notes

- `qwen35d_forward_chunk_vulkan` mirrors the HIP forward op-for-op:
  linears (GEMM prefill / SDOT4+GEMV decode), RMSNorm, RoPE and
  attention (`attention256`, head_dim ≤ 256) on GPU; GDN conv/scan and
  Hadamard rotations on the host over mapped buffers (exact mirrors of
  `gdn_prep_kernel`/`gdn_recurrent_norm_kernel`/`hadamard_f32_kernel`;
  see `q35d_*_host` in `gguf_runtime_impl.h`). Serial-vs-chunkwise
  cross-check in `scripts/vulkan_logic_check.py`.
- Known cost: GDN scan is CPU-bound, so long prefills are slower than
  the HIP path (decode is unaffected in practice). A GPU GDN port can
  replace the host mirrors without changing semantics.
- The ROT4 KV-cache mode (`ROCMINFER_RDNA2_KV_ROT*`) is not supported
  on the Vulkan q35d path and raises a clear error; the Vulkan path
  uses its own F32 KV caches.
- KV cache is BAR-mapped host memory on discrete GPUs (not
  VRAM-resident) — same as the dense Vulkan path.
