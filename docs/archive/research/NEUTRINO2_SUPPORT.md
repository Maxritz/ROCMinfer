# Neutrino-2 Model Support

Neutrino-2 (Fermion Research) is an Inkling-2-Mini variant: 24 layers, layers
6–17 loop 3 times, 128 experts with 8 active, hybrid full+SWA attention. It is
**natively supported** by RocmInfer's existing `inkling2_loop` family — no new
architecture code needed.

## Architecture match

| Neutrino-2 | RocmInfer `inkling2_loop` | Status |
|---|---|---|
| 24 layers | `ink.layers = 24` | ✅ |
| Layers 6–17 loop ×3 | `loop_start=6, loop_end=18, passes=3` | ✅ Exact match |
| 128 experts, 8 active | `experts=128, top_k=8` | ✅ |
| Hybrid full + SWA attention | `full` / `sliding` per layer | ✅ |
| Loop control gates | `ctrl_down/gain/forget[4]` | ✅ |
| Relative position bias | `attn_rel`, `rel_clip` | ✅ |
| Trellis-coded experts (1.34 bpw) | `trellis_decode_tile_host` / `trellis_mul_mat_id_tb` | ✅ Kernels implemented (integration pending) |

## Loading the model

### Dense version (works today)

The neutrino2-vulkan converter's `dense` mode unpacks to standard GGUF quants
(Q8_0 attention/output, Q5 expert weights, 18.6 GB). This loads directly:

```cpp
EngineOptions opts;
opts.model_path = "neutrino-2-dense.gguf";
Rdna2Engine engine(std::move(opts));
```

Or via env:
```bash
ROCMINFER_RDNA2_MODEL=neutrino-2-dense.gguf
```

No code changes required — the `inkling2_loop` architecture is auto-detected
from the GGUF metadata.

### Packed version (trellis code, 1.34 bpw — kernels implemented, integration pending)

The packed format (5.2 GB) uses Fermion's trellis codebook compression:
- Experts stored as 4–8 bit tiles decoded via a 65536×4 codebook
- Rotation: W = stored × R^T where R = diag(s)(Q^T ⊗ H)
- Custom `ggml_mul_mat_id_tb` operation in llama.cpp

The trellis decode + matmul kernels are now implemented for both HIP and CPU
(see §Trellis kernel design below). Integration into the inkling2_loop forward
path is pending.

## Draft head (speculative decoding) — likely works, needs verification

Neutrino-2's draft head is a 3-layer transformer that reads **4 states per
token**: the output after each of the 3 loop passes + the final output. It
predicts the next 3 tokens, which the target verifies in one batched forward.

RocmInfer's DSpark infrastructure implements this exact tap mechanism:
- `InkDs::target_visits` — which visits (loop passes) to tap
- `InkDs::tap_after` — maps each visit to a tap slot
- `InkDs::tap_ptrs[8]` — device pointers to the captured states
- At line ~17482 of `gguf_runtime_impl.h`, the inkling2 forward path captures
  each loop pass's output into `tap_ptrs[]` for the drafter to read

**However**, RocmInfer's DSpark loader (`prepare_inkling_dspark()`) has specific
requirements that the converted draft head GGUF must meet:
- `general.architecture` must be `dflash`
- No `dspark_fuse.weight` tensor (old layout)
- No `sample_from_anchor`, no confidence heads
- `markov_rank` must be 256
- Drafter geometry must match the target's visits

The neutrino2-vulkan converter (`convert-draft`) produces a llama.cpp-compatible
GGUF. If it sets `general.architecture=dflash` and the required metadata, it loads
directly. **This needs verification** — test by loading the converted draft GGUF
and checking for the DSpark validation errors above.

To load (if compatible):

```cpp
EngineOptions opts;
opts.model_path = "neutrino-2-dense.gguf";
opts.mtp_model_path = "neutrino-2-draft.gguf";  // converted draft head
opts.mtp_draft_tokens = 3;                       // predict next 3 tokens
Rdna2Engine engine(std::move(opts));
```

Or via env:
```bash
ROCMINFER_RDNA2_MODEL=neutrino-2-dense.gguf
ROCMINFER_RDNA2_MTP_FILE=neutrino-2-draft.gguf
ROCMINFER_RDNA2_MTP_TOKENS=3
```

The drafter takes ~1.1 GB VRAM and makes prompt processing ~5% slower, but
boosts decode throughput significantly (74→95 tok/s chat, 51→90 tok/s after
33k-token prompt on Strix Halo per neutrino2-vulkan benchmarks).

## Sampling for Neutrino

Neutrino-2's recommended settings use temperature sampling (0.6 chat, 0.4 agent).
RocmInfer now supports this via GenerationOptions:

```cpp
GenerationOptions go;
go.temperature = 0.6f;   // 0 = greedy, >0 = sample
go.top_p = 0.9f;         // nucleus cutoff
go.top_k = 0;            // 0 = no top-k limit
go.max_new_tokens = 512;
auto result = engine.generate_text("Hello!", go);
```

## Trellis kernel design

To support the 5.2 GB packed model, the trellis decode kernels are now
**implemented** (both HIP and CPU/host). They are ported from the
neutrino2-vulkan Vulkan shaders and llama.cpp CPU reference.

### Implementation (complete)

**CPU/host kernels** (`src/ops/ggml_host.h`):
- `trellis_decode_tile_host()` — decodes 576 weights from a tile using the
  scramble (`m ^= m>>8; m *= 0x88B5; m ^= m>>7; m *= 0xDB2D; m ^= m>>9`) +
  1024-entry codebook lookup (4 int8 values per entry, with rotation and
  sign flip). Matches `ggml_tb_decode_tile` from the reference.
- `trellis_rotate_host()` — applies R^T = (Q^T ⊗ H)(sign ⊙ x) rotation.
  Hadamard transform (radix-2 butterflies) + Q matrix multiply.
- `trellis_moe_matmul_host()` — full MoE matmul: rotate all inputs → group
  tokens by expert → decode tile rows → dot product → scale by alpha.

**HIP kernels** (`src/ops/ggml_ops.hip`, declarations in `src/ops/ggml_kernels.h`):
- `trellis_rotate_quant_f32()` — rotates input and quantizes to int8 with
  one scale per 576-element tile. Template-specialized for (2304,9),
  (1152,9), (3072,3) column/Q combinations.
- `trellis_mul_mat_id_tb()` — decodes expert tiles on-the-fly and multiplies
  with pre-rotated int8 inputs. One workgroup per (row, expert-group).
  Uses manual DP4A (4×int8 dot product).

### Integration (implemented)

The trellis kernels are wired into the inkling2_loop MoE expert forward path:

1. **GGUF loader** (`src/families/inkling2/forward.cpp`): detects trellis-coded
   expert tensors during layer init (`ffn_gate_up_exps.tb_data`,
   `ffn_gate_up_exps.tb_index`, `ffn_gate_up_exps.tb_scale`,
   `ffn_down_exps.tb_scale`, `trellis_codebook.weight`, rotation params).
   Trellis metadata is pinned to VRAM via `cache->pin_tensor()` at init.
   Trellis layers are excluded from the WeightCache expert management (their
   tile data is always resident).

2. **GPU dispatch** (`src/runtime/gguf_runtime_impl.h`): when `w.trellis_experts`
   is set, the expert forward path runs:
   - `trellis_rotate_quant_f32` — rotate + quantize ffn_normed to int8 (shared
     per-token, one rotated vector per token)
   - `trellis_mul_mat_id_tb` (shared_input=true) — gate_up matmul with on-the-fly
     tile decode + int8 DP4A → `[T, TOPK, 2*EF]`
   - `situ_mul_f32` — SiLU(gate) × up activation → `[T, TOPK, EF]`
   - `trellis_rotate_quant_f32` — rotate + quantize activation (per-route)
   - `trellis_mul_mat_id_tb` (shared_input=false) — down matmul → `[T, TOPK, H]`
   - `moe_scatter_add_f32` — weighted accumulation → `ink_moe_out [T, H]`

3. **CPU fallback** (`src/runtime/gguf_runtime_impl.h`): when
   `ROCMINFER_CPU_BACKEND=1`, the same pipeline runs on host via
   `trellis_moe_matmul_host` (float dot products, AVX2-accelerated).

4. **Stride fix**: `trellis_mul_mat_id_tb` host wrapper now supports
   `shared_input` mode — gate_up uses `y_stride_used=0` (all routes share one
   rotated input per token), down uses `y_stride_used=y_per_token` (per-route
   activation). Output is always `[T, TOPK, n_rows]`.

This cuts VRAM from 18.6 GB → 5.2 GB, making Neutrino-2 fit in 12 GB.

## References

- [neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan) — llama.cpp patches + converter
- [FORMAT.md](https://github.com/danslo/neutrino2-vulkan/blob/main/FORMAT.md) — weight format spec
- [Neutrino-2 research](https://www.fermionresearch.com/research/neutrino-2/) — model page
- Fermion draft head: [HuggingFace](https://huggingface.co/FermionResearch/Neutrino-2-Draft)
- [veltra-public](https://github.com/MrRetslav/veltra-public) — CPU engine for Qwen3 MoE (AVX2 kernels)
