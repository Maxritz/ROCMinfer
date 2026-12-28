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
| Trellis-coded experts (1.34 bpw) | — | ❌ Packed format needs trellis kernel |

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

### Packed version (trellis code, 1.34 bpw — not yet supported)

The packed format (5.2 GB) uses Fermion's trellis codebook compression:
- Experts stored as 4–8 bit tiles decoded via a 65536×4 codebook
- Rotation: W = stored × R^T where R = diag(s)(Q^T ⊗ H)
- Custom `ggml_mul_mat_id_tb` operation in llama.cpp

This requires a HIP trellis decoder kernel (`trellis_decode_f32`) + rotated-input
quantization. **Future work** — see §Trellis kernel design below.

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

## Trellis kernel design (future — packed format)

To support the 5.2 GB packed model, implement:

1. **`trellis_decode_f32`** HIP kernel: given a tile (18·r bytes for rate r=4..8),
   decode 576 weights using the scramble + 1024-entry codebook lookup:
   ```
   m = state; m ^= m>>8; m *= 0x88B5; m ^= m>>7; m *= 0xDB2D; m ^= m>>9;
   entry = lut[m & 0x3FF]; rotate = (m>>14)&3; signflip = (m>>10)&0xF;
   weights = rotate_signflip(entry / 36);
   ```
   Output: 576 floats per tile, × alpha[row] scale.

2. **`hadamard_rotate_input`** kernel: apply R^T to the input vector before the
   trellis matmul (W·x = stored·(R^T·x)). R = diag(s)(Q^T ⊗ H) where H is the
   normalized Sylvester-Hadamard matrix, Q a small 9×9 orthogonal matrix.

3. **GGUF tensor loading**: read `tb_data` (I32 tiles), `tb_index` (I32[128,2]
   per-expert offset+rate), `tb_scale` (F32[128,2304] alpha/36), `tb_rot_sign`
   and `tb_rot_q` (F32 rotation params), `trellis_codebook` (I32[1024]).

4. **Fused expert matmul**: `trellis_moe_matmul_f32` — for each routed token,
   look up its expert's tiles, decode on-the-fly, and multiply. Group tokens by
   expert (as the Vulkan shader does) so a decoded row serves up to 32 tokens.

This is substantial (the neutrino2-vulkan repo's patches total ~14 files) but
would cut VRAM from 18.6 GB → 5.2 GB, making Neutrino-2 fit comfortably in 12 GB.

## References

- [neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan) — llama.cpp patches + converter
- [FORMAT.md](https://github.com/danslo/neutrino2-vulkan/blob/main/FORMAT.md) — weight format spec
- [Neutrino-2 research](https://www.fermionresearch.com/research/neutrino-2/) — model page
- Fermion draft head: [HuggingFace](https://huggingface.co/FermionResearch/Neutrino-2-Draft)
