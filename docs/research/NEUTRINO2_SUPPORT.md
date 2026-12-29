# Neutrino-2 Model Support

## Current verification status (2026-12-29)

**The supplied packed GGUF is not currently runnable end-to-end on HIP.** A
fresh target-only invocation of `E:\neutrino-2-packed.gguf` with the current
`build-clean-ninja/rocminfer_run.exe` exits during `init_inkling()` with
After removing the padded-vocabulary assumption, a zero-token load probe now
advances past geometry validation and fails at `missing GGUF tensor
'output.weight'`. It still does not enter inference kernels. The packed artifact
has `vocab_size=200058`, `blk.N.attn_{q,k,v,output,gate,rel}.nf_data` plus
rotation metadata instead of dense `attn_*.weight` tensors, and split
`output.nf_q4`, `output.nf_q3`, `output.nf_tail*`, `output.rest`, and
`output.nf_pos` instead of `output.weight`. The runtime still lacks native-bit
attention and split-output HIP dispatch, so the vocabulary change is only a
loader correction, not Neutrino support.

The loader now recognizes the format's canonical `trellis_codebook` name (and
the older `.weight` spelling) and rejects incomplete trellis metadata early.
The GPU trellis batch regression is registered as `ops_trellis_batch` in CTest
and passed on this machine. That validates isolated HIP expert kernels, not the
full packed model. Older packed-model smoke-test notes below are historical and
must not be used as evidence that the currently supplied packed artifact passes
with the current binary. Native-bit HIP kernels, output-tier assembly, and
full-model parity remain required before claiming complete Neutrino support.

Neutrino-2 (Fermion Research) is an Inkling-2-Mini variant: 24 layers, layers
6–17 loop 3 times, 128 experts with 8 active, hybrid full+SWA attention. It uses
the `inkling2_loop` graph family. The currently supplied packed GGUF does not
load end-to-end: its native-bit attention matrices and split output table are
not dispatched by the HIP runtime. The isolated trellis expert HIP test passes,
but that is not evidence that target inference, logits, or speculative decoding
work. A historical short smoke run reported repeated space-token IDs and is not
a correctness pass. The DFlash draft remains disabled because target+draft
verification previously diverged. Full native-bit attention/output, end-to-end
ID parity, SSD streaming, and long-context limits remain unverified.

The packed target's separately supplied `E:\neutrino-2-chat_template.jinja` is
now supported by `rocminfer_run --chat-template-file <path>`; the runner applies
it automatically instead of relying only on GGUF-embedded template data. The
file passed through the real runner with a 5-GiB-class VRAM budget and 4-GiB
host-cache budget. For `Say only hello.`, the templated input reached the
runtime as 39 tokens (the raw text is 4), confirming that the external template
was applied. The four-token smoke output was IDs `220 220 220 220`; token 220's
stored GPT-2 byte-alphabet spelling is `Ġ` (space). That short output therefore
ended before any meaningful answer and does not establish Neutrino output
correctness. Native-bit/trellis numerical validation remains open, and DFlash
must stay disabled until parity and useful acceptance are demonstrated.

## Architecture match

| Neutrino-2 | RocmInfer `inkling2_loop` | Status |
|---|---|---|
| 24 layers | `ink.layers = 24` | ✅ |
| Layers 6–17 loop ×3 | `loop_start=6, loop_end=18, passes=3` | ✅ Exact match |
| 128 experts, 8 active | `experts=128, top_k=8` | ✅ |
| Hybrid full + SWA attention | `full` / `sliding` per layer | ✅ |
| Loop control gates | `ctrl_down/gain/forget[4]` | ✅ |
| Relative position bias | `attn_rel`, `rel_clip` | ✅ |
| Trellis-coded experts (1.34 bpw) | `trellis_mul_mat_id_tb` | ⚠️ Runtime smoke-tested; numerical oracle pending |
| Native-bit attention and output | `nf_data` / `output.nf_*` | ⚠️ Runtime smoke-tested; numerical oracle pending |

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

### Packed version (trellis experts + native-bit attention/head — incomplete)

The packed format (5.2 GB) uses Fermion's trellis codebook compression:
- Experts stored as 4–8 bit tiles decoded via a 65536×4 codebook
- Rotation: W = stored × R^T where R = diag(s)(Q^T ⊗ H)
- Custom `ggml_mul_mat_id_tb` operation in llama.cpp

The expert trellis path, native-bit attention, and split native-bit / trellis/F32
vocabulary head are connected for the user-provided packed GGUF. A short GPU
generation smoke test ran through these paths, but numerical parity against a
trusted reference and broader prompt/shape coverage remain open.

## Draft head (speculative decoding) — implemented, correctness blocked

The supplied draft is a three-layer Eagle3-v2 NF4 draft head with DFlash GGUF
metadata, its own compact token domain (`d2t`), `draft_embd.weight`,
`output.weight`, and per-hidden context-mix matrices. It does not contain
DSpark's `joint_proj.*`, `mask_embd.weight`, or `markov_w1/w2.*` tensors. The
experimental runtime path detected this layout separately, validated its
vocabulary mapping, normalized the four target taps, ran the compact-vocabulary
head, and mapped draft tokens back to target IDs. Sampling requests fail closed
to ordinary target decoding because exact stochastic verification has not been
implemented. Since greedy target parity also failed, the current default detects
the draft metadata and returns before pinning or allocating any draft weights or
workspace. Target-only inference remains active and does not pay a draft memory
or tap overhead.

An earlier target+draft GPU smoke test reached the speculative verifier and
reported a token mismatch at position 3. Diagnostic tracing localized a
difference to the packed trellis expert path, after identical first-visit
attention and matching routes. A temporary experiment that forced one
quantized row to agree at one position failed at the next position and was
removed. The synthetic test below later identified order-dependent atomic
accumulation in the trellis down projection, and the runtime now uses an
ordered reduction. That original model-level mismatch was not reproduced in
the short follow-up below, but it is not enough to establish full-model parity.

Therefore Neutrino Eagle3 draft loading/execution is implemented, but
speculative decoding is not correct, its acceptance is not a performance claim,
and it must not be used to mask target-only baseline performance. The isolated
trellis kernels now have a batch oracle, and the runtime no longer uses an
unordered atomic route reduction. Remaining work is a real-model, per-visit
target-vs-batched forward oracle, then exact generated-ID parity across multiple
prompts/contexts and high measured acceptance before enabling DFlash as a
usable speedup.

### Follow-up DFlash validation (2026-12-29)

After rebuilding the runtime, a short same-prompt comparison was repeated with
the target and draft on E:, the GGUF chat template, context 256, chunk 64,
`--spec 3`, a 6-GiB VRAM budget, and an 8-GiB host budget. In a four-token
single-run comparison, target-only and validation-mode DFlash both emitted
`220 220 17 220`. The old mismatch was therefore not reproduced in this
bounded run; this is not multi-prompt or long-generation parity evidence.

The diagnostic compared host and GPU argmax for each target row; all IDs
matched. Three speculative batches accepted zero draft tokens (0/3, 0/2, and
0/1 proposals at the reported positions). The non-debug single-run decode
rates were 1.56 tok/s target-only and 0.72 tok/s with DFlash. These are tiny,
noisy samples, not a benchmark, but show no benefit here. The default remains
fail-closed; DFlash is not approved for normal inference. Diagnostic controls
are `ROCMINFER_RDNA2_LOGIT_LOG`, `ROCMINFER_RDNA2_ARGMAX_COMPARE`,
`ROCMINFER_RDNA2_SPEC_LOG`, and the explicit
`ROCMINFER_RDNA2_NEUTRINO_DFLASH_VALIDATE` opt-in.

### GPU operator batch-invariance check (2026-12-29)

Added `ops_trellis_batch`, a GPU regression that evaluates identical packed
trellis rows alone and in a multi-token batch. It covers shared-input gate/up
(2304 columns) and per-route down (1152 columns, eight routes). Direct route
outputs matched exactly. The old fused `atomicAdd` scatter differed by
`0.015625` and `0.00390625` absolute in those synthetic cases, depending on
batch size. The runtime now writes per-route outputs and uses a small HIP
reduction that sums routes in fixed order; its results match the CPU ordered
reference exactly. This removes an observed source of batch-scheduling
dependence, but does **not** establish full-model batch-invariance: routing,
real quantized weights, recurrent history, attention state, and loop visits
remain outside the synthetic test. The saved full-model mismatch remains open,
so Neutrino DFlash remains disabled by default. A
post-patch target-only `Hello.` run with context 256, chunk 64, 6-GiB VRAM and
8-GiB host-cache budgets completed twice with identical generated IDs
(`220 1377` repeated four times; 1.2 prefill / 1.56 decode tok/s in each short
run). This is repeatability evidence only; the IDs differ from an older saved
probe whose exact seed/command is not recorded, so it is not accepted as
before/after parity.

Current status:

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

These settings detect the draft metadata but leave speculative decoding disabled
and do not reserve draft VRAM until the target-only parity requirement above is
met. The reference project reports performance on its own supported setup;
those figures are not RocmInfer results and are not used as acceptance or speed
claims here.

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

The runner exposes the same sampling controls for reproducible GPU checks:

```powershell
rocminfer_run.exe E:\neutrino-2-packed.gguf "Say only hello." `
  --chat-template-file E:\neutrino-2-chat_template.jinja `
  --temperature 0.6 --top-p 0.9 --rng-seed 1 --tokens 32
```

The runner CLI was built with these flags. A sampling-mode Neutrino run remains
pending because the preflight currently sees low but persistent GPU activity
from the ChatGPT app and Desktop Window Manager; those processes were left
untouched. The stochastic sampler was extracted into a GPU-independent helper;
its CPU regression covers greedy fallback, top-k/top-p filtering, and seeded
repeatability (`runtime_sampler` passed). This validates sampler mechanics but
not model quality or GPU-side logits.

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

### Expert-path integration (present; full-model validation pending)

The trellis kernels are wired into the inkling2_loop MoE expert forward path:

1. **GGUF loader** (`src/families/inkling2/forward.cpp`): detects trellis-coded
   expert tensors during layer init (`ffn_gate_up_exps.tb_data`,
   `ffn_gate_up_exps.tb_index`, `ffn_gate_up_exps.tb_scale`,
   `ffn_down_exps.tb_scale`, `trellis_codebook` (or legacy
   `trellis_codebook.weight`), rotation params).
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

The packed file is about 5.2 GB on disk and avoids expanding the expert bank in
system RAM. Actual peak VRAM, streaming behavior, generation correctness, and
fit on a 12 GB card must still be measured on the complete packed path.

## References

- [neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan) — llama.cpp patches + converter
- [FORMAT.md](https://github.com/danslo/neutrino2-vulkan/blob/main/FORMAT.md) — weight format spec
- [Neutrino-2 research](https://www.fermionresearch.com/research/neutrino-2/) — model page
- Fermion draft head: [HuggingFace](https://huggingface.co/FermionResearch/Neutrino-2-Draft)
- [veltra-public](https://github.com/MrRetslav/veltra-public) — CPU engine for Qwen3 MoE (AVX2 kernels)
