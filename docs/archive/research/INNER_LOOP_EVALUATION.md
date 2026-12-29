# Inner Loop Inference: Deep Dive + Implementation

**Date:** 2026-12-27
**Papers evaluated:**
1. Inner Loop Inference for Pretrained Transformers (arXiv:2602.14759)
2. One Model to Loop Them All: Elastic Latent Recurrence (arXiv:2610.12582)
3. Sparse Layers are Critical to Scaling Looped Language Models (arXiv:2605.09165)
4. UpLoop: Upcycling Large Language Models with Gated Loop (arXiv:2610.25004)

---

## 1. What the papers say

### Paper 1: Inner Loop Inference (training-free, frozen models)

**Core idea:** Transformer depth = number of refinement steps on a shared latent
state. Residual connections propagate the hidden state through the network, and
each layer incrementally refines it. If depth = refinement steps, we can add
more refinement steps at inference time by re-applying a selected block range.

**Method:** Choose start layer `s`, end layer `e`, repetitions `R`. Forward
through layers 0..s-1 normally, loop layers s..e-1 R times, then continue
through layers e..L-1.

**Regularization is critical.** Naive looping (just re-applying blocks)
degrades performance — the activations drift away from the distribution the
model was trained on. Three regularization methods:
- **Uniform** (best, most stable): `h_hat = (1/(t+1)) * sum(h(0)..h(t))`
- **Moving average**: `h_hat = eta * h(0) + (1-eta) * h(t)`
- **Auto-align**: softmax-weighted by alignment with baseline

**Layer selection:** The best loop region is consistently ~40-60% of network
depth (middle layers). This matches the mechanistic interpretability finding
that middle layers act as "refinement layers."

**Results:** Modest but consistent accuracy improvements (0.5-1% on most
benchmarks). Gemma 2 (pre+post-norm) benefits more than Llama 3 (pre-norm only).
GSM8K (math reasoning) shows the largest gains: 25.0→26.0% on Gemma-2B.

**Key for us:** This is the only paper that works on **frozen pretrained models
without any training**. It's directly implementable as an inference-time feature.

### Paper 2: ELR (training recipe for looped models)

**Core idea:** Train looped models that don't pay a "one-loop tax" — at one
loop, they match a non-looped baseline; each additional loop adds accuracy.

**Adaptive-delta update:** `s_i = s_{i-1} + beta_i * (r_i - s_{i-1})` where
beta is a learned per-token, per-channel gate. This is a gated step along the
proposed change, not a full replacement.

**Cross-loop route replay for MoE:** Evaluate the router once on the first
loop, reuse expert assignments on later loops → 11.7% speedup with no accuracy
change. This is a speed optimization, not an accuracy one.

**Last-loop KV caching:** Keep only the last loop's attention KV cache → KV
memory stays at one-loop level while retaining most of the gain.

**Key for us:** The cross-loop route replay and last-loop KV caching are
directly applicable to our MoE streaming engine. Our implementation already
uses last-loop KV (the KV cache is overwritten naturally when re-processing
layers). Route replay is a future speed optimization.

### Paper 3: Sparse Layers (why MoE + looping = better)

**Core finding:** Looped-MoE models scale better than looped dense models
because **routing divergence** between loops recovers expressivity. Different
experts are activated on each pass through the same shared layers.

**Early exits at loop boundaries** are superior exit points — more tokens
reach near-final predictions after the first loop's final layers.

**Key for us:** When looping MoE layers, the router should be **re-evaluated
on each loop** (not replayed). This is the default behavior in our
implementation — the `linear(*w.ffn_gate_inp, ...)` router call runs again
on each loop pass, potentially selecting different experts. This is critical
for expressivity.

### Paper 4: UpLoop (post-training upcycling with gates)

**Core idea:** Convert a pretrained non-looped LLM into a looped one via SFT.
Uses **layer-wise loop** (each selected layer loops locally, not whole-model
or block-wise) to preserve the pretrained depth hierarchy.

**Gated residual writes:** Later loops use learned hidden-wise gates on
attention and MLP residual branches: `h = h + g * Attn(h)` where g is a
per-channel gate vector. This breaks the "R=2 ceiling" — R=3 gives +6.17%,
R=4 still improves.

**Key for us:** UpLoop requires training (SFT), so it's not directly
implementable as a training-free feature. But the layer-wise loop concept and
the gating idea inform our implementation: the regularization in our inner
loop acts as a simplified gate (blending the loop output with the baseline).

---

## 2. What we implemented

### Training-free inner loop inference (Paper 1, arXiv:2602.14759)

**Env vars:**
- `ROCMINFER_RDNA2_INNER_LOOP=R` — number of block applications (0=disabled,
  1=single pass with regularization, 2=one extra loop, 3=two extra loops).
  The paper recommends R=3.
- `ROCMINFER_RDNA2_LOOP_START=s` — first looped layer (default: 40% of layers)
- `ROCMINFER_RDNA2_LOOP_END=e` — layer after the loop (default: 60% of layers)
- `ROCMINFER_RDNA2_LOOP_REG=uniform|moving_avg|none` — regularization method
  (default: uniform, the paper's best)
- `ROCMINFER_RDNA2_LOOP_ETA=0.3` — blend factor for moving_avg

**How it works:**
1. Layers 0..s-1 execute normally
2. At layer s: save baseline h(0) (D2D copy of hidden state)
3. For each application t=1..R:
   a. Execute layers s..e-1 (router re-evaluated each pass for MoE expressivity)
   b. Apply regularization: `x = alpha * x + beta * h(0)`
      - Uniform: alpha=t/(t+1), beta=1/(t+1)
      - Moving avg: alpha=1-eta, beta=eta
4. Layers e..L-1 execute with the regularized state

**MoE-specific behavior (from Papers 2+3):**
- Router is re-evaluated on each loop → different experts may be selected
  (routing divergence recovers expressivity, per Paper 3)
- KV cache is overwritten naturally on each loop (last-loop KV, per Paper 2)
- Expert cache: if different experts are selected on later loops, they may
  cause cache misses. Use `--expert-warmup` to pre-warm a broader set.

**Safety:** Env-gated, default off (R=0). Cannot affect inference when disabled.
The router remains authoritative — the loop only re-applies existing layers, it
never substitutes or skips routing.

**Known limitation:** For GDN recurrent layers (qwen35moe), the recurrent state
is modified in-place on each loop. This could cause divergence for recurrent
models. Standard attention models (qwen3moe, deepseek, etc.) are safe — the KV
cache is simply overwritten. Test with `ROCMINFER_RDNA2_MOE_DEBUG` to check for
NaN/inf.

**Kernel:** Added `lerp_inplace_f32(dst, src, n, alpha, beta, stream)` —
computes `dst = alpha * dst + beta * src` in place. This is the regularization
blend operation.

**Files:**
- `src/ops/ggml_ops.hip` — `lerp_inplace_kernel` + `lerp_inplace_f32` wrapper
- `src/ops/ggml_kernels.h` — declaration
- `src/runtime/gguf_runtime_impl.h` — loop config parsing, baseline buffer,
  while-loop modification in `qwen35moe_forward_chunk`

### Can a small model do better error correction?

**Yes, theoretically.** The Inner Loop paper shows that looping adds "continued
semantic refinement" and "occasional self-correction." The latent trajectory
analysis shows that looping shifts the representation slightly, which can
change relative logit margins — enough to flip a wrong prediction to correct.

For error correction specifically:
- A small model (e.g., Qwen3-1.7B) with R=3 looping at 40-60% layer range
  gains effective depth without more parameters
- The regularization keeps the trajectory stable (no divergence)
- The MoE routing divergence (if the model is MoE) adds expressivity on each loop

**The test cycle the user wants** can be implemented as:
1. Run a prompt with no loop (baseline)
2. Run the same prompt with R=2, R=3 at 40-60%
3. Check for divergence (NaN/inf → AIRS error)
4. Compare logit distributions (IVAC)
5. Select the configuration that doesn't diverge and shows the most logit change
6. Persist to the adaptive profile

This autotune mode is a natural next step — the adaptive engine already has
the infrastructure (IVAC for comparison, AIRS for divergence detection, MIP for
persistence).

---

## 2a. The test cycle (autotune)

The user asked for "a test cycle where it can do some test and then select the
right layers to loop." This is implemented as `autotune_inner_loop()`:

1. **Baseline run:** Forward a calibration prompt with no loop (R=0), capture
   logits for the last token.
2. **Candidate sweep:** Try (start, end, R) configs at 30-70% of layer depth,
   R=2 and R=3. For each:
   - Reset state, forward the calibration tokens, capture logits.
   - Check for NaN/inf → reject (report to AIRS).
   - Score: L1 divergence from baseline (more change = more refinement).
   - Reject scores ≥ 1.0 (pathological shifts).
3. **Select:** Pick the config with the highest score that didn't diverge.
4. **Apply:** Set it as the active loop config (overrides env vars).
5. **Persist:** Store in the adaptive MIP metadata, publish a
   `LoopAutotuneCompleted` event.

**Trigger:** `ROCMINFER_RDNA2_LOOP_AUTOTUNE=1` — runs once on the first
`generate_tokens` call, using the first 64 tokens of the prompt as calibration.

**Manual API:** `engine.autotune_inner_loop(calib_ids)` or
`engine.set_inner_loop(R, start, end)`.

**Debug:** `ROCMINFER_RDNA2_LOOP_DEBUG=1` prints each candidate's score.

## 2b. Model family coverage

The inner loop is implemented for:
- **qwen3moe** (standard attention + MoE) — the most common path
- **qwen35moe** (GDN recurrent + MoE) — has a known limitation: recurrent state
  is modified in-place on each loop. Test with `ROCMINFER_RDNA2_MOE_DEBUG`.

Other families (dense, deepseek2, qwen4exp, gemma4, etc.) can be added with the
same pattern: convert the `for (int l = 0; l < N; ++l)` to a `while` loop, save
h(0) at the loop boundary, apply `lerp_inplace_f32` after each application, and
jump back to the loop start.



| Technique | Paper | Why deferred |
|---|---|---|
| Adaptive-delta gate | ELR | Requires training the gate parameters |
| Loop conditioning | ELR | Requires training conditioning heads |
| UpLoop gated residual writes | UpLoop | Requires SFT on gate vectors |
| Cross-loop route replay | ELR | Speed optimization, implementable but needs testing |
| Early exit at loop boundaries | Sparse Layers | Needs confidence calibration |

The training-free inner loop (Paper 1) is the only technique implementable
without model training. It's what we built.
