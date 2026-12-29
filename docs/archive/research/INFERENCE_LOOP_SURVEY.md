# Inference-Time Looping & Recursive Refinement — Paper Survey

Survey of 11 papers on test-time looping / recursive refinement, evaluated for
applicability to RocmInfer (RX 6700 Xt, gfx1031, frozen pretrained models,
HIP/C++ runtime, no training pipeline).

## Quick-reference table

| Paper | arXiv | Training? | Mechanism | Implementable? |
|---|---|---|---|---|
| Inner Loop Inference | 2602.14759 | **No** | Middle-block repeat + hidden-state interpolation | ✅ Done (qwen3moe/qwen35moe) |
| GAR | 2610.16427 | **No** | Resample answer state when halting head rejects | ✅ Approximated (per-token gate) |
| Recursive Self-Aggregation | 2509.26626 | Optional | Token-space: merge pools of reasoning chains | ⏳ Engine-layer, future |
| TaH2 | 2609.35748 | Yes | Learned iteration decider → per-token depth | ✅ Approximated (confidence gate) |
| InfiLoop | 2610.11570 | Yes | Loop-native attention residuals, 20k+ iters | ❌ Architecture change |
| GRAM | 2605.19376 | Yes | Variational stochastic recursion | ❌ Training needed |
| SMELT | 2609.01343 | Train-time | MoE middle-50% loop twice, ½ residual scale | ✅ Validates our design |
| Looped MoE Scaling | 2609.40316 | Train-time | Recurrence × sparsity compounding | ✅ Validates MoE loop |
| PLT | 2510.24824 | Yes | Parallel loop iterations across tokens | ⏳ Future optimization |
| Survey | 2611.35712 | — | Taxonomy of looped architectures | Reference |
| UpLoop | 2610.25004 | SFT | Layer-wise gated loops | ✅ Evaluated separately |

## Deep-dives (fetched)

### GAR — Gated Answer Resampling (arXiv:2610.16427)
**Training-free.** Studies Tiny Recursive Models (TRM) with an answer state **y**
(decoded) and reasoning state **z** (hidden). Key finding: **the answer state
carries the failure.** Resampling y (filling non-fixed cells with fresh Gaussian
noise, restart from initial state) recovers more failures than perturbing z.
Uses the model's own halting head to reject bad grids and trigger retries (≤64).
TRM Sudoku-Extreme: 85.9% → 99.4%. No training, no hyperparameter search.

**RocmInfer adaptation:** Standard LLMs have no halting head, but the analog is
**logit confidence**. When the model's max-softmax probability is low (uncertain),
the token is "rejected" → trigger the inner loop for refinement. This is the
basis of our per-token adaptive loop gate. The "restart from initial state with
perturbation" maps to the lerp regularization blending toward the baseline h(0).

### TaH2 — Adaptive Looped Transformers (arXiv:2609.35748)
**Needs post-training** (learned iteration decider via lookahead depth
supervision). Key insight: **"many tokens do not benefit from extra iterations."**
Fixed-depth looping wastes compute on easy tokens. TaH2 learns which tokens
benefit and allocates depth accordingly. AIME accuracy-compute slope +53% over
non-looped baseline. Gain grows with depth ceiling: +2.8 (M=2) → +3.9 (M=8).

**RocmInfer adaptation:** We can't train a decider, but the core idea — per-token
adaptive depth — is approximated with a **confidence heuristic**: easy tokens
(high max-softmax) skip the loop (R=0), hard tokens (low confidence) get the
autotuned R. This captures TaH2's compute-efficiency win without training.

### SMELT — Compute-Matched MoE Looped Transformers (arXiv:2609.01343)
**Training-time recipe** but the mechanistic findings validate our design:
1. Loop the **middle 50%** of layers twice — matches our 40-60% default.
2. Scale looped residuals by **½** — matches our uniform regularization
   (alpha=t/(t+1), which converges to ~½ for R=2).
3. MoE is essential for compute-matching — decouples parameters from FLOPs.
4. **Mechanistic finding: the second visit reduces the attention sink** and
   redirects mass toward content-relevant tokens. This explains why MoE looping
   works — routing divergence + attention sink mitigation.

**RocmInfer implication:** Our qwen3moe/qwen35moe loop is architecturally sound.
The attention-sink finding suggests future work: explicit sink-token mitigation
during looping.

## Implementation: per-token adaptive looping

Combines TaH2 (per-token depth) + GAR (confidence-gated retry), training-free.

**Mechanism:**
1. First decode token is a **probe** (R=0, no loop) → get logits.
2. Compute **max softmax probability** (confidence) from logits.
3. If confidence < threshold → set R = autotuned base R for the next token
   (the model is uncertain → loop to refine).
4. If confidence ≥ threshold → R=0 for the next token (easy token → skip loop,
   save compute).
5. Repeat per token.

**1-step lag:** Token p's confidence gates token p+1's loop. This avoids the
KV-cache corruption that a same-token two-pass approach would cause (re-forwarding
at the same position). Consecutive tokens typically have similar difficulty, so
the lag is a minor approximation.

**Env vars:**
- `ROCMINFER_RDNA2_LOOP_PER_TOKEN=1` — enable per-token adaptive mode
- `ROCMINFER_RDNA2_LOOP_CONFIDENCE=0.5` — confidence threshold (below = hard)
- `ROCMINFER_RDNA2_LOOP_AUTOTUNE=1` — autotune finds the base R for hard tokens
- `ROCMINFER_RDNA2_LOOP_DEBUG=1` — prints per-token confidence + R decisions

**Compute cost:** Easy tokens (majority, per TaH2) pay zero loop overhead. Only
uncertain tokens pay the loop cost. The D2H logits copy + softmax scan is O(V)
per decode token (~32k for typical models → negligible at decode latency).
