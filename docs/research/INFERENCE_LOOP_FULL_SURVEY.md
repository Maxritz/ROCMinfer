# Inference Loop & Test-Time Scaling — Full Paper Survey (7 papers)

Deep-dive of all pending loop/recursion papers, evaluated for implementation on
RocmInfer (RX 6700 XT, gfx1031, frozen pretrained models, HIP/C++, 12 GB VRAM).

## Summary: what was implemented

| Paper | arXiv | Feature implemented | Status |
|---|---|---|---|
| InfiLoop | 2610.11570 | **Loop early-exit** (convergence kernel + stop criterion) | ✅ Coded |
| RSA | 2509.26626 | **Recursive Self-Aggregation** (engine-layer, token-space) | ✅ Coded |
| PLT | 2510.24824 | Cross-loop parallelism concept (needs trained model) | Documented |
| LowRAM | 2611.07025 | Value amortisation + low-rank keys (KV compression) | Designed |
| GRAM | 2605.19376 | Stochastic multi-trajectory (needs training) | Documented |
| Looped MoE Scaling | 2609.40316 | Design validation (R cap, MoE > dense) | Applied to autotune |
| Survey | 2611.35712 | Taxonomy reference | Reference |

---

## 1. InfiLoop — Loop-Native Attention Residuals (arXiv:2610.11570)

### Core finding
The "carry-last rule" (feed final output of one loop directly into the next)
causes **latent overthinking**: deeper loops UNDO earlier progress. On
Sudoku-Extreme, TRM (carry-last) peaks at 62.2% at 468 layers then declines to
58.1% at 1872 layers. Correct intermediate predictions are OVERWRITTEN — TRM
turns 20.9% of correct predictions wrong in later updates.

### InfiLoop's solution (needs training)
Replaces carry-last with learned attention over recurrent outputs: a shared
pseudo-query scores each loop output, exponential decay discounts earlier ones,
streaming recurrence (constant memory). The learned step size shows emergent
self-verification: discounts unsolved states, accepts the solving output, freezes.

### What we implemented (training-free)
We can't train the attention scorer, but the KEY DIAGNOSIS is actionable:
**stop looping when the state converges.** If `||h_t - h_{t-1}|| / ||h_{t-1}|| < ε`,
further looping is overthinking — stop.

**Implementation:**
- New HIP kernel `rel_l1_change_f32`: two-pass reduction computing
  `||x - prev||_1 / ||prev||_1` into a single device float.
- At each loop boundary (after full block application, before lerp), compute
  the relative change vs the previous loop's state.
- If below `loop_early_exit_eps_` (default 0.01), break out of the loop.
- Saves compute (skips remaining R-K loops) and prevents quality degradation.

**Env:** `ROCMINFER_RDNA2_LOOP_EARLY_EXIT=1`, `ROCMINFER_RDNA2_LOOP_EARLY_EXIT_EPS=0.01`

---

## 2. RSA — Recursive Self-Aggregation (arXiv:2509.26626)

### Core method
Token-space test-time scaling (not hidden-state). Maintains a POPULATION of N
candidate reasoning chains, iteratively recombines subsets by prompting the
model to aggregate them into improved solutions. No external verifier needed.
Exploits partially-correct intermediate steps across different chains.

Results: Qwen3-4B matches DeepSeek-R1 and o3-mini on AIME-25, HMMT-25,
LiveCodeBench-v6, SuperGPQA. Works zero-shot (optional aggregation-aware RL).

### What we implemented
Engine-layer orchestration using the existing `generate_tokens` + chat template:
1. **Population generation:** N candidates, each with a different inner-loop
   config (R=0 baseline, R=2 early-mid, R=2 mid, R=3 late-mid) for structural
   diversity. Diversity comes primarily from stochastic sampling (temperature
   0.7 / top_p 0.9, clock-seeded RNG), with the loop configs adding MoE routing
   divergence on top (arXiv:2605.09165, 2609.40316).
2. **Aggregation prompt:** "Here is a question with N candidate answers.
   Combine the correct parts into a single improved answer."
3. **Iterative recombination:** For K rounds, replace the weakest candidate
   (shortest output) with the aggregate, re-aggregate.
4. **Final aggregation** over the evolved population.

**API:** `engine.recursive_self_aggregation(prompt, options, population_n=4, rounds=2)`

---

## 3. PLT — Parallel Loop Transformer (arXiv:2510.24824)

### Core method
Cross-Loop Parallelism (CLP): breaks the sequential loop dependency by computing
loop l for the current token + loop l+1 for the previous token simultaneously in
a single forward pass. Collapses L sequential steps into 1. KV cache shared
from the first loop (gated SWA for non-first loops).

### Why not directly implementable
CLP requires a **trained model** — the training algorithm (Algorithm 2) shifts
hidden states across positions and trains the model to expect this shifted
residual injection. A frozen pretrained model wasn't trained with this shift
pattern, so CLP would produce garbage.

### What we CAN borrow
1. **KV cache sharing insight:** Our loop already overwrites KV each pass
   (last-loop KV, ELR pattern) rather than appending — so we're already O(1)
   in KV memory, not O(L). PLT validates this.
2. **Gated SWA for later loops:** Instead of full attention in later loops,
   use a sliding window + gated blend with the first loop's global KV. This
   could reduce attention compute in later loops. Future optimization.
3. **The batched-decode idea:** If we batch K decode tokens and each is at a
   different loop depth, one forward pass computes all of them. This is the
   inference-time analog of CLP without needing the training shift — but
   requires careful KV management. Future work.

---

## 4. LowRAM — Low-Rank Keys + Amortised Values (arXiv:2611.07025)

### Core method
Test-time KV cache compression on frozen models. Two axes:
1. **Value amortisation:** Values are predictable from keys (same input
   projection). Fit a per-head linear predictor (key→value) during prefill via
   least-squares. Store residuals only for the worst-reconstructed tokens.
   4× near-lossless value compression.
2. **Low-rank keys:** Key energy concentrates in few spectral directions.
   Truncated SVD decomposition of key cache. Reduces key cache O(n·d) → O(n·r).
3. **Composes with quantization + eviction** → 26.9× total compression at
   94.5% performance.

### Implementation plan (designed, not yet coded)
For RX 6700 XT's 12 GB VRAM, KV cache at long contexts is the binding constraint.
The most practical piece is **value amortisation**:
- During prefill, after computing K and V for each layer, fit a small linear
  map W ≈ V·K^+ (ridge regression) per head.
- Rank tokens by reconstruction error `||V_i - W·K_i||`.
- Store W + residuals for the worst α% of tokens (α configurable).
- During decode, reconstruct V from K via W, add stored residuals.
- The least-squares fit is a small GEMM + solve — can use existing HIP linear
  algebra or a custom kernel.

**Complexity:** Medium-high. Needs a per-head fit kernel, residual sparse
storage, and reconstruction in the attention path. The attention kernel must
be modified to reconstruct V on-the-fly.

**Simpler alternative:** Low-rank key compression via periodic truncated SVD.
After every N tokens, decompose the key cache K ≈ U·V^T where rank r << d.
Store U (n×r) and V^T (r×d) instead of K (n×d). Attention becomes
Q·(U·V^T) = (Q·U)·V^T, a two-step GEMM. This is simpler but needs a HIP SVD
or QR-based low-rank approximation.

---

## 5. GRAM — Generative Recursive Reasoning (arXiv:2605.19376)

### Core method
Turns deterministic recursive reasoning into probabilistic multi-trajectory
computation. At each recursion step, samples a transition conditioned on input
+ current state (instead of deterministic update). Multiple hypotheses,
alternative strategies, inference-time scaling via depth AND parallel width.
Trained with amortized variational inference.

### Why not implementable
Needs trained stochastic transitions (variational inference). Can't do on
frozen models.

### Approximation possible
The "multiple trajectories" idea can be approximated by running the inner loop
K times with small Gaussian noise injected at the loop boundary (perturbing
h(0) slightly each time), collecting K different logit distributions, and
aggregating (majority vote or logit averaging). This is a "latent ensemble" —
related to GAR's answer resampling. Future feature: `ROCMINFER_RDNA2_LOOP_ENSEMBLE=K`.

---

## 6. Looped MoE Scaling Laws (arXiv:2609.40316)

### Core findings
1. **Recurrence has diminishing returns:** loss drops sharply over the first
   few passes, then plateaus. Each pass adds less than the last.
2. **Sparsity raises the asymptote:** more experts sustain the gain over more
   passes. Dense models saturate earlier than MoE.
3. **Joint scaling:** sparsity gives ~3× active-parameter efficiency, recurrence
   gives ~2× total-parameter efficiency. A looped MoE matches a ~2× larger
   non-looped model on reasoning.
4. **The bounded recurrence mapping:** effective-parameter gain approaches a
   finite asymptote, NOT unbounded growth.

### Applied to our autotune
- Cap R at 3-4 (diminishing returns beyond). Our autotune already tries R=2,3.
- MoE models benefit more from looping than dense — our loop targets MoE paths.
- The autotune score (L1 divergence) naturally captures diminishing returns:
  later loops produce smaller changes → lower marginal score.

---

## 7. Looped Transformers Survey (arXiv:2611.35712)

Comprehensive taxonomy: Huginn (middle-block loop), Ouro (full-stack recurrence),
Relaxed Recursive Transformers (tied layers with relaxation), RingFormer
(ring topology). Reference for understanding which loop topology matches which
model architecture. Our middle-block loop matches the Huginn topology — the
most inference-friendly (doesn't require full-model retraining).

---

## Implementation priority for future turns

| Priority | Feature | Effort | Impact |
|---|---|---|---|
| Done | InfiLoop early-exit | Low | Quality + compute |
| Done | RSA token-space aggregation | Medium | Quality (big on reasoning) |
| Next | GRAM-style latent ensemble | Medium | Diversity + quality |
| Next | LowRAM value amortisation | High | VRAM (critical for 12GB) |
| Later | PLT gated SWA for later loops | Medium | Loop compute reduction |
| Later | LowRAM low-rank keys | High | VRAM |
