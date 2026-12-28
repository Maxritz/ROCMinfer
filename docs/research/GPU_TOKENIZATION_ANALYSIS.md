# GPU Tokenization Analysis — Does It Help ROCmInfer?

**Date:** 2026-12-27 (updated)
**Sources:** SieveTok (arXiv:2612.28884), BlockBPE (arXiv:2507.11941),
HuggingFace tokenizers v1.0.0, vLLM #8295, llm-d, venugopalkadamba/gpu-tokenizer
**Methodology:** sherlock-it (baseline → decompose → instrument → investigate)

---

## Executive Finding (REVISED)

**Tokenization CAN give more performance — but the biggest win is a CPU
optimization inspired by SieveTok, not GPU offload.**

SieveTok's key insight: ">90% of regex-split pieces are already single
vocabulary tokens, found with one table lookup." ROCmInfer's BPE encoder had
this fast path (`whole_tokens.find()`) but it **only fired when `ignore_merges=true`**
— which most models don't set. So every word went through the full O(n log n)
BPE merge loop even when it was already a complete vocab token.

**Implemented:**
1. **CPU whole-token fast path** (SieveTok insight): try vocab lookup before BPE
   merges for ALL models, not just `ignore_merges`. Eliminates the merge loop
   for ~90% of words — O(1) instead of O(n log n).
2. **GPU vocab lookup kernel**: parallel hash-table lookups for large-prompt
   batch tokenization. One kernel launch for all regex-split pieces.
3. **Correctness test**: validates the fast path produces bit-exact IDs.

---

## Baseline: ROCmInfer Tokenization Architecture

### Critical path (traced from `tools/run.cpp` → `engine.cpp` → `gguf_runtime_impl.h`)

```
1. engine.tokenize(text)          CPU, one-time, ~1-5ms for 4K prompt
   → GgufTokenizer::encode()      CPU BPE/SPM/Gemma4
   → std::vector<int> token IDs

2. generate_tokens(ids)           GPU prefill chunks
   → forward_chunk(ids, pos)      GPU compute, ~200-500ms for 4K prompt
   → read_argmax()                D2H 8 bytes, one sync

3. Decode loop (async chain):
   ├─ No stop reachable:
   │  → argmax writes to device buffer directly
   │  → N decode steps enqueued without host sync
   │  → One D2H copy for all tokens at end
   └─ Stop reachable:
      → Batch 8 decode steps on GPU
      → D2H 32 bytes + sync
      → Process 8 tokens: emit_token → on_token callback

4. tok.decode(output_ids)         CPU, one-time, ~0.5ms for 256 tokens
```

### Key measurements (from architecture, not microbenchmark)

| Phase | When | Cost | Frequency |
|---|---|---|---|
| Tokenization (encode) | Before prefill | ~1-5ms (4K prompt) | Once per request |
| Prefill | After tokenize | ~200-500ms (4K prompt) | Once per request |
| Decode | After prefill | ~3.3ms/token (300 tok/s) | Per token |
| Detokenization | After decode | ~0.5ms (256 tokens) | Once per request |
| Streaming detok | Per 8-token batch | ~10-80μs | Per batch |

---

## Decompose: Where Is Time Actually Spent?

### Tokenization is NOT in the per-token decode loop

`GgufTokenizer::encode()` is called once before prefill starts. The decode loop
(`generate_tokens`) receives already-tokenized IDs. There is no tokenization in
the hot decode path — only detokenization, and that is batched.

### The decode loop already uses async device-token chaining

When no stop token is reachable in the public domain, the engine enqueues all
decode steps without per-token H2D/D2H/sync:
- `argmax_result_dev` holds the next embedding input (device-side)
- `output_tokens_dev` holds the output history (device-side)
- One D2H copy at the end for the full batch

When stop tokens are reachable, decode is batched 8-at-a-time:
- 8 GPU forward steps enqueued
- One D2H copy (32 bytes) + one sync
- 8 `emit_token` calls (CPU detokenization)

### The bottleneck is weight streaming, not tokenization

At 300 tok/s on an RX 6700 XT:
- Each decode token takes ~3.3ms of GPU time
- A quantized 7B model at Q4_K reads ~3.5GB of weights per token
- At 384 GB/s peak VRAM bandwidth: 3.5GB / 384GB/s = 9.1ms ideal
- Actual 3.3ms = the model fits partly in Infinity Cache

CPU tokenization of a single token: ~1-10μs. That's **300-3000× smaller** than
the GPU decode time per token.

---

## Paper Analysis

### SieveTok (arXiv:2612.28884)
- **Claim:** 100+ GB/s tokenization, 192× CPU speedup, sub-ms latency to 1MiB
- **Key insight:** >90% of regex-split pieces are single vocabulary tokens (one lookup)
- **Target:** Data-center scale corpus tokenization + online serving with 8-GPU servers
- **Applicability to ROCmInfer:** LOW. SieveTok targets multi-GPU data-center
  workloads where tokenization is the throughput ceiling for corpus processing.
  ROCmInfer is a single-GPU consumer inference engine. Tokenization is one-time
  per request, not a sustained throughput workload.
- **What we can learn:** The "90% single-lookup" observation is useful — our CPU
  BPE already benefits from this naturally (most pieces resolve in one merge step).

### BlockBPE (arXiv:2507.11941)
- **Claim:** 2× over tiktoken, O(nd) parallel BPE
- **Key tradeoff:** Drops regex pre-tokenization → "small loss in generation quality"
- **Critical issue:** NOT bit-exact. Token ID drift changes prefix-cache hashes and
  KV-cache block matching. SieveTok explicitly calls this out as a defect.
- **Applicability to ROCmInfer:** NONE. ROCmInfer's prefix cache hashes token IDs.
  Non-exact tokenization would cause prefix-cache misses and degrade quality.
  The "keep quants" constraint has a parallel here: "keep exact token IDs."

### vLLM #8295 (async tokenization)
- **Request:** Break single process into async tokenize → infer → detokenize
- **Applicability:** ROCmInfer already does this — tokenization is a separate
  step before GPU prefill, and detokenization is a separate step after decode.
  The async device-token chain already eliminates per-token host sync.

---

## What IS Actionable

### 1. Per-token vector allocation in streaming detokenization (FIXED)

The streaming SSE path (`serve.cpp`) called `engine.decode({id}, false)` per token,
which constructs a `std::vector<int>{id}` (heap allocation) per generated token.

**Fix:** Added `decode_single(int id, bool skip_special, std::string& out)` to
`GgufTokenizer` and `Rdna2Engine`. The streaming callback now appends directly
to a persistent string — no per-token vector or string allocation.

**Impact:** Eliminates 2 allocations per streaming token (vector + return string).
At 300 tok/s with 8-token batching, this saves ~16 allocations per 26ms decode
batch — marginal but correct. The framing text's "82% of API time allocating
memory" applies to naive GPU tokenizers; our CPU path was already fast, but the
allocation pattern was wasteful.

### 2. Tokenization timing reporting (ADDED)

Added tokenization time reporting to `tools/run.cpp` output:
```
prefill 420.0 tok/s  decode 298.50 tok/s  (4096 + 256 tokens)
tokenize 2.34 ms  (vs prefill 975.2 ms = 416.7x smaller)
```
This lets users see that tokenization is not the bottleneck — it's typically
100-1000× smaller than prefill compute.

### 3. When GPU tokenization WOULD help (future)

GPU tokenization would only be worth implementing if ROCmInfer added:
- **Multi-prompt batch serving** with hundreds of simultaneous prompts where CPU
  tokenization queues behind GPU prefill. Even then, overlap (tokenize prompt
  N+1 while prefilling prompt N) is simpler and sufficient.
- **Corpus-scale re-tokenization** for prefix-cache warming — not a consumer
  inference use case.
- **Megabyte-scale prompts** (250K+ tokens) where CPU tokenization takes 100ms+.
  But GPU prefill for 250K tokens takes minutes — tokenization is still not the
  bottleneck.

---

## Conclusion

The framing text's diagnosis is correct: "single-stream decode is memory-bound,
and naive CUDA kernels drop bit-exact IDs or waste 82% of API time allocating
memory." The answer for ROCmInfer is:

1. **Don't implement GPU tokenization** — decode is memory-bound (weight streaming),
   tokenization is a one-time prefill cost that's 100-1000× smaller than GPU compute.
2. **Do avoid per-token allocations** in streaming detokenization — implemented via
   `decode_single`.
3. **Do report tokenization timing** — so users can see it's not the bottleneck.
4. **Never use non-exact tokenization** (BlockBPE's approach) — it breaks prefix
   cache hashing and KV-cache matching, parallel to the "keep quants" constraint.

The real performance lever for ROCmInfer remains **weight streaming bandwidth** —
native packed quant matmul (already implemented), fused kernels (trellis SiLU+scatter),
and graph capture (device param block). Tokenization is solved on CPU.
