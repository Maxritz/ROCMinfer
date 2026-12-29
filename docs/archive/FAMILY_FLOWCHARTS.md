# Per-family flowcharts (RocmInfer, pure ROCm)

Scope: every family under `src/families`, registered in `src/families/registry.cpp`.
All matmuls run on quantized weights directly (no full f32 weight dequant). Dense
weights live in VRAM when the envelope allows, otherwise in the pinned host tier
and streamed per layer. MoE streams only the active experts.

## Common load flow (all families)

```mermaid
flowchart TD
  A[GGUF artifact mmap] --> B[parse tensors + metadata]
  B --> C[configure envelope: VRAM/host/KV/recurrent]
  C --> D{weights fit VRAM?}
  D -- yes --> E[pin dense weights in VRAM pool]
  D -- no --> F[keep weights in pinned host tier, stream per layer]
  C --> G[allocate KV cache BF16/ROT4/INT8]
  E --> H[init family forward]
  F --> H
  G --> H
  H --> I[register in family table]
```

## dense (llama / qwen2 / bitnet)

```mermaid
flowchart TD
  A[dense::init] --> B[parse config: layers hidden inter heads kv_heads]
  B --> C[pin tok_embd + output + per-layer Q/K/V/O + FFN]
  C --> D[allocate x/norm/proj/ffn/q/k/v/attn/gate/up/down bufs]
  D --> E[allocate per-layer KV cache]
  E --> F[forward chunk]
  F --> G[gather tok_embd rows (GPU gather, pinned if available)]
  G --> H[per layer: rmsnorm]
  H --> I[QKV matmul (quantized, A8 when eligible)]
  I --> J[RoPE + KV store]
  J --> K[GQA attention]
  K --> L[O matmul]
  L --> M[FFN: gate+up (fused) -> silu -> down]
  M --> N[next layer]
  N --> O[output norm + head matmul]
  O --> P[sample]
```

MoE variant (dense.moe): router top-k -> stream active experts only -> grouped MoE.

## qwen3moe

```mermaid
flowchart TD
  A[init] --> B[config: layers hidden experts top_k expert_ff]
  B --> C[pin attention + router + expert banks]
  C --> D[forward]
  D --> E[tok_embd gather]
  E --> F[per layer: norm -> QKV -> attn -> O]
  F --> G[router top-k (device)]
  G --> H[stream active experts (VRAM/host tier)]
  H --> I[grouped MoE gate/up/down]
  I --> J[residual + next layer]
  J --> K[head + sample]
```

## qwen35 (dense + GDN hybrid)

```mermaid
flowchart TD
  A[init] --> B[config: 24 layers, GDN every 4th full attn]
  B --> C[allocate GDN conv/recurrent state per seq]
  C --> D[forward]
  D --> E[tok_embd gather]
  E --> F{layer type}
  F -- full attn --> G[QKV (nope+rope) -> RoPE -> KV -> GQA attn]
  F -- GDN --> H[conv1d -> GDN recurrence -> gate]
  G --> I[O matmul]
  H --> I
  I --> J[MLP norm + gate/up/down]
  J --> K[next layer]
  K --> L[head + sample]
```

## qwen35moe (MoE + GDN hybrid)

```mermaid
flowchart TD
  A[init] --> B[config: layers hidden experts top_k shared_ff]
  B --> C[allocate GDN state + expert banks]
  C --> D[forward]
  D --> E[tok_embd gather]
  E --> F{layer type}
  F -- full attn --> G[QKV -> attn]
  F -- GDN --> H[conv -> recurrence]
  G --> I[router top-k -> stream active experts]
  H --> I
  I --> J[grouped MoE (+shared expert)]
  J --> K[next layer]
  K --> L[MTP optional]
  L --> M[head + sample]
```

## qwen4exp (HC streams, GDN + sparse QSA, MoE, PLE)

Detailed current/reference comparison and the ROCm rewrite components:
see [MOE_STREAMING_REDESIGN.md](MOE_STREAMING_REDESIGN.md).

```mermaid
flowchart TD
  A[init] --> B[config: Qwen4 TI 48 layers, hc_streams=4, experts=320 top_k=10]
  B --> C[allocate GDN state, QSA indexer, PLE tables]
  C --> D[forward]
  D --> E[tok_embd gather]
  E --> F[HC stream split]
  F --> G{layer type}
  G -- full attn --> H[QKV -> RoPE -> KV -> GQA]
  G -- GDN --> I[conv -> recurrence]
  H --> J[sparse QSA topk context]
  I --> J
  J --> K[router top-k -> stream active experts]
  K --> L[grouped MoE + shared]
  L --> M[PLE injection]
  M --> N[HC stream merge]
  N --> O[next layer]
  O --> P[head + sample]
```

## deepseek2

```mermaid
flowchart TD
  A[init] --> B[config: MLA (kv_rank, q_lora_rank), experts]
  B --> C[allocate KV latent cache]
  C --> D[forward]
  D --> E[tok_embd gather]
  E --> F[per layer: norm]
  F --> G{MLA path}
  G --> H[Q (lora) -> RoPE (partial) + nope]
  G --> I[KV (lora) -> latent -> up-proj -> KV]
  H --> J[MLA attention (latent KV)]
  I --> J
  J --> K[O matmul]
  K --> L{dense or MoE layer}
  L -- dense --> M[dense FFN]
  L -- moe --> N[router -> stream active -> grouped MoE + shared]
  M --> O[next layer]
  N --> O
  O --> P[head + sample]
```

## deepseek4 / deepseek41

```mermaid
flowchart TD
  A[init] --> B[config: deepseek41 params]
  B --> C[allocate state]
  C --> D[forward]
  D --> E[tok_embd gather]
  E --> F[per layer: norm -> QKV (MLA) -> attn -> O]
  F --> G[FFN / MoE (stream active)]
  G --> H[next layer]
  H --> I[head + sample]
```

## gemma4

```mermaid
flowchart TD
  A[init] --> B[config: per-layer kv_heads/head_dim, sliding/full attn, moe]
  B --> C[allocate KV (per-layer geometry)]
  C --> D[forward]
  D --> E[tok_embd gather]
  E --> F[per layer: norm -> QKV -> RoPE -> KV -> attn (sliding or full)]
  F --> G[O matmul]
  G --> H{moe?}
  H -- yes --> I[router -> stream active experts]
  H -- no --> J[dense FFN]
  I --> K[next layer]
  J --> K
  K --> L[head + sample]
```

## flint

```mermaid
flowchart TD
  A[init] --> B[config]
  B --> C[forward: norm -> QKV -> attn -> O -> FFN]
  C --> D[head + sample]
```

## hy4 (hy_v4_flash)

```mermaid
flowchart TD
  A[init] --> B[config: hy4 params]
  B --> C[forward: norm -> QKV -> attn -> O -> FFN]
  C --> D[head + sample]
```

## inkling2

```mermaid
flowchart TD
  A[init] --> B[config]
  B --> C[forward: norm -> QKV -> attn -> O -> FFN]
  C --> D[head + sample]
```

## k2 (k2-horizon)

```mermaid
flowchart TD
  A[init] --> B[config]
  B --> C[forward: norm -> QKV -> attn -> O -> FFN/MoE]
  C --> D[head + sample]
```

## laguna

```mermaid
flowchart TD
  A[init] --> B[config]
  B --> C[forward: norm -> QKV -> attn -> O -> FFN]
  C --> D[head + sample]
```

## No-dequant contract

- Weights stay in their stored quantized form (Q8_0, Q4_K, Q5_K, Q6_K, Q4_0, ...).
- Matmuls dequantize on-the-fly inside the kernel (int8 activation path for Q8_0).
- Embeddings gather dequants to f32 activations only (activations, not weights).
- No full f32 weight materialization anywhere.

## Pure ROCm contract

- All kernels compiled with clang++ -x hip for gfx1031.
- No CUDA, no vendor-locked code copied from references.
- Purity enforced by ctest.

## Stream MoE contract

- Router runs on device; only top-k expert indices are read back.
- WeightCache acquires only active expert slices; host tier streams them.
- Inactive experts never touch VRAM.

## Dense-in-RAM contract

- If dense weights do not fit the VRAM envelope, pin fails gracefully and
  weights remain in the pinned host tier; linear() streams via cache->acquire.
- host_expert_cache_mib / host budget controls host capacity.