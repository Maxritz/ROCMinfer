# Migration plan: RDNA2 engine -> RocmInfer

Source of truth for behavior: the running engine in `infer-latest` (54 files,
~4 MB). Target: `RocmInfer-Max` (this tree), fresh implementations organized by
`ARCHITECTURE.md`. The running copy stays intact until the last stage passes.

## Current status (2026-12-24)

- The whole verified RDNA2 engine is ported into `src/engine` (namespace
  `rocminfer::engine`) and builds clean in this tree; `rocminfer_run` loads a
  GGUF and generates (first end-to-end run: Inkling-2-Mini, coherent output).
- New modules living beside it and verified: core (device/streams/tracing),
  GGUF reader, tokenizer (exact vs llama-tokenize), chat templates (187/187
  identical to HF jinja2), ops type registry.
- Pure-ROCm is an enforced test (`pure_rocm`): no CUDA/NVIDIA reference may
  enter the tree.
- Deferred on purpose: constrained decoding (grammar / JSON Schema) - the
  vendored xgrammar integration is a later stage.
- The running engine stays the reference for every oracle.

Each row below is one deliverable. A stage is merged only when every row in it
has a passing oracle. Sizes are the old implementation's source size (the scope
of the fresh work), not a copy target.

## Stage 1 - Core  [DONE]
| component | old | oracle | state |
|---|---|---|---|
| device, stream, memory tiers, errors | 5 KB | `rocminfer_test_device` | **PASS** |
| tracing: host `Trace`, JSONL kernel/transfer/sync events, span + gap accounting | 35 KB | trace file contains the kernel's grid/bytes/span | **PASS** |

## Stage 2 - Artifact  [DONE]
| component | old | oracle | state |
|---|---|---|---|
| GGUF v2/v3 reader (metadata, tensor infos, block geometry) | 25 KB | 3 real artifacts, extents == file size | **PASS** |
| mapped file reader (`.ninfer` shards, mmap windows) | 12 KB | open + read a shard range | TODO |
| `.ninfer` v3/v4 package reader | (in gguf.cpp) | official NInfer artifact loads | TODO |

## Stage 3 - Text frontend
| component | old | oracle | state |
|---|---|---|---|
| GGUF tokenizer, GPT-2 byte-level BPE + merges + specials + byte fallback | 30 KB | round-trip 26/26 on a real 128k vocab; exact-match vs `llama-tokenize` 156/156 (96-case corpus + 60 seeded fuzz) via `tools/compare_tokenizer.py` | **PASS** for `llama-bpe` (`rocminfer_test_tokenizer`); other `pre` dialects keep an unverified approximation |
| Unicode classification (`\p{L}`, `\p{N}`, `\s`) for code-point pre-tokenization | - | `tools/gen_unicode_categories.py` regenerates `src/text/unicode_categories.inc` (806 ranges, Unicode 15.0.0); `rocminfer_test_unicode`; covered by the exact-match oracle | **PASS** |
| SentencePiece ("llama" tokenizer model) | in 30 KB | SPM artifact round-trip | TODO (no local artifact uses `tokenizer.ggml.model = "llama"`; Gemma-4 carries its own `gemma4` SPM dialect, and a precompiled-charsmap normalizer needs its own oracle) |
| chat templates (jinja) + tool-call dialects | 9 KB inc + jinja | rendered prompt equals HF jinja2 byte for byte | **PASS** for the 11 local Qwen-family templates: 187/187 corpus renders byte-identical to Python jinja2 in the Hugging Face environment (`rocminfer_test_chat_template`; goldens from `tools/gen_chat_goldens.py`), Qwen XML and JSON tool-call dialects parse back, Unicode lower/upper from `tools/gen_unicode_case.py` |

## Stage 4 - Ops (the bulk)
| component | old | oracle |
|---|---|---|
| quant formats + dot kernels (all GGML types) | 49 KB + tables 141 KB | format oracle suite: every type decodes to the FP64 reference |
| dense matmul (decode GEMV, tiled prefill, split-K) | in ggml_ops | FP64 oracle at production shapes |
| attention (GQA flat/paged/rot, split-KV, tree) | in ggml_ops | host-softmax oracle per codec |
| QSA (indexer pool/score/select, sparse attention variants) | qwen4_ops 249 KB | selection equals a host reference; attention oracle |
| GDN (prep, recurrent, norm, batch, tree commit) | qwen4/qwen35 ops | FP64 oracle vs naive recurrence |
| MoE (route top-k, grouped gate/up/down, tiled i8) | in ggml_ops | FP64 oracle per format |
| hyper-connections, PLE, short conv, norms, RoPE, sampling | in ggml_ops | per-op oracle |
| linear backends (A16 fast, A8 dot4, PTQ) | 173 KB | per-type bench + oracle |
| family-specific ops (qwen35, inkling2, deepseek, hy4) | 220 KB | per-family oracle |

## Stage 5 - KV
| component | old | oracle |
|---|---|---|
| codecs: BF16/INT8/ROT2-8/KIVI/NVFP4/FlagRot/SAW/QJL/KVLinC | kivi_layout 2 KB + in ops | round-trip oracle per codec, attention oracle |
| paged pool (LRU, pins, host backing, multi-seq tables) | 31 KB | page accounting + eviction oracle |
| multi-sequence scheduler | 15 KB | `bench_gdn`/multi-seq engine test tokens_match |

## Stage 6 - Runtime
| component | old | oracle |
|---|---|---|
| weight cache, envelope planner, expert residency | in 1539 KB | startup report sums to the envelope |
| batching/scheduling, per-sequence state | in runtime | multi-seq engine test |
| family dispatch, drafting orchestration | engine.cpp 66 KB | per-family e2e ids |

## Stage 7 - Families (one registry)
| family | old | oracle |
|---|---|---|
| qwen4exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B, Edge0, dense Qwen4) | runtime + qwen4_ops | REAP-320 e2e ids + NLL |
| qwen35moe | runtime + qwen35_ops | Qwen3.5/3.6-35B-A3B e2e ids |
| qwen35 dense | runtime + models/qwen35 18 KB | AEON-27B e2e ids |
| qwen3moe | runtime | e2e ids |
| non-Qwen (gemma4, flint, inkling2, deepseek41, hy4, laguna, k2) | runtime + per-family ops | per-family e2e ids |

## Stage 8 - Drafting (one per-sequence protocol)
| mechanism | old | oracle |
|---|---|---|
| MTP (draft chain, verify, per-seq commit) | in runtime | Qwen3.6-35B-A3B 34.2 -> 53.6 tok/s, ids identical |
| DFlash2 | dflash2_ops 22 KB | ids identical to no-spec on the exact path |
| DSpark | inkling2_ops | ids match no-spec |
| DSpine | - | ids match no-spec |
| lookup n-gram | in runtime | ids match no-spec |
| forced-rejection test for multi-sequence | missing today | rejected rows leave every state identical to no-spec |

## Stage 9 - Product
| component | old | oracle |
|---|---|---|
| CLI (`rocminfer run/serve/convert`) | apps 14 files | runs a model end to end |
| server (OpenAI + Anthropic endpoints) | serve 42 files | schema tests + stream behavior |

## Order of execution
Core trace -> mapped file -> text -> ops (formats, dense, attention, GDN, MoE,
QSA) -> KV -> families (qwen4exp first) -> drafting -> product. Each stage is
verified against its oracle before the next starts.
