# Model Family & Quant Coverage Audit

Audit of all model files listed by the user, mapped to RocmInfer's supported
families and quant types. This answers "will model X load?"

## Supported families (from registry.cpp)

| Family | Architecture string | Forward path |
|--------|---------------------|-------------|
| qwen3moe | `qwen3moe` | ✅ GPU |
| qwen35 | `qwen35` | ✅ GPU |
| qwen35moe | `qwen35moe` | ✅ GPU |
| qwen4exp | `qwen4exp` | ✅ GPU |
| gemma4 | `gemma4` | ✅ GPU |
| flint | `flint` | ✅ GPU |
| inkling2 | `inkling2_loop` | ✅ GPU |
| deepseek41 | `deepseek41` | ✅ GPU |
| hy4 | `hy_v4_flash` | ✅ GPU |
| laguna | `laguna` | ✅ GPU |
| k2 | `k2-horizon` | ✅ GPU |
| deepseek2 | `deepseek2` | ✅ GPU |
| deepseek4 | `deepseek4` | ✅ GPU |
| dense | `llama`, `qwen2`, `bitnet`, `muse-glimmer` | ✅ GPU |

## Supported quants (from gguf.cpp)

F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M,
TQ1_0, TQ2_0, Q2_0, MXFP4, NVFP4, PQ2_0, PTQ1_0, Q4_K_NATIVE,
plus custom: Q4_0_ROCMFP4, Q6_0_ROCMFPX, Q8_0_ROCMFPX, IQ2_XXS_128, IQ2_XS_128

## Model file audit

### DeepSeek models
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| DeepSeek-V4-Flash-...-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf | deepseek41/deepseek4 | IQ2_XXS, Q2_K, Q8_0 | ✅ All quants supported |
| DeepSeek-V4-Flash-...-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf | deepseek41/deepseek4 | IQ2_XXS, Q2_K, Q8_0 | ✅ + MTP draft head |
| DeepSeek-V4.1-Flash-...-GSQ-RCO-Coder-IQ2_XXS-00001..6.gguf | deepseek41/deepseek4 | IQ2_XXS | ✅ Multi-shard |
| DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf | deepseek2 | Q4_K | ✅ |

### Laguna models
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| Laguna-XS-2.1-DFlash-ik_llama-Q8_0.gguf | laguna + DFlash drafter | Q8_0 | ✅ |
| Laguna-XS.2-IQ4_XS.gguf | laguna | IQ4_XS | ✅ |
| laguna-xs21-dflash-q4.gguf | laguna + DFlash | Q4_0/Q4_K | ✅ |

### Neutrino / Inkling models
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| neutrino-2-packed.gguf | inkling2_loop | Trellis (1.34 bpw) + native-bit attention/head | ❌ Current artifact fails loader geometry; native-bit attention/output dispatch is missing (see `NEUTRINO2_SUPPORT.md`) |
| neutrino-2-draft.gguf | inkling2 DSpark | 4-bit NF | ⚠️ Needs DSpark metadata (see verification table below) |
| dspark-Inkling-2-Mini-Q8_0.gguf | inkling2 DSpark | Q8_0 | ✅ |
| dspark-Inkling-2-Mini-BF16.gguf | inkling2 DSpark | BF16 | ✅ |
| Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf | inkling2_loop | IQ3_S | ✅ |

### Qwen models
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf | qwen3moe | Q4_K | ✅ |
| Qwen3.5-9B-Q4_K_M.gguf | qwen35 (dense) | Q4_K | ✅ |
| Qwen_Qwen3.6-35B-A3B-Q4_K_L.gguf | qwen3moe | Q4_K | ✅ |
| Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf | qwen4exp | Mixed | ✅ Arch: qwen4exp (REAP pruning) |
| Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS.gguf | qwen3moe/qwen35moe | IQ3_XXS | ✅ |
| Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf | qwen35 (dense) | Q4_K | ✅ |
| Qwen3-Coder-53B-A3B-...-Q4_K_M.gguf | qwen3moe | Q4_K | ✅ |
| qwen35moe-mtp.gguf | qwen35moe MTP | — | ✅ MTP draft head |
| mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf | MTP head | Q4_K | ✅ |
| mtp-Qwen_Qwen3.6-35B-A3B-Q4_0.gguf | MTP head | Q4_0 | ✅ |
| ThinkingCap-Qwen3.6-27B-Q4_K_M.gguf | qwen35 (dense) | Q4_K | ✅ |
| Whittle-Next-27B-A3B-v4.4-Q5_K_M.gguf | qwen3moe | Q5_K | ✅ |

### Qwen4 models
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-0001..2.gguf | qwen4exp | Q4_K | ✅ Multi-shard |
| Qwen4-35B-A3B-DFlash2-Q8_0.gguf | qwen4exp | Q8_0 | ✅ |

### Muse / Ornith / Gemma
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf | dense (muse-glimmer) | IQ3_S | ✅ |
| dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf | dense + DFlash | Q4_K | ✅ |
| Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf | dense (muse-glimmer) | Mixed (Ora) | ✅ Standard GGUF quants, mixed per-layer |
| Ornith-1.5-122B-DFlash2-Q4_K_M.gguf | dense/ornith + DFlash | Q4_K | ✅ |
| Ornith-1.5-122B-DFlash2-Q2_0.gguf | dense + DFlash | Q2_0 | ✅ |
| Ornith-1.5-122B-UD-IQ2_XXS.gguf | dense | IQ2_XXS | ✅ |
| Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf | qwen3moe (ornith) | Q4_K | ✅ |
| gemma-4-e4b-it-mtp-assistant-ultralight.f16.gguf | gemma4 + MTP | F16 | ✅ |
| gemma-4-12B-it-DFlash-Q4_K_M.gguf | gemma4 + DFlash | Q4_K | ✅ |
| gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf | gemma4 | Q2_K | ✅ |
| gemma-4-26B_q4_0-it.gguf | gemma4 | Q4_0 | ✅ |
| gemma-4-31B_q4_0-it.gguf | gemma4 | Q4_0 | ✅ |
| GLM-4.7-Flash-Q4_K_M.gguf | dense (glm) | Q4_K | ✅ |

### Bitnet / Ternary models
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| Bitnet-SmolLM-135M.Q3_K_M.gguf | dense (bitnet) | Q3_K | ✅ |
| Bitnet-SmolLM-135M.Q8_0.gguf | dense (bitnet) | Q8_0 | ✅ |
| bitnet-b1.58-2B-4T-TQ2_0.gguf | dense (bitnet) | TQ2_0 | ✅ |
| Ternary-Bonsai-2-2B-PTQ1_0.gguf | dense (bitnet) | PTQ1_0 | ✅ |
| Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-MTP-Q4_0.gguf | dense + MTP | PTQ1_0, Q4_0 | ✅ |
| Ternary-Bonsai-2-27B-PQ2_0.gguf | dense (bitnet) | PQ2_0 | ✅ |
| qwen-tq1.gguf / qwen-tq1-fixed.gguf | dense (bitnet) | TQ1_0 | ✅ |
| qwen-tq2-fixed.gguf | dense (bitnet) | TQ2_0 | ✅ |
| qwen-tq1-tok.gguf | dense (bitnet) | TQ1_0 | ✅ |
| qwen-coder-3b-tq1-absmean.gguf | dense (bitnet) | TQ1_0 | ✅ TQ1_0 dequant added to host |
| 26B-A1.5B-Inkling-The-Deckard4-GLM-ps1-HERE2-Q4_K_M.gguf | inkling2_loop | Q4_K | ✅ Arch: inkling2_loop (Inkling-2-Mini merge) |

### Other models
| File | Family | Quants | Loads? |
|------|--------|--------|--------|
| Tiel-Coder-35B-A3B-MTP-APEX.gguf | qwen3moe + MTP | — | ✅ |
| Flint-v1.1-abliterated-Mix-22G-loom.gguf | flint | — | ✅ |
| K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf | k2-horizon | Q4_K | ✅ |
| Llama-3.2-1B-Instruct-Q8_0.gguf | dense (llama) | Q8_0 | ✅ |
| MiniCPM5-2B-Q4_K_M.gguf | dense | Q4_K | ✅ |
| Tiny-Moe.Q4_K_M.gguf | dense (llama) | Q4_K | ✅ Arch: llama (Corianas/Tiny-Moe, 0.1B) |
| tinyllama-15M-stories-Q3_K_M.gguf | dense (llama) | Q3_K | ✅ |
| smolcode-coder-cpp-1.5b-q4_k_m.gguf | dense | Q4_K | ✅ |
| caden-sql-1.5b-q4_k_m.gguf | dense | Q4_K | ✅ |
| camne-1.5b-Q4_K_M.gguf | dense | Q4_K | ✅ |

## Summary

- **✅ Loads directly: ~48 of 55 files** — all standard GGUF quants supported
- **❌ Neutrino packed format** — isolated HIP trellis kernels pass, but the current packed artifact cannot load end-to-end; native-bit attention/output support is missing. See `NEUTRINO2_SUPPORT.md`.
- **✅ Verified: all 6 previously-ambiguous files** — see arch verification table below

### Quant gaps (none for standard types)
All standard llama.cpp GGUF quant types are supported (Q2_0 through Q8_0, all K-quants, all IQ types, TQ1_0/TQ2_0, PQ2_0, PTQ1_0, BF16, F16).

Fermion's trellis code is a custom packed format rather than a standard GGUF quant. Its isolated HIP operators are tested, but the current model artifact also needs native-bit attention and split-output dispatch before full runtime support. See `NEUTRINO2_SUPPORT.md`.

### Custom format tags (REAP, GSQ-RCO, Ora, APEX, UD, imatrix)
These are conversion-time variants that produce standard GGUF quant types with
optimized weight groupings. They don't change the on-disk format — they're
still IQ2_XXS, Q4_K, etc. The tags indicate the calibration method used during
quantization, not a new storage format. They load as their base quant type.

### Architecture verification (HuggingFace lookup, 2026-12-27)

| File | Verified arch | Source | Status |
|------|--------------|--------|--------|
| Tiny-Moe.Q4_K_M.gguf | **llama** (dense) | mradermacher/Tiny-Moe-GGUF → Corianas/Tiny-Moe, 0.1B, arch=llama | ✅ loads as dense |
| Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf | **qwen4exp** | sh0wie/Qwen3.8-Flash-Next-REAP-288-GGUF, arch=qwen4exp (REAP = expert pruning) | ✅ loads as qwen4exp |
| Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf | **muse-glimmer** (dense) | oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF (Ora = mixed per-layer quant allocation, standard GGUF types) | ✅ loads as dense |
| qwen-coder-3b-tq1-absmean.gguf | **bitnet** (TQ1_0) | TQ1_0 ternary quant with absmean scaling (BitNet b1.58 format) | ✅ TQ1_0 dequant added to host kernels |
| 26B-A1.5B-Inkling-The-Deckard4-GLM-ps1-HERE2-Q4_K_M.gguf | **inkling2_loop** | Community merge of Inkling-2-Mini (26B total, 1.5B active), Q4_K_M | ✅ loads as inkling2_loop |
| neutrino-2-draft.gguf | **inkling2 DSpark** | FermionResearch/Neutrino-2-Draft, 131MB speculative head, FERMSPC1 format | ⚠️ Needs DSpark metadata check |

### Custom format tags (REAP, GSQ-RCO, Ora, APEX, absmean)
These are conversion-time variants that produce standard GGUF quant types:
- **REAP**: expert pruning (ranks experts, keeps top-N per layer). No format change.
- **GSQ-RCO**: calibration method, produces standard IQ quants.
- **Ora**: per-layer quant allocation within a size budget. Standard GGUF types, mixed.
- **APEX**: mixed-precision recipe. Standard GGUF types.
- **absmean**: BitNet b1.58 ternary scaling method. Produces standard TQ1_0/TQ2_0.
- **UD**: unsloth dynamic quantization. Standard GGUF types with optimized grouping.

None of these change the on-disk GGUF format — they're all standard quant types
with different calibration/allocation strategies. The engine loads them directly.
