# TODO

## Performance Objective
Beat llama.cpp HIP by +20% on both prefill and decode (Llama-3.2-1B Q8_0, gfx1031).
Current: Prefill +0.6% (2590 vs 2573 tok/s), Decode -4.1% (197 vs 206 tok/s).

## Completed Optimizations
- Activation sharing (112→64 quantize launches) ✅
- Embedding cold upload fix (279MB→61KB) ✅
- Q8_0 prepack + budget reserve (+21% prefill) ✅
- Fused gate+up (silu) (+1.7% prefill) ✅
- Fused QKV ✅
- MMQ dispatch repair (opt-in) ✅
- NT8/NT16/NT32/NT28/4x8/8x4/16x2 ❌ (all slower/neutral)
- Tiled LDS kernel ❌ (slower, 0.75x)
- Decode GEMV ❌ (slower, non-coalesced)
- s_setprio ❌ (no effect)
- 64-bit load micro-opt ❌ (neutral)
- Fused norm+quant ❌ (slightly slower)

## Remaining Work
- Graph-level batching: fuse more ops (QKV+O, gate+up+down) into single kernels
- Better-tiled GEMM: read weights once with high occupancy (>200GB/s)
- Decode optimization: reduce host overhead or improve GEMV coalescing
- KV quant integration (ROT4, etc.) without prefill overhead

## Adaptive cross-engine inference runtime with Neural Reflex and Neural Conductor

https://github.com/joshuaswarren/neuralsplice
C:\Users\rr\Desktop\RocmInfer-Max\rdna2ref\neuralsplice.md
## Adaptive Self-Improving Inference Engine Architecture
See: C:\Users\rr\Desktop\RocmInfer-Max\rdna2ref\adaptive_self_improving_inference_engine_architecture.md

Key components:
1. Inference plane: model runtime, backends, ops
2. Observation plane: execution observer, trace/metrics
3. Persistent intelligence: Model Intelligence Profile (JSON), LMDB store
4. Runtime learning: Adaptive Reward and Learning System (ARLS)
5. Error correction: AIRS (Automated Intelligence, Research and Self-Correction)
6. Resource management: URIM (Unified Resource Intelligence Manager)
7. Kernel optimization: KIAE (Kernel Intelligence and Autotuning Engine)
8. Verification: IVAC (Independent Verification and Audit Component)

Implementation phases:
- Phase 0: Baseline and observability
- Phase 1: Persistent intelligence (LMDB, JSON sidecar)
- Phase 2: Runtime learning (routing stats, reward)
- Phase 3: Error research and verification (AIRS)
- Phase 4: Resource coordination (URIM, NVMe streaming)
- Phase 5: Kernel intelligence (KIAE, autotuning)
- Phase 6: Reliability and operational hardening

Deferred: Dense-to-MoE model training (Section 15)
