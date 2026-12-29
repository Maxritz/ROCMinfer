# LLM Component Map — all 702 digest papers

> **Source:** every arXiv ID cited in `../ML-NEW-TECH.md` (Parts 1–73), classified into the 16 build components of `../LLM_ENGINE_COMPONENTS.md` §1, plus an **Other** bucket for papers that inform training, evaluation, safety, agents, reasoning, RAG, distributed systems or other concerns rather than a single engine component.
>
> **Method:** keyword scoring on each paper's title and *What it does* text. Engine-relevant parts (KV cache, MoE, quantization, serving, attention, speculative decoding, kernels, …) use the full keyword set; non-engine parts (reasoning, post-training, agents, safety, data, MCU, …) use only the strong, component-specific keywords, so a passing mention of "cache" does not pull a reasoning paper into the expert store. A paper with no keyword hit goes to **Other**. The primary component is the highest-scoring one; ties break by component number.
>
> **Counts are by paper, not by citation.** 702 distinct IDs; each appears once. `../tools/check_citations.py` is the source of truth for which IDs exist; this map is a reading aid, not a citation check.

## Summary

| # | Component | Papers | Share |
|---|---|---:|---:|
| 1 | GGUF loader | 0 | 0.0% |
| 2 | Tokenizer | 14 | 2.0% |
| 3 | CPU reference forward (f32) | 1 | 0.1% |
| 4 | MoE router | 95 | 13.5% |
| 5 | Expert FFN | 0 | 0.0% |
| 6 | Expert store + LRU hot cache | 109 | 15.5% |
| 7 | KV cache (contiguous) | 40 | 5.7% |
| 8 | Attention | 51 | 7.3% |
| 9 | RMSNorm | 0 | 0.0% |
| 10 | RoPE positional encoding | 4 | 0.6% |
| 11 | MTP head | 60 | 8.5% |
| 12 | Greedy argmax decoder | 3 | 0.4% |
| 13 | Vulkan backend kernels | 48 | 6.8% |
| 14 | CLI | 9 | 1.3% |
| 15 | Gates harness | 17 | 2.4% |
| 16 | Telemetry | 3 | 0.4% |
| 17 | Other (not an engine component) | 248 | 35.3% |
| | **Total** | **702** | **100.0%** |

## How to read a row

Each paper row: `arXiv ID` · title · the digest part that cites it. IDs link to the arXiv abstract page. Sort order within a component is by part number, then ID.

## 1. GGUF loader (0)

_No paper in the digest specifically covers this component._

> Use the GGUF format spec and `llama.cpp`'s parser as the reference (`../LLM_ENGINE_COMPONENTS.md` §1 row 1 and §2.1). The digest's GGUF mentions are quantization studies, not loader work.

## 2. Tokenizer (14)

| arXiv | Title | Part |
|---|---|---|
| [2610.13325](https://arxiv.org/abs/2610.13325) | Taking Tokenization off the Host for Agentic LLM Serving | 24. Serving & Scheduling Systems |
| [2610.08448](https://arxiv.org/abs/2610.08448) | Rethinking Cross-Tokenizer On-Policy Distillation: From Alignment Coverage to Supervision Reliability | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.21679](https://arxiv.org/abs/2610.21679) | — No Single Tokenizer Feature Reliably Predicts Downstream L | 30. Tokenizers — Method Detail |
| [2610.22100](https://arxiv.org/abs/2610.22100) | — Novelty patching.** Byte Latent Transformer-style models r | 30. Tokenizers — Method Detail |
| [2610.22428](https://arxiv.org/abs/2610.22428) | — Embeddings Are Overpriced?** In Gemma 3 270M the embedding | 30. Tokenizers — Method Detail |
| [2610.22906](https://arxiv.org/abs/2610.22906) | FederatedBytes** — tokenizer-free byte-level small LMs with | 30. Tokenizers — Method Detail |
| [2610.22957](https://arxiv.org/abs/2610.22957) | QART** — query-adaptive | 30. Tokenizers — Method Detail |
| [2610.26225](https://arxiv.org/abs/2610.26225) | — Rethinking BPE: Merge Selection as Model Selection.** | 30. Tokenizers — Method Detail |
| [2610.31439](https://arxiv.org/abs/2610.31439) | ** — on latent multi-hop graph search | 30. Tokenizers — Method Detail |
| [2610.32921](https://arxiv.org/abs/2610.32921) | — AdaBPE.** BPE treats whitespace as a hard semantic boundar | 30. Tokenizers — Method Detail |
| [2610.33451](https://arxiv.org/abs/2610.33451) | ** — a 395-reference survey that puts data + tokenization | 30. Tokenizers — Method Detail |
| [2601.23223](https://arxiv.org/abs/2601.23223) | A Practical Study of the Partial Token Problem | 66. Tokenization, safety and on-device agents |
| [2607.01239](https://arxiv.org/abs/2607.01239) | Breaking Safety at the Token Boundary: BPE Fragmentation | 66. Tokenization, safety and on-device agents |
| [2608.03796](https://arxiv.org/abs/2608.03796) | Efficient Knowledge Distillation for LLMs | 8. Distillation / Model Compression |

## 3. CPU reference forward (f32) (1)

| arXiv | Title | Part |
|---|---|---|
| [2503.09114](https://arxiv.org/abs/2503.09114) | evaluates generative LM inference on CPU-based and GPU-accel | 48. What "fits on a microcontroller" actually means |

## 4. MoE router (95)

| arXiv | Title | Part |
|---|---|---|
| [2608.01285](https://arxiv.org/abs/2608.01285) | Stop When Memory Suffices | 2. Reasoning & Test-Time Scaling |
| [2610.12242](https://arxiv.org/abs/2610.12242) | TokenRouter: Efficient Serving System for Token-Level LLM Routing | 24. Serving & Scheduling Systems |
| [2610.07767](https://arxiv.org/abs/2610.07767) | TRACE: Rollout-Guided Quantization-Aware Training for FP4 Reinforcement Learning of MoE Language Models | 25. MoE Serving & Training |
| [2610.07774](https://arxiv.org/abs/2610.07774) | Reading, Not Manipulating: Leveraging Router Logits for Multimodal Safety in MoE Vision-Language Models | 25. MoE Serving & Training |
| [2610.09372](https://arxiv.org/abs/2610.09372) | Expert Coupling in MoE Pretraining: Reducing All-to-All Overhead with Correlated Placement and Token Shuffling | 25. MoE Serving & Training |
| [2610.11158](https://arxiv.org/abs/2610.11158) | Zepp: Accelerating Distributed MoE Serving under Relaxed Balance Constraints | 25. MoE Serving & Training |
| [2610.11317](https://arxiv.org/abs/2610.11317) | DivMoE: Fine-Grained MoE Upcycling via Cross-Domain Expert Composition | 25. MoE Serving & Training |
| [2610.13328](https://arxiv.org/abs/2610.13328) | DuoRate: Two-Rate Per-Expert Precision Allocation for Mixture-of-Experts Serving | 25. MoE Serving & Training |
| [2610.14798](https://arxiv.org/abs/2610.14798) | Accelerating MoE Training through Expert Placement and Replica Coordination | 25. MoE Serving & Training |
| [2610.16890](https://arxiv.org/abs/2610.16890) | FORGE: Procedural Weight Generation for Sparse MoE Inference | 25. MoE Serving & Training |
| [2610.18451](https://arxiv.org/abs/2610.18451) | FastEEP: Fast Intra-Instance Elastic Scaling for Expert-Parallel MoE Serving | 25. MoE Serving & Training |
| [2610.11899](https://arxiv.org/abs/2610.11899) | Forms of LLM-Integrated Applications from LLM-Chats to Autonomous AI Agent System | 27. Agents, Latent Communication & Evaluation |
| [2610.08312](https://arxiv.org/abs/2610.08312) | CoDe-LoRA: Mitigating the Orthogonality Dilemma in Continual Learning of LLMs via Knowledge Consolidation and Decoupling | 28. Long-Context, RAG & Memory |
| [2608.04419](https://arxiv.org/abs/2608.04419) | SPOT: Sparse Probing and Outcome Calibration | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2610.21378](https://arxiv.org/abs/2610.21378) | DPA-MoE** — makes routed experts **any-precision at runtime* | 31. MoE — Method Detail |
| [2610.22127](https://arxiv.org/abs/2610.22127) | Explaining the Roles of Experts in MoE LLMs for Personalization | 31. MoE — Method Detail |
| [2610.22454](https://arxiv.org/abs/2610.22454) | — Where Prefill Expert Reduction Hurts MoE Models.** Running | 31. MoE — Method Detail |
| [2610.23185](https://arxiv.org/abs/2610.23185) | A Stronger Teacher Within** — the MoE itself contains a stro | 31. MoE — Method Detail |
| [2610.25425](https://arxiv.org/abs/2610.25425) | Mixture-of-Memories** — applies the MoE idea to memory: a fr | 31. MoE — Method Detail |
| [2610.25999](https://arxiv.org/abs/2610.25999) | TempoMoE: Identifying and Steering Fast-Slow Thinking Experts | 31. MoE — Method Detail |
| [2610.26370](https://arxiv.org/abs/2610.26370) | An Empirical Study of Parameter-Efficient Fine-Tuning for MoE LLMs | 31. MoE — Method Detail |
| [2610.26991](https://arxiv.org/abs/2610.26991) | 3D-MoE** — hardware/software co-design for decode on 3D-stac | 31. MoE — Method Detail |
| [2610.27598](https://arxiv.org/abs/2610.27598) | Meta Expert** — hierarchical MoE stores topologically indepe | 31. MoE — Method Detail |
| [2610.29355](https://arxiv.org/abs/2610.29355) | GaP-MoE** — attacks representation collapse (experts converg | 31. MoE — Method Detail |
| [2610.29395](https://arxiv.org/abs/2610.29395) | CertMoE: Robustness Certification for MoE LLMs via Routing-Aware Smoothing | 31. MoE — Method Detail |
| [2610.29498](https://arxiv.org/abs/2610.29498) | A Strong MoE Is All You Need for Process Supervision | 31. MoE — Method Detail |
| [2610.30779](https://arxiv.org/abs/2610.30779) | ProQuant** — weight-only PTQ for MoE with two named failure | 31. MoE — Method Detail |
| [2610.32009](https://arxiv.org/abs/2610.32009) | GS-MoE** — training-free | 31. MoE — Method Detail |
| [2610.32229](https://arxiv.org/abs/2610.32229) | — Training an MoE LLM in MXFP4.** Open recipe (ALTO) for GPT | 31. MoE — Method Detail |
| [2610.34582](https://arxiv.org/abs/2610.34582) | HobbyLM** — a small-MoE recipe worth stealing wholesale: fin | 31. MoE — Method Detail |
| [2610.23006](https://arxiv.org/abs/2610.23006) | — Efficient CPU-GPU Collaborative MoE Inference via Adaptive | 32. Expert Streaming & Offloaded Decode — Method Detail |
| [2610.26171](https://arxiv.org/abs/2610.26171) | CEMA-Router (infrastructure-aware batch routing across cloud | 34. Serving, Scheduling & Systems |
| [2607.28097](https://arxiv.org/abs/2607.28097) | From Expert Reduction to Behavioral Divergence | 5. MoE (Mixture of Experts) |
| [2608.00916](https://arxiv.org/abs/2608.00916) | Tevatron Meets Megatron | 5. MoE (Mixture of Experts) |
| [2608.02989](https://arxiv.org/abs/2608.02989) | AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets | 5. MoE (Mixture of Experts) |
| [2608.04401](https://arxiv.org/abs/2608.04401) | Elbow-Based MoE Routing | 5. MoE (Mixture of Experts) |
| [2608.04407](https://arxiv.org/abs/2608.04407) | MESH: Memory-Efficient Sinkhorn Optimization for MoE Training | 5. MoE (Mixture of Experts) |
| [2608.04454](https://arxiv.org/abs/2608.04454) | Beyond Global Routing Aggregation: Phase-Aware Expert Merging for MoE VLMs | 5. MoE (Mixture of Experts) |
| [2608.05303](https://arxiv.org/abs/2608.05303) | EdgeXpert | 5. MoE (Mixture of Experts) |
| [2401.08383](https://arxiv.org/abs/2401.08383) | ExFlow: Inter-Layer Expert Affinity for Accelerating MoE Inference | 54. Expert prediction, caching and eviction — the policy layer |
| [2411.08982](https://arxiv.org/abs/2411.08982) | Lynx: Dynamic Batch-Aware Expert Selection | 54. Expert prediction, caching and eviction — the policy layer |
| [2504.15299](https://arxiv.org/abs/2504.15299) | D²MoE: Dual Routing and Dynamic Scheduling for On-Device MoE | 54. Expert prediction, caching and eviction — the policy layer |
| [2608.11688](https://arxiv.org/abs/2608.11688) | APEX: Adaptive Expert Prefetching for Edge MoE | 54. Expert prediction, caching and eviction — the policy layer |
| [2609.04895](https://arxiv.org/abs/2609.04895) | Cache-Aware Joint Router Adaptation | 54. Expert prediction, caching and eviction — the policy layer |
| [2609.38090](https://arxiv.org/abs/2609.38090) | Mira: Adaptive Caching and Predictive Expert Staging | 54. Expert prediction, caching and eviction — the policy layer |
| [2402.07033](https://arxiv.org/abs/2402.07033) | Fiddler: CPU-GPU Orchestration for Fast MoE Inference | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2606.10493](https://arxiv.org/abs/2606.10493) | Cloud-Grade SLOs for Local MoE Inference through CPU-GPU Hybrid Design | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.18063](https://arxiv.org/abs/2609.18063) | The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2610.05123](https://arxiv.org/abs/2610.05123) | HiNa-MoE: Non-Intrusive MoE Inference on CPUs with AMX Matrix Engines | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2610.09424](https://arxiv.org/abs/2610.09424) | CoMoE: Democratizing MoE Inference on Commodity GPUs | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2410.12247](https://arxiv.org/abs/2410.12247) | EPS-MoE: Expert Pipeline Scheduler | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2411.11217](https://arxiv.org/abs/2411.11217) | MoE-Lightning: High-Throughput MoE Inference on Memory-Constrained GPUs | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2412.07067](https://arxiv.org/abs/2412.07067) | MoE-CAP: Benchmarking Cost, Accuracy and Performance of Sparse MoE Systems | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2412.14219](https://arxiv.org/abs/2412.14219) | A Survey on Inference Optimization Techniques for MoE Models | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2503.09716](https://arxiv.org/abs/2503.09716) | MoE-Gen: Module-Based Batching for Single-GPU MoE | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2504.09345](https://arxiv.org/abs/2504.09345) | MoE-Lens: Toward the Hardware Limit of MoE Serving | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2509.17863](https://arxiv.org/abs/2509.17863) | Expert-as-a-Service (EaaS) | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2510.08055](https://arxiv.org/abs/2510.08055) | From Tokens to Layers: Layered Prefill for Stall-Free MoE Scheduling | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2512.13525](https://arxiv.org/abs/2512.13525) | Janus: Disaggregating Attention and Experts | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2601.01310](https://arxiv.org/abs/2601.01310) | Tarragon: Resilient MoE Inference | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2602.21140](https://arxiv.org/abs/2602.21140) | ReviveMoE: Fast Recovery for Hardware Failures in Large-Scale MoE | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2603.06350](https://arxiv.org/abs/2603.06350) | MoEless: Serverless Experts | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2605.10670](https://arxiv.org/abs/2605.10670) | EEP: Surviving Partial Rank Failures in Wide Expert-Parallel MoE | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2606.24506](https://arxiv.org/abs/2606.24506) | CrossPool: Multi-LLM Serving for Cold MoE Models | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2410.06270](https://arxiv.org/abs/2410.06270) | Mixture Compressor for MoE LLMs | 59. Quantization and low-bit execution |
| [2609.04244](https://arxiv.org/abs/2609.04244) | MonoMoE: Fused Mega-kernel for Quantized MoE Decoding | 59. Quantization and low-bit execution |
| [2611.01704](https://arxiv.org/abs/2611.01704) | MatMoE: Matryoshka MoE with Dynamic Mixed-Precision | 59. Quantization and low-bit execution |
| [2406.00023](https://arxiv.org/abs/2406.00023) | Expert-Token Resonance MoE: Bidirectional Routing | 60. Routing, load balancing and expert specialization |
| [2408.15664](https://arxiv.org/abs/2408.15664) | Loss-Free Balancing: Auxiliary-Loss-Free Load Balancing | 60. Routing, load balancing and expert specialization |
| [2504.01337](https://arxiv.org/abs/2504.01337) | C2R: Collaboration-Constrained Routing | 60. Routing, load balancing and expert specialization |
| [2505.22323](https://arxiv.org/abs/2505.22323) | Advancing Expert Specialization for Better MoE | 60. Routing, load balancing and expert specialization |
| [2506.07366](https://arxiv.org/abs/2506.07366) | MoE-GPS: Guidelines for Prediction Strategy in Dynamic Expert Duplication | 60. Routing, load balancing and expert specialization |
| [2506.09351](https://arxiv.org/abs/2506.09351) | DIVE into MoE: Dense-to-MoE Reconstruction | 60. Routing, load balancing and expert specialization |
| [2506.14038](https://arxiv.org/abs/2506.14038) | Load Balancing with Similarity-Preserving Routers | 60. Routing, load balancing and expert specialization |
| [2508.12801](https://arxiv.org/abs/2508.12801) | Maximum Score Routing | 60. Routing, load balancing and expert specialization |
| [2509.19781](https://arxiv.org/abs/2509.19781) | Tanbr: Task-Aware Expert Merging for Online MoE Inference | 60. Routing, load balancing and expert specialization |
| [2510.02345](https://arxiv.org/abs/2510.02345) | Dynamic Expert Clustering with Structured Compression | 60. Routing, load balancing and expert specialization |
| [2510.16138](https://arxiv.org/abs/2510.16138) | NAMEx: Expert Merging with Nash Bargaining | 60. Routing, load balancing and expert specialization |
| [2510.19366](https://arxiv.org/abs/2510.19366) | MoE-Prism: Disentangling Monolithic Experts for Elastic Services | 60. Routing, load balancing and expert specialization |
| [2603.08960](https://arxiv.org/abs/2603.08960) | The qs Inequality: The Double Penalty of MoE at Inference | 60. Routing, load balancing and expert specialization |
| [2604.00801](https://arxiv.org/abs/2604.00801) | Routing-Free MoE | 60. Routing, load balancing and expert specialization |
| [2604.01622](https://arxiv.org/abs/2604.01622) | Expert-Choice Routing for Diffusion LMs | 60. Routing, load balancing and expert specialization |
| [2604.04230](https://arxiv.org/abs/2604.04230) | Three Phases of Expert Routing | 60. Routing, load balancing and expert specialization |
| [2605.24817](https://arxiv.org/abs/2605.24817) | RouteScan: Auditing MoE Safety via Routing Telemetry | 60. Routing, load balancing and expert specialization |
| [2609.32581](https://arxiv.org/abs/2609.32581) | HERO-MoE: Historical Expert Routing | 60. Routing, load balancing and expert specialization |
| [2610.07348](https://arxiv.org/abs/2610.07348) | Stepped MoE: Segment-Level Routing with Configurable Inference Complexity | 60. Routing, load balancing and expert specialization |
| [2611.06147](https://arxiv.org/abs/2611.06147) | SafeStart: The Safety Cost of Active Expert Reduction | 60. Routing, load balancing and expert specialization |
| [2609.34447](https://arxiv.org/abs/2609.34447) | Unbiased Top-k Estimation for On-Policy Distillation | 65. Training, post-training and distillation |
| [2404.02258](https://arxiv.org/abs/2404.02258) | Mixture-of-Depths: Dynamically allocating compute in transformer-based language models | 70. Skipping layers — and the difference between skipping and saving time |
| [2410.13184](https://arxiv.org/abs/2410.13184) | Router-Tuning: A Simple and Effective Approach for Enabling Dynamic-Depth in Transformers | 70. Skipping layers — and the difference between skipping and saving time |
| [2510.12773](https://arxiv.org/abs/2510.12773) | Dr.LLM: Dynamic Layer Routing in LLMs | 70. Skipping layers — and the difference between skipping and saving time |
| [2608.05608](https://arxiv.org/abs/2608.05608) | GAUGE: Granularity-Adaptive Counterfactual Gating of Evidence | 9. Interpretability / Steering / Safety |
| [2608.04084](https://arxiv.org/abs/2608.04084) | SpecDrop | D. Growing / elastic models (adapt to available resources over time) |
| [2608.05358](https://arxiv.org/abs/2608.05358) | DG-FedReuse | E. Split / distributed mechanisms (any weak node participates) |
| [2607.20481](https://arxiv.org/abs/2607.20481) | Routing Without Training: Controllable-Ratio LLM Offloading via Reliability Gating | Summary: which mechanism to steal for which goal |

## 5. Expert FFN (0)

_No paper in the digest specifically covers this component._

> The digest has no paper dedicated to the expert FFN's internal structure; it is treated as part of the MoE router / expert-store cluster. See `../LLM_ENGINE_COMPONENTS.md` §2.5.

## 6. Expert store + LRU hot cache (109)

| arXiv | Title | Part |
|---|---|---|
| [2608.01247](https://arxiv.org/abs/2608.01247) | RestoreKV: Recovering Full-Cache Behavior Under Aggressive Query-Agnostic KV Eviction | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.02032](https://arxiv.org/abs/2608.02032) | DART: Decoded Attention over Recurrent States | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.00860](https://arxiv.org/abs/2608.00860) | Kilobyte Models | 13. VRAM Reduction (weights + KV cache + activation) |
| [2608.04428](https://arxiv.org/abs/2608.04428) | Deltoris | 14. Model Streaming from Disk / Offload / Weight Swapping |
| [2608.00720](https://arxiv.org/abs/2608.00720) | CascadeLUT | 15. CPU-Based Inference |
| [2607.29659](https://arxiv.org/abs/2607.29659) | GQ-FSL: Green Quantized Federated Split Learning | 16. Distributed Inference over Network / Collaborative |
| [2610.10381](https://arxiv.org/abs/2610.10381) | ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.11245](https://arxiv.org/abs/2610.11245) | Read What Matters: Query-Adaptive Quantization for KV Caches | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.12514](https://arxiv.org/abs/2610.12514) | CORAL-KV: Compact Cross-Layer Prediction and Residual Coding for Autoregressive Video KV Caches | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.14475](https://arxiv.org/abs/2610.14475) | EdgeLLM-Nano: Auditing Polar-Guided Key-Cache Compression and Consistency-Anchored Pruning on a 33.6 MB On-Device Language Model | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.14754](https://arxiv.org/abs/2610.14754) | GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.17970](https://arxiv.org/abs/2610.17970) | AlignPred: Error-Controlled KV Cache Compression via Alignment and Predictive Coding | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.18026](https://arxiv.org/abs/2610.18026) | ChampionKV: Head-Wise Adaptive Budget Allocation for KV Cache Compression | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.18642](https://arxiv.org/abs/2610.18642) | MultiAlloc: Budget-Aware Precision Allocation for KV Cache Quantization | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.15186](https://arxiv.org/abs/2610.15186) | SAFE-KV: Causal Suffix Repair for Behavior-Preserving Non-Prefix KV Cache Reuse in RAG | 20. Cross-Model / Cross-Agent KV Reuse (zero-prefill handoff) — the breakout cluster |
| [2610.15509](https://arxiv.org/abs/2610.15509) | CacheLink: Functional KV Transport for Zero-Prefill Cross-Model Context Handoff | 20. Cross-Model / Cross-Agent KV Reuse (zero-prefill handoff) — the breakout cluster |
| [2610.07593](https://arxiv.org/abs/2610.07593) | TRANSIT: Transparent Scale-in for Multi-Node LLM Training | 24. Serving & Scheduling Systems |
| [2610.09657](https://arxiv.org/abs/2610.09657) | Fast and Memory Efficient Offload Training Framework with Hybrid XPU Computation | 24. Serving & Scheduling Systems |
| [2610.14686](https://arxiv.org/abs/2610.14686) | Vesta: Queueing-Aware LLM Scheduling for Real-World Workloads | 24. Serving & Scheduling Systems |
| [2610.07782](https://arxiv.org/abs/2610.07782) | Persistent Memory in Multi-Agent LLM Inference: What It Costs, What It Buys, and When You Can Tell | 28. Long-Context, RAG & Memory |
| [2610.22863](https://arxiv.org/abs/2610.22863) | — Understanding KV Residency in Production-Scale Agentic Wor | 29. KV Cache — Method Detail |
| [2610.28577](https://arxiv.org/abs/2610.28577) | Cache Engineering for Agents** — the agent controls its own | 29. KV Cache — Method Detail |
| [2610.29792](https://arxiv.org/abs/2610.29792) | MAPS: Macro-Adaptive Parallel Reasoning for Regulating Search Momentum in RAG | 29. KV Cache — Method Detail |
| [2610.29820](https://arxiv.org/abs/2610.29820) | UlaCache** — **unified logical address space** spanning GPU | 29. KV Cache — Method Detail |
| [2610.30791](https://arxiv.org/abs/2610.30791) | Gandalf** — SSD wear is the hidden cost of KV offload: in mu | 29. KV Cache — Method Detail |
| [2610.33625](https://arxiv.org/abs/2610.33625) | RAQ-MLA** — the MLA cache is not keys and values: it holds a | 29. KV Cache — Method Detail |
| [2610.28947](https://arxiv.org/abs/2610.28947) | — Is 2:4 Sparsity Still Worth It?** At equal bits with spars | 32. Expert Streaming & Offloaded Decode — Method Detail |
| [2610.31479](https://arxiv.org/abs/2610.31479) | — Evaluating the Applicability of LLM Inference Optimization | 32. Expert Streaming & Offloaded Decode — Method Detail |
| [2610.33404](https://arxiv.org/abs/2610.33404) | — COPE.** Offloading-policy rankings are **not portable**: m | 32. Expert Streaming & Offloaded Decode — Method Detail |
| [2610.34721](https://arxiv.org/abs/2610.34721) | — Prefetch-Steered Routing (PSR).** | 32. Expert Streaming & Offloaded Decode — Method Detail |
| [2610.38355](https://arxiv.org/abs/2610.38355) | FlatCake** — a flat KV storage architecture that exposes hos | 38. KV Cache — Placement, Eviction and Codecs (Method Detail) |
| [2610.39216](https://arxiv.org/abs/2610.39216) | PDScope** — on the same CPU–GPU node prefill is compute-boun | 39. MoE on Constrained Hardware — Offload, Paging and Precision-on-Demand (Method Detail) |
| [2611.03173](https://arxiv.org/abs/2611.03173) | PagedMoE** — one expert state stored once with prefix-compat | 39. MoE on Constrained Hardware — Offload, Paging and Precision-on-Demand (Method Detail) |
| [2611.04794](https://arxiv.org/abs/2611.04794) | Bevy** — prefetching can be harmful when there is an expert | 39. MoE on Constrained Hardware — Offload, Paging and Precision-on-Demand (Method Detail) |
| [2610.41822](https://arxiv.org/abs/2610.41822) | TVQ** — vector-quantized KV cache; 2.5–4.0× speedup with ≤3% | 41. Low-Bit and the Memory Hierarchy |
| [2611.01022](https://arxiv.org/abs/2611.01022) | Jet-QSparse** — training-free NVFP4 cache storage with nativ | 42. Sparse Attention — the Indexer Is the Cost |
| [2610.38809](https://arxiv.org/abs/2610.38809) | CACPU (cache-blocked CPU attention for concurrent long prefi | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2410.17954](https://arxiv.org/abs/2410.17954) | ExpertFlow: Predictive Expert Caching and Token Scheduling | 54. Expert prediction, caching and eviction — the policy layer |
| [2410.22134](https://arxiv.org/abs/2410.22134) | ProMoE: Fast MoE Serving with Proactive Caching | 54. Expert prediction, caching and eviction — the policy layer |
| [2502.12224](https://arxiv.org/abs/2502.12224) | Fate: Fast Edge Inference of MoE via Cross-Layer Gate | 54. Expert prediction, caching and eviction — the policy layer |
| [2508.17137](https://arxiv.org/abs/2508.17137) | MoE-Beyond: Learning-Based Expert Activation Prediction on Edge | 54. Expert prediction, caching and eviction — the policy layer |
| [2509.07379](https://arxiv.org/abs/2509.07379) | DuoServe-MoE: Dual-Phase Expert Prefetch and Caching | 54. Expert prediction, caching and eviction — the policy layer |
| [2509.23638](https://arxiv.org/abs/2509.23638) | LayerScope/PreScope: Predictive Cross-Layer Scheduling (multi-batch, legacy servers) | 54. Expert prediction, caching and eviction — the policy layer |
| [2510.12357](https://arxiv.org/abs/2510.12357) | MoBiLE: MoE Inference on a Consumer GPU with Big-Little Experts | 54. Expert prediction, caching and eviction — the policy layer |
| [2510.26730](https://arxiv.org/abs/2510.26730) | ExpertFlow: Adaptive Expert Scheduling and Memory Coordination | 54. Expert prediction, caching and eviction — the policy layer |
| [2511.10676](https://arxiv.org/abs/2511.10676) | Pre-Attention Expert Prediction and Prefetching | 54. Expert prediction, caching and eviction — the policy layer |
| [2512.03927](https://arxiv.org/abs/2512.03927) | OD-MoE: On-Demand Expert Loading for Cacheless Edge-Distributed MoE | 54. Expert prediction, caching and eviction — the policy layer |
| [2512.12990](https://arxiv.org/abs/2512.12990) | SliceMoE: Bit-Sliced Expert Caching under Miss-Rate Constraints | 54. Expert prediction, caching and eviction — the policy layer |
| [2601.21198](https://arxiv.org/abs/2601.21198) | ZipMoE: Lossless Compression and Cache-Affinity Scheduling | 54. Expert prediction, caching and eviction — the policy layer |
| [2605.27081](https://arxiv.org/abs/2605.27081) | ReMoE: Expert Reuse via Router Fine-Tuning | 54. Expert prediction, caching and eviction — the policy layer |
| [2607.24787](https://arxiv.org/abs/2607.24787) | SpecPrefetch: Parameter-Efficient Expert Prefetching | 54. Expert prediction, caching and eviction — the policy layer |
| [2608.21614](https://arxiv.org/abs/2608.21614) | SAEM: Stage-Aware Expert Management for CoT Reasoning | 54. Expert prediction, caching and eviction — the policy layer |
| [2609.12978](https://arxiv.org/abs/2609.12978) | SeqMoE: Predictive and Graph-Compatible Offloading | 54. Expert prediction, caching and eviction — the policy layer |
| [2609.33385](https://arxiv.org/abs/2609.33385) | OLED-MoE: Inter-Iteration Locality-Aware Expert Offloading for dLLMs | 54. Expert prediction, caching and eviction — the policy layer |
| [2610.01265](https://arxiv.org/abs/2610.01265) | RapidMoE: Adaptive Residual Offloading | 54. Expert prediction, caching and eviction — the policy layer |
| [2610.01950](https://arxiv.org/abs/2610.01950) | MoE-CORE: Coordinated Expert Offloading and Residency | 54. Expert prediction, caching and eviction — the policy layer |
| [2610.40305](https://arxiv.org/abs/2610.40305) | Rimuru: Unified Memory Management via Elastic Expert Offloading | 54. Expert prediction, caching and eviction — the policy layer |
| [2611.15842](https://arxiv.org/abs/2611.15842) | Fewer Expert Transfers Without Changing Routing: Expert Eviction for Offloading | 54. Expert prediction, caching and eviction — the policy layer |
| [2411.01433](https://arxiv.org/abs/2411.01433) | HOBBIT: Mixed Precision Expert Offloading | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2502.05370](https://arxiv.org/abs/2502.05370) | FineMoE: Taming the Latency-Memory Trade-Off via Fine-Grained Expert Offloading | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2508.06978](https://arxiv.org/abs/2508.06978) | SSD Offloading for MoE Weights Considered Harmful in Energy Efficiency | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2602.03495](https://arxiv.org/abs/2602.03495) | DALI: Workload-Aware Offloading for Local-PC MoE Inference | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2603.01058](https://arxiv.org/abs/2603.01058) | TriMoE: GPU + AMX-Enabled CPU + DIMM-NDP Offloading | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2607.22785](https://arxiv.org/abs/2607.22785) | FusionML: CPU+GPU Co-Execution on Unified-Memory Apple Silicon | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.01338](https://arxiv.org/abs/2609.01338) | mzCache: On-Device LLM Memory Management under Multitasking | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.11744](https://arxiv.org/abs/2609.11744) | py-kvcache: External KV Caching for vLLM with NVMe SSDs | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.14507](https://arxiv.org/abs/2609.14507) | WriteScope: Physically Partitioned KVCache Format for CPU-GPU Load Balancing | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.18110](https://arxiv.org/abs/2609.18110) | SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE on a Consumer PC | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.21172](https://arxiv.org/abs/2609.21172) | TierKV: Predictive Multi-Tier KV Caching for Long-Context On-Device LLMs | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.26828](https://arxiv.org/abs/2609.26828) | LM-CXD: Chunk-Aware KV Cache Management for CXL-SSDs | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.35065](https://arxiv.org/abs/2609.35065) | TempoKV: Timely Staging of KV Caches for Memory-Semantic Flash | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2611.11533](https://arxiv.org/abs/2611.11533) | Ostinato: Low-Latency CPU-GPU MoE Inference for Local Agents | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2504.05897](https://arxiv.org/abs/2504.05897) | HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2604.15039](https://arxiv.org/abs/2604.15039) | PrfaaS: Prefill as a Service, KV Cache Across Datacenters | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2309.06180](https://arxiv.org/abs/2309.06180) | PagedAttention / vLLM: Efficient Memory Management for LLM Serving | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2312.07104](https://arxiv.org/abs/2312.07104) | SGLang / RadixAttention: Structured Language Model Programs | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2412.03594](https://arxiv.org/abs/2412.03594) | BatchLLM: Global Prefix Sharing for Large Batched Inference | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2507.19823](https://arxiv.org/abs/2507.19823) | HCAttention: Extreme KV Compression via Heterogeneous Attention Computing | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2508.06526](https://arxiv.org/abs/2508.06526) | PiKV: KV Cache Management for MoE | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2509.00579](https://arxiv.org/abs/2509.00579) | KVComp: LLM-Aware Lossy Compression for KV Cache | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2511.06010](https://arxiv.org/abs/2511.06010) | MoSKA: Mixture of Shared KV Attention | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2609.28870](https://arxiv.org/abs/2609.28870) | When Fancy Eviction Fails: Cache Replacement for LLM Prefix Reuse | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.02713](https://arxiv.org/abs/2610.02713) | WakeKV: Reactive, Reversible KV Residency | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.02815](https://arxiv.org/abs/2610.02815) | iS-KV: Online Low-Rank KV Compression via Block-Incremental SVD | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.02953](https://arxiv.org/abs/2610.02953) | SlimKV: Joint Token-Feature Compression with Reconstruction-Free Beacon Attention | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.03198](https://arxiv.org/abs/2610.03198) | KV²: A Self-Refining KV Cache | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.05685](https://arxiv.org/abs/2610.05685) | BreadthKV: Precision-Count Trade-offs for Decode-Time KV Compression in Long CoT | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.06286](https://arxiv.org/abs/2610.06286) | DeferKV: Rethinking Eviction Timing for One-Shot Compression | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.06927](https://arxiv.org/abs/2610.06927) | AttSVD: Prompt-Adaptive Low-Rank KV Compression | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.07643](https://arxiv.org/abs/2610.07643) | LORE-KV: Monte Carlo Estimation for KV Cache Eviction | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.08811](https://arxiv.org/abs/2610.08811) | KVFetch: Temporal Prefetching for the Missing Half of Compression | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.09827](https://arxiv.org/abs/2610.09827) | Dual-QK: Prunable 2-bit KV Caches | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2609.23900](https://arxiv.org/abs/2609.23900) | LumoTree: Path-Parallel Verification for Hybrid Models | 58. Speculative decoding and multi-token prediction |
| [2609.33184](https://arxiv.org/abs/2609.33184) | SpecStream: Resource-Efficient Speculation for Long-Context Serving | 58. Speculative decoding and multi-token prediction |
| [2607.28292](https://arxiv.org/abs/2607.28292) | CACHE-UK: Stability-Aware Memory Editor for Quantized LLMs | 6. Quantization / Compression |
| [2401.04088](https://arxiv.org/abs/2401.04088) | Mixtral of Experts | 62. The models the docs target |
| [2409.02060](https://arxiv.org/abs/2409.02060) | OLMoE: Open Mixture-of-Experts Language Models | 62. The models the docs target |
| [2605.31268](https://arxiv.org/abs/2605.31268) | Mellum2 Technical Report | 62. The models the docs target |
| [2504.03664](https://arxiv.org/abs/2504.03664) | PIPO: Pipelined Offloading for Efficient Inference on Consumer Devices | 67. The cost model that decides which lever works |
| [2312.12456](https://arxiv.org/abs/2312.12456) | PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU | 68. The schedule — overlapping the transfer with something useful |
| [2505.10259](https://arxiv.org/abs/2505.10259) | SpecOffload: Unlocking Latent GPU Capacity for LLM Inference on Resource-Constrained Devices | 68. The schedule — overlapping the transfer with something useful |
| [2512.21835](https://arxiv.org/abs/2512.21835) | LOIP: Collaborative Lossless LLM Inference Serving with Offloading-based Pipeline Parallelism on Edge Devices | 68. The schedule — overlapping the transfer with something useful |
| [2607.10183](https://arxiv.org/abs/2607.10183) | ATSInfer: Automated Tensor Scheduling for Hybrid CPU-GPU LLM Inference on Consumer Devices | Summary: which mechanism to steal for which goal |
| [2607.26475](https://arxiv.org/abs/2607.26475) | DualDecoder: Accelerate Long Context LLM Inference by Predictive Prefetch | Summary: which mechanism to steal for which goal |
| [2608.05926](https://arxiv.org/abs/2608.05926) | BALANCE: Hybrid Autoregressive-Speculative LLM Inference in Wireless Edge Networks | Summary: which mechanism to steal for which goal |
| [2608.06557](https://arxiv.org/abs/2608.06557) | Cascade: Exploiting SLO-Aware Latency Budget for Fair and High Goodput LLM Inference Serving | Summary: which mechanism to steal for which goal |
| [2608.07009](https://arxiv.org/abs/2608.07009) | HiSparse: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management | Summary: which mechanism to steal for which goal |
| [2608.08097](https://arxiv.org/abs/2608.08097) | OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching | Summary: which mechanism to steal for which goal |
| [2608.08910](https://arxiv.org/abs/2608.08910) | Tied Trit-Planes: Persistent Folded Format for Disk-Streamed MoE Serving | Summary: which mechanism to steal for which goal |

## 7. KV cache (contiguous) (40)

| arXiv | Title | Part |
|---|---|---|
| [2607.28627](https://arxiv.org/abs/2607.28627) | ReToken: One Token to Improve Vision-Language Models | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.01672](https://arxiv.org/abs/2608.01672) | Learning What to Remember: Test-Time Training via Context Distillation | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.02515](https://arxiv.org/abs/2608.02515) | LiveMem: Maintaining Memory State Continuity in Long-Running LLM Inference | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.02691](https://arxiv.org/abs/2608.02691) | Output-Aware Rotation for INT2 KV-Cache Quantization | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.02901](https://arxiv.org/abs/2608.02901) | AnchorKV: Anchor-Residual KV Cache Compression | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.03893](https://arxiv.org/abs/2608.03893) | Cross-Model KV Cache Transfer in LLM Families | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.04074](https://arxiv.org/abs/2608.04074) | Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.05326](https://arxiv.org/abs/2608.05326) | QEvict: Recoverable Quantized KV Eviction | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.06291](https://arxiv.org/abs/2608.06291) | BaKron: Kronecker-Factored Hessian Quantization | 13. VRAM Reduction (weights + KV cache + activation) |
| [2610.15384](https://arxiv.org/abs/2610.15384) | E8 Lattice Key Quantization for Low-Bit KV-Cache Compression | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.15721](https://arxiv.org/abs/2610.15721) | To Cache or Not to Cache: Understanding and Mitigating Safety Incompatibility in Cross-Model KV Cache Reuse | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.17966](https://arxiv.org/abs/2610.17966) | BELT: BEhavior-Aligned Low-Rank KV Cache Compression with Learned Top-k Rank Allocation | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.11358](https://arxiv.org/abs/2610.11358) | RaReCache: Bridging the Gap in Cross-Model KV Cache Reuse via Rank disagreement-based Selective Recomputation | 20. Cross-Model / Cross-Agent KV Reuse (zero-prefill handoff) — the breakout cluster |
| [2610.15095](https://arxiv.org/abs/2610.15095) | Swarm Telepathy: Prefill-Free KV-Cache Transfer Across Families | 20. Cross-Model / Cross-Agent KV Reuse (zero-prefill handoff) — the breakout cluster |
| [2610.16165](https://arxiv.org/abs/2610.16165) | Think Before You Speak: Enabling Training-Free Latent Communication Between Language Models | 20. Cross-Model / Cross-Agent KV Reuse (zero-prefill handoff) — the breakout cluster |
| [2610.18014](https://arxiv.org/abs/2610.18014) | LatentRemedy: Efficient Remedy For Non-Prefix KV Cache Reuse in Multi-Agent Systems | 20. Cross-Model / Cross-Agent KV Reuse (zero-prefill handoff) — the breakout cluster |
| [2610.14448](https://arxiv.org/abs/2610.14448) | KV4-RL: Unlocking Faster Asynchronous Rollouts for RLVR with INT4 KV Cache Quantization | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.21165](https://arxiv.org/abs/2610.21165) | — Survey: From Long Context to Selective Memory.** Reframes | 29. KV Cache — Method Detail |
| [2610.21500](https://arxiv.org/abs/2610.21500) | — When the KV Cache Is Slower Than the GPU** (GLM-5.3 | 29. KV Cache — Method Detail |
| [2610.22172](https://arxiv.org/abs/2610.22172) | EdgeFlow** — for geo-distributed edge shards | 29. KV Cache — Method Detail |
| [2610.22273](https://arxiv.org/abs/2610.22273) | Librarian Agents: Training LLMs to Curate Long-Context Workspaces | 29. KV Cache — Method Detail |
| [2610.24179](https://arxiv.org/abs/2610.24179) | KVCompass** — argues KV discovery is *structurally harder th | 29. KV Cache — Method Detail |
| [2610.24499](https://arxiv.org/abs/2610.24499) | TideKV** — attacks the *construction* peak | 29. KV Cache — Method Detail |
| [2610.25456](https://arxiv.org/abs/2610.25456) | System X** — small-scope but clean: a decision model that | 29. KV Cache — Method Detail |
| [2610.29544](https://arxiv.org/abs/2610.29544) | RISK-KV** — don't ship every layer. Use exact KV on both sid | 29. KV Cache — Method Detail |
| [2610.30132](https://arxiv.org/abs/2610.30132) | LongZero: Enhancing Long-Context Reasoning from Zero Data | 29. KV Cache — Method Detail |
| [2610.30206](https://arxiv.org/abs/2610.30206) | MoEZip** — the MoE-specific failure mode of KV eviction: dro | 29. KV Cache — Method Detail |
| [2610.31098](https://arxiv.org/abs/2610.31098) | RIFT** — names **decode staleness**: selection-based KV comp | 29. KV Cache — Method Detail |
| [2610.31633](https://arxiv.org/abs/2610.31633) | BeNice!** — looped (recurrent-depth) models generate an inde | 29. KV Cache — Method Detail |
| [2610.33076](https://arxiv.org/abs/2610.33076) | Double KV Cache on Apple Silicon** — a five-way bake-off on | 29. KV Cache — Method Detail |
| [2610.33719](https://arxiv.org/abs/2610.33719) | ZipFusion** — prior lossless KV codecs decompress back into | 29. KV Cache — Method Detail |
| [2610.34731](https://arxiv.org/abs/2610.34731) | MCF** — stage-adaptive KV *layout* transitions: during early | 29. KV Cache — Method Detail |
| [2607.28495](https://arxiv.org/abs/2607.28495) | Stage-Replay Divergence Follows the KV Cache | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2610.41480](https://arxiv.org/abs/2610.41480) | KV-cache patching as a tool for locating where a fine-tuned | 46. Agents, Context and Memory |
| [2505.24357](https://arxiv.org/abs/2505.24357) | ReCalKV: Low-Rank KV Compression via Head Reordering and Offline Calibration | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2610.08378](https://arxiv.org/abs/2610.08378) | Lachesis: Lifetime-Aware KV Placement across HBM and High-Bandwidth Flash | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2604.19157](https://arxiv.org/abs/2604.19157) | SAW-INT4: System-Aware 4-Bit KV Quantization for Real Serving | 59. Quantization and low-bit execution |
| [2610.03027](https://arxiv.org/abs/2610.03027) | Tailoring the Quantization Space for 1-Bit KV Compression | 59. Quantization and low-bit execution |
| [2608.04893](https://arxiv.org/abs/2608.04893) | When Does Latent Communication Pay? | 9. Interpretability / Steering / Safety |
| [2607.03876](https://arxiv.org/abs/2607.03876) | AdaptiveSD: A Stability-Aware, Runtime-Adaptive Speculative Decoding Framework for CPU-Constrained LLM Inference | Summary: which mechanism to steal for which goal |

## 8. Attention (51)

| arXiv | Title | Part |
|---|---|---|
| [2608.01651](https://arxiv.org/abs/2608.01651) | Bole: Efficient Tree Speculation for Hybrid-Attention LLMs | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.01662](https://arxiv.org/abs/2608.01662) | LongCat Sparse Attention | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.01676](https://arxiv.org/abs/2608.01676) | Understanding Sparse Attention Selectivity | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.02947](https://arxiv.org/abs/2608.02947) | ATFlash: Per-RoPE-Wavelength Attention Windows | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2608.03228](https://arxiv.org/abs/2608.03228) | SAKI: Score-Aware Low-Rank Key Indexing | 1. KV Cache & Long-Context Efficiency (highest density of wins) |
| [2607.28801](https://arxiv.org/abs/2607.28801) | Benchmarks Are Not Monolithic | 10. Data / Synthetic Data / Curation / Eval |
| [2608.04678](https://arxiv.org/abs/2608.04678) | Kathleen Writes: Autoregressive Generation and Data Scaling Without Attention | 10. Data / Synthetic Data / Curation / Eval |
| [2608.04405](https://arxiv.org/abs/2608.04405) | BinaryPC: Training-Free Hashing Attention | 13. VRAM Reduction (weights + KV cache + activation) |
| [2610.11214](https://arxiv.org/abs/2610.11214) | Bridging KV-Cache Quantization and Linear Attention: From Theory to Pretrained Weight Migration | 19. KV Cache — Compression, Quantization & Eviction |
| [2610.14688](https://arxiv.org/abs/2610.14688) | Accelerating Cross-Model LLM Inference via Attention Map Reuse | 20. Cross-Model / Cross-Agent KV Reuse (zero-prefill handoff) — the breakout cluster |
| [2610.09025](https://arxiv.org/abs/2610.09025) | SPIN: Shadow Predictive Indexer for Sparse Attention | 21. Sparse & Efficient Attention |
| [2610.09186](https://arxiv.org/abs/2610.09186) | The Dichotomy Between Pattern Recognition and Step-by-Step Reasoning | 21. Sparse & Efficient Attention |
| [2610.10871](https://arxiv.org/abs/2610.10871) | Sparse Attention Is Matrix Approximation, Not Choosing from a Bag of Values | 21. Sparse & Efficient Attention |
| [2610.11134](https://arxiv.org/abs/2610.11134) | QUILT: Rethinking Sparse-Attention Prefill through Shared Query Execution | 21. Sparse & Efficient Attention |
| [2610.11201](https://arxiv.org/abs/2610.11201) | PageWeaver: KV-Guided Query Unions for Sparse Attention | 21. Sparse & Efficient Attention |
| [2610.13735](https://arxiv.org/abs/2610.13735) | Orthros: Phase-Aware Heterogeneous Attention for Efficient Transformers | 21. Sparse & Efficient Attention |
| [2610.17959](https://arxiv.org/abs/2610.17959) | Virtual Head Attention | 21. Sparse & Efficient Attention |
| [2610.09346](https://arxiv.org/abs/2610.09346) | OnlineQAT: On-Policy Distillation for Ultra-Low-Bit Large Language Models | 22. Quantization (weights / activations / low-bit recovery) |
| [2610.09639](https://arxiv.org/abs/2610.09639) | On-Policy Distillation Teaches New Skills but Not New Knowledge | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.16592](https://arxiv.org/abs/2610.16592) | Prorsa: Unleashing the Potential of Prefill-Decode Disaggregation in Agentic Reinforcement Learning | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.22579](https://arxiv.org/abs/2610.22579) | MemLLM** — in-storage processing: run the whole attention pi | 29. KV Cache — Method Detail |
| [2610.22985](https://arxiv.org/abs/2610.22985) | Prism Attention** — cross-layer sparse-index sharing loses a | 29. KV Cache — Method Detail |
| [2610.42147](https://arxiv.org/abs/2610.42147) | Latent Sparse Attention (LSA)** — at >1M tokens | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.01320](https://arxiv.org/abs/2611.01320) | Step-dLLM** — for diffusion LMs | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.03200](https://arxiv.org/abs/2611.03200) | CISA** — select fixed-size **KV chunks** from compact summar | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.04313](https://arxiv.org/abs/2611.04313) | Coarse Semantic Blocks** — a prompt-specific index of **larg | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.04671](https://arxiv.org/abs/2611.04671) | LeanSparse** — offloading systems for sparse-attention model | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.06133](https://arxiv.org/abs/2611.06133) | ** — for **hybrid** models | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.07256](https://arxiv.org/abs/2611.07256) | TriAttention** — interactions differ in precision needs: som | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.09700](https://arxiv.org/abs/2611.09700) | HASA** — selection resolution should follow each head's **qu | 42. Sparse Attention — the Indexer Is the Cost |
| [2611.07149](https://arxiv.org/abs/2611.07149) | tests whether attention–FFN disaggregation still pays on GB2 | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2504.02263](https://arxiv.org/abs/2504.02263) | MegaScale-Infer: Disaggregated Expert Parallelism | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2605.28302](https://arxiv.org/abs/2605.28302) | How Far Can Disaggregation Go? Attention-FFN Disaggregation Design Space | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2610.09051](https://arxiv.org/abs/2610.09051) | Universal Attention: A Self-Pruning Transformer | 57. KV cache — placement, eviction, compression, prefix reuse |
| [2608.01528](https://arxiv.org/abs/2608.01528) | Gram-Space: Structure-Preserving Codebook Compression | 6. Quantization / Compression |
| [2608.03579](https://arxiv.org/abs/2608.03579) | Pin Once, Swap Light: Subspace-Aligned Centroid-Residual Training | 6. Quantization / Compression |
| [2406.06484](https://arxiv.org/abs/2406.06484) | Parallelizing Linear Transformers with the Delta Rule over Sequence Length | 61. Attention, positional encoding and linear-attention serving |
| [2504.14366](https://arxiv.org/abs/2504.14366) | What Matters in Linearizing Language Models? | 61. Attention, positional encoding and linear-attention serving |
| [2605.19049](https://arxiv.org/abs/2605.19049) | KVBuffer: IO-Aware Serving for Linear Attention | 61. Attention, positional encoding and linear-attention serving |
| [2609.32114](https://arxiv.org/abs/2609.32114) | Empowering Hybrid Attention Models on NPUs | 61. Attention, positional encoding and linear-attention serving |
| [2610.05842](https://arxiv.org/abs/2610.05842) | HLA: Expressive Hybrid Linear Attention via Chunk-Wise Dynamic Mixing | 61. Attention, positional encoding and linear-attention serving |
| [2409.01141](https://arxiv.org/abs/2409.01141) | Duplex: A Device for MoE + GQA + Continuous Batching | 62. The models the docs target |
| [2412.19437](https://arxiv.org/abs/2412.19437) | DeepSeek-V3 Technical Report | 62. The models the docs target |
| [2303.06865](https://arxiv.org/abs/2303.06865) | FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU | 67. The cost model that decides which lever works |
| [2312.11514](https://arxiv.org/abs/2312.11514) | LLM in a flash: Efficient Large Language Model Inference with Limited Memory | 67. The cost model that decides which lever works |
| [2611.09709](https://arxiv.org/abs/2611.09709) | RidgeFill: Training-Free Late-Layer Cache Fill for Faster Prefill | 70. Skipping layers — and the difference between skipping and saving time |
| [2610.10085](https://arxiv.org/abs/2610.10085) | Activation-Aware Weight Tensorization: A Calibration-Time Preconditioner for Tensor-Network LLM Compression | 71. Tensor-network decomposition — the same function in fewer bytes |
| [2608.02689](https://arxiv.org/abs/2608.02689) | Stuck on "A": Attention-to-Linear Conversion Diagnostic | 8. Distillation / Model Compression |
| [2608.01481](https://arxiv.org/abs/2608.01481) | Interpretable MEG Decoding of Perceived Speech | 9. Interpretability / Steering / Safety |
| [2608.03711](https://arxiv.org/abs/2608.03711) | Attention is Case-Sensitive | 9. Interpretability / Steering / Safety |
| [2608.02938](https://arxiv.org/abs/2608.02938) | LTGA | B. Computation that skips work (CPU / low-end friendly) |

## 9. RMSNorm (0)

_No paper in the digest specifically covers this component._

> No paper in the digest covers RMSNorm specifically; implement per the Mellum2.1 config and validate against the CPU reference.

## 10. RoPE positional encoding (4)

| arXiv | Title | Part |
|---|---|---|
| [2610.15366](https://arxiv.org/abs/2610.15366) | Compositional Performance Modeling of LLM Inference Clusters with Hierarchical KV Caching | 24. Serving & Scheduling Systems |
| [2505.20839](https://arxiv.org/abs/2505.20839) | FireQ: INT4-FP8 Kernel and RoPE-aware Quantization | 59. Quantization and low-bit execution |
| [2605.10414](https://arxiv.org/abs/2605.10414) | GAPE: Gated Adaptive Positional Encoding | 61. Attention, positional encoding and linear-attention serving |
| [2609.34556](https://arxiv.org/abs/2609.34556) | RoPE is Dead, Long Live RoPE: Data-Aware Positional Encodings | 61. Attention, positional encoding and linear-attention serving |

## 11. MTP head (60)

| arXiv | Title | Part |
|---|---|---|
| [2608.03447](https://arxiv.org/abs/2608.03447) | Approximate Speculative Decoding | 2. Reasoning & Test-Time Scaling |
| [2608.04962](https://arxiv.org/abs/2608.04962) | SpecRoll: Fast-Slow Verifier-Feedback Adaptation for Speculative RL Rollouts | 2. Reasoning & Test-Time Scaling |
| [2610.12570](https://arxiv.org/abs/2610.12570) | Contextual Correction of Parallel Drafts for Speculative Decoding | 23. Speculative Decoding |
| [2610.12939](https://arxiv.org/abs/2610.12939) | Surfing the Activation Wave: Analyzing the Information and Geometry of LLM Hidden States for Speculative Decoding | 23. Speculative Decoding |
| [2610.13202](https://arxiv.org/abs/2610.13202) | S3R: Fast and Faithful RL Rollouts via Self-Sparse Speculative Decoding | 23. Speculative Decoding |
| [2610.13708](https://arxiv.org/abs/2610.13708) | Adaptive DHiSparse: Speculative Decoding over a Load-Adaptive KV Hierarchy | 23. Speculative Decoding |
| [2610.15417](https://arxiv.org/abs/2610.15417) | SpecFit: Not All Draft Tokens Cost the Same in Offloaded MoE Inference | 23. Speculative Decoding |
| [2610.18735](https://arxiv.org/abs/2610.18735) | SP2ec: Adaptive Self-Speculative Decoding for Vision-Language Models | 23. Speculative Decoding |
| [2610.34440](https://arxiv.org/abs/2610.34440) | — Speculative Decoding for MoE Models: Expert Bytes | 31. MoE — Method Detail |
| [2610.21436](https://arxiv.org/abs/2610.21436) | HyCo: Hybrid Drafting for Cost-Efficient Mobile-Cloud Speculative Decoding | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.22877](https://arxiv.org/abs/2610.22877) | BS-Spec: BFP-Based Bit-Sharing for Self-Speculative Decoding | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.23787](https://arxiv.org/abs/2610.23787) | DLite** — on agentic traffic | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.25012](https://arxiv.org/abs/2610.25012) | Conjugate Compilation: Self-Improving Agentic Co-Compilation for Speculative Decoding | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.27379](https://arxiv.org/abs/2610.27379) | DStill: Trajectory Consistency Distillation for One-Step Drafting | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.28500](https://arxiv.org/abs/2610.28500) | BitMTP: When Multi-Token Prediction Meets Low-Bit LLMs | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.28619](https://arxiv.org/abs/2610.28619) | AMTP** — MTP must fix its horizon before drafting (all heads | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.29013](https://arxiv.org/abs/2610.29013) | Target Regeneration** — the gains credited to fancy draft-tr | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.29527](https://arxiv.org/abs/2610.29527) | RCSD: Reinforcement and Continual Learning for Domain-Specific Speculative Decoding | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.31819](https://arxiv.org/abs/2610.31819) | Speculative Diffusion is a Tale of Two Tradeoffs | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.32881](https://arxiv.org/abs/2610.32881) | NgramRL: Accelerating RL Post-Training via Rollout-Aware N-gram Speculative Decoding | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.34103](https://arxiv.org/abs/2610.34103) | T2D** — draft-model design as an optimization problem: **lat | 33. Speculative Decoding & Multi-Token Prediction |
| [2610.28671](https://arxiv.org/abs/2610.28671) | SubTernary** — CPU speculative decoding without the systems | 34. Serving, Scheduling & Systems |
| [2610.37778](https://arxiv.org/abs/2610.37778) | MDraft** — for one-step diffusion drafters the mismatch is p | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2610.38968](https://arxiv.org/abs/2610.38968) | TableTune** — vLLM lets operators hand-write a draft-length | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2610.38981](https://arxiv.org/abs/2610.38981) | ** — prior work predicts a concave speedup-vs-batch curve fo | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2611.02297](https://arxiv.org/abs/2611.02297) | FactorSpec** — structured output *should* be the ideal specu | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2611.02846](https://arxiv.org/abs/2611.02846) | SpecOPD** — on-policy supervision need not inherit the seque | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2611.04055](https://arxiv.org/abs/2611.04055) | HybridSpec** — with cheap parallel drafters | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2611.07263](https://arxiv.org/abs/2611.07263) | HyFlash** — on-device parallel drafting has to model long-ra | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2302.01318](https://arxiv.org/abs/2302.01318) | Accelerating LLM Decoding with Speculative Sampling | 58. Speculative decoding and multi-token prediction |
| [2506.20675](https://arxiv.org/abs/2506.20675) | Cascade: Utility-Driven Speculative Decoding for MoE | 58. Speculative decoding and multi-token prediction |
| [2508.21706](https://arxiv.org/abs/2508.21706) | SpecMoEOff: Hiding Offloading Latency with Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2510.01336](https://arxiv.org/abs/2510.01336) | HiSpec: Hierarchical Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2510.10302](https://arxiv.org/abs/2510.10302) | SP-MoE: Speculative Decoding and Prefetching | 58. Speculative decoding and multi-token prediction |
| [2511.14102](https://arxiv.org/abs/2511.14102) | Specter: Quantization-Enabled Multi-Step Speculative Offloading | 58. Speculative decoding and multi-token prediction |
| [2602.01469](https://arxiv.org/abs/2602.01469) | P-EAGLE: Parallel-Drafting EAGLE with Scalable Training | 58. Speculative decoding and multi-token prediction |
| [2602.06036](https://arxiv.org/abs/2602.06036) | DFlash: Block Diffusion for Flash Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2603.19289](https://arxiv.org/abs/2603.19289) | Speculating Experts Accelerates Inference for MoE | 58. Speculative decoding and multi-token prediction |
| [2605.08632](https://arxiv.org/abs/2605.08632) | PARD-2: Target-Aligned Parallel Draft Model | 58. Speculative decoding and multi-token prediction |
| [2606.18394](https://arxiv.org/abs/2606.18394) | JetSpec: Parallel Tree Drafting | 58. Speculative decoding and multi-token prediction |
| [2607.12696](https://arxiv.org/abs/2607.12696) | EcoSpec: Cost-Aware Speculative Decoding for MoE | 58. Speculative decoding and multi-token prediction |
| [2608.21240](https://arxiv.org/abs/2608.21240) | SPICE: Speculative Prefetching with Low-Rank Expert Surrogates | 58. Speculative decoding and multi-token prediction |
| [2609.14643](https://arxiv.org/abs/2609.14643) | BigMoMo: Speculative Decoding for Large MoE on Mobile | 58. Speculative decoding and multi-token prediction |
| [2609.15504](https://arxiv.org/abs/2609.15504) | Evaluating Losslessness in Speculative Decoding Under Finite-Precision Inference | 58. Speculative decoding and multi-token prediction |
| [2609.20186](https://arxiv.org/abs/2609.20186) | SwitchSD: To Copy or Not to Copy | 58. Speculative decoding and multi-token prediction |
| [2609.24150](https://arxiv.org/abs/2609.24150) | Acceptance-Aware Draft Model Training | 58. Speculative decoding and multi-token prediction |
| [2609.24197](https://arxiv.org/abs/2609.24197) | H-Spec: Parallel Speculation Without a Drafter-Side KV Cache | 58. Speculative decoding and multi-token prediction |
| [2609.27396](https://arxiv.org/abs/2609.27396) | DPara: When Parallel Drafter Meets Parallel Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2609.29364](https://arxiv.org/abs/2609.29364) | NebulaSD: Many-for-Many Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2609.36590](https://arxiv.org/abs/2609.36590) | SEED: Self-Speculative Decoding via Implicit Encoder-Decoder | 58. Speculative decoding and multi-token prediction |
| [2610.00888](https://arxiv.org/abs/2610.00888) | Match the Distribution, Not the Compute: Post-Training MTP Heads | 58. Speculative decoding and multi-token prediction |
| [2610.02800](https://arxiv.org/abs/2610.02800) | BitNest: Bit-Nested Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2610.07350](https://arxiv.org/abs/2610.07350) | Trajectory-Retrieval Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2610.07659](https://arxiv.org/abs/2610.07659) | DLoop: Looped Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2610.07822](https://arxiv.org/abs/2610.07822) | Nucleus Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2610.08678](https://arxiv.org/abs/2610.08678) | Secure Speculative Decoding | 58. Speculative decoding and multi-token prediction |
| [2610.10411](https://arxiv.org/abs/2610.10411) | Training Parallel Draft Models by Minimizing Expected Decoding Rounds | 58. Speculative decoding and multi-token prediction |
| [2610.03394](https://arxiv.org/abs/2610.03394) | EdgeAgent: On-Device Multi-Agent Orchestration on Unified Memory | 66. Tokenization, safety and on-device agents |
| [2404.16710](https://arxiv.org/abs/2404.16710) | LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding | 70. Skipping layers — and the difference between skipping and saving time |
| [2608.28846](https://arxiv.org/abs/2608.28846) | A rigor-matched audit of periodic-step layer skipping for efficient LLM inference: ConfLayers versus SWIFT, with a supplemental analysis of trained routing alternatives | 70. Skipping layers — and the difference between skipping and saving time |

## 12. Greedy argmax decoder (3)

| arXiv | Title | Part |
|---|---|---|
| [2610.14934](https://arxiv.org/abs/2610.14934) | FidelityQ: Preserving Predictive Fidelity in Ultra-Low-Bit Language Model Quantization | 22. Quantization (weights / activations / low-bit recovery) |
| [2610.14571](https://arxiv.org/abs/2610.14571) | Dissecting the Carbon-SLO Tension in Geo-Distributed LLM Serving | 24. Serving & Scheduling Systems |
| [2609.21450](https://arxiv.org/abs/2609.21450) | Activation-Guided Compensation and Orthogonal Residuals for W4A4 | 59. Quantization and low-bit execution |

## 13. Vulkan backend kernels (48)

| arXiv | Title | Part |
|---|---|---|
| [2608.01563](https://arxiv.org/abs/2608.01563) | Meganeura | 15. CPU-Based Inference |
| [2608.06177](https://arxiv.org/abs/2608.06177) | Threshold-Based Early Stopping of Accumulations (binary activation) | 15. CPU-Based Inference |
| [2608.01975](https://arxiv.org/abs/2608.01975) | TELLER | 16. Distributed Inference over Network / Collaborative |
| [2608.03695](https://arxiv.org/abs/2608.03695) | Dynamic Graph Clustering on GPU (cuGraph) | 17. Parallel / Low-End GPU Utilization (many weak cards as one) |
| [2608.05033](https://arxiv.org/abs/2608.05033) | SparseDitto | 17. Parallel / Low-End GPU Utilization (many weak cards as one) |
| [2610.17531](https://arxiv.org/abs/2610.17531) | Towards Green AI: Evaluating Energy Efficiency for Quantized LLM Inference | 22. Quantization (weights / activations / low-bit recovery) |
| [2610.15899](https://arxiv.org/abs/2610.15899) | Lightweight Scheduling Policies for Continuously Batched LLM Serving Across GPU Architectures | 24. Serving & Scheduling Systems |
| [2610.08452](https://arxiv.org/abs/2610.08452) | Agentic AutoRAG: RAG Pipeline Optimization through Reasoning-Driven Agents | 28. Long-Context, RAG & Memory |
| [2610.29873](https://arxiv.org/abs/2610.29873) | HAWK** — prefill on GPUs | 29. KV Cache — Method Detail |
| [2608.01804](https://arxiv.org/abs/2608.01804) | LEAP: Lean Environment-Feedback via Adaptive Pruning for Code RL | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2610.30868](https://arxiv.org/abs/2610.30868) | uGDS** — open-source user-space GPU Direct Storage: the host | 32. Expert Streaming & Offloaded Decode — Method Detail |
| [2610.35336](https://arxiv.org/abs/2610.35336) | — One Megakernel is Not Enough.** Asks how far fusion should | 32. Expert Streaming & Offloaded Decode — Method Detail |
| [2611.04032](https://arxiv.org/abs/2611.04032) | ROCm InferaSim** — configuration search without exhaustive m | 44. Cost and Energy Models — Measure Before Optimizing |
| [2610.39562](https://arxiv.org/abs/2610.39562) | Raincheck (deferred multimodal prefill using idle decode cap | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.00408](https://arxiv.org/abs/2611.00408) | TileWeave (heterogeneous tiling for sparse prefill on mobile | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.00652](https://arxiv.org/abs/2611.00652) | LayerLoom schedules LoRA backward tasks at **layer** granula | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.01067](https://arxiv.org/abs/2611.01067) | Ripple (deadline-aware CPU–GPU memory-traffic budgets on uni | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.02028](https://arxiv.org/abs/2611.02028) | LARK** — LLM-generated GPU kernels outpace human verificatio | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.02975](https://arxiv.org/abs/2611.02975) | measures **tokens per dollar and per joule** for pooled econ | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.03344](https://arxiv.org/abs/2611.03344) | FLAMIA (MXFP8 / NVFP4–FP8 attention kernels on Blackwell) | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.03517](https://arxiv.org/abs/2611.03517) | KernelSeek** — argues both scripted and open-ended kernel ag | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.03899](https://arxiv.org/abs/2611.03899) | EpiLoRA notes the GEMM only needs the adapter's down-project | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.04401](https://arxiv.org/abs/2611.04401) | LiquidCP models training and inference as one Transfer/Compu | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.06513](https://arxiv.org/abs/2611.06513) | HELIX discovers operator-granular partitions across heteroge | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.06841](https://arxiv.org/abs/2611.06841) | ServerBench (agents design serving systems; 22 of 33 runs ve | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.07105](https://arxiv.org/abs/2611.07105) | NUMA-Torch** — prefill on multi-socket CPUs is DRAM-bandwidt | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.07496](https://arxiv.org/abs/2611.07496) | ZYFA (AMD CDNA4)** — the only AMD attention-kernel result th | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.09159](https://arxiv.org/abs/2611.09159) | UniExit (latency-aware early exit on edge) | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2611.09280](https://arxiv.org/abs/2611.09280) | ** — the first empirical study of **issues in GPU kernel lib | 47. Kernels, Compilers and Heterogeneous Hardware |
| [2512.14080](https://arxiv.org/abs/2512.14080) | SonicMoE: IO- and Tile-Aware MoE Kernels | 55. Memory hierarchy — SSD/NVMe/CXL flash, CPU co-execution, unified memory |
| [2609.36070](https://arxiv.org/abs/2609.36070) | MoK: MoE Megakernel for NVL72 | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2601.04719](https://arxiv.org/abs/2601.04719) | GPU INT8 KV-Cache Quantization: Four CUDA Kernel Variants | 59. Quantization and low-bit execution |
| [2610.07457](https://arxiv.org/abs/2610.07457) | AlignQuant: Tile-Aligned Mixed-Precision Quantization | 59. Quantization and low-bit execution |
| [2501.01005](https://arxiv.org/abs/2501.01005) | FlashInfer: Customizable Attention Engine for Serving | 61. Attention, positional encoding and linear-attention serving |
| [2609.37916](https://arxiv.org/abs/2609.37916) | RLX: Multi-Backend Tensor Compiler and Distributed Runtime in Rust | 63. Distributed, edge and multi-device execution |
| [2605.23911](https://arxiv.org/abs/2605.23911) | TritonMoE: Cross-Platform Fused MoE Dispatch Without CUDA | 64. Backends, compilers and kernels |
| [2608.08730](https://arxiv.org/abs/2608.08730) | Dispatch Overhead, Not Kernel Quality: Single-Stream WebGPU LLM Inference | 64. Backends, compilers and kernels |
| [2609.35882](https://arxiv.org/abs/2609.35882) | GenomeOcean Anywhere: Private WebGPU Inference for Genome MoEs | 64. Backends, compilers and kernels |
| [2610.03226](https://arxiv.org/abs/2610.03226) | D2K-Bench: Do LLM Agents Turn Expert Designs into Efficient Kernels? | 64. Backends, compilers and kernels |
| [2610.04277](https://arxiv.org/abs/2610.04277) | SyclKittens: Tile Programming Model for Intel GPUs | 64. Backends, compilers and kernels |
| [2610.05014](https://arxiv.org/abs/2610.05014) | MetaKernelBench: Measuring Kernel Knowledge Transfer | 64. Backends, compilers and kernels |
| [2610.05683](https://arxiv.org/abs/2610.05683) | RESOLVE: Language-Agnostic Kernel Validation | 64. Backends, compilers and kernels |
| [2610.07541](https://arxiv.org/abs/2610.07541) | WarpDRF: The Unwritten Contract of GPU Warp Programming | 64. Backends, compilers and kernels |
| [2607.28848](https://arxiv.org/abs/2607.28848) | DeltaServe: Host-Agnostic Co-Serving of Inference and Fine-Tuning | 7. Serving & Systems |
| [2608.01536](https://arxiv.org/abs/2608.01536) | Celty: SpMspV GPU Kernel + SIMT Co-Design | 7. Serving & Systems |
| [2604.02344](https://arxiv.org/abs/2604.02344) | Characterizing WebGPU Dispatch Overhead for LLM Inference Across Four GPU Vendors | Summary: which mechanism to steal for which goal |
| [2605.00219](https://arxiv.org/abs/2605.00219) | VkSplat: High-Performance 3DGS Training in Vulkan Compute | Summary: which mechanism to steal for which goal |
| [2605.01352](https://arxiv.org/abs/2605.01352) | VUDA: Breaking CUDA-Vulkan Isolation for Spatial Sharing of Compute and Graphics on the Same GPU | Summary: which mechanism to steal for which goal |

## 14. CLI (9)

| arXiv | Title | Part |
|---|---|---|
| [2607.29071](https://arxiv.org/abs/2607.29071) | FedSLM | 16. Distributed Inference over Network / Collaborative |
| [2608.02378](https://arxiv.org/abs/2608.02378) | Gecko | 16. Distributed Inference over Network / Collaborative |
| [2406.09424](https://arxiv.org/abs/2406.09424) | Improved Decision Module Selection for Hierarchical Inferenc | 51. The client–host split: hierarchical inference and the tier above MCU |
| [2505.06461](https://arxiv.org/abs/2505.06461) | Challenging GPU Dominance** — the counterexample that keeps | 51. The client–host split: hierarchical inference and the tier above MCU |
| [2511.07425](https://arxiv.org/abs/2511.07425) | An Evaluation of LLM Inference on Popular Single-board Compu | 51. The client–host split: hierarchical inference and the tier above MCU |
| [2511.11624](https://arxiv.org/abs/2511.11624) | Characterizing the Energy Footprint of Small Language Models | 51. The client–host split: hierarchical inference and the tier above MCU |
| [2609.01457](https://arxiv.org/abs/2609.01457) | Just Talk Once: Communication-Efficient Split Federated Fine-Tuning | 63. Distributed, edge and multi-device execution |
| [2610.05105](https://arxiv.org/abs/2610.05105) | CommuteProp: Decoupled Training for Communication-Bound Split Fine-Tuning | 63. Distributed, edge and multi-device execution |
| [2608.04052](https://arxiv.org/abs/2608.04052) | Conformal Backdoor Detection in Multimodal Contrastive Learning | 9. Interpretability / Steering / Safety |

## 15. Gates harness (17)

| arXiv | Title | Part |
|---|---|---|
| [2608.05253](https://arxiv.org/abs/2608.05253) | AuroOFT | 13. VRAM Reduction (weights + KV cache + activation) |
| [2610.14804](https://arxiv.org/abs/2610.14804) | AgentWeave: Efficient Distributed Agent Serving via Flow Decomposition | 24. Serving & Scheduling Systems |
| [2610.16866](https://arxiv.org/abs/2610.16866) | Efficient Resource-Shiftable RL Post-training with Generative Rewards | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.18861](https://arxiv.org/abs/2610.18861) | Hybrid Reasoning Agents | 27. Agents, Latent Communication & Evaluation |
| [2610.26754](https://arxiv.org/abs/2610.26754) | TokenGate** — learned token pruning for prefill | 29. KV Cache — Method Detail |
| [2610.31827](https://arxiv.org/abs/2610.31827) | KVStream** — treats prefix retrieval as **aggregate-bandwidt | 29. KV Cache — Method Detail |
| [2608.01303](https://arxiv.org/abs/2608.01303) | AlphaG-OPD: Reliability-Gated Sibling Counterfactuals | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.05987](https://arxiv.org/abs/2608.05987) | AgentOPSD: Recursive Self-Distillation for Agentic RL | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2610.35509](https://arxiv.org/abs/2610.35509) | multi-vendor LLM gateway operations | 34. Serving, Scheduling & Systems |
| [2610.41177](https://arxiv.org/abs/2610.41177) | TraceSpec** — aggregate acceptance hides the structure: it c | 43. Speculative Decoding — Measure the Verification You Pay For |
| [2609.26333](https://arxiv.org/abs/2609.26333) | Disaggregated Quantization: Specializing Prefill and Decode | 59. Quantization and low-bit execution |
| [2609.36724](https://arxiv.org/abs/2609.36724) | Routing in Gradient Space: Balanced Usage Is Not Specialization | 60. Routing, load balancing and expert specialization |
| [2609.10632](https://arxiv.org/abs/2609.10632) | Numbat: A Self-Contained, Verifiable ML Stack | 63. Distributed, edge and multi-device execution |
| [2610.03741](https://arxiv.org/abs/2610.03741) | Logit-Aware MIMO AirComp for Distributed MoE over Wireless Edge | 63. Distributed, edge and multi-device execution |
| [2610.04596](https://arxiv.org/abs/2610.04596) | DiffGate: Difficulty-Gated Teacher Guidance | 65. Training, post-training and distillation |
| [2608.06137](https://arxiv.org/abs/2608.06137) | SkillTFM: Gated Skill Evolution for Tabular Foundation Models | 8. Distillation / Model Compression |
| [2608.00859](https://arxiv.org/abs/2608.00859) | SparseKAN | A. Weight storage as a "recipe," not a table |

## 16. Telemetry (3)

| arXiv | Title | Part |
|---|---|---|
| [2608.05944](https://arxiv.org/abs/2608.05944) | Multi-Node Full Fine-Tuning on B300 (Field Report) | 16. Distributed Inference over Network / Collaborative |
| [2610.22435](https://arxiv.org/abs/2610.22435) | TRACE (residual-activation codebook compression for distribu | 34. Serving, Scheduling & Systems |
| [2608.05499](https://arxiv.org/abs/2608.05499) | APQF: Agentic Profiling-Guided Pruning + Mixed-Precision Quantization | 6. Quantization / Compression |

## 17. Other (not an engine component) (248)

| arXiv | Title | Part |
|---|---|---|
| [2607.28879](https://arxiv.org/abs/2607.28879) | RareSense: Rarity-Aware Similarity Search | 10. Data / Synthetic Data / Curation / Eval |
| [2607.28880](https://arxiv.org/abs/2607.28880) | LayoutBench: Storage Layout Benchmark for Multimedia Data | 10. Data / Synthetic Data / Curation / Eval |
| [2607.29120](https://arxiv.org/abs/2607.29120) | Curriculum Matters: Data-Efficient Relational PFN Pretraining | 10. Data / Synthetic Data / Curation / Eval |
| [2608.01004](https://arxiv.org/abs/2608.01004) | Who Belongs in the Eval Set? | 10. Data / Synthetic Data / Curation / Eval |
| [2608.02690](https://arxiv.org/abs/2608.02690) | GLOBE: Trajectory-Aligned Gradient Matching Coreset Selection | 10. Data / Synthetic Data / Curation / Eval |
| [2608.04056](https://arxiv.org/abs/2608.04056) | Multi-Agent Perspectivist Preference Optimization | 10. Data / Synthetic Data / Curation / Eval |
| [2608.00335](https://arxiv.org/abs/2608.00335) | RMSWeb: Reflection, Failure-Mode Mining, Salvage-DS for Web Agents | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.02391](https://arxiv.org/abs/2608.02391) | CoPES: Cooperative Coevolution for Agentic LLM Post-Training | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.02528](https://arxiv.org/abs/2608.02528) | Uncertainty Is Not Enough: Value-of-Information Routing for LoRA Experts | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.04317](https://arxiv.org/abs/2608.04317) | Trident: Breaking DRL Cyber Defenses | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.05111](https://arxiv.org/abs/2608.05111) | Reward Structure × Episodic Exploration × Neural Memory | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.05571](https://arxiv.org/abs/2608.05571) | Align-RAG: Alignment Is All You Need for TSFM In-Context Learning | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.06112](https://arxiv.org/abs/2608.06112) | Compliance-First Agentic Platforms (Healthcare) | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.06130](https://arxiv.org/abs/2608.06130) | Hardware Keystores for AI Agent Signing | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.06223](https://arxiv.org/abs/2608.06223) | TS-RAG: RAG for Time Series Forecasting | 11. RL / Agents (general methodology with LLM transfer) |
| [2608.06362](https://arxiv.org/abs/2608.06362) | AV-AIVAT: 74× Cheaper Agent Evaluation | 11. RL / Agents (general methodology with LLM transfer) |
| [2607.28037](https://arxiv.org/abs/2607.28037) | ClawTrack | 12. Cross-Cutting Methodology (adoptable patterns) |
| [2608.03875](https://arxiv.org/abs/2608.03875) | Enhancing VLM Reward Models Through Structure-Aware Fine-Tuning | 12. Cross-Cutting Methodology (adoptable patterns) |
| [2608.05797](https://arxiv.org/abs/2608.05797) | Predicting Task Difficulty Without Rollouts | 12. Cross-Cutting Methodology (adoptable patterns) |
| [2608.05859](https://arxiv.org/abs/2608.05859) | Evidential Rule Learning with Abstention | 12. Cross-Cutting Methodology (adoptable patterns) |
| [2608.06216](https://arxiv.org/abs/2608.06216) | Continual Learning in Transition | 12. Cross-Cutting Methodology (adoptable patterns) |
| [2608.06352](https://arxiv.org/abs/2608.06352) | CalibForge | 12. Cross-Cutting Methodology (adoptable patterns) |
| [2607.29353](https://arxiv.org/abs/2607.29353) | ECL: Versatile On-device Adaptation | 15. CPU-Based Inference |
| [2608.00737](https://arxiv.org/abs/2608.00737) | Embedded RISC-V KAN eval | 15. CPU-Based Inference |
| [2608.03854](https://arxiv.org/abs/2608.03854) | Quantization Effects on Biomedical LLM Reliability | 15. CPU-Based Inference |
| [2608.04980](https://arxiv.org/abs/2608.04980) | Protoreasoning in Tiny Transformers | 15. CPU-Based Inference |
| [2608.05064](https://arxiv.org/abs/2608.05064) | Certified Deferral for Small LMs | 15. CPU-Based Inference |
| [2608.02031](https://arxiv.org/abs/2608.02031) | Collaborative MEC for LLM Inference | 16. Distributed Inference over Network / Collaborative |
| [2608.06135](https://arxiv.org/abs/2608.06135) | LLM Inference Under Bursty Workloads | 16. Distributed Inference over Network / Collaborative |
| [2608.00220](https://arxiv.org/abs/2608.00220) | Verifier-Induced Support Reshaping in On-Policy Optimization | 2. Reasoning & Test-Time Scaling |
| [2608.02585](https://arxiv.org/abs/2608.02585) | GradCuit: Credit-Assigned Gradient Flow | 2. Reasoning & Test-Time Scaling |
| [2608.04001](https://arxiv.org/abs/2608.04001) | Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility | 2. Reasoning & Test-Time Scaling |
| [2608.04408](https://arxiv.org/abs/2608.04408) | Not Every Divergence Should Be Suppressed | 2. Reasoning & Test-Time Scaling |
| [2608.06296](https://arxiv.org/abs/2608.06296) | On-Policy Self-Distillation without Any Supervision | 2. Reasoning & Test-Time Scaling |
| [2610.09227](https://arxiv.org/abs/2610.09227) | Quantize by Drift: Label-Free Mixed-Precision Post-Training Quantization for Text Embedders | 22. Quantization (weights / activations / low-bit recovery) |
| [2610.13767](https://arxiv.org/abs/2610.13767) | DualQuant: Dual-scale Calibration-free Weight-and-Activation Quantization for LLMs | 22. Quantization (weights / activations / low-bit recovery) |
| [2610.15092](https://arxiv.org/abs/2610.15092) | VLCQ: Post-training quantization for deep neural networks using variable length coding | 22. Quantization (weights / activations / low-bit recovery) |
| [2610.16368](https://arxiv.org/abs/2610.16368) | LoopQuant: Accurate and Efficient Post-Training Quantization for Looped Transformers | 22. Quantization (weights / activations / low-bit recovery) |
| [2610.17689](https://arxiv.org/abs/2610.17689) | Stable Token-level Scheduling for Serverless LLM Inference | 24. Serving & Scheduling Systems |
| [2610.17795](https://arxiv.org/abs/2610.17795) | Quota-Based Aging for Prediction-Guided Scheduling in LLM Serving | 24. Serving & Scheduling Systems |
| [2610.07706](https://arxiv.org/abs/2610.07706) | WASD: Wasserstein-based Knowledge Distillation for Large Language Models | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.08108](https://arxiv.org/abs/2610.08108) | Enhancing Diffusion Language Models with Autoregressive Post-Training Weights | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.08959](https://arxiv.org/abs/2610.08959) | GraphOPD: Graph-Augmented On-Policy Distillation for LLM Agents | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.09804](https://arxiv.org/abs/2610.09804) | BoT-GRPO: Efficient Process-Reward RL for Reasoning via Bag-of-Token Aggregation | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.10304](https://arxiv.org/abs/2610.10304) | SemanticFold: Latent Sequence Compression Separates Language Modeling, Decodability, and Reasoning | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.10854](https://arxiv.org/abs/2610.10854) | KDFP: A first-principles approach to knowledge distillation in large language models | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.11111](https://arxiv.org/abs/2610.11111) | Lapras: Latent Reasoning for Time Series Language Models | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.11502](https://arxiv.org/abs/2610.11502) | Fed-GRPO: Reward-Signal-Driven Federated Group Relative Policy Optimization | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.11659](https://arxiv.org/abs/2610.11659) | DIAL-OPD: Learning More from Fewer Tokens in On-Policy Distillation | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.13238](https://arxiv.org/abs/2610.13238) | State-OPD: State-Grounded On-Policy Distillation for Multi-Turn Agents | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.14939](https://arxiv.org/abs/2610.14939) | VC-OPD: Visual Counterfactual On-Policy Distillation for Grounded Vision-Language Reasoning | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.15620](https://arxiv.org/abs/2610.15620) | From Stages to States: Unified Iterative Reasoning for MLLMs | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.15840](https://arxiv.org/abs/2610.15840) | LLM Value Functions for Credit Assignment in Agentic RL | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.16352](https://arxiv.org/abs/2610.16352) | A Production-Grade, High-Efficiency Agentic RL Framework for Frontier LLMs with Validated Recipes | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.16533](https://arxiv.org/abs/2610.16533) | Spectral-Driven Adaptive-Rank Optimizer for LLM Reinforcement Learning with Verifiable Rewards | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.17397](https://arxiv.org/abs/2610.17397) | JustOPD: On-Policy Distillation from Autoregressive to Diffusion Language Models | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.18572](https://arxiv.org/abs/2610.18572) | LLM Agents for Automated Post-Training via Structured Recipe Optimization | 26. On-Policy Distillation, Knowledge Distillation & RL Post-Training |
| [2610.08647](https://arxiv.org/abs/2610.08647) | SquidAgent: Parallelize Wisely, Coordinate Efficiently | 27. Agents, Latent Communication & Evaluation |
| [2610.12183](https://arxiv.org/abs/2610.12183) | A Closer Look at Agentic BBO: Benchmarking LLM Agents for Black-Box Optimization | 27. Agents, Latent Communication & Evaluation |
| [2610.15207](https://arxiv.org/abs/2610.15207) | Exploring Jailbreak Vulnerability Across Depth-Based Dynamic Inference in Large Language Models | 27. Agents, Latent Communication & Evaluation |
| [2610.17659](https://arxiv.org/abs/2610.17659) | Can Agents Truly Forget? Explore Machine Unlearning for LLM Agents | 27. Agents, Latent Communication & Evaluation |
| [2610.17816](https://arxiv.org/abs/2610.17816) | Empowering Edge Agents: A Systematic Analysis of Edge-Cloud Collaboration in LLM Agent Execution | 27. Agents, Latent Communication & Evaluation |
| [2610.17953](https://arxiv.org/abs/2610.17953) | Agent-Reflex: Teaching Language Agents to Act Reflectively | 27. Agents, Latent Communication & Evaluation |
| [2610.08463](https://arxiv.org/abs/2610.08463) | UNREAL: Unifying Retrieval and Long-Context with a Single Model | 28. Long-Context, RAG & Memory |
| [2610.10533](https://arxiv.org/abs/2610.10533) | EngramEdit: Decoupled Knowledge Updates in LLMs through Conditional Memory | 28. Long-Context, RAG & Memory |
| [2610.15921](https://arxiv.org/abs/2610.15921) | Fast and Accurate: Improving Personalized LLM Performance by Semantic Concentration Inspired Workload Split between RAG and Fine-Tuning | 28. Long-Context, RAG & Memory |
| [2610.18051](https://arxiv.org/abs/2610.18051) | inLoRA-MINT: Internal Representations for Auditing Training Data in Domain-adapted LLMs | 28. Long-Context, RAG & Memory |
| [2607.28022](https://arxiv.org/abs/2607.28022) | Flux-OPD: On-Policy Distillation with Evolving Contexts | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2607.28026](https://arxiv.org/abs/2607.28026) | Contrastive Reinforced Policy Optimization | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2607.28076](https://arxiv.org/abs/2607.28076) | Group-Reflective Self-Distillation for Agentic RL | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2607.29078](https://arxiv.org/abs/2607.29078) | DASH-OPD: Discrepancy-Aware Switching with Hysteresis | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2607.29209](https://arxiv.org/abs/2607.29209) | SAF-OPD: Stable Advantage Fusion | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2607.29494](https://arxiv.org/abs/2607.29494) | Adaptive FastOPD: Progress-Aware Rollout Horizon Expansion | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.00533](https://arxiv.org/abs/2608.00533) | Native Multilingual CoT in Low-Resource Southeast Asian Languages | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.01263](https://arxiv.org/abs/2608.01263) | Distill What the Student Can See | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.01597](https://arxiv.org/abs/2608.01597) | HindSearch: Hindsight Critique for Search-Augmented RL | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.01953](https://arxiv.org/abs/2608.01953) | Look Ahead Before You Distill | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.02087](https://arxiv.org/abs/2608.02087) | Instruction-Conditioned Exploration | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.02951](https://arxiv.org/abs/2608.02951) | SP3O: RL from Segment Preferences without Reward Model | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.03316](https://arxiv.org/abs/2608.03316) | Any-OPD: Heterogeneous On-Policy Distillation for Flow-Matching Models | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.04788](https://arxiv.org/abs/2608.04788) | Agentic RL with Observation-Calibrated Self-Distillation | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.05802](https://arxiv.org/abs/2608.05802) | On-Policy Delta Distillation for Multilingual Math | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2608.06246](https://arxiv.org/abs/2608.06246) | A Six-Dimensional Taxonomy of Post-Training Adaptation | 3. On-Policy Distillation & Post-Training RL (the hottest cluster) |
| [2610.28369](https://arxiv.org/abs/2610.28369) | — Don't Skip the Baseline.** Classifies four representative | 31. MoE — Method Detail |
| [2610.29662](https://arxiv.org/abs/2610.29662) | SPARE** — decides *how many* experts to prune **per layer** | 31. MoE — Method Detail |
| [2610.23796](https://arxiv.org/abs/2610.23796) | FuTransformer** — asymmetric precision by phase on Hopper: F | 34. Serving, Scheduling & Systems |
| [2610.28223](https://arxiv.org/abs/2610.28223) | Local Inference of LLMs on Long Contexts** — a data-systems | 34. Serving, Scheduling & Systems |
| [2610.32215](https://arxiv.org/abs/2610.32215) | democratizing training with the edge. | 34. Serving, Scheduling & Systems |
| [2610.32638](https://arxiv.org/abs/2610.32638) | InferSlice (SLO-driven inference over telco WAN) | 34. Serving, Scheduling & Systems |
| [2610.33475](https://arxiv.org/abs/2610.33475) | cloud architecture/orchestration discussion | 34. Serving, Scheduling & Systems |
| [2610.33501](https://arxiv.org/abs/2610.33501) | DualPace** — the host becomes an **independently scheduled d | 34. Serving, Scheduling & Systems |
| [2610.35309](https://arxiv.org/abs/2610.35309) | Shared Context | 34. Serving, Scheduling & Systems |
| [2610.25675](https://arxiv.org/abs/2610.25675) | LIRQuant** — activation outliers are heterogeneous across ch | 35. Quantization & Low-Bit |
| [2610.27913](https://arxiv.org/abs/2610.27913) | ACE-Compression (ability-centric evaluation of compressed LM | 35. Quantization & Low-Bit |
| [2610.29378](https://arxiv.org/abs/2610.29378) | Right On Q (recovering reasoning after quantization with sel | 35. Quantization & Low-Bit |
| [2610.30480](https://arxiv.org/abs/2610.30480) | FIGFLEX (mixed FP-INT GEMM accelerator co-designed with a qu | 35. Quantization & Low-Bit |
| [2610.31412](https://arxiv.org/abs/2610.31412) | SQuAT** — scales lattice VQ-QAT to billion-parameter models | 35. Quantization & Low-Bit |
| [2610.32243](https://arxiv.org/abs/2610.32243) | BiLoCo** — FP4 PTQ on Blackwell: low-rank corrections like S | 35. Quantization & Low-Bit |
| [2610.35303](https://arxiv.org/abs/2610.35303) | InterQ-RL (correcting execution mismatch in quantized agenti | 35. Quantization & Low-Bit |
| [2610.21055](https://arxiv.org/abs/2610.21055) | Athanor (agent-native autonomous post-training research). | 36. Post-Training, On-Policy Distillation & RL |
| [2610.21601](https://arxiv.org/abs/2610.21601) | Waypoint-OPD** — a teacher's before/after-RL log-prob *diffe | 36. Post-Training, On-Policy Distillation & RL |
| [2610.21640](https://arxiv.org/abs/2610.21640) | ReFlow (replay-driven decoupling) | 36. Post-Training, On-Policy Distillation & RL |
| [2610.22019](https://arxiv.org/abs/2610.22019) | open midtraining recipe for agentic post-training | 36. Post-Training, On-Policy Distillation & RL |
| [2610.23234](https://arxiv.org/abs/2610.23234) | MultiAgent-OPD** — end-to-end training of a shared-parameter | 36. Post-Training, On-Policy Distillation & RL |
| [2610.24236](https://arxiv.org/abs/2610.24236) | adaptive replay for reasoning diversity | 36. Post-Training, On-Policy Distillation & RL |
| [2610.25034](https://arxiv.org/abs/2610.25034) | Distillation overshoot** — in multi-turn agentic OPD a weake | 36. Post-Training, On-Policy Distillation & RL |
| [2610.27555](https://arxiv.org/abs/2610.27555) | Can Native Safety Travel?** — safety acquired during pretrai | 36. Post-Training, On-Policy Distillation & RL |
| [2610.28586](https://arxiv.org/abs/2610.28586) | Capable Teacher | 36. Post-Training, On-Policy Distillation & RL |
| [2610.29281](https://arxiv.org/abs/2610.29281) | Flat-RLVR (sharpness-aware RLVR) | 36. Post-Training, On-Policy Distillation & RL |
| [2610.34951](https://arxiv.org/abs/2610.34951) | rollout-agreement policy optimization | 36. Post-Training, On-Policy Distillation & RL |
| [2610.25119](https://arxiv.org/abs/2610.25119) | Bayesian memory evolution | 37. Long Context, Memory & Agents |
| [2610.25760](https://arxiv.org/abs/2610.25760) | Computation | 37. Long Context, Memory & Agents |
| [2610.28010](https://arxiv.org/abs/2610.28010) | RANGER (graph retrieval agent) | 37. Long Context, Memory & Agents |
| [2610.28576](https://arxiv.org/abs/2610.28576) | The Token-Energy Law** — a small interpretable model of GPU- | 37. Long Context, Memory & Agents |
| [2610.29326](https://arxiv.org/abs/2610.29326) | Signals & Queries** — offline LLM-generated activating examp | 37. Long Context, Memory & Agents |
| [2610.30728](https://arxiv.org/abs/2610.30728) | federated graph RAG | 37. Long Context, Memory & Agents |
| [2610.32213](https://arxiv.org/abs/2610.32213) | Head Dimension Matters** — under a fixed parameter budget | 37. Long Context, Memory & Agents |
| [2610.32752](https://arxiv.org/abs/2610.32752) | ActionRAG (graph diffusion over long-term memory) | 37. Long Context, Memory & Agents |
| [2610.33776](https://arxiv.org/abs/2610.33776) | TriageRAG (failure-aware self-training) | 37. Long Context, Memory & Agents |
| [2610.34673](https://arxiv.org/abs/2610.34673) | Agent Memory as Recommendation** — frame per-request memory | 37. Long Context, Memory & Agents |
| [2610.34866](https://arxiv.org/abs/2610.34866) | UniGFM-RAG (graph foundation model + LLM | 37. Long Context, Memory & Agents |
| [2608.00585](https://arxiv.org/abs/2608.00585) | Verification Without Sufficiency: Per-Chunk Filtering Fails on Multi-Hop RAG | 4. Retrieval / RAG / Memory |
| [2608.02112](https://arxiv.org/abs/2608.02112) | Do Static Embeddings Add Value to Hybrid Retrieval? | 4. Retrieval / RAG / Memory |
| [2608.02508](https://arxiv.org/abs/2608.02508) | RoMeRL: Balancing Feedback Coverage and the Memory-Reward Trap | 4. Retrieval / RAG / Memory |
| [2608.02560](https://arxiv.org/abs/2608.02560) | Structured Memory for Edge Language Models | 4. Retrieval / RAG / Memory |
| [2608.02678](https://arxiv.org/abs/2608.02678) | DenialRAG: Single-Document RAG Poisoning | 4. Retrieval / RAG / Memory |
| [2608.02880](https://arxiv.org/abs/2608.02880) | Field Aware Agent Skill Retrieval | 4. Retrieval / RAG / Memory |
| [2608.02907](https://arxiv.org/abs/2608.02907) | Bayesian Data Reweighting Improves Multimodal Retrieval | 4. Retrieval / RAG / Memory |
| [2608.03148](https://arxiv.org/abs/2608.03148) | Lightweight Chunk Selection for Mobile RAG | 4. Retrieval / RAG / Memory |
| [2611.01864](https://arxiv.org/abs/2611.01864) | LoReS** | 40. Looped and Recurrent-Depth Models — a Distinct Serving Target |
| [2611.04137](https://arxiv.org/abs/2611.04137) | LoopKV** (35% less KV | 40. Looped and Recurrent-Depth Models — a Distinct Serving Target |
| [2611.05150](https://arxiv.org/abs/2611.05150) | ExactLoop** — 5 | 40. Looped and Recurrent-Depth Models — a Distinct Serving Target |
| [2611.05304](https://arxiv.org/abs/2611.05304) | LoopVQ** (0.5/0.25 bits) | 40. Looped and Recurrent-Depth Models — a Distinct Serving Target |
| [2611.07211](https://arxiv.org/abs/2611.07211) | LoopDuet** | 40. Looped and Recurrent-Depth Models — a Distinct Serving Target |
| [2611.00403](https://arxiv.org/abs/2611.00403) | MXCode** — 94.5% P90 TTFT improvement from joint 4-bit KV–FF | 41. Low-Bit and the Memory Hierarchy |
| [2611.00464](https://arxiv.org/abs/2611.00464) | ** — NF4+L1 collapse | 41. Low-Bit and the Memory Hierarchy |
| [2611.00547](https://arxiv.org/abs/2611.00547) | BitLLM** — 1.78/1.73/1.58/1.44× (4-bit→1.73× | 41. Low-Bit and the Memory Hierarchy |
| [2611.07217](https://arxiv.org/abs/2611.07217) | TileQuant** — 2.66× speedup from tile-level quantization. | 41. Low-Bit and the Memory Hierarchy |
| [2611.08082](https://arxiv.org/abs/2611.08082) | DictLLM** — token-level pruning with dynamic allocation; 2.6 | 41. Low-Bit and the Memory Hierarchy |
| [2611.09424](https://arxiv.org/abs/2611.09424) | MINE** — training-free pruning of low-multiplicity experts | 41. Low-Bit and the Memory Hierarchy |
| [2611.09598](https://arxiv.org/abs/2611.09598) | Transformer-FSQ** — FSQ quantization for transformer layers | 41. Low-Bit and the Memory Hierarchy |
| [2611.09722](https://arxiv.org/abs/2611.09722) | FOSCAR** — 3.36×/2.83× H100 throughput at 4-bit | 41. Low-Bit and the Memory Hierarchy |
| [2610.38315](https://arxiv.org/abs/2610.38315) | LLM-PowerTrace** — an open dataset of **100 ms–resolved per- | 44. Cost and Energy Models — Measure Before Optimizing |
| [2610.40287](https://arxiv.org/abs/2610.40287) | Only Accepted Tokens Count** — every drafted token must be v | 44. Cost and Energy Models — Measure Before Optimizing |
| [2611.03330](https://arxiv.org/abs/2611.03330) | The SIMPLE Law** — the state of the art in energy modeling w | 44. Cost and Energy Models — Measure Before Optimizing |
| [2611.05991](https://arxiv.org/abs/2611.05991) | A Controlled Experimental Evaluation of Configuration and Ca | 44. Cost and Energy Models — Measure Before Optimizing |
| [2611.08697](https://arxiv.org/abs/2611.08697) | ** — CPU micro-architecture matters for local agents: raisin | 44. Cost and Energy Models — Measure Before Optimizing |
| [2610.37041](https://arxiv.org/abs/2610.37041) | Guided-RLVR injects semantically meaningful steering tokens | 45. Post-Training, On-Policy Distillation and RL |
| [2610.37429](https://arxiv.org/abs/2610.37429) | casts GRPO's uniform rollout budget as a **Bayes-adaptive MD | 45. Post-Training, On-Policy Distillation and RL |
| [2610.38383](https://arxiv.org/abs/2610.38383) | How much do teacher bridges matter?** — a negative result do | 45. Post-Training, On-Policy Distillation and RL |
| [2611.03627](https://arxiv.org/abs/2611.03627) | documents a subtler RLVR failure in a controllable equation- | 45. Post-Training, On-Policy Distillation and RL |
| [2611.03698](https://arxiv.org/abs/2611.03698) | RSI-Dojo builds executable model-training environments (pape | 45. Post-Training, On-Policy Distillation and RL |
| [2611.05609](https://arxiv.org/abs/2611.05609) | Generalization limitation of OPD for post-RL consolidation** | 45. Post-Training, On-Policy Distillation and RL |
| [2611.07959](https://arxiv.org/abs/2611.07959) | CoRD** — OPD only supervises states the student reaches | 45. Post-Training, On-Policy Distillation and RL |
| [2611.08453](https://arxiv.org/abs/2611.08453) | Unpacking the Compute Efficiency of Strong-to-Weak OPD again | 45. Post-Training, On-Policy Distillation and RL |
| [2610.36991](https://arxiv.org/abs/2610.36991) | SpectRAG (weighted chunk graphs under a token budget) | 46. Agents, Context and Memory |
| [2610.40350](https://arxiv.org/abs/2610.40350) | CORAL (agent-callable working-memory toolset) | 46. Agents, Context and Memory |
| [2610.41291](https://arxiv.org/abs/2610.41291) | ASTC** — long-horizon agent context grows without bound | 46. Agents, Context and Memory |
| [2610.41905](https://arxiv.org/abs/2610.41905) | completeness and cost of retrieval structures for multi-tool | 46. Agents, Context and Memory |
| [2610.42116](https://arxiv.org/abs/2610.42116) | ACCT** — cross-LLM context transfer *within a family but acr | 46. Agents, Context and Memory |
| [2611.01404](https://arxiv.org/abs/2611.01404) | Serving agentic robot fleets** — a workload characterization | 46. Agents, Context and Memory |
| [2611.06500](https://arxiv.org/abs/2611.06500) | Coca-Cola** — tool outputs need not be text tokens at all: c | 46. Agents, Context and Memory |
| [2611.06956](https://arxiv.org/abs/2611.06956) | Octopus** — multi-agent RL where all branches share one back | 46. Agents, Context and Memory |
| [2611.07899](https://arxiv.org/abs/2611.07899) | persistent retrieval efficiency for conversational agents | 46. Agents, Context and Memory |
| [2611.07976](https://arxiv.org/abs/2611.07976) | QRAE** — online compression for DeepSearch agents with spars | 46. Agents, Context and Memory |
| [2412.09289](https://arxiv.org/abs/2412.09289) | Optimising TinyML with Quantization and Distillation of Tran | 48. What "fits on a microcontroller" actually means |
| [2506.17870](https://arxiv.org/abs/2506.17870) | NestQuant** — the cleanest answer to "precision tiers multip | 49. Fitting a model into 32–64 KB: distillation, pruning, nesting |
| [2512.19741](https://arxiv.org/abs/2512.19741) | EdgeFlex-Transformer** — a multi-stage compression pipeline | 49. Fitting a model into 32–64 KB: distillation, pruning, nesting |
| [2603.09511](https://arxiv.org/abs/2603.09511) | TrainDeeploy** — the first complete on-device training pipel | 50. Learning at the extreme edge, and predicting cost before deploying |
| [2407.00088](https://arxiv.org/abs/2407.00088) | T-MAC** — the paper that made table lookup a real low-bit CP | 53. Low-bit kernels below the server: LUT, ternary ROM, FPGA |
| [2510.15926](https://arxiv.org/abs/2510.15926) | TeLLMe v2** — table-lookup ternary matmul on a low-power edg | 53. Low-bit kernels below the server: LUT, ternary ROM, FPGA |
| [2512.06443](https://arxiv.org/abs/2512.06443) | Vec-LUT** — scalar LUT wastes memory bandwidth on parallel t | 53. Low-bit kernels below the server: LUT, ternary ROM, FPGA |
| [2602.20662](https://arxiv.org/abs/2602.20662) | TOM** — a hybrid ROM–SRAM accelerator co-designed with terna | 53. Low-bit kernels below the server: LUT, ternary ROM, FPGA |
| [2609.38697](https://arxiv.org/abs/2609.38697) | Cascadia: Control-Plane-Free Serving on Commodity AIPCs | 56. MoE serving systems — scheduling, disaggregation, failure and cost |
| [2605.13915](https://arxiv.org/abs/2605.13915) | Multi-Scale Dequant (MSD): Activation Decomposition Instead of Weight Dequant | 59. Quantization and low-bit execution |
| [2606.12876](https://arxiv.org/abs/2606.12876) | Drop-by-Drop: Multi-Bitwidth Quantization with Additive Codebooks | 59. Quantization and low-bit execution |
| [2609.00450](https://arxiv.org/abs/2609.00450) | HBQ: Hierarchical Scaling Block Quantization | 59. Quantization and low-bit execution |
| [2609.16338](https://arxiv.org/abs/2609.16338) | BITCOS: Breaking the 1.58-bit Barrier for Ternary LLMs | 59. Quantization and low-bit execution |
| [2610.04490](https://arxiv.org/abs/2610.04490) | BARQ: Balanced Codebook Refinement | 59. Quantization and low-bit execution |
| [2607.28589](https://arxiv.org/abs/2607.28589) | MixFrag: Fragility-Guided Mixed-Precision PTQ | 6. Quantization / Compression |
| [2608.02700](https://arxiv.org/abs/2608.02700) | NANQ: Noise-Floor-Aware Mixed-Precision Quantization | 6. Quantization / Compression |
| [2401.06066](https://arxiv.org/abs/2401.06066) | DeepSeekMoE: Ultimate Expert Specialization | 62. The models the docs target |
| [2501.12948](https://arxiv.org/abs/2501.12948) | DeepSeek-R1 | 62. The models the docs target |
| [2601.17111](https://arxiv.org/abs/2601.17111) | LLEP: Least-Loaded Expert Parallelism | 63. Distributed, edge and multi-device execution |
| [2607.01844](https://arxiv.org/abs/2607.01844) | Mixture-of-Parallelisms (MoP): Memory-Efficient MoE Training Stack | 63. Distributed, edge and multi-device execution |
| [2608.03676](https://arxiv.org/abs/2608.03676) | TAOT: Topology-Aware Optimal Transport for Expert Replica Placement | 63. Distributed, edge and multi-device execution |
| [2609.09794](https://arxiv.org/abs/2609.09794) | Privacy-Preserving Split Learning for Federated LLM Fine-Tuning | 63. Distributed, edge and multi-device execution |
| [2609.14339](https://arxiv.org/abs/2609.14339) | Communication-Efficient Adaptation over Decentralized GPU Meshes | 63. Distributed, edge and multi-device execution |
| [2609.34340](https://arxiv.org/abs/2609.34340) | VarioPath: Workload-Aware All-to-All for PCIe GPU Clusters | 63. Distributed, edge and multi-device execution |
| [2610.05305](https://arxiv.org/abs/2610.05305) | Characterizing Parallelism Strategies: Compute-Communication Trade-offs | 63. Distributed, edge and multi-device execution |
| [2610.07098](https://arxiv.org/abs/2610.07098) | T-CCL: Collectives with Tensor Memory Accelerator | 63. Distributed, edge and multi-device execution |
| [2610.07191](https://arxiv.org/abs/2610.07191) | TraceDSE: Joint Hardware Selection and Mapping for Heterogeneous Edge SoCs | 63. Distributed, edge and multi-device execution |
| [2610.07516](https://arxiv.org/abs/2610.07516) | NCCL M2N: Layout- and Topology-Aware Resharding Collective | 63. Distributed, edge and multi-device execution |
| [2610.08268](https://arxiv.org/abs/2610.08268) | DySCo: Dynamic Sharding for Edge-Cloud Collaborative Inference | 63. Distributed, edge and multi-device execution |
| [2604.24927](https://arxiv.org/abs/2604.24927) | ESamp: LLMs Explore by Latent Distilling | 65. Training, post-training and distillation |
| [2609.35517](https://arxiv.org/abs/2609.35517) | R²-OPD: Reward-Aligned Reweighting | 65. Training, post-training and distillation |
| [2609.38025](https://arxiv.org/abs/2609.38025) | Dr. OPD: Learning What to Follow | 65. Training, post-training and distillation |
| [2609.38360](https://arxiv.org/abs/2609.38360) | On the Off-Policy Teacher in On-Policy Distillation | 65. Training, post-training and distillation |
| [2610.02678](https://arxiv.org/abs/2610.02678) | SR-OPD: Spend Teacher Tokens Where They Matter | 65. Training, post-training and distillation |
| [2610.02700](https://arxiv.org/abs/2610.02700) | AIR-OPD: Learning from Evolving Errors | 65. Training, post-training and distillation |
| [2610.02856](https://arxiv.org/abs/2610.02856) | Adaptive Mutual Distillation for Balanced Multi-Task Post-Training | 65. Training, post-training and distillation |
| [2610.03185](https://arxiv.org/abs/2610.03185) | Gains and Collapse in On-Policy Distillation | 65. Training, post-training and distillation |
| [2610.04140](https://arxiv.org/abs/2610.04140) | ExpertMuon-Compass: Alignment-Guided Step Sizes for MoE Training | 65. Training, post-training and distillation |
| [2610.05872](https://arxiv.org/abs/2610.05872) | Off-Policy Merging Beats On-Policy Self-Distillation for Continual Learning | 65. Training, post-training and distillation |
| [2610.06105](https://arxiv.org/abs/2610.06105) | Flash-OPD: Fast On-Policy Distillation | 65. Training, post-training and distillation |
| [2610.06116](https://arxiv.org/abs/2610.06116) | ORCA: Annealed Spectral Conditioning Optimizer | 65. Training, post-training and distillation |
| [2610.07874](https://arxiv.org/abs/2610.07874) | On-Policy Distillation with Negative-Policy Rollouts | 65. Training, post-training and distillation |
| [2611.01393](https://arxiv.org/abs/2611.01393) | Layer-wise CPU-GPU Scheduling for LLM Inference on Memory-Limited Consumer GPUs | 68. The schedule — overlapping the transfer with something useful |
| [2602.14452](https://arxiv.org/abs/2602.14452) | WiSparse: Boosting LLM Inference Efficiency with Weight-Aware Mixed Activation Sparsity | 69. Loading fewer bytes per token — activation-aware sparsity |
| [2607.21985](https://arxiv.org/abs/2607.21985) | Unified Static-Dynamic Pruning for Efficient LLM Inference | 69. Loading fewer bytes per token — activation-aware sparsity |
| [2608.03036](https://arxiv.org/abs/2608.03036) | LLM Serving in the Wild | 7. Serving & Systems |
| [2608.06117](https://arxiv.org/abs/2608.06117) | LLM Inference Under Bursty Workload Distribution: Modifying the WAIT Algorithm | 7. Serving & Systems |
| [2606.06574](https://arxiv.org/abs/2606.06574) | Skip a Layer or Loop It? Learning Program-of-Layers in LLMs | 70. Skipping layers — and the difference between skipping and saving time |
| [2609.37062](https://arxiv.org/abs/2609.37062) | vSkipper: Translating Dynamic Layer Skipping into LLM Serving Gains | 70. Skipping layers — and the difference between skipping and saving time |
| [2505.14871](https://arxiv.org/abs/2505.14871) | Saten: Sparse Augmented Tensor Networks for Post-Training Compression of Large Language Models | 71. Tensor-network decomposition — the same function in fewer bytes |
| [2608.00129](https://arxiv.org/abs/2608.00129) | Progressive²: Teacher-Student Progressive Co-Evolving KD | 8. Distillation / Model Compression |
| [2608.04794](https://arxiv.org/abs/2608.04794) | Privileged, but Biased: How PI-Conditioned Teachers Break Self-Distillation | 8. Distillation / Model Compression |
| [2607.28374](https://arxiv.org/abs/2607.28374) | LEDGERMIND: Provenance-Constrained Multimodal Agentic Reasoning | 9. Interpretability / Steering / Safety |
| [2608.00200](https://arxiv.org/abs/2608.00200) | TRACE-TS: Attribution-Grounded Sensor-Language Reasoning | 9. Interpretability / Steering / Safety |
| [2608.01085](https://arxiv.org/abs/2608.01085) | Collective Evidence-Threshold Backdoors in Multi-Agent Systems | 9. Interpretability / Steering / Safety |
| [2608.03130](https://arxiv.org/abs/2608.03130) | DP-MemView: Memory Interface with Attribute-Level Transcript Privacy | 9. Interpretability / Steering / Safety |
| [2608.05732](https://arxiv.org/abs/2608.05732) | CircuitSteer: Multi-Layer Steering via SAE Circuits | 9. Interpretability / Steering / Safety |
| [2608.05783](https://arxiv.org/abs/2608.05783) | GROM: Gradient-Free One-Shot Machine Unlearning | 9. Interpretability / Steering / Safety |
| [2608.01490](https://arxiv.org/abs/2608.01490) | BiKAN | A. Weight storage as a "recipe," not a table |
| [2608.01624](https://arxiv.org/abs/2608.01624) | Not the Dimension, the Norm | A. Weight storage as a "recipe," not a table |
| [2608.04048](https://arxiv.org/abs/2608.04048) | Recurrent Residual Quantization | A. Weight storage as a "recipe," not a table |
| [2608.05136](https://arxiv.org/abs/2608.05136) | The Loss Does Not See the Basis, but Adam Does | A. Weight storage as a "recipe," not a table |
| [2607.28418](https://arxiv.org/abs/2607.28418) | WIDE | B. Computation that skips work (CPU / low-end friendly) |
| [2608.03589](https://arxiv.org/abs/2608.03589) | Design-Time DNN for Intermittent Learning on MCUs | C. Portable execution across whatever hardware exists |
| [2608.05819](https://arxiv.org/abs/2608.05819) | Learn-to-Rank Tensor Contraction Plans | C. Portable execution across whatever hardware exists |
| [2608.01475](https://arxiv.org/abs/2608.01475) | Plasticity of Growing & Elastic Nets | D. Growing / elastic models (adapt to available resources over time) |
| [2608.01128](https://arxiv.org/abs/2608.01128) | MA-HEAD-Net | E. Split / distributed mechanisms (any weak node participates) |
| [2608.03436](https://arxiv.org/abs/2608.03436) | FedRings | E. Split / distributed mechanisms (any weak node participates) |
| [2608.05327](https://arxiv.org/abs/2608.05327) | Collaborative Communication via Coarsening | E. Split / distributed mechanisms (any weak node participates) |
| [2607.28047](https://arxiv.org/abs/2607.28047) | Query-Efficient Volume Rendering | G. Memory & bandwidth, the shared theme |
| [2608.03041](https://arxiv.org/abs/2608.03041) | PLAN | G. Memory & bandwidth, the shared theme |
| [2506.11003](https://arxiv.org/abs/2506.11003) | (mentioned inline) | Part 11 takeaways |
| [2606.10154](https://arxiv.org/abs/2606.10154) | Quality Is Not a Safety Proxy Under Quantization | Summary: which mechanism to steal for which goal |
| [2606.12280](https://arxiv.org/abs/2606.12280) | Holding the FP8 Quality Ceiling at 8-Bit Weights and Activations | Summary: which mechanism to steal for which goal |
| [2607.10137](https://arxiv.org/abs/2607.10137) | RDQ: Residual Distribution Quantization for Large Language Models | Summary: which mechanism to steal for which goal |
| [2607.12839](https://arxiv.org/abs/2607.12839) | HeteroMosaic: Energy-Efficient Edge LLM Inference | Summary: which mechanism to steal for which goal |
| [2607.14181](https://arxiv.org/abs/2607.14181) | Quantize with Confidence? An Empirical Study of Quantization for Code Generation | Summary: which mechanism to steal for which goal |
| [2607.14618](https://arxiv.org/abs/2607.14618) | PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference | Summary: which mechanism to steal for which goal |
| [2607.14622](https://arxiv.org/abs/2607.14622) | ExaGEMM: Exploration Framework for CPU-Driven ML Inference via Associative In-Register Computing for Low-Bit GEMM | Summary: which mechanism to steal for which goal |
| [2607.17415](https://arxiv.org/abs/2607.17415) | Transition-Aware Backend Dispatch for Edge LLM Inference | Summary: which mechanism to steal for which goal |
| [2608.08340](https://arxiv.org/abs/2608.08340) | OpRAG: A Resource-Deterministic Runtime for GPU-Backed Multi-Stage RAG Workflows | Summary: which mechanism to steal for which goal |
| [2608.09291](https://arxiv.org/abs/2608.09291) | UnionSparse: An Index-Efficient Sparsity Framework for Low-Bit Sparse LLM Inference on Edge | Summary: which mechanism to steal for which goal |
| [2608.09888](https://arxiv.org/abs/2608.09888) | BDH-CQ: In-Context Learning with Recurrent Latent Reasoning | Summary: which mechanism to steal for which goal |
