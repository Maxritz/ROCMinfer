# RISC-V Supervisory Intelligence, Verification and Adaptive Control Architecture

## 1. Purpose and architectural intent

This document defines how a RISC-V-inspired micro-engine is to participate in the RocmInfer inference ecosystem.

The RISC-V component must not be treated as:

- A replacement for the main inference engine.
- A replacement for AMD GPU execution.
- A second full language model.
- A conventional CPU inference implementation.
- A simple collection of JSON configuration files.
- A standalone speculative decoder.
- A mechanism that blindly modifies model weights.
- A dense-to-MoE conversion system.

It is an independent supervisory and computational subsystem that operates alongside the primary inference runtime.

Its responsibilities include:

1. Observing inference execution.
2. Maintaining structured intelligence about models, layers, tensors, kernels and execution behaviour.
3. Verifying selected numerical and computational operations independently.
4. Supervising speculative decoding and proposal acceptance.
5. Detecting anomalies, regressions and inefficient execution patterns.
6. Learning from measured execution outcomes.
7. Improving scheduling, precision selection, memory residency and kernel dispatch decisions.
8. Maintaining a persistent, versioned knowledge base.
9. Supporting reproducibility and deterministic replay.
10. Providing evidence to automated optimisation and self-correction systems.

The micro-engine must be designed as a reusable subsystem, not as a collection of special cases for one model architecture.

### Primary principle

**The target model remains responsible for inference. The RISC-V subsystem is responsible for making inference more observable, verifiable, efficient and adaptable.**

---

# 2. Overall architecture

The system is divided into five logical planes.

| Plane | Responsibility | Primary implementation |
|---|---|---|
| Execution plane | Execute model operations | CPU, HIP, Vulkan |
| Supervisory plane | Observe, schedule and arbitrate | RISC-V micro-engine |
| Verification plane | Independent numerical and semantic checks | IVAC |
| Intelligence plane | Persistent profiles and learned observations | JSON, LMDB |
| Evolution plane | Calibration, optimisation and correction | SACE, ARLS, AIRS |

These are logical responsibilities. They do not necessarily require five separate executables.

## 2.1 Execution plane

This is the existing inference engine.

It owns:

- Model loading.
- GGUF and other supported model-format readers.
- Tensor allocation.
- CPU and GPU execution.
- Matrix multiplication.
- Attention.
- KV-cache operations.
- Quantisation and dequantisation.
- MoE routing where applicable.
- Memory management.
- Weight streaming.
- Token generation.

The execution plane remains authoritative for actual model computation.

The RISC-V subsystem must not introduce unnecessary execution overhead into the normal token-generation path.

## 2.2 Supervisory plane

This is the RISC-V-inspired micro-engine.

It receives structured observations from the inference runtime.

It can:

- Inspect execution statistics.
- Compare actual execution against expected behaviour.
- Evaluate scheduling alternatives.
- Monitor speculative decoding.
- Track kernel performance.
- Maintain state machines.
- Perform deterministic arithmetic.
- Evaluate simple statistical models.
- Coordinate verification requests.
- Produce optimisation recommendations.

It must be able to abstain from making a decision when the available evidence is insufficient.

It does not need to understand natural language to perform these functions.

## 2.3 Verification plane

This is IVAC: Inference Verification and Arithmetic Core.

IVAC provides an independent means of checking selected operations.

It should be capable of verifying:

- Arithmetic results.
- Quantisation and dequantisation.
- Tensor transformations.
- Accumulation results.
- Selected matrix-operation samples.
- Numerical error bounds.
- Speculative decoding acceptance.
- Reproducibility of execution traces.

The implementation must avoid simply calling the same production kernel again and declaring the result verified.

Independent implementation and independent semantics are important.

## 2.4 Intelligence plane

This is the persistent knowledge layer.

It stores information about:

- Model identities.
- Architecture characteristics.
- Tensor layouts.
- Quantisation formats.
- Layer behaviour.
- Kernel performance.
- Hardware capabilities.
- Execution history.
- Numerical verification.
- Speculative proposal performance.
- Memory usage.
- Optimisation outcomes.

JSON is the portable interchange and initial profile format.

LMDB is the persistent indexed operational database.

The in-memory profile is the fast working representation.

These three are different layers and must not be conflated.

## 2.5 Evolution plane

This plane contains:

- SACE: Startup Adaptive Calibration and Execution.
- ARLS: Adaptive Reward and Learning System.
- AIRS: Automated Intelligence, Research and Self-Correction.

They use observations and verification results to improve the system.

They must not silently modify production weights or deploy unverified runtime changes.

---

# 3. Why RISC-V?

RISC-V is useful here because it gives us a clearly defined, deterministic computational model.

We are not attempting to make the micro-engine run an entire RISC-V operating system or execute a second copy of the language model.

We want a small, predictable computational environment with explicit operations and state.

The micro-engine can provide:

- Deterministic arithmetic.
- Explicit state transitions.
- Reproducible execution.
- Compact instruction semantics.
- Independently testable operations.
- Predictable resource usage.
- A clean boundary between observation and execution.

It can implement specialised operations that are useful to the inference runtime.

Examples of possible micro-operations:

| Operation | Purpose |
|---|---|
| VDOT | Vector dot-product |
| MAC | Multiply-accumulate |
| QNT | Quantisation |
| DQNT | Dequantisation |
| REDUCE | Reduction |
| CHECK | Numerical comparison |
| HASH | Integrity or fingerprint operation |
| ROUTE | Evaluate a scheduling or routing candidate |
| SCORE | Evaluate measured execution outcomes |
| STATE | Update a supervisory state machine |

These are proposed micro-ISA operations, not a claim that the standard RISC-V ISA already provides these exact instructions.

Each operation must have:

- Defined input types.
- Defined output types.
- Defined arithmetic semantics.
- Defined overflow behaviour.
- Defined precision.
- Defined error handling.
- Unit tests.
- A reference implementation.

The micro-engine should remain small enough to be independently validated.

---

# 4. Who does what?

The ownership boundary is critical.

| Component | Owns | Does not own |
|---|---|---|
| RocmInfer | Actual model execution | Independent verification authority |
| CPU runtime | Host orchestration and supported CPU computation | Supervisory intelligence database |
| AMD GPU | Parallel numerical execution | Model-wide learning policy |
| RISC-V micro-engine | Supervisory decisions and deterministic operations | Full model inference |
| IVAC | Verification and numerical comparison | Production model execution |
| JSON profile | Portable model intelligence | High-frequency database operations |
| LMDB | Persistent indexed intelligence | Model weights |
| SACE | Startup calibration | Permanent changes to weights |
| ARLS | Evidence-based adaptation | Unverified automatic model modification |
| AIRS | Research and correction proposals | Unreviewed production deployment |

The main runtime must expose an observation interface.

The micro-engine must not reach into arbitrary internal runtime memory or depend on private implementation details.

Use explicit interfaces and versioned data contracts.

---

# 5. The data architecture: JSON, LMDB and memory

This section is particularly important.

The agents must understand that JSON, LMDB and in-memory structures are not interchangeable.

## 5.1 JSON is the portable intelligence profile

JSON describes what the system knows about a model and its execution characteristics.

It should contain structured information such as:

- Model fingerprint.
- Architecture.
- Layer count.
- Tensor metadata.
- Quantisation metadata.
- Hardware compatibility.
- Kernel capabilities.
- Measured performance.
- Verification history.
- Precision recommendations.
- Memory and streaming characteristics.
- Routing observations where the model has routed experts.
- Calibration metadata.

Example:

```json
{
  "schema": "rocminfer.intelligence",
  "schema_version": "1.0",
  "profile_type": "model",
  "model": {
    "name": "example-model",
    "architecture": "llama",
    "weights_fingerprint": "sha256:...",
    "config_fingerprint": "sha256:...",
    "format": "GGUF",
    "quantisation": "Q4_K_M"
  },
  "hardware": {
    "gpu": "AMD Radeon",
    "architecture": "RDNA4",
    "gpu_target": "gfx1201",
    "cpu_architecture": "Zen3"
  },
  "capabilities": {
    "dense": true,
    "moe": false,
    "speculative_decoding": true,
    "streaming_weights": true,
    "fitq": false
  },
  "observations": {
    "prefill": {},
    "decode": {},
    "memory": {},
    "verification": {}
  },
  "calibration": {
    "status": "pending",
    "profile_version": 1
  }
}
```

This is illustrative. The final schema must be defined and validated before implementation.

Do not invent fields independently in different modules.

## 5.2 JSON must have a defined schema

Every profile must include:

- Schema identifier.
- Schema version.
- Profile type.
- Model identity.
- Hardware identity where relevant.
- Creation timestamp.
- Last update timestamp.
- Provenance.
- Validation status.

The schema must distinguish between:

1. Model facts.
2. Hardware facts.
3. Runtime observations.
4. Calibration results.
5. Statistical estimates.
6. Recommendations.
7. Verification evidence.

Do not mix measured facts and inferred recommendations in the same field.

For example:

```json
{
  "measured": {
    "median_decode_ms": 4.8
  },
  "estimated": {
    "expected_decode_ms": 4.5,
    "confidence": 0.91
  },
  "recommendation": {
    "kernel_variant": "variant_b",
    "reason": "lower measured latency",
    "verification_required": true
  }
}
```

A recommendation must never be presented as a measured fact.

## 5.3 JSON is not the hot database

JSON is suitable for:

- Initial model intelligence.
- Import and export.
- Human inspection.
- Versioned profile exchange.
- Backup snapshots.
- Reproducible configuration.
- Sharing intelligence between installations.

It is not suitable for continuously rewriting an entire model profile after every token.

Do not repeatedly parse and rewrite large JSON files during inference.

## 5.4 LMDB is the persistent intelligence database

LMDB should store structured records indexed by meaningful keys.

It is responsible for:

- Persistent observations.
- Model profiles.
- Kernel performance history.
- Hardware profiles.
- Numerical verification records.
- Speculative decoding statistics.
- Precision selection history.
- Memory residency statistics.
- Calibration results.
- Learning history.

Example logical key structure:

```text
model/<model_fingerprint>
hardware/<hardware_fingerprint>

kernel/<hardware>/<kernel_id>/<shape_class>

layer/<model_fingerprint>/<layer_id>

tensor/<model_fingerprint>/<tensor_id>

verification/<model_fingerprint>/<operation_id>

speculation/<model_fingerprint>/<proposal_method>

calibration/<model_fingerprint>/<hardware_fingerprint>

memory/<model_fingerprint>/<hardware_fingerprint>
```

These are logical namespaces. The physical LMDB key encoding must be defined consistently.

## 5.5 Import sequence

When a model is loaded:

```text
MODEL LOAD
    |
    v
Calculate model fingerprint
    |
    v
Read intelligence JSON
    |
    v
Validate schema
    |
    v
Validate model identity
    |
    v
Validate hardware compatibility
    |
    v
Check LMDB
    |
    +---- Matching profile exists?
    |          |
    |          +---- YES: Load existing intelligence
    |          |
    |          +---- NO: Import JSON profile
    |
    v
Build in-memory working profile
    |
    v
Run startup calibration if required
    |
    v
BEGIN INFERENCE
```

The model fingerprint must distinguish different weight files even when their names are identical.

A suitable identity can include:

- Architecture/configuration fingerprint.
- Weight-content fingerprint.
- Quantisation and format identity.
- Relevant tokenizer identity.

For large models, calculate hashes incrementally while reading the files. Do not require a second full copy in memory.

## 5.6 Avoid duplicate intelligence imports

The import must be idempotent.

If the same validated model profile is already present in LMDB, do not import it again unnecessarily.

However, distinguish:

- Same model, same profile version.
- Same model, newer profile.
- Same model, different hardware.
- Same architecture, different weights.
- Same weights, different quantisation representation.

Never merge profiles merely because model names match.

## 5.7 In-memory working profile

After loading LMDB records, create a compact in-memory structure.

This is the structure used by the runtime and supervisory micro-engine.

It must contain only the information needed for current execution.

Do not load the entire historical database into memory.

The in-memory profile should be:

- Compact.
- Read-efficient.
- Versioned.
- Safe for concurrent access.
- Updated through controlled transactions.
- Rebuildable from LMDB.

---

# 6. What exactly does the RISC-V micro-engine observe?

The micro-engine needs an explicit observation interface.

It should not be expected to discover everything by inspecting arbitrary memory.

The runtime must publish structured events.

## 6.1 Model observations

Examples:

- Model loaded.
- Model fingerprint.
- Architecture detected.
- Layer count.
- Tensor dimensions.
- Quantisation type.
- Weight storage location.
- Layer execution completed.

## 6.2 Kernel observations

For every relevant kernel execution:

```json
{
  "event": "kernel_execution",
  "model_id": "sha256:...",
  "layer": 12,
  "operation": "matmul",
  "kernel_id": "q8_mmq",
  "backend": "HIP",
  "hardware": "gfx1201",
  "shape": {
    "m": 128,
    "n": 4096,
    "k": 4096
  },
  "duration_us": 320,
  "bytes_read": 1048576,
  "verification": "not_requested"
}
```

The actual event schema must be standardised.

The micro-engine can use these observations to determine:

- Which kernels are efficient.
- Which shapes are problematic.
- Whether a kernel is consistently underperforming.
- Whether an alternative implementation deserves testing.
- Whether an execution result requires verification.

## 6.3 Memory observations

Observe:

- Weight residency.
- KV-cache residency.
- GPU VRAM consumption.
- Host RAM staging.
- NVMe read latency.
- Transfer bandwidth.
- Prefetch hit rate.
- Cache eviction.
- Memory pressure.
- Stall time.

The RISC-V supervisor should help the runtime decide what to retain and what to evict.

It must not become a second memory manager.

The actual memory manager remains responsible for allocation, deallocation and safety.

## 6.4 Model-specific observations

For dense models:

- Layer execution.
- Projection performance.
- Activation statistics where sampled.
- Quantisation behaviour.
- Numerical divergence.

For MoE models:

- Actual router-selected experts.
- Expert IDs.
- Router probabilities.
- Expert co-activation.
- Layer and token context.
- Expert loading latency.
- Expert cache hits and misses.

Do not assume that a dense model has experts.

The observation system must support dense and MoE models without forcing them into the same representation.

---

# 7. IVAC: Inference Verification and Arithmetic Core

IVAC is one of the most important uses of the RISC-V subsystem.

It must provide independent evidence about the correctness of selected operations.

## 7.1 Why IVAC exists

GPU kernels can produce incorrect results due to:

- Incorrect indexing.
- Quantisation bugs.
- Overflow.
- Accumulation errors.
- Incorrect tensor strides.
- Race conditions.
- Synchronisation errors.
- Incorrect dispatch dimensions.
- Incorrect scaling.
- Incorrect format interpretation.

A production kernel cannot be considered correct merely because it completes successfully.

IVAC provides an independent verification path.

## 7.2 Verification workflow

```text
PRODUCTION OPERATION
        |
        v
Runtime records operation metadata
        |
        v
Supervisor decides whether verification is needed
        |
        v
Select verification sample
        |
        v
Execute independent reference operation
        |
        v
Compare numerical results
        |
        v
Evaluate tolerance and error metrics
        |
        +---- PASS
        |       |
        |       v
        |   Record verification evidence
        |
        +---- FAIL
                |
                v
          Record divergence
                |
                v
          Quarantine candidate kernel
                |
                v
          AIRS investigation request
```

A failed verification must not be silently converted into a successful observation.

## 7.3 Verification metrics

Depending on the operation, use:

- Absolute error.
- Relative error.
- Maximum error.
- RMS error.
- Cosine similarity.
- Bit-exact comparison.
- Accumulation consistency.
- NaN and infinity detection.

Tolerance must be defined per operation and precision mode.

Do not use a universal tolerance for every numerical operation.

## 7.4 Independent implementation

IVAC must have its own reference semantics.

It may use CPU arithmetic for reference calculations, but it must not simply invoke the same GPU kernel through a different wrapper.

For critical operations, use independent implementations.

For example:

- Production: GPU Q8 matrix multiplication.
- Reference: CPU scalar or independently implemented vector arithmetic.
- Verification: compare selected outputs and error metrics.

## 7.5 Selective verification

Do not verify every operation during normal inference.

That would defeat the purpose of acceleration.

Use:

- Startup validation.
- Random sampling.
- First-use validation.
- Kernel-version validation.
- Precision-change validation.
- Model-format validation.
- Suspicious-operation validation.
- Periodic regression checks.

The supervisor chooses verification frequency based on risk and historical confidence.

---

# 8. Supervising speculative decoding

The RISC-V component has another important responsibility: supervising speculative decoding.

It should be able to evaluate multiple proposal methods.

Potential methods include:

- N-gram proposals.
- Prompt lookup.
- Repeated-pattern prediction.
- Lightweight statistical predictors.
- Self-speculation.
- Jacobi-style parallel decoding.
- MTP heads where available.

The RISC-V subsystem does not need to be a large neural proposer.

It can supervise, compare and select among these methods.

## 8.1 Authority

The target model remains the authoritative verifier.

The RISC-V supervisor cannot simply declare a proposed token correct.

It must use the target model's verification result.

## 8.2 Proposal flow

```text
TARGET MODEL STATE
        |
        v
RISC-V SUPERVISOR
        |
        v
Select proposal method
        |
        v
Generate candidate tokens
        |
        v
Target model verifies candidates
        |
        v
Measure accepted proposals
        |
        v
Update proposal statistics
        |
        v
Supervisor evaluates method
        |
        v
Keep, modify or disable method
```

## 8.3 Hard acceptance threshold

The current strategy requires a 98% acceptance threshold for enabling a speculative strategy.

Define:

```text
acceptance_rate =
    accepted_proposed_tokens / total_proposed_tokens
```

A strategy must meet the 98% threshold to qualify.

Do not use the number of successful rounds as the acceptance rate.

Do not count abstentions as accepted proposals.

Do not allow a strategy with very low proposal coverage to appear successful simply because it proposes only trivial tokens.

Track:

- Acceptance rate.
- Proposal coverage.
- Accepted tokens per round.
- Rejected tokens.
- Verification cost.
- End-to-end throughput.
- Latency.
- Rolling acceptance rate.
- Statistical confidence.

The 98% condition is necessary but not sufficient.

A strategy must also produce a real end-to-end throughput improvement.

If a strategy achieves 99% acceptance but slows down inference, it should not be enabled.

## 8.4 No MTP requirement

The architecture must not depend on MTP.

When an MTP head exists, the supervisor may evaluate and arbitrate its proposals.

When MTP is unavailable, the supervisor must still be able to use non-neural proposal strategies.

---

# 9. SACE: Startup Adaptive Calibration and Execution

SACE establishes a baseline for the current model and hardware.

It should run during startup when no valid calibration exists or when the environment has materially changed.

Target calibration duration: approximately ten seconds, configurable.

## 9.1 What SACE measures

- Hardware identity.
- Available GPU memory.
- CPU capabilities.
- Memory bandwidth.
- Kernel performance.
- Matrix operation performance.
- Quantisation-specific performance.
- Prefill performance.
- Decode performance.
- Streaming performance.
- Candidate proposal strategies.
- Verification performance.

Do not run every possible benchmark.

SACE should select representative tests based on the model's actual architecture and quantisation.

## 9.2 SACE flow

```text
MODEL AND HARDWARE IDENTIFIED
          |
          v
Check calibration fingerprint
          |
          +---- Valid calibration?
          |          |
          |          +---- YES: Restore profile
          |          |
          |          +---- NO: Calibrate
          |
          v
Run representative microbenchmarks
          |
          v
Measure candidate kernels
          |
          v
Run selected verification tests
          |
          v
Determine execution preferences
          |
          v
Save profile to LMDB
          |
          v
Export JSON snapshot when required
```

## 9.3 Calibration identity

Calibration must be tied to:

- Model fingerprint.
- Hardware fingerprint.
- Driver/runtime version.
- Backend version.
- Kernel implementation version.
- Relevant precision configuration.

A profile from RDNA2 must not automatically be applied to RDNA4.

A profile from one quantisation format must not automatically be applied to another.

---

# 10. ARLS: Adaptive Reward and Learning System

ARLS learns from measured outcomes.

It must not confuse statistical adaptation with neural-network training.

There are different kinds of learning:

| Learning type | Meaning |
|---|---|
| Performance learning | Which kernel performs better |
| Scheduling learning | Which execution order reduces stalls |
| Residency learning | Which weights or experts should be prefetched |
| Precision learning | Which representation meets accuracy and performance requirements |
| Speculation learning | Which proposal strategy is effective |
| Model training | Actual changes to neural network parameters |

The first five are part of the current architecture.

Full model training is not a core requirement.

## 10.1 Reward must be evidence-based

Potential reward inputs:

- Verified numerical correctness.
- End-to-end throughput.
- Latency.
- Memory efficiency.
- Reduced transfer stalls.
- Reduced kernel overhead.
- Successful speculative acceptance.
- Successful regression tests.
- Independent evaluation results.

User feedback may be recorded separately, with its provenance.

Do not treat an unverified optimisation as a successful learning outcome.

## 10.2 Example

Suppose the runtime has three candidate kernels.

```json
{
  "operation": "q8_matmul",
  "candidates": [
    {
      "kernel": "kernel_a",
      "median_us": 320,
      "verification": "pass"
    },
    {
      "kernel": "kernel_b",
      "median_us": 280,
      "verification": "pass"
    },
    {
      "kernel": "kernel_c",
      "median_us": 250,
      "verification": "fail"
    }
  ],
  "selected": "kernel_b",
  "reason": "kernel_c failed independent verification"
}
```

The fastest kernel is not automatically the winner.

Correctness is a prerequisite.

---

# 11. AIRS: Automated Intelligence, Research and Self-Correction

AIRS investigates problems and proposes improvements.

It should not have unrestricted authority to modify production code.

Its workflow:

```text
OBSERVATION
    |
    v
Detect anomaly or optimisation opportunity
    |
    v
Create investigation record
    |
    v
Collect relevant execution evidence
    |
    v
Research implementation and hardware documentation
    |
    v
Generate candidate explanation
    |
    v
Propose code or configuration change
    |
    v
Build isolated test
    |
    v
Run regression tests
    |
    v
Run IVAC verification
    |
    v
Benchmark
    |
    +---- FAIL: Reject and record evidence
    |
    +---- PASS: Mark candidate validated
                    |
                    v
              Controlled integration
```

AIRS must retain:

- Original problem.
- Evidence.
- Hypothesis.
- Proposed change.
- Files affected.
- Test results.
- Verification results.
- Benchmark results.
- Final decision.

It must distinguish between:

- Confirmed bug.
- Suspected bug.
- Performance opportunity.
- Experimental hypothesis.
- Rejected proposal.

AIRS must not claim a fix is successful merely because the code compiles.

---

# 12. Memory and streaming supervision

The RISC-V supervisor should help improve the runtime's memory decisions.

It does not replace the memory manager.

The actual runtime remains responsible for allocation, streaming and eviction.

## 12.1 Required memory model

The intended architecture is:

```text
NVMe
  |
  v
Bounded host staging
  |
  v
GPU transfer
  |
  v
VRAM working set
```

The system must not require the entire model to be resident in RAM or VRAM.

A configurable ceiling of 30% of available system RAM is a maximum policy limit, not a target allocation.

## 12.2 What the supervisor learns

- Layer access order.
- Weight reuse.
- Prefetch accuracy.
- Transfer latency.
- Cache hit rate.
- Cache miss penalty.
- Eviction usefulness.
- Memory pressure.
- Expert access patterns for MoE models.

## 12.3 JIT prefetch

The supervisor may recommend prefetching based on observed execution patterns.

It must not override actual model execution order.

For MoE:

- The router remains authoritative.
- Predicted expert usage is only a prefetch hint.
- A predicted expert must not be treated as selected.
- Prefetch decisions must be reversible.
- Unused prefetched experts must be evicted when appropriate.

This distinction is essential.

---

# 13. Quantisation and adaptive precision supervision

The supervisor should understand the numerical characteristics of different weight representations.

Potential representations include:

- Ternary.
- Q2.
- Q3.
- Q4.
- Q5.
- Q6.
- Q8.
- FP16.
- BF16.
- FP32.

It should not assume that higher nominal bit width always provides the best performance or that lower bit width is always acceptable.

Precision selection must consider:

- Reconstruction error.
- Activation-weighted error.
- Layer sensitivity.
- Numerical divergence.
- Output behaviour.
- Hardware throughput.
- Memory traffic.
- Available alternative representations.

## 13.1 AWRM and IVAC relationship

AWRM can be used as the adaptive weight representation manager.

Its role is to decide which representation is appropriate for a tensor, layer or block.

IVAC evaluates the resulting numerical behaviour.

SACE calibrates the hardware-specific execution cost.

ARLS learns from the measured outcomes.

The supervisor coordinates these decisions.

## 13.2 Immutable source weights

Original model weights must remain immutable.

If the runtime uses a low-bit source representation, it cannot recover information that the source representation no longer contains.

Precision promotion is possible only when a higher-precision representation or a valid reconstruction source exists.

Do not silently overwrite the original model.

---

# 14. FITQ and future quantisation formats

FITQ must be treated as a format-specific representation.

The supervisor must not assume all quantised weights are ordinary integer matrices.

The architecture must support format adapters.

A format adapter should expose:

- Format identity.
- Version.
- Tensor metadata.
- Logical dimensions.
- Physical storage layout.
- Tile dimensions.
- Scaling rules.
- Rotation rules.
- Decoder requirements.
- Precision characteristics.
- Backend compatibility.

FITQ-specific decoding belongs in the relevant format and kernel implementation.

The RISC-V subsystem can:

- Track FITQ tensor properties.
- Record decoder performance.
- Verify selected decode operations.
- Compare format-specific numerical behaviour.
- Learn which FITQ code rates work well for particular layers.
- Recommend execution strategies.

It must not contain hard-coded assumptions that FITQ is the only future format.

The same abstraction should allow other compressed formats later.

---

# 15. QwenLinux and neural circuit compilation

QwenLinux demonstrates an interesting separate idea: a neural network can be transformed into a deterministic computational circuit for a constrained task.

The relevant ideas are:

- Explicit reference semantics.
- Deterministic state transitions.
- Sparse trigger buckets.
- Fused execution steps.
- Exact-zero path elimination.
- Runtime fallback when assumptions are invalid.
- Bit-exact comparison against a reference implementation.

These ideas may inform the RISC-V micro-engine and IVAC.

However, QwenLinux's neural circuit compiler must remain a separate experimental subsystem.

Do not assume that the whole language model should be compiled into a RISC-V circuit.

Do not merge QwenLinux's CPU executor into the primary inference path without evidence.

Potential future integration:

```text
RocmInfer
    |
    +---- Main neural inference
    |
    +---- RISC-V supervisory micro-engine
    |
    +---- IVAC reference verification
    |
    +---- Experimental neural circuit compiler
```

The neural circuit compiler may eventually generate specialised deterministic components, but that is not required for the current implementation.

---

# 16. Architectural compatibility with future model evolution

Dense-to-MoE conversion is explicitly outside the current implementation scope.

Do not build or implement dense-to-MoE conversion now.

However, do not design the current system in a way that makes future model architectures impossible to support.

This requires a few architectural rules.

## 16.1 Separate model identity from execution representation

A model must have a logical identity independent of how its weights are physically stored or executed.

For example:

```text
Logical model
    |
    +---- GGUF representation
    |
    +---- Safetensors representation
    |
    +---- FITQ representation
    |
    +---- Future representation
```

Do not use a file extension as the sole model identity.

## 16.2 Separate tensor identity from physical storage

Every tensor should have:

- Logical tensor ID.
- Layer association.
- Logical shape.
- Semantic role.
- Data type or quantisation representation.
- Physical storage location.
- Backend compatibility.

This allows the same logical tensor to be represented differently.

## 16.3 Do not hard-code dense-only assumptions

The observation and intelligence schemas must support:

```text
Model
  |
  +---- Layers
          |
          +---- Attention
          |
          +---- Dense FFN
          |
          +---- MoE block
                  |
                  +---- Router
                  |
                  +---- Shared expert
                  |
                  +---- Routed experts
```

A dense model simply has no router or expert collection.

Do not manufacture empty expert records unnecessarily.

## 16.4 Do not make experts a required abstraction

The runtime must be able to describe ordinary dense projections without pretending that every projection is an expert.

Where MoE exists, use a separate optional expert-routing abstraction.

## 16.5 Preserve architecture-neutral observations

Execution observations should identify:

- Model.
- Layer.
- Logical tensor.
- Operation.
- Backend.
- Kernel.
- Hardware.
- Input shape.
- Output shape.
- Quantisation representation.
- Execution result.

They should not depend on whether the model was originally dense or MoE.

This is what preserves future compatibility.

---

# 17. Required interfaces between components

The system should use explicit interfaces.

Avoid tight coupling between the micro-engine and internal runtime classes.

Suggested interfaces:

```cpp
struct ModelIdentity;
struct HardwareIdentity;
struct TensorDescriptor;
struct ExecutionEvent;
struct VerificationRequest;
struct VerificationResult;
struct CalibrationProfile;
struct IntelligenceRecord;
struct OptimizationProposal;
```

Suggested logical APIs:

```cpp
class IExecutionObserver {
public:
    virtual void on_model_loaded(const ModelIdentity&) = 0;
    virtual void on_kernel_execution(const ExecutionEvent&) = 0;
    virtual void on_layer_completed(const ExecutionEvent&) = 0;
    virtual void on_memory_event(const ExecutionEvent&) = 0;
};

class IVerificationEngine {
public:
    virtual VerificationResult verify(
        const VerificationRequest& request
    ) = 0;
};

class ISupervisor {
public:
    virtual void observe(const ExecutionEvent& event) = 0;
    virtual OptimizationProposal evaluate() = 0;
};

class IIntelligenceStore {
public:
    virtual bool load_profile(const ModelIdentity&) = 0;
    virtual bool persist_observation(const IntelligenceRecord&) = 0;
};
```

These are interface sketches, not a demand to adopt these exact class names.

The final API must be aligned with the existing RocmInfer codebase.

## 17.1 Event handling

The inference engine must not block on non-critical supervisory work.

Use:

- Bounded event queues.
- Compact event records.
- Backpressure.
- Sampling.
- Priority levels.
- Asynchronous persistence.

Critical verification requests may require synchronisation.

Ordinary statistics must not cause a GPU synchronisation after every kernel launch.

## 17.2 Failure handling

If the RISC-V supervisor is unavailable:

- Normal inference must continue.
- The runtime must use safe default policies.
- Verification must be marked unavailable, not passed.
- Learning updates must be suspended.
- Existing valid calibration may still be used.

If LMDB is unavailable:

- A validated portable profile may be used where possible.
- The runtime must not corrupt the model or its weights.
- Persistent learning must be disabled until storage is restored.

The supervisory subsystem must not become a single point of failure for inference.

---

# 18. Security, integrity and reproducibility

Every learned record must have provenance.

For important records retain:

- Model fingerprint.
- Hardware fingerprint.
- Runtime version.
- Kernel version.
- Measurement method.
- Timestamp.
- Verification status.
- Source event or experiment ID.

Do not accept stale observations as current facts without checking compatibility.

Do not silently combine measurements from incompatible hardware or software versions.

Use atomic LMDB transactions.

Use versioned JSON exports.

Keep original model weights immutable.

Record rejected optimisation candidates as well as successful ones.

---

# 19. Implementation plan

Implementation must be incremental.

Do not ask an agent to implement the entire architecture in one pass.

## Phase 1: Establish the architecture and data contracts

Tasks:

1. Inspect the current RocmInfer repository.
2. Identify the model-loading path.
3. Identify tensor metadata structures.
4. Identify backend dispatch.
5. Identify memory manager.
6. Identify existing JSON profiles.
7. Identify existing LMDB usage, if any.
8. Identify current expert-routing observations.
9. Identify current verification or benchmark infrastructure.
10. Document existing implementations versus missing functionality.

Deliverables:

- Architecture map.
- Existing component inventory.
- JSON schema proposal.
- LMDB key/value schema proposal.
- Interface proposal.
- Gap analysis.

Do not implement speculative features during this phase.

## Phase 2: Intelligence profile foundation

Implement:

1. Model fingerprinting.
2. Hardware fingerprinting.
3. JSON schema validation.
4. Profile import.
5. Profile versioning.
6. LMDB persistence.
7. Idempotent import.
8. In-memory working profile.
9. JSON export.
10. Integrity tests.

Acceptance criteria:

- Same profile imported twice does not duplicate records.
- Different model weights do not share model-specific intelligence.
- Different hardware profiles remain separate.
- Invalid schemas are rejected.
- A database restart preserves valid intelligence.
- The in-memory profile can be rebuilt from LMDB.

## Phase 3: RISC-V micro-engine foundation

Implement:

1. Micro-engine state.
2. Instruction definitions.
3. Arithmetic semantics.
4. Execution dispatcher.
5. Deterministic state transitions.
6. Error reporting.
7. Reference test suite.
8. Runtime interface.

Start with a small instruction set.

Do not attempt to implement a full RISC-V processor unless an existing design genuinely requires one.

Acceptance criteria:

- Every instruction has documented semantics.
- Every instruction has independent tests.
- Identical input produces deterministic output.
- Invalid operations fail explicitly.
- The engine can process structured runtime observations.

## Phase 4: Execution observation

Implement the observation interface.

Start with:

- Model load events.
- Kernel execution events.
- Layer execution events.
- Memory events.
- Verification events.

Persist selected observations to LMDB.

Do not persist every low-level event indiscriminately.

Use aggregation and sampling where appropriate.

Acceptance criteria:

- Event loss is measurable.
- Event queues are bounded.
- Inference does not block on ordinary database writes.
- Events can be traced to model and hardware identities.

## Phase 5: IVAC

Implement independent reference verification for a small set of operations first.

Recommended order:

1. Quantisation/dequantisation.
2. Simple reductions.
3. Dot products.
4. Matrix multiplication samples.
5. Tensor transformations.
6. Selected attention-related operations.

Acceptance criteria:

- Known-good operations pass.
- Deliberately corrupted outputs fail.
- Tolerances are operation-specific.
- Verification records are persistent.
- A failed kernel can be quarantined from candidate selection.

## Phase 6: SACE

Implement startup calibration.

Start with a small number of representative kernels.

Persist calibration results with model and hardware fingerprints.

Acceptance criteria:

- Calibration is skipped when a valid profile exists.
- Calibration reruns after relevant changes.
- Calibration does not exceed its configured time budget without explicit permission.
- Results are reproducible within defined statistical tolerances.

## Phase 7: ARLS

Start with simple evidence-based selection.

Examples:

- Choose the faster verified kernel.
- Avoid a kernel with failed verification.
- Select a prefetch policy based on measured hit rates.
- Disable a speculative method that fails its acceptance or throughput requirements.

Do not start with complex reinforcement learning.

First establish trustworthy observations and measurable rewards.

## Phase 8: AIRS

Implement investigation records and experimental proposals.

Allow AIRS to:

- Collect evidence.
- Identify regressions.
- Generate hypotheses.
- Propose isolated changes.
- Run tests.
- Report outcomes.

Do not permit automatic unreviewed production changes.

## Phase 9: Speculation and advanced precision

Only after the observation and verification foundations are stable:

- Add proposal-method tracking.
- Enforce the 98% acceptance requirement.
- Measure end-to-end speedup.
- Add adaptive precision recommendations.
- Integrate AWRM.
- Add FITQ format-specific observations and verification.

---

# 20. What must not be implemented now

The following are explicitly outside the current scope:

1. Dense-to-MoE conversion.
2. Automatic creation of expert networks.
3. Full neural model training.
4. Replacing the target model with a RISC-V model.
5. Replacing HIP or Vulkan execution.
6. Full-model weight decompression for supervisory purposes.
7. Automatic modification of original weights.
8. Automatic production deployment of AIRS patches.
9. A full general-purpose RISC-V operating system.
10. Treating every model as an MoE model.

These exclusions must not be interpreted as prohibiting future support.

The architecture must preserve extensibility without implementing these features now.

---

# 21. Non-negotiable engineering rules

1. The target model remains the inference authority.
2. The GPU remains responsible for accelerated model computation.
3. The RISC-V subsystem is supervisory and computational, not a replacement inference backend.
4. IVAC must provide independent verification.
5. JSON is a portable profile and interchange format.
6. LMDB is the persistent indexed intelligence store.
7. The in-memory profile is the runtime working representation.
8. Model identity must be fingerprint-based, not filename-based.
9. All learned observations must retain provenance.
10. Measurements and recommendations must be separate.
11. Speculation must meet the 98% acceptance requirement and demonstrate actual throughput improvement.
12. The actual MoE router remains authoritative.
13. Prefetch predictions must never override actual routing.
14. Memory staging must remain bounded.
15. The 30% RAM ceiling is a maximum policy limit, not a target.
16. Original weights remain immutable.
17. Precision promotion requires an available higher-precision representation.
18. Format-specific decoding must be isolated behind adapters.
19. Normal inference must continue if the supervisory subsystem fails.
20. Dense-to-MoE conversion is deferred, but architecture-neutral model and tensor abstractions must be preserved.

---

# 22. Definition of success

The architecture is successful when the RISC-V micro-engine can demonstrate the following:

### Intelligence

- Identify the loaded model correctly.
- Load the appropriate intelligence profile.
- Restore persistent observations.
- Maintain distinct model and hardware profiles.

### Observation

- Observe real inference execution.
- Track kernel and memory performance.
- Collect meaningful model-specific behaviour.
- Avoid excessive runtime overhead.

### Verification

- Independently verify selected operations.
- Detect deliberately introduced numerical errors.
- Record verification evidence.
- Prevent failed candidates from being treated as valid.

### Adaptation

- Select better verified execution strategies.
- Improve prefetch and residency decisions.
- Evaluate speculative strategies correctly.
- Learn from real execution results.

### Persistence

- Preserve intelligence across restarts.
- Avoid duplicate imports.
- Export portable JSON profiles.
- Maintain integrity and provenance.

### Extensibility

- Support dense models without artificial expert structures.
- Support MoE models through optional routing abstractions.
- Support different quantisation formats.
- Allow future model architectures without redesigning the intelligence layer.

---

# 23. Instructions to the coding agent

Before changing code, inspect the actual repository.

Do not assume that the architecture described here already exists.

Produce a status report for every component:

| Component | Status |
|---|---|
| Existing and working | Verified in source and tests |
| Existing but incomplete | Code exists, functionality incomplete |
| Stubbed | Interface exists, implementation absent |
| Missing | No implementation found |
| Experimental | Exists but not production-ready |
| Unverified | Claims exist but no reliable test evidence |

For each proposed implementation:

1. Identify the existing source files.
2. Identify the interfaces that need to change.
3. Identify dependencies.
4. Identify data structures.
5. Define the execution flow.
6. Define failure handling.
7. Define tests.
8. Implement the smallest working increment.
9. Compile.
10. Run tests.
11. Record measured results.
12. Update this architecture document only when implementation evidence justifies the change.

Do not create duplicate systems when an existing implementation can be extended.

Do not invent APIs or data fields without checking the repository.

Do not replace existing functionality merely to make the code resemble this document.

Do not mark a feature complete because a class, header or JSON file has been created.

A feature is complete only when its intended behaviour is implemented, integrated and tested.

**The objective is not to build a RISC-V demonstration alongside RocmInfer. The objective is to give RocmInfer an independent, deterministic supervisory intelligence that can observe, verify, learn and improve the inference system over time.**