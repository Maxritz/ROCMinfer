# Adaptive, Self-Improving Inference Engine
## Architecture and implementation proposal

**Status:** Proposed architecture, not an implementation claim  
**Scope:** Inference, observation, runtime intelligence, error diagnosis, resource management, kernel optimisation and operational reliability  
**Deferred research option:** Dense-to-MoE model training, conversion and continuous model-weight evolution are deliberately separated in Section 15.

---

## 1. Executive summary

This document describes an AMD-focused inference engine that can observe its own execution, learn useful operational patterns, diagnose errors, optimise runtime decisions and improve its performance without requiring a separate training GPU.

The core design separates inference from learning:

- **Inference** executes the model and must remain available even when background learning or research is running.
- **Observation** records routing, activation summaries, timing, memory behaviour and execution outcomes.
- **Intelligence** persists model-specific knowledge in LMDB (https://github.com/Mithril-mine/libmdbx) and exposes portable model profiles as JSON.
- **Reward and evaluation** score outcomes using independent evidence.
- **Correction research** investigates failures and tests candidate remedies in isolation.
- **Resource management** coordinates NVMe, RAM, VRAM, KV cache, expert residency and background work.
- **Kernel intelligence** benchmarks compatible implementations and retains known-good fallbacks.
- **Verification and lineage** make every operational change attributable, reproducible and reversible.

The system must not equate statistical learning with model-weight training. The core engine can learn routing preferences, prefetch predictions, cache policies, kernel configurations and diagnostic knowledge using CPU-side processing. Updating neural weights or constructing a new MoE model is a separate research and training activity, explicitly deferred below.

## 2. Goals

1. Execute supported dense and MoE models efficiently on AMD hardware.
2. Keep RAM and VRAM residency bounded and purposeful.
3. Stream weights and other data asynchronously from NVMe where appropriate.
4. Observe actual MoE routing decisions without replacing the model's router.
5. Build task-conditioned model intelligence from measured execution.
6. Learn from verified outcomes and operational feedback.
7. Detect, classify, reproduce and investigate errors.
8. Optimise kernels and runtime choices using measured performance and correctness.
9. Keep inference independent of background learning.
10. Maintain versioned, auditable profiles and operational state.

### Non-goals for the core implementation

- Automatically rewriting model weights.
- Claiming that an inference reward system trains the underlying model.
- Converting arbitrary dense models into equivalent MoE models without training or validation.
- Trusting externally supplied JSON profiles or research findings without validation.
- Automatically deploying unverified source-code or kernel changes.

## 3. High-level architecture

```mermaid
flowchart TB
    subgraph INFERENCE["Inference plane"]
        RUNTIME["Model runtime"]
        BACKEND["CPU / HIP / Vulkan backends"]
        OPS["Attention, FFN, MoE, sampling"]
        RUNTIME --> BACKEND --> OPS
    end

    subgraph OBSERVE["Observation plane"]
        OBS["Execution observer"]
        TRACE["Bounded trace and metrics buffers"]
        OBS --> TRACE
    end

    subgraph INTELLIGENCE["Persistent intelligence"]
        MIP["Model Intelligence Profile (JSON)"]
        LMDB["LMDB model intelligence store"]
        HOT["In-memory hot profile"]
        MIP --> LMDB --> HOT
    end

    subgraph LEARNING["Runtime learning"]
        REWARD["Adaptive Reward and Learning System"]
        CREDIT["Causal credit / attribution"]
        SCHED["Adaptive learning scheduler"]
        REWARD --> CREDIT --> SCHED
    end

    subgraph CORRECTION["Error and verification"]
        AIRS["Automated Intelligence, Research and Self-Correction"]
        IVAC["Independent verification"]
        TESTS["Regression and workload tests"]
        AIRS --> IVAC --> TESTS
    end

    subgraph RESOURCES["Resource management"]
        URIM["Unified Resource Intelligence Manager"]
        STREAM["NVMe streaming and staging"]
        KV["KV cache manager"]
        MERM["MoE expert residency manager"]
        URIM --> STREAM
        URIM --> KV
        URIM --> MERM
    end

    subgraph OPT["Kernel optimisation"]
        KIAE["Kernel Intelligence and Autotuning"]
        PROFILES["Hardware-specific kernel profiles"]
        KIAE --> PROFILES
    end

    OPS --> OBS
    TRACE --> LMDB
    HOT --> REWARD
    REWARD --> LMDB
    SCHED --> URIM
    AIRS --> LMDB
    IVAC --> REWARD
    PROFILES --> BACKEND
    MERM --> OPS
```

The diagram describes logical responsibilities. It does not require every subsystem to be a separate process. Initial implementations can be libraries or worker threads with explicit interfaces.

## 4. Inference and execution plane

### 4.1 Runtime responsibilities

The runtime owns:

- Model loading and unloading.
- GGUF parsing and tensor metadata.
- Tokenisation and chat-template handling.
- Graph construction and execution.
- Attention, FFN, MoE, normalisation, RoPE and sampling.
- CPU and supported GPU backend dispatch.
- KV-cache lifecycle.
- Cancellation, batching and request scheduling.

The runtime must expose structured events and metrics to the observation plane. It must not synchronously wait for research, profile persistence or background optimisation.

### 4.2 Capability discovery

On model load, inspect and record:

- Architecture and architecture revision.
- Tensor names, shapes, types, offsets and layouts.
- Quantisation formats and block metadata.
- Attention type, head counts and dimensions.
- FFN activation and projection structure.
- MoE expert count, top-K and router representation, if present.
- Vocabulary, tokenizer and chat template.
- Context length and RoPE configuration.
- Backend and kernel compatibility.

Generate a capability manifest with explicit states: `supported`, `supported_with_constraints`, `experimental`, or `unsupported`. Recognition of an architecture must not be treated as proof that all its operations are implemented.

## 5. Execution observer and RISC-V role

The observer records actual runtime behaviour. Where a RISC-V execution component is used, it should provide an independent, deterministic environment for selected analysis, trace processing, prediction algorithms or reference semantics.

RISC-V is not inherently a numerical oracle and does not automatically know which experts are useful. Its value comes from a defined implementation and semantic contract.

### 5.1 Observe actual MoE routing

For each MoE layer, capture, subject to sampling and privacy controls:

- Selected expert IDs.
- Router scores or probabilities.
- Top-K configuration.
- Token/task context label, if available.
- Layer identifier.
- Expert co-activation.
- Routing latency.
- Expert cache hit or miss.
- Prefetch outcome.
- Whether the routed expert was actually required.

The model's router remains authoritative. Learned profiles may predict and prefetch experts, but must never silently substitute predicted expert IDs for actual router output.

### 5.2 Observe dense models

A dense model has no expert-routing decisions. For dense models, collect appropriate signals such as:

- Layer and FFN activation summaries.
- Neuron or channel co-activation summaries.
- Tensor and layer output statistics.
- Sensitivity measurements.
- Task-conditioned behaviour.

Do not describe these as expert routing observations.

### 5.3 Trace overhead

Use bounded, asynchronous buffers, sampling and aggregation. Do not retain every activation tensor by default. Full activation capture is expensive and should be an explicitly enabled diagnostic mode with strict storage and privacy limits.

## 6. Model Intelligence Profile and LMDB

### 6.1 Responsibilities

The JSON sidecar is a portable, human-readable seed and snapshot. LMDB is the local operational store for indexed, transactional observations and learned runtime statistics. An in-memory hot profile serves the inference path.

Suggested sidecar naming:

```text
model.gguf
model.intelligence.json
model.manifest.json
```

The manifest can identify model and tokenizer fingerprints, profile schema, quantisation and related artefacts.

### 6.2 Import lifecycle

1. Load model metadata and compute or verify a model fingerprint.
2. Locate the optional intelligence sidecar.
3. Validate JSON syntax, schema version, provenance and model compatibility.
4. Compute a content hash.
5. Check LMDB for the combination of model fingerprint, profile hash and schema version.
6. Import transactionally only when required.
7. Load the hot subset into RAM.
8. Continue inference if the profile is absent or invalid, using conservative defaults.
9. Periodically persist aggregated observations and export a new sidecar snapshot when configured.

Use content hashes, not modification time alone, to detect changes. Never merge profiles from different model fingerprints without an explicit, validated migration.

### 6.3 Task-conditioned profiles

Profiles can distinguish coding, C++, Python, ROCm, Vulkan, mathematics, analysis, language and other workload families. Task classification must be treated as uncertain metadata, not ground truth. Support user-selected labels, classifier confidence and an `unknown` category.

For MoE models, store layer-specific distributions, counts, recency, confidence, co-activation and workload conditions. Expert usage frequency is not proof of expert quality or causal contribution.

### 6.4 Suggested LMDB databases

| Database | Purpose |
|---|---|
| `model_registry` | Model fingerprints, architecture and versions |
| `profile_imports` | Imported sidecar hashes and schema versions |
| `routing_observations` | Aggregated task- and layer-conditioned routing |
| `activation_summaries` | Bounded dense-model activation summaries |
| `expert_statistics` | Expert usage, co-activation and cache outcomes |
| `performance_profiles` | Latency, throughput and resource measurements |
| `error_events` | Structured error records |
| `error_signatures` | Deduplicated recurring failure patterns |
| `research_records` | Research sources, hypotheses and evidence |
| `fix_candidates` | Proposed remedies and test status |
| `verified_fixes` | Reproducible, verified operational corrections |
| `reward_events` | Reward inputs, provenance and outcomes |
| `kernel_profiles` | Hardware-specific kernel selections |
| `regression_history` | Test outcomes and baseline comparisons |
| `model_lineage` | Model and profile provenance, without implying weight training |

Do not query LMDB on every token. Load hot records into memory and update them asynchronously.

## 7. Adaptive Reward and Learning System (ARLS)

The reward system evaluates outcomes and updates runtime intelligence. It does not automatically imply neural-network training.

### 7.1 Evidence sources

Possible reward evidence includes:

- Compiler and unit-test outcomes.
- Numerical comparison with a trusted reference.
- IVAC checks.
- Explicit user feedback.
- Measured latency and throughput.
- Cache hit rate and transfer cost.
- Memory pressure and reliability.
- Held-out evaluation results.

A model's assertion that its answer is correct is not sufficient evidence.

### 7.2 Reward dimensions

Maintain separate dimensions rather than hiding all trade-offs in one opaque score:

- Correctness and quality.
- Numerical fidelity.
- Reliability.
- Latency and throughput.
- Memory and transfer efficiency.
- Expert-routing utility.
- Verification confidence.

If a combined score is used, store the component scores, weights, evidence source and policy version. Do not allow performance gains to compensate for correctness failures.

### 7.3 Causal credit assignment

Do not reward every expert that happened to activate. Use controlled comparisons, counterfactual routing experiments where safe, ablation tests and attribution evidence. Distinguish correlation from causal contribution.

### 7.4 Core learning permitted without model training

The core system may update:

- Expert usage and task-conditioned statistics.
- Prefetch rankings and confidence.
- Cache and eviction policy statistics.
- Kernel-selection profiles.
- Error signatures and verified correction knowledge.
- Workload and resource estimates.

Changes to neural router parameters, expert weights or other model weights are outside the core runtime-learning scope and belong to the deferred research option.

## 8. AIRS: Automated Intelligence, Research and Self-Correction

AIRS detects errors, gathers evidence, researches likely causes, proposes remedies and tests them. It must not directly patch production code or active model weights.

### 8.1 Error classes

| Class | Examples | Evidence |
|---|---|---|
| Numerical | NaN, overflow, divergence | IVAC and reference comparisons |
| Routing | Expert collapse, poor balance, bad prefetch | Router and residency traces |
| Quality | Regression or incorrect result | Held-out evaluations and external tests |
| Performance | Slowdown, low bandwidth utilisation | Profiler and benchmark |
| Memory | Allocation failure, pressure, eviction churn | Resource telemetry |
| I/O and model integrity | Read failure, corrupt tensor, bad checkpoint | Checksums and loader diagnostics |
| Backend | Unsupported operation or kernel fault | Backend logs and differential tests |

### 8.2 Error record

Every event should include:

- Unique event and signature IDs.
- Model fingerprint and generation.
- Backend, device and driver/runtime identifiers.
- Operation, layer, tensor or expert where known.
- Workload category and reproducibility information.
- Expected and actual result.
- Relevant trace and metric references.
- Severity and confidence.
- Research status and candidate fixes.
- Verification outcome.

Avoid storing raw prompts or sensitive user data by default. Prefer hashes, redacted context and opt-in diagnostic capture.

### 8.3 Research and correction workflow

1. Detect and classify.
2. Deduplicate against known signatures.
3. Collect reproducible evidence.
4. Search trusted documentation, papers, issue trackers and source code.
5. Separate sourced facts from hypotheses.
6. Generate candidate fixes.
7. Reproduce in an isolated test environment.
8. Run targeted tests and regression suites.
9. Record success or failure, including failed hypotheses.
10. Promote only verified operational knowledge.

External research is advisory. A web page or issue comment is not a verified fix.

## 9. Unified Resource Intelligence Manager (URIM)

URIM coordinates resource budgets and deadlines across inference and background tasks.

### 9.1 Memory and storage roles

- **NVMe:** persistent model weights, optional packed expert stores, checkpoints and caches.
- **RAM:** bounded I/O staging, metadata, scheduler state, hot intelligence and selected reusable buffers.
- **VRAM:** active/imminent weights, KV working set and compute workspace.
- **CPU:** orchestration, asynchronous I/O, scheduling, trace aggregation and supported CPU computation.

Do not force all dense weights or all KV data into RAM. Keep the minimum useful working set in the fastest suitable tier.

### 9.2 Coordination

URIM should coordinate:

- Weight streaming.
- KV-cache placement and paging.
- MoE expert residency.
- Prefetch deadlines.
- Background profiling and research.
- Kernel benchmarking.
- Memory quotas and backpressure.
- Eviction and recovery.

Use measured costs and deadlines rather than a single LRU policy. Track transfer latency, reuse, size, probability of use and the cost of a miss.

### 9.3 Asynchronous pipeline

Use bounded queues and ring buffers. Overlap reads and transfers with compute where dependencies permit. Apply backpressure when buffers or VRAM are full. Ensure cancellation and failure paths release resources safely.

## 10. MERM: MoE Expert Residency Manager

For models that already contain MoE layers, MERM manages expert residency.

- Actual router decisions determine required experts.
- Learned task profiles provide prefetch hints only.
- Expert cache policy considers reuse, size, load cost, deadlines and confidence.
- Prefill may batch tokens routed to the same expert.
- Decode must account for cold expert misses and transfer latency.
- Track hit rate, miss penalty, wasted prefetch and expert transfer volume.

Keep KV-cache management logically distinct from expert-weight management, even if URIM coordinates both.

## 11. KIAE: Kernel Intelligence and Autotuning Engine

KIAE selects and tunes kernels for supported hardware and workloads.

### 11.1 Process

1. Identify operation, shapes, strides, data types and quantisation.
2. Enumerate only compatible implementations.
3. Run correctness tests first.
4. Benchmark candidates under controlled conditions.
5. Measure latency, throughput, bandwidth and resource usage.
6. Store the winning configuration with hardware and software fingerprints.
7. Revalidate after driver, compiler, backend or model changes.
8. Retain a known-good fallback.

Maintain separate profiles for RDNA2 and RDNA4. Do not assume that a kernel configuration optimised for one architecture is optimal for the other.

A candidate that is faster but numerically incorrect must never be selected.

## 12. Verification, reliability and security

### 12.1 IVAC and independent verification

IVAC should provide independent checks for arithmetic and tensor operations where a suitable reference exists. It must distinguish:

- Quantisation error.
- Accumulation and kernel error.
- Expected implementation differences.
- Layer-level divergence.
- Final output or behavioural regression.

A RISC-V implementation is not automatically an independent oracle if it shares the same algorithmic defect. Use independent implementations and golden test vectors.

### 12.2 Test strategy

- CPU versus GPU differential tests.
- Randomised tensor and boundary tests.
- Quantisation and dequantisation tests.
- Attention and KV-cache tests.
- Router and expert execution tests.
- Long-context tests.
- Corrupt and truncated checkpoint tests.
- Concurrency, cancellation and recovery tests.
- Performance regression tests.

### 12.3 Security and trust

- Validate sidecar schema and model fingerprints.
- Treat external intelligence profiles as untrusted input.
- Record provenance for research and downloaded artefacts.
- Sandbox candidate fixes and generated code.
- Verify checksums and checkpoint integrity.
- Keep user data out of training and trace stores unless explicitly permitted.
- Require explicit policy and approval before production source-code or kernel changes.
- Preserve an audit trail for every promoted runtime profile.

## 13. Operational interfaces and subsystem contracts

Subsystems should exchange versioned, typed events rather than reach into one another's internal data structures.

Suggested event families:

```text
ModelLoaded
CapabilityManifestCreated
InferenceStarted
InferenceCompleted
RoutingObserved
ActivationSummaryRecorded
ResourcePressureChanged
KernelBenchmarkCompleted
ErrorDetected
ResearchTaskCreated
FixCandidateCreated
FixVerified
RewardComputed
ProfileUpdated
ModelProfileExported
```

Every event should include a schema version, model fingerprint, timestamp, source component and correlation ID. Large traces should be referenced by ID rather than copied into every event.

Suggested control interfaces:

- `inspect_model(model_ref) -> capability_manifest`
- `load_profile(model_fingerprint) -> hot_profile`
- `record_observation(event) -> status`
- `record_reward(evidence) -> reward_record`
- `submit_error(error_event) -> research_task_id`
- `schedule_benchmark(kernel_candidates, workload) -> benchmark_id`
- `get_resource_budget() -> resource_budget`
- `export_profile(model_fingerprint) -> profile_artifact`

These are conceptual contracts, not existing API claims.

## 14. Implementation roadmap

### Phase 0: Baseline and observability

- Capability manifest and model fingerprints.
- Structured logs and metrics.
- Bounded observer buffers.
- Baseline correctness and performance suites.

**Exit criteria:** reproducible baseline results and no mandatory observer dependency in the inference hot path.

### Phase 1: Persistent intelligence

- LMDB schema and transactions.
- JSON sidecar validation and import.
- Model-specific namespaces.
- Hot profile loading and periodic export.

**Exit criteria:** profiles survive restart, detect changed content and cannot cross-contaminate model namespaces.

### Phase 2: Runtime learning

- Routing and activation summaries.
- Task-conditioned statistics.
- Reward evidence model.
- Prefetch and cache policy updates.

**Exit criteria:** measured improvements to selected runtime decisions without model-weight changes or inference stalls.

### Phase 3: Error research and verification

- Error signatures and classification.
- AIRS research records.
- Isolated candidate-fix tests.
- IVAC and regression integration.

**Exit criteria:** a detected error can be reproduced, investigated and recorded with a verified or explicitly unverified outcome.

### Phase 4: Resource coordination

- URIM budgets and queues.
- NVMe streaming and backpressure.
- KV and expert residency coordination.
- Background workload throttling.

**Exit criteria:** inference remains stable under simultaneous streaming, profiling and background tasks.

### Phase 5: Kernel intelligence

- Candidate discovery.
- Correctness-first autotuning.
- Hardware-specific profiles.
- Fallback and invalidation policy.

**Exit criteria:** selected kernels pass correctness tests and demonstrate repeatable improvement on target hardware.

### Phase 6: Reliability and operational hardening

- Recovery and crash tests.
- Security and provenance checks.
- Full regression automation.
- Capability registry and support reporting.

**Exit criteria:** failures are contained, state is recoverable and unsupported capabilities are reported honestly.

---

## 15. Deferred research option: model training and dense-to-MoE conversion

**Status: explicitly out of scope for the core implementation. Keep this as a separate research track.**

This section records the idea for later feasibility analysis. It must not be treated as an approved implementation requirement for the initial engine.

### 15.1 Research objective

Investigate whether model-family-aware dense-to-MoE upcycling can use:

1. A dense source checkpoint.
2. A compatible MoE architecture or checkpoint as a destination reference.
3. A Model Intelligence Profile collected from controlled workloads.
4. A converter that constructs expert weights and router structures.
5. Distillation, calibration or further training where necessary.

The intended outcome is a family-compatible specialist MoE whose quality, resource use and speed can be measured against the dense teacher.

### 15.2 Separate evidence sources

- Dense-model profiling supplies activation and FFN behaviour. Dense models do not have expert routing decisions.
- Existing-MoE profiling supplies actual router choices, expert co-activation and expert-use statistics.
- An existing MoE's expert IDs do not directly map to dense-model neurons or FFN channels. Cross-model correspondence must be measured, not assumed.

### 15.3 Candidate conversion strategies

**Replication-based upcycling:** initialise multiple experts from copies of a dense FFN. This can provide a function-preserving starting point if expert outputs are identical and the selected routing weights sum to one. It increases parameter storage and initially duplicates computation.

**Partition-based construction:** divide compatible FFN intermediate channels and corresponding projection weights into expert groups. This can reduce active computation but generally changes the dense function and requires validation and likely calibration or training.

**Hybrid initialisation:** combine shared dense capacity, replicated or partitioned experts and measured router initialisation. Feasibility is model- and architecture-dependent.

### 15.4 Technical questions to resolve

- Which dense and MoE architecture pairs have compatible tensor shapes and operations?
- Can attention, embeddings, norms and output projections be copied directly?
- How are gate, up and down projections mapped for each FFN variant?
- What router structure and scaling preserve the initial function?
- How should identical expert initialisations be differentiated during training?
- Which activation traces provide useful task-conditioned specialisation evidence?
- How much profiling is needed beyond an initial workload of one hundred tasks per category?
- What distillation data, compute and validation are required?
- Can conversion operate in bounded NVMe chunks?
- What training representation is needed before final GGUF export?
- How should expert count, top-K, quantisation and residency affect the quality/performance trade-off?

### 15.5 Critical constraints

- Source weights are available, but expert structure and router parameters may need to be constructed.
- Weight copying does not automatically create useful specialised experts.
- Replication can preserve the initial function under the correct routing aggregation, but does not itself reduce computation.
- Partitioning changes computation and cannot be assumed equivalent.
- A family name alone does not guarantee tensor compatibility.
- GGUF is primarily an inference interchange format; training should use a suitable higher-precision or otherwise trainable representation.
- Any resulting model must be compared with the dense teacher and held-out workload suites.
- The original dense checkpoint must remain immutable.

### 15.6 Separate deliverables for the research track

- Architecture compatibility matrix.
- Dense and MoE profiling schema.
- Weight-mapping specification.
- Expert initialisation experiments.
- Router initialisation and training experiments.
- Distillation and evaluation plan.
- Memory and I/O feasibility study.
- GGUF export and compatibility specification.
- Reproducible prototype and benchmark report.

No dense-to-MoE conversion should be implemented in the core engine until this research track establishes a validated method for at least one concrete architecture pair.

---

## 16. Acceptance principles

The system is successful only when the following are demonstrated:

1. Inference does not block on profile persistence, research or background optimisation.
2. Missing or invalid intelligence profiles do not prevent normal model execution.
3. Model-specific observations remain isolated by fingerprint.
4. Actual router output remains authoritative.
5. Rewards require attributable evidence and preserve their provenance.
6. Unverified fixes and external research cannot alter production execution.
7. Resource use remains bounded and observable.
8. Kernel optimisation is correctness-first and reversible.
9. Runtime learning improves measurable operational decisions.
10. Every capability is labelled according to its actual implementation and test status.
11. Training and dense-to-MoE conversion remain deferred until separately evaluated.

## 17. Key architectural principle

**Inference must remain independent of learning, while verified learning must continuously improve future inference decisions.**

The initial deliverable is a reliable, observable, resource-aware inference engine with persistent operational intelligence and an evidence-based correction loop. Model-weight training and dense-to-MoE conversion remain a separate research option rather than a hidden dependency of the core system.
