# CUDA inference flow of latest upstream NInfer

Basis: `Neroued/ninfer` `master` `06013e643` (2026-12-16), CUDA `sm_120a` / `sm_121a` only.
Purpose: show the current CUDA-shaped function and data flow end to end, and mark the exact
boundaries a native RDNA2 backend replaces. This is a reference map, not a proposal to retain the
CUDA design.

## 1. Top-level ownership and request lifecycle

```mermaid
flowchart TD
    U["Product: CLI / Serve / PPL / scoring"] --> FE["Frontend<br/>tokenizer, chat template, media, grammar, PreparedPrompt"]
    FE --> E["Engine::Impl<br/>runtime::EngineCore or CausalScoreCore"]
    E --> RM["ResourceManager / Instance<br/>artifact, ModelDefinition, Session, Executor, startup memory"]
    E --> SESS["Session<br/>SequencePlan, RequestBasePlan, checkpoints, COW state"]
    SESS --> CD["ContextDirectory<br/>KV pages, linear-attention state, history, prefix source"]
    SESS --> EX["Executor<br/>LocalExecutor or DistributedExecutor"]
    EX --> RP["RankProgram<br/>Compute frames, Context frames, DecodeGraphSuite"]
    RP --> MO["Model execution<br/>Qwen3.5 TextRun, GDN, attention, MLP, MoE, sampling"]
    MO --> OPS["Public Ops headers<br/>ninfer/ops/*.h"]
    OPS --> CORE["Core + target kernels<br/>CUDA runtime/driver, cuBLAS/CUTLASS/custom launches"]
    CD --> RP
```

Request/execution transitions (from `runtime/executor/contract.h`, `engine_core.h` and
`engine_schedule.inl`):

```mermaid
stateDiagram-v2
    [*] --> Prepared: Frontend::prepare + PreparedPrompt
    Prepared --> Submitted: EngineCore::submit -> reservation + Work
    Submitted --> Running: LocalExecutor::submit -> RankProgram::start
    Running --> DecisionNeeded: Policy or logits/grammar needs host choice
    DecisionNeeded --> Running: EngineCore::supply_decision -> Executor::supply
    Running --> ResultReady: RankProgram::poll -> ResultReady<Protocol>
    ResultReady --> Retiring: EngineCore::commit -> Executor::commit
    DecisionNeeded --> Discarding: cancel / discard
    Running --> Discarding: cancel / discard
    ResultReady --> Discarding: discard
    Retiring --> DeviceRetired: device retirement observed
    Discarding --> DeviceRetired: retirement after discard
    DeviceRetired --> [*]: frame released; Session commits or discards state
```

Key ownership rules in the current tree:

| Layer | Current responsibility | CUDA coupling |
|---|---|---|
| Product + Frontend | CLI/serve/scoring protocols, tokenization, chat template, grammar, media, output session | Mostly host; media/image encode may use CUDA memory/streams |
| Engine / EngineCore | Request admission, slots/lanes, scheduling decisions, prefill/decode/speculative budget, commit/discard, public metrics | `EngineCore<Instance>` owns model-specific RuntimeTypes; calls Executor contract |
| Session + ContextDirectory | Logical sequence state, checkpoints, prefix reuse, COW KV/state, context buckets/pages | Allocates device state through Core; sizes by CUDA multiprocessor count |
| Executor | Frame reservation/ticket protocol, command sequencing, host/device timing, rank transport | `LocalExecutor<Qwen35>` drives `RankProgram`; `DistributedExecutor` for multi-rank |
| RankProgram | Per-rank validation, compute/context frame lifecycle, work start/supply/poll/commit/discard, workspace, graph capture/replay | Includes CUDA graphs, `DecodeGraphSuite`, `ContextBucketSite`, `SlotPatchSite` |
| Model execution | Qwen3.5 `TextRun`, `CausalAttentionReadout`, `dense_mlp`, `gdn`, MTP/draft, sampling, state updates | `CudaExecutionView`, `ContextBucket`, `CudaGraph` assumptions |
| Ops + Core | Closed mathematical/state-transition implementations, memory, streams, events, weights, caches | CUDA-only headers, PTX/inline asm, WMMA/MMA/CUTLASS target routes, cuBLAS/Driver API |

## 2. Function-level CUDA execution call chain

```mermaid
flowchart TD
    A["ninfer::Engine::Impl"] -->|"GenerationCore = runtime::EngineCore<runtime::InferenceInstance<qwen3_5::RuntimeTypes>>"| B["runtime::EngineCore<Instance>"]
    B --> C["Request submit / schedule"]
    C --> D["runtime::Executor<Protocol> interface"]
    D --> E["runtime::LocalExecutor<Qwen35> (or DistributedExecutor)"]
    E --> F["runtime::RankWorker<Qwen35>"]
    F --> G["qwen3_5::RankProgram (RankProgramImpl)"]
    G --> H{"Work path"}
    H -->|"Prefill / packed prefill / eager"| I["execution::TextRun<br/>PackedPrefillUpdate or SequenceUpdate"]
    H -->|"Decode / verify"| J["DecodeGraphSuite / ReplayRecords<br/>or eager execution::TextRun(StepUpdate)"]
    H -->|"Context operation"| K["Context frame: fold / append / materialize / state copy"]
    I --> L["Model execution helpers"]
    J --> L
    L --> M["Public Ops: ops::embedding, rmsnorm, linear_split, rope,<br/>causal_softmax_attention, gated_delta_net, linear_swiglu, linear_add,<br/>silu_gated_rmsnorm, sigmoid_mul, sampling"]
    M --> N["Op selector / workspace capacity / launcher<br/>target-specific CUDA routes"]
    N --> O["CUDA runtime / Driver API / graph nodes<br/>kernel launches, memcpy, events, cuBLAS/CUTLASS/custom kernels"]
    O --> P["ResultReady -> Engine decision/supply -> commit -> DeviceRetired"]
    G -.->|"start/supply/commit/discard/poll"| E
    E -.->|"ExecutionTicket, DecisionRequest, DecisionInput"| B
```

Important callable names in the chain:

- `runtime::EngineCore<Instance>::submit(...)`, scheduling and `supply_decision(...)`;
- `Executor::try_reserve(FrameKind)`, `submit(ExecutionReservation, Work)`, `supply(ExecutionTicket, DecisionInput)`, `commit(...)`, `discard(...)`, `poll()`;
- `RankProgram::validate_work`, `start(ExecutionRequest<ExecutionTypes>&&)`, `supply`, `commit`, `discard`, `poll()`;
- model entry: `execution::TextRun::start()` / `poll()`, `execution::CausalAttentionReadout::submit/execute`, `dense_mlp(...)`, `gdn_projection(...)`, `ops::gated_delta_net(...)`, `ops::causal_softmax_attention(...)`;
- model execution receives `CudaExecutionView` (device, stream, multiprocessor count) and writes into `MemoryArena` workspace plus frame/state device offsets.

## 3. Qwen3.5 text forward flow

`TextRun` traverses the model layers sequentially and yields to the runtime when MoE/context work
requires it. Inputs are `[width, batch]` token ids and cache positions; hidden/residual tensors are
BF16 `[channels, width, batch]` logically viewed as `[channels, columns]` with
`columns = width * batch`.

```mermaid
flowchart TD
    IDS["ids [W,B], cache_positions [W,B], rope_positions [W,1|3],<br/>kv_table_rows, optional valid_columns"] --> PRE["TextRun::prefix()<br/>ops::embedding or copy input_embeddings"]
    PRE --> RES["residual x: BF16 [hidden, columns]"]

    RES --> N1["ops::rmsnorm(residual, input_norm, eps, true) -> normalized"]
    N1 --> MIX{"layer mixer type<br/>config.layer_types[layer]"}

    MIX -->|"Full attention"| ATTN["attention(block)"]
    ATTN --> A1["attention_projection -> ops::linear_split<br/>Q, gate, K, V projections"]
    A1 --> A2["ops::rmsnorm(query, query_norm)<br/>ops::rmsnorm(key, key_norm)"]
    A2 --> A3["text_rope -> ops::rope (partial MRoPE)"]
    A3 --> A4{"PackedPrefillUpdate?"}
    A4 -->|"yes: ragged prefill"| A5["ops::causal_softmax_attention(ragged cache)<br/>paged KV update/appending inside Op"]
    A4 -->|"no: Sequence/Step/Replay"| A6["CausalAttentionReadout::submit/execute<br/>ops::causal_softmax_attention with cache view"]
    A5 --> A7["ops::sigmoid_mul(gate, attention)"]
    A6 --> A7
    A7 --> A8["ops::linear_add(attention, output.weight, residual, output.policy)<br/>residual updated"]

    MIX -->|"GDN / linear attention"| GDN["gdn(block)"]
    GDN --> G1["gdn_norm_control -> ops::gdn_norm_control_proj<br/>hidden, g, beta from input_norm + controls"]
    G1 --> G2{"Update kind"}
    G2 -->|"Sequence / PackedPrefill"| G3["gdn_projection (linear_split QKV+Z)<br/>ops::causal_conv1d_silu_split (conv state in/out)"]
    G2 -->|"Step / Replay"| G4["gdn_projection_update or gdn_projection_record<br/>ops::gdn_input_proj_conv_update/record"]
    G3 --> G5["ops::gated_delta_net / packed ragged recurrence<br/>state source -> destination"]
    G4 --> G6["ops::gated_delta_net_batch_update / replay_record<br/>state source -> destination"]
    G5 --> G7["ops::silu_gated_rmsnorm(o, norm, z)"]
    G6 --> G7
    G7 --> G8["ops::linear_add(normalized, output.weight, residual)<br/>residual updated"]

    A8 --> POST["post_mixer(layer)<br/>ops::rmsnorm(residual, post_attention_norm, eps, true) -> h"]
    G8 --> POST
    POST --> FFN{"block.ffn type"}
    FFN -->|"Dense"| D1["dense_mlp: ops::linear_swiglu(h, gate_up) -> activation<br/>then ops::linear_add(activation, down.weight, residual, policy)"]
    FFN -->|"MoE routed"| MO1["moe::execute / routed MoE body<br/>post_mixer_hidden -> shared/routed experts -> AddResidual epilogue"]
    D1 --> NEXT["complete_layer(): optional feature capture; layer++"]
    MO1 --> NEXT
    NEXT -->|"layer < num_layers"| N1
    NEXT -->|"all layers done"| FIN["TextRun::finish()<br/>ops::rmsnorm(residual, final_norm) -> hidden BF16"]
    FIN --> HEAD["Program head / logits / sampling / MTP draft/verify"]
    HEAD --> RESULT["ResultReady + DecisionNeeded/DecisionInput<br/>generated token ids / logits / scores"]

    subgraph MV["Per-layer cross-cutting state/workspace"]
        WS["MemoryArena workspace scopes<br/>projection/results/conv/recurrent/output temporary tensors"]
        KS["KV cache view (paged/cyclic/quantized formats)<br/>GDN conv + recurrent state views"]
        POL["Weight/linear policies + qtype selection<br/>target-specific CUDA launch route"]
    end
    ATTN -.-> WS
    ATTN -.-> KS
    ATTN -.-> POL
    GDN -.-> KS
    FFN -.-> POL
```

## 4. Prefill, decode, speculative verification and graph replay

```mermaid
flowchart LR
    subgraph Core["EngineCore scheduling loop"]
        Q["PreparedPrompt / queued request"] --> PL{"Plan execution unit"}
        PL -->|"Prompt tokens"| PF["Prefill unit<br/>chunked or packed ragged prefill<br/>PrefillBudgetPolicy"]
        PL -->|"One or more decode rows"| DC["Decode / verify unit<br/>decode target widths + optional drafts"]
        PL -->|"Context-only work"| CX["Context/state operation<br/>fold, append, materialize, copy"]
    end

    PF --> P1["Executor reserve Compute frame<br/>RankProgram::start(Work)"]
    P1 --> P2["TextRun with SequenceUpdate or PackedPrefillUpdate<br/>eager execution; prompt KV/state updated"]
    P2 --> P3["logits/sampling decision<br/>first token or sampled prefill positions"]

    DC --> D1["Reserve Compute frame<br/>work carries ids/positions/state/cache views"]
    D1 --> D2{"use_cuda_graph and captured route?"}
    D2 -->|"yes"| D3["DecodeGraphSuite::start_target(route)<br/>target graph replay; optional proposal graph / draft runner"]
    D2 -->|"no"| D4["eager TextRun(ReplayRecords or StepUpdate)"]
    D3 --> D5["TargetProgress / verify drafts / decision upload<br/>commit graph route + append draft history"]
    D4 --> D5
    D5 --> D6["Engine sampling decision -> supply -> next decode token"]

    CX --> C1["Context frame (FrameKind::Context)<br/>device work + retirement tracking"]
    C1 --> C2["ContextDirectory state transition<br/>commit/discard with compute frame"]
```

Prefill and decode share `TextRun`, but differ in state-update and route selection:

- `SequenceUpdate` / `PackedPrefillUpdate` run the causal-conv and GDN recurrence paths that carry
  source/destination conv/recurrent state and append KV over the prompt width.
- `StepUpdate` (T=1 or batched rows), `ReplayRecords` and graph target paths use batched update /
  replay-record forms, with `valid_columns` masking and direct state destination offsets.
- `DecodeGraphSuite` captures the steady-state target path (and optionally proposal paths) as CUDA
  graphs; `ContextBucketSite` and `SlotPatchSite` patch bucket/context/slot data at replay instead
  of rebuilding launches per token.
- Speculative decoding adds `DecisionRequest`/`DecisionInput` rows for proposal tokens,
  verification, draft acceptance/repair and graph commits (`graphs->decide/commit`,
  `launch_proposal`).

## 5. Where CUDA assumptions enter, and the RDNA2 replacement boundary

```mermaid
flowchart TD
    subgraph Keep["Keep: model/runtime contracts and public ownership"]
        K1["Frontend, Engine/EngineCore scheduling and request protocol"]
        K2["Session/ContextDirectory logical sequence, prefix, COW, commit/discard"]
        K3["Executor ticket/frame/decision contract"]
        K4["Model mathematics and ops::OpGraphProfile/workspace capacity contracts"]
        K5["Tests/oracle methodology and always-on execution observability"]
    end

    subgraph Replace["Replace for native RDNA2 backend"]
        R1["CUDA build target sm_120a/sm_121a -> HIP gfx1031 backend target"]
        R2["CudaExecutionView, cudaStream_t, CUDA events/graphs -> HIP stream/event/graph WDDM-safe adapter"]
        R3["Target-specific CUDA op selectors/launchers/headers -> RDNA2 selectors/launchers/native kernels"]
        R4["PTX/inline asm, WMMA/MMA/CUTLASS layouts, ldmatrix, TMA/PDL/cluster paths -> native dot2/dot4/dot8, V_FMA_MIX, V_PK, DPP/DS, LDS, direct-to-LDS, cache policies"]
        R5["CUDA memory/transfer primitives and graph capture -> HIP allocations/copies/events/graphs with bounded transfers and WDDM polling"]
        R6["Artifact-only weight binding -> add direct GGUF provider/binding that preserves stored block layouts"]
    end

    subgraph Reject["Remove from the new path"]
        X1["CUDA shadow-header emulation and Volta sm_70 MMA/fragment emulation"]
        X2["Mandatory GGUF-to-BF16 .ninfer expansion (3.52 GiB for a 409 MiB model)"]
        X3["Any fake WMMA/Tensor Core assumption or unsupported gfx1031 instruction"]
    end

    Keep --> Replace
    Replace -.-> Reject
```

The companion design proposal for the replacement flow is
[`RDNA2_FIRST_INFERENCE_FLOW.md`](RDNA2_FIRST_INFERENCE_FLOW.md); the current CUDA/ISA function
mapping is maintained in `C:\Users\rr\Desktop\NINFER_RDNA2_FUNCTION-TABLE.md` and its repository
copy under `docs/rdna2/`.
