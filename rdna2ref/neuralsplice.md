## NeuralSplice: Parity-Gated Composition of Heterogeneous Local LLM

## Engines

### Joshua Warren Warren Applied Labs

### `joshua@warrenappliedlabs.com` joshuawarren.com

**Abstract** recall loop that adapts draft depth round by round.

Tier 2, **Neural** **Conductor**, moves learned speculation

Local AI engines run in silos, each rebuilding its own policy, branch scoring, and sparse-KV page budgeting KV cache while neighboring chips sit idle. NeuralSplice onto the Apple Neural Engine off the GPU bus so conbreaks those walls by sharing one live KV cache across trol decisions overlap GPU verification with zero GPU multiple engines (`xkv-bridge`) and compositing multiple contention. Tier 3, **xkv-bridge**, translates live KV and engines and accelerators at once across Apple Silicon, hybrid recurrent state across engine boundaries so one NVIDIA, AMD, and Intel running `llama.cpp`, MLX, runtime can prefill a long context and hand execution to Strata, and TensorFold under OECP-1. Through a another. Across all three tiers, token authority stays three-tier control plane for engine composition, Tier 1 strictly with the target verifier; Lean 4 proofs and a (Neural Reflex) adapts speculation from host L1 cache bounded TLA+ model machine-check the commit, roll- (+22.4% on RTX 5090 Qwen3-14B); Tier 2 (Neural Con- back, and seqlock protocols. Automatic admission comductor) runs active policy and draft tiles off the GPU bus pares candidates against native controls on each machine on the Apple Neural Engine (160.3 tok/s, 1.81× plain and preserves native engine autonomy where an engine MLX on M1 Ultra with 7.8× fewer sparse-KV rescores; runs its own speculation or auto-tuner. The main re-260.30 tok/s, 2.16× on M6); and Tier 3 (`xkv-bridge`) sults evaluate single-machine composition; Table [20](#7-scope-and-validity) sepsplices live 64K KV state (47.5 s vs. 339.9 s), while man- arately tests a cross-machine bridge. aged Strata reaches 303.79 tok/s (2.20×) on RTX 3090. The paper makes four contributions. Lean 4 and TLA+ verify protocol invariants.

- **A** **hardware-agnostic** **three-tier** **composition** **architecture** **and** **open** **contract** **(OECP-1)** uni-

# 1 Introduction fying `llama.cpp`, MLX, Strata, and TensorFold

across Apple Silicon (macOS and Linux), NVIDIA,

Modern local AI machines hold both multiple compute AMD, and Intel: lock-free LSP1 shared-memory units and multiple specialized engines, yet every runtime transport, live KV and recurrent state translation still operates in isolation. Each engine rebuilds its own (`xkv-bridge`), parity-gated verification with roll-KV cache from scratch and leaves neighboring accelera- back, and zero-conflict delegation to native selftors idle. Sharing one live KV cache across multiple en- tuning backends (Section [3](#2-problem-statement)). gines and compositing multiple engines and accelerators

at once unlocks capabilities no single runtime can reach • **Adaptive** **multi-silicon** **control** **(Neural** **Reflex** alone: an Apple Silicon workstation pairs its GPU with **and** **active** **ANE** **Neural** **Conductor** **v5)**: a a CPU and an Apple Neural Engine (ANE) off the GPU host-CPU L1 bandit plus an off-GPU-bus Apple bus, while a desktop pairs NVIDIA, AMD, or Intel GPUs Neural Engine policy tile that selects speculation with fast host memory across `llama.cpp`, MLX, Strata, width, proposal source, prefetch depth, and certiand TensorFold. Prompt ingestion favors high matrix fied sparse-KV page budget concurrently with GPU throughput; sequential decode is bandwidth-bound; per- verification, paired with per-hardware auto-tuning round speculation control belongs on a microsecond CPU (`splice` `tune`) (Sections [3](#2-problem-statement) and [6.8](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock)). path or an off-bus neural accelerator.

NeuralSplice unifies those chips and engines behind a • **Machine-checked** **protocol** **invariants**: Lean 4

three-tier control plane for engine composition on one proofs of lossless commit, single-use recurrent roll-machine, governed by the Open Engine Composition back, guarded scalar replay, and tear-free advi-Protocol (OECP-1) and anchored to a pinned engine’s sory reads, with eight modeled production sources

exact greedy token sequence. Tier 1, **Neural** **Reflex**, pinned by SHA-256 hash (Section [5](#4-when-does-a-cut-pay)). runs a sub-microsecond host-CPU bandit and prefix-

- **A** **predictive** **cost** **model** **and** **multi-hardware** **evaluation**: one inequality on verify-row cost and accepted drafts accounts for every win and every routing boundary across NVIDIA, Apple Silicon, and CPU verifiers (Sections [4](#4-when-does-a-cut-pay) and [6](#6-evaluation)).

Table 1 highlights winning compositions across Apple Silicon and NVIDIA platforms. Section [6.11](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs) maps the operating boundaries where composition defers to native single-engine execution.

# 2 Problem statement

Let _x_ be an exact tokenized request and let _c_ pin the checkpoint bytes, tokenizer and chat template, runtime builds, precision and cache mode, sampler and tie rule, stop condition, placement and context limit. _R_<sub>_c_</sub>(_x_) is the complete greedy token sequence from a qualified native standalone serving path. If several native configurations are eligible, the performance comparator is selected on calibration inputs and frozen before the held-out comparison. A cross-host split keeps standalone controls at both ends.

Let _P_(_c_) contain the plans whose neighboring stages agree on cut, tensor or state semantics, and ownership of the next token. A single native engine is a plan. For a matched request set _D_ we seek low end-to-end wall time under resource and exact-output constraints:

min median<sub>_x∈D_</sub> _T_<sub>_p_</sub>(_x_)

_p∈P_(_c_)

s.t. _Y_<sub>_p_</sub>(_x_) = _R_<sub>_c_</sub>(_x_) for every audited _x_ _∈_ _D,_ (1) _M_<sub>_p,d_</sub>(_x_) _≤_ _C_<sub>_d_</sub> for each device _d._

_M_<sub>_p,d_</sub> counts model and live state on device _d_ and _C_<sub>_d_</sub> is its memory budget. Admission runs capability probes and measured cost estimates, then checks token parity; an unsupported cut or a failed comparison keeps the qualified native path. Finite probes bound the equality claim to the audited inputs.

**What** **equality** **means.** _Y_<sub>_p_</sub>(_x_) = _R_<sub>_c_</sub>(_x_) compares token ID arrays, never decoded text. Two conventions make the comparison well defined. _Termination_: a sequence ends at the token budget or at the first end-of-generation ID. A harness that consumes that ID as its stop signal returns the sequence without it, so arrays are compared after removing at most one terminal end-of-generation ID, and each table states how many comparisons used the rule. _Ties_: where the reference’s two largest logits are exactly equal, the model does not determine the argmax and two correct engines may select different IDs. A mismatch is classified as a tie only when the reference’s own top-two margin at that position is zero over an identical candidate set. A tie is reported with its position and margin and is never counted as exact. Every other difference is a divergence and removes the cell’s speed claim.

# 3 System architecture

**Cut-point** **contract.** An adapter advertises a model family and the cuts it can execute: an embedding, a half-open layer range, attention or MLP parts, shared or routed experts, the output head and sampler, cache import and export, or draft and verify. A stage binds the declared cut and device to a tensor shape, dtype, layout, token position and, where applicable, sequence state. A join preserves any residual plane or recurrent state the consumer needs. An adapter that only implements whole-model inference has no legal layer route, and the engine matrix records each adapter as live under CI, experimental, or manifest-only.

**Local** **tensor** **transport.** LSP1 is a C99 singleproducer, single-consumer shared-memory bus. A producer publishes a typed record and releases its sequence word; the consumer acquires the sequence, reads the payload in place or copies it, and acknowledges when done. Backpressure holds the single slot until that acknowledgment. Publication and acknowledgment words sit on separate cache lines. The implementation spins for a bounded interval, then parks on a shared futex on Linux or a shared ulock on macOS.

**Admission.** The Zig request door fronts configured serving routes, and the splice core executes LSP1 worker plans and owns the round loop (Figure 1). The planner consumes probed capabilities and measured transfer and compute costs. The engine’s native HTTP path stays available, which preserves request features a composed route cannot implement and gives every plan a fallback. One configuration predicate selects the pipeline a door runs, and the stats label, the speculation flag and the startup banner read that same expression, so a proxy door never claims acceleration it does not own. The automatic startup comparison tests candidate routes against a native control. The Strata Q4Lite path instead starts with its own in-worker drafter by default. Its measured comparison with drafting disabled appears in Section [6.10](#610-decode-rates-and-parity-by-engine).

**Mechanism** **1:** **state** **movement** **(XKV).** At a prefill and decode boundary a descriptor identifies the model and precision, layer layout, token history, position convention, codec and rotation. The bridge decodes supported blocks, reconciles RoPE ordering and installs state in the receiving layout. For rotated GGML `Q8_0` caches it applies an inverse Walsh–Hadamard transform on the receiver, with the rotation group and scaling fixed by the encoding; an orthogonal transform moves the cache and leaves its quantization error in place. Qwen hybrid Gated Delta-Net layers carry convolution and recurrent delta state instead of attention keys and values, and XKV moves those in state frames reordered for the

Cell Hardware Target Control Speedup Token parity Online policy with lookup RTX 5090 Qwen3-14B plain serving 1.22× 30,720 IDs Door serving loop RTX 5090 Qwen3-14B native greedy 1.10× 24/24 groups DFlash2 drafter RTX 5090 Qwen4-35B-A3B verify-off build 1.09× 48/48 replies

Strata managed, DFlash2 RTX 3090 Qwen4-35B-A3B Compact plain worker 2.20× 48/48 legs Split VERIFY, held-out RTX 5060 Ti Qwen4-35B-A3B plain worker 1.06× 72/72 legs

Static _K_ = 3, draft model GB10 Qwen3-32B plain worker 1.84× 48/48 runs Static _K_ = 3, draft model GB10 Qwen3-14B plain worker 1.43× 48/48 runs

Conductor v5 (ANE control) Apple M1 Ultra Qwen3.5-2B 4-bit plain / fixed@3 1.81× / 1.17× 0-ULP + digest Conductor v4 (ANE drafter) Apple M6 Qwen3.5 4-bit plain MLX 2.16× 0-ULP (350 legs)

XKV qualification, 64K M1 Max + 5060 Ti Qwen3-0.6B MLX alone 7.16× 4/4 pairs

Table 1: Selected wins against the named controls. Strata compares DFlash2 decode rates with the same worker without drafts; buffered HTTP including prefill gives 2.10×. Blocks report serving tok/s, decode tok/s, wall-clock tok/s and buffered request time. The bridge compares total time against the MLX receiver, not standalone CUDA; it includes 24 greedy tokens after prefill. See Section [6.11](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs) for slower routes.

Client Request door fallback Native engine plan OpenAI-style HTTP discover, plan, admit reference _R_<sub>_c_</sub>(_x_)

plan

Proposer drafts Splice core, Tier 1 LSP1 Target worker Engine A lookup or draft model choose _K_, verify, commit _W_-row VERIFY, ring prefill

seqlock veto XKV state or LSP1

Tier 2 advisory sidecar Engine B CPU or Neural Engine decode

_Mechanism_ _2:_ _round_ _loop_

_Mechanism_ _1:_ _phase_ _cut_

Figure 1: Execution paths. The door routes a request to one native engine, into the speculative round loop, or across a phase cut between two engines. Solid arrows carry requests, tokens, tensors or state; the dashed arrow is advisory control. The target worker alone selects emitted tokens.

receiving implementation. The receiver checks the check- decode would return. Batched decode in stock engines point and precision contract and declines unsupported does not: reduction order changes with batch shape, and codecs or recurrent layouts. Frames are CRC-checked, on the devices we tested stock batched rows match serial and a near-tie guard on some quantized imports triggers rows in at most 4/36 cases (Section [6.1](#61-verify-is-bit-exact-stock-batching-is-not)). The patched a full local replay before buffered output returns, charged kernel partitions attention rows so each takes the de-to the request. vice’s single-row path, and admission enables a width

only after a calibration run reproduces serial logits bit

**Mechanism** **2:** **parity-gated** **speculation.** A round for bit. Second, hybrid models keep recurrent state that has three parts (Figure 2). A _proposer_ offers up to _K_ an attention-style KV trim cannot undo. The worker draft tokens: a lookup over the request’s own token his- keeps a short ring of pre-batch recurrent states: a trim of tory, a separate draft model, or nothing. The _target_ fewer than four rows inside the last submit rewinds in the evaluates the last committed token and the drafts as ring, and anything longer replays from complete token one _W_ = _K_ + 1 row VERIFY batch and returns its history or is refused. With the near-tie guard enabled, own argmax for every row. The _core_ keeps the longest a row whose top-two margin falls under the threshold is draft prefix that equals the target’s choices, commits it discarded as well and recomputed as a scalar step, so a with the target’s next token, and trims the rest. Token batch-sensitive near tie is decided by the serial path. authority never leaves the target. This preserves greedy

output if batched verification and rollback reproduce the **Tier** **1:** **Neural** **Reflex.** The CPU controller selects target’s serial decisions. the depth _K_ for each round from live symptoms and Two properties make the round exact in practice. feasibility checks; _K_ = 0 runs the target with no pro-First, the VERIFY kernel must return the logits serial posal. The shipped policies are a deterministic heuris-

inputs _a_ *d*₁ *d*₂ *d*₃ accept _m_ = 2

= = _̸_= emit *t*₁*t*₂*t*₃

trim _W_−1−_m_ rows target *t*₁ *t*₂ *t*₃ *t*₄

guard at row _j_ = 1 inputs _a_ *d*₁ *d*₂ *d*₃ keep _j_, trim _W−j_ rows

replay *d*₁ as one step

Figure 2: One _W_ = 4 VERIFY round. The target’s choice after each input row is compared with the next draft. Top: *d*₁, *d*₂ equal *t*₁, *t*₂, so the round emits three tokens and trims one row (hatched). Bottom: a near tie at row _j_ discards that row too; the worker recomputes it as a single-row step, so the emitted token comes from the serial path.

tic, an online discounted bandit driven by committed tokens per unit of observed work, and an opt-in learned policy (SPLM) trained from traces. The feature projection before round _t_ is _f_<sub>_t_</sub> = (_ℓ_<sub>_t_</sub>_,_ _K_<sub>_t−_1</sub>_,_ _a_<sub>_t_</sub>_,_ _g_<sub>_t_</sub>_,_ _H_<sub>_t_</sub>_,_ _u_<sub>_t_</sub>_,_ _d_<sub>_t_</sub>_,_ _ρ_<sub>_t_</sub>): normalized context position, previously offered depth, fast acceptance average, top-two margin average, estimated top-_K_ entropy, load, fast-to-slow latency ratio and a low-margin risk average. Using _K_<sub>_t−_1</sub> keeps the predicted action out of its own features. The bandit is non-contextual on eligible arms; for the executed arm it updates reward mass and pull count by (_S,_ _C_) _←_ (_γS_ + _r_<sub>_t_</sub>_,_ _γC_ + 1) with _γ_ = 0.9 and _r_<sub>_t_</sub> the emitted tokens divided by round wall time. Context gates eligibility separately from the exploration score, and a regime shift retries measured arms.

**Tier** **2:** **Neural** **Conductor** **(active** **ANE** **control** **plane).** An asynchronous sidecar moves higher-order control off the GPU bus onto an idle neural accelerator (Apple Neural Engine on Apple Silicon, with a CPU reference backend on platforms without an NPU). Over a 4 KiB seqlock-guarded shared-memory channel, Tier 1 polls once per decision and never blocks: a torn read, stale epoch, or expired advisory falls back cleanly to local Reflex. In Conductor v4 and v5, the ANE sidecar runs concurrently with GPU verification: Conductor v4 scores a prompt-trained three-layer branch drafter on the ANE during exact MLX verification, while Conductor v5 dispatches a single 256 _×_ 256 fp16 policy tile per verify batch to select speculation width (0–4), proposal source (`auto`, `bank`, `mlp`, `none`), prefetch depth (0–2), and certified sparse-KV page budget. A concave geometric acceptance benefit minus an online-learned amortized verify-row cost chooses interior widths, and a bounded exploration probe (one width-1 check with exponential backoff to 64 quiet rounds) prevents width-0 refusal from becoming absorbing. Token authority never leaves the target verifier: a mispredicted advisory wastes at most one proposal round and never alters committed output (Section [6.8](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock)).

**Multi-engine** **discovery** **and** **zero-conflict** **delegation** **(TensorFold** **v1.4.7+).** NeuralSplice discovers and routes across heterogeneous engines (`llama.cpp`, MLX, `oMLX`, `omarchy-mlx`, Strata, and TensorFold) without forcing every runtime through an external speculative wrapper. For self-tuning native runtimes such as TensorFold (v1.4.7+ across Apple Metal, NVIDIA CUDA, AMD ROCm/HIP, and Vulkan), NeuralSplice probes live capability endpoints (`/health`, `/v1/status`, `/v1/myelin/status`, and `/metrics`) to detect active `–myelin` / `–myelin-day0` kernel synthesis, lossless `LBF11` BF16 weight packing, prefix caching, native MTP or DFlash2 speculation, `spec_arbiter`, and `auto_serve_tuner`. When an upstream engine already manages its own verified speculation or prefix-index scheduler, the router delegates cleanly rather than layering a conflicting external draft loop on top, reserving cross-engine `xkv-bridge` handoffs and multi-model orchestration for where they win.

**Where** **Mechanism** **2** **goes** **next.** Section [6.6](#65-proposal-source) shows that on the fastest verifier we measured the proposer, not the verifier, limits speculation. Two lines of recent work enter through the existing interfaces. _Proposers_ _that_ _offer_ _every_ _round_: block-diffusion drafters such as DFlash and DFlash2 \[[1](#references), [2](#references)\], self-drafting adapters that share the target’s weights and cache \[[3](#references)\], and tree-structured proposals that spend VERIFY rows on several candidates \[[2](#references), [4](#references)\]. The door already routes a self-drafting engine as a monolith, and Section [6.5](#65-proposal-source) measures a DFlash2 drafter behind the exact verify path. _Proactive_ _KV_ _eviction_ \[[5](#references)\] shrinks the state a long-running session keeps resident, which bears on admission because the VERIFY path requires a fully resident target. An opt-in XKV adapter hook keeps the original token sequence and RoPE positions after slots are dropped and resumes by submitting only the new suffix; it ships disabled, and no GPU worker enables it. Eviction changes model output, so under this contract it is a different pinned configuration _c_ with its own reference, never an optimization under the full-cache parity claim.

**Open** **Engine** **Composition** **Protocol** **(OECP-1).** Out-of-tree engine patches are a maintenance tax on every upstream release. NeuralSplice packages the cut-point, verify-width and state-transfer semantics above as OECP-1, a vendor-neutral, layered protocol that inference engines can implement directly in upstream trees with zero runtime overhead when no orchestrator connects. OECP-1 defines four incremental adoption tiers: L0 covers capability discovery, canonical tokenizer fingerprinting, hybrid state-topology reporting and startupcalibrated exactness bounds (declaring the maximum verified width rather than assuming batched parity); L1 exposes binary session stepping, batched verification, transactional KV and recurrent rollback, and single-round-trip in-process managed rounds; L2 standardizes canonical KV, MLA and GDN/SSM state descriptors across local shared memory, TCP/RDMA and noncoherent shared-memory fabrics (`cxl_shm`); and optional L3 adds layer-span, sub-layer and hidden-state featuretap hooks. Three separate planes keep HTTP/JSON control off the microsecond binary decode path and bulk tensor transfer path, every unadvertised operation fails closed, and the `oecp-verify` conformance suite checks the three engine invariants (`drafted` `==` `plain`, `restored` `==` `cold` and `batched` `==` `solo`).

**Host-aware** **cache** **placement** **and** **per-hardware** **auto-tuning** **(**`splice` `tune`**).** Before loading a model on first serve, the Conductor probes the host (accelerator inventory, memory size and sustained RAM read bandwidth, storage sequential and random read speeds, live power mode and thermal state). Those measurements set the demand threshold at which KV state spills from VRAM to RAM to storage: fast storage admits spill earlier, slow storage holds back until pressure forces it, and battery or low-power mode defers I/O. The threshold function is unit-tested; it has not been measured against a fixed threshold and carries no serving claim. After any hardware or power-source change, `splice` `tune` reprobes the host, writes the updated profile and signals running doors to reload it in place without dropping requests; `splice` `init` pairs that inventory with installed engines to select a compatible local pair, and `splice` `tune` `–model` benchmarks every candidate serving arm under the parity gate and records the hardware-bound winner (Section [6.8](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock)).

# 4 When does a cut pay?

Two short models decide every cell in Section [6](#6-evaluation).

**Phase** **cuts.** For a fixed prompt and output length _N_ _≥_ 1, request time is _F_ + (_N_ _−_ 1)_d_, where _F_ covers first-token work and _d_ is the mean subsequent decode time. A split beats a standalone engine only when ∆_F_ + (_N_ _−_ 1)∆_d_ _\<_ 0. Export, wire time and state install raise _F_, and a slower receiving decoder raises _d_. A bridge therefore pays only where the receiving engine’s own prefill is slower than the source engine’s prefill plus the transfer.

**Speculative** **rounds.** Take one plain decode step as the unit of cost. A VERIFY of width _W_ evaluates the anchor and _K_ = _W_ −1 drafts for _c_<sub>_W_</sub> units, the proposal costs _δ_, and a round that accepts _a_ drafts emits _a_ + 1 tokens. Plain decode would have paid _a_ + 1 units for them, so the round pays exactly when

E\[_a_\] _\>_ _c_<sub>_W_</sub> _−_ 1 + _δ._ (2)

Serial replay has _c_<sub>_W_</sub> = _W_ and can never pay; perfectly amortized batching has _c_<sub>_W_</sub> = 1 and always does. Over a panel of _N_ emitted tokens with _R_ rounds and _A_ accepted drafts in total, the speedup is

_N_ 1 _S_ = _≤_ _._ (3)

_N_ _−_ _A_ + _R_ (_c_<sub>_W_</sub> _−_ 1 + _δ_) 1 _−_ _A/N_

The two factors have different owners. _c_<sub>_W_</sub> belongs to the kernel and the device and is measured directly (Table 4). The _yield_ _A/N_ belongs to the proposer: the bound on the right holds for any verifier, however cheap.

# 5 Protocol invariants

We use Lean 4 \[[6](#references)\] for proofs over abstract transitions and TLA+ \[[7](#references)\] for the reachable states of a bounded protocol instance. The proofs cover input order and protocol state for any deterministic transition function. Kernel numerics are a separate, measured obligation (Section [6.1](#61-verify-is-bit-exact-stock-batching-is-not)). Table [2](#6-evaluation) lists each invariant with the theorem that carries it.

**Lossless** **commit** **(I1–I4).** Let _r_ be the target’s greedy stream, _v_ the committed context and _p_ a proposal. The acceptance predicate is

Accepts(_r,_ _v,_ _p,_ _n_) _≡_ _v_ _⪯_ _r_ _∧_ _n_ _≤_ _\|p\|_ _∧_ _\|v\|_ + _n_ _≤_ _\|r\|_ _∧_ _∀i_ _\<_ _n,_ _pᵢ_ = _r_<sub>_\|v\|_+_i_</sub>_,_

where _⪯_ is the prefix order. A step commits _v_ ++ _p_<sub>_\<n_</sub> ++ _r_\[_\|v\|_+_n,_ _\|v\|_+_n_+1): the accepted drafts and the target’s next token, when one exists. I1 states that this is the reference prefix of length _\|v\|_ + _n_ + 1, and I2 lifts it by induction to sessions of any length, checking each verdict at the context actually reached. The acceptance hypothesis is the implementation’s obligation; the VERIFY comparison in Figure 2 discharges it at run time.

**Recurrent** **rollback** **and** **guarded** **replay** **(I5–** **I8).** `NeuralSplice.Ring` models the worker’s recurrent cache as a materialized base, a pending tail and a rollback budget. A submit of two to four rows leaves them pending with a budget one less than their count; any other submit materializes immediately. A commit that trims _t_ rows rewinds in the ring when 0 _\<_ _t_ _\<_ 4 and _t_ fits the budget, replays from token history when the history is complete, and otherwise returns no state. Refusal is part of the model: the checked examples show that four rows may give back three through the ring and never all four, and that a one-row tail forces replay even for a single-row trim.

I8 is the property the guard needs. For any deterministic recurrence _step_ and initial state, after a guard at row _j_ and one scalar step on the batch’s *j*th input, the state equals the fold of _step_ over _r_<sub>_\<\|v\|_+1+_j_</sub>, which is the state serial decode reaches. The proof derives the prefix from Accepts instead of assuming it, so it holds at every guarded position, including zero. Modeling this

Invariant Lean 4 theorem

I1 A valid step commits exactly the next _\|v\|_ + _n_ + 1 reference tokens: `Rollback.stepCommit_shape` commit(_r,_ _v,_ _p,_ _n_) = _r_<sub>_\<\|v\|_+_n_+1</sub>.

I2 Any sequence of valid steps leaves the committed output a prefix of _r_; at `Rollback.run_lossless`, `run_equiv_greedy` equal length it equals _r_.

I3 After a verdict the draft-side cache is a prefix of the committed context: `Rollback.draftApply_cache_committed` no uncommitted token survives.

I4 A retransmitted step is answered from the verdict cache and applied at `Rollback.dedup_idempotent` most once.

I5 With complete history, a commit that trims _t_ rows leaves exactly the `Ring.exact_trim`, `Ring.retained_rows` logical state minus its last _t_ inputs, whether it rewinds in the ring or

replays. I6 Any nonzero trim spends the ring: the rollback budget is zero afterwards, `Ring.single_use`

so stale ring rows are never reused. I7 Rows trimmed plus tokens emitted equal the VERIFY width, for `Ring.trim_balance`

ordinary acceptance and for a guard at any row. I8 After a guard at row _j_ and one scalar step, the recurrent state equals the `Ring.tie_serial`, `Ring.tie_lossless`

serial state on the reference prefix _r_<sub>_\<\|v\|_+1+_j_</sub>.

I9 A delivered advisory was published whole, with `Seqlock.no_tear`, `read_linearizes` _epoch_ _≤_ _issued_ _≤_ _now_ _≤_ _expires_.

I10 A failed sample returns the local policy within five reader loads, with no `Seqlock.fallback_bound` precondition on the writer.

Table 2: Machine-checked invariants (namespace `NeuralSplice`): _r_ is the reference stream, _v_ the committed context, _p_ a proposal and _n_ the accepted count. I1–I4 cover commit and retransmission, I5–I8 recurrent rollback and guarded replay, I9–I10 the advisory channel.

path exposed a defect in the shipped trim. The earlier ken IDs, sequences of four tokens, draft depth three and rule dropped _W_ −1−_j_ rows for a guard as it does for an two resends. Planted stale-verdict, duplicate-application ordinary rejection, which at _j_ = 0 keeps the anchor and and rollback bugs each violate a safety invariant. then feeds it again. The duplicated input is a checked

counterexample in the model, the corrected rule is I7, **Trust** **base.** The theorems build on Lean 4.35.0 and a pipeline regression test that failed on all guarded and depend only on the standard axioms `propext`, cases before the fix passes after it. `Classical.choice` and `Quot.sound`. CI checks SHA-

256 pins of eight production sources, including the driver

**Advisory** **publication** **(I9–I10).** The and llama.cpp worker. A change triggers model review, `NeuralSplice.Seqlock` model has one ordered writer not a proof of source equivalence. Lean covers roll-that brackets body writes with an odd then an even back, the linear recurrent ring (_W_ _≤_ 4) and seqlock counter. If the two counter samples read the same publication, not CUDA kernels. The Strata tree-eight initialized even value, every sampled field comes from worker is neither pinned by this check nor covered by one publication, and the issue and expiry checks es- the ring proof. Compiled C++ and Zig, floating-point tablish freshness for the current request. A checked equivalence, weak memory and counter wrap remain outexample builds the interleaving in which a reader mixes side the proofs. An integer Walsh–Hadamard involution an old issue step with a new expiry and payload, both proof covers the algebra of the XKV rotation; its floatingtimestamps pass, and the changed counter rejects it. point error stays empirical.

The bound in I10 holds under ordered accesses with no counter wrap during one read.

# 6 Evaluation

**Bounded** **protocol** **model.** `SpecFabricRollback.` **Method.** Every comparison holds hardware, model `tla` covers draft, verify, verdict application and retrans- bytes, prompt token IDs, generation budget and stop mitted steps. TLC checks both contexts against the policy fixed across arms, warms each arm before timing, greedy reference, committed-prefix safety of both caches, and alternates arms in forward then reverse order within agreement when quiescent, and termination under the one operating regime; a table says so where a row is a model’s fairness assumptions, on an instance with two to- single run. Rates are emitted tokens over summed wall time unless a table says median. Decode rates exclude prefill; client rates use full request time. Pooled rates divide total output tokens by the corresponding total time. Neither is the median latency objective in Equation [1](#2-problem-statement). A worker comparison isolates a change within one build; only a native comparison tests the cost of the full serving path against a standalone engine. Controls are the strongest native routes available on the same build: plain serving, the engine’s own speculative modes, and fixed depths. Calibration inputs select controls and tuned parameters; held-out prompts were written before the run. Parity follows Section [2](#2-problem-statement). Every table and every number in this section is generated from a hash-pinned run artifact (Appendix [A](#b-proof-coverage-map)); the synchronizer recomputes rates and parity from raw rows where the artifact carries them and refuses to build the paper when a recomputation drifts. Some artifacts contain individual calls; others record summaries. Appendix [C](#b-proof-coverage-map) maps the Qwen3 and Qwen4 measurements to their registry keys and lists pre-registered headline quartet status.

## 6.1 VERIFY is bit-exact, stock batching is not

Table 3 compares every logit of every batched VERIFY row against serial single-row decode on the same device. On Qwen4-35B-A3B each row holds 248,320 logits. The patched kernel reproduces all 176/176 rows through width nine on both `sm_120` cards and on GB10, and all 36/36 rows through width four on Ampere, Ada and Hopper parts with a dense Qwen3 target. On GB10 the same holds for the dense Qwen3 targets of Section [6.7](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock) (36/36 and 36/36 rows), whose startup calibration first refused all 27 rows for two reasons: a one-column mat-vec launch on that device table adds its terms in a different order, and the KV pad block lets the row at position 1023 see a longer cache than its serial twin. With both fixed, calibration passes on 24 logged starts and the worker verifies four rows per pass; before the fix it verified serially and speculation ran at 0.38× and 0.49× plain on the probe prompts. Rollbacks restore the serial recurrent state bit for bit.

The control is the reason the mechanism exists. With the patch disabled, batched rows match serial rows in 1/36 cases on the RTX 5060 Ti and in at most 4/36 on the other architectures. A speculative decoder that verifies with stock batching is therefore comparing drafts against logits the serial path never produced, and near-tie positions flip. This is not a quality judgment: one changed ID breaks exact agent replay and invalidates the subsequent cache prefix. Without an exact reference, benign rounding can also mask a state or kernel bug. Admission is conservative in the other direction too: on Ampere and Hopper the Qwen4 hybrid target sits outside the guarded kernel shape, calibration finds 0/36 matching rows, and the worker declines the width and verifies serially.

## 6.2 What a VERIFY row costs

Table 4 and Figure 3 (left) give _c_<sub>_W_</sub> for the four verifier platforms. On the RTX 5060 Ti a four-row VERIFY costs 2.35 plain steps, so by Equation [2](#4-when-does-a-cut-pay) a round must accept more than 1.35 of its three drafts. On GB10 the same width costs 1.58 steps and the break-even falls to 0.58. The absolute four-row times are nearly equal (21.63 and 21.51 ms); GB10’s ratio is lower because its plain step is slower (13.64 against 9.21 ms), at a larger quantization of the same model.

The other two rows are structural losses. On Metal a five-row VERIFY costs 3.4 to 3.9 plain steps: rows are nearly serial, and a round would have to accept almost three of four drafts before proposal cost. On a CPU-only host parity limits VERIFY to three rows, because wider batches change the matrix kernel and its numerics, and those three rows with commit cost 3.04 to 3.18 plain steps. A round can emit at most three tokens, so Equation [2](#4-when-does-a-cut-pay) has no solution at that cost, and the run labels 119/119 rounds as losing. On that host the learned Tier-2 gate converges to constant abstention, which is the correct policy.

## 6.3 Row cost on the consumer cards

Serving rounds give a second view of the cost in Table 4. Table [5](#65-proposal-source) divides each run’s mean VERIFY time per round by that run’s own plain step and sets it against the rows the round verified. On Qwen4-35B-A3B the three serving runs, on two cards, lie on a line: the ratio is 0.54 + 0.46 _r_ for _r_ rows, with a largest residual of

8.5 %. The line was fitted to these serving rounds only. The isolated four-row microbenchmark of Table 4 was not in the fit, and measures 2.35 plain steps against the line’s 2.37. Each extra verified row therefore costs about

0.46 of a plain step. The line bounds what a drafter can earn on these cards. With a free drafter that is always right, a round at depth _K_ emits _K_ + 1 tokens for _K_ + 1 rows, which Equation [2](#4-when-does-a-cut-pay) turns into at most 1.38× at _K_ = 1, 1.57× at _K_ = 2 and 1.69× at _K_ = 3, tending to 2.19×. A drafter that is right at each position with probability 80 % earns 1.25× at _K_ = 3 before its own cost; 90 % earns 1.45×. These are scenarios, not measurements. They fit the recorded cells: the RTX 5060 Ti DFlash2 round emits 1.75 tokens against a 2.26-step VERIFY and loses.

Scope. The line describes the llama.cpp split-VERIFY path on Qwen4-35B-A3B on the RTX 5060 Ti and RTX 3090. GB10 sits below it: its four-row VERIFY costs

1.58 steps where the line predicts 2.37, so the line neither explains nor limits the GB10 cells. The Metal and CPU rows of Table 4 are structural losses of another kind, and dense models are not covered. We do not know why the cost is affine in rows, and the comparison below argues against the simplest account, that each extra row costs more weight bytes.

Device Target _W_ _≤_ 4 _W_ _≤_ 9 Resident Rollbacks RTX 5090, `sm_120` Qwen4-35B-A3B `IQ3_XXS` – 176/176 176/176 – RTX 5060 Ti, `sm_120` Qwen4-35B-A3B `IQ2_XXS` mix 36/36 176/176 176/176 12/12 GB10, `sm_121` Qwen4-35B-A3B `Q4_K_M` 36/36 176/176 176/176 16/16 GB10, `sm_121` Qwen3-14B `Q4_K_M` 36/36 – – – GB10, `sm_121` Qwen3-32B `Q4_K_M` 36/36 – – –

A100, `sm_80` Qwen3-4B `Q4_K_M` 36/36 – – – L40S, `sm_89` Qwen3-4B `Q4_K_M` 36/36 – – – H200, `sm_90` Qwen3-4B `Q4_K_M` 36/36 – – –

Table 3: Logit rows of a batched VERIFY that are bit-identical to serial single-row decode on the same device, four prefix lengths per harness, every logit of every row compared. Resident adds the recurrent-state ring; rollbacks restore the serial state after a full-width VERIFY.

Verifier Plain _W_ = 2 _W_ = 3 _W_ = 4 _c_<sub>_W_</sub> Break-even _a_¯ RTX 5060 Ti, `sm_120`, `IQ2_XXS` mix 9.21 13.67 17.03 21.63 2.35 1.35 of 3 GB10, `sm_121`, `Q4_K_M` 13.64 16.74 21.67 21.51 1.58 0.58 of 3 M1 Ultra Metal, `Q4_K_M` 31 105–120 at _W_ = 5 3.4–3.9 2.4–2.9 of 4 16-core CPU, Qwen3-30B-A3B 103.6–175.2 at _W_ = 3, with commit 3.04–3.18 2.04–2.18 of 2

Table 4: VERIFY cost by width. Columns two to five are milliseconds per step or per _W_-row VERIFY; _c_<sub>_W_</sub> is the widest measured VERIFY in plain steps; the last column is the accepted drafts per round needed to break even, _c_<sub>_W_</sub> _−_ 1, of the _W_ _−_ 1 offered. CUDA rows hold Qwen4-35B-A3B at the stated quantization and report the better of two passes on GB10. The Metal and CPU rows are instrumented round costs from their serving runs.

1.5

4.0 RTX 5060 Ti (sm\_120) GB10 (sm\_121) serial replay 1.4 cap if VERIFY were free

3.5 hedit-2

1.3 3.0

hedit-1 1.2

2.5 hreason-2 c₄ = 2:35

| 2.0 |  |  | 1.1 hreason-1 |
| ---: | --- | --- | --- |

c₄ = 1:58 1.0 hsum-1 1.5

|  |  |  | hcode-2 |
| ---: | --- | --- | --- |
| cost in plain decode steps1.0 |  | free batching | 0.9 speedup over plain decodehcode-1 hsum-2 |
| 1 2 | 3 | 4 | 0 10 20 30 40 |

VERIFY width W (rows) accepted lookup drafts, % of emitted tokens

Figure 3: Left: VERIFY cost in plain decode steps by width; a round at width four breaks even when it accepts *c*₄ _−_ 1 of three drafts. Right: the GB10 held-out panel by prompt (counts in Table 12). The dashed curve assumes equal plain-step costs (Equation [3](#4-when-does-a-cut-pay)). The slight overshoot for `hedit-1` is consistent with timing noise between paired runs on the shared host, not a higher yield.

Strata serves the Compact build of Qwen4-35B-A3B explain the cheaper rows: Strata keeps 10.11 GiB resion the same RTX 5060 Ti with every routed expert dent on the card (trunk and experts) and the llama.cpp (100.0 % of them) on the card. Its plain step is 10.02 ms, build 6.71 GiB. The two builds differ in quantization and and a four-row VERIFY window costs 1.77 plain steps kernels together, so this compares engines; it does not (Table [6](#65-proposal-source)) against the llama.cpp 2.35. The Strata curve isolate either factor.

is affine too, 0.68 + 0.27 _r_ with a largest residual of

5.4 %: about 0.27 of a plain step per extra row where **Two** **Strata** **builds** **on** **the** **RTX** **3090.** Balanced the llama.cpp line has 0.46. On this curve a free drafter keeps 91.8 % of the routed experts on the card and that is always right reaches 1.65×, 2.02× and 2.28× at the rest in pinned RAM, so it is not the all-resident depths one to three, against 1.38×, 1.57× and 1.69× for case above. Its plain step is 8.17 ms, and the same the llama.cpp line. A smaller weight footprint does not `–bench-window` gives 1.81 plain steps at four rows and

Run Plain RTX 5060 Ti, ngram-simple 9.88 RTX 5060 Ti, DFlash2 10.03 RTX 3090, DFlash2, _K_ = 2 8.61

Table 5: VERIFY cost against rows per round, from serving per round; Ratio is VERIFY over the same run’s plain step;

Table 6: VERIFY window cost on the RTX 5060 Ti with every routed expert on the card. Strata is its `–bench-window` on the Compact build; llama.cpp is the split-VERIFY microbenchmark of Table 4. Steps are the window cost over that engine’s own plain step.

2.75 at eight: the line is 0.81 + 0.24 _r_ with a largest residual of 4.5 %. We exclude the first Balanced panel because its plain step did not reproduce the window baseline. The managed RTX 3090 test below uses Compact, a different pack and memory placement.

Compact, the smaller expert pack used for managed DFlash2 (Section [6.10](#610-decode-rates-and-parity-by-engine)), keeps 100.0 % of experts in VRAM and locks the separate 20.3 GiB PLE-Q8 embedding table in host RAM. Its plain step takes 7.008 ms and its eight-row window takes 11.800 ms (*c*₈ = 1.68). This isolated window excludes drafting and commit; a full managed round averages 12.88 ms.

**Native** **MTP** **on** **the** **RTX** **5060** **Ti.** Strata’s own MTP speculation, on the twelve prompts of the llama.cpp ngram panel, reaches 1.42× at depth one, 1.32× at two and 1.15× at three (Table [7](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock)). All 12 prompts are identical to Strata’s plain decode at every depth, and the first draft is accepted with probability 0.766. A round costs more than its window: per drafted token the difference is 1.8, 1.7 and 1.7 ms at the three depths. That cost, with acceptance falling at later steps (Table [7](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock)), is why the speedup falls as the depth grows. Two limits apply to those MTP rows: identical here means identical to Strata’s own greedy decode, not to the llama.cpp stock reference, and no NeuralSplice worker took part. Managed decode through a Strata worker is measured separately on the RTX 3090 in Section [6.10](#610-decode-rates-and-parity-by-engine).

Rows/round VERIFY Ratio Line

1.21 11.13 1.13 1.09

3.53 22.71 2.26 2.15

2.98 15.05 1.75 1.90

runs. Plain and VERIFY are milliseconds per step and Line is the least-squares fit to these rows.

not isolate those costs. Holding the door fixed, lookup gains +18.1% over _K_ = 0. It is +10.0% above the fastest fixed depth (_K_ = 1, 149.46) and +5.2% above the fastest native speculative control (156.34), which is not exact. All 12 door arms return 30,720 of 30,720 reference IDs. The frozen learned policy trails plain serving on this panel and is not promoted.

Table 9 sweeps depth on a 16 GB card with a fixed draft model. Depth helps up to _K_ = 3 (70.15 against

43.15 tok/s) and _K_ = 4 gives most of it back (45.91). The best depth differs by domain, and the best fixed depth leads both adaptive policies on this three-prompt panel (68.36 online, 65.45 learned). The engine’s own draft mode is exact on 4/6 replies and so reports no pooled rate.

## 6.5 Proposal source

Table 10 holds the target, the verify build and the prompts fixed and varies only where drafts come from. All 480/480 replies equal the reference, which is the same build with the verify path off. Two effects separate cleanly. Forcing plain decode with both proposers resident and the verify path enabled costs −3.7%. History lookup does not recover that overhead: −3.9% alone and −6.1% with both proposers resident. A DFlash2 drafter behind the same exact verify path gains +8.6% in either arrangement. The learned route selects the drafter on most requests and matches it. On this target a neural drafter is the first proposer whose yield clears the verify cost.

## 6.6 Split VERIFY on Qwen4-35B-A3B, tuned and held out

Table 11 runs managed split VERIFY at width four with history lookup against plain decode of the same worker, on a 16 GB RTX 5060 Ti (an `IQ2_XXS` mix checkpoint) and on a DGX Spark GB10 (`Q4_K_M`). Every leg in all three panels equals stock `llama-server`; on GB10, 36

| Width Strata ms Strata steps llama.cpp steps | **6.4** **Policy** **and** **depth** |
| ---: | --- |
| 1 10.02 1.00 1.00 | Table [8](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock) is the held-out policy comparison on Qwen3-14B: |
| 2 11.88 1.18 1.49 | 10 prompts, 320 calls. The online bandit with history |
| 3 14.76 1.47 1.85 | lookup reaches 164.42 emitted tok/s against 134.29 for |
| 4 17.78 1.77 2.35 | plain serving (+22.4%). Even with no proposals the |
| 5 19.71 1.97 – | door reaches 139.18 tok/s: the HTTP, tokenization and |
|  |  |
| 6 22.64 2.26 – |  |
| 8 28.87 2.88 – | worker paths differ from llama-server, and the panel does |

_K_ Plain tok/s Spec tok/s Speedup 1 91.25 129.56 1.42×

Table 7: Strata native MTP speculation on the RTX 5060 twelve held-out prompts of four kinds, 192 tokens each.

Arm tok/s vs. plain Exact Plain llama-server 134.29 – 20/20 Native draft-simple 136.03 +1.3% 8/20 Native lookup 3/3 156.34 +16.4% 12/20 Native lookup 8/8 152.21 +13.3% 16/20 Door, no proposal (_K_ = 0) 139.18 +3.6% 20/20 Door, fixed _K_ = 1 149.46 +11.3% 20/20 Door, frozen SPLM 132.89 −1.0% 20/20 Door, bandit + draft model 157.90 +17.6% 20/20 Door, bandit + history lookup 164.42 +22.4% 20/20

Table 8: Held-out policy panel: Qwen3-14B `Q4_K_M` on one RTX 5090, 10 held-out prompts, 320 calls with arms in forward then reverse order, rates over emitted tokens. All 12 door arms (_K_ = 0–8 and three policies) return 30,720 of 30,720 reference IDs. Native speculative arms keep their rates but diverge on some replies.

legs match including the terminal ID and 36 match up to it.

The tuning panel pools at 1.155× (101.8 to 117.5 tok/s) with every measured prompt above plain; 7 of its 8 prompts are measured, because one ends its turn after a single token in stock. Its lookup match length was chosen on these prompts, so it is a ceiling. The held-out panel on the same card pools at 1.055×, with 3 of 8 prompts below plain (worst 0.75×). The feature stays opt-in: promotion to default-on requires a hardware held-out panel on that card to pass the shipped bar, every leg token-identical, pooled at least 1.05× plain and every prompt at least 0.97×; a replay prescreen (`tools/verify_default_bar.py`) checks the bar against committed streams and a card’s measured costs before any hardware run. A worker that never drafts pays 1.9% for the ring.

GB10 separates the two factors of Equation [3](#4-when-does-a-cut-pay). Its verifier is the cheapest we measured: *c*₄ = 1.58, so a round pays once it accepts a fraction 0.19 of its drafts, and lookup accepts 304 of the 504 it offers. The panel still pools at 0.996×, under the 1.05× default-on bar, with 3 prompts under 0.97×. The reason is in Table 12 and Figure 3 (right): lookup offers drafts for 14.4% of the 3,492 emitted tokens and yields accepted drafts for 8.7%. Equation [3](#4-when-does-a-cut-pay) then caps the panel at 1.095× for a free verifier, and at 1.063× for the measured *c*₄ with the fewest possible rounds and no proposal or width-switch cost. Pair-level noise on a shared host (0.907 to 1.039)

Tokens/round Accept by step

1.77 0.766

Ti (Compact build, every routed expert on the card), Every prompt is identical to Strata’s own plain decode.

spans the remainder. One prompt that repeats its input (`hedit-2`, 140/156) runs at 1.39×; a prompt with no reusable history (`hreason-2`, 0/24) cannot gain at any verify cost.

The same accounting says what would help. A drafter that offers every round raises _A/N_ directly, and at *c*₄ = 1.58 it needs an accepted fraction above 0.19. A stock DFlash2 drafter on another `Q4_K_M` build of this model, on the same host and the tuning-panel prompts, accepts a fraction between 0.35 and 0.76 of its drafts by prompt. That run is evidence about yield only: the stock engine’s batched verify returned identical content on 5/8 prompts, the divergence class of Section [6.1](#61-verify-is-bit-exact-stock-batching-is-not). Behind the parity-gated VERIFY the drafter is measured on RTX 5090 (Table 10, a gain) and, with the drafter inside the target worker on the managed split-VERIFY path, on a 16 GB RTX 5060 Ti: an interleaved run against the stock engine’s own greedy replies returns 132/132 identical legs and pools at 0.71× plain. The arithmetic is Equation [2](#4-when-does-a-cut-pay): a round costs 24.62 ms, about 2.46 plain steps, and commits 1.75 tokens on average, so the yield does not cover the round.

## 6.7 Static speculation on dense Qwen3, and the veto at wall clock

Table [13](#69-state-bridge-where-the-phase-cut-pays) runs the worker’s speculation on the two dense targets Section [6.1](#61-verify-is-bit-exact-stock-batching-is-not) admits to width four, with a Qwen3-1.7B draft offering three drafts per round into one four-row VERIFY, wall-clock ABBA over four held-out prompts and four repeats per arm. Every speculative run is token-identical to the same worker’s plain decode, 48/48 runs on the 32B and 48/48 on the 14B; identity to a stock `llama-server` is not claimed. Static speculation is a lossless 1.84× on the 32B and 1.43× on the 14B, above plain on every prompt. The learned margin veto runs as a third arm; its wall-clock comparison against static is in Section [6.11](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs).

## 6.8 Serving loop and active ANE Neural Conductor

Table [14](#69-state-bridge-where-the-phase-cut-pays) runs the full door on one RTX 5090 with a draft model. The door’s median is 164.3 tok/s: +9.8% over native greedy and +18.3% over the engine’s own draft mode, which loses to greedy on this pair. All 24 groups are token-identical across the four arms, 4 of them up to

|  | 2 | 93.42 | 123.46 | 1.32× | 2.24 | 0.739 | / | 0.660 |  |  |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
|  | 3 | 93.51 | 107.94 | 1.15× | 2.47 | 0.738 | / | 0.644 | / | 0.477 |

| Engine-native | speculation | without a | NeuralSplice | worker. |  |  |  |  |  |  |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |

|  |  |  |  |  |  |  |  | Arm | All tok/s | Exact | replies | Code | Prose Reasoning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
|  |  |  |  |  |  |  |  | Plain llama-server | 43.15 |  | 6/6 | 43.27 | 43.10 43.09 |
|  |  |  |  |  |  |  |  | Native draft-simple | – |  | 4/6 | 73.92 | – 59.32 |
|  |  |  |  |  |  |  |  | Fixed _K_ = 1 | 59.96 |  | 6/6 | 64.99 | 56.29 59.24 |
|  |  |  |  |  |  |  |  | Fixed _K_ = 2 | 69.89 |  | 6/6 | 76.03 | 63.61 71.16 |
|  |  |  |  |  |  |  |  | Fixed _K_ = 3 | 70.15 |  | 6/6 | 82.85 | 62.04 68.60 |
|  |  |  |  |  |  |  |  | Fixed _K_ = 4 | 45.91 |  | 6/6 | 56.29 | 38.15 46.80 |
|  |  |  |  |  |  |  |  | Online bandit | 68.36 |  | 6/6 | 76.31 | 61.25 69.19 |
|  |  |  |  |  |  |  |  | Learned SPLM | 65.45 |  | 6/6 | 77.31 | 57.38 64.61 |

Table 9: Depth ablation: Qwen3-14B `Q4_K_M` with a fixed reverse order. A rate is withheld when any reply in the cell

Arm tok/s vs. ref. Exact Same build, verify off (ref.) 192.3 – 48/48 Resident, forced plain 185.3 −3.7% 48/48 Door worker, _K_ = 0 191.0 −0.7% 48/48

Lookup 8/8 184.9 −3.9% 48/48

DFlash2 drafter 209.0 +8.6% 48/48 Resident, forced DFlash2 208.9 +8.6% 48/48 Forced DFlash2 + price input 206.6 +7.4% 48/48

Learned route 208.8 +8.6% 48/48 Learned route + price input 205.9 +7.1% 48/48

Table 10: Proposal-source ablation on Qwen4-35B-A3B `UD-IQ3_XXS`, one RTX 5090, consolidated verify build: 480 arm-interleaved requests of 128 tokens in a palindromic leg order. Groups: no proposer, history lookup, neural drafter, learned route. Resident arms load both proposers. Exact counts full ID arrays equal to the reference arm.

the terminal ID. The sibling run at context 8192, where the worker’s current bound drops VERIFY to one row, is in the routing ablation (Section [6.11](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs)).

Table [15](#69-state-bridge-where-the-phase-cut-pays) reports Tier-2 Neural Conductor across live Apple Neural Engine runs and CPU/GPU baselines. In **Conductor** **v5** on Apple M1 Ultra (`qwen35-2b-4bit`, mirrored interleaved pairs), an active 256 _×_ 256 fp16 policy tile runs on the ANE concurrently with exact MLX GPU verification to choose width, proposal source, prefetch depth, and sparse-KV budget at every round

tor v5 reaches 160.3 tok/s median versus 137.1 tok/s for fixed width-3 drafting (1.17×) and 88.8 tok/s plain MLX (1.81×), while refusing speculation on high-entropy prose (0.98× plain, inside ambient noise) with bounded reexploration probes. On the 32K Coda sparse-KV arm, the ANE policy lowers certified page budget from 16 to 4, cutting rescored keys 7.8× (110 versus 855) at 16/16 hits with identical output digests. Every arm confirms 0-ULP raw verifier parity and identical `cache_sha256`. In **Conductor** **v4** on Apple M6 (350 legs across seven suites, 0-ULP verifier parity), a prompt-trained three-draft model on one RTX 5060 Ti, arms in forward then differs from the reference.

5060 Ti 5060 Ti GB10

coding 1.12 0.99 0.94 editing 1.13 1.09 1.23

summarization∗ 1.38 1.19 0.93

slowest pair 1.153 1.041 0.907 fastest pair 1.157 1.071 1.039

plain with ring 0.980 0.981 – legs equal to stock 72/72 72/72 72/72

Table 11: Managed split VERIFY on Qwen4-35B-A3B against plain decode of the same worker, four interleaved pairs per panel, greedy with the chat template, up to 128 tokens. Entries are speedups unless labeled. Lookup match length was tuned on the tuning panel; both held-out panels use prompts written before the run. ∗One measured prompt in the tuning panel (summarization).

Prompt Speedup Acc./off. Offered % Accepted % hcode-1 0.95 4/36 7.0 0.8 hcode-2 0.94 36/48 9.4 7.0 hreason-1 0.99 28/60 11.7 5.5 hreason-2 0.97 0/24 4.7 0.0 hedit-1 1.09 24/48 15.6 7.8 hedit-2 1.39 140/156 45.3 40.7 hsum-1 0.98 44/72 20.0 12.2 hsum-2 0.89 28/60 13.9 6.5

pooled 0.996 304/504 14.4 8.7

Table 12: GB10 held-out panel by prompt. Offered and accepted are lookup draft tokens as a share of the 3,492 tokens emitted over the 4 split-VERIFY legs.

layer branch drafter scored on the ANE during MLX verification achieves 260.30 tok/s warm median on paired code prompts versus 236.19 tok/s for the identical MLP on CPU (+10.2%) and 120.28 tok/s plain MLX (2.16×), with 5.57× faster branch scoring (539.1 versus 3005.5 *µ*s median p50). On verbatim copy, zero-training CPU

|  |  |  | Domain | tuning | held-out | held-out |
| --- | ---: | ---: | --- | ---: | ---: | ---: |

| Resident, forced lookup | 180.6 −6.1% | 48/48 | reasoning | 1.12 | 0.98 | 0.98 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Resident, forced lookup | 180.6 −6.1% | 48/48 |  |  |  |  |
| Resident, forced lookup | 180.6 −6.1% | 48/48 | pooled | 1.155 | 1.055 | 0.996 |

| boundary. On drafter-friendly | copy workloads, | Conduc- | plain tok/s | 101.77 | 101.19 | 67.20 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| boundary. On drafter-friendly | copy workloads, | Conduc- |  |  |  |  |

Arm tok/s vs. plain Exact _Qwen3-32B_ `Q4_K_M`

Plain decode 10.19 – 48/48 Static _K_ = 3 18.70 1.84× 48/48 Learned margin veto 14.20 1.39× 48/48

_Qwen3-14B_ `Q4_K_M` _(fine-tune)_ Plain decode 23.88 – 48/48 Static _K_ = 3 34.06 1.43× 48/48 Learned margin veto 32.75 1.37× 48/48

Table 13: Dense Qwen3 on GB10 against plain decode of the same worker: static _K_ = 3 speculation with a Qwen3-1.7B draft, and the same speculation with each round first scored by the learned margin veto. Wall-clock ABBA, four held-out prompts, four repeats per arm, 96 greedy tokens; every speculative run is token-identical to the plain arm.

Arm Median tok/s vs. native Native greedy 149.7 – Native draft-simple 138.8 −7.2% Door, Tier 1 164.3 +9.8% Door, Tier 1 + Tier 2 160.8 +7.5%

Table 14: Serving run on one RTX 5090: Qwen3-14B with a 4B draft, 12 domains, two repetitions, 8 counterbalanced legs, context 2048, VERIFY width 4, 48 requests per arm. The Tier-2 advisory runs the same package on its CPU backend and fired 10 overrides. All 24 (domain, repetition) groups are token-identical across arms: 20 including the terminal ID, 4 up to it.

suffix lookup still leads at 280.01 tok/s, while on edit prompts the ANE drafter leads lookup (133.00 versus 128.98 tok/s, +3.1%). Standalone ANE advisory microbenchmarks on M1 Max (p50 385.7 *µ*s, 120 windows exact, zero GPU jobs) and M6 (402.7 *µ*s single-engine versus 750.4 *µ*s split, thermal peak 48.5 ◦C from 40.2 ◦C without throttling) confirm that off-bus ANE execution scales cleanly without GPU contention. On platforms without an NPU, the CPU advisory fired 10 overrides on RTX 5090 (−2.1% versus Tier 1), and offline marginveto calibration (57 avoided vs. 34 wrong on 281 rounds, net +23) trails static speculation at wall clock on GB10 (Section [6.7](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock)) and is not promoted.

The Conductor also keeps what admission and `splice` `tune` learn. In automatic selection the supervisor measures the eligible arms (each native server, the door, and a managed drafter when one is on disk) and serves the fastest one whose token IDs equal the native greedy reference. When every arm was measured, that decision is recorded per machine and model with the reference IDs and the measured speeds. A restart measures only the recorded native reference and the recorded arm, and replays the arm only when both reproduce the recorded IDs exactly, a door or managed arm beats native as mea-Backend Evidence Conductor v5, M1 Concurrent 256 _×_ 256 fp16 policy tile Ultra (active (width/source/prefetch/sparse-KV): ANE) 160.3 vs. 137.1 fixed (1.17×) and

88.8 tok/s plain (1.81×); Coda 32K rescoring cut 7.8× (110 vs. 855 keys, 16/16 hits); 0-ULP parity

Conductor v4, M6 Prompt-trained MLP scored on ANE (ANE drafter) during MLX verify: 260.30 vs. 236.19

CPU batch (+10.2%) and 120.28 tok/s plain (2.16×); 5.57× ANE scoring (539.1 vs. 3005.5 *µ*s); 0-ULP over 350 legs

Neural Engine, M1 Inference p50 385.7 *µ*s over 300 runs; Max (advisory) decisions equal the CPU fp32

reference on 120/120 windows; zero GPU jobs

Neural Engine, Inference 402.7 *µ*s on one engine, M6 (microbench) 750.4 *µ*s split across two

CPU, serving loop 10 overrides in the run of Table [14](#69-state-bridge-where-the-phase-cut-pays); −2.1% against Tier 1 alone

Offline, logged Margin veto: 57 losing rounds margins avoided, 34 winners vetoed, net +23

of 281 held-out rounds Wall clock, GB10 Static _K_ = 3 beats plain at 1.84×

(Qwen3-32B) and 1.43× (Qwen3-14B), all runs exact; the learned veto trails static (0.76×, 0.96×) and is not promoted

Table 15: Tier-2 Neural Conductor evidence across Apple Neural Engine (v5 active control plane, v4 branch drafter, standalone advisory) and CPU/GPU baselines. All live ANE arms preserve 0-ULP verifier parity and identical logical cache digests.

sured in the same start, and it is no more than 10% slower than recorded; any other outcome retires the decision and every arm is measured again. The record includes the hardware signature and the sizes and modification times of the model and binaries. These detect common changes but do not identify file contents. Running `splice` `tune` refreshes the host profile in place and flags records measured on different hardware. A replay measures at most two arms where admission measures all of them; it changes no token and claims no speedup of its own.

## 6.9 State bridge: where the phase cut pays

Table [16](#610-decode-rates-and-parity-by-engine) and Figure [4](#610-decode-rates-and-parity-by-engine) compare the bridge with each receiver prefilling and decoding alone. In the split path, llama.cpp reads the prompt on an external RTX 5060 Ti and exports the state over loopback to MLX; the control

Prompt Bridge s Local s Local/bridge Parity _5060_ _Ti_ _prefill;_ _MLX_ _CUDA_ _(16/48K),_ _M1_ _Max_ _(64K)_ 16K 10.26 45.23 4.41× 24/24 IDs 48K 41.61 251.13 6.04× 23/24 IDs† 64K 47.48 339.90 7.16× 4/4 pairs

_llama.cpp_ _CUDA_ _on_ _RTX_ _3090,_ _both_ _stages_ 16K 10.79 2.84 0.26× 4/4 pairs 48K 110.52 8.12 0.07× 4/4 pairs

Table 16: XKV state bridge on one host, Qwen3-0.6B, prompt plus 24 greedy tokens, buffered wall seconds. Bridge: llama.cpp CUDA prefill, state exported over loopback, imported by the receiving decoder. Local: the receiving engine prefills and decodes alone. MLX receivers use f16 state: 16K and 48K: RTX 5060 Ti (CUDA), single runs; 64K: M1 Max GPU (Vulkan), R,L,L,R. The two CUDA runs are single trials; the Vulkan run is counterbalanced. Bottom rows: llama.cpp CUDA on both sides of an RTX 3090 (`Q8_0` state, R,L,L,R). †One ID differs at decode index 4, where the local run’s top two logits are exactly tied.

receiver prefills alone bridge from CUDA prefill

10³ 7.16£

6.04£ 0.07£

10² 4.41£

0.26£ ered wall time (s)10¹

ff bu

10⁰ 16K 48K 64K 16K 48K

RTX 5060 Ti (MLX CUDA)M1 Max (MLX Vulkan)RTX 3090 receiver

Figure 4: XKV bridge against the receiving engine’s own prefill and decode (Qwen3-0.6B, prompt plus 24 greedy tokens).

is MLX reading the prompt itself. Each pair generates 24 tokens on the same receiver.

At 16K and 48K, MLX runs on the RTX 5060 Ti using CUDA. These single trials give receiver-relative time ratios of 4.41 and 6.04. Local prefill takes 41.1 s and 241.1 s, respectively. At 48K, export takes 14.3 s and transport takes 1.4 s.

At 64K on an M1 Max running Linux, MLX uses the Apple integrated GPU (Vulkan) as receiver. The external card holds 9298 MiB and exports about 7.5 GB of state. Buffered request time falls from 339.9 to 47.5 s (7.16×). The change of receiver rules out treating all three lengths as a scaling curve. This is a translation qualification, not a comparison against standalone CUDA.

The comparison is against the receiving engine, which is the weaker control under Section [2](#2-problem-statement). We did not time the llama.cpp CUDA source alone at these sizes, so these rows qualify the bridge and its receiver-relative gain; they do not show that the split beats the fastest single engine on that machine. The intended use is to retain decode state in the receiver’s larger unified memory when it would crowd out other sessions on the prefill card. This small model tests translation, not that capacity limit. Parity is exact at 16K and at 64K, where all 4/4 pairs of a counterbalanced run match with a smallest top-two margin of 0.32 logits. The 48K run matches on 23/24 IDs. At decode index 4 the local engine’s two largest logits are exactly equal over the same five candidates, the bridged run separates them by 0.039 logits, and the two streams select different IDs there and the same IDs afterwards. Under Section [2](#2-problem-statement) this is a tie: an instrumented rerun found the transferred state lossless, the model does not determine that token, and the cell is reported as 23/24, not as exact.

The RTX 3090 rows in Table [16](#610-decode-rates-and-parity-by-engine) and the same bridge across machines are the declined side of the cut; they are measured in the routing ablation (Section [6.11](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs)).

## 6.10 Decode rates and parity by engine

**What** **the** **RTX** **3090** **measures.** Both arms use the same HTTP server and Strata Q4Lite worker with Qwen4-35B-A3B Compact and a warm, RAM-locked PLE-Q8 table. Arm A disables drafting. Arm B uses DFlash2 inside that worker at _K_ = 7 with the metacontroller off. This tests speculation in one engine. It does not time a state transfer or isolate an adaptive policy. After warmup, each of the four passes (A, B, B, A) generates 192 greedy tokens per prompt on the same twelve prompts. All 48/48 sequences agree with the first A pass. Separately, 12/12 per-prompt FNV-64 hashes match the standalone binary. Hash agreement is weaker evidence than comparing the full ID arrays in the timed runs.

Dividing all 192 outputs by decode time gives 303.79 versus 138.27 tok/s (2.20×). Counting only the 191 tokens after the first gives 302.21 versus 137.55. Over buffered HTTP, including prompt processing, the rates are 280.35 versus 133.22 tok/s (2.10×). A separate streaming pass measures 272.08 tok/s at the client. The standalone `strata-q4-lite` CLI reaches 309.89 tok/s. The managed rate is about 2.0% below that separate run; this estimates wrapper overhead, not an interleaved comparison. All ratios compare each configuration with its own plain path; quantizations differ across rows.

**Other** **workers.** Table [17](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs) reports a different RTX 3090 pairing: llama.cpp with DFlash2 returns 88/88 exact legs at 1.06× plain (_K_ = 2). The adaptive draftdepth policy on the RTX 5060 Ti reaches 1.45× plain

Engine Host Target Speedup Parity _Managed_ _workers_

llama.cpp, DFlash2 RTX 3090 Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` 1.06× 88/88 legs Strata, DFlash2 RTX 3090 Qwen4-35B-A3B Compact 2.20× 48/48 legs llama.cpp, adaptive-K RTX 5060 Ti Qwen3-4B `Q4_K_M` 1.45× 1,788 calls llama.cpp, Vulkan M1 Max Qwen4-35B IQ2X-mix 0.84× 72/72 legs llama.cpp, DFlash2 RTX 5060 Ti Qwen4-35B IQ2X-mix 0.71× 132/132 legs llama.cpp, ngram-simple M1 Max Qwen4-35B IQ2X-mix 1.14× 48/48 managed, 84/84 total llama.cpp, ngram-simple RTX 5060 Ti Qwen4-35B IQ2X-mix 1.06× 48/48 managed, 84/84 total PrismML RTX 3090 Ternary-Bonsai-2.5-27B `PTQ1_0` – 192/192 IDs MLX (mlx-lm, oMLX) CPU tiny Qwen3 – 2 engines, 144/144 IDs each

_Matched_ _GB10_ _panel:_ _two_ _managed_ _workers_ _and_ _one_ _native_ _control_ llama.cpp, DFlash2 GB10 Qwen4-35B-A3B `UD-Q4_K_M` 1.37× 132/132 legs PrismML GB10 Qwen4-35B-A3B `UD-Q4_K_M` 0.89× 84/84 legs Strata (own MTP, no worker) GB10 Qwen4-35B-A3B Compact 1.48× 24/24 prompts

_Engine-native_ _speculation_ Strata (own MTP, no worker) RTX 5060 Ti Qwen4-35B-A3B Compact 1.42× 12/12 prompts MLX (own MTP, no worker) M1 Max Qwen4-35B-A3B oQ4e-mtp, _K_ = 2 1.35× 0/12 prompts

_Layer_ _split_ _without_ _speculation_ Strata (greedy parity) GB10 Qwen4-35B, 40-layer split – 16/16 steps

Table 17: Each ratio uses that engine’s own plain control, not a cross-engine rate. Worker panels time decode; adaptive-_K_ and HTTP wall include prefill. A dash means parity only. Strata on the RTX 3090 uses a warm Q4Lite worker with locked PLE-Q8 tables. The ngram-simple total includes the stock reference and two repeats per prompt; the ngram rows count managed legs only. MTP rows run outside NeuralSplice; the MLX MTP rate fails the equality test. On GB10 the two DFlash2 workers share a checkpoint; Strata uses Compact. The ratios do not rank engines.

pooled (165.97 against 114.77 tok/s), 1.26× the static mML measures 0.89× at 84/84. On Compact, Strata’s _K_ = 3 arm, with all 1,788 audited calls returning plain own MTP sweep peaks at 1.48× for _K_ = 2 with 24/24 greedy IDs. Vulkan split VERIFY on the M1 Max and prompt-legs identical to plain decode on every _K_. These DFlash2 managed decode on the 16 GB 5060 Ti are de- ratios use separate plain controls. They do not isolate clined compositions; their cells are in the routing abla- an engine effect across quantizations. tion (Section [6.11](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs)). The `ngram-simple` drafter, which

drafts from the target’s own token history and so needs **Native** **controls.** The M1 Max MLX checkpoint’s no draft-model memory, measures 1.14× plain on the own MTP head reaches 1.35× plain at _K_ = 2, but M1 Max and 1.06× on the RTX 5060 Ti, each at 48/48 matches only 0/12 prompts. As with Strata MTP, no managed-leg parity against the stock reference. worker participates. An earlier Betelgeuse DFlash2 head-

line on the RTX 3090 was withdrawn during review: its

**What** **the** **parity** **column** **counts.** The Strata layer plain-decode arm ran cold, which inflated the ratio, and split matches 16/16 greedy steps. The MLX workers a warmed rerun shows no gain, so no Betelgeuse row apeach match 144/144 IDs on CPU. On the M1 Max, na- pears in Table [17](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs). Equation [2](#4-when-does-a-cut-pay) predicts the shape of this tive MLX multi-token prediction (MTP) reaches 1.35× table: an engine pays for managed decode only when plain but matches only 0/12 prompts. That rate does its batched VERIFY is cheap enough relative to a plain not qualify as a lossless gain. On the RTX 5060 Ti, na- step, and the verified runs show which side of that line tive Strata MTP reaches 1.42× at 12/12 exact prompts. each engine sits on.

| Neither MTP run | uses a NeuralSplice | worker. |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |

### The PrismML PTQ1\_0 arm matches 192/192 IDs 6.11 Routing tradeoffs

across three prompts on the RTX 3090, with draft offers on one of them (29 offered, 26 accepted); its verify Table [18](#7-scope-and-validity) collects exact paths that cost more than their runs single-row per round on this tree, so it does not controls. These comparisons explain why a selector establish a speedup. needs a fallback. They do not show that a live controller

|  |  |  |  | identified | every | loss. |
| --- | --- | --- | --- | --- | --- | --- |
| **Same** **prompts,** | **different** **packs.** | The DGX | Spark |  |  |  |

GB10 panel fixes the host and prompt set across three **Fixed** **proposal** **source,** **Reflex** **off.** Proposal source engines (12 prompts of 192 output tokens each), but is a policy decision, and Table 10 measures it: where the quantizations and packs differ. On the same UD- the DFlash2 neural drafter gains +8.6% behind one Q4\_K\_M checkpoint, llama.cpp managed decode with verify path, history lookup on the same pairing gives DFlash2 measures 1.37× plain at 132/132 legs, Pris- −3.9%. On GB10 the lookup proposer supplies accepted

Declined composition Host Result Lookup drafter RTX 5090 −3.9% Lookup proposer, adaptive GB10 0.996× Managed DFlash2 decode RTX 5060 Ti 0.71×

Bridge, fast receiver RTX 3090 0.07× LAN bridge GB10→M2 Max 29.51/18.50 s MLX draft, Metal verify M1 Ultra 0.27×

VERIFY bound to one row RTX 5090 −41.4%

Table 18: Slower compositions. Each cell passed its parity audit; each is the slower side of its pairing against the control named in its own table. The cross-machine

Prompt Monolith tok/s Split tok/s ID diffs Acc./off. hq0 30.52 9.04 0 62/260 hq1 30.85 11.57 0 85/168 hq2 36.02 8.53 0 65/248 hq3 30.88 5.99 0 59/272

mean 32.07 8.78 0 271/948

Table 19: Cross-engine draft and verify on one Apple M1 Ultra: an MLX draft model proposes to a llama.cpp Metal verifier holding Qwen4-35B-A3B `Q4_K_M`. All 8 arms are token-exact; the composed path runs at 0.27× the monolith.

drafts for 8.7% of tokens and the adaptive panel pools at 0.996× (Table 11). The held-out policy panel uses a different target, so a comparison across panels cannot isolate the effect of depth control. Managed DFlash2 decode on the 16 GB card measures 0.71× plain, and Vulkan split VERIFY on the M1 Max measures 0.84× plain at 72/72 independent-leg parity (12 stock-reference legs excluded); both cells are exact.

**Learned** **veto** **versus** **fixed** **depth.** The learned margin veto on the GB10 dense pair clears plain on both targets (1.39×, 1.37×) and trails static in every repeat (0.76×, 0.96×), so it does not earn a default (Table [13](#69-state-bridge-where-the-phase-cut-pays)). The veto pays for the rounds it skips; on panels where most rounds would have paid there is little for it to save.

**Forced** **cuts,** **admission** **off.** Table [19](#7-scope-and-validity) pairs an MLX Qwen3.5-0.8B draft model with a llama.cpp Metal verifier holding Qwen4-35B-A3B on one M1 Ultra. All 8/8 arms return 128 of 128 reference IDs, and the text matches an external `llama-server` regeneration byte for byte: lossless draft and verify across two separately built engines works. It runs at 0.27× the monolith. Equation [2](#4-when-does-a-cut-pay) gives the reason without appeal to tuning: at 3.4 to 3.9 plain steps per five-row VERIFY, no measured acceptance rate clears break-even, and doubling the draft depth lowers acceptance to 11%. Speculation on this

Cell Source Receiver Bridge Exact X32 18.50 89.89 29.51 6/6 X14 31.66 29.44 36.71 6/6

Table 20: XKV across machines: mean buffered wall seconds on one transcription prompt, GB10 CUDA source, Vulkan receivers (M2 Max for Qwen3-32B, RX 9070 for Qwen3-14B), arms in forward then reverse order.

pairing needs a verifier whose batched forward is close

The same bridge on one host with a fast receiver is the next declined cell: with llama.cpp CUDA on both sides of an RTX 3090, local prefill is already fast, the bridge adds export and import to _F_ and buys nothing in _d_, and the bridged path is slower at both sizes (0.26× and 0.07×) with 8/8 pairs exact.

Table [20](#7-scope-and-validity) forces the bridge across machines with both standalone controls. For Qwen3-32B the bridge beats the Vulkan receiver (29.51 against 89.89 s) and loses to the CUDA source (18.50 s); for Qwen3-14B it is slower than either endpoint. IDs are exact in both cells, and transfer and install are inside the measured wall time. The router keeps the stronger single endpoint in both cells.

Finally, the ctx-8192 sibling run in Table [14](#69-state-bridge-where-the-phase-cut-pays) is the admission gate’s own negative: the worker’s bound drops VERIFY to one row and the same serving setup loses −41.4% to native greedy (87.5 against 149.4 tok/s) with

# 7 Scope and validity

The equality claim covers returned token IDs on the audited workloads under the pinned configuration. Differently quantized weights, a verifier that changes reduction order, or missing recurrent state change real output, so every cell runs the parity check on its own pairing. Counterbalanced order controls for ordering drift; GPU load, thermal state and shared-host activity remain confounds, bounded by matching regimes and by reporting pair ranges. Several cells rest on few prompts or a single session, and the tables state the counts. The GB10 host was shared during its run. The formal models cover protocol invariants over abstract transitions and one bounded instance; numerics, weak memory and process recovery sit outside them. Parity-gated speculation here targets greedy decoding (temperature zero). For positive temperatures the Strata worker returns target logits via `SEND_LOGITS` without speculation. We make no distributional sampling, model quality or fleet capacity claim.

`scripts/reproduce_paper.sh` verifies the pins, tests the host-runnable suites, checks the generated tables and builds the PDF. It reports unavailable hardware sepa-

| Vulkan split VERIFY | M1 Max | 0.84× |  |  |
| --- | --- | ---: | --- | --- |

| Learned veto vs. static | GB10 | 0.76× |  |  |
| --- | --- | ---: | --- | --- |

|  |  |  | to flat in | _W_. |
| --- | --- | ---: | --- | --- |

| row gives bridged then | source wall | seconds. |  |  |
| --- | --- | ---: | --- | --- |

|  |  |  | the same | binaries. |
| --- | --- | ---: | --- | --- |

rately. Table [22](#b-proof-coverage-map) records, per engine, whether the suite re-executes on any checkout or needs the measured host named by its environment; the harness and the artifact registry are hash-pinned inside it, so a number in this paper traces to the exact bytes that produced it.

# 8 Related work

Table [21](#9-conclusion-toks-216-on-apple-m6-at-557-the-branch-scoring) places NeuralSplice against systems by where they intervene. It compares interfaces and guarantees; hardware and workload differences make a ranking of raw rates meaningless.

**Speculation** **control.** Speculative decoding separates proposal from target verification \[28, 29\]. BanditSpec learns draft lengths with bandits, CurveK estimates rate curves for batched speculation, and SPIRIT adapts self-speculation to realized speed \[30–32\]. These choose depth inside one engine with a verify cost they take as given. Our controller makes the same choice above the engine and measures _c_<sub>_W_</sub> per device, which is what turns a depth policy into an admission decision. Mirror-SD overlaps NPU drafting with GPU verification \[33\]; NeuralSplice extends that paradigm with Conductor v4 branch scoring and Conductor v5 active ANE control over speculation width, proposal source, prefetch depth, and sparse-KV page budgets while enforcing 0-ULP target verification parity.

**State** **and** **heterogeneity.** DistServe splits prefill and decode for serving goodput and Parallax places pipeline stages across heterogeneous workers \[34, [35](#a-reproduction-checklist)\]; HeteroLLM and the homogeneity-wall study argue for stage specialization across GPUs and other accelerators \[[36](#a-reproduction-checklist), [37](#a-reproduction-checklist)\]. Those systems split work inside one engine implementation. The question here is narrower and stricter: which independently built local engines accept a typed cut and return the same tokens, and whether the cut is faster than either engine alone. KVCC compiles KV optimizations into serving backends \[[38](#a-reproduction-checklist)\]; that layer can feed a translation path.

**Optimizing** **one** **engine** **versus** **composing** **a** **live** **request.** EvoEngine, published as EngineTailor \[[39](#a-reproduction-checklist)\], gives an agent a complete engine for one model, device and workload. An independent verifier checks candidate changes against a reference and times the request. The output of that offline search is an optimized engine. NeuralSplice instead acts while a request runs: a proposer can lose the next round, or a decoder can inherit another engine’s cache. The two decisions are complementary. An optimized engine can participate if its adapter exposes the required state and operations. The single-worker Strata result alone does not demonstrate that handoff; Table [16](#610-decode-rates-and-parity-by-engine) tests it directly.

**Generating** **an** **engine** **versus** **bridging** **two.** Infer-Gen removes the need for per-model engine work \[23\]. It compiles a model’s training forward pass into incremental execution, derives the state-management semantics itself, and lowers the result to vLLM, SGLang, Transformers or a standalone runtime, with no change to the model code. That removes the per-model engineering that keeps new architectures waiting on an engine. It does not create a boundary: the generated program runs inside one engine, and its correctness rests on the compiler’s derived state semantics. NeuralSplice assumes the engines exist and asks a different question, whether two separately built ones can exchange state without changing the tokens. The two are complementary, since a model InferGen brings up on a second device is one NeuralSplice could place a cut across, but neither subsumes the other.

**Redefining** **a** **cache** **entry** **versus** **relocating** **one.** BCA changes what a cached key means \[[40](#a-reproduction-checklist)\]. It lets a key absorb its right context, the tokens seen after it up to the current query, by encoding that context with a segmental linear attention and folding its contribution into a few extra query and key dimensions. It is a training-time change to the model, not a serving optimization: the resulting model is trained on a ladder of compute budgets and reaches a lower loss than full attention at matched compute. NeuralSplice leaves the architecture alone and changes only where state resides, moving a cache between two engines at a cut. The two act on different axes, so neither competes with the other, but BCA is not a drop-in for an existing cut either. A cut requires the same architecture on both sides, so a BCA model would need both engines to carry the extra dimensions, and a bridge would have to preserve whatever refresh rule BCA applies to those dimensions as tokens arrive.

System Mechanism Relation to NeuralSplice

vLLM \[[8](#references)\], SGLang \[[9](#references)\] Serving engines: paged KV allocation, Each manages state and speculation inside one engine. radix-indexed prefix reuse, continuous NeuralSplice sits above them: both are adapters on the bus, batching and a cut between them needs the layout translation and

parity gate neither provides. ALDRISE Engine \[[4](#references)\] One vertically integrated engine for The opposite design point on the same model and machine:

Qwen4-35B-A3B on DGX Spark: co-designed kernels and verification policy inside one binary. resident specialist drafters, a proposal Its notes leave open whether verification widths preserve the

|  | tree, phase-routed expert verification | output distribution; NeuralSplice fixes the stock engine’s greedy IDs as the contract and composes around it. |
| --- | --- | --- |
| Medusa \[[10](#references)\], EAGLE \[[11](#references)\], | Extra decoding heads and feature-level | Proposal methods. They raise acceptance; NeuralSplice |
| EAGLE-3 \[[12](#references)\] | drafts with tree verification | supplies the exact VERIFY and rollback they would run behind, and prices their depth with Equation [2](#4-when-does-a-cut-pay). |
| DFlash \[[1](#references)\], Arbora \[[2](#references)\] | Block-diffusion drafters; | Our DFlash2 arms run this proposer behind the bit-exact |

candidate-aware tree verification over a verify path (Table 10). Tree verification needs VERIFY rows frozen drafter per branch; the ring is proven for linear submits.

SoloSpec \[[3](#references)\] A LoRA adapter turns the frozen Removes the draft model and the state handoff. The door target into its own parallel drafter, routes such an engine as a monolith and stands its own sharing weights and cache drafting down; its internal acceptance is outside our parity

gate until verified through it.

CoRE+APP \[[13](#references)\] Shared KV residency across Residency and eviction inside one engine family. XKV data-parallel instances with adaptive exports the payload across an engine boundary and rebuilds prefix eviction the receiver’s layout.

KV-Cheese \[[5](#references)\] Learned proactive KV eviction with a Eviction changes output, so under our contract it is a sparse runtime that preserves logical different pinned configuration with its own reference. An prefix reuse opt-in XKV hook keeps token order and positions across

sparse views; it ships disabled. Allotrope \[[14](#references)\], SealKV \[[15](#references)\], Mixed-precision, sealed, folded, Change what the cache is. NeuralSplice keeps the engine’s Context Folding \[[16](#references)\], fixed-size and versioned cache own state and moves all of it, so losslessness is a SGF \[[17](#references)\], StateCake \[18\] representations token-identity test instead of an accuracy curve.

SamePath \[19\], BitExact Deterministic arithmetic paths and Cross-hardware arithmetic identity is stronger than LLM \[20\] exact integer reductions across preserving one pinned target’s greedy IDs. Our hash pins

hardware identify reviewed inputs; they are not execution attestation. Blaze \[21\], TimelyRT \[22\] Lean-verified loop lowering; compiler Compile-time obligations inside one program. Our proofs

scheduling with logical time cover run-time rollback between separately built engines. InferGen \[23\] Turns a model’s training forward pass Compile-time lowering into a single engine. NeuralSplice

into incremental inference by deriving generates nothing: it moves the state an engine already owns state semantics, then lowers to vLLM, across a boundary to a second, separately built engine, and SGLang, Transformers or its own proves the handoff by token identity. It cannot run a model runtime without touching the model no engine supports, which is InferGen’s problem. code

FleetRSI \[24\], Self-optimizing serving loops under a Gate candidate builds against the same engine’s frozen RedRSI-Serve \[25\] lossless fidelity gate outputs. The gate does not reach two independently built

engines exchanging state. Megakernel studies \[26, 27\] Persistent fused GPU programs and The within-engine analogue of a typed cut; they also find the

learned fusion boundaries win depends on the operating point.

Table 21: Related systems by point of intervention.

# 9 Conclusion tok/s (2.16×) on Apple M6 at 5.57× the branch-scoring

### speed of CPU; Tier 3 (`xkv-bridge`) moves live 64K KV

NeuralSplice demonstrates that heterogeneous silicon in- state across CUDA and MLX 7.16× faster than the reside a single workstation can be composed across inde- ceiver alone; and managed Strata Q4Lite with DFlash2 pendent local LLM engines without sacrificing greedy reaches 303.79 tok/s decode (2.20× plain, 280.35 tok/s output identity. Across Apple Silicon, NVIDIA, AMD, buffered HTTP, within 2.0% of the standalone CLI at and Intel platforms running `llama.cpp`, MLX, Strata, 309.89 tok/s). Machine-checked Lean 4 and TLA+ proand TensorFold, a three-tier control plane unlocks idle tocol proofs, OECP-1 capabilities, and zero-conflict delcompute on each chip: Tier 1 (Neural Reflex) adds egation to native self-tuning engines make multi-engine +18.1% over the door alone on RTX 5090 (+22.4% over local composition practical and verifiable. plain serving); Tier 2 (active ANE Neural Conductor

v5) drives concurrent Apple Neural Engine policy selec- **AI** **use** **and** **responsible** **release.** AI assistance tion to 160.3 tok/s (1.81× plain MLX, 1.17× fixed draft- drafted and checked parts of the manuscript and tooling) on Apple M1 Ultra while cutting Coda 32K sparse- ing; every measured number comes from a pinned run KV rescoring 7.8×, and Conductor v4 reaches 260.30 artifact. The runtime assumes trusted cooperating processes, and parity checks cover output equality, not input confidentiality. Release review removes private prompts, topology and credentials from logs and traces.

## References

\[1\] Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block Diffusion for Flash Speculative Decoding, February 2026. URL

`https://arxiv.org/abs/2602.06036`. arXiv:2602.06036; ICML 2026.

\[2\] Yongzhe Wang, Fengxiang Bie, Yiyang Guo, Ziyan Chen, Cheng Luo, Zunhai Su, Xiaoxia Wu, Tianyi Zhang, Shuaiwen Leon Song, and Zhongzhu Zhou. Arbora: Candidate-Aware Mixture of Speculators for Block Diffusion Drafters, November 2026. URL `https://arxiv.org/abs/2611.38735`. arXiv:2611.38735.

\[3\] NVIDIA. SoloSpec: Turning Any LLM into Its Own Diffusion Drafter. Technical report, December 2026. URL

`https://nvlabs.github.io/SoloSpec/`.

\[4\] ALDRISE. ALDRISE Engine V8.1: One Binary for Qwen4-35B-A3B on DGX Spark. Technical release notes, December 2026. URL

`https://aldrise.com/releases/v8-1/`.

\[5\] Wenhui Sun, Ming Zhao, and Jianhua Lu. KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents, December 2026. URL `https://arxiv.org/abs/2612.22802`. arXiv:2612.22802.

\[6\] Leonardo de Moura and Sebastian Ullrich. The Lean 4 Theorem Prover and Programming Language. In _Automated_ _Deduction_ _–_ _CADE_ _28_, volume 12699 of _Lecture_ _Notes_ _in_ _Computer_ _Science_, pages 625–635. Springer, 2021. doi: 10.1007/978-3-030-79876-5\_37.

\[7\] Leslie Lamport. _Specifying_ _Systems:_ _The_ _TLA+_ _Language_ _and_ _Tools_ _for_ _Hardware_ _and_ _Software_ _Engineers_. Addison-Wesley, 2002. ISBN 978-0-321-14306-8.

\[8\] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention, September 2023. URL `https://arxiv.org/abs/2309.06180`. arXiv:2309.06180; ACM SOSP 2023.

\[9\] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E.

Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient Execution of Structured Language Model Programs, 2024. URL `https://arxiv.org/abs/2312.07104`. arXiv:2312.07104; NeurIPS 2024.

\[10\] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads, January 2024. URL

`https://arxiv.org/abs/2401.10774`. arXiv:2401.10774; ICML 2024.

\[11\] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty, 2025. URL `https://arxiv.org/abs/2401.15077`. arXiv:2401.15077; ICML 2024.

\[12\] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test, March 2025. URL `https://arxiv.org/abs/2503.01840`. arXiv:2503.01840.

\[13\] Chaofan Ling, Xuebing Yu, Yingquan Wang, Entong Li, Shihao Zhang, Lina Lu, Rongzhao Zhang, Shiliang Fan, Cong Pan, Xianggen Cheng, and Li Zeng. Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving, December 2026. URL

`https://arxiv.org/abs/2612.16206`. arXiv:2612.16206.

\[14\] Minghao Gan, He Sun, Yapeng Jiang, Chuan Wu, and Shinan Liu. Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope, December 2026. URL

`https://arxiv.org/abs/2612.14202`. arXiv:2612.14202.

\[15\] Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, and Muhammed Fatih Balın. SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference, December 2026. URL

`https://arxiv.org/abs/2612.02036`. arXiv:2612.02036.

\[16\] Jake Harris. Context Folding Compresses KV Caches. Zenodo preprint, December 2026. URL `https://doi.org/10.5281/zenodo.25174623`. DOI 10.5281/zenodo.25174623; CC-BY-4.0.

\[17\] Curtis Siemens. Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models, December 2026. URL

`https://arxiv.org/abs/2612.17084`. arXiv:2612.17084.

\[18\] Feiyang Wu, Zhuohang Bian, and Youwei Zhuo. StateCake: Compiling Versioned Recurrent State for Branched LLM Inference, December 2026. URL `https://arxiv.org/abs/2612.14411`. arXiv:2612.14411.

\[19\] Yifei Wang, Jianxing Qin, Hancheng Ye, Qinsi Wang, Tingjun Chen, Hai "Helen" Li, Danyang Zhuo, and Yiran Chen. SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors, December 2026. URL `https://arxiv.org/abs/2612.11575`. arXiv:2612.11575.

\[20\] Yu Mao. BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts, December 2026. URL `https://arxiv.org/abs/2612.14014`. arXiv:2612.14014.

\[21\] Manjeet Singh. Blaze: Portable ML Compilation From Plain Loops for Humans and Agents, December 2026. URL

`https://arxiv.org/abs/2612.13627`. arXiv:2612.13627.

\[22\] Zhuohang Bian, Xuxiao Yang, Zhuoran Li, Ruiyang Ma, Teng Ma, Zhe Zhou, and Youwei Zhuo. TimelyRT: Compiling LLM Serving Engines with Explicit Time, December 2026. URL `https://arxiv.org/abs/2612.14413`. arXiv:2612.14413.

\[23\] Ting Sun, Yixuan Qiu, Yanru Li, Quzhe Huang, Miaolei Zhang, Guangrong He, Xupeng Miao, and ChonLam Lao. No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference, December 2026. URL

`https://arxiv.org/abs/2612.18018`. arXiv:2612.18018.

\[24\] Yifei Liu, Junbin Pan, Juntong Wu, Junyi Chen, Haiyuan Zhao, Xiaoxu Chen, and Weihang Chen. FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation, December 2026. URL

`https://arxiv.org/abs/2612.16214`. arXiv:2612.16214.

\[25\] Juntong Wu, Junyi Chen, Yifei Liu, Rongqian Wang, Xuwei Li, Hao Zeng, Junbin Pan, Siqi Fan, Minghao Li, Liujie Zhang, Xianwei Zhao, and Weihang Chen. RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving, December 2026. URL

`https://arxiv.org/abs/2612.18163`. arXiv:2612.18163.

\[26\] Xinwei Qiang, Ziyi Xu, Chang Chen, Zaifeng Pan, Zhongkai Yu, Yue Guan, and Yufei Ding. Understanding GPU Megakernels: Why Residency Can Mislead, November 2026. URL

`https://arxiv.org/abs/2611.00495`. arXiv:2611.00495.

\[27\] Aditya Chatterjee, Anand Joseph X M, and Sanjay Singh Chauhan. One Megakernel is Not Enough: Predicting Where to Cut for Streaming Inference, October 2026. URL

`https://arxiv.org/abs/2610.35336`. arXiv:2610.35336.

\[28\] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast Inference from Transformers via Speculative Decoding, 2023. URL

`https://arxiv.org/abs/2211.17192`. arXiv:2211.17192; ICML 2023 (Oral).

\[29\] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating Large Language Model Decoding with Speculative Sampling, February 2023. URL `https://arxiv.org/abs/2302.01318`. arXiv:2302.01318.

\[30\] Yunlong Hou, Fengzhuo Zhang, Cunxiao Du, Xuan Zhang, Jiachun Pan, Tianyu Pang, Chao Du, Vincent Y. F. Tan, and Zhuoran Yang. BanditSpec: Adaptive Speculative Decoding via Bandit Algorithms, May 2025. URL `https://arxiv.org/abs/2505.15141`. arXiv:2505.15141; ICML 2025.

\[31\] Guanghui Wang, Ting Ma, Zhiyong Yang, Zitai Wang, Meizhen Liu, Jinfeng Li, Longtao Huang, Hui Xue, Haiwen Hong, Qianqian Xu, and Qingming Huang. CurveK: Throughput-Curve Estimation for Batched Speculative Decoding, December 2026. URL

`https://arxiv.org/abs/2612.05252`. arXiv:2612.05252.

\[32\] Chenghao Liu, Chengbo Zhan, Hui Lu, and Jia Rao. SPIRIT: Speed-Driven Online Adaptation for Self-Speculative Decoding, December 2026. URL `https://arxiv.org/abs/2612.08211`. arXiv:2612.08211; NeurIPS 2026.

\[33\] Nikhil Bhendawade, Kumari Nishu, Arnav Kundu, Chris Bartels, Minsik Cho, and Irina Belousova. Mirror Speculative Decoding: Breaking the Serial Barrier in LLM Inference, October 2025. URL `https://arxiv.org/abs/2510.13161`. arXiv:2510.13161.

\[34\] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. DistServe: Disaggregating Prefill and

Decoding for Goodput-optimized Large Language Model Serving, January 2024. URL

`https://arxiv.org/abs/2401.09670`. arXiv:2401.09670; USENIX OSDI 2024.

\[35\] Chris Tong, Youhe Jiang, Gufeng Chen, Tianyi Zhao, Sibian Lu, Wenjie Qu, Eric Yang, Lynn Ai, and Binhang Yuan. Parallax: Efficient LLM Inference Service over Decentralized Environment, September 2025. URL

`https://arxiv.org/abs/2509.26182`. arXiv:2509.26182.

\[36\] Zifan He, Rui Ma, Yang Wang, David Sun, and Jason Cong. HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference, December 2026. URL

`https://arxiv.org/abs/2612.15731`. arXiv:2612.15731.

\[37\] Haoran Wu, Can Xiao, Hanzhang Shen, Keran Zheng, Youhe Jiang, Zeyu Cao, Kevin Wong, Cheuk Hang Lau, Zhiwen Mo, Yu Gao, Songqi Wang, Jiayi Nie, Jianyi Cheng, Robert Mullins, Ilia Shumailov, and Aaron Zhao. Beyond the Homogeneity Wall: A System-Level Perspective on Emerging Accelerators for Heterogeneous Agent Serving Clusters, December 2026. URL `https://arxiv.org/abs/2612.15798`. arXiv:2612.15798.

\[38\] Yuyang Huang, Yuhan Liu, Rui Zhang, and Junchen Jiang. KVCC: Compiling KV Cache Optimizations into Production Inference Engines, December 2026. URL

`https://arxiv.org/abs/2612.16243`. arXiv:2612.16243.

\[39\] Haiyan Qin, Rui Wan, Jinchen Han, Shulin Zeng, Guohao Dai, Yu Wang, and Wang Kang. EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization, 2026. URL `https:`

`//github.com/infinigence/EvoInf-EvoEngine`.

\[40\] Bailin Wang and Chong Wang. BCA: Bidirectional Causal Attention, December 2026. URL `https://arxiv.org/abs/2612.22625`. arXiv:2612.22625.

# A Reproduction checklist

**Run** **registry** **and** **paper** **build.** `paper/verified_` `receipts.json` pins every run artifact by path and SHA-

256. `scripts/sync_paper_tables.py` verifies each pin, checks order, times and ID arrays for the matched RTX 3090 panel, and writes `paper/receipts.tex`, which defines each table and each number the manuscript quotes.

A number transcribed from a prose log must occur inside a quoted excerpt of the pinned bytes. The manuscript is linted: a measurement typed by hand, or a reference to a value the registry does not carry, fails the check. Figures are drawn from the same computation. Rebuild offline from the repository root:

```
python3 scripts/sync_paper_tables.py
python3 scripts/sync_paper_tables.py --checkpython3 scripts/make_paper_figs.py
latexmk -cd -pdf -halt-on-error \paper/neuralsplice.tex
```

The build uses Python with Matplotlib, `paper/` `references.bib`, standard TeX Live packages and no shell escape. For the RTX 3090 experiment, look up `ENGSTRATA3090` and `ENGSTRATA3090ROWS` in the registry. The accompanying README links the exact input IDs, worker logs and engine patch. The model packs and compiled workers are separate inputs.

**Build** **and** **proof** **pins.** The native door is built from `layer-splice/native/splice-core` with Zig 0.17.1; LSP1 with `make` in `layer-splice/native`. Build against the engine commit and adapter patch named in the run artifact. To check the proofs, the source pins and the planted controls:

```
python3 formal/lean/verify_pin.py(cd formal/lean && lake build)
python3 -m pytest \
formal/test_spec_fabric_rollback.py
```

The Lean toolchain is pinned beside the proofs, and `formal/tlc.sh` pins the TLC version and jar checksum. Use the checked-in `.cfg`; a different bound is a different run.

**Prepare** **and** **measure** **each** **cell.** Record the adapter capability report, the engine’s startup log, the route taken and whether the fallback ran, weight and KV precision, flags, thread and process placement, context budget, thermal and device load, and for a network cut the path and link measurements. For XKV retain prompt IDs, per-stage timing, byte counts and cache geometry. For the controller retain the policy binary and checkpoint hash, executed _K_, offered and accepted counts, and veto counters. Warm each arm, alternate the whole request or a predeclared block in A,B,B,A order, and keep the actual run order. Compare exact returned ID arrays; a separate control replay counts only if it also reproduces the timed output. Record monotonic client wall time, keep compile, load and calibration outside warm runs, and report every parity refusal.

Engine Harness Status Verified run llama.cpp `tools/live_veto_abba.py` needs-host RTX 3090: 1.06×, 88/88 legs

GB10: 1.37×, 132/132 legs Apple M1 Max: 1.14×, 84/84 legs total

5060 Ti: 1.06×, 84/84 legs total

Strata `tools/real_prose_abba.py` needs-host RTX 3090: 2.20×, 48/48 legs PrismML `tools/dflash2_bench.py` needs-host GB10: 0.89×, 84/84 legs MLX/oMLX `tools/margin_collect.py` needs-host CPU: 144/144 IDs each host recompute `layer-splice/tests/unit/test_heldout.py` host-runnable tests only host recompute `tools/test_boundaries.py` host-runnable tests only host recompute `tools/test_launch_hygiene.py` host-runnable tests only

Table 22: Reproduction coverage from `scripts/run_ablations.py` (harness SHA-256 `e8c8192b6b11`). Verified runs are pinned receipts, not fresh hardware runs. Leg counts include stock passes where present. M1 Max and 5060 Ti lookup runs use ngram-simple. Live harnesses need their respective host environments.

| Claim | Artifact and status |
| --- | --- |
| Greedy commit | `NeuralSplice.Rollback`, Lean 4. |
| composes | Proven; assumes valid acceptance. |
| Recurrent rollback | `NeuralSplice.Ring`, Lean 4. Linear |
| and guarded replay | llama.cpp ring (_W_ _≤_ 4), unshared |
|  | sequence, complete history and |
|  | deterministic transitions; not Strata’s |
|  | eight-node tree. |
| Advisory | `NeuralSplice.Seqlock`, Lean 4. |
| publication is | Proven on the modeled memory |
| tear-free and fresh | order, no counter wrap. |
| Protocol safety and | `SpecFabricRollback.tla`, TLC on |
| termination | the bounded instance; three planted |
|  | bugs falsified. |
| Bandit unit | `NeuralSplice.Bandit`, |
| invariance, | `NeuralSplice.Wht`, Lean 4. Integer |
| Hadamard | algebra only. |
| involution |  |
| Split-VERIFY | Open. Measured bit-identical in |
| kernel equivalence | Table 3; no kernel proof. |
| XKV translation | Open. Integer involution proven; the |
| roundtrip under | floating-point bound is empirical. |
| quantization |  |
| Table 23: Proof map: | shipped results and open obliga- |

tions.

# B Proof coverage map

Table [23](#b-proof-coverage-map) names each formal claim, its artifact and its status. The two open rows are the obligations Section [5](#4-when-does-a-cut-pay)

leaves to measurement.

# C Evaluation cell registry

Table 24 maps the measurements to their registry keys.

| Registry keys | Measures |
| --- | --- |
| `HELDOUT5090`, `C14` | policy and depth (Tables [8](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock), 9) |
| `FROZEN3` | proposal source (Table 10) |
| `PROOF2`, `PROOF2HELDOUT`, | split VERIFY panels |
| `PANEL5060`, `GB10HELDOUT` | (Tables 11, 12) |
| `COST5060`, `CPUVERIFY`, `GAP2CNOTE` | VERIFY cost (Table 4) |
| `VROWS3090`, `STRATAWIN`, | consumer row cost and Strata |
| `STRATAWIN3090`, `STRATAK1`–`STRATAK3`, | MTP (Tables [5](#65-proposal-source), [6](#65-proposal-source), [7](#67-static-speculation-on-dense-qwen3-and-the-veto-at-wall-clock)) |
| `PLACE5060` |  |
| `STRATACOMPACT`, | RTX 3090 Compact windows |
| `STRATACLI3090` | and standalone DFlash2 |
|  | (Sections [6.3](#61-verify-is-bit-exact-stock-batching-is-not), [6.10](#610-decode-rates-and-parity-by-engine)) |
| `SPLITVERIFY`, | logit exactness (Table 3) |

`SPLITVERIFY5060`, `GAP3CVERIFY` `PROOF3`, `PROOF3CTX8K` `TIER2ANE`, `M6LATENCY`, `M6THERMAL`, `MARGINVETO`, `CONDUCTORV4`, `CONDUCTORV5` `XKVSAMEHOST`, `XKV64K`, `XKV64KNOTE`, `XKV3090_16K`, `XKV3090_48K`, `X32`, `X14` `GAP2C`, `GAP2C_HQ1`–`HQ3`

```
DFLASH2GB10
GB10DENSEVERIFY
```

`GB10VETO32`, `GB10VETO14`

`DFLASH25060`, `DFLASH25060ROWS` `ENGLLAMA3090`, `ENGSTRATA3090`, `ENGSTRATA3090ROWS`, `ENGADAPT5060`, `ENGVULKANM1`, `ENGVULKANM1ROWS`, `ENGNGM1MAX`, `ENGNGM1ROWS`, `ENGNG5060`, `ENGNG5060ROWS`, `ENGSTRATA`, `ENGMLXCPU`, `ENGPRISMML`, `ENGLLAMAGB10`, `ENGPRISMGB10`, `STRATABGB10`, `MLXQ4MTP`

Table 24: Registry keys serving loop (Table [14](#69-state-bridge-where-the-phase-cut-pays)) Tier-2 ANE Conductor v4/v5 and baselines (Table [15](#69-state-bridge-where-the-phase-cut-pays))

state bridge (Tables [16](#610-decode-rates-and-parity-by-engine), [20](#7-scope-and-validity))

draft and verify across engines (Table [19](#7-scope-and-validity))

stock drafter acceptance on GB10

dense Qwen3 VERIFY exactness on GB10 (Table 3) static speculation and the margin veto on dense Qwen3, GB10 (Table [13](#69-state-bridge-where-the-phase-cut-pays)) managed DFlash2 decode on a 16 GB card (Tables [5](#65-proposal-source), [17](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs)) multi-engine rates and parity by unit (Table [17](#the-prismml-ptq1_0-arm-matches-192192-ids-611-routing-tradeoﬀs))

and the tables they generate.
