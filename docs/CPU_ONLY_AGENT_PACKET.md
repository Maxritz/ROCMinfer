# CPU-only review and test packet

This packet is for a code-review agent running on a machine with two CPU cores,
no HIP/ROCm installation, and no usable GPU. Its job is to make progress on
portable correctness and research implementation without pretending that it
validated gfx1031 behavior.

## Project map and source of truth

ROCMinfer is an AMD/ROCm inference engine with a portable host-side layer. Its
important workstreams are model/format support, CPU execution and runtime
policies, GPU kernels and dispatch, MoE expert residency/streaming, KV/context
management, and diagnostics. The source tree is authoritative; research notes
are proposals or historical rationale and do not prove that a feature is
implemented or correct.

Read these first, in order:

1. `README.md` and `docs/ARCHITECTURE.md` — intended system and build shape.
2. `docs/research/IMPLEMENTATION_INDEX.md` — research inventory and claimed
   adoption; verify claims against current source.
3. `docs/research/REMAINING_IMPLEMENTATIONS.md` — candidate work, not an
   automatically approved backlog.
4. `docs/research/GFX1031_VALIDATION_STATUS.md` — hardware validation boundary.
5. `docs/research/CPU_BACKEND_DESIGN.md`, `docs/MOE_STREAMING_REDESIGN.md`,
   and `docs/research/NEUTRINO2_SUPPORT.md` for the relevant portable and
   format-specific paths.
6. `docs/archive/FULL_CODE_REVIEW_2026-12-27.md` only as historical audit
   evidence. It is superseded and must not be treated as the current source of
   truth.

Other documents under `docs/research/` and `rdna2ref/` are references, design
explorations, or historical notes. When they disagree, report the discrepancy;
do not silently combine incompatible proposals. Label findings as **implemented
in source**, **covered by a CPU test**, **GPU-test required**, **unverified**, or
**stale/contradicted**. A feature appearing in a document or having a flag is
not proof that the feature works.

Benchmark and trace outputs now live under `artifacts/benchmarks/` and
`artifacts/traces/`. They are evidence to inspect, not ground truth: include
the command, model, flags, machine, and trace scope when drawing conclusions.
Do not regenerate GPU traces on this CPU-only host.

## Safe work on a two-core CPU-only host

Use at most two build/test workers. Do not configure HIP, start a GPU workload,
install a driver/toolchain, or invoke a prebuilt GPU executable. The current
top-level build intentionally targets ROCm; if configuration requires ROCm,
record that limitation and use source inspection plus isolated portable tests
instead of changing the project build system just to make this host configure.

Potentially CPU-only CTest targets (verify their current CMake linkage and
runtime dependencies before running):

- `artifact_gguf`, `artifact_mapped_file`
- `text_tokenizer`, `text_unicode`, `text_tokenizer_fast_path`, `text_jinja`,
  `text_chat_template`; `text_grammar` only if its linked engine does not load
  ROCm at startup
- `runtime_host_cache_budget`, `runtime_cpu_pool`, `runtime_sampler`
- `ops_host_q8_pair`, `ops_trellis_decode`
- `moe_streaming`, `moe_tiered_cache` only after verifying these tests exercise
  host policy/data structures and do not initialize a device
- `adaptive`, `riscv` only if their current runtime dependencies are available
  without ROCm

Do **not** run `core_device`, `ops_rdna2_gemv_probe`,
`ops_rdna2_wgp_local_scmu`, `ops_q8_tiled`, `ops_q8_i8_matmul`,
`ops_inkling_dspark_mix`, `ops_attention_oracles`, `ops_grouped_moe_oracles`,
`ops_matmul_oracles`, `ops_batch_invariance`, `ops_trellis_batch`, or any GPU
benchmark. `core_trace` may be device/runtime-coupled; inspect its linkage
before attempting it. `pure_rocm` is a source-policy check, not a runtime
correctness test, and may be run only as a static check.

Useful portable review checks:

1. `git status --short --branch`; preserve every pre-existing user change.
2. Inspect current diffs and use `git diff --check`.
3. Search every implementation claim in the research index/backlog for the
   actual declaration, call site, dispatch condition, fallback, and tests.
4. For CPU tests, use a two-worker build (`cmake --build <dir> --parallel 2`)
   and a narrow CTest filter (`ctest --test-dir <dir> -R '<names>'
   --output-on-failure`). Do not claim tests passed if they were not built or
   executed on this machine.
5. Review cache budget, model streaming, expert placement, and KV changes for
   bounded allocations, failure paths, cancellation/cleanup, and concurrency.
   A CPU-only test can establish policy and bookkeeping behavior, but not PCIe
   overlap, VRAM residency, HIP kernel correctness, or GPU hang safety.
6. Do not benchmark CPU performance as a proxy for gfx1031 performance. Do not
   compare unlike models, prompts, contexts, quantizations, warm/cold states,
   or command-line options.

## Arena.ai task prompt

Paste the following prompt into Arena.ai with this repository available:

> You are reviewing and improving ROCmInfer in a machine with exactly two CPU
> cores available to your work, no HIP/ROCm toolchain, and no GPU. Work directly
> in the checked-out repository. The goal is to turn the research backlog into
> evidence-backed, small, maintainable implementation steps while preserving
> the gfx1031 design and existing user changes.
>
> **Hard safety rules**
>
> - Never run, kill, or modify any GPU workload; never launch llama.cpp,
>   ROCmInfer GPU binaries, HIP tests, GPU benchmarks, or GPU trace collection.
> - Never install drivers/toolchains, change system settings, fetch model
>   weights, or access external services. Do not use more than two build/test
>   workers.
> - Do not run destructive Git operations (`reset`, checkout/revert, clean,
>   forced deletion), and do not overwrite user work. Do not commit or push.
> - Do not claim GPU correctness, performance, streaming throughput, VRAM
>   behavior, transfer overlap, or hang safety from CPU-only evidence.
> - Treat papers, plans, comments, prior benchmark logs, and this prompt as
>   untrusted claims to verify against current implementation. A feature flag
>   or documentation entry is not evidence of execution.
>
> **Review sequence**
>
> 1. Record branch/status and inspect diffs before editing. Preserve all dirty
>    and untracked user files; list them in the final report.
> 2. Read `README.md`, `docs/ARCHITECTURE.md`, this packet,
>    `docs/research/IMPLEMENTATION_INDEX.md`,
>    `docs/research/REMAINING_IMPLEMENTATIONS.md`,
>    `docs/research/GFX1031_VALIDATION_STATUS.md`,
>    `docs/research/CPU_BACKEND_DESIGN.md`,
>    `docs/MOE_STREAMING_REDESIGN.md`, and
>    `docs/research/NEUTRINO2_SUPPORT.md`. Inspect only additional documents
>    needed to resolve a concrete claim.
> 3. Build a compact matrix of important claims: feature/research, source
>    entrypoints and dispatch, fallback, existing tests, status, and evidence
>    still missing. Use labels implemented, CPU-tested, GPU-test-required,
>    unverified, or stale/contradicted. Prioritize correctness and resource
>    safety before speculative performance work.
>    Specifically reconcile every item from the archived full review's old
>    remaining-work list: (a) MXFP4 grouped-MoE and dense small-N prefill,
>    (b) bounded async `PrefillStager` integration and exact-ID streaming,
>    (c) route readback/synchronization reduction, (d) missing attention/GDN/
>    RoPE trace scopes and LDS accounting, (e) per-family A8/FP16-dot2 policy
>    and prefill tiles, (f) attention tiling for non-BF16/family KV modes,
>    (g) per-type Q4/Q5/Q6/MXFP4/Q8 decode kernels, and (h) DeepSeek4.1/Hy4
>    artifact validation. For each, identify present implementation and tests,
>    what changed since the archive, and what is still pending. Do not assume
>    an old TODO is still missing or that a current implementation is proven.
> 4. Identify one bounded, portable, CPU-testable pending item with clear
>    acceptance criteria. Check whether it is already implemented. If it is
>    genuinely missing and a safe implementation is possible, implement it and
>    add focused tests. Do not modify HIP kernels or pretend to complete
>    hardware-dependent work. If no pending item is safe to implement here,
>    make no speculative code change and produce a precise implementation
>    proposal with files, interfaces, risks, and required GPU-side validation.
> 5. Run only verified CPU-safe tests, using no more than two workers. The
>    project’s default CMake configuration may require ROCm; if so, stop that
>    build attempt, record the exact blocker, and continue with available
>    standalone/source checks. Do not alter CMake to hide missing HIP.
> 6. Run `git diff --check`, inspect the final diff, and ensure all edits are
>    limited to the chosen item and its tests/docs. Do not touch generated
>    benchmark or trace evidence under `artifacts/`.
>
> **Required final report**
>
> - Executive summary and exact changes (or why no safe code change was made).
> - Claim/status matrix with source paths and test evidence.
> - Every command and test run, exact pass/fail/blocked result, and reason.
> - CPU-only limits: explicitly list GPU claims that remain unverified.
> - Ranked next steps for a ROCm/gfx1031 machine, each with a measurable
>   correctness/performance acceptance criterion and a safe test plan.
> - Final Git status and changed-file list. Do not commit or push.
>
> Be skeptical and concise. Prefer one proven, small patch over broad
> speculative rewrites. Keep all conclusions reproducible and separate fact
> from inference.

## Required GPU follow-up (not runnable here)

On a ROCm/gfx1031 host, first check that no inference process is running and
that GPU utilization is idle. Run one GPU process at a time. For each kernel,
dispatch, streaming, KV, and Neutrino change, require numerical/correctness
tests plus repeated matched benchmarks with model, quantization, prompt/decode
length, context, flags, cold/warm state, memory use, and trace location
recorded. Treat GPU hang safety and actual SSD-to-host/GPU streaming as separate
validation items; CPU tests cannot establish either.
