# Adversarial debate: RISC-V Supervisory Intelligence doc vs RDNA2-first reality

Date: 2026-12-26. Subject: `rdna2ref/RISC-V Supervisory Intelligence Verification and Adaptive Control Architecture.md`.
Three analysts (doc advocate, RDNA2-first performance purist, integration realist). Evidence from the
repository and today's measurements (RX 6700 XT gfx1031 12 GB, gemma4 26B A4B Q2_K_XL: pp 134.1 / tg 88.95
at ctx256; qwen35 9B dense: 92.8 / 48.46).

## 1. What the debate agreed on

- The doc's §5 (JSON / LMDB / in-memory separation, schema, provenance, content fingerprint), §7 (IVAC
  independent verification), §17.1 (bounded/async observation), §18 (integrity, provenance), §21 (non-negotiable
  rules) describe real defects in our `src/adaptive/` code. They are corrective, not a parallel system.
- Our code already contains the right class names (`AdaptiveEngine`, `Observer`, `MIP`, `URIM`, `MERM`,
  `KIAE`, `IVAC`, `ARLS`, `EventBus`, `AsyncWorker`, RV32I interpreter) but most are unwired or stubbed:
  `IVAC::check_quant` is a size check, `IVAC::verify` compares tok/s, `ARLS::compute` returns hardcoded 1.0,
  `MERM::prefetch_hint` appends to a queue nothing drains, `EventBus::publish` calls handlers while holding
  its mutex, `MIP::save_json` drops `expert_usage`, `MIP::load_json` never parses `tasks`, `load_hot` copies
  only scalars, and the model fingerprint is the file path (`engine.cpp:210,293`, `adaptive.cpp:583`).
- The RISC-V RV32I interpreter (`src/adaptive/riscv/`) is test-only golden-vector machinery. It must never
  execute on the token or kernel path; a single emulated expert dot would be thousands of times slower than
  the GPU (the GPU is 13-26 TOPS; a 2.265 MB expert at 322 GB/s is ~7 us). Its only defensible roles are
  offline trace replay / policy evaluation and an executable semantics spec.
- The doc's §6.2 per-kernel JSON event stream duplicates the existing sherlock trace (`src/core/trace.h`:
  op, tokens, n, k, launches, bytes, device_ms, host_ms already recorded, device-side TraceSlot, resolved at
  `Trace::finish`). Do not build a second event pipeline.
- SACE (§9) has a measured payoff argument (the quota 126->128 decision swung gemma4 decode 54.8->89.4
  tok/s, +63%) but must be opt-in / cached by (gpu, driver, binary, model-content hash), not an implicit 10 s
  tax on every start.
- The 98% acceptance-rate threshold (§8.3) as a token-rate gate would reject a near-perfect drafter
  (p=0.99/token, k=4 gives 96.1% round acceptance). Replace with an end-to-end throughput gate with
  confidence intervals (>=200 proposals, >=3% tok/s), which is §8.3's own second condition.
- The doc's 30% RAM ceiling (§12.1) is below our measured working point on this 48 GB box; keep our
  `min(configured, avail - 8 GiB reserve, 30 GiB)` policy (`gguf_runtime_impl.h:6230-6250`), 30 GiB pinned
  measured 26.0 tok/s vs 18 GiB 25.1 tok/s on a prior MoE test.

## 2. Where the doc conflicts with RDNA2-first (must be constrained)

1. **Nothing in the supervisory path may sync, lock, allocate or parse on the token/kernel path.**
   Today the adaptive hooks do exactly that (see §3 below). §17.1's bounded/async rule must be enforced at
   the call sites, not just documented.
2. **§3 micro-ISA is not an emulator extension.** If ever built, it is a small host opcode table
   (HASH / CHECK / SCORE / STATE) used offline; do not extend RV32I, do not put VDOT/QNT/DQNT on the hot path.
3. **§6 execution observation** must be fed from the existing trace ring after the fact, not by adding a
   second per-kernel hook.
4. **§9 SACE** is an explicit `--calibrate` action, not an implicit startup stage.
5. **No second memory manager.** WeightCache heat/pin/evict already exists and is wired into the MoE path;
   MERM must not be wired into eviction. URIM budget enforcement stays advisory.

## 3. The one measurable tax the debate exposed in our code

`prefetch_active_experts` (`gguf_runtime_impl.h:6529-6558`) runs per layer per token:
- calls `AdaptiveEngine::expert_priority` (mutex + `std::map::find`) O(n^2) times for the insertion sort;
- calls `adaptive_moe_route_hook` -> `AdaptiveEngine::record_routing` (`adaptive.cpp:611-632`), which
  allocates two `std::vector`s per call, locks the Observer mutex (`Observer::record_routing`), pushes into
  `MERM::prefetch_queue_` (unbounded, never drained), and locks `AdaptiveEngine::mu_` to update the task map.
- `Observer::record` does `buf_.erase(buf_.begin())` (`adaptive.cpp:52`) once the 4096-entry buffer fills —
  O(n) move of ~4096 entries per recorded op.
- `record_routing` is also called from the qwen4 fast path (`gguf_runtime_impl.h:12768`) with `sort_e`
  sorted by expert id (ascending), so the router score order is lost.

This is a candidate for a free +8-9% tok/s if the hooks are removed from the hot path and replaced by a
lock-free enqueue drained after generation. Must be measured before/after (see EXECUTION_PLAN.md evidence).

## 4. Decision table

| Section | Verdict | Constraint |
|---|---|---|
| §3 micro-ISA | ADAPT / DEFER | host opcode table offline only; never RV32I-on-GPU-path; reuse arena |
| §5 JSON/MDBX/memory | ADOPT | content fingerprint, atomic JSON write, read at load/write at exit/async only |
| §6 observation | ADAPT | reuse Trace ring; POD bounded lock-free ring; sampled; no per-kernel JSON |
| §7 IVAC | ADOPT | independent CPU scalar reference; sampled/startup only; off hot path |
| §8 speculation | ADAPT | drop 98% token-rate gate; use throughput + CI; keep acceptance accounting |
| §9 SACE | ADOPT (opt-in) | cached by gpu/driver/binary/model hash; never implicit 10 s |
| §10 ARLS | ADOPT | exit/async only; remove hardcoded 1.0 rewards |
| §11 AIRS | DEFER | proposal records only; no auto production changes |
| §12 memory | ADAPT | prefetch hint only; keep WeightCache; replace 30% ceiling with avail-8 GiB cap |
| §13 precision | DEFER | FITQ/AWRM until IVAC + SACE exist |
| §17 interfaces | ADOPT | bounded queues, POD events, no mutex handlers |
| §19 plan | ADOPT | Phase 1-2 (inventory + profile foundation) before new subsystems |

## 5. Ranked next steps (reconciled)

1. **Remove the adaptive hot-path tax** (A/B measured): make route observation enqueue-only / lock-free,
   priority lookup O(1) without mutex, delete `Observer::buf_.erase(begin())`, bound/remove MERM queue.
2. **Content fingerprint + sidecar round-trip** (§5.5/§5.7/§12.2): hash weights/config instead of path;
   persist and restore `expert_usage`/tasks/routing_observations so `expert_priority` is non-zero at load.
3. **Single finalize path + real routing data**: one engine finalizes in `run.cpp`/`serve.cpp`/destructor;
   pass router scores/top-k order from the runtime (currently `nullptr`/id-sorted).
4. **IVAC minimal real checks** (dequant, reductions, sampled dot) replacing the size-check scaffold.
5. **RV32I interpreter fixes**: propagate invalid-instruction failures (`riscv.cpp:195-204`), reuse arena,
   add tests for invalid opcode/overflow.
6. **Keep the field moving on kernels** (the doc's own numbers say the gap is kernel-bound): gemma4 decode
   effective 62.3 GB/s vs 322 GB/s ceiling, while syncs are already 30/16 tok.
