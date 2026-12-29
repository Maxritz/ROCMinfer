# Stub / Unwired-Code Adversarial Debate — 2026-12-29

Three-way adversarial assessment (Advocate / Prosecutor / Judge) of the applied cleanup
patch (`01a2c2f2-…patch.md`, applied as commit `7a7df72`, byte-identical to merged `main`
= PR #12, commit `5cfb0d9`), followed by the wire-or-delete program it settles.

Method: every claim below was checked by grep over the whole tree (`src`, `tests`,
`include`, docs) for symbol references and call sites, plus a host-side GCC 12
syntax/semantic compile sweep (see "Verification limits"). No GPU is available in this
sandbox; nothing GPU-executed is claimed as verified.

---

## Part 1 — Assessment of the patch itself

**Claim 1: "Deletes dead code."**
- Advocate: verified for everything the patch touches. The 36-file diff (15
  `src/families/*/capabilities.h`, empty `src/text/schema_types.h`, `src/ops/gpu_vocab.h`,
  `src/ops/weight_format_convert.h`, `Device::raw_stream()`, duplicate inline `CpuPool`)
  had zero references at delete time; the tree compiles and 13 host test binaries pass.
- Prosecutor: the claim is *overstated by omission*. The patch deleted the cheap dead
  code — whole files with zero references — and left untouched the expensive dead code:
  env-gated "features" woven through `gguf_runtime_impl.h` that parse an env var, assign
  a struct field, and are then read by **nobody**. Part 2 catalogs **~70** such pieces.
  A cleanup that removes 15 empty headers while ~70 paper-named feature corpses remain
  is selective, not thorough.
- Judge: patch content is correct and stays. Its scope claim does not survive contact
  with grep. Verdict: **accepted as far as it goes; insufficient** — the zero-tolerance
  goal requires the Part 2 program.

**Claim 2: "Fixes compile defects" / Claim 3: "Fixes lying tests"**
- Advocate: prior-session fixes to `tokenizer.cpp`, `gguf_tokenizer.cpp`, `adaptive.cpp`,
  `engine.cpp`, `gguf_runtime_impl.h` (WeightCache helpers, warm-start capture,
  `prefetch_host_expert`, DeterminismGuard grouped-reduce, `hipGraphInstantiate` flags)
  compile host-side today; the rewritten `tests/text/test_tokenizer_fast_path.cpp` no
  longer fabricates coverage.
- Prosecutor: host compilation proves syntax/semantics only. `.hip` kernels,
  `hipGraph*`, and the Vulkan shader blobs still have no GPU validation in this sandbox.
  Any "fixed" that implies executed-on-GPU is a lie.
- Judge: agree with both. Compile-level fixes: verified. Runtime behavior: **open**,
  tracked in `docs/FULL_DEEP_ANALYSIS.md` (O-01, O-04) — must stay listed as open.

**Claim 4: "SieveTok whole-token fast path is bit-exact."**
- Advocate: the fast path populates `whole_token_ids_` for BPE, verifies each vocab hit
  once against the greedy merge loop, caches a per-token-id verdict, and any mismatch
  flips that token id to the BPE path **permanently**. Bit-exactness by construction.
  18/18 synthetic cases pass host-side.
- Prosecutor: construction is sound but the real-GGUF branch of the test needs
  `ROCMINFER_TEST_GGUF` and has never run against a real model here.
- Judge: design verdict **verified at host level**; real-model validation remains open.

**New findings the patch missed (headline):**
1. **49 struct members are write-only**: declared, env-parsed, never read. Their env
   switches do nothing. (Class A list below.)
2. **~18 features are observe-only**: call sites update state, but the state's only
   consumers are dead functions. Some confess in comments — e.g. TELLER at
   `fate_prefetch_next_layer`: *"The prediction is stored; the actual pre-fetch would
   use it."* (the `(void)` cast confirms it), and DLoop: *"The should_verify_spec()
   method is called by the spec path"* — **false**: `should_verify_spec` has zero
   callers.
3. **14 helper functions are dead** (`[[nodiscard]]` predicates nobody calls):
   `maxscore_routing_enabled`, `select_attention_resident_window`,
   `should_attend_position`, `select_spec_horizon`, `should_verify_spec`,
   `use_bitpacked_gemv`, `use_ssd_native_schedule`, `use_ternary_lut`,
   `should_restore_kv`, `use_async_kv_io`, `teller_predict_next`, `expert_in_hot_tier`,
   `expert_cache_lookup`, `edge0_delta_experts` (definition-only).
4. **`select_weight_bits()` is wired to a log line**: the "WIRED:" block in `linear()`
   computes `policy_bits` and only `fprintf`s it under a debug env var — the comment
   admits *"the actual requant would use …"* i.e. does not exist. Six weight-bits
   policies (GAMMA, DuoRate, RotaryQuant, W4A4, StrataFlux, HBQ) therefore have zero
   effect on dispatch.
5. Comment banners at `load_expert_vram` claim `expert_in_hot_tier()` /
   `expert_cache_lookup()` are "checked by the caller" — both have zero callers.

---

## Part 2 — Inventory and verdicts

Notation: **A** = Advocate (wire/keep), **P** = Prosecutor (delete), **J** = Judge ruling.

### Class A — write-only members (struct + member + env parse, zero reads)
`arcquant_ atflash_ attsvd_ belt_ bitcos_ bitmtp_ boletree_ bpesafety_ breadthkv_ cacpu_
cascade_slo_ dart_ drafterkvfree_ dropbydrop_ earlystop_ expertflow_ fidelityq_
gatesight_ graphtok_ hostgate_ isomoe_ kvbuffer_ kvvq_ llminflash_ lumotree_ masa_
maxscore_routing_ multialloc_ myla_ numa_ ostinato_ pageweaver_ polyq_ quilt_ resolve_
sage_ seed_ slq_ speculate_experts_ spin_ tempokv_ tierkv_ tmac_ tokenhealing_
unionsparse_ veclut_ vlcq_ anchor_kv_ qevict_` plus named-struct members
`nvme_tier_` (NvmePagedTier), `lowram_` (LowRamValueCache), `attn_predictor_`
(PreAttentionPredictor), `tree_ising_` (loaded from a sidecar file, never consulted).

- A: these are documented research directions; wiring 55 GPU features without a GPU
  manufactures unverifiable code.
- P: an env switch that changes nothing is a lie shipped to users. Unmaintained,
  untested, audit-hostile. The designs live in docs and git history.
- **J: DELETE all.** Wiring would mean inventing ~55 unvalidatable GPU behaviors —
  strictly worse than deletion. `ROCMINFER_RDNA2_MAXSCORE_ROUTING` additionally had a
  dead free helper (`maxscore_routing_enabled`) whose only consumer would have been
  routing — deleting rather than wiring it protects routing bit-exactness.

### Class B — weight-bits "policy" layer (cosmetic wiring)
`gamma_ duorate_ rotaryquant_ w4a4_ strataflux_ hbq_` + `select_weight_bits()` + its
call-site log block in `linear()`.
- A: keep — the policy hook marks the requant insertion point.
- P: a policy that can only print is not a policy; the hook is a placeholder wearing a
  WIRED banner — precisely what the zero-tolerance rule forbids.
- **J: DELETE** (structs, helper, log block). `disagg_quant_` is **KEPT** because it
  also feeds `select_kv_bits`, which is genuinely consumed (KV cache ROT format).

### Class C — observe-only features whose output nothing consumes
Dead-output: `ssdllama_ teller_ layerscope_ cecar_ spec_prefetch_ least_stale_ tideway_
transition_dispatch_ oasis_ mira_ cascadeltu_ restorekv_ pykvcache_(async) exagemm_
moespeq_ dloop_`.
- A: several have natural mechanisms (e.g. prefetch hints) — wire them.
- P: none has a working consumer today; wiring 16 of them multiplies the exact
  speculative-code risk the project is trying to eliminate.
- **J: DELETE all 16**, with three exceptions where the designed consumer mechanism
  already exists and the wiring is a pure hint (no numerical path):

  **WIRE — saki_ / edge0_ (+ edge0_predict_) / seqmoe_**: SAKI's EMA-predicted experts
  and Edge0's resident-stack prediction feed `fate_prefetch_next_layer` as *additional
  prefetch hints* (idempotent, off the critical path, default-off via their existing
  env vars); SeqMoE's forecast keep-set feeds the existing hot-set protection channel
  (`WeightCache::set_hot_expert_protected`, which only prevents eviction of
  already-resident weights and cannot change output). The three features the audit
  explicitly tracked become real, closed loops: observe → predict → consume.

  **WIRE — amtp_**: replace the `(void)amtp_.horizon();` confession in
  `dense_chain_decode` with an actual gated horizon clamp. Speculative decode is
  verified-lossless, so the clamp changes chain length only, never tokens.

### Class D — dead helpers and false banners
Delete `select_attention_resident_window`, `should_attend_position` (+ the
`HiSparseState::keep_history` and `LongcatState::should_attend` methods whose only
callers they were), `select_spec_horizon`, `should_verify_spec`, `use_bitpacked_gemv`,
`use_ssd_native_schedule`, `use_ternary_lut`, `should_restore_kv`, `use_async_kv_io`,
`teller_predict_next`, `expert_in_hot_tier`, `expert_cache_lookup`,
`maxscore_routing_enabled`, `edge0_delta_experts` (subsumed by the wired prediction
path), plus the `(void)` discard blocks for teller/layerscope/dloop/amtp and the false
WIRED banners in `load_expert_vram` and `dense_chain_decode`.
- P: also delete the now-unreachable `HiSparse` history machinery?
- J: no — `hisparse_` stays live through `effective_attn_window` (real window change
  at the attention dispatch); only its dead `keep_history` half goes.

### Class E — O-24 (silent A16 fallback) — RESOLVED, verified present
`ggml_i8_type_supported` (defined in `src/ops/ggml_ops.hip`) used to advertise ~36
types while the A8 tiled64 kernel implemented only Q4_K / Q5_K / Q6_K / Q8_0.
- Prosecutor (original position): restrict the predicate to what the kernel does.
- Debate finding during verification: **the fix already exists in the tree** — a
  shape-aware predicate `ggml_i8_dense_type_supported(type, tokens, k)` (plus
  `ggml_i8_grouped_type_supported`) now gates every A8 dispatch site
  (`gguf_runtime_impl.h` at the `linear` eligibility checks and grouped-MoE sites);
  the legacy union predicate is retained only for classification/reporting with a
  comment directing new call sites to the shape-aware ones, and its doc comment
  cites O-24 explicitly.
- **J: VERIFIED at host level** (all consumers greped; predicate logic reviewed).
  `docs/FULL_DEEP_ANALYSIS.md` O-24 entry updated from open to resolved.

### Class F — findings the debate surfaced while verifying (same verdict logic)
1. `specstream_ bitnest_ switchsd_ tlar_` — four speculative-decoding trackers
   updated in `ds4_mtp_commit` whose state nothing reads; `forge_` — env-only no-op.
   **J: DELETE** (same rule as Class C: observe-only with no consumer; wiring four
   more draft-source behaviors is unverifiable without a GPU spec loop).
2. `tests/ops/test_host_q8_pair.cpp`, `tests/ops/test_inkling_dspark_mix.cpp`,
   `tests/ops/test_q8_i8_matmul.cpp` — orphan test files (not registered in
   CMakeLists.txt) referencing APIs that no longer exist
   (`dot_q8_0_i8_row_x2*`, `matmul_q8_0_i8_prepacked_f32`,
   `matmul_q8_0_i8_mmq_tile_f32`, `DSparkMixArgs::normalize_taps`).
   **J: DELETE** — a test that cannot compile is a lying artifact; coverage for the
   surviving APIs lives in the registered `test_q8_tiled` / `test_quant_coverage` /
   `test_batch_invariance`.
3. `tests/ops/test_batch_invariance.cpp` (registered) failed to compile at `main`:
   most-vexing-parse `std::vector<float> single1_out(std::size_t(rows));`. **J: FIX**
   — parenthesize. This proves the CMake-registered test set was never fully built
   even on the Windows side; flagged for the next GPU-machine build.
4. `AMTP` upgraded from discard to wire (see Class C exceptions).

### Confirmed-live features (Prosecutor's challenge rejected)
`fate_prefetch_` (12 call sites), `saki_observe`/`edge0_observe` (13 sites each, now
with consumers), `mmdm_` (writes a real decision log), `d2moe_` (zeroes routed counts),
`bevy_` (skips prefetch), `hot_set_k_`/`adaptive_hot_set_hook` (real eviction
protection), `expertcache_` (residency feeds AcceptMoE top-K), `select_kv_bits`
chain (TaSQ/INT2OptR/DualQK/KV4RL/ReadKV/E8Lattice/ResidualQuant/DisaggQuant → real KV
format), `select_topk` chain (WIDE/AcceptMoE/Elbow → real routing change),
`select_expert_placement` chain (ATSInfer/HybriMoE/Fiddler → real prefetch skip),
`effective_attn_window` (HiSparse/LongCat → real window), `should_run_audit`,
`use_deterministic_reduce`.

---

## Part 3 — Verification results and limits (stated honestly)

**Executed in this sandbox (host-only, GCC 12):**
- Full syntax/semantic compile sweep over every host TU — **83/83 OK, 0 FAIL**
  (86 `.cpp` TUs minus the 3 orphan test files deleted as Class F-2), using the
  declaration-only HIP stub `tools/hostbuild/hip/hip_runtime.h` (**not** an
  implementation — nothing links against it) and the vendored Vulkan headers.
- Link + run of the host test binaries:
  - `test_tokenizer_fast_path`: **18/18 synthetic texts bit-exact** (real-GGUF branch
    honestly reports fixture absence and skips).
  - `test_tokenizer`, `test_gguf`: PASS (real-GGUF cases skip without the fixture).
  - `test_unicode`: PASS. `test_jinja`: 110/110. `test_chat_template`: 200/200.
  - `test_riscv`: 7/7. `test_mapped_file`: PASS.
- `scripts/vulkan_logic_check.py`: **ALL OK**.

**Net diff:** `gguf_runtime_impl.h` −3,192 lines (≈29,966 → 26,936); 3 orphan tests
deleted; docs re-aligned.

**Not verified here and NOT claimed:** HIP/Vulkan kernel execution, Windows MSVC build,
real-GGUF model runs (`ROCMINFER_TEST_GGUF` fixtures), GPU benchmark effects of the
prefetch wiring, O-01 and O-04 fixtures, GPU-side A/B of the gated paths. The
registered `test_batch_invariance` compile fix means the Windows build tree should be
rebuilt end-to-end on the GPU machine.

**Bit-exactness:** the default (all env gates off) code path is untouched by
construction — every change is behind an existing `ROCMINFER_RDNA2_*` gate or is a
deletion of unreachable code. Deletions cannot change behavior; the wired hints
(prefetch / eviction protection / draft-chain length) are the only behavior deltas,
they are gated and default-off, and none of them touches a numerical kernel input.

