# Host test harness

Runs the CMake-registered test suite on a machine **without ROCm/HIP**, using
GCC and the repo's CPU backend. It exists to catch host-side regressions
(tokenizer, GGUF parsing, chat templates, grammar, trace schema, MoE streaming
policy, trellis decode, ...) quickly and to prove that committed code links and
runs — it is **not** a GPU validation and must never be presented as one.

## Usage

```sh
bash tools/hostbuild/run_host_tests.sh
```

Environment used for every test binary:

- `ROCMINFER_CPU_BACKEND=1` — Device/Stream/Event bypass HIP; device buffers are
  host memory (see `src/core/device.cpp`).
- `ROCMINFER_TEST_GGUF=artifacts/fixtures/synthetic_gpt2.gguf` — synthetic GGUF
  v3 fixture (gpt2 BPE vocab, one F32 tensor) built by
  `tools/hostbuild/make_gguf_fixture.py`.

Binaries are cached in `/tmp/hostbin`; delete one (or the directory) to force a
rebuild after editing sources.

## Files

- `run_host_tests.sh` — builds and runs every target. Targets whose semantics
  are device-kernel dispatch live in `src/ops/ggml_ops.hip` (a `.hip` TU, not
  host-buildable) or require real HIP calls; those are listed as **GPU-ONLY**
  and must be run on a ROCm machine. They are reported, never silently skipped.
- `hip/hip_runtime.h` — minimal `hip/*` header stand-in (declarations only).
- `hip/hip_stubs.cpp` — HIP symbol definitions for host linking. Under
  `ROCMINFER_CPU_BACKEND=1` the memory entries (`hipMemset*`, `hipMemcpy*`)
  perform the real host-memory operation — exactly what HIP does for
  host-resident buffers — because that is the CPU-backend contract. Everything
  that genuinely needs a device throws.
- `hip/trace_probe_host.cpp` — host replacements for the trace-floor probes
  declared in `src/core/trace_slot.h` (defined device-side in
  `src/core/trace_probe.hip`).
- `hip/ops_gpu_stubs.cpp` — link-side replacements for the grouped-MoE
  dispatch entry points in `src/ops/ggml_ops.hip`. The moe test binary links
  the whole moe library, whose executor references these symbols even though
  the exercised paths (layout, residency, group planning, logical cache,
  tiered-cache policy) are host-side. If a test ever reaches one, it throws.
- `make_gguf_fixture.py` — writes the synthetic GGUF fixture.

None of these files is part of any CMake target; nothing here ships in the
library, and no test's semantics are stubbed — numeric GPU paths either run
(ROCm machine) or are reported GPU-ONLY.
