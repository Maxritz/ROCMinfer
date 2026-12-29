# Local benchmark and trace evidence

- `benchmarks/` contains benchmark runs and experiment output directories.
- `traces/` contains JSONL runtime traces and model-diagnostic/context logs.
- `benchmarks/RESULTS_2026-12-29.md` summarizes the 45-model screening run;
  its CSV and per-model logs are kept beside it.

These artifacts were moved out of the repository root without changing their
contents. Some traces are large; inspect individual metadata and associated
logs before comparing results. A trace is not a benchmark result by itself.
Do not regenerate GPU artifacts unless the GPU is confirmed idle and only one
GPU workload will run at a time.

New output from the repository benchmark scripts defaults to
`artifacts/benchmarks/`.
