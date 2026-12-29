# Qwen MoE placement on small-VRAM GPUs — external evidence and ROCmInfer work

## Why Qwen needs per-model tuning

Qwen MoE performance is unusually sensitive to where expert weights live. A
model can fit by placing some experts/layers in host RAM while keeping shared
layers, attention, and other tensors on the GPU, but the resulting speed depends
on CPU memory bandwidth, PCIe transfer, cache hit rate, prompt batch size,
context, quantization, and competing GPU/RAM use. “It loaded” is not evidence
that the placement is fast or that long-context memory remains safe.

In current llama.cpp documentation, `--n-cpu-moe N` means the MoE weights for
the first N layers stay on the CPU; it is not a direct count of experts.
`--cpu-moe` keeps all MoE weights on the CPU. `--fit` adjusts unspecified
options to fit device memory, and the MoE-specific `--moe-cache-fit` chooses
MoE cache-related settings using free memory and CPU capabilities. Exact option
behavior depends on the llama.cpp version and should be checked against the
binary being tested. See the [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
and [argument definitions](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp).

## External figures supplied for this project

The following numbers were supplied in the project conversation as published
results from different PCs; ROCmInfer did not run these tests:

| Reported setup | Reported decode | Scope/caution |
|---|---:|---|
| Qwen4, `--n-cpu-moe 40` | ~20 tok/s | Reported as all expert layers in host RAM |
| Qwen4, `--n-cpu-moe 36` | ~22 tok/s | Reported as the best placement on that PC |
| Qwen4, `--n-cpu-moe 34` | ~23 down to ~5 tok/s | Highly variable; likely near a memory/placement cliff, but cause is not established by the supplied summary |
| RTX 3070 laptop expert-cache tests | ~31–41 tok/s | Different quant, cache, prompt, context, and implementation may be involved |
| GTX 1070 comparisons | slower in each cited run | Not a controlled comparison to the RTX 3070 or ROCmInfer |

The original links, exact GPU/CPU/RAM/drive specifications, model quant and
shard layout, llama.cpp commit, context, prompt, run count, and cache state
were not included with those figures. They are useful motivation, not
reproducible baselines. A separate published 8 GB Qwen4-35B-A3B report measured
different values on an RX 5700 XT with 16 GB RAM and a Vulkan llama.cpp build;
its results also show strong sensitivity to expert placement and CPU thread
count ([test setup and results](https://kextcache.com/qwen-4-local/)). Do not
combine the reports into one benchmark table.

## Memory monitoring: useful signal, not a diagnosis by itself

Windows reports dedicated GPU memory and shared system memory as different
memory categories. A rise in shared GPU memory while dedicated memory is near
its budget can be a warning that workloads are leaning on system memory, but
Task Manager’s shared-memory number is not by itself proof that this model’s
weights spilled or that it caused a slowdown. Correlate it with process/GPU
telemetry, system available RAM, page faults and SSD reads, cache hit/miss
counters, and tokens/s. Microsoft documents the WDDM shared-system-memory
accounting in [Calculating Graphics Memory](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/calculating-graphics-memory).

NVIDIA’s **CUDA - Sysmem Fallback Policy / Prefer No Sysmem Fallback** is an
NVIDIA CUDA driver setting. NVIDIA documents it as a way to prefer an error
over slower fallback in the CUDA cases it describes
([NVIDIA support note](https://nvidia.custhelp.com/app/answers/detail/a_id/5490/kw/GeForce%20NOW%20for%20Mac/related/1)). It is not a ROCm setting and must not be presented as a fix or safety switch for the AMD RX 6700 XT. On the ROCmInfer machine, control placement and memory budgets in the application and validate telemetry directly.

## ROCmInfer test plan for Qwen placement

For each Qwen MoE model/quant, choose one fixed prompt/token-ID set and test a
small placement matrix. On the RX 6700 XT, check GPU idleness before every
workload and run one GPU process at a time. Record the complete model/shard
identity, context, KV format, VRAM and host-cache budgets, prefill/decode
tokens/s, generated token IDs, peak dedicated/shared GPU memory, process
working set/private bytes, SSD read rate, expert-cache hits/misses/bytes, and
warm/cold state. Use repeated interleaved cases rather than inferring a best
point from one run.

Prioritize these Qwen-specific questions:

1. Which expert-placement/cache quota maximizes decode without causing
   page-cache churn or crossing the VRAM safety margin?
2. Does prefill need a different expert placement/batch size than decode?
3. Does host expert caching reduce repeated SSD reads, and are cache hits
   reflected in a faster warm run?
4. As context grows, do KV/workspace allocations displace useful expert
   residency or push process RAM above the configured bound?
5. Are shared GPU memory growth and performance drops correlated, or merely
   concurrent? Keep that conclusion evidence-based.

Do not transfer llama.cpp’s `--n-cpu-moe` values directly to ROCmInfer; the
placement mechanisms differ. Translate the useful principle—measured expert
residency and cache balance—into ROCmInfer’s own explicit, bounded cache policy.
No GPU-side claim in this note is validated by the CPU-only test suite.
