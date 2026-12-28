#pragma once
#include "engine/engine.h"
#include "artifact/gguf.h"
#include "core/device.h"
#include "core/trace.h"
#include "text/gguf_tokenizer.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rocminfer {

// Streaming GGUF runtime for the standard llama.cpp architectures: qwen3moe, deepseek2,
// deepseek41, qwen4exp and laguna. Weights stay in the memory-mapped GGUF files (no host copy); a bounded device tile
// cache holds pinned hot dense tensors plus an LRU pool, and everything else streams through a
// small pinned staging ring. The engine selects this path for any architecture other than the
// dense qwen35 PTQ1_0 recipe.
class GenericRuntime {
public:
    GenericRuntime(EngineOptions options, const Device& device, Stream& stream, Trace& trace,
                   const rocminfer::artifact::GgufFile& gguf);
    ~GenericRuntime();

    GenericRuntime(const GenericRuntime&) = delete;
    GenericRuntime& operator=(const GenericRuntime&) = delete;

    [[nodiscard]] const text::GgufTokenizer& tokenizer() const;
    [[nodiscard]] const std::string& architecture() const;
    [[nodiscard]] std::string startup_report() const;

    [[nodiscard]] GenerationResult generate_tokens(std::vector<int> prompt_ids,
                                                   const GenerationOptions& go);
    [[nodiscard]] std::vector<GenerationResult> generate_multi_tokens(
        const std::vector<std::vector<int>>& prompts,
        const std::vector<GenerationOptions>& options);
    [[nodiscard]] std::vector<float> score_tokens(const std::vector<int>& tokens,
                                                  int first_target);
    [[nodiscard]] std::vector<float> score_logits(const std::vector<int>& tokens,
                                                  int first_target);
    void reset_state();
    void write_metadata();
    void set_moe_route_observer(std::function<void(int, const int*, const float*, int)> hook);
    void set_moe_expert_priority(std::function<int(int, int)> hook);
    void set_moe_route_counts_sink(std::function<void(int, const std::uint32_t*, int)> hook);
    // Mira per-layer hot-set (arXiv:2609.38090): the callback returns the top-K
    // expert IDs for a given layer by observed routing frequency. The runtime
    // calls it periodically (env-gated ROCMINFER_RDNA2_HOT_SET=K) and marks those
    // experts non-evictable via TieredWeightCache::set_protected(). Protection
    // only prevents eviction of already-resident experts; it cannot change output.
    void set_hot_set_callback(std::function<std::vector<int>(int, int)> hook);
    // AIRS error reporting: the runtime calls this from NaN/overflow detection
    // points and allocation/route failures. ErrorClass is passed as int to avoid
    // a header dependency. Returns the signature_id (empty when no adaptive engine).
    void set_error_callback(std::function<std::string(int, const std::string&, int, int)> hook);
    // Inference boundary hook: called at generate_tokens start/end with cache
    // VRAM/host usage so the adaptive engine can publish events and sync URIM.
    void set_inference_callback(std::function<void(bool, std::uint64_t, std::uint64_t)> hook);
    // IVAC correctness hook: called from device-vs-host MoE comparison with the
    // two output vectors. Returns max error, or -1 when no adaptive engine.
    void set_ivac_callback(std::function<double(int, const float*, const float*, std::size_t)> hook);
    // Inner-loop autotune (arXiv:2602.14759): runs a calibration prompt with
    // several (start, end, R) configs, rejects diverging ones, and selects the
    // config with the most logit refinement. Returns {R, start, end, score}
    // or {-1, ...} when no config improved.
    struct AutotuneResult { int r = -1, start = -1, end = -1; double score = -1; bool diverged = false; };
    AutotuneResult autotune_inner_loop(const std::vector<int>& calib_ids);
    // Set the inner-loop config programmatically (R=0 disables).
    void set_inner_loop(int r, int start, int end);
    // Total layer count for the active model family (for loop config planning).
    int total_layers() const;
    // Push device-side routing histograms to the counts sink (finalize time only).
    void flush_adaptive_route_counts();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rocminfer
