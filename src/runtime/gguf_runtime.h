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
    // Push device-side routing histograms to the counts sink (finalize time only).
    void flush_adaptive_route_counts();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rocminfer
