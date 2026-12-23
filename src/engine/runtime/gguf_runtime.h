#pragma once
#include "engine/engine.h"
#include "engine/artifact/gguf.h"
#include "engine/core/device.h"
#include "engine/core/trace.h"
#include "engine/text/gguf_tokenizer.h"

#include <memory>
#include <string>
#include <vector>

namespace rocminfer::engine {

// Streaming GGUF runtime for the standard llama.cpp architectures: qwen3moe, deepseek2,
// deepseek41, qwen4exp and laguna. Weights stay in the memory-mapped GGUF files (no host copy); a bounded device tile
// cache holds pinned hot dense tensors plus an LRU pool, and everything else streams through a
// small pinned staging ring. The engine selects this path for any architecture other than the
// dense qwen35 PTQ1_0 recipe.
class GenericRuntime {
public:
    GenericRuntime(EngineOptions options, const Device& device, Stream& stream, Trace& trace,
                   const artifact::GgufFile& gguf);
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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rocminfer::engine
