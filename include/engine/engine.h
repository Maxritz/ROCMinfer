#pragma once
#include "types.h"
#include "core/device.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rocminfer {

// One activation checkpoint emitted by a single-token (decode) forward, used by
// the harness for HARNESS_SPEC R15 first-divergence detection. Values are copied
// to host memory and converted to float before the callback is invoked.
struct CheckpointSample {
    std::string name;          // rmsnorm, q, k, v, rope_q, rope_k, kv_store_k, kv_store_v,
                                 // attention, o_proj, ffn_norm, ffn, logits, ...
    int layer = -1;            // transformer layer index; -1 for model-level tensors
    int position = -1;         // token position in the context
    int width = 0;             // number of float values
    std::vector<float> values;
};

struct EngineOptions {
    std::filesystem::path model_path; // direct GGUF path (no .ninfer conversion prerequisite)
    LinearPolicy linear_policy = LinearPolicy::A16Only;
    int max_context = 4096;
    // Prefill chunk. 0 selects the per-family auto default (see default_prefill_chunk():
    // qwen4exp 2048, others 1024). A positive value is used as-is.
    int prefill_chunk = 0;
    int lanes_per_row = 16; // 8 or 16, compile-time-stable row reduction width
    // Opt-in lossless greedy context-lookup speculative decoding: maximum draft tokens
    // verified per step (0 disables; 1..8 enabled). Default off preserves eager decode.
    int lookup_draft_tokens = 0;
    // Qwen4 embedded MTP block drafting: number of draft tokens verified per target pass
    // (0 disables; 1..7 enabled; default 0 = plain decode, measured faster on RDNA2:
    // warm Qwen4-35B 32-token story 49.8 tok/s tool off vs 45.5/38.2/38.6/33.2 at MTP 1/2/3/4).
    // Drafting runs the full MTP layer + shared head; opt in with ROCMINFER_RDNA2_MTP_TOKENS.
    int mtp_draft_tokens = 0;
    // Optional standalone MTP head GGUF for qwen35moe (qwen35moe-mtp.gguf); loaded
    // resident when present (or via ROCMINFER_RDNA2_MTP_FILE) and used when mtp_draft_tokens > 0.
    std::filesystem::path mtp_model_path;
    // Optional DFlash drafter GGUF (Laguna target; dflash.decoder_arch=laguna). When set,
    // target hidden states at the drafter's target_layers feed the drafter encoder and
    // block-diffusion draft/verify loop replaces context-lookup drafts. All target outputs
    // remain exact greedy because the target verifies every drafted token.
    std::filesystem::path dflash_model_path;
    // Maximum draft tokens per DFlash block (0 uses 3, the measured best verification width on
    // this RDNA2 path; 1..block_size-1 tunes the block trade-off).
    int dflash_draft_tokens = 0;
    // Multi-sequence DFlash drafting keeps only the leading draft prefix whose softmax
    // probability is at least this threshold (<=0 keeps every drafted token). Gating avoids
    // paying target verification rows for low-confidence drafts; measured best default 0.49
    // on the RDNA2 Laguna multi-sequence path. Single-sequence DFlash drafting is unchanged.
    float dflash_multi_min_prob = 0.49f;
    // Drafter confidence can collapse between rounds even above the absolute floor; require
    // each draft's top probability to be at least this fraction of the same sequence's previous
    // round leading draft probability (<=0 disables the relative-drop check). Default 0.75
    // rejected every low-confidence verification row on the measured 3x8 Laguna workload.
    float dflash_multi_min_rel_prob = 0.75f;
    // Runtime requantization of dense weights to a smaller stored format at load time
    // (0 = off, the default; the as-stored contract is otherwise preserved). 4, 8 and 16
    // select the target width (4 -> Q4_0, 8 -> Q8_0, 16 -> F16); a tensor is converted only
    // when its stored format is larger than the target. Lossy and opt-in: Q4_0 targets
    // measure 6-8% RMS on random data, and the value of 2 (Q2_0) is rejected until its
    // encoder exists. Other values throw.
    int requant_bits = 0;
    // Bounded device VRAM weight-tile cache for the streaming GGUF runtime (MiB). 0 selects the
    // automatic budget (device total minus a 2 GiB workspace/driver reserve); pinned dense weights
    // and a heat-aware routed-expert pool share this fixed budget. The rest streams through a
    // small staging ring.
    std::uint64_t vram_weight_cache_mib = 0;
    // Bounded private host RAM cache for streaming experts (MiB; 0 selects an automatic budget:
    // available physical RAM minus an 8 GiB reserve, capped at 18 GiB and by the total expert
    // payload). Slots live in 16-slot pinned host slabs allocated lazily, so the process pins
    // only the slabs it actually touches and avoids per-slot WDDM 4 MiB rounding overhead.
    std::uint64_t host_expert_cache_mib = 0;
    // Optional per-query expert planning budget in seconds (0 disables, the default). Loading
    // predicted experts before decode measured slower than on-demand loading with pinned decode
    // hot slots and a decode-only profile, so opt in only for benchmarking that policy.
    double query_plan_seconds = 0.0;
    // Per-purpose persistent JSON routing profile. Empty uses
    // %LOCALAPPDATA%/infer-rdna2/expert_profiles/<arch>_<model>_<purpose>.json. Loaded at startup
    // to size layer quotas / seed routing heat and updated (decayed + this run's routes) after
    // every generation.
    std::filesystem::path expert_profile_path;
    std::string expert_profile_purpose = "chat";
    // Opt-in multi-sequence generation slots. 1 keeps the existing single-sequence engine
    // unchanged; >1 initializes one shared bounded 4 KiB paged KV pool with per-(sequence, layer)
    // tables (Laguna and Qwen4 generic runtimes; Qwen4 also carries per-sequence GDN/PLE state)
    // for generate_multi_tokens. Laguna batches greedy speculative verification for
    // lookup_draft_tokens or dflash_model_path (per-sequence DFlash draft caches and confidence
    // gating); Qwen4 uses plain greedy batched decode.
    int max_sequences = 1;
    // Opt-in Qwen4 multi-sequence state offload: keep per-sequence GDN conv/recurrent states in
    // pinned host memory and stream one layer at a time through double-buffered per-sequence
    // device scratch on an async copy stream, overlapping next-layer H2D and current-layer D2H
    // with compute. Trades state-transfer traffic for much lower device KV/state memory while
    // preserving bit-exact state values and token IDs. Default false.
    bool offload_multi_sequence_state = false;
    // Optional decode checkpoint hook (HARNESS_SPEC R15 first-divergence).
    // Invoked in execution order for single-token forwards only, so it stays off
    // the prefill path. Empty disables capture.
    std::function<void(const CheckpointSample&)> on_checkpoint;
    TraceOptions trace;
};

// One conversation turn for multi-turn chat rendering (role: system | user |
// assistant | tool).
struct ChatTurn {
    std::string role;
    std::string content;
};

struct GenerationOptions {
    int max_new_tokens = 32;
    bool use_chat_template = true;
    bool enable_thinking = false;
    std::string system_prompt;
    // Empty uses the tokenizer's release EOS (<|im_end|>) plus <|endoftext|>.
    std::vector<int> stop_token_ids;
    // Ids-only callers (benchmarks, token-level tools) can skip the UTF-8 text
    // reconstruction of GenerationResult::text, which throws when arbitrary token
    // sequences do not form valid UTF-8.
    bool skip_text_decode = false;
    // Called with each token id as it is committed (streaming output). Runs on the
    // generating thread; empty disables it.
    std::function<void(int)> on_token;
    // Sampling parameters. temperature=0 (default) = greedy/argmax, the
    // original behavior. temperature>0 enables stochastic sampling: logits are
    // divided by temperature, then top_k and top_p (nucleus) filtering apply,
    // then a token is drawn from the resulting distribution. top_k=0 means no
    // top-k limit; top_p=1.0 means no nucleus cutoff.
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    // RNG seed for reproducible sampling. 0 = nondeterministic (seeded from clock).
    std::uint64_t seed = 0;
};

struct GenerationResult {
    std::vector<int> prompt_token_ids;
    std::vector<int> output_token_ids;
    std::string text;
    double prepare_seconds = 0.0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    double total_seconds = 0.0;
    int prefill_tokens = 0;
    int decode_tokens = 0;
    // Output tokens produced by the decode phase: decode_tokens minus the first
    // token, which prefill's head already produced. Zero when the generation ends
    // after prefill's token (max_new_tokens == 1, stop token, or full context), in
    // which case decode_seconds is also zero.
    int decode_generated_tokens = 0;
    bool hit_stop = false;
};

class Rdna2Engine {
public:
    explicit Rdna2Engine(EngineOptions options);
    ~Rdna2Engine();
    Rdna2Engine(const Rdna2Engine&) = delete;
    Rdna2Engine& operator=(const Rdna2Engine&) = delete;

    [[nodiscard]] const DeviceFacts& facts() const;
    [[nodiscard]] std::string startup_report() const;

    [[nodiscard]] std::vector<int> tokenize(std::string_view text) const;
    [[nodiscard]] std::string decode(const std::vector<int>& ids,
                                     bool skip_special = true) const;
    // Decode a single token ID and append to `out`. Avoids the per-call
    // vector allocation in streaming SSE paths.
    void decode_single(int id, bool skip_special, std::string& out) const;
    [[nodiscard]] std::string render_chat(std::string_view user_text,
                                          std::string_view system_text = {},
                                          bool enable_thinking = false) const;
    // Multi-turn rendering: all turns in order, then the template's generation prompt.
    [[nodiscard]] std::string render_chat(const std::vector<ChatTurn>& turns,
                                          bool enable_thinking = false) const;
    [[nodiscard]] std::size_t public_token_count() const noexcept;
    [[nodiscard]] int eos_token_id() const noexcept;

    [[nodiscard]] GenerationResult generate_text(std::string_view prompt,
                                                 const GenerationOptions& options);
    [[nodiscard]] GenerationResult generate_tokens(std::vector<int> prompt_token_ids,
                                                   const GenerationOptions& options);
    // Multi-sequence greedy generation sharing one bounded paged KV pool with per-(sequence,
    // layer) page tables. Requires EngineOptions::max_sequences >= prompts.size() and a generic
    // runtime architecture that implements the shared paged path (Laguna or Qwen4; both batch
    // prefill tile/token rows and decode rows across active sequences). All sequences share the
    // model weights/expert cache; Laguna may verify per-sequence lookup/DFlash drafts in one
    // batched target forward while preserving exact greedy outputs. Results follow the input
    // prompt/options order.
    [[nodiscard]] std::vector<GenerationResult> generate_multi_tokens(
        const std::vector<std::vector<int>>& prompt_token_ids,
        const std::vector<GenerationOptions>& options);
    // Causal log-probabilities log p(tokens[i] | tokens[0..i)) for i in [first_target, N).
    [[nodiscard]] std::vector<float> score_tokens(const std::vector<int>& tokens,
                                                  int first_target);
    // Causal full-vocabulary logits over the public token domain for the same targets as
    // score_tokens: row r predicts tokens[first_target + r] from tokens[0..first_target+r-1].
    // Layout is [rows][public_token_count()].
    [[nodiscard]] std::vector<float> score_logits(const std::vector<int>& tokens,
                                                  int first_target);
    void reset_state();
    void write_trace();
    // Finalize the adaptive profile (routing counts, reward, sidecar files) to `path`.
    // Uses the live engine's observer and routing counters; no throwaway engine.
    void write_adaptive(const std::string& path);
    void set_adaptive_perf(double prefill_tok_s, double decode_tok_s);
    // Inner-loop autotune (arXiv:2602.14759): runs a calibration prompt through
    // several (start, end, R) loop configs, rejects diverging ones, and selects
    // the config with the most logit refinement. Also triggered automatically on
    // the first generate_tokens call when ROCMINFER_RDNA2_LOOP_AUTOTUNE=1.
    struct AutotuneResult { int r = -1, start = -1, end = -1; double score = -1; bool diverged = false; };
    AutotuneResult autotune_inner_loop(const std::vector<int>& calib_ids);
    // Set the inner-loop config programmatically (R=0 disables, start/end are
    // layer indices, default regularization is uniform).
    void set_inner_loop(int r, int start, int end);
    // Recursive Self-Aggregation (arXiv:2509.26626): test-time scaling that
    // generates a population of N candidate completions, then iteratively
    // recombines subsets by prompting the model to aggregate them into improved
    // solutions. Needs no training — pure engine-layer orchestration. Returns
    // the best solution after K aggregation rounds.
    GenerationResult recursive_self_aggregation(
        std::string_view prompt, const GenerationOptions& options,
        int population_n = 4, int rounds = 2);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rocminfer
