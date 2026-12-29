#pragma once
#include "artifact/gguf.h"
#include "text/engine_jinja.h"
#include "text/tokenizer.h"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocminfer::text {

class GgufTokenizer {
public:
    explicit GgufTokenizer(const artifact::GgufFile& gguf);

    [[nodiscard]] std::vector<int> encode(std::string_view text) const;
    [[nodiscard]] std::string decode(const std::vector<int>& ids,
                                     bool skip_special = false) const;
    // Decode a single token without allocating a vector wrapper. Used by the
    // streaming SSE path (serve.cpp on_token callback) where per-token vector
    // construction was the dominant allocation cost. The result is appended to
    // `out` to avoid a per-call string allocation.
    void decode_single(int id, bool skip_special, std::string& out) const;
    [[nodiscard]] std::string render_chat(std::string_view user_text,
                                          std::string_view system_text = {},
                                          bool enable_thinking = false) const;
    // One conversation turn (role: system | user | assistant | tool).
    struct ChatTurn {
        std::string role;
        std::string content;
    };
    // Multi-turn rendering: every turn is passed to the model's chat template in
    // order, with a generation prompt appended.
    [[nodiscard]] std::string render_chat_turns(const std::vector<ChatTurn>& turns,
                                               bool enable_thinking = false) const;
    [[nodiscard]] std::size_t public_token_count() const noexcept { return public_tokens_; }
    [[nodiscard]] std::size_t vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] int eos_token_id() const noexcept { return eos_id_; }
    [[nodiscard]] int eot_token_id() const noexcept { return eot_id_; }
    [[nodiscard]] int pad_token_id() const noexcept { return pad_id_; }
    [[nodiscard]] int bos_token_id() const noexcept { return bos_id_; }
    [[nodiscard]] bool add_bos_token() const noexcept { return add_bos_; }
    [[nodiscard]] const std::string& chat_template() const noexcept { return chat_template_; }
    // Replace the GGUF-provided template with a validated external Jinja template.
    void set_chat_template(std::string source);
    [[nodiscard]] const std::string& tokenizer_json() const noexcept { return tokenizer_json_; }
    [[nodiscard]] const std::string& tokenizer_config_json() const noexcept {
        return tokenizer_config_json_;
    }
    [[nodiscard]] bool is_valid_token(int id) const noexcept {
        return id >= 0 && static_cast<std::size_t>(id) < public_tokens_;
    }

private:
    std::vector<int> encode_spm(std::string_view text) const;
    std::vector<int> encode_spm_plain(std::string_view text) const;
    std::string decode_spm(const std::vector<int>& ids, bool skip_special) const;
    std::vector<int> encode_gemma4(std::string_view text) const;
    void encode_gemma4_chunk(const std::string& chunk, std::vector<int>& out) const;
    std::string decode_gemma4(const std::vector<int>& ids, bool skip_special) const;

    std::string tokenizer_json_;
    std::string tokenizer_config_json_;
    std::string chat_template_;
    std::unique_ptr<rocminfer::text::Tokenizer> tokenizer_;
    mutable std::unique_ptr<rocminfer::text::EngineJinjaTemplate> jinja_;
    std::size_t vocab_size_ = 0;
    std::size_t public_tokens_ = 0;
    int eos_id_ = -1, pad_id_ = -1, bos_id_ = -1, eot_id_ = -1;
    bool add_bos_ = false;
    std::string eos_token_;
    std::string bos_token_;
    std::string pad_token_;

    // SentencePiece ("llama") tokenizer state.
    bool spm_ = false;
    bool spm_add_space_prefix_ = true;
    int spm_unk_id_ = 0;
    std::vector<std::string> spm_tokens_;
    std::vector<float> spm_scores_;
    std::vector<std::uint64_t> spm_types_;
    std::unordered_map<std::string, int> spm_token_to_id_;
    std::array<int, 256> spm_byte_to_id_{};
    std::vector<std::pair<std::string, int>> spm_added_;

    // Gemma 4 ("gemma4") BPE with SPM-style U+2581 spaces and <0xXX> byte fallback.
    bool gemma4_ = false;
    int g4_unk_id_ = 3;
    std::vector<std::string> g4_tokens_;
    std::vector<std::uint64_t> g4_types_;
    std::unordered_map<std::string, int> g4_vocab_;
    std::unordered_map<std::string, int> g4_rank_; // left '\0' right -> merge rank
    std::array<int, 256> g4_byte_to_id_{};
    std::vector<std::pair<std::string, int>> g4_added_;
};

} // namespace rocminfer::text
