#pragma once
#include "artifact/gguf.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// GGUF tokenizer frontend: vocabulary, special tokens, byte fallback and
// byte-level BPE. Pure host code - it never touches the GPU.
namespace rocminfer::text {

struct TokenizerError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class GgufTokenizer {
public:
    explicit GgufTokenizer(const artifact::GgufFile& gguf);

    // Splits special tokens out of the input, pre-tokenizes and merges.
    [[nodiscard]] std::vector<int> encode(std::string_view text) const;
    [[nodiscard]] std::string decode(const std::vector<int>& ids,
                                     bool skip_special = false) const;

    [[nodiscard]] std::size_t vocab_size() const noexcept { return tokens_.size(); }
    [[nodiscard]] int bos_token_id() const noexcept { return bos_id_; }
    [[nodiscard]] int eos_token_id() const noexcept { return eos_id_; }
    [[nodiscard]] int pad_token_id() const noexcept { return pad_id_; }
    [[nodiscard]] bool add_bos_token() const noexcept { return add_bos_; }
    [[nodiscard]] const std::string& pre() const noexcept { return pre_; }

private:
    // One pre-tokenized chunk of the input, as byte offsets [begin, end).
    struct Chunk {
        std::size_t begin;
        std::size_t end;
    };
    void split_chunks(std::string_view text, std::vector<Chunk>& out) const;
    // Exact llama-bpe (LLaMA 3) pre-tokenization over Unicode code points.
    void split_chunks_llama3(std::string_view text, std::vector<Chunk>& out) const;
    std::vector<int> encode_chunk(std::string_view bytes) const;
    bool is_special_id(int id) const;

    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<std::uint8_t> types_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::string, int> merge_rank_;
    // GPT-2 byte <-> printable-symbol maps, indexed by byte value.
    std::vector<std::string> byte_to_symbol_;
    std::unordered_map<std::string, std::uint8_t> symbol_to_byte_;
    // Special-token literal strings, longest first.
    std::vector<std::pair<std::string, int>> specials_;
    std::string pre_;
    int bos_id_ = -1, eos_id_ = -1, pad_id_ = -1, unk_id_ = -1;
    bool add_bos_ = false;
    bool byte_fallback_ = false;
};

}  // namespace rocminfer::text
