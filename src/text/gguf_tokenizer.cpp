#include "text/gguf_tokenizer.h"
#include "text/deepseek_v41_template.inc"
#include "text/tokenizer_patterns.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace rocminfer::text {
namespace {

using artifact::GgufError;
using artifact::GgufValue;
using artifact::GgufValueType;

void append_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (const unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
}

std::size_t utf8_char_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

bool ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

int parse_hex_byte(std::string_view s) {
    if (s.size() < 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return -1;
    int v = 0;
    for (int i = 3; i < 5; ++i) {
        char c = s[static_cast<std::size_t>(i)];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    return v;
}

struct SpmBigram {
    struct Comparator {
        bool operator()(const SpmBigram& l, const SpmBigram& r) const {
            return (l.score < r.score) || (l.score == r.score && l.left > r.left);
        }
    };
    int left = 0;
    int right = 0;
    float score = 0.0f;
    std::size_t size = 0;
};

struct SpmSymbol {
    int prev = -1;
    int next = -1;
    std::size_t off = 0;
    std::size_t len = 0;
};

} // namespace

GgufTokenizer::GgufTokenizer(const artifact::GgufFile& gguf) {
    const auto& model = gguf.value("tokenizer.ggml.model").require_string("tokenizer.ggml.model");
    if (model != "gpt2" && model != "llama" && model != "gemma4")
        throw GgufError("unsupported GGUF tokenizer model '" + model + "' (expected gpt2)");
    const bool is_spm = model == "llama";
    const auto& tokens =
        gguf.value("tokenizer.ggml.tokens").require_strings("tokenizer.ggml.tokens");
    vocab_size_ = tokens.size();
    if (vocab_size_ == 0) throw GgufError("tokenizer has no tokens");
    // llama.cpp and some GGUF converters omit tokenizer.ggml.token_type; derive the special
    // control/byte rows from the token strings (matching Gemma 4's exported vocabulary) so
    // draft models converted without it still load and tokenize.
    std::vector<std::uint64_t> synthesized_types;
    const std::vector<std::uint64_t>* types_ptr = nullptr;
    if (gguf.contains("tokenizer.ggml.token_type")) {
        types_ptr = &gguf.value("tokenizer.ggml.token_type")
                         .require_ints("tokenizer.ggml.token_type");
        if (types_ptr->size() != tokens.size())
            throw GgufError("token count and token type count differ");
    } else {
        auto hex_char = [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                   (c >= 'A' && c <= 'F');
        };
        synthesized_types.assign(tokens.size(), 1u);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const std::string& t = tokens[i];
            if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' &&
                t[5] == '>' && hex_char(t[3]) && hex_char(t[4])) {
                synthesized_types[i] = 6;
                continue;
            }
            if (model == "gemma4") {
                if (t == "<pad>" || t == "<bos>" || t == "<unk>" || t == "<mask>" ||
                    t == "<|tool>" || t == "<tool|>" || t == "<|think|>" ||
                    t == "<|turn>" || t == "<turn|>" || t == "<|image>" ||
                    t == "<|audio>" || t == "<|image|>" || t == "<|audio|>" ||
                    t == "<image|>" || t == "<audio|>" || t == "<|video|>") {
                    synthesized_types[i] = 3;
                } else if (t == "<|tool_call>" || t == "<tool_call|>" ||
                           t == "<|tool_response>" || t == "<tool_response|>" ||
                           t == "<|\"|>" || t == "<|channel>" || t == "<channel|>") {
                    synthesized_types[i] = 4;
                }
            } else if (t == "<unk>") {
                synthesized_types[i] = 2;
            } else if (t == "<pad>" || t == "<bos>" || t == "<eos>" || t == "<mask>" ||
                       (t.size() > 3 && t.front() == '<' && t.back() == '>')) {
                synthesized_types[i] = 3;
            }
        }
        types_ptr = &synthesized_types;
    }
    const auto& types = *types_ptr;
    if (gguf.contains("tokenizer.chat_template")) {
        chat_template_ = gguf.value("tokenizer.chat_template")
                             .require_string("tokenizer.chat_template");
    } else if (gguf.contains("general.architecture") &&
               gguf.value("general.architecture").require_string("general.architecture") ==
                   "deepseek41") {
        // The DeepSeek-V4.1 GGUF carries no Jinja template; use the release's encoder
        // transcription embedded in the binary.
        chat_template_ = kDeepseek41ChatTemplate;
    }
    if (chat_template_.empty()) {
        // Small base/experimental GGUFs (tinyllama, Tiny-Moe) carry no chat template; use a
        // plain concatenation template so raw prompts still render.
        chat_template_ = "{% for message in messages %}{{ message['content'] }}{% endfor %}";
    }
    eos_id_ = static_cast<int>(
        gguf.value("tokenizer.ggml.eos_token_id").require_u64("tokenizer.ggml.eos_token_id"));
    auto optional_id = [&](const char* key, int fallback) -> int {
        if (!gguf.contains(key)) return fallback;
        return static_cast<int>(gguf.value(key).require_u64(key));
    };
    pad_id_ = optional_id("tokenizer.ggml.padding_token_id", eos_id_);
    bos_id_ = optional_id("tokenizer.ggml.bos_token_id", -1);
    eot_id_ = optional_id("tokenizer.ggml.eot_token_id", -1);
    add_bos_ = gguf.contains("tokenizer.ggml.add_bos_token")
                   ? gguf.value("tokenizer.ggml.add_bos_token")
                         .require_bool("tokenizer.ggml.add_bos_token")
                   : is_spm;
    auto token_text = [&](int id) -> std::string {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens.size()) return {};
        return tokens[static_cast<std::size_t>(id)];
    };
    eos_token_ = token_text(eos_id_);
    pad_token_ = token_text(pad_id_);
    bos_token_ = token_text(bos_id_);

    // Trailing GGUF token type 5 entries are padding rows appended by llama.cpp exporters and stay
    // outside the public tokenizer domain, exactly as in the release's transform.
    std::size_t public_count = tokens.size();
    while (public_count > 0 && types[public_count - 1] == 5) --public_count;
    if (public_count == 0) throw GgufError("tokenizer has no public tokens");
    public_tokens_ = public_count;

    if (model == "gemma4") {
        gemma4_ = true;
        g4_tokens_ = tokens;
        g4_types_ = types;
        g4_unk_id_ = optional_id("tokenizer.ggml.unknown_token_id", 3);
        g4_byte_to_id_.fill(-1);
        g4_vocab_.reserve(tokens.size() * 2);
        g4_added_.reserve(64);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            g4_vocab_.emplace(tokens[i], static_cast<int>(i));
            const int b = parse_hex_byte(tokens[i]);
            if (b >= 0 && g4_byte_to_id_[static_cast<std::size_t>(b)] < 0)
                g4_byte_to_id_[static_cast<std::size_t>(b)] = static_cast<int>(i);
            const std::uint64_t ty = i < g4_types_.size() ? g4_types_[i] : 1;
            if (ty == 3 || ty == 4) g4_added_.emplace_back(tokens[i], static_cast<int>(i));
        }
        std::sort(g4_added_.begin(), g4_added_.end(), [](const auto& a, const auto& b) {
            if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
            return a.second < b.second;
        });
        const auto& merges =
            gguf.value("tokenizer.ggml.merges").require_strings("tokenizer.ggml.merges");
        g4_rank_.reserve(merges.size() * 2);
        for (std::size_t i = 0; i < merges.size(); ++i) {
            const std::string& w = merges[i];
            const std::size_t sep = w.size() > 1 ? w.find(' ', 1) : std::string::npos;
            std::string key;
            if (sep == std::string::npos) {
                key = w;
                key.push_back('\0');
            } else {
                key.reserve(w.size());
                key.append(w, 0, sep);
                key.push_back('\0');
                key.append(w, sep + 1, std::string::npos);
            }
            g4_rank_.emplace(std::move(key), static_cast<int>(i));
        }
        return;
    }

    if (is_spm) {
        spm_ = true;
        spm_add_space_prefix_ = gguf.contains("tokenizer.ggml.add_space_prefix")
                                    ? gguf.value("tokenizer.ggml.add_space_prefix")
                                          .require_bool("tokenizer.ggml.add_space_prefix")
                                    : true;
        spm_unk_id_ = optional_id("tokenizer.ggml.unknown_token_id", 0);
        spm_tokens_ = tokens;
        spm_types_ = types;
        spm_scores_.assign(spm_tokens_.size(), 0.0f);
        if (gguf.contains("tokenizer.ggml.scores")) {
            const GgufValue& sv = gguf.value("tokenizer.ggml.scores");
            if (sv.array_element == GgufValueType::Float32 ||
                sv.array_element == GgufValueType::Float64) {
                const auto& f = sv.require_floats("tokenizer.ggml.scores");
                for (std::size_t i = 0; i < spm_scores_.size() && i < f.size(); ++i)
                    spm_scores_[i] = static_cast<float>(f[i]);
            } else {
                const auto& iv = sv.require_ints("tokenizer.ggml.scores");
                for (std::size_t i = 0; i < spm_scores_.size() && i < iv.size(); ++i)
                    spm_scores_[i] = static_cast<float>(static_cast<std::int64_t>(iv[i]));
            }
        }
        spm_token_to_id_.reserve(spm_tokens_.size() * 2);
        spm_byte_to_id_.fill(-1);
        for (std::size_t i = 0; i < spm_tokens_.size(); ++i) {
            const std::string& tok = spm_tokens_[i];
            if (!tok.empty()) spm_token_to_id_[tok] = static_cast<int>(i);
            if (i < spm_types_.size()) {
                const std::uint64_t ty = spm_types_[i];
                if (ty == 3 || ty == 4) spm_added_.emplace_back(tok, static_cast<int>(i));
            }
            if (i < spm_types_.size() && spm_types_[i] == 6) {
                const int b = parse_hex_byte(tok);
                if (b >= 0 && spm_byte_to_id_[static_cast<std::size_t>(b)] < 0)
                    spm_byte_to_id_[static_cast<std::size_t>(b)] = static_cast<int>(i);
            }
        }
        // Some exports omit the BYTE type and rely on the "<0xNN>" token spelling.
        for (std::size_t i = 0; i < spm_tokens_.size(); ++i) {
            const int b = parse_hex_byte(spm_tokens_[i]);
            if (b >= 0 && spm_byte_to_id_[static_cast<std::size_t>(b)] < 0)
                spm_byte_to_id_[static_cast<std::size_t>(b)] = static_cast<int>(i);
        }
        std::sort(spm_added_.begin(), spm_added_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        return;
    }

    const auto& pre = gguf.value("tokenizer.ggml.pre").require_string("tokenizer.ggml.pre");
    const bool no_nfc_pre = pre == "laguna" || pre == "inkling2" || pre == "k2-horizon";
    const bool ignore_merges_pre = pre == "inkling2";
    std::string_view split_pattern;
    if (pre == "qwen35" || pre == "qwen2" || pre == "qwen3" || pre == "qwen4") {
        split_pattern = ::rocminfer::text::kQwenSplitPattern;
    } else if (pre == "deepseek-llm" || pre == "deepseek-coder") {
        split_pattern = ::rocminfer::text::kDeepseekLlmPattern;
    } else if (pre == "deepseek-v3" || pre == "joyai-llm") {
        split_pattern = ::rocminfer::text::kDeepseek3Pattern;
    } else if (pre == "laguna") {
        split_pattern = ::rocminfer::text::kLagunaSplitPattern;
    } else if (pre == "inkling2" || pre == "llama4") {
        split_pattern = ::rocminfer::text::kO200kSplitPattern;
    } else if (pre == "glm4" || pre == "llama-bpe" || pre == "smollm" || pre == "minicpm5" ||
               pre == "k2-horizon") {
        split_pattern = ::rocminfer::text::kLetterDigit3Pattern;
    } else if (pre == "flint") {
        split_pattern = ::rocminfer::text::kFlintSplitPattern;
    } else if (pre == "default") {
        split_pattern = ::rocminfer::text::kLetterDigit3Pattern;
    } else {
        throw GgufError("unsupported GGUF pre-tokenizer '" + pre + "'");
    }
    const auto& merges =
        gguf.value("tokenizer.ggml.merges").require_strings("tokenizer.ggml.merges");

    std::string vocab_json;
    vocab_json.reserve(8'000'000);
    vocab_json += "{";
    bool first_vocab = true;
    std::string added_json;
    added_json.reserve(4096);
    added_json += "[";
    bool first_added = true;
    std::string decoder_json;
    decoder_json.reserve(4096);
    decoder_json += "{";
    bool first_decoder = true;
    for (std::size_t i = 0; i < public_count; ++i) {
        const std::uint64_t type = types[i];
        const std::string& tok = tokens[i];
        if (type == 1 || type == 6) { // NORMAL or BYTE
            if (!first_vocab) vocab_json.push_back(',');
            append_json_string(vocab_json, tok);
            vocab_json += ":" + std::to_string(i);
            first_vocab = false;
        } else if (type == 3 || type == 4) { // CONTROL or USER_DEFINED (added token)
            // Token ids need not be contiguous or ordered (DeepSeek-V4.1 places its three
            // leading control tokens at 0..2 before the normal byte-level vocabulary).
            const bool special = type == 3;
            if (!first_added) added_json.push_back(',');
            added_json += "{\"id\":" + std::to_string(i) + ",\"content\":";
            append_json_string(added_json, tok);
            added_json += ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
                          "\"normalized\":false,\"special\":";
            added_json += special ? "true}" : "false}";
            first_added = false;
            if (!first_decoder) decoder_json.push_back(',');
            decoder_json += "\"" + std::to_string(i) + "\":{\"content\":";
            append_json_string(decoder_json, tok);
            decoder_json += ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
                            "\"normalized\":false,\"special\":";
            decoder_json += special ? "true}" : "false}";
            first_decoder = false;
        } else {
            throw GgufError("unexpected token type " + std::to_string(type) +
                            " inside the public token domain at id " + std::to_string(i));
        }
    }
    vocab_json += "}";
    added_json += "]";
    decoder_json += "}";

    tokenizer_json_.reserve(vocab_json.size() + 8'000'000);
    tokenizer_json_ += "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,"
                       "\"added_tokens\":" + added_json +
                       (no_nfc_pre ? ",\"normalizer\":null,"
                                   : ",\"normalizer\":{\"type\":\"NFC\"},") +
                       "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
                       "{\"type\":\"Split\",\"pattern\":{\"Regex\":";
    append_json_string(tokenizer_json_, split_pattern);
    tokenizer_json_ += "},\"behavior\":\"Isolated\",\"invert\":false},"
                       "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
                       "\"trim_offsets\":false,\"use_regex\":false}]},"
                       "\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
                       "\"trim_offsets\":false,\"use_regex\":false},"
                       "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
                       "\"trim_offsets\":false,\"use_regex\":false},"
                       "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,"
                       "\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\","
                       "\"fuse_unk\":false,\"byte_fallback\":false," +
                       std::string(ignore_merges_pre ? "\"ignore_merges\":true," : "") +
                       "\"vocab\":";
    tokenizer_json_ += vocab_json;
    tokenizer_json_ += ",\"merges\":[";
    for (std::size_t i = 0; i < merges.size(); ++i) {
        if (i) tokenizer_json_.push_back(',');
        append_json_string(tokenizer_json_, merges[i]);
    }
    tokenizer_json_ += "]}}";

    tokenizer_config_json_ = std::string("{\"add_bos_token\":") +
                             (add_bos_ ? "true" : "false") +
                             ",\"add_prefix_space\":false,\"pad_token\":";
    append_json_string(tokenizer_config_json_, pad_token_);
    tokenizer_config_json_ += ",\"eos_token\":";
    append_json_string(tokenizer_config_json_, eos_token_);
    if (!bos_token_.empty()) {
        tokenizer_config_json_ += ",\"bos_token\":";
        append_json_string(tokenizer_config_json_, bos_token_);
    }
    tokenizer_config_json_ += ",\"added_tokens_decoder\":" + decoder_json + "}";

    tokenizer_ = std::make_unique<rocminfer::text::Tokenizer>(rocminfer::text::TokenizerResources{
        tokenizer_json_, tokenizer_config_json_, {}});
}

std::vector<int> GgufTokenizer::encode_spm_plain(std::string_view text) const {
    constexpr std::string_view kSpace = "\xE2\x96\x81";
    std::string normalized;
    normalized.reserve(text.size() * 3 + 6);
    bool processing_non_ws = false;
    bool is_space_prepended = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (!ascii_space(c)) {
            if (!processing_non_ws) {
                processing_non_ws = true;
                if (spm_add_space_prefix_ && !is_space_prepended) {
                    normalized.append(kSpace);
                    is_space_prepended = true;
                }
            }
            normalized.push_back(static_cast<char>(c));
        } else {
            processing_non_ws = false;
            normalized.append(kSpace);
        }
    }

    std::vector<SpmSymbol> symbols;
    {
        std::size_t offs = 0;
        int index = 0;
        while (offs < normalized.size()) {
            const std::size_t len = std::min(
                utf8_char_len(static_cast<unsigned char>(normalized[offs])),
                normalized.size() - offs);
            SpmSymbol sym;
            sym.off = offs;
            sym.len = len;
            sym.prev = index - 1;
            sym.next = (offs + len == normalized.size()) ? -1 : index + 1;
            offs += len;
            ++index;
            symbols.push_back(sym);
        }
    }
    std::vector<int> out;
    if (symbols.empty()) return out;

    std::priority_queue<SpmBigram, std::vector<SpmBigram>, SpmBigram::Comparator> queue;
    auto add_bigram = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const SpmSymbol& ls = symbols[static_cast<std::size_t>(left)];
        const SpmSymbol& rs = symbols[static_cast<std::size_t>(right)];
        if (ls.len == 0 || rs.len == 0) return;
        const std::size_t total = ls.len + rs.len;
        const std::string piece = normalized.substr(ls.off, total);
        const auto it = spm_token_to_id_.find(piece);
        if (it == spm_token_to_id_.end()) return;
        const int id = it->second;
        if (id < 0 || static_cast<std::size_t>(id) >= public_tokens_) return;
        SpmBigram bg;
        bg.left = left;
        bg.right = right;
        bg.score = spm_scores_[static_cast<std::size_t>(id)];
        bg.size = total;
        queue.push(bg);
    };
    for (int i = 1; i < static_cast<int>(symbols.size()); ++i) add_bigram(i - 1, i);
    while (!queue.empty()) {
        const SpmBigram bg = queue.top();
        queue.pop();
        SpmSymbol& ls = symbols[static_cast<std::size_t>(bg.left)];
        SpmSymbol& rs = symbols[static_cast<std::size_t>(bg.right)];
        if (ls.len == 0 || rs.len == 0 || ls.len + rs.len != bg.size) continue;
        ls.len += rs.len;
        rs.len = 0;
        ls.next = rs.next;
        if (rs.next >= 0) symbols[static_cast<std::size_t>(rs.next)].prev = bg.left;
        add_bigram(ls.prev, bg.left);
        add_bigram(bg.left, ls.next);
    }
    for (int i = 0; i != -1;) {
        const SpmSymbol& sym = symbols[static_cast<std::size_t>(i)];
        const std::string piece = normalized.substr(sym.off, sym.len);
        const auto it = spm_token_to_id_.find(piece);
        if (it != spm_token_to_id_.end() &&
            static_cast<std::size_t>(it->second) < public_tokens_) {
            out.push_back(it->second);
        } else {
            for (const char c2 : piece) {
                const int b = spm_byte_to_id_[static_cast<unsigned char>(c2)];
                out.push_back(b >= 0 ? b : spm_unk_id_);
            }
        }
        i = sym.next;
    }
    return out;
}

std::vector<int> GgufTokenizer::encode_spm(std::string_view text) const {
    std::vector<int> out;
    std::size_t seg_start = 0;
    std::size_t i = 0;
    auto flush_segment = [&](std::size_t end) {
        if (end > seg_start) {
            auto ids = encode_spm_plain(text.substr(seg_start, end - seg_start));
            out.insert(out.end(), ids.begin(), ids.end());
        }
    };
    while (i < text.size()) {
        int matched_id = -1;
        std::size_t matched_len = 0;
        for (const auto& [tok, id] : spm_added_) {
            if (!tok.empty() && tok.size() <= text.size() - i &&
                text.compare(i, tok.size(), tok) == 0) {
                matched_id = id;
                matched_len = tok.size();
                break;
            }
        }
        if (matched_id >= 0) {
            flush_segment(i);
            out.push_back(matched_id);
            i += matched_len;
            seg_start = i;
        } else {
            ++i;
        }
    }
    flush_segment(text.size());
    return out;
}

std::string GgufTokenizer::decode_spm(const std::vector<int>& ids, bool skip_special) const {
    constexpr std::string_view kSpace = "\xE2\x96\x81";
    std::string out;
    for (const int id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= spm_tokens_.size()) continue;
        const std::uint64_t ty =
            static_cast<std::size_t>(id) < spm_types_.size() ? spm_types_[static_cast<std::size_t>(id)] : 1;
        if (ty == 3 || ty == 4) {
            if (skip_special) continue;
            out += spm_tokens_[static_cast<std::size_t>(id)];
            continue;
        }
        const std::string& tok = spm_tokens_[static_cast<std::size_t>(id)];
        if (ty == 6) {
            const int b = parse_hex_byte(tok);
            if (b >= 0) {
                out.push_back(static_cast<char>(b));
                continue;
            }
        }
        std::size_t pos = 0;
        while (pos < tok.size()) {
            const std::size_t hit = tok.find(kSpace, pos);
            if (hit == std::string::npos) {
                out += tok.substr(pos);
                break;
            }
            out.append(tok, pos, hit - pos);
            out.push_back(' ');
            pos = hit + kSpace.size();
        }
    }
    if (!out.empty() && out[0] == ' ') out.erase(out.begin());
    return out;
}

void GgufTokenizer::encode_gemma4_chunk(const std::string& chunk,
                                        std::vector<int>& out) const {
    if (chunk.empty()) return;
    constexpr std::string_view kSpace = "\xE2\x96\x81";
    if (chunk.find_first_not_of('\n') == std::string::npos) {
        const auto it = g4_vocab_.find(chunk);
        if (it != g4_vocab_.end() && static_cast<std::size_t>(it->second) < public_tokens_) {
            out.push_back(it->second);
            return;
        }
    }
    std::vector<std::string> syms;
    syms.reserve(chunk.size());
    for (std::size_t i = 0; i < chunk.size();) {
        const std::size_t len = std::min<std::size_t>(
            utf8_char_len(static_cast<unsigned char>(chunk[i])), chunk.size() - i);
        syms.emplace_back(chunk.substr(i, len));
        i += len;
    }
    while (syms.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        std::size_t best_i = 0;
        bool found = false;
        std::string key;
        for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
            key.clear();
            key.reserve(syms[i].size() + 1 + syms[i + 1].size());
            key += syms[i];
            key.push_back('\0');
            key += syms[i + 1];
            const auto it = g4_rank_.find(key);
            if (it != g4_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                found = true;
            }
        }
        if (!found) break;
        syms[best_i] += syms[best_i + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    for (const std::string& s : syms) {
        const auto it = g4_vocab_.find(s);
        if (it != g4_vocab_.end() && static_cast<std::size_t>(it->second) < public_tokens_) {
            out.push_back(it->second);
            continue;
        }
        for (const unsigned char c : s) {
            const int b = g4_byte_to_id_[static_cast<std::size_t>(c)];
            out.push_back(b >= 0 ? b : g4_unk_id_);
        }
    }
    (void)kSpace;
}

std::vector<int> GgufTokenizer::encode_gemma4(std::string_view text) const {
    constexpr std::string_view kSpace = "\xE2\x96\x81";
    std::vector<int> out;
    auto match_added = [&](std::size_t pos) -> const std::pair<std::string, int>* {
        for (const auto& tok : g4_added_) {
            if (tok.first.empty() || tok.first.size() > text.size() - pos) continue;
            if (text.compare(pos, tok.first.size(), tok.first) == 0) return &tok;
        }
        return nullptr;
    };
    std::size_t i = 0;
    while (i < text.size()) {
        if (const auto* hit = match_added(i); hit) {
            out.push_back(hit->second);
            i += hit->first.size();
            continue;
        }
        std::size_t j = i + 1;
        while (j < text.size() && match_added(j) == nullptr) ++j;
        std::string seg;
        seg.reserve((j - i) * 3);
        for (std::size_t p = i; p < j; ++p) {
            if (text[p] == ' ') seg += kSpace;
            else seg.push_back(text[p]);
        }
        std::size_t p = 0;
        while (p < seg.size()) {
            const bool nl = seg[p] == '\n';
            std::size_t q = p + 1;
            while (q < seg.size() && (seg[q] == '\n') == nl) ++q;
            encode_gemma4_chunk(seg.substr(p, q - p), out);
            p = q;
        }
        i = j;
    }
    return out;
}

std::string GgufTokenizer::decode_gemma4(const std::vector<int>& ids, bool skip_special) const {
    constexpr std::string_view kSpace = "\xE2\x96\x81";
    std::string out;
    for (const int id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= g4_tokens_.size()) continue;
        const std::uint64_t ty =
            static_cast<std::size_t>(id) < g4_types_.size() ? g4_types_[static_cast<std::size_t>(id)] : 1;
        if (ty == 3 || ty == 4) {
            if (skip_special) continue;
            out += g4_tokens_[static_cast<std::size_t>(id)];
            continue;
        }
        const std::string& tok = g4_tokens_[static_cast<std::size_t>(id)];
        const int byte_value = parse_hex_byte(tok);
        if (byte_value >= 0 &&
            g4_byte_to_id_[static_cast<std::size_t>(byte_value)] == id) {
            out.push_back(static_cast<char>(byte_value));
            continue;
        }
        std::size_t pos = 0;
        while (pos < tok.size()) {
            const std::size_t hit = tok.find(kSpace, pos);
            if (hit == std::string::npos) {
                out.append(tok, pos, std::string::npos);
                break;
            }
            out.append(tok, pos, hit - pos);
            out.push_back(' ');
            pos = hit + kSpace.size();
        }
    }
    return out;
}

std::vector<int> GgufTokenizer::encode(std::string_view text) const {
    std::vector<int> out;
    if (gemma4_) out = encode_gemma4(text);
    else if (spm_) out = encode_spm(text);
    else out = tokenizer_->encode(text);
    // Honour tokenizer.ggml.add_bos_token. Gemma-style models are trained with a
    // leading BOS and produce degenerate output without it (e.g. "The capital of
    // France is" -> "it?" vs "**Paris"). Guard against a template that already
    // emitted the BOS token text at the start of `text`.
    if (add_bos_ && bos_id_ >= 0 && (out.empty() || out.front() != bos_id_))
        out.insert(out.begin(), bos_id_);
    return out;
}

std::string GgufTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    if (gemma4_) return decode_gemma4(ids, skip_special);
    if (spm_) return decode_spm(ids, skip_special);
    rocminfer::text::DecodeOptions opt;
    opt.skip_special_tokens = skip_special;
    return tokenizer_->decode(ids, opt);
}

void GgufTokenizer::decode_single(int id, bool skip_special, std::string& out) const {
    // Fast path for single-token streaming decode. Avoids the per-call
    // std::vector<int> construction that the streaming SSE path was doing
    // per generated token (engine.decode({id}, false)).
    if (gemma4_) {
        // Gemma4 decode handles byte-fallback edges; for streaming we accept
        // the same semantics as the batch path by calling it with one id.
        out += decode_gemma4({id}, skip_special);
        return;
    }
    if (spm_) {
        // Inline the SPM single-token decode to avoid vector allocation.
        if (id < 0 || static_cast<std::size_t>(id) >= spm_tokens_.size()) return;
        const std::uint64_t ty =
            static_cast<std::size_t>(id) < spm_types_.size()
                ? spm_types_[static_cast<std::size_t>(id)] : 1;
        if (ty == 3 || ty == 4) {
            if (!skip_special) out += spm_tokens_[static_cast<std::size_t>(id)];
            return;
        }
        const std::string& tok = spm_tokens_[static_cast<std::size_t>(id)];
        if (ty == 6) {
            const int b = parse_hex_byte(tok);
            if (b >= 0) { out.push_back(static_cast<char>(b)); return; }
        }
        out += tok;
        return;
    }
    // BPE / HuggingFace tokenizer path: delegate to the underlying tokenizer.
    rocminfer::text::DecodeOptions opt;
    opt.skip_special_tokens = skip_special;
    const int single_id[1] = {id};
    out += tokenizer_->decode(single_id, opt);
}

std::string GgufTokenizer::render_chat(std::string_view user_text, std::string_view system_text,
                                       bool enable_thinking) const {
    std::vector<ChatTurn> turns;
    if (!system_text.empty()) turns.push_back({"system", std::string(system_text)});
    turns.push_back({"user", std::string(user_text)});
    return render_chat_turns(turns, enable_thinking);
}

void GgufTokenizer::set_chat_template(std::string source) {
    if (source.empty()) throw std::invalid_argument("chat template file is empty");
    auto compiled = std::make_unique<rocminfer::text::EngineJinjaTemplate>(
        source, "external chat_template");
    chat_template_ = std::move(source);
    jinja_ = std::move(compiled);
}

std::string GgufTokenizer::render_chat_turns(const std::vector<ChatTurn>& turns,
                                             bool enable_thinking) const {
    if (!jinja_) {
        jinja_ = std::make_unique<rocminfer::text::EngineJinjaTemplate>(chat_template_,
                                                               "GGUF chat_template");
    }
    nlohmann::ordered_json context;
    context["messages"] = nlohmann::ordered_json::array();
    for (const ChatTurn& turn : turns) {
        context["messages"].push_back({{"role", turn.role}, {"content", turn.content}});
    }
    context["add_generation_prompt"] = true;
    // Deckard-style Inkling templates use a reasoning_effort dialect whose default
    // instruct level is not in their own reason_mods list; map the boolean switch to
    // explicit "high"/"off" reasoning levels.
    if (chat_template_.find("reason_mods") != std::string::npos) {
        context["enable_thinking"] = true;
        context["reasoning_effort"] = enable_thinking ? "high" : "off";
    } else {
        context["enable_thinking"] = enable_thinking;
    }
    context["bos_token"] = bos_token_;
    context["eos_token"] = eos_token_;
    context["pad_token"] = pad_token_;
    auto rendered = jinja_->render(context).text;
    if (add_bos_ && !bos_token_.empty() && rendered.rfind(bos_token_, 0) != 0)
        rendered = bos_token_ + rendered;
    return rendered;
}

} // namespace rocminfer::text
