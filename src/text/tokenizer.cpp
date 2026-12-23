#include "text/tokenizer.h"

#include "text/unicode.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>

namespace rocminfer::text {
namespace {

// UTF-8 encoding of one code point.
std::string utf8_encode(std::uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

bool is_space_byte(unsigned char b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\f' || b == '\v';
}
bool is_digit_byte(unsigned char b) { return b >= '0' && b <= '9'; }
bool is_ascii_letter(unsigned char b) {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z');
}
// Non-ASCII bytes are treated as letters for pre-tokenization.
bool is_letter_byte(unsigned char b) { return is_ascii_letter(b) || b >= 0x80; }

}  // namespace

GgufTokenizer::GgufTokenizer(const artifact::GgufFile& gguf) {
    const std::string model = gguf.value("tokenizer.ggml.model").str;
    if (model != "gpt2")
        throw TokenizerError("tokenizer model '" + model +
                             "' is not supported (only GPT-2 byte-level BPE is implemented and verified)");
    pre_ = gguf.contains("tokenizer.ggml.pre") ? gguf.value("tokenizer.ggml.pre").str : "default";

    const auto& toks = gguf.value("tokenizer.ggml.tokens").array;
    tokens_.reserve(toks.size());
    for (const auto& t : toks) tokens_.push_back(t.str);
    if (gguf.contains("tokenizer.ggml.scores")) {
        for (const auto& v : gguf.value("tokenizer.ggml.scores").array)
            scores_.push_back(static_cast<float>(v.f64));
    }
    if (gguf.contains("tokenizer.ggml.token_type")) {
        for (const auto& v : gguf.value("tokenizer.ggml.token_type").array)
            types_.push_back(static_cast<std::uint8_t>(v.i64));
    } else {
        types_.assign(tokens_.size(), 1);
    }
    for (std::size_t i = 0; i < tokens_.size(); ++i)
        token_to_id_.emplace(tokens_[i], static_cast<int>(i));
    if (gguf.contains("tokenizer.ggml.merges")) {
        const auto& merges = gguf.value("tokenizer.ggml.merges").array;
        for (std::size_t r = 0; r < merges.size(); ++r)
            merge_rank_.emplace(merges[r].str, static_cast<int>(r));
    }

    // GPT-2 byte <-> printable symbol map.
    std::vector<int> bs;
    std::vector<int> cs;
    for (int b = int('!'); b <= int('~'); ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 0xA1; b <= 0xAC; ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 0xAE; b <= 0xFF; ++b) { bs.push_back(b); cs.push_back(b); }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    byte_to_symbol_.resize(256);
    for (std::size_t i = 0; i < bs.size(); ++i) {
        byte_to_symbol_[static_cast<std::size_t>(bs[i])] =
            utf8_encode(static_cast<std::uint32_t>(cs[i]));
        symbol_to_byte_.emplace(byte_to_symbol_[static_cast<std::size_t>(bs[i])],
                                static_cast<std::uint8_t>(bs[i]));
    }

    // Special tokens (control or user-defined) are matched literally, longest first.
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        const auto t = static_cast<int>(types_[i]);
        if (t == 3 || t == 4) specials_.emplace_back(tokens_[i], static_cast<int>(i));
    }
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    auto id_of = [&](const char* key) -> int {
        const auto it = token_to_id_.find(key);
        return it == token_to_id_.end() ? -1 : it->second;
    };
    auto meta_id = [&](const char* key, int& out) {
        if (gguf.contains(key)) out = static_cast<int>(gguf.u64(key, 0));
    };
    meta_id("tokenizer.ggml.bos_token_id", bos_id_);
    meta_id("tokenizer.ggml.eos_token_id", eos_id_);
    meta_id("tokenizer.ggml.padding_token_id", pad_id_);
    meta_id("tokenizer.ggml.unknown_token_id", unk_id_);
    (void)id_of;
    add_bos_ = gguf.contains("tokenizer.ggml.add_bos_token") &&
               gguf.u64("tokenizer.ggml.add_bos_token", 0) != 0;
    byte_fallback_ = token_to_id_.count("<0x00>") != 0;
}

bool GgufTokenizer::is_special_id(int id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= types_.size()) return false;
    const auto t = static_cast<int>(types_[static_cast<std::size_t>(id)]);
    return t == 3 || t == 4;
}

// Pre-tokenization dispatch. llama-bpe (LLaMA 3) is implemented exactly; the
// other pre-tokenizer dialects keep the earlier GPT-2-style approximation,
// which stays unverified until an artifact of theirs is available.
void GgufTokenizer::split_chunks(std::string_view text, std::vector<Chunk>& out) const {
    if (pre_ == "llama-bpe") {
        split_chunks_llama3(text, out);
        return;
    }
    std::size_t i = 0;
    const std::size_t n = text.size();
    auto push = [&](std::size_t b, std::size_t e) {
        if (e > b) out.push_back({b, e});
    };
    while (i < n) {
        const unsigned char ch = static_cast<unsigned char>(text[i]);
        // Contractions: 's 't 're 've 'm 'll 'd (lowercase, as in the reference).
        if (ch == '\'' && i + 1 < n) {
            const std::string_view rest = text.substr(i + 1, 3);
            if ((rest[0] == 's' || rest[0] == 't' || rest[0] == 'm' || rest[0] == 'd') ||
                (rest.size() >= 2 && ((rest[0] == 'r' && rest[1] == 'e') ||
                                     (rest[0] == 'v' && rest[1] == 'e') ||
                                     (rest[0] == 'l' && rest[1] == 'l')))) {
                const std::size_t len =
                    (rest[0] == 'r' || rest[0] == 'v' || rest[0] == 'l') ? 3 : 2;
                push(i, i + len);
                i += len;
                continue;
            }
        }
        // A whitespace run: all but its last space form their own chunk; the last
        // space attaches to the run that follows.
        if (is_space_byte(ch)) {
            std::size_t w = i;
            while (w < n && is_space_byte(static_cast<unsigned char>(text[w]))) ++w;
            if (w == n) {
                push(i, w);
                i = w;
                continue;
            }
            if (w - 1 > i) {
                push(i, w - 1);
                i = w - 1;
            }
            // fall through with exactly one space at i
        }
        std::size_t j = i;
        if (is_space_byte(static_cast<unsigned char>(text[j]))) ++j;  // single leading space
        const unsigned char c0 = static_cast<unsigned char>(text[j]);
        if (is_letter_byte(c0)) {
            while (j < n && is_letter_byte(static_cast<unsigned char>(text[j]))) ++j;
        } else if (is_digit_byte(c0)) {
            while (j < n && is_digit_byte(static_cast<unsigned char>(text[j]))) ++j;
        } else {
            while (j < n && !is_space_byte(static_cast<unsigned char>(text[j])) &&
                   !is_letter_byte(static_cast<unsigned char>(text[j])) &&
                   !is_digit_byte(static_cast<unsigned char>(text[j])))
                ++j;
            if (j == i) ++j;  // lone non-letter byte
        }
        push(i, j);
        i = j;
    }
}

// Exact llama-bpe (LLaMA 3) split. The reference regex is
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}
//   | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// applied greedily, left to right, over decoded code points. Boundaries are
// code-point based; the bytes handed to BPE are the input's own bytes, so the
// byte-level symbol mapping stays byte-exact. Invalid UTF-8 classifies as
// U+FFFD per bad byte but the chunk keeps the original byte, so decode()
// round-trips; llama.cpp re-encodes the replacement character and loses it.
void GgufTokenizer::split_chunks_llama3(std::string_view text, std::vector<Chunk>& out) const {
    const std::vector<Utf8Codepoint> cps = utf8_decode(text);
    const std::size_t n = cps.size();
    std::vector<std::size_t> byte_pos(n + 1, 0);
    for (std::size_t i = 0; i < n; ++i) byte_pos[i + 1] = byte_pos[i] + cps[i].bytes;

    constexpr std::uint32_t kOutOfRange = 0xFFFFFFFF;
    auto cp_at = [&](std::size_t pos) { return pos < n ? cps[pos].code : kOutOfRange; };
    auto flags_at = [&](std::size_t pos) -> std::uint8_t {
        return pos < n ? unicode_class(cps[pos].code) : 0;
    };
    auto is_letter = [&](std::size_t pos) { return (flags_at(pos) & kUnicodeLetter) != 0; };
    auto is_number = [&](std::size_t pos) { return (flags_at(pos) & kUnicodeNumber) != 0; };
    auto is_space = [&](std::size_t pos) { return (flags_at(pos) & kUnicodeWhitespace) != 0; };
    auto is_other = [](std::uint8_t flags) {
        return (flags & (kUnicodeWhitespace | kUnicodeLetter | kUnicodeNumber)) == 0;
    };

    std::size_t prev = 0;
    auto emit = [&](std::size_t end) {
        if (end > prev) out.push_back({byte_pos[prev], byte_pos[end]});
        prev = end;
    };

    std::size_t pos = 0;
    while (pos < n) {
        const std::uint32_t cp = cp_at(pos);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cp == '\'' && pos + 1 < n) {
            const std::uint32_t c1 = unicode_fold_contraction(cp_at(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                emit(pos);
                continue;
            }
            if (pos + 2 < n) {
                const std::uint32_t c2 = unicode_fold_contraction(cp_at(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    pos += 3;
                    emit(pos);
                    continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (cp != '\r' && cp != '\n' && !is_number(pos)) {
            if (is_letter(pos) || is_letter(pos + 1)) {
                ++pos;
                while (is_letter(pos)) ++pos;
                emit(pos);
                continue;
            }
        }
        // \p{N}{1,3}
        if (is_number(pos)) {
            std::size_t ini = pos;
            while (is_number(pos)) {
                if (++pos - ini >= 3) {
                    emit(pos);
                    ini = pos;
                }
            }
            emit(pos);
            continue;
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        std::uint8_t flags = (cp == ' ') ? flags_at(pos + 1) : flags_at(pos);
        if (is_other(flags)) {
            if (cp == ' ') ++pos;
            while (pos < n && is_other(flags)) flags = flags_at(++pos);
            while (cp_at(pos) == '\r' || cp_at(pos) == '\n') ++pos;
            emit(pos);
            continue;
        }
        // \s*[\r\n]+ / \s+(?!\S) / \s+
        std::size_t spaces = 0;
        std::size_t last_newline = 0;
        while (is_space(pos + spaces)) {
            const std::uint32_t c = cp_at(pos + spaces);
            if (c == '\r' || c == '\n') last_newline = pos + spaces + 1;
            ++spaces;
        }
        if (last_newline > 0) {
            pos = last_newline;
        } else if (spaces > 1 && pos + spaces < n) {
            pos += spaces - 1;
        } else if (spaces > 0) {
            pos += spaces;
        } else {
            ++pos;  // no alternative matched: the code point stands alone
        }
        emit(pos);
    }
}

std::vector<int> GgufTokenizer::encode_chunk(std::string_view bytes) const {
    std::vector<std::string> syms;
    syms.reserve(bytes.size());
    for (const char c : bytes)
        syms.push_back(byte_to_symbol_[static_cast<std::size_t>(static_cast<unsigned char>(c))]);
    while (syms.size() > 1) {
        int best_rank = INT32_MAX;
        std::size_t best = syms.size();
        for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
            const auto it = merge_rank_.find(syms[i] + " " + syms[i + 1]);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best = i;
            }
        }
        if (best == syms.size()) break;
        syms[best] += syms[best + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best) + 1);
    }
    std::vector<int> ids;
    for (const auto& s : syms) {
        const auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else if (byte_fallback_) {
            for (const char c : s) {
                const auto bit = symbol_to_byte_.find(std::string(1, c));
                if (bit == symbol_to_byte_.end())
                    throw TokenizerError("tokenizer: unmappable symbol in byte fallback");
                char hex[8];
                std::snprintf(hex, sizeof(hex), "<0x%02X>", unsigned(bit->second));
                ids.push_back(token_to_id_.at(hex));
            }
        } else {
            throw TokenizerError("tokenizer: piece not in vocabulary");
        }
    }
    return ids;
}

std::vector<int> GgufTokenizer::encode(std::string_view text) const {
    std::vector<int> ids;
    std::size_t pos = 0;
    while (pos < text.size()) {
        // Longest special token at this position.
        int matched = -1;
        std::size_t matched_len = 0;
        for (const auto& [s, id] : specials_) {
            if (s.size() <= text.size() - pos && text.compare(pos, s.size(), s) == 0) {
                matched = id;
                matched_len = s.size();
                break;
            }
        }
        if (matched >= 0) {
            ids.push_back(matched);
            pos += matched_len;
            continue;
        }
        std::size_t next = text.size();
        for (const auto& [s, id] : specials_) {
            (void)id;
            const std::size_t at = text.find(s, pos);
            if (at != std::string_view::npos) next = std::min(next, at);
        }
        std::string_view plain = text.substr(pos, next - pos);
        std::vector<Chunk> chunks;
        split_chunks(plain, chunks);
        for (const Chunk& c : chunks) {
            const auto part = encode_chunk(plain.substr(c.begin, c.end - c.begin));
            ids.insert(ids.end(), part.begin(), part.end());
        }
        pos = next;
    }
    return ids;
}

std::string GgufTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    std::string symbols;
    auto flush_symbols = [&]() {
        for (std::size_t i = 0; i < symbols.size();) {
            bool found = false;
            for (std::size_t len = 4; len >= 1; --len) {
                if (i + len > symbols.size()) continue;
                const auto it = symbol_to_byte_.find(symbols.substr(i, len));
                if (it != symbol_to_byte_.end()) {
                    out.push_back(static_cast<char>(it->second));
                    i += len;
                    found = true;
                    break;
                }
            }
            if (!found) throw TokenizerError("tokenizer: bad symbol in decode");
        }
        symbols.clear();
    };
    for (const int id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size())
            throw TokenizerError("tokenizer: id out of range");
        if (skip_special && is_special_id(id)) continue;
        const std::string& tok = tokens_[static_cast<std::size_t>(id)];
        if (static_cast<int>(types_[static_cast<std::size_t>(id)]) == 6 && tok.size() == 6 &&
            tok[0] == '<' && tok[1] == '0' && tok[2] == 'x') {
            // Byte token "<0xXX>": emit the raw byte through its symbol.
            const int byte = std::stoi(tok.substr(3, 2), nullptr, 16);
            symbols += byte_to_symbol_[static_cast<std::size_t>(byte)];
        } else if (is_special_id(id)) {
            // Special tokens are literal text, not byte symbols.
            flush_symbols();
            out += tok;
        } else {
            symbols += tok;
        }
    }
    flush_symbols();
    return out;
}

}  // namespace rocminfer::text

