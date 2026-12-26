#pragma once
#include "text/byte_span.h"
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// Unicode support for the text frontend: UTF-8 decoding with the same
// recovery llama.cpp uses, and the letter/number/whitespace classification the
// pre-tokenizer needs. The classification table is generated from Python's
// unicodedata by tools/gen_unicode_categories.py and committed as
// unicode_categories.inc.
namespace rocminfer::text {

enum UnicodeClass : std::uint8_t {
    kUnicodeLetter = 1,      // \p{L}
    kUnicodeNumber = 2,      // \p{N}
    kUnicodeWhitespace = 4,   // \s (the Unicode White_Space property)
};

struct UnicodeRange {
    std::uint32_t begin;
    std::uint32_t end;  // exclusive
    std::uint8_t flags;
};

// One decoded code point and how many input bytes it consumed.
struct Utf8Codepoint {
    std::uint32_t code;
    std::uint8_t bytes;
};

// Decodes UTF-8. An invalid sequence decodes to U+FFFD and consumes exactly one
// byte, which is the recovery llama.cpp's decoder performs.
[[nodiscard]] std::vector<Utf8Codepoint> utf8_decode(std::string_view text);

// Classification mask (UnicodeClass values) of one code point.
[[nodiscard]] std::uint8_t unicode_class(std::uint32_t codepoint) noexcept;

// Case folding for the contraction alternative (?i:'s|'t|'re|'ve|'m|'ll|'d):
// simple lowercase, plus U+017F (long s) folding to 's'. Only codepoints that
// fold onto s/t/m/d/r/e/v/l matter to the caller, and the ASCII range plus
// long s is exactly the set that does.
[[nodiscard]] std::uint32_t unicode_fold_contraction(std::uint32_t codepoint) noexcept;

// Full Unicode case mapping with Python str.lower()/str.upper() semantics,
// from the generated table (unicode_case.inc). lower() applies the
// Final_Sigma rule (a word-final capital sigma lowercases to ??).
[[nodiscard]] std::string unicode_lower(std::string_view text);
[[nodiscard]] std::string unicode_upper(std::string_view text);

}  // namespace rocminfer::text

namespace rocminfer::text::unicode_internal {

struct CodepointSpan {
    std::int32_t value = 0;
    std::size_t offset = 0;
    std::size_t length = 0;
};

std::string normalize_nfc(std::string_view text);
CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset,
                                std::string_view context);

// Validate the complete input while finding trim boundaries without a character array.
// The caller supplies its whitespace/character-set policy; it is evaluated only at the edges.
template <typename Matches>
rocminfer::text::ByteSpan trim_utf8(std::string_view text, bool left, bool right, Matches&& matches,
                   std::string_view context) {
    std::size_t begin = 0;
    for (std::size_t offset = 0; offset < text.size();) {
        const auto cp = utf8_codepoint_at(text, offset, context);
        if (left && begin == offset && matches(cp.value)) { begin += cp.length; }
        offset += cp.length;
    }
    std::size_t end = text.size();
    if (right) {
        while (end > begin) {
            auto offset = end - 1U;
            while (offset > begin && (static_cast<unsigned char>(text[offset]) & 0xc0U) == 0x80U) {
                --offset;
            }
            const auto cp = utf8_codepoint_at(text, offset, context);
            if (!matches(cp.value)) { break; }
            end = offset;
        }
    }
    return {begin, end};
}

std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);

bool is_letter(std::int32_t codepoint) noexcept;
bool is_uppercase_or_titlecase_letter(std::int32_t codepoint) noexcept;
bool is_lowercase_letter(std::int32_t codepoint) noexcept;
bool is_mark(std::int32_t codepoint) noexcept;
bool is_number(std::int32_t codepoint) noexcept;
bool is_whitespace(std::int32_t codepoint) noexcept;
bool is_python_whitespace(std::int32_t codepoint) noexcept;

} // namespace rocminfer::text::unicode_internal
