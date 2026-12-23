#pragma once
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
// Final_Sigma rule (a word-final capital sigma lowercases to ς).
[[nodiscard]] std::string unicode_lower(std::string_view text);
[[nodiscard]] std::string unicode_upper(std::string_view text);

}  // namespace rocminfer::text
