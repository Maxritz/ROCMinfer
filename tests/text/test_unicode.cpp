// Host test for the Unicode layer: UTF-8 decoding (including the recovery of
// invalid sequences) and the letter/number/whitespace classification the
// pre-tokenizer relies on. Exits non-zero on any mismatch.
#include "text/unicode.h"

#include <cstdio>
#include <string>
#include <vector>

using rocminfer::text::unicode_class;
using rocminfer::text::utf8_decode;

namespace {

int failures = 0;

void expect_codepoints(const std::string& text, const std::vector<std::uint32_t>& expected) {
    const auto decoded = utf8_decode(text);
    std::vector<std::uint32_t> got;
    for (const auto& cp : decoded) got.push_back(cp.code);
    if (got != expected) {
        std::fprintf(stderr, "FAIL decode:");
        for (const unsigned char c : text) std::fprintf(stderr, " %02X", c);
        std::fprintf(stderr, "\n  got     ");
        for (const auto cp : got) std::fprintf(stderr, " U+%04X", cp);
        std::fprintf(stderr, "\n  expected");
        for (const auto cp : expected) std::fprintf(stderr, " U+%04X", cp);
        std::fprintf(stderr, "\n");
        ++failures;
    }
}

void expect_class(std::uint32_t codepoint, std::uint8_t expected) {
    const std::uint8_t got = unicode_class(codepoint);
    if (got != expected) {
        std::fprintf(stderr, "FAIL class U+%04X: got %u expected %u\n", codepoint, got, expected);
        ++failures;
    }
}

}  // namespace

int main() {
    constexpr std::uint8_t letter = rocminfer::text::kUnicodeLetter;
    constexpr std::uint8_t number = rocminfer::text::kUnicodeNumber;
    constexpr std::uint8_t space = rocminfer::text::kUnicodeWhitespace;

    // Decoding: ASCII, 2/3/4-byte forms and their byte lengths.
    expect_codepoints("abc", {'a', 'b', 'c'});
    expect_codepoints("caf\xC3\xA9", {'c', 'a', 'f', 0xE9});
    expect_codepoints("\xE6\x97\xA5\xE6\x9C\xAC", {0x65E5, 0x672C});
    expect_codepoints("\xF0\x9F\x98\x80", {0x1F600});
    {
        const auto decoded = utf8_decode("\xF0\x9F\x98\x80x");
        if (decoded.size() != 2 || decoded[0].bytes != 4 || decoded[1].bytes != 1) {
            std::fprintf(stderr, "FAIL 4-byte length accounting\n");
            ++failures;
        }
    }
    // Invalid input: one U+FFFD per bad byte, exactly like llama.cpp's decoder.
    expect_codepoints("\xE9", {0xFFFD});                        // lone lead byte
    expect_codepoints("a\xFF" "b", {'a', 0xFFFD, 'b'});         // invalid lead
    expect_codepoints("\xC3", {0xFFFD});                        // truncated 2-byte
    expect_codepoints("\xC3 ", {0xFFFD, ' '});                  // missing continuation
    expect_codepoints("\xC0\x80", {0xFFFD, 0xFFFD});            // overlong NUL
    expect_codepoints("\xE0\x80\x80", {0xFFFD, 0xFFFD, 0xFFFD});  // overlong
    expect_codepoints("\x80", {0xFFFD});                        // stray continuation
    expect_codepoints("\xED\xA0\x80", {0xD800});                // surrogates decode, as in llama.cpp

    // Classification: every class, and the "none" answer for marks/symbols.
    expect_class('a', letter);
    expect_class(0xE9, letter);      // é
    expect_class(0x65E5, letter);    // 日
    expect_class(0x416, letter);     // Ж
    expect_class(0x5D0, letter);     // א
    expect_class('0', number);
    expect_class(0x661, number);     // ١ Arabic-Indic
    expect_class(0x96A, number);     // ४ Devanagari
    expect_class(0xB9, number);      // ¹ superscript
    expect_class(0xFF11, number);    // １ fullwidth
    expect_class(' ', space);
    expect_class('\t', space);
    expect_class('\n', space);
    expect_class(0xA0, space);       // no-break space
    expect_class(0x3000, space);     // ideographic space
    expect_class(0x301, 0);          // combining acute: none of L/N/space
    expect_class(0x1F600, 0);        // emoji
    expect_class(0x2211, 0);         // ∑
    expect_class(0x200B, 0);         // zero width space is not \s
    expect_class(0xFFFD, 0);

    // Contraction folding: ASCII case pairs and long s.
    const auto fold = rocminfer::text::unicode_fold_contraction;
    if (fold('S') != 's' || fold('D') != 'd' || fold(0x17F) != 's' || fold(0xE9) != 0xE9) {
        std::fprintf(stderr, "FAIL contraction folding\n");
        ++failures;
    }

    if (failures == 0) std::printf("unicode PASS\n");
    return failures == 0 ? 0 : 1;
}
