#include "text/unicode.h"

#include <cstddef>
#include <string>

namespace rocminfer::text {
namespace {

constexpr std::uint32_t kReplacement = 0xFFFD;

#include "text/unicode_categories.inc"

struct CaseMapping {
    std::uint32_t code;
    const char* mapped;
};

#include "text/unicode_case.inc"

// Binary search over the sorted ranges; 0 outside every range.
std::uint8_t lookup(std::uint32_t codepoint) noexcept {
    std::size_t lo = 0;
    std::size_t hi = kUnicodeRangeCount;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (kUnicodeRanges[mid].begin <= codepoint)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 0) return 0;
    const UnicodeRange& range = kUnicodeRanges[lo - 1];
    return codepoint < range.end ? range.flags : 0;
}

bool in_ranges(const UnicodeRange* ranges, std::size_t count, std::uint32_t codepoint) noexcept {
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (ranges[mid].begin <= codepoint)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 0) return false;
    const UnicodeRange& range = ranges[lo - 1];
    return codepoint < range.end;
}

const char* find_case_mapping(const CaseMapping* table, std::size_t count,
                              std::uint32_t codepoint) noexcept {
    std::size_t lo = 0;
    std::size_t hi = count;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (table[mid].code < codepoint)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < count && table[lo].code == codepoint) return table[lo].mapped;
    return nullptr;
}

bool is_cased(std::uint32_t codepoint) noexcept {
    return in_ranges(kCasedRanges, std::size(kCasedRanges), codepoint);
}

bool is_case_ignorable(std::uint32_t codepoint) noexcept {
    return in_ranges(kCaseIgnorableRanges, std::size(kCaseIgnorableRanges), codepoint);
}

void encode_utf8(std::uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

}  // namespace

std::vector<Utf8Codepoint> utf8_decode(std::string_view text) {
    std::vector<Utf8Codepoint> out;
    out.reserve(text.size());
    const std::size_t n = text.size();
    auto byte = [&](std::size_t at) -> std::uint32_t {
        return static_cast<unsigned char>(text[at]);
    };
    auto continuation = [&](std::size_t at) { return (byte(at) & 0xC0) == 0x80; };

    std::size_t at = 0;
    while (at < n) {
        const std::uint32_t b0 = byte(at);
        if ((b0 & 0x80) == 0) {
            out.push_back({b0, 1});
            at += 1;
        } else if ((b0 & 0x40) == 0) {
            out.push_back({kReplacement, 1});
            at += 1;
        } else if ((b0 & 0x20) == 0) {
            if (at + 1 < n && continuation(at + 1)) {
                const std::uint32_t code = ((b0 & 0x1F) << 6) | (byte(at + 1) & 0x3F);
                if (code >= 0x80) {
                    out.push_back({code, 2});
                    at += 2;
                    continue;
                }
            }
            out.push_back({kReplacement, 1});
            at += 1;
        } else if ((b0 & 0x10) == 0) {
            if (at + 2 < n && continuation(at + 1) && continuation(at + 2)) {
                const std::uint32_t code =
                    ((b0 & 0x0F) << 12) | ((byte(at + 1) & 0x3F) << 6) | (byte(at + 2) & 0x3F);
                if (code >= 0x800) {
                    out.push_back({code, 3});
                    at += 3;
                    continue;
                }
            }
            out.push_back({kReplacement, 1});
            at += 1;
        } else if ((b0 & 0x08) == 0) {
            if (at + 3 < n && continuation(at + 1) && continuation(at + 2) &&
                continuation(at + 3)) {
                const std::uint32_t code = ((b0 & 0x07) << 18) | ((byte(at + 1) & 0x3F) << 12) |
                                           ((byte(at + 2) & 0x3F) << 6) | (byte(at + 3) & 0x3F);
                if (code >= 0x10000 && code <= 0x10FFFF) {
                    out.push_back({code, 4});
                    at += 4;
                    continue;
                }
            }
            out.push_back({kReplacement, 1});
            at += 1;
        } else {
            out.push_back({kReplacement, 1});
            at += 1;
        }
    }
    return out;
}

std::uint8_t unicode_class(std::uint32_t codepoint) noexcept { return lookup(codepoint); }

std::uint32_t unicode_fold_contraction(std::uint32_t codepoint) noexcept {
    if (codepoint == 0x017F) return 's';  // LATIN SMALL LETTER LONG S
    if (codepoint >= 'A' && codepoint <= 'Z') return codepoint + ('a' - 'A');
    return codepoint;
}

std::string unicode_lower(std::string_view text) {
    const auto cps = utf8_decode(text);
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < cps.size(); ++i) {
        const std::uint32_t cp = cps[i].code;
        if (cp == 0x03A3) {  // Final_Sigma: word-final capital sigma is ς.
            bool before_cased = false;
            for (std::size_t j = i; j-- > 0;) {
                if (is_case_ignorable(cps[j].code)) continue;
                before_cased = is_cased(cps[j].code);
                break;
            }
            bool after_cased = false;
            for (std::size_t j = i + 1; j < cps.size(); ++j) {
                if (is_case_ignorable(cps[j].code)) continue;
                after_cased = is_cased(cps[j].code);
                break;
            }
            if (before_cased && !after_cased) {
                encode_utf8(0x03C2, out);
                continue;
            }
        }
        if (const char* mapped =
                find_case_mapping(kLowerCaseMappings, std::size(kLowerCaseMappings), cp)) {
            out += mapped;
        } else {
            encode_utf8(cp, out);
        }
    }
    return out;
}

std::string unicode_upper(std::string_view text) {
    const auto cps = utf8_decode(text);
    std::string out;
    out.reserve(text.size());
    for (const auto& cp : cps) {
        if (const char* mapped =
                find_case_mapping(kUpperCaseMappings, std::size(kUpperCaseMappings), cp.code)) {
            out += mapped;
        } else {
            encode_utf8(cp.code, out);
        }
    }
    return out;
}

}  // namespace rocminfer::text
