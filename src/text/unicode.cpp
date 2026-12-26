#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <cstdlib>
#include <stdexcept>

namespace rocminfer::text::unicode_internal {
namespace {

bool is_ascii_whitespace(std::int32_t codepoint) noexcept {
    return codepoint == ' ' || codepoint == '\t' || codepoint == '\n' || codepoint == '\r' ||
           codepoint == '\v' || codepoint == '\f';
}

} // namespace

std::string normalize_nfc(std::string_view text) {
    // Every byte below 0x80 is a starter with combining class zero and takes part in no canonical
    // composition, so pure ASCII is already in NFC and utf8proc has nothing to do with it. The
    // scan is one pass the compiler vectorises against utf8proc's decode, map and recompose.
    bool ascii_only = true;
    for (const char byte : text) {
        if (static_cast<unsigned char>(byte) >= 0x80u) {
            ascii_only = false;
            break;
        }
    }
    if (ascii_only) { return std::string(text); }

    utf8proc_uint8_t* mapped = nullptr;
    const utf8proc_ssize_t result =
        utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                     static_cast<utf8proc_ssize_t>(text.size()), &mapped,
                     static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
    if (result < 0) {
        return std::string(text);
    }
    std::string normalized(reinterpret_cast<const char*>(mapped), static_cast<std::size_t>(result));
    std::free(mapped);
    return normalized;
}

CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset,
                                std::string_view context) {
    if (offset >= text.size()) {
        throw std::out_of_range("UTF-8 codepoint offset exceeds " + std::string(context));
    }
    const auto first = static_cast<unsigned char>(text[offset]);
    if (first < 0x80U) { return {first, offset, 1}; }
    utf8proc_int32_t codepoint = 0;
    const utf8proc_ssize_t length =
        utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data() + offset),
                         static_cast<utf8proc_ssize_t>(text.size() - offset), &codepoint);
    if (length < 0) {
        return {first, offset, 1};
    }
    if (length == 0) {
        throw std::invalid_argument("truncated UTF-8 sequence in " + std::string(context));
    }
    return CodepointSpan{codepoint, offset, static_cast<std::size_t>(length)};
}

std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context) {
    std::vector<CodepointSpan> codepoints;
    for (std::size_t offset = 0; offset < text.size();) {
        const CodepointSpan codepoint = utf8_codepoint_at(text, offset, context);
        codepoints.push_back(codepoint);
        offset += codepoint.length;
    }
    return codepoints;
}

std::string codepoint_to_utf8(std::int32_t codepoint) {
    utf8proc_uint8_t buffer[4];
    const utf8proc_ssize_t length = utf8proc_encode_char(codepoint, buffer);
    if (length <= 0) { throw std::invalid_argument("invalid Unicode codepoint"); }
    return {reinterpret_cast<const char*>(buffer), static_cast<std::size_t>(length)};
}

bool is_letter(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return (codepoint >= 'A' && codepoint <= 'Z') || (codepoint >= 'a' && codepoint <= 'z');
    }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
        return true;
    default:
        return false;
    }
}

bool is_uppercase_or_titlecase_letter(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return codepoint >= 'A' && codepoint <= 'Z';
    }
    const auto category = utf8proc_category(codepoint);
    return category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LT;
}

bool is_lowercase_letter(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return codepoint >= 'a' && codepoint <= 'z';
    }
    return utf8proc_category(codepoint) == UTF8PROC_CATEGORY_LL;
}

bool is_mark(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) { return false; }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
        return true;
    default:
        return false;
    }
}

bool is_number(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return codepoint >= '0' && codepoint <= '9';
    }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
        return true;
    default:
        return false;
    }
}

bool is_whitespace(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) { return is_ascii_whitespace(codepoint); }
    if (codepoint == 0x85) return true; // NEXT LINE is White_Space but has category Cc.
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_ZS:
    case UTF8PROC_CATEGORY_ZL:
    case UTF8PROC_CATEGORY_ZP:
        return true;
    default:
        return false;
    }
}

bool is_python_whitespace(std::int32_t codepoint) noexcept {
    return (codepoint >= 0x1c && codepoint <= 0x1f) || is_whitespace(codepoint);
}

} // namespace rocminfer::text::unicode_internal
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
        if (cp == 0x03A3) {  // Final_Sigma: word-final capital sigma is -é.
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

