#include "text/json.h"

#include "text/unicode.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocminfer::text {
namespace {

class JsonReader {
public:
    explicit JsonReader(std::string_view text) : text_(text) {}

    Value parse() {
        skip_space();
        Value value = parse_value(0);
        skip_space();
        if (pos_ != text_.size()) throw JsonError("trailing characters after JSON value");
        return value;
    }

private:
    void skip_space() {
        while (pos_ < text_.size() &&
               (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' ||
                text_[pos_] == '\r'))
            ++pos_;
    }

    char peek() const {
        if (pos_ >= text_.size()) throw JsonError("unexpected end of JSON input");
        return text_[pos_];
    }

    void expect(char c) {
        if (peek() != c) throw JsonError(std::string("expected '") + c + "' in JSON input");
        ++pos_;
    }

    Value parse_value(int depth) {
        if (depth > 64) throw JsonError("JSON nesting is too deep");
        const char c = peek();
        if (c == '{') return parse_object(depth);
        if (c == '[') return parse_array(depth);
        if (c == '"') return Value::string(parse_string());
        if (c == 't') {
            literal("true");
            return Value::boolean(true);
        }
        if (c == 'f') {
            literal("false");
            return Value::boolean(false);
        }
        if (c == 'n') {
            literal("null");
            return Value::none();
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw JsonError("unexpected character in JSON input");
    }

    void literal(std::string_view word) {
        if (text_.compare(pos_, word.size(), word) != 0)
            throw JsonError("invalid JSON literal");
        pos_ += word.size();
    }

    Value parse_object(int depth) {
        expect('{');
        std::vector<std::pair<std::string, Value>> items;
        skip_space();
        if (peek() == '}') {
            ++pos_;
            return Value::mapping(std::move(items));
        }
        while (true) {
            skip_space();
            std::string key = parse_string();
            skip_space();
            expect(':');
            skip_space();
            items.emplace_back(std::move(key), parse_value(depth + 1));
            skip_space();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect('}');
            break;
        }
        return Value::mapping(std::move(items));
    }

    Value parse_array(int depth) {
        expect('[');
        std::vector<Value> items;
        skip_space();
        if (peek() == ']') {
            ++pos_;
            return Value::list(std::move(items));
        }
        while (true) {
            skip_space();
            items.push_back(parse_value(depth + 1));
            skip_space();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect(']');
            break;
        }
        return Value::list(std::move(items));
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= text_.size()) throw JsonError("unterminated JSON string");
            const char c = text_[pos_++];
            if (c == '"') break;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= text_.size()) throw JsonError("unterminated JSON escape");
            const char e = text_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        // Surrogate pair: a high surrogate must be followed by
                        // an escaped low surrogate.
                        if (pos_ + 1 < text_.size() && text_[pos_] == '\\' &&
                            text_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            const std::uint32_t low = parse_hex4();
                            if (low < 0xDC00 || low > 0xDFFF)
                                throw JsonError("invalid low surrogate in JSON string");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    encode_utf8(cp, out);
                    break;
                }
                default: throw JsonError("invalid JSON escape");
            }
        }
        return out;
    }

    std::uint32_t parse_hex4() {
        if (pos_ + 4 > text_.size()) throw JsonError("truncated \\u escape");
        std::uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = text_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<std::uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<std::uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<std::uint32_t>(h - 'A' + 10);
            else throw JsonError("invalid hex digit in \\u escape");
        }
        return cp;
    }

    static void encode_utf8(std::uint32_t cp, std::string& out) {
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

    Value parse_number() {
        const std::size_t begin = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])))
            ++pos_;
        bool integral = true;
        if (pos_ < text_.size() && text_[pos_] == '.') {
            integral = false;
            ++pos_;
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])))
                ++pos_;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            integral = false;
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])))
                ++pos_;
        }
        const std::string literal(text_.substr(begin, pos_ - begin));
        if (literal.empty()) throw JsonError("invalid JSON number");
        if (integral) {
            std::int64_t parsed = 0;
            const auto result =
                std::from_chars(literal.data(), literal.data() + literal.size(), parsed);
            if (result.ec == std::errc() && result.ptr == literal.data() + literal.size())
                return Value::integer(parsed);
        }
        char* end = nullptr;
        const double parsed = std::strtod(literal.c_str(), &end);
        if (end != literal.c_str() + literal.size()) throw JsonError("invalid JSON number");
        return Value::real(parsed);
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

void append_json_string(const std::string& text, bool ensure_ascii, std::string& out) {
    out.push_back('"');
    auto escape_ascii_special = [&](unsigned char c) {
        switch (c) {
            case '"': out += "\\\""; return true;
            case '\\': out += "\\\\"; return true;
            case '\b': out += "\\b"; return true;
            case '\f': out += "\\f"; return true;
            case '\n': out += "\\n"; return true;
            case '\r': out += "\\r"; return true;
            case '\t': out += "\\t"; return true;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                    return true;
                }
                return false;
        }
    };
    if (!ensure_ascii) {
        // Python's ensure_ascii=False: every non-ASCII code point is written
        // as itself, so raw UTF-8 bytes pass through untouched.
        for (const char raw : text) {
            const auto c = static_cast<unsigned char>(raw);
            if (!escape_ascii_special(c)) out.push_back(raw);
        }
        out.push_back('"');
        return;
    }
    for (const auto& cp : utf8_decode(text)) {
        const std::uint32_t c = cp.code;
        if (c < 0x80) {
            escape_ascii_special(static_cast<unsigned char>(c));
        } else if (c < 0x10000) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            const std::uint32_t v = c - 0x10000;
            char buf[16];
            std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", 0xD800 + (v >> 10),
                          0xDC00 + (v & 0x3FF));
            out += buf;
        }
    }
    out.push_back('"');
}

void append_json(const Value& value, bool sort_keys, bool ensure_ascii, std::string& out) {
    switch (value.kind()) {
        case ValueKind::None: out += "null"; return;
        case ValueKind::Boolean: out += value.as_boolean() ? "true" : "false"; return;
        case ValueKind::Integer: out += std::to_string(value.as_integer()); return;
        case ValueKind::Float: out += python_float_repr(value.as_real()); return;
        case ValueKind::String: append_json_string(value.as_string(), ensure_ascii, out); return;
        case ValueKind::List: {
            out.push_back('[');
            const auto& items = value.as_list();
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i) out += ", ";
                append_json(items[i], sort_keys, ensure_ascii, out);
            }
            out.push_back(']');
            return;
        }
        case ValueKind::Dict: {
            out.push_back('{');
            auto items = value.as_dict();
            if (sort_keys) {
                std::sort(items.begin(), items.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i) out += ", ";
                append_json_string(items[i].first, ensure_ascii, out);
                out += ": ";
                append_json(items[i].second, sort_keys, ensure_ascii, out);
            }
            out.push_back('}');
            return;
        }
        case ValueKind::Undefined:
        case ValueKind::Namespace:
        case ValueKind::Function:
            throw JsonError("value is not JSON serializable");
    }
}

}  // namespace

std::string python_float_repr(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value < 0 ? "-inf" : "inf";
    const bool negative = std::signbit(value);
    const double magnitude = negative ? -value : value;

    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), magnitude);
    if (result.ec != std::errc()) throw JsonError("cannot format float");
    std::string text(buffer, result.ptr);

    // Split the shortest round-trip form into digits and the exponent of the
    // first digit (value = d[0].d[1:] * 10^exp10).
    std::string digits;
    int exp10 = 0;
    const std::size_t e_pos = text.find('e');
    if (e_pos != std::string::npos) {
        const std::string mantissa = text.substr(0, e_pos);
        const int exponent = std::stoi(text.substr(e_pos + 1));
        const std::size_t dot = mantissa.find('.');
        if (dot == std::string::npos) {
            digits = mantissa;
            exp10 = exponent;
        } else {
            digits = mantissa.substr(0, dot) + mantissa.substr(dot + 1);
            exp10 = exponent;
        }
    } else {
        const std::size_t dot = text.find('.');
        if (dot == std::string::npos) {
            digits = text;
            exp10 = static_cast<int>(text.size()) - 1;
        } else {
            const std::string integer_part = text.substr(0, dot);
            digits = integer_part + text.substr(dot + 1);
            exp10 = static_cast<int>(integer_part.size()) - 1;
        }
    }
    // Normalize: drop leading zeros (adjusting the exponent) and trailing
    // zeros of the significand.
    std::size_t first = digits.find_first_not_of('0');
    if (first == std::string::npos) {
        digits = "0";
        exp10 = 0;
    } else {
        exp10 -= static_cast<int>(first);
        digits.erase(0, first);
        while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    }

    std::string out;
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= 0) {
            const std::size_t integer_digits = static_cast<std::size_t>(exp10) + 1;
            if (digits.size() > integer_digits) {
                out = digits.substr(0, integer_digits) + "." + digits.substr(integer_digits);
            } else {
                out = digits + std::string(integer_digits - digits.size(), '0') + ".0";
            }
        } else {
            out = "0." + std::string(static_cast<std::size_t>(-exp10 - 1), '0') + digits;
        }
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        out += "e";
        out += exp10 < 0 ? "-" : "+";
        const int magnitude_exp = exp10 < 0 ? -exp10 : exp10;
        if (magnitude_exp < 10) out += "0";
        out += std::to_string(magnitude_exp);
    }
    return negative ? "-" + out : out;
}

Value json_parse(std::string_view text) { return JsonReader(text).parse(); }

std::string json_dumps(const Value& value, bool sort_keys, bool ensure_ascii) {
    std::string out;
    append_json(value, sort_keys, ensure_ascii, out);
    return out;
}

std::string json_dumps_template(const Value& value) {
    return json_dumps(value, /*sort_keys=*/false, /*ensure_ascii=*/false);
}

}  // namespace rocminfer::text
