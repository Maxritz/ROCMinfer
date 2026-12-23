#include "text/jinja.h"

#include "text/json.h"
#include "text/unicode.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocminfer::text {

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

// Attributes of a namespace() (and of the loop object). Shared mutable state:
// every Value handle of the namespace points at the same attributes.
struct NamespaceState {
    std::vector<std::pair<std::string, Value>> attrs;

    Value* find(std::string_view name) {
        for (auto& [key, value] : attrs)
            if (key == name) return &value;
        return nullptr;
    }
    const Value* find(std::string_view name) const {
        for (const auto& [key, value] : attrs)
            if (key == name) return &value;
        return nullptr;
    }
    void set(std::string name, Value value) {
        if (Value* slot = find(name)) {
            *slot = std::move(value);
            return;
        }
        attrs.emplace_back(std::move(name), std::move(value));
    }
};

// A callable value: a macro closure, a global function (namespace,
// raise_exception), or a bound method of a string or dict.
struct Callable {
    std::function<Value(const std::vector<Value>&,
                        const std::vector<std::pair<std::string, Value>>&)>
        call;
};

struct Value::Rep {
    ValueKind kind = ValueKind::Undefined;
    bool boolean = false;
    std::int64_t integer = 0;
    double number = 0.0;
    std::string string;
    std::vector<Value> list;
    std::vector<std::pair<std::string, Value>> dict;
    std::shared_ptr<NamespaceState> ns;
    std::shared_ptr<Callable> callable;
};

// The only code that touches Value's private representation.
struct ValueBuilder {
    static Value make(Value::Rep rep) {
        return Value(std::make_shared<const Value::Rep>(std::move(rep)));
    }
    static Value make_namespace(std::shared_ptr<NamespaceState> state) {
        Value::Rep rep;
        rep.kind = ValueKind::Namespace;
        rep.ns = std::move(state);
        return make(std::move(rep));
    }
    static Value make_function(std::shared_ptr<Callable> callable) {
        Value::Rep rep;
        rep.kind = ValueKind::Function;
        rep.callable = std::move(callable);
        return make(std::move(rep));
    }
    static const Value::Rep& rep(const Value& value) {
        static const Value::Rep kUndefined{};
        return value.rep_ ? *value.rep_ : kUndefined;
    }
    static std::shared_ptr<NamespaceState> ns_state(const Value& value) {
        return rep(value).ns;
    }
    static std::shared_ptr<Callable> callable(const Value& value) {
        return rep(value).callable;
    }
};

Value Value::undefined() { return Value(); }

Value Value::none() {
    Value::Rep rep;
    rep.kind = ValueKind::None;
    return ValueBuilder::make(std::move(rep));
}

Value Value::boolean(bool value) {
    Value::Rep rep;
    rep.kind = ValueKind::Boolean;
    rep.boolean = value;
    return ValueBuilder::make(std::move(rep));
}

Value Value::integer(std::int64_t value) {
    Value::Rep rep;
    rep.kind = ValueKind::Integer;
    rep.integer = value;
    return ValueBuilder::make(std::move(rep));
}

Value Value::real(double value) {
    Value::Rep rep;
    rep.kind = ValueKind::Float;
    rep.number = value;
    return ValueBuilder::make(std::move(rep));
}

Value Value::string(std::string value) {
    Value::Rep rep;
    rep.kind = ValueKind::String;
    rep.string = std::move(value);
    return ValueBuilder::make(std::move(rep));
}

Value Value::list(std::vector<Value> items) {
    Value::Rep rep;
    rep.kind = ValueKind::List;
    rep.list = std::move(items);
    return ValueBuilder::make(std::move(rep));
}

Value Value::mapping(std::vector<std::pair<std::string, Value>> items) {
    Value::Rep rep;
    rep.kind = ValueKind::Dict;
    rep.dict = std::move(items);
    return ValueBuilder::make(std::move(rep));
}

ValueKind Value::kind() const noexcept { return ValueBuilder::rep(*this).kind; }

bool Value::truthy() const {
    const Value::Rep& r = ValueBuilder::rep(*this);
    switch (r.kind) {
        case ValueKind::Undefined:
        case ValueKind::None: return false;
        case ValueKind::Boolean: return r.boolean;
        case ValueKind::Integer: return r.integer != 0;
        case ValueKind::Float: return r.number != 0.0;
        case ValueKind::String: return !r.string.empty();
        case ValueKind::List: return !r.list.empty();
        case ValueKind::Dict: return !r.dict.empty();
        case ValueKind::Namespace:
        case ValueKind::Function: return true;
    }
    return false;
}

bool Value::equals(const Value& other) const {
    const Value::Rep& a = ValueBuilder::rep(*this);
    const Value::Rep& b = ValueBuilder::rep(other);
    const bool a_num = a.kind == ValueKind::Integer || a.kind == ValueKind::Float ||
                       a.kind == ValueKind::Boolean;
    const bool b_num = b.kind == ValueKind::Integer || b.kind == ValueKind::Float ||
                       b.kind == ValueKind::Boolean;
    auto number = [](const Value::Rep& r) {
        return r.kind == ValueKind::Boolean ? (r.boolean ? 1.0 : 0.0)
               : r.kind == ValueKind::Integer ? static_cast<double>(r.integer)
                                            : r.number;
    };
    if (a_num && b_num) return number(a) == number(b);
    if (a.kind != b.kind) return false;
    switch (a.kind) {
        case ValueKind::Undefined:
        case ValueKind::None: return true;
        case ValueKind::String: return a.string == b.string;
        case ValueKind::List:
            if (a.list.size() != b.list.size()) return false;
            for (std::size_t i = 0; i < a.list.size(); ++i)
                if (!a.list[i].equals(b.list[i])) return false;
            return true;
        case ValueKind::Dict: {
            if (a.dict.size() != b.dict.size()) return false;
            for (const auto& [key, value] : a.dict) {
                bool found = false;
                for (const auto& [other_key, other_value] : b.dict) {
                    if (other_key == key) {
                        if (!value.equals(other_value)) return false;
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
            return true;
        }
        case ValueKind::Namespace: return a.ns == b.ns;
        case ValueKind::Function: return a.callable == b.callable;
        default: return false;
    }
}

namespace {

bool is_number_kind(ValueKind kind) {
    return kind == ValueKind::Integer || kind == ValueKind::Float || kind == ValueKind::Boolean;
}

double as_number(const Value& value) {
    switch (value.kind()) {
        case ValueKind::Integer: return static_cast<double>(value.as_integer());
        case ValueKind::Float: return value.as_real();
        case ValueKind::Boolean: return value.as_boolean() ? 1.0 : 0.0;
        default: throw JinjaError("value is not a number");
    }
}

// Python's str.isspace() set for str (Unicode): the Zs/Zl/Zp categories plus
// a few controls. Hard-coded because it is a fixed, small set.
bool is_python_space(std::uint32_t cp) {
    if (cp <= 0x7F)
        return cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F);
    switch (cp) {
        case 0x85: case 0xA0: case 0x1680: case 0x2028: case 0x2029: case 0x202F:
        case 0x205F: case 0x3000: return true;
        default: return cp >= 0x2000 && cp <= 0x200A;
    }
}

std::string utf8_encode(std::uint32_t cp) {
    std::string out;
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
    return out;
}

std::size_t codepoint_count(std::string_view text) { return utf8_decode(text).size(); }

// Python str.strip(chars): strips code points of the given set (Unicode
// whitespace when chars is empty).
std::string strip_text(std::string_view text, std::string_view chars, bool left, bool right) {
    const auto cps = utf8_decode(text);
    std::vector<std::uint32_t> char_set;
    for (const auto& cp : utf8_decode(chars)) char_set.push_back(cp.code);
    auto strippable = [&](std::uint32_t cp) {
        if (chars.empty()) return is_python_space(cp);
        return std::find(char_set.begin(), char_set.end(), cp) != char_set.end();
    };
    std::size_t begin = 0, end = cps.size();
    if (left)
        while (begin < end && strippable(cps[begin].code)) ++begin;
    if (right)
        while (end > begin && strippable(cps[end - 1].code)) --end;
    std::string out;
    for (std::size_t i = begin; i < end; ++i) out += utf8_encode(cps[i].code);
    return out;
}

// Python repr() of a string: single quotes unless the text holds a single
// quote and no double quote. Only ASCII control characters are escaped; every
// other byte is kept (Python keeps printable non-ASCII as-is).
std::string python_string_repr(const std::string& text) {
    const bool has_single = text.find('\'') != std::string::npos;
    const bool has_double = text.find('"') != std::string::npos;
    const char quote = (has_single && !has_double) ? '"' : '\'';
    std::string out(1, quote);
    for (const char raw : text) {
        const auto c = static_cast<unsigned char>(raw);
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c == static_cast<unsigned char>(quote)) {
                    out.push_back('\\');
                    out.push_back(raw);
                } else if (c < 0x20 || c == 0x7F) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\x%02x", c);
                    out += buf;
                } else {
                    out.push_back(raw);
                }
        }
    }
    out.push_back(quote);
    return out;
}

std::string python_repr(const Value& value) {
    switch (value.kind()) {
        case ValueKind::String: return python_string_repr(value.as_string());
        case ValueKind::List: {
            std::string out = "[";
            const auto& items = value.as_list();
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i) out += ", ";
                out += python_repr(items[i]);
            }
            out += "]";
            return out;
        }
        case ValueKind::Dict: {
            std::string out = "{";
            bool first = true;
            for (const auto& [key, item] : value.as_dict()) {
                if (!first) out += ", ";
                first = false;
                out += python_string_repr(key) + ": " + python_repr(item);
            }
            out += "}";
            return out;
        }
        case ValueKind::None: return "None";
        case ValueKind::Boolean: return value.as_boolean() ? "True" : "False";
        case ValueKind::Integer: return std::to_string(value.as_integer());
        case ValueKind::Float: return python_float_repr(value.as_real());
        case ValueKind::Undefined: return "";
        case ValueKind::Namespace: return "<Namespace>";
        case ValueKind::Function: return "<Macro>";
    }
    return "";
}

std::string value_to_string(const Value& value) {
    if (value.kind() == ValueKind::String) return value.as_string();
    return python_repr(value);
}

bool less_than(const Value& a, const Value& b) {
    if (is_number_kind(a.kind()) && is_number_kind(b.kind())) return as_number(a) < as_number(b);
    if (a.kind() == ValueKind::String && b.kind() == ValueKind::String)
        return a.as_string() < b.as_string();
    if (a.kind() == ValueKind::List && b.kind() == ValueKind::List) {
        const auto& x = a.as_list();
        const auto& y = b.as_list();
        for (std::size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
            if (less_than(x[i], y[i])) return true;
            if (less_than(y[i], x[i])) return false;
        }
        return x.size() < y.size();
    }
    throw JinjaError("values are not comparable");
}

bool contains(const Value& container, const Value& needle) {
    switch (container.kind()) {
        case ValueKind::String:
            return needle.kind() == ValueKind::String &&
                   container.as_string().find(needle.as_string()) != std::string::npos;
        case ValueKind::List:
            for (const auto& item : container.as_list())
                if (item.equals(needle)) return true;
            return false;
        case ValueKind::Dict:
            if (needle.kind() != ValueKind::String) return false;
            for (const auto& [key, value] : container.as_dict())
                if (key == needle.as_string()) return true;
            return false;
        case ValueKind::Undefined: return false;  // Python: iterates nothing
        default: throw JinjaError("argument is not iterable for the 'in' operator");
    }
}

bool apply_test_value(const std::string& name, const Value& value,
                      const std::vector<Value>& args);

}  // namespace

std::string Value::to_string() const { return value_to_string(*this); }

bool Value::as_boolean() const {
    if (kind() != ValueKind::Boolean) throw JinjaError("value is not a boolean");
    return ValueBuilder::rep(*this).boolean;
}
std::int64_t Value::as_integer() const {
    if (kind() != ValueKind::Integer) throw JinjaError("value is not an integer");
    return ValueBuilder::rep(*this).integer;
}
double Value::as_real() const {
    if (kind() != ValueKind::Float) throw JinjaError("value is not a float");
    return ValueBuilder::rep(*this).number;
}
const std::string& Value::as_string() const {
    if (kind() != ValueKind::String) throw JinjaError("value is not a string");
    return ValueBuilder::rep(*this).string;
}
const std::vector<Value>& Value::as_list() const {
    if (kind() != ValueKind::List) throw JinjaError("value is not a list");
    return ValueBuilder::rep(*this).list;
}
const std::vector<std::pair<std::string, Value>>& Value::as_dict() const {
    if (kind() != ValueKind::Dict) throw JinjaError("value is not a mapping");
    return ValueBuilder::rep(*this).dict;
}

// ---------------------------------------------------------------------------
// Template lexing: text/tag split with Jinja's whitespace control
// ---------------------------------------------------------------------------

namespace {

struct TemplateToken {
    enum class Kind { Text, Variable, Block } kind = Kind::Text;
    std::string text;  // literal text, or the tag's inner source
};

std::string normalize_newlines(std::string_view source) {
    std::string out;
    out.reserve(source.size());
    for (std::size_t i = 0; i < source.size(); ++i) {
        const char c = source[i];
        if (c == '\r') {
            if (i + 1 < source.size() && source[i + 1] == '\n') ++i;
            out.push_back('\n');
        } else {
            out.push_back(c);
        }
    }
    // keep_trailing_newline is false in the Hugging Face environment.
    if (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

std::string rstrip_ws(std::string_view text) {
    std::size_t end = text.size();
    while (end > 0 && is_ascii_space(text[end - 1])) --end;
    return std::string(text.substr(0, end));
}

std::string lstrip_ws(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_ascii_space(text[begin])) ++begin;
    return std::string(text.substr(begin));
}

bool all_space(std::string_view text) {
    for (const char c : text)
        if (!is_ascii_space(c)) return false;
    return true;
}

// Finds the end delimiter of a tag, skipping quoted string literals so a
// string containing the delimiter does not end the tag early.
std::size_t find_tag_end(const std::string& source, std::size_t pos, std::string_view close,
                         bool skip_strings) {
    while (pos < source.size()) {
        const char c = source[pos];
        if (skip_strings && (c == '\'' || c == '"')) {
            const char quote = c;
            ++pos;
            while (pos < source.size()) {
                if (source[pos] == '\\' && pos + 1 < source.size()) {
                    pos += 2;
                } else if (source[pos] == quote) {
                    ++pos;
                    break;
                } else {
                    ++pos;
                }
            }
            continue;
        }
        if (source.compare(pos, close.size(), close) == 0) return pos;
        ++pos;
    }
    throw JinjaError("unclosed template tag");
}

std::vector<TemplateToken> lex_template(std::string_view source) {
    const std::string s = normalize_newlines(source);
    std::vector<TemplateToken> out;
    std::size_t pos = 0;
    bool line_starting = true;
    bool strip_next = false;  // previous tag ended with `-`
    while (pos < s.size()) {
        const std::size_t var = s.find("{{", pos);
        const std::size_t blk = s.find("{%", pos);
        const std::size_t com = s.find("{#", pos);
        std::size_t tag = std::string::npos;
        for (const std::size_t candidate : {var, blk, com})
            if (candidate != std::string::npos && (tag == std::string::npos || candidate < tag))
                tag = candidate;

        std::string text = s.substr(pos, (tag == std::string::npos ? s.size() : tag) - pos);
        if (strip_next) {
            text = lstrip_ws(text);
            strip_next = false;
        }
        char kind_char = 0;  // '{', '%' or '#'
        if (tag != std::string::npos) {
            kind_char = s[tag + 1];
            char strip_sign = 0;
            if (tag + 2 < s.size() && (s[tag + 2] == '-' || s[tag + 2] == '+'))
                strip_sign = s[tag + 2];
            if (strip_sign == '-') {
                text = rstrip_ws(text);
            } else if (strip_sign != '+' && kind_char != '{') {
                // lstrip_blocks: whitespace between the line start and the tag.
                const std::size_t newline = text.rfind('\n');
                const std::size_t line_begin = newline == std::string::npos ? 0 : newline + 1;
                if ((line_begin > 0 || line_starting) && all_space(text.substr(line_begin)))
                    text.resize(line_begin);
            }
            pos = tag + 2 + (strip_sign ? 1 : 0);
        } else {
            pos = s.size();
        }
        if (!text.empty()) out.push_back({TemplateToken::Kind::Text, std::move(text)});
        if (kind_char == 0) break;

        const bool is_comment = kind_char == '#';
        const std::string_view close = kind_char == '{' ? "}}" : kind_char == '%' ? "%}" : "#}";
        const std::size_t end = find_tag_end(s, pos, close, !is_comment);
        std::string inner = s.substr(pos, end - pos);
        char end_sign = 0;
        if (!inner.empty() && (inner.back() == '-' || inner.back() == '+')) {
            end_sign = inner.back();
            inner.pop_back();
        }
        pos = end + close.size();
        if (end_sign == '-') {
            strip_next = true;
        } else if (end_sign != '+' && kind_char != '{') {
            // trim_blocks: one newline directly after a block or comment tag.
            if (pos < s.size() && s[pos] == '\n') ++pos;
        }
        line_starting = pos > 0 && s[pos - 1] == '\n';
        if (is_comment) continue;
        if (!inner.empty() || kind_char == '{')
            out.push_back({kind_char == '{' ? TemplateToken::Kind::Variable
                                            : TemplateToken::Kind::Block,
                           std::move(inner)});
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tag lexing: the tokens inside {{ ... }} or {% ... %}
// ---------------------------------------------------------------------------

struct TagToken {
    enum class Kind { End, Name, Integer, Float, String, Operator };
    Kind kind = Kind::End;
    std::string text;  // name, operator or decoded string
    std::int64_t integer = 0;
    double number = 0.0;
};

std::string decode_string_literal(std::string_view body) {
    std::string out;
    for (std::size_t i = 0; i < body.size(); ++i) {
        const char c = body[i];
        if (c != '\\' || i + 1 >= body.size()) {
            out.push_back(c);
            continue;
        }
        const char e = body[++i];
        switch (e) {
            case 'n': out.push_back('\n'); break;
            case 't': out.push_back('\t'); break;
            case 'r': out.push_back('\r'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'v': out.push_back('\v'); break;
            case 'a': out.push_back('\a'); break;
            case '\\': out.push_back('\\'); break;
            case '\'': out.push_back('\''); break;
            case '"': out.push_back('"'); break;
            case '0': out.push_back('\0'); break;
            case 'x':
            case 'u':
            case 'U': {
                const std::size_t digits = e == 'x' ? 2 : e == 'u' ? 4 : 8;
                if (i + digits >= body.size()) {
                    out.push_back('\\');
                    out.push_back(e);
                    break;
                }
                std::uint32_t cp = 0;
                bool ok = true;
                for (std::size_t d = 0; d < digits; ++d) {
                    const char h = body[i + 1 + d];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= static_cast<std::uint32_t>(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= static_cast<std::uint32_t>(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= static_cast<std::uint32_t>(h - 'A' + 10);
                    else { ok = false; break; }
                }
                if (!ok) {
                    out.push_back('\\');
                    out.push_back(e);
                    break;
                }
                i += digits;
                out += utf8_encode(cp);
                break;
            }
            default:
                // Python's unicode-escape keeps unknown escapes as-is.
                out.push_back('\\');
                out.push_back(e);
        }
    }
    return out;
}

bool is_name_start(char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; }
bool is_name_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

std::vector<TagToken> lex_tag(std::string_view text) {
    std::vector<TagToken> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const char c = text[pos];
        if (is_ascii_space(c)) {
            ++pos;
            continue;
        }
        if (c == '\'' || c == '"') {
            const char quote = c;
            std::size_t end = pos + 1;
            while (end < text.size()) {
                if (text[end] == '\\' && end + 1 < text.size()) {
                    end += 2;
                } else if (text[end] == quote) {
                    ++end;
                    break;
                } else {
                    ++end;
                }
            }
            if (end > text.size() || end <= pos + 1 || text[end - 1] != quote)
                throw JinjaError("unterminated string literal in template tag");
            TagToken token;
            token.kind = TagToken::Kind::String;
            token.text = decode_string_literal(text.substr(pos + 1, end - pos - 2));
            out.push_back(std::move(token));
            pos = end;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            std::size_t end = pos;
            while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end]))) ++end;
            bool is_float = false;
            if (end + 1 < text.size() && text[end] == '.' &&
                std::isdigit(static_cast<unsigned char>(text[end + 1]))) {
                is_float = true;
                end += 2;
                while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end])))
                    ++end;
            }
            if (end < text.size() && (text[end] == 'e' || text[end] == 'E')) {
                std::size_t exp = end + 1;
                if (exp < text.size() && (text[exp] == '+' || text[exp] == '-')) ++exp;
                if (exp < text.size() && std::isdigit(static_cast<unsigned char>(text[exp]))) {
                    is_float = true;
                    end = exp;
                    while (end < text.size() &&
                           std::isdigit(static_cast<unsigned char>(text[end])))
                        ++end;
                }
            }
            TagToken token;
            const std::string literal(text.substr(pos, end - pos));
            if (is_float) {
                token.kind = TagToken::Kind::Float;
                token.number = std::stod(literal);
            } else {
                token.kind = TagToken::Kind::Integer;
                token.integer = std::stoll(literal);
            }
            out.push_back(std::move(token));
            pos = end;
            continue;
        }
        if (is_name_start(c)) {
            std::size_t end = pos;
            while (end < text.size() && is_name_char(text[end])) ++end;
            TagToken token;
            token.kind = TagToken::Kind::Name;
            token.text = std::string(text.substr(pos, end - pos));
            out.push_back(std::move(token));
            pos = end;
            continue;
        }
        static constexpr std::string_view kTwoChar[] = {"==", "!=", ">=", "<=", "//", "**"};
        std::string op;
        for (const std::string_view candidate : kTwoChar) {
            if (text.compare(pos, 2, candidate) == 0) {
                op = std::string(candidate);
                break;
            }
        }
        if (op.empty()) {
            static constexpr std::string_view kOneChar = "+-*/%~=.,:|()[]{}<>;";
            if (kOneChar.find(c) == std::string_view::npos)
                throw JinjaError(std::string("unexpected character in template tag: '") + c + "'");
            op = std::string(1, c);
        }
        TagToken token;
        token.kind = TagToken::Kind::Operator;
        token.text = std::move(op);
        pos += token.text.size();
        out.push_back(std::move(token));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Expression and statement AST
// ---------------------------------------------------------------------------

struct Expr;
using ExprPtr = std::unique_ptr<Expr>;

enum class ExprKind {
    Literal,
    Name,
    Attr,
    Item,
    Slice,
    Call,
    Filter,
    Test,
    Unary,
    Binary,
    Compare,
    Conditional,
    ListLit,
    TupleLit,
    DictLit,
};

struct Expr {
    ExprKind kind = ExprKind::Literal;
    Value literal;
    std::string name;  // Name / Attr attribute / Filter / Test / operator
    std::vector<ExprPtr> children;
    std::vector<std::pair<std::string, ExprPtr>> kwargs;
    std::vector<std::string> ops;  // Compare operators
    bool flag = false;            // negated test
};

ExprPtr make_expr(ExprKind kind) {
    auto expr = std::make_unique<Expr>();
    expr->kind = kind;
    return expr;
}

ExprPtr make_literal(Value value) {
    auto expr = make_expr(ExprKind::Literal);
    expr->literal = std::move(value);
    return expr;
}

struct Stmt;
using StmtPtr = std::unique_ptr<Stmt>;

enum class StmtKind { Text, Output, If, For, Set, SetAttr, SetBlock, Macro, Noop };

struct IfBranch {
    ExprPtr condition;  // null for else
    std::vector<StmtPtr> body;
};

struct Stmt {
    StmtKind kind = StmtKind::Noop;
    std::string text;                 // Text
    ExprPtr expr;                     // Output, Set value, For iterable
    ExprPtr test;                     // For `if` filter
    std::vector<IfBranch> branches;    // If
    std::vector<StmtPtr> body;         // For body, Macro body
    std::vector<StmtPtr> else_body;    // For else
    std::vector<std::string> targets;  // For targets, Macro parameters
    std::vector<ExprPtr> defaults;     // Macro defaults (aligned to trailing params)
    std::string name;                 // Set name / SetAttr base / Macro name
    std::string attr;                 // SetAttr attribute
};

StmtPtr make_stmt(StmtKind kind) {
    auto stmt = std::make_unique<Stmt>();
    stmt->kind = kind;
    return stmt;
}

// ---------------------------------------------------------------------------
// Tag parser (expressions and the header of a statement tag)
// ---------------------------------------------------------------------------

class TagParser {
public:
    explicit TagParser(std::vector<TagToken> tokens) : tokens_(std::move(tokens)) {
        tokens_.push_back(TagToken{});
    }

    TagParser() : tokens_{TagToken{}} {}

    static TagParser from_text(std::string_view text) { return TagParser(lex_tag(text)); }

    const TagToken& current() const { return tokens_[pos_]; }
    const TagToken& peek(std::size_t ahead = 1) const {
        const std::size_t index = pos_ + ahead;
        return index < tokens_.size() ? tokens_[index] : tokens_.back();
    }
    bool at_end() const { return current().kind == TagToken::Kind::End; }
    TagToken advance() {
        TagToken token = tokens_[pos_];
        if (pos_ + 1 < tokens_.size()) ++pos_;
        return token;
    }

    bool current_is_operator(std::string_view op) const {
        return current().kind == TagToken::Kind::Operator && current().text == op;
    }
    bool current_is_name(std::string_view name) const {
        return current().kind == TagToken::Kind::Name && current().text == name;
    }
    bool accept_operator(std::string_view op) {
        if (!current_is_operator(op)) return false;
        advance();
        return true;
    }
    bool accept_name(std::string_view name) {
        if (!current_is_name(name)) return false;
        advance();
        return true;
    }
    void expect_operator(std::string_view op) {
        if (!accept_operator(op))
            throw JinjaError(std::string("expected '") + std::string(op) + "' in template tag");
    }
    std::string expect_name() {
        if (current().kind != TagToken::Kind::Name)
            throw JinjaError("expected a name in template tag");
        return advance().text;
    }
    bool skip_if_name(std::string_view name) { return accept_name(name); }

    // expression := condexpr
    ExprPtr parse_expression(bool with_condexpr = true) {
        return with_condexpr ? parse_condexpr() : parse_or();
    }

    ExprPtr parse_condexpr() {
        ExprPtr expr = parse_or();
        while (current_is_name("if")) {
            advance();
            ExprPtr condition = parse_or();
            ExprPtr otherwise;
            if (accept_name("else")) otherwise = parse_condexpr();
            auto node = make_expr(ExprKind::Conditional);
            node->children.push_back(std::move(expr));
            node->children.push_back(std::move(condition));
            node->children.push_back(std::move(otherwise));
            expr = std::move(node);
        }
        return expr;
    }

    ExprPtr parse_or() {
        ExprPtr left = parse_and();
        while (accept_name("or")) {
            auto node = make_expr(ExprKind::Binary);
            node->name = "or";
            node->children.push_back(std::move(left));
            node->children.push_back(parse_and());
            left = std::move(node);
        }
        return left;
    }

    ExprPtr parse_and() {
        ExprPtr left = parse_not();
        while (accept_name("and")) {
            auto node = make_expr(ExprKind::Binary);
            node->name = "and";
            node->children.push_back(std::move(left));
            node->children.push_back(parse_not());
            left = std::move(node);
        }
        return left;
    }

    ExprPtr parse_not() {
        if (accept_name("not")) {
            auto node = make_expr(ExprKind::Unary);
            node->name = "not";
            node->children.push_back(parse_not());
            return node;
        }
        return parse_compare();
    }

    ExprPtr parse_compare() {
        ExprPtr expr = parse_math1();
        std::vector<std::string> ops;
        std::vector<ExprPtr> operands;
        while (true) {
            const TagToken& token = current();
            if (token.kind == TagToken::Kind::Operator &&
                (token.text == "==" || token.text == "!=" || token.text == ">" ||
                 token.text == ">=" || token.text == "<" || token.text == "<=")) {
                ops.push_back(advance().text);
                operands.push_back(parse_math1());
            } else if (accept_name("in")) {
                ops.emplace_back("in");
                operands.push_back(parse_math1());
            } else if (current_is_name("not") && peek().kind == TagToken::Kind::Name &&
                       peek().text == "in") {
                advance();
                advance();
                ops.emplace_back("notin");
                operands.push_back(parse_math1());
            } else {
                break;
            }
        }
        if (ops.empty()) return expr;
        auto node = make_expr(ExprKind::Compare);
        node->children.push_back(std::move(expr));
        for (auto& operand : operands) node->children.push_back(std::move(operand));
        node->ops = std::move(ops);
        return node;
    }

    ExprPtr parse_math1() {
        ExprPtr left = parse_concat();
        while (current().kind == TagToken::Kind::Operator &&
               (current().text == "+" || current().text == "-")) {
            const std::string op = advance().text;
            auto node = make_expr(ExprKind::Binary);
            node->name = op;
            node->children.push_back(std::move(left));
            node->children.push_back(parse_concat());
            left = std::move(node);
        }
        return left;
    }

    ExprPtr parse_concat() {
        ExprPtr left = parse_math2();
        while (accept_operator("~")) {
            auto node = make_expr(ExprKind::Binary);
            node->name = "~";
            node->children.push_back(std::move(left));
            node->children.push_back(parse_math2());
            left = std::move(node);
        }
        return left;
    }

    ExprPtr parse_math2() {
        ExprPtr left = parse_pow();
        while (current().kind == TagToken::Kind::Operator &&
               (current().text == "*" || current().text == "/" || current().text == "//" ||
                current().text == "%")) {
            const std::string op = advance().text;
            auto node = make_expr(ExprKind::Binary);
            node->name = op;
            node->children.push_back(std::move(left));
            node->children.push_back(parse_pow());
            left = std::move(node);
        }
        return left;
    }

    ExprPtr parse_pow() {
        ExprPtr left = parse_unary();
        while (accept_operator("**")) {
            auto node = make_expr(ExprKind::Binary);
            node->name = "**";
            node->children.push_back(std::move(left));
            node->children.push_back(parse_unary());
            left = std::move(node);
        }
        return left;
    }

    // Mirrors Jinja's parse_unary: an optional sign, then primary/postfix,
    // then filters and tests.
    ExprPtr parse_unary(bool with_filter = true) {
        ExprPtr node;
        if (current_is_operator("-") || current_is_operator("+")) {
            const bool negate = advance().text == "-";
            node = make_expr(ExprKind::Unary);
            node->name = negate ? "neg" : "pos";
            node->children.push_back(parse_unary(false));
        } else {
            node = parse_primary();
        }
        node = parse_postfix(std::move(node));
        if (with_filter) node = parse_filter_expr(std::move(node));
        return node;
    }

    ExprPtr parse_primary() {
        const TagToken token = current();
        switch (token.kind) {
            case TagToken::Kind::Name: {
                advance();
                if (token.text == "true" || token.text == "True")
                    return make_literal(Value::boolean(true));
                if (token.text == "false" || token.text == "False")
                    return make_literal(Value::boolean(false));
                if (token.text == "none" || token.text == "None")
                    return make_literal(Value::none());
                auto node = make_expr(ExprKind::Name);
                node->name = token.text;
                return node;
            }
            case TagToken::Kind::String: {
                std::string joined = advance().text;
                while (current().kind == TagToken::Kind::String) joined += advance().text;
                return make_literal(Value::string(std::move(joined)));
            }
            case TagToken::Kind::Integer:
                advance();
                return make_literal(Value::integer(token.integer));
            case TagToken::Kind::Float:
                advance();
                return make_literal(Value::real(token.number));
            case TagToken::Kind::Operator:
                if (token.text == "(") {
                    advance();
                    ExprPtr inner = parse_tuple(true, false, true, {});
                    expect_operator(")");
                    return inner;
                }
                if (token.text == "[") return parse_list();
                if (token.text == "{") return parse_dict();
                break;
            default: break;
        }
        throw JinjaError("unexpected token in template expression");
    }

    ExprPtr parse_list() {
        expect_operator("[");
        auto node = make_expr(ExprKind::ListLit);
        while (!current_is_operator("]")) {
            if (!node->children.empty()) expect_operator(",");
            if (current_is_operator("]")) break;
            node->children.push_back(parse_expression());
        }
        expect_operator("]");
        return node;
    }

    ExprPtr parse_dict() {
        expect_operator("{");
        auto node = make_expr(ExprKind::DictLit);
        while (!current_is_operator("}")) {
            if (!node->children.empty()) expect_operator(",");
            if (current_is_operator("}")) break;
            node->children.push_back(parse_expression());
            expect_operator(":");
            node->children.push_back(parse_expression());
        }
        expect_operator("}");
        return node;
    }

    ExprPtr parse_postfix(ExprPtr node) {
        while (true) {
            if (current_is_operator(".")) {
                advance();
                if (current().kind == TagToken::Kind::Name) {
                    auto child = make_expr(ExprKind::Attr);
                    child->name = advance().text;
                    child->children.push_back(std::move(node));
                    node = std::move(child);
                } else if (current().kind == TagToken::Kind::Integer) {
                    auto child = make_expr(ExprKind::Item);
                    child->children.push_back(std::move(node));
                    child->children.push_back(make_literal(Value::integer(advance().integer)));
                    node = std::move(child);
                } else {
                    throw JinjaError("expected a name or number after '.'");
                }
            } else if (current_is_operator("[")) {
                advance();
                auto child = make_expr(ExprKind::Item);
                child->children.push_back(std::move(node));
                child->children.push_back(parse_subscribed());
                expect_operator("]");
                node = std::move(child);
            } else if (current_is_operator("(")) {
                node = parse_call(std::move(node));
            } else {
                break;
            }
        }
        return node;
    }

    ExprPtr parse_subscribed() {
        // [ index ] or [ start : stop (: step) ]
        if (accept_operator(":")) {
            auto slice = make_expr(ExprKind::Slice);
            slice->children.push_back(nullptr);
            if (!current_is_operator("]") && !current_is_operator(":") &&
                !current_is_operator(","))
                slice->children.push_back(parse_expression());
            else
                slice->children.push_back(nullptr);
            if (accept_operator(":")) {
                if (!current_is_operator("]") && !current_is_operator(","))
                    slice->children.push_back(parse_expression());
                else
                    slice->children.push_back(nullptr);
            }
            return slice;
        }
        ExprPtr first = parse_expression();
        if (!current_is_operator(":")) return first;
        advance();
        auto slice = make_expr(ExprKind::Slice);
        slice->children.push_back(std::move(first));
        if (!current_is_operator("]") && !current_is_operator(":") && !current_is_operator(","))
            slice->children.push_back(parse_expression());
        else
            slice->children.push_back(nullptr);
        if (accept_operator(":")) {
            if (!current_is_operator("]") && !current_is_operator(","))
                slice->children.push_back(parse_expression());
            else
                slice->children.push_back(nullptr);
        }
        return slice;
    }

    ExprPtr parse_call(ExprPtr callee) {
        auto node = make_expr(ExprKind::Call);
        node->children.push_back(std::move(callee));
        parse_call_arguments(*node);
        return node;
    }

    void parse_call_arguments(Expr& node) {
        expect_operator("(");
        bool first = true;
        while (!current_is_operator(")")) {
            if (!first) expect_operator(",");
            first = false;
            if (current_is_operator(")")) break;
            if (current().kind == TagToken::Kind::Name &&
                peek().kind == TagToken::Kind::Operator && peek().text == "=") {
                const std::string key = advance().text;
                advance();
                node.kwargs.emplace_back(key, parse_expression());
            } else {
                node.children.push_back(parse_expression());
            }
        }
        expect_operator(")");
    }

    ExprPtr parse_filter_expr(ExprPtr node) {
        while (true) {
            if (accept_operator("|")) {
                std::string name = expect_name();
                while (accept_operator(".")) name += "." + expect_name();
                auto filter = make_expr(ExprKind::Filter);
                filter->name = std::move(name);
                filter->children.push_back(std::move(node));
                if (current_is_operator("(")) parse_call_arguments(*filter);
                node = std::move(filter);
            } else if (current_is_name("is")) {
                advance();
                auto test = make_expr(ExprKind::Test);
                if (accept_name("not")) test->flag = true;
                test->name = expect_name();
                test->children.push_back(std::move(node));
                if (current_is_operator("(")) parse_call_arguments(*test);
                node = std::move(test);
            } else if (current_is_operator("(")) {
                node = parse_call(std::move(node));
            } else {
                break;
            }
        }
        return node;
    }

    // Parses a comma-separated tuple (a plain expression when there is no
    // comma). `explicit_parentheses` is true when the caller saw '('.
    ExprPtr parse_tuple(bool explicit_parentheses, bool simplified, bool with_condexpr,
                        const std::vector<std::string>& extra_end) {
        std::vector<ExprPtr> items;
        bool is_tuple = false;
        while (true) {
            if (!items.empty()) expect_operator(",");
            if (tuple_end(explicit_parentheses, extra_end)) break;
            items.push_back(simplified ? parse_primary()
                                      : parse_expression(with_condexpr));
            if (current_is_operator(",")) {
                is_tuple = true;
            } else {
                break;
            }
        }
        if (!is_tuple && items.size() == 1) return std::move(items.front());
        if (!is_tuple && items.empty() && !explicit_parentheses)
            throw JinjaError("expected an expression in template tag");
        auto node = make_expr(ExprKind::TupleLit);
        node->children = std::move(items);
        return node;
    }

    bool tuple_end(bool explicit_parentheses, const std::vector<std::string>& extra_end) {
        if (at_end()) return true;
        if (explicit_parentheses && current_is_operator(")")) return true;
        if (current_is_operator("]") || current_is_operator("}")) return true;
        for (const auto& name : extra_end)
            if (current_is_name(name)) return true;
        return false;
    }

private:
    std::vector<TagToken> tokens_;
    std::size_t pos_ = 0;
};

// ---------------------------------------------------------------------------
// Template parser
// ---------------------------------------------------------------------------

struct TemplateParser {
    std::vector<TemplateToken> tokens;
    std::size_t pos = 0;

    std::vector<StmtPtr> parse(const std::vector<TemplateToken>& in) {
        tokens = in;
        pos = 0;
        std::string terminator;
        std::vector<StmtPtr> body = parse_body({}, &terminator, nullptr);
        if (!terminator.empty()) throw JinjaError("unexpected '" + terminator + "'");
        return body;
    }

    std::vector<StmtPtr> parse_body(const std::vector<std::string>& terminators,
                                   std::string* terminator, TagParser* terminator_tag) {
        std::vector<StmtPtr> body;
        terminator->clear();
        while (pos < tokens.size()) {
            const TemplateToken& token = tokens[pos];
            if (token.kind == TemplateToken::Kind::Text) {
                auto stmt = make_stmt(StmtKind::Text);
                stmt->text = token.text;
                body.push_back(std::move(stmt));
                ++pos;
                continue;
            }
            if (token.kind == TemplateToken::Kind::Variable) {
                ++pos;
                TagParser tag = TagParser::from_text(token.text);
                auto stmt = make_stmt(StmtKind::Output);
                stmt->expr = parse_print(tag);
                if (!tag.at_end()) throw JinjaError("unexpected token after {{ expression }}");
                body.push_back(std::move(stmt));
                continue;
            }
            // Block tag: dispatch on its keyword.
            TagParser tag = TagParser::from_text(token.text);
            const std::string keyword = tag.expect_name();
            bool is_terminator = false;
            for (const auto& term : terminators)
                if (keyword == term) is_terminator = true;
            if (is_terminator) {
                ++pos;
                *terminator = keyword;
                if (terminator_tag) *terminator_tag = std::move(tag);
                return body;
            }
            ++pos;
            body.push_back(parse_statement(keyword, tag));
        }
        return body;
    }

    ExprPtr parse_print(TagParser& tag) {
        std::vector<ExprPtr> items;
        while (!tag.at_end()) {
            if (!items.empty()) tag.expect_operator(",");
            if (tag.at_end()) break;
            items.push_back(tag.parse_expression());
        }
        if (items.empty()) throw JinjaError("empty {{ }} expression");
        if (items.size() == 1) return std::move(items.front());
        auto node = make_expr(ExprKind::TupleLit);
        node->children = std::move(items);
        return node;
    }

    StmtPtr parse_statement(const std::string& keyword, TagParser& tag) {
        if (keyword == "if") return parse_if(tag);
        if (keyword == "for") return parse_for(tag);
        if (keyword == "set") return parse_set(tag);
        if (keyword == "macro") return parse_macro(tag);
        if (keyword == "generation" || keyword == "endgeneration") {
            // Hugging Face assistant-mask markers: no effect on the text.
            if (!tag.at_end()) throw JinjaError("unexpected token in generation tag");
            return make_stmt(StmtKind::Noop);
        }
        throw JinjaError("unsupported template tag '" + keyword + "'");
    }

    StmtPtr parse_if(TagParser& tag) {
        auto stmt = make_stmt(StmtKind::If);
        ExprPtr condition = tag.parse_tuple(false, false, false, {});
        if (!tag.at_end()) throw JinjaError("unexpected token in if tag");
        while (true) {
            std::string terminator;
            TagParser terminator_tag;
            auto body = parse_body({"elif", "else", "endif"}, &terminator, &terminator_tag);
            stmt->branches.push_back({std::move(condition), std::move(body)});
            if (terminator == "elif") {
                condition = terminator_tag.parse_tuple(false, false, false, {});
                if (!terminator_tag.at_end()) throw JinjaError("unexpected token in elif tag");
                continue;
            }
            if (terminator == "else") {
                std::string end;
                stmt->else_body = parse_body({"endif"}, &end, nullptr);
                if (end != "endif") throw JinjaError("unterminated 'if'");
            }
            if (terminator != "elif" && terminator != "else" && terminator != "endif")
                throw JinjaError("unterminated 'if'");
            break;
        }
        return stmt;
    }

    StmtPtr parse_for(TagParser& tag) {
        auto stmt = make_stmt(StmtKind::For);
        stmt->targets.push_back(tag.expect_name());
        while (tag.accept_operator(",")) stmt->targets.push_back(tag.expect_name());
        if (!tag.accept_name("in")) throw JinjaError("expected 'in' in for tag");
        stmt->expr = tag.parse_tuple(false, false, false, {"recursive"});
        if (tag.accept_name("if")) stmt->test = tag.parse_expression();
        if (tag.accept_name("recursive"))
            throw JinjaError("recursive for loops are not supported");
        if (!tag.at_end()) throw JinjaError("unexpected token in for tag");
        std::string terminator;
        stmt->body = parse_body({"else", "endfor"}, &terminator, nullptr);
        if (terminator == "else") {
            std::string end;
            stmt->else_body = parse_body({"endfor"}, &end, nullptr);
            if (end != "endfor") throw JinjaError("unterminated 'for'");
        }
        return stmt;
    }

    StmtPtr parse_set(TagParser& tag) {
        const std::string target = tag.expect_name();
        if (tag.accept_operator(".")) {
            auto stmt = make_stmt(StmtKind::SetAttr);
            stmt->name = target;
            stmt->attr = tag.expect_name();
            tag.expect_operator("=");
            stmt->expr = tag.parse_tuple(false, false, true, {});
            if (!tag.at_end()) throw JinjaError("unexpected token in set tag");
            return stmt;
        }
        if (!tag.accept_operator("=")) {
            // {% set name %}...{% endset %}: the block body becomes the value.
            if (!tag.at_end()) throw JinjaError("set filters on blocks are not supported");
            auto stmt = make_stmt(StmtKind::SetBlock);
            stmt->name = target;
            std::string terminator;
            stmt->body = parse_body({"endset"}, &terminator, nullptr);
            if (terminator != "endset") throw JinjaError("unterminated 'set' block");
            return stmt;
        }
        auto stmt = make_stmt(StmtKind::Set);
        stmt->name = target;
        stmt->expr = tag.parse_tuple(false, false, true, {});
        if (!tag.at_end()) throw JinjaError("unexpected token in set tag");
        return stmt;
    }

    StmtPtr parse_macro(TagParser& tag) {
        auto stmt = make_stmt(StmtKind::Macro);
        stmt->name = tag.expect_name();
        tag.expect_operator("(");
        bool first = true;
        while (!tag.current_is_operator(")")) {
            if (!first) tag.expect_operator(",");
            first = false;
            stmt->targets.push_back(tag.expect_name());
            if (tag.accept_operator("=")) {
                stmt->defaults.push_back(tag.parse_expression());
            } else if (!stmt->defaults.empty()) {
                throw JinjaError("non-default argument follows default argument");
            }
        }
        tag.expect_operator(")");
        if (!tag.at_end()) throw JinjaError("unexpected token in macro tag");
        std::string terminator;
        stmt->body = parse_body({"endmacro"}, &terminator, nullptr);
        if (terminator != "endmacro") throw JinjaError("unterminated 'macro'");
        return stmt;
    }
};

// ---------------------------------------------------------------------------
// Frames and rendering
// ---------------------------------------------------------------------------

struct Frame {
    std::vector<std::pair<std::string, Value>> vars;

    Value* find(std::string_view name) {
        for (auto it = vars.rbegin(); it != vars.rend(); ++it)
            if (it->first == name) return &it->second;
        return nullptr;
    }
    void set(std::string name, Value value) {
        for (auto& [key, slot] : vars) {
            if (key == name) {
                slot = std::move(value);
                return;
            }
        }
        vars.emplace_back(std::move(name), std::move(value));
    }
};

struct MacroDef {
    const Stmt* stmt = nullptr;
    std::vector<std::shared_ptr<Frame>> captured;
};

struct RenderState {
    std::string output;
    std::vector<std::shared_ptr<Frame>> scopes;

    // -- scope helpers ------------------------------------------------------
    Value lookup(std::string_view name) const {
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it)
            if (Value* value = (*it)->find(name)) return *value;
        return Value::undefined();
    }
    void set_local(std::string name, Value value) {
        scopes.back()->set(std::move(name), std::move(value));
    }

    // -- evaluation --------------------------------------------------------
    Value eval(const Expr& expr);
    void exec(const Stmt& stmt);
    void exec_body(const std::vector<StmtPtr>& body) {
        for (const auto& stmt : body) exec(*stmt);
    }
    Value call(const Value& callee, std::vector<Value> args,
               std::vector<std::pair<std::string, Value>> kwargs);
    Value call_macro(const MacroDef& def, const std::vector<Value>& args,
                     const std::vector<std::pair<std::string, Value>>& kwargs);
    void bind_targets(Frame& frame, const std::vector<std::string>& targets, const Value& item);
};

Value binary_operator(const std::string& op, const Value& a, const Value& b) {
    if (op == "~") return Value::string(a.to_string() + b.to_string());
    if (op == "+") {
        if (a.kind() == ValueKind::String && b.kind() == ValueKind::String)
            return Value::string(a.as_string() + b.as_string());
        if (a.kind() == ValueKind::List && b.kind() == ValueKind::List) {
            std::vector<Value> items = a.as_list();
            for (const auto& item : b.as_list()) items.push_back(item);
            return Value::list(std::move(items));
        }
        if (a.kind() == ValueKind::Integer && b.kind() == ValueKind::Integer)
            return Value::integer(a.as_integer() + b.as_integer());
        if (is_number_kind(a.kind()) && is_number_kind(b.kind()))
            return Value::real(as_number(a) + as_number(b));
        throw JinjaError("unsupported operand types for +");
    }
    if (op == "-") {
        if (a.kind() == ValueKind::Integer && b.kind() == ValueKind::Integer)
            return Value::integer(a.as_integer() - b.as_integer());
        if (is_number_kind(a.kind()) && is_number_kind(b.kind()))
            return Value::real(as_number(a) - as_number(b));
        throw JinjaError("unsupported operand types for -");
    }
    if (op == "*") {
        if (a.kind() == ValueKind::Integer && b.kind() == ValueKind::Integer)
            return Value::integer(a.as_integer() * b.as_integer());
        if (a.kind() == ValueKind::String && b.kind() == ValueKind::Integer) {
            std::string out;
            for (std::int64_t i = 0; i < b.as_integer(); ++i) out += a.as_string();
            return Value::string(std::move(out));
        }
        if (is_number_kind(a.kind()) && is_number_kind(b.kind()))
            return Value::real(as_number(a) * as_number(b));
        throw JinjaError("unsupported operand types for *");
    }
    if (op == "/") {
        if (!is_number_kind(a.kind()) || !is_number_kind(b.kind()))
            throw JinjaError("unsupported operand types for /");
        const double divisor = as_number(b);
        if (divisor == 0.0) throw JinjaError("division by zero");
        return Value::real(as_number(a) / divisor);
    }
    if (op == "//") {
        if (a.kind() == ValueKind::Integer && b.kind() == ValueKind::Integer) {
            if (b.as_integer() == 0) throw JinjaError("division by zero");
            std::int64_t q = a.as_integer() / b.as_integer();
            if ((a.as_integer() % b.as_integer() != 0) && ((a.as_integer() < 0) != (b.as_integer() < 0)))
                --q;
            return Value::integer(q);
        }
        throw JinjaError("unsupported operand types for //");
    }
    if (op == "%") {
        if (a.kind() == ValueKind::Integer && b.kind() == ValueKind::Integer) {
            if (b.as_integer() == 0) throw JinjaError("division by zero");
            std::int64_t r = a.as_integer() % b.as_integer();
            if (r != 0 && ((r < 0) != (b.as_integer() < 0))) r += b.as_integer();
            return Value::integer(r);
        }
        throw JinjaError("unsupported operand types for %");
    }
    if (op == "**") {
        if (a.kind() == ValueKind::Integer && b.kind() == ValueKind::Integer &&
            b.as_integer() >= 0) {
            std::int64_t result = 1;
            for (std::int64_t i = 0; i < b.as_integer(); ++i) result *= a.as_integer();
            return Value::integer(result);
        }
        return Value::real(std::pow(as_number(a), as_number(b)));
    }
    throw JinjaError("unknown operator " + op);
}

bool compare_values(const std::string& op, const Value& a, const Value& b) {
    if (op == "==") return a.equals(b);
    if (op == "!=") return !a.equals(b);
    if (op == ">") return less_than(b, a);
    if (op == ">=") return !less_than(a, b);
    if (op == "<") return less_than(a, b);
    if (op == "<=") return !less_than(b, a);
    if (op == "in") return contains(b, a);
    if (op == "notin") return !contains(b, a);
    throw JinjaError("unknown comparison operator " + op);
}

std::vector<Value> iterate(const Value& value) {
    switch (value.kind()) {
        case ValueKind::List: return value.as_list();
        case ValueKind::Dict: {
            std::vector<Value> keys;
            keys.reserve(value.as_dict().size());
            for (const auto& [key, item] : value.as_dict()) keys.push_back(Value::string(key));
            return keys;
        }
        case ValueKind::String: {
            std::vector<Value> chars;
            for (const auto& cp : utf8_decode(value.as_string()))
                chars.push_back(Value::string(utf8_encode(cp.code)));
            return chars;
        }
        case ValueKind::Undefined: return {};
        default: throw JinjaError("value is not iterable");
    }
}

Value get_attr(const Value& object, const std::string& name);

Value make_bound_function(std::function<Value(
    const std::vector<Value>&, const std::vector<std::pair<std::string, Value>>&)> fn) {
    auto callable = std::make_shared<Callable>();
    callable->call = std::move(fn);
    return ValueBuilder::make_function(std::move(callable));
}

Value make_string_method(const std::string& receiver, const std::string& name) {
    if (name == "strip" || name == "lstrip" || name == "rstrip") {
        return make_bound_function([receiver, name](
                                       const std::vector<Value>& args,
                                       const std::vector<std::pair<std::string, Value>>&) {
            const std::string chars = args.empty() ? "" : args[0].to_string();
            const bool left = name == "strip" || name == "lstrip";
            const bool right = name == "strip" || name == "rstrip";
            return Value::string(strip_text(receiver, chars, left, right));
        });
    }
    if (name == "split") {
        return make_bound_function([receiver](const std::vector<Value>& args,
                                              const std::vector<std::pair<std::string, Value>>&) {
            std::vector<Value> parts;
            if (args.empty()) {
                // Python str.split(): runs of Unicode whitespace, no empty fields.
                const auto cps = utf8_decode(receiver);
                std::size_t at = 0;
                while (at < cps.size()) {
                    while (at < cps.size() && is_python_space(cps[at].code)) ++at;
                    const std::size_t begin = at;
                    while (at < cps.size() && !is_python_space(cps[at].code)) ++at;
                    if (at > begin) {
                        std::string word;
                        for (std::size_t i = begin; i < at; ++i) word += utf8_encode(cps[i].code);
                        parts.push_back(Value::string(std::move(word)));
                    }
                }
                return Value::list(std::move(parts));
            }
            const std::string sep = args[0].to_string();
            if (sep.empty()) throw JinjaError("empty separator");
            std::size_t begin = 0;
            while (true) {
                const std::size_t found = receiver.find(sep, begin);
                if (found == std::string::npos) {
                    parts.push_back(Value::string(receiver.substr(begin)));
                    break;
                }
                parts.push_back(Value::string(receiver.substr(begin, found - begin)));
                begin = found + sep.size();
            }
            return Value::list(std::move(parts));
        });
    }
    if (name == "startswith" || name == "endswith") {
        return make_bound_function([receiver, name](
                                       const std::vector<Value>& args,
                                       const std::vector<std::pair<std::string, Value>>&) {
            if (args.empty()) throw JinjaError(name + "() needs a prefix");
            const std::string& prefix = args[0].as_string();
            const bool match =
                name == "startswith"
                    ? receiver.rfind(prefix, 0) == 0
                    : (receiver.size() >= prefix.size() &&
                       receiver.compare(receiver.size() - prefix.size(), prefix.size(),
                                        prefix) == 0);
            return Value::boolean(match);
        });
    }
    if (name == "replace") {
        return make_bound_function([receiver](const std::vector<Value>& args,
                                              const std::vector<std::pair<std::string, Value>>&) {
            if (args.size() < 2) throw JinjaError("replace() needs two arguments");
            const std::string old = args[0].as_string();
            const std::string replacement = args[1].as_string();
            if (old.empty()) return Value::string(receiver);
            std::string out;
            std::size_t begin = 0;
            while (true) {
                const std::size_t found = receiver.find(old, begin);
                if (found == std::string::npos) {
                    out += receiver.substr(begin);
                    break;
                }
                out += receiver.substr(begin, found - begin);
                out += replacement;
                begin = found + old.size();
            }
            return Value::string(std::move(out));
        });
    }
    if (name == "find") {
        return make_bound_function([receiver](const std::vector<Value>& args,
                                              const std::vector<std::pair<std::string, Value>>&) {
            if (args.empty()) throw JinjaError("find() needs an argument");
            const std::size_t found = receiver.find(args[0].as_string());
            return Value::integer(found == std::string::npos ? -1
                                                            : static_cast<std::int64_t>(found));
        });
    }
    if (name == "lower" || name == "upper") {
        return make_bound_function([receiver, name](
                                       const std::vector<Value>&,
                                       const std::vector<std::pair<std::string, Value>>&) {
            return Value::string(name == "lower" ? unicode_lower(receiver)
                                                 : unicode_upper(receiver));
        });
    }
    return Value::undefined();
}

Value make_dict_method(const Value& receiver, const std::string& name) {
    if (name == "get") {
        return make_bound_function([receiver](const std::vector<Value>& args,
                                              const std::vector<std::pair<std::string, Value>>&) {
            if (args.empty()) throw JinjaError("get() needs a key");
            const std::string& key = args[0].as_string();
            for (const auto& [k, v] : receiver.as_dict())
                if (k == key) return v;
            return args.size() > 1 ? args[1] : Value::none();
        });
    }
    if (name == "keys" || name == "values" || name == "items") {
        return make_bound_function([receiver, name](
                                       const std::vector<Value>&,
                                       const std::vector<std::pair<std::string, Value>>&) {
            std::vector<Value> out;
            for (const auto& [k, v] : receiver.as_dict()) {
                if (name == "keys") out.push_back(Value::string(k));
                else if (name == "values") out.push_back(v);
                else out.push_back(Value::list({Value::string(k), v}));
            }
            return Value::list(std::move(out));
        });
    }
    return Value::undefined();
}

Value get_attr(const Value& object, const std::string& name) {
    switch (object.kind()) {
        case ValueKind::Dict: {
            // Python: getattr first (dict methods), then item lookup.
            Value method = make_dict_method(object, name);
            if (!method.is_undefined()) return method;
            for (const auto& [key, value] : object.as_dict())
                if (key == name) return value;
            return Value::undefined();
        }
        case ValueKind::Namespace: {
            const auto state = ValueBuilder::ns_state(object);
            if (state)
                if (const Value* value = state->find(name)) return *value;
            return Value::undefined();
        }
        case ValueKind::String: return make_string_method(object.as_string(), name);
        case ValueKind::Undefined: throw JinjaError("'" + name + "' is undefined");
        default: return Value::undefined();
    }
}

std::vector<Value> slice_sequence(const std::vector<Value>& items,
                                 const std::optional<std::int64_t>& start,
                                 const std::optional<std::int64_t>& stop,
                                 const std::optional<std::int64_t>& step) {
    const std::int64_t length = static_cast<std::int64_t>(items.size());
    const std::int64_t stride = step.value_or(1);
    if (stride == 0) throw JinjaError("slice step cannot be zero");
    std::vector<Value> out;
    if (stride > 0) {
        std::int64_t begin = start.value_or(0);
        std::int64_t end = stop.value_or(length);
        if (begin < 0) begin += length;
        if (end < 0) end += length;
        begin = std::clamp<std::int64_t>(begin, 0, length);
        end = std::clamp<std::int64_t>(end, 0, length);
        for (std::int64_t i = begin; i < end; i += stride)
            out.push_back(items[static_cast<std::size_t>(i)]);
    } else {
        std::int64_t begin = start.value_or(length - 1);
        std::int64_t end = stop.value_or(-1);
        if (start.has_value() && begin < 0) begin += length;
        if (stop.has_value() && end < 0) end += length;
        begin = std::clamp<std::int64_t>(begin, -1, length - 1);
        end = std::clamp<std::int64_t>(end, -1, length - 1);
        for (std::int64_t i = begin; i > end; i += stride)
            out.push_back(items[static_cast<std::size_t>(i)]);
    }
    return out;
}

Value get_item(const Value& object, const Value& index) {
    switch (object.kind()) {
        case ValueKind::List: {
            const auto& items = object.as_list();
            if (index.kind() != ValueKind::Integer)
                throw JinjaError("list indices must be integers or slices");
            std::int64_t i = index.as_integer();
            if (i < 0) i += static_cast<std::int64_t>(items.size());
            if (i < 0 || i >= static_cast<std::int64_t>(items.size()))
                throw JinjaError("list index out of range");
            return items[static_cast<std::size_t>(i)];
        }
        case ValueKind::String: {
            const auto cps = utf8_decode(object.as_string());
            if (index.kind() != ValueKind::Integer)
                throw JinjaError("string indices must be integers or slices");
            std::int64_t i = index.as_integer();
            if (i < 0) i += static_cast<std::int64_t>(cps.size());
            if (i < 0 || i >= static_cast<std::int64_t>(cps.size()))
                throw JinjaError("string index out of range");
            return Value::string(utf8_encode(cps[static_cast<std::size_t>(i)].code));
        }
        case ValueKind::Dict: {
            if (index.kind() != ValueKind::String) return Value::undefined();
            for (const auto& [key, value] : object.as_dict())
                if (key == index.as_string()) return value;
            return Value::undefined();
        }
        case ValueKind::Namespace: {
            const auto state = ValueBuilder::ns_state(object);
            if (state && index.kind() == ValueKind::String)
                if (const Value* value = state->find(index.as_string())) return *value;
            return Value::undefined();
        }
        case ValueKind::Undefined: throw JinjaError("value is undefined");
        default: throw JinjaError("value is not subscriptable");
    }
}

Value get_slice(const Value& object, const Expr& slice, RenderState& state) {
    auto part = [&](std::size_t index) -> std::optional<std::int64_t> {
        if (index >= slice.children.size() || !slice.children[index]) return std::nullopt;
        return state.eval(*slice.children[index]).as_integer();
    };
    const auto start = part(0);
    const auto stop = part(1);
    const auto step = part(2);
    if (object.kind() == ValueKind::List)
        return Value::list(slice_sequence(object.as_list(), start, stop, step));
    if (object.kind() == ValueKind::String) {
        const auto cps = utf8_decode(object.as_string());
        std::vector<Value> chars;
        chars.reserve(cps.size());
        for (const auto& cp : cps) chars.push_back(Value::string(utf8_encode(cp.code)));
        std::string out;
        for (const auto& item : slice_sequence(chars, start, stop, step))
            out += item.as_string();
        return Value::string(std::move(out));
    }
    throw JinjaError("value is not sliceable");
}

// -- filters ---------------------------------------------------------------

Value apply_filter(const std::string& name, const Value& value, const std::vector<Value>& args,
                   const std::vector<std::pair<std::string, Value>>& kwargs) {
    if (name == "trim") {
        const std::string chars = args.empty() ? "" : args[0].to_string();
        return Value::string(strip_text(value.to_string(), chars, true, true));
    }
    if (name == "length" || name == "count") {
        switch (value.kind()) {
            case ValueKind::String:
                return Value::integer(static_cast<std::int64_t>(codepoint_count(value.as_string())));
            case ValueKind::List:
                return Value::integer(static_cast<std::int64_t>(value.as_list().size()));
            case ValueKind::Dict:
                return Value::integer(static_cast<std::int64_t>(value.as_dict().size()));
            case ValueKind::Undefined: return Value::integer(0);
            default: throw JinjaError("value has no length");
        }
    }
    if (name == "default" || name == "d") {
        const Value fallback = args.empty() ? Value::string("") : args[0];
        const bool boolean = args.size() > 1 && args[1].truthy();
        if (value.is_undefined() || (boolean && !value.truthy())) return fallback;
        return value;
    }
    if (name == "tojson") return Value::string(json_dumps_template(value));
    if (name == "safe") return value;
    if (name == "string") return Value::string(value.to_string());
    if (name == "items") {
        if (value.is_undefined()) return Value::list({});
        if (value.kind() != ValueKind::Dict)
            throw JinjaError("can only get item pairs from a mapping");
        std::vector<Value> out;
        for (const auto& [key, item] : value.as_dict())
            out.push_back(Value::list({Value::string(key), item}));
        return Value::list(std::move(out));
    }
    if (name == "sort") {
        bool reverse = false;
        bool case_sensitive = false;
        std::string attribute;
        std::size_t positional = 0;
        for (const auto& arg : args) {
            if (positional == 0) reverse = arg.truthy();
            else if (positional == 1) case_sensitive = arg.truthy();
            else if (positional == 2) attribute = arg.to_string();
            ++positional;
        }
        for (const auto& [key, item] : kwargs) {
            if (key == "reverse") reverse = item.truthy();
            else if (key == "case_sensitive") case_sensitive = item.truthy();
            else if (key == "attribute") attribute = item.to_string();
        }
        std::vector<Value> items = iterate(value);
        auto key_of = [&](const Value& item) -> Value {
            Value key = item;
            std::size_t begin = 0;
            while (!attribute.empty() && begin <= attribute.size()) {
                const std::size_t dot = attribute.find('.', begin);
                const std::string part = attribute.substr(
                    begin, dot == std::string::npos ? std::string::npos : dot - begin);
                // Jinja's attrgetter turns digit-only parts into item indices.
                const bool numeric =
                    !part.empty() &&
                    std::all_of(part.begin(), part.end(),
                                [](unsigned char c) { return std::isdigit(c) != 0; });
                key = numeric ? get_item(key, Value::integer(std::stoll(part)))
                              : get_attr(key, part);
                if (key.is_undefined() || dot == std::string::npos) break;
                begin = dot + 1;
            }
            if (!case_sensitive && key.kind() == ValueKind::String) {
                std::string lower = key.as_string();
                for (char& c : lower)
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                return Value::string(std::move(lower));
            }
            return key;
        };
        std::stable_sort(items.begin(), items.end(), [&](const Value& a, const Value& b) {
            return reverse ? less_than(key_of(b), key_of(a)) : less_than(key_of(a), key_of(b));
        });
        return Value::list(std::move(items));
    }
    if (name == "reject" || name == "select") {
        if (args.empty()) throw JinjaError(name + " requires a test name");
        const std::string test_name = args[0].to_string();
        const std::vector<Value> test_args(args.begin() + 1, args.end());
        std::vector<Value> out;
        for (const auto& item : iterate(value)) {
            const bool matches = apply_test_value(test_name, item, test_args);
            if (name == "reject" ? !matches : matches) out.push_back(item);
        }
        return Value::list(std::move(out));
    }
    if (name == "replace") {
        if (args.size() < 2) throw JinjaError("replace requires two arguments");
        const Value replaced = make_string_method(value.to_string(), "replace");
        return ValueBuilder::callable(replaced)->call(args, {});
    }
    if (name == "join") {
        const std::string separator = args.empty() ? "" : args[0].to_string();
        std::string out;
        bool first = true;
        for (const auto& item : iterate(value)) {
            if (!first) out += separator;
            first = false;
            out += item.to_string();
        }
        return Value::string(std::move(out));
    }
    if (name == "first") {
        const auto items = iterate(value);
        return items.empty() ? Value::undefined() : items.front();
    }
    if (name == "last") {
        const auto items = iterate(value);
        return items.empty() ? Value::undefined() : items.back();
    }
    if (name == "list") return Value::list(iterate(value));
    if (name == "lower" || name == "upper") {
        const Value method = make_string_method(value.to_string(), name);
        return ValueBuilder::callable(method)->call({}, {});
    }
    throw JinjaError("unknown filter '" + name + "'");
}

// -- tests -----------------------------------------------------------------

bool apply_test_value(const std::string& name, const Value& value,
                      const std::vector<Value>& args) {
    if (name == "defined") return !value.is_undefined();
    if (name == "undefined") return value.is_undefined();
    if (name == "none") return value.kind() == ValueKind::None;
    if (name == "boolean") return value.kind() == ValueKind::Boolean;
    if (name == "true") return value.kind() == ValueKind::Boolean && value.as_boolean();
    if (name == "false") return value.kind() == ValueKind::Boolean && !value.as_boolean();
    if (name == "string") return value.kind() == ValueKind::String;
    if (name == "mapping") return value.kind() == ValueKind::Dict;
    if (name == "number")
        return value.kind() == ValueKind::Integer || value.kind() == ValueKind::Float ||
               value.kind() == ValueKind::Boolean;
    if (name == "integer") return value.kind() == ValueKind::Integer;
    if (name == "float") return value.kind() == ValueKind::Float;
    if (name == "iterable") {
        switch (value.kind()) {
            case ValueKind::String:
            case ValueKind::List:
            case ValueKind::Dict:
            case ValueKind::Undefined: return true;
            default: return false;
        }
    }
    if (name == "sequence") {
        switch (value.kind()) {
            case ValueKind::String:
            case ValueKind::List:
            case ValueKind::Dict: return true;
            default: return false;
        }
    }
    if (name == "in") {
        if (args.empty()) throw JinjaError("'in' test requires an argument");
        return contains(args[0], value);
    }
    if (name == "eq" || name == "equalto" || name == "==") {
        if (args.empty()) throw JinjaError("comparison test requires an argument");
        return value.equals(args[0]);
    }
    if (name == "ne" || name == "!=") {
        if (args.empty()) throw JinjaError("comparison test requires an argument");
        return !value.equals(args[0]);
    }
    if (name == "lt" || name == "<") return less_than(value, args.at(0));
    if (name == "le" || name == "<=") return !less_than(args.at(0), value);
    if (name == "gt" || name == ">") return less_than(args.at(0), value);
    if (name == "ge" || name == ">=") return !less_than(value, args.at(0));
    if (name == "odd") return value.as_integer() % 2 == 1;
    if (name == "even") return value.as_integer() % 2 == 0;
    if (name == "divisibleby") {
        if (args.empty()) throw JinjaError("divisibleby requires an argument");
        return value.as_integer() % args[0].as_integer() == 0;
    }
    throw JinjaError("unknown test '" + name + "'");
}

// -- calls -----------------------------------------------------------------

Value RenderState::call(const Value& callee, std::vector<Value> args,
                        std::vector<std::pair<std::string, Value>> kwargs) {
    if (callee.kind() != ValueKind::Function) throw JinjaError("value is not callable");
    return ValueBuilder::callable(callee)->call(args, kwargs);
}

Value RenderState::call_macro(const MacroDef& def, const std::vector<Value>& args,
                              const std::vector<std::pair<std::string, Value>>& kwargs) {
    const Stmt& macro = *def.stmt;
    if (args.size() > macro.targets.size())
        throw JinjaError("macro '" + macro.name + "' got too many arguments");
    auto frame = std::make_shared<Frame>();
    auto saved_scopes = std::move(scopes);
    std::string saved_output = std::move(output);
    scopes = def.captured;
    scopes.push_back(frame);
    output.clear();
    std::vector<bool> kwarg_used(kwargs.size(), false);
    for (std::size_t i = 0; i < macro.targets.size(); ++i) {
        if (i < args.size()) {
            frame->set(macro.targets[i], args[i]);
            continue;
        }
        bool bound = false;
        for (std::size_t k = 0; k < kwargs.size(); ++k) {
            if (!kwarg_used[k] && kwargs[k].first == macro.targets[i]) {
                frame->set(macro.targets[i], kwargs[k].second);
                kwarg_used[k] = true;
                bound = true;
                break;
            }
        }
        if (bound) continue;
        const std::size_t first_default = macro.targets.size() - macro.defaults.size();
        if (i >= first_default) {
            frame->set(macro.targets[i], eval(*macro.defaults[i - first_default]));
        } else {
            frame->set(macro.targets[i], Value::undefined());
        }
    }
    for (std::size_t k = 0; k < kwargs.size(); ++k)
        if (!kwarg_used[k])
            throw JinjaError("macro '" + macro.name + "' got an unexpected keyword argument '" +
                             kwargs[k].first + "'");
    exec_body(macro.body);
    std::string result = std::move(output);
    output = std::move(saved_output);
    scopes = std::move(saved_scopes);
    return Value::string(std::move(result));
}

void RenderState::bind_targets(Frame& frame, const std::vector<std::string>& targets,
                               const Value& item) {
    if (targets.size() == 1) {
        frame.set(targets[0], item);
        return;
    }
    const std::vector<Value> parts = iterate(item);
    if (parts.size() != targets.size())
        throw JinjaError("cannot unpack " + std::to_string(parts.size()) + " values into " +
                         std::to_string(targets.size()) + " names");
    for (std::size_t i = 0; i < targets.size(); ++i) frame.set(targets[i], parts[i]);
}

namespace {

Value make_loop_object(const std::vector<Value>& items, std::size_t index) {
    auto state = std::make_shared<NamespaceState>();
    const auto n = static_cast<std::int64_t>(items.size());
    const auto i = static_cast<std::int64_t>(index);
    state->set("index0", Value::integer(i));
    state->set("index", Value::integer(i + 1));
    state->set("first", Value::boolean(i == 0));
    state->set("last", Value::boolean(i == n - 1));
    state->set("length", Value::integer(n));
    state->set("revindex", Value::integer(n - i));
    state->set("revindex0", Value::integer(n - i - 1));
    state->set("previtem", i > 0 ? items[static_cast<std::size_t>(i - 1)] : Value::undefined());
    state->set("nextitem",
               i + 1 < n ? items[static_cast<std::size_t>(i + 1)] : Value::undefined());
    return ValueBuilder::make_namespace(std::move(state));
}

}  // namespace

// ---------------------------------------------------------------------------
// Evaluation and execution
// ---------------------------------------------------------------------------

Value RenderState::eval(const Expr& expr) {
    switch (expr.kind) {
        case ExprKind::Literal: return expr.literal;
        case ExprKind::Name: return lookup(expr.name);
        case ExprKind::Attr: return get_attr(eval(*expr.children[0]), expr.name);
        case ExprKind::Item: {
            const Value base = eval(*expr.children[0]);
            if (expr.children[1]->kind == ExprKind::Slice)
                return get_slice(base, *expr.children[1], *this);
            return get_item(base, eval(*expr.children[1]));
        }
        case ExprKind::Slice: throw JinjaError("slice outside of a subscript");
        case ExprKind::Call: {
            const Value callee = eval(*expr.children[0]);
            std::vector<Value> args;
            for (std::size_t i = 1; i < expr.children.size(); ++i)
                args.push_back(eval(*expr.children[i]));
            std::vector<std::pair<std::string, Value>> kwargs;
            for (const auto& [key, value] : expr.kwargs)
                kwargs.emplace_back(key, eval(*value));
            return call(callee, std::move(args), std::move(kwargs));
        }
        case ExprKind::Filter: {
            const Value value = eval(*expr.children[0]);
            std::vector<Value> args;
            for (std::size_t i = 1; i < expr.children.size(); ++i)
                args.push_back(eval(*expr.children[i]));
            std::vector<std::pair<std::string, Value>> kwargs;
            for (const auto& [key, item] : expr.kwargs)
                kwargs.emplace_back(key, eval(*item));
            return apply_filter(expr.name, value, args, kwargs);
        }
        case ExprKind::Test: {
            const Value value = eval(*expr.children[0]);
            std::vector<Value> args;
            for (std::size_t i = 1; i < expr.children.size(); ++i)
                args.push_back(eval(*expr.children[i]));
            const bool result = apply_test_value(expr.name, value, args);
            return Value::boolean(expr.flag ? !result : result);
        }
        case ExprKind::Unary: {
            if (expr.name == "not") return Value::boolean(!eval(*expr.children[0]).truthy());
            const Value value = eval(*expr.children[0]);
            if (expr.name == "neg") {
                if (value.kind() == ValueKind::Integer)
                    return Value::integer(-value.as_integer());
                if (value.kind() == ValueKind::Float) return Value::real(-value.as_real());
                throw JinjaError("bad operand type for unary -");
            }
            if (expr.name == "pos") {
                if (!is_number_kind(value.kind())) throw JinjaError("bad operand type for unary +");
                return value;
            }
            throw JinjaError("unknown unary operator " + expr.name);
        }
        case ExprKind::Binary: {
            if (expr.name == "and") {
                Value left = eval(*expr.children[0]);
                return left.truthy() ? eval(*expr.children[1]) : left;
            }
            if (expr.name == "or") {
                Value left = eval(*expr.children[0]);
                return left.truthy() ? left : eval(*expr.children[1]);
            }
            return binary_operator(expr.name, eval(*expr.children[0]), eval(*expr.children[1]));
        }
        case ExprKind::Compare: {
            Value left = eval(*expr.children[0]);
            for (std::size_t i = 0; i < expr.ops.size(); ++i) {
                Value right = eval(*expr.children[i + 1]);
                if (!compare_values(expr.ops[i], left, right)) return Value::boolean(false);
                left = std::move(right);
            }
            return Value::boolean(true);
        }
        case ExprKind::Conditional: {
            if (eval(*expr.children[1]).truthy()) return eval(*expr.children[0]);
            if (expr.children.size() > 2 && expr.children[2]) return eval(*expr.children[2]);
            return Value::undefined();
        }
        case ExprKind::ListLit:
        case ExprKind::TupleLit: {
            std::vector<Value> items;
            items.reserve(expr.children.size());
            for (const auto& child : expr.children) items.push_back(eval(*child));
            return Value::list(std::move(items));
        }
        case ExprKind::DictLit: {
            std::vector<std::pair<std::string, Value>> items;
            for (std::size_t i = 0; i + 1 < expr.children.size(); i += 2) {
                const Value key = eval(*expr.children[i]);
                items.emplace_back(key.to_string(), eval(*expr.children[i + 1]));
            }
            return Value::mapping(std::move(items));
        }
    }
    throw JinjaError("internal: unknown expression kind");
}

void RenderState::exec(const Stmt& stmt) {
    switch (stmt.kind) {
        case StmtKind::Text: output += stmt.text; return;
        case StmtKind::Output: output += eval(*stmt.expr).to_string(); return;
        case StmtKind::Noop: return;
        case StmtKind::Set: set_local(stmt.name, eval(*stmt.expr)); return;
        case StmtKind::SetBlock: {
            std::string saved = std::move(output);
            output.clear();
            exec_body(stmt.body);
            std::string rendered = std::move(output);
            output = std::move(saved);
            set_local(stmt.name, Value::string(std::move(rendered)));
            return;
        }
        case StmtKind::SetAttr: {
            const Value target = lookup(stmt.name);
            if (target.kind() != ValueKind::Namespace)
                throw JinjaError("'" + stmt.name + "' is not a namespace");
            ValueBuilder::ns_state(target)->set(stmt.attr, eval(*stmt.expr));
            return;
        }
        case StmtKind::Macro: {
            auto def = std::make_shared<MacroDef>();
            def->stmt = &stmt;
            def->captured = scopes;
            auto callable = std::make_shared<Callable>();
            callable->call = [this, def](const std::vector<Value>& args,
                                        const std::vector<std::pair<std::string, Value>>& kwargs) {
                return call_macro(*def, args, kwargs);
            };
            set_local(stmt.name, ValueBuilder::make_function(std::move(callable)));
            return;
        }
        case StmtKind::If: {
            for (const auto& branch : stmt.branches) {
                if (!branch.condition || eval(*branch.condition).truthy()) {
                    exec_body(branch.body);
                    return;
                }
            }
            exec_body(stmt.else_body);
            return;
        }
        case StmtKind::For: {
            std::vector<Value> items = iterate(eval(*stmt.expr));
            if (stmt.test) {
                std::vector<Value> filtered;
                for (const auto& item : items) {
                    auto frame = std::make_shared<Frame>();
                    bind_targets(*frame, stmt.targets, item);
                    scopes.push_back(frame);
                    const bool keep = eval(*stmt.test).truthy();
                    scopes.pop_back();
                    if (keep) filtered.push_back(item);
                }
                items = std::move(filtered);
            }
            if (items.empty()) {
                exec_body(stmt.else_body);
                return;
            }
            for (std::size_t i = 0; i < items.size(); ++i) {
                auto frame = std::make_shared<Frame>();
                bind_targets(*frame, stmt.targets, items[i]);
                frame->set("loop", make_loop_object(items, i));
                scopes.push_back(std::move(frame));
                exec_body(stmt.body);
                scopes.pop_back();
            }
            return;
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Template
// ---------------------------------------------------------------------------

struct JinjaTemplate::Impl {
    std::string source;
    std::vector<StmtPtr> body;
};

JinjaTemplate::JinjaTemplate(std::string source) {
    auto impl = std::make_shared<Impl>();
    impl->source = std::move(source);
    TemplateParser parser;
    impl->body = parser.parse(lex_template(impl->source));
    impl_ = std::move(impl);
}

const std::string& JinjaTemplate::source() const noexcept { return impl_->source; }

std::string JinjaTemplate::render(
    const std::vector<std::pair<std::string, Value>>& context) const {
    RenderState state;
    auto root = std::make_shared<Frame>();
    root->set("namespace",
              make_bound_function([](const std::vector<Value>& args,
                                     const std::vector<std::pair<std::string, Value>>& kwargs) {
                  if (!args.empty()) throw JinjaError("namespace() takes only keyword arguments");
                  auto ns = std::make_shared<NamespaceState>();
                  ns->attrs = kwargs;
                  return ValueBuilder::make_namespace(std::move(ns));
              }));
    root->set("raise_exception",
              make_bound_function([](const std::vector<Value>& args,
                                     const std::vector<std::pair<std::string, Value>>&) -> Value {
                  if (args.empty()) throw JinjaError("raise_exception() needs a message");
                  throw JinjaError(args[0].to_string());
              }));
    for (const auto& [name, value] : context) root->set(name, value);
    state.scopes.push_back(std::move(root));
    state.exec_body(impl_->body);
    return std::move(state.output);
}

}  // namespace rocminfer::text
