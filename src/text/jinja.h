#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Jinja2-subset template engine for the chat templates stored in GGUF
// metadata. It implements the subset the model templates use - expressions
// (attribute/item access, slicing, calls, filters, tests, arithmetic,
// comparisons, `in`, `and`/`or`/`not`, `~`, inline `if`), statements (`if`,
// `for` with the loop object, `set` including namespace attributes, `macro`,
// `generation` blocks) and the whitespace control of the Hugging Face
// environment (`{%-`/`-%}`, trim_blocks, lstrip_blocks).
//
// Semantics follow Jinja2 3.1 with the default `Undefined`. The oracle is
// Python jinja2 rendering the same template and context; tools/gen_chat_goldens.py
// generates the golden corpus the C++ test compares against byte for byte.
namespace rocminfer::text {

struct JinjaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct NamespaceState;
struct Callable;

enum class ValueKind {
    Undefined,
    None,
    Boolean,
    Integer,
    Float,
    String,
    List,
    Dict,
    Namespace,
    Function,
};

// A template value. Immutable handle: copies share the payload. A namespace
// (Jinja's namespace()) is shared mutable state, so an attribute assigned
// through one handle is visible through every copy.
class Value {
public:
    Value() = default;  // undefined

    static Value undefined();
    static Value none();
    static Value boolean(bool value);
    static Value integer(std::int64_t value);
    static Value real(double value);
    static Value string(std::string value);
    static Value list(std::vector<Value> items);
    static Value mapping(std::vector<std::pair<std::string, Value>> items);

    [[nodiscard]] ValueKind kind() const noexcept;
    [[nodiscard]] bool is_undefined() const noexcept { return kind() == ValueKind::Undefined; }

    // Jinja/Python truthiness: undefined, none, false, 0, "" and empty
    // containers are false.
    [[nodiscard]] bool truthy() const;
    // Python str() of the value; empty for undefined.
    [[nodiscard]] std::string to_string() const;
    [[nodiscard]] bool equals(const Value& other) const;

    [[nodiscard]] bool as_boolean() const;
    [[nodiscard]] std::int64_t as_integer() const;
    [[nodiscard]] double as_real() const;
    [[nodiscard]] const std::string& as_string() const;
    [[nodiscard]] const std::vector<Value>& as_list() const;
    [[nodiscard]] const std::vector<std::pair<std::string, Value>>& as_dict() const;

private:
    struct Rep;
    explicit Value(std::shared_ptr<const Rep> rep) : rep_(std::move(rep)) {}
    std::shared_ptr<const Rep> rep_;

    friend struct ValueBuilder;
};

// One parsed template. Parsing is done once in the constructor; render() is
// re-entrant over the same parsed form.
class JinjaTemplate {
public:
    explicit JinjaTemplate(std::string source);

    // Renders with the given context variables on top of the builtin globals
    // (namespace, raise_exception).
    [[nodiscard]] std::string render(
        const std::vector<std::pair<std::string, Value>>& context) const;

    [[nodiscard]] const std::string& source() const noexcept;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace rocminfer::text
