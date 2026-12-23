#pragma once
#include "text/jinja.h"

#include <stdexcept>
#include <string>
#include <string_view>

// JSON over template Values: the reader for tool specs and tool-call
// arguments, and the writer behind Jinja's tojson filter. The writer follows
// Python's json.dumps defaults (", " and ": " separators, ensure_ascii) so a
// template renders exactly what Python jinja2 renders.
namespace rocminfer::text {

struct JsonError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Parses one JSON document. Objects become Dict values in document order,
// arrays List values, integral numbers Integer values and the rest Float.
[[nodiscard]] Value json_parse(std::string_view text);

// Python repr() of a float: shortest round-trip digits, fixed notation for
// exponents in [-4, 16), scientific otherwise, always with a decimal point.
[[nodiscard]] std::string python_float_repr(double value);

// json.dumps with Python's default separators. sort_keys sorts object keys;
// ensure_ascii escapes every non-ASCII code point as \uXXXX.
[[nodiscard]] std::string json_dumps(const Value& value, bool sort_keys, bool ensure_ascii);

// The tojson filter as the Hugging Face chat-template environment defines it:
// insertion order, non-ASCII kept raw, no HTML escaping.
[[nodiscard]] std::string json_dumps_template(const Value& value);

}  // namespace rocminfer::text
