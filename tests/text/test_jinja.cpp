// Unit tests for the Jinja-subset engine and the JSON helpers: whitespace
// control, loop metadata, scoping, macros, filters, tests, undefined
// semantics, slicing, string methods and error paths. The chat-template
// goldens in test_chat_template.cpp are the end-to-end oracle; these tests
// pin individual behaviors so a failure points at one feature.
#include "text/jinja.h"
#include "text/json.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace rocminfer::text;

int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}

void expect(const std::string& source, const std::string& expected,
            std::vector<std::pair<std::string, Value>> context = {}) {
    try {
        const JinjaTemplate template_(source);
        const std::string actual = template_.render(context);
        check(actual == expected,
              "render [" + source + "] expected [" + expected + "] got [" + actual + "]");
    } catch (const std::exception& error) {
        check(false, "render [" + source + "] raised: " + error.what());
    }
}

void expect_throw(const std::string& source,
                  std::vector<std::pair<std::string, Value>> context = {}) {
    ++checks;
    try {
        const JinjaTemplate template_(source);
        const std::string actual = template_.render(context);
        std::fprintf(stderr, "FAIL [%s] should raise, rendered [%s]\n", source.c_str(),
                     actual.c_str());
        ++failures;
    } catch (const JinjaError&) {
        // expected
    }
}

}  // namespace

int main() {
    // Literals, operators, conversions.
    expect("", "");
    expect("plain text", "plain text");
    expect("{{ 1 + 2 }}", "3");
    expect("{{ 7 // 2 }} {{ 7 % 2 }} {{ 2 ** 10 }}", "3 1 1024");
    expect("{{ 'a' ~ 1 ~ true }}", "a1True");
    expect("{{ none }}", "None");
    expect("{{ true }}", "True");
    expect("{{ 1.5 }}", "1.5");
    expect("{{ 2.0 }}", "2.0");
    expect("{{ 0.0001 }}", "0.0001");
    expect("{{ 1e16 }}", "1e+16");
    expect("{{ 'a' + 'b' }}", "ab");
    expect("{{ [1] + [2, 3] }}", "[1, 2, 3]");
    expect("{{ 'x' * 3 }}", "xxx");
    expect("{{ -3 + 1 }}", "-2");
    // and/or return the deciding operand, not a boolean.
    expect("{{ '' or 'x' }}", "x");
    expect("{{ 'a' and 'b' }}", "b");
    expect("{{ 0 or 5 }}", "5");
    expect("{{ not '' }}", "True");
    expect("{{ 1 == 1 and 2 > 1 }}", "True");
    expect("{{ 'b' in ['a', 'b'] }}", "True");
    expect("{{ 'a' not in 'xyz' }}", "True");
    expect("{{ 'a' if 1 > 2 else 'b' }}", "b");

    // Undefined: prints empty, is falsy, is not defined, raises on use.
    expect("{{ nope }}", "");
    expect("{{ nope is defined }} {{ nope is undefined }}", "False True");
    expect("{{ nope|default('d') }}", "d");
    expect("{{ ''|default('d') }} {{ ''|default('d', true) }}", " d");
    expect_throw("{{ nope + 1 }}");
    expect_throw("{{ nope.attr }}");
    expect_throw("{{ nope() }}");

    // Whitespace control and the Hugging Face block settings.
    expect("a\n  {{- 'b' -}}\n  c", "abc");
    expect("a   {%- if true %}b{% endif -%}   c", "abc");
    expect("a\n{% if true %}\nb\n{% endif %}\nc", "a\nb\nc");
    expect("a\n   {% if true %}x{% endif %}", "a\nx");
    expect("x {# a comment #} y", "x  y");
    expect("x {#- a comment -#} y", "xy");
    expect("a\r\nb", "a\nb");

    // Slicing and indexing.
    expect("{{ [1, 2, 3][1:] }}", "[2, 3]");
    expect("{{ [1, 2, 3][::-1] }}", "[3, 2, 1]");
    expect("{{ [1, 2, 3][-1] }}", "3");
    expect("{{ 'abcdef'[::-1] }}", "fedcba");
    expect("{{ 'abcdef'[1:4] }}", "bcd");
    expect("{{ 'caf\u00e9'|length }}", "4");

    // String and dict methods.
    expect("{{ 'a\nb'.split('\\n')[0] }}", "a");
    expect("{{ 'x\\ny\\n'.rstrip('\\n') }}", "x\ny");
    expect("{{ '  pad  '|trim }}", "pad");
    expect("{{ 'ab'.startswith('a') }} {{ 'ab'.endswith('b') }}", "True True");
    expect("{{ {'k': 'v'}.get('k') }} {{ {'k': 'v'}.get('m', 'd') }}", "v d");

    // if / elif / else.
    expect("{% if 0 %}a{% elif 1 %}b{% else %}c{% endif %}", "b");
    expect("{% if [] %}a{% else %}c{% endif %}", "c");

    // for loops: loop metadata, else branch, dict and string iteration,
    // destructuring, previtem/nextitem, nesting.
    expect("{% for x in [1, 2, 3] %}{{ loop.index }}:{{ x }}"
           "{% if not loop.last %},{% endif %}{% endfor %}",
           "1:1,2:2,3:3");
    expect("{% for x in [] %}a{% else %}empty{% endfor %}", "empty");
    expect("{% for x in 'ab' %}{{ x }}-{% endfor %}", "a-b-");
    expect("{% for k in {'a': 1, 'b': 2} %}{{ k }}{% endfor %}", "ab");
    expect("{% for k, v in {'a': 1}|items %}{{ k }}={{ v }};{% endfor %}", "a=1;");
    expect("{% for x in ['a', 'b'] %}{{ loop.previtem|default('-') }}{{ x }};{% endfor %}",
           "-a;ab;");
    expect("{% for x in ['a', 'b'] %}{{ x }}{{ loop.nextitem|default('!') }};{% endfor %}",
           "ab;b!;");
    expect("{% for x in [[1, 2], [3]] %}{% for y in x %}{{ y }}{% endfor %}{% endfor %}", "123");
    expect("{% for x in [1, 2, 3] if x != 2 %}{{ x }}{% endfor %}", "13");

    // set, scoping and namespace mutation.
    expect("{% set x = 1 %}{{ x }}", "1");
    expect("{% set ns = namespace(n=0) %}{% for x in [1, 2] %}{% set ns.n = ns.n + x %}"
           "{% endfor %}{{ ns.n }}",
           "3");
    expect("{% for x in [1] %}{% set y = x %}{% endfor %}{{ y is defined }}", "False");
    expect("{% if true %}{% set z = 4 %}{% endif %}{{ z }}", "4");

    // Macros: defaults, positional and keyword arguments, closure over
    // namespace state, and macro output being an ordinary string.
    expect("{% macro m(a, b='x') %}{{ a }}{{ b }}{% endmacro %}{{ m('1') }}{{ m('1', '2') }}",
           "1x12");
    expect("{% macro m(a) %}[{{ a }}]{% endmacro %}{{ m(a='k') }}", "[k]");
    expect("{% set ns = namespace(n=0) %}{% macro bump() %}{% set ns.n = ns.n + 1 %}"
           "{{ ns.n }}{% endmacro %}{{ bump() }}{{ bump() }}",
           "12");
    // A missing macro argument is undefined (prints empty), like Jinja.
    expect("{% macro m(a) %}[{{ a }}]{% endmacro %}{{ m() }}", "[]");
    // An unexpected keyword argument is an error.
    expect_throw("{% macro m(a) %}{% endmacro %}{{ m(a=1, b=2) }}");

    // Filters used by the templates.
    expect("{{ [1, 2, 3]|length }} {{ {'a': 1}|length }}", "3 1");
    expect("{{ 'a-b-c'|replace('-', '_') }}", "a_b_c");
    expect("{{ ['a', 'b']|join('-') }}", "a-b");
    expect("{{ undefined_thing|items|list }}", "[]");
    expect("{% for k, v in {'b': 2, 'a': 1}|items|sort(attribute='0') %}{{ k }}{% endfor %}",
           "ab");
    expect("{% for x in [3, 1, 2]|sort %}{{ x }}{% endfor %}", "123");
    expect("{% for x in ['b', 'A', 'a']|sort(case_sensitive=true) %}{{ x }}{% endfor %}", "Aab");
    expect("{{ ['a', 'b', 'c']|reject('in', ['b'])|join(',') }}", "a,c");
    expect("{{ {'b': 1, 'a': 'x'}|tojson }}", "{\"b\": 1, \"a\": \"x\"}");
    expect("{{ 'caf\u00e9'|tojson }}", "\"caf\u00e9\"");

    // Tests.
    expect("{{ 's' is string }} {{ 1 is number }} {{ [] is sequence }}", "True True True");
    expect("{{ {} is mapping }} {{ none is none }} {{ 1 is iterable }}", "True True False");
    expect("{{ true is boolean }} {{ 1 is boolean }}", "True False");

    // Unicode case mapping, including the Final_Sigma rule.
    expect("{{ 'ΟΔΟΣ'.lower() }}", "οδος");
    expect("{{ 'ΟΔΟΣ Α'.lower() }}", "οδος α");
    expect("{{ 'Σ'.lower() }}", "σ");
    expect("{{ 'ΣΑΣΑ'.lower() }}", "σασα");
    expect("{{ 'ΣΑΣ.'.lower() }}", "σας.");
    expect("{{ 'straße'.upper() }}", "STRASSE");
    expect("{{ 'İstanbul'.lower() }}", "i\u0307stanbul");

    // raise_exception stops rendering with its message.
    expect_throw("{{ raise_exception('boom') }}");

    // Unknown filters/tags are reported, not ignored.
    expect_throw("{{ 'x'|no_such_filter }}");
    expect_throw("{% no_such_tag %}");

    // JSON reader/writer.
    {
        const Value parsed = json_parse(
            R"({"a": [1, 2.5, true, null], "b": "x\u00e9\ud83d\ude00", "c": {"d": -3}})");
        check(parsed.kind() == ValueKind::Dict, "json_parse returns a mapping");
        const auto& fields = parsed.as_dict();
        check(fields.size() == 3, "json_parse keeps all keys");
        check(fields[1].first == "b" && fields[1].second.as_string() == "x\u00e9\U0001F600",
              "json_parse decodes escapes and surrogate pairs");
        check(fields[0].second.as_list()[0].as_integer() == 1, "json_parse keeps integers");
        check(fields[0].second.as_list()[1].as_real() == 2.5, "json_parse keeps floats");
        check(json_dumps(parsed, true, true).find("\\u00e9") != std::string::npos,
              "json_dumps ensure_ascii escapes non-ASCII");
        check(json_dumps(parsed, false, false).find("x\u00e9") != std::string::npos,
              "json_dumps without ensure_ascii keeps UTF-8");
        check(json_parse("[]").kind() == ValueKind::List, "json_parse empty array");
        check(json_parse("\"s\"").as_string() == "s", "json_parse bare string");
        bool threw = false;
        try {
            (void)json_parse("{");
        } catch (const JsonError&) {
            threw = true;
        }
        check(threw, "json_parse rejects truncated input");
    }

    // Python float formatting (shared by str() and tojson).
    for (const auto& [value, text] :
         {std::pair<double, std::string>{0.5, "0.5"}, {2.0, "2.0"}, {0.1, "0.1"},
          {1e16, "1e+16"}, {1e15, "1000000000000000.0"}, {1e-4, "0.0001"},
          {1e-5, "1e-05"}, {123456789.0, "123456789.0"}, {-0.25, "-0.25"}}) {
        check(python_float_repr(value) == text,
              "python_float_repr(" + std::to_string(value) + ") = " + python_float_repr(value) +
                  " expected " + text);
    }

    std::printf("jinja checks: %d run, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
