// Constrained decoding: schema validation, normalization and xgrammar
// compilation must accept valid schemas and reject invalid ones with the
// documented error kind. Exits non-zero on failure.
#include <xgrammar/xgrammar.h>

#include "engine/text/grammar.h"
#include "engine/text/json_schema.h"

#include <cstdio>

using namespace rocminfer::engine::text;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    const char* valid = R"({"type":"object","properties":{"query":{"type":"string"},)"
                       R"("limit":{"type":"integer","minimum":1}},"required":["query"]})";
    try {
        const std::string normalized = prepare_json_schema(valid);
        expect(!normalized.empty(), "valid schema normalizes to non-empty text");
        OutputConstraint constraint;
        constraint.kind = OutputConstraintKind::JsonSchema;
        constraint.source = valid;
        (void)build_json_grammar(constraint);
        std::printf("valid schema: normalized=%zu bytes, grammar compiled\n",
                    normalized.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: valid schema rejected: %s\n", e.what());
        ++failures;
    }

    try {
        (void)prepare_json_schema(R"({"type": 123})");
        std::fprintf(stderr, "FAIL: invalid schema accepted\n");
        ++failures;
    } catch (const RequestError& e) {
        expect(e.kind() == RequestErrorKind::InvalidJsonSchema, "invalid schema error kind");
        std::printf("invalid schema rejected: kind=%d pointer='%s'\n",
                    static_cast<int>(e.kind()), e.pointer().c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: wrong exception type: %s\n", e.what());
        ++failures;
    }

    try {
        (void)prepare_json_schema("{not json");
        std::fprintf(stderr, "FAIL: malformed JSON accepted\n");
        ++failures;
    } catch (const RequestError& e) {
        expect(e.kind() == RequestErrorKind::InvalidJsonSchema, "malformed JSON error kind");
        std::printf("malformed JSON rejected: kind=%d\n", static_cast<int>(e.kind()));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: wrong exception type: %s\n", e.what());
        ++failures;
    }

    if (failures == 0) std::printf("constrained decoding PASS\n");
    return failures == 0 ? 0 : 1;
}
