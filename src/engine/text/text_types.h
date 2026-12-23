#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Request-side types the text frontend needs (constraints and their errors).
// Engine-owned: the runtime's public API is not a dependency of the text layer.
namespace rocminfer::engine::text {

enum class OutputConstraintKind : std::uint8_t { Grammar, JsonObject, JsonSchema, Choice, Regex };

// Constrains generated content. Source is the owning GBNF, JSON Schema or regex
// text; Choice owns literal alternatives and JsonObject has no payload.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::Grammar;
    std::string source;
    std::vector<std::string> choices;

    [[nodiscard]] static OutputConstraint grammar(std::string source) {
        return {OutputConstraintKind::Grammar, std::move(source), {}};
    }
};

enum class RequestErrorKind : std::uint8_t {
    ConflictingPromptOptions,
    UnsupportedPromptContinuation,
    UnsupportedOutputCombination,
    InvalidToolConstraint,
    InvalidToolOutput,
    InvalidGrammar,
    InvalidChoice,
    InvalidRegex,
    InvalidJsonSchema,
    UnsupportedJsonSchema,
    UnsatisfiableJsonSchema,
    ConstraintDeadEnd,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

enum class RequestErrorSource : std::uint8_t { OutputConstraint, Tools };

enum class ConstraintCacheAccess : std::uint8_t { Hit, Built, Waited };
enum class ConstraintOutputBranch : std::uint8_t { Undecided, Content, Tools };

// State of the committed output language, including an assistant continuation
// prefix. Work includes speculative lookahead that was rolled back; times are
// subintervals of existing request timings, not extra latency.
struct ConstraintObservation {
    ConstraintOutputBranch branch = ConstraintOutputBranch::Undecided;
    bool complete = false;
    bool terminated = false;
    ConstraintCacheAccess cache = ConstraintCacheAccess::Hit;
    bool timings_collected = false;
    double prepare_seconds = 0.0;
    double mask_seconds = 0.0;
    double matcher_seconds = 0.0;
    std::uint64_t mask_positions = 0;
    std::uint64_t mask_upload_bytes = 0;
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message, std::string pointer = {},
                 RequestErrorSource source = RequestErrorSource::OutputConstraint)
        : std::invalid_argument(std::move(message)), kind_(kind), pointer_(std::move(pointer)),
          source_(source) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }
    [[nodiscard]] RequestErrorSource source() const noexcept { return source_; }
    [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

private:
    RequestErrorKind kind_;
    std::string pointer_;
    RequestErrorSource source_;
};

}  // namespace rocminfer::engine::text
