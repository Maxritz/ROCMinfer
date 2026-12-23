#pragma once
#include "artifact/gguf.h"
#include "text/jinja.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Chat frontend: messages in, a rendered prompt out, following the Jinja
// template an artifact stores under `tokenizer.chat_template`. Tool-call
// dialects are the markup those templates define for assistant tool calls and
// tool results; parsing reads the model's own output back into calls.
namespace rocminfer::text {

struct ChatError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ChatToolCall {
    std::string name;
    // Structured arguments (a mapping) or a raw string, as the template expects.
    Value arguments;
};

struct ChatMessage {
    std::string role;  // system, developer, user, assistant, tool
    // A string, or a list of content parts (e.g. {"type": "text", ...} entries).
    Value content = Value::string("");
    std::optional<std::string> reasoning_content;
    std::vector<ChatToolCall> tool_calls;
    std::optional<std::string> tool_call_id;
};

struct ChatOptions {
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;
    std::optional<bool> preserve_thinking;
    std::optional<std::string> reasoning_effort;
    std::optional<bool> add_vision_id;
};

// The markup a template defines for assistant tool calls.
enum class ToolCallDialect {
    None,
    // Qwen 3.5+: <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>
    QwenXml,
    // Qwen 2.5: <tool_call>{"name": ..., "arguments": {...}}</tool_call>
    QwenJson,
};

struct ParsedToolCall {
    std::string name;
    Value arguments;
};

struct ParsedAssistantMessage {
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

class ChatTemplate {
public:
    explicit ChatTemplate(std::string source);

    // Reads `tokenizer.chat_template` from the artifact.
    static ChatTemplate from_gguf(const artifact::GgufFile& gguf);

    // Renders the conversation. `tools` are function specs (mappings), passed
    // to the template only when non-empty.
    [[nodiscard]] std::string render(const std::vector<ChatMessage>& messages,
                                    const std::vector<Value>& tools = {},
                                    const ChatOptions& options = {}) const;

    [[nodiscard]] ToolCallDialect tool_call_dialect() const;

    // Splits model output into plain content and tool calls.
    [[nodiscard]] ParsedAssistantMessage parse_tool_calls(std::string_view text) const;

    [[nodiscard]] const std::string& source() const noexcept { return source_; }

private:
    std::string source_;
    JinjaTemplate template_;
};

}  // namespace rocminfer::text
