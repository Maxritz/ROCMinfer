#include "text/chat.h"

#include "text/json.h"

#include <cstddef>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rocminfer::text {
namespace {

Value message_to_value(const ChatMessage& message) {
    std::vector<std::pair<std::string, Value>> fields;
    fields.emplace_back("role", Value::string(message.role));
    fields.emplace_back("content", message.content);
    if (message.reasoning_content)
        fields.emplace_back("reasoning_content", Value::string(*message.reasoning_content));
    if (!message.tool_calls.empty()) {
        std::vector<Value> calls;
        calls.reserve(message.tool_calls.size());
        for (const auto& call : message.tool_calls) {
            calls.push_back(Value::mapping({
                {"type", Value::string("function")},
                {"function", Value::mapping({
                     {"name", Value::string(call.name)},
                     {"arguments", call.arguments},
                 })},
            }));
        }
        fields.emplace_back("tool_calls", Value::list(std::move(calls)));
    }
    if (message.tool_call_id)
        fields.emplace_back("tool_call_id", Value::string(*message.tool_call_id));
    return Value::mapping(std::move(fields));
}

// One decoded <parameter=...> value: JSON when it parses as a JSON document,
// otherwise the raw string. The dialect writes non-string arguments as JSON
// and strings verbatim, so this recovers the common cases exactly.
Value decode_parameter_value(std::string value) {
    if (!value.empty() && value.front() == '\n') value.erase(0, 1);
    if (!value.empty() && value.back() == '\n') value.pop_back();
    const std::string_view trimmed = [&]() -> std::string_view {
        std::size_t begin = 0, end = value.size();
        while (begin < end && (value[begin] == ' ' || value[begin] == '\t')) ++begin;
        while (end > begin && (value[end - 1] == ' ' || value[end - 1] == '\t')) --end;
        return std::string_view(value).substr(begin, end - begin);
    }();
    if (!trimmed.empty()) {
        const char first = trimmed.front();
        const bool looks_json =
            first == '{' || first == '[' || first == '"' || first == '-' ||
            (first >= '0' && first <= '9') || trimmed == "true" || trimmed == "false" ||
            trimmed == "null";
        if (looks_json) {
            try {
                return json_parse(trimmed);
            } catch (const JsonError&) {
                // Not JSON: keep the raw string.
            }
        }
    }
    return Value::string(std::move(value));
}

ParsedToolCall parse_xml_tool_call(std::string_view block) {
    // block: <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>...</function>
    const std::size_t function_begin = block.find("<function=");
    if (function_begin == std::string_view::npos)
        throw ChatError("tool call has no <function=...> element");
    const std::size_t name_begin = function_begin + std::strlen("<function=");
    const std::size_t name_end = block.find('>', name_begin);
    if (name_end == std::string_view::npos) throw ChatError("unterminated <function=...> element");
    ParsedToolCall call;
    call.name = std::string(block.substr(name_begin, name_end - name_begin));
    std::vector<std::pair<std::string, Value>> arguments;
    std::size_t pos = name_end + 1;
    while (true) {
        const std::size_t parameter_begin = block.find("<parameter=", pos);
        const std::size_t function_end = block.find("</function>", pos);
        if (function_end == std::string_view::npos)
            throw ChatError("unterminated tool call function element");
        if (parameter_begin == std::string_view::npos || parameter_begin > function_end) break;
        const std::size_t key_begin = parameter_begin + std::strlen("<parameter=");
        const std::size_t key_end = block.find('>', key_begin);
        if (key_end == std::string_view::npos) throw ChatError("unterminated <parameter=...>");
        const std::string key(block.substr(key_begin, key_end - key_begin));
        const std::size_t value_begin = key_end + 1;
        const std::size_t value_end = block.find("</parameter>", value_begin);
        if (value_end == std::string_view::npos) throw ChatError("unterminated parameter value");
        arguments.emplace_back(key, decode_parameter_value(
                                        std::string(block.substr(value_begin, value_end - value_begin))));
        pos = value_end + std::strlen("</parameter>");
    }
    call.arguments = Value::mapping(std::move(arguments));
    return call;
}

ParsedToolCall parse_json_tool_call(std::string_view block) {
    Value parsed;
    try {
        parsed = json_parse(block);
    } catch (const JsonError& error) {
        throw ChatError(std::string("tool call is not valid JSON: ") + error.what());
    }
    if (parsed.kind() != ValueKind::Dict) throw ChatError("tool call JSON is not an object");
    ParsedToolCall call;
    for (const auto& [key, value] : parsed.as_dict()) {
        if (key == "name") call.name = value.to_string();
        else if (key == "arguments") call.arguments = value;
    }
    if (call.name.empty()) throw ChatError("tool call JSON has no name");
    if (call.arguments.is_undefined()) call.arguments = Value::mapping({});
    return call;
}

}  // namespace

ChatTemplate::ChatTemplate(std::string source)
    : source_(std::move(source)), template_(source_) {}

ChatTemplate ChatTemplate::from_gguf(const artifact::GgufFile& gguf) {
    const std::string key = "tokenizer.chat_template";
    if (!gguf.contains(key)) throw ChatError("artifact has no " + key);
    const artifact::GgufValue& value = gguf.value(key);
    if (value.type != artifact::GgufValueType::String)
        throw ChatError(key + " is not a string");
    if (value.s.empty()) throw ChatError(key + " is empty");
    return ChatTemplate(value.s);
}

std::string ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                 const std::vector<Value>& tools,
                                 const ChatOptions& options) const {
    std::vector<Value> message_values;
    message_values.reserve(messages.size());
    for (const auto& message : messages) message_values.push_back(message_to_value(message));

    std::vector<std::pair<std::string, Value>> context;
    context.emplace_back("messages", Value::list(std::move(message_values)));
    context.emplace_back("tools", tools.empty() ? Value::none() : Value::list(tools));
    context.emplace_back("add_generation_prompt", Value::boolean(options.add_generation_prompt));
    if (options.enable_thinking)
        context.emplace_back("enable_thinking", Value::boolean(*options.enable_thinking));
    if (options.preserve_thinking)
        context.emplace_back("preserve_thinking", Value::boolean(*options.preserve_thinking));
    if (options.reasoning_effort)
        context.emplace_back("reasoning_effort", Value::string(*options.reasoning_effort));
    if (options.add_vision_id)
        context.emplace_back("add_vision_id", Value::boolean(*options.add_vision_id));
    return template_.render(context);
}

ToolCallDialect ChatTemplate::tool_call_dialect() const {
    if (source_.find("<function=") != std::string::npos &&
        source_.find("</tool_call>") != std::string::npos)
        return ToolCallDialect::QwenXml;
    if (source_.find("<tool_call>") != std::string::npos &&
        source_.find("\"name\"") != std::string::npos)
        return ToolCallDialect::QwenJson;
    return ToolCallDialect::None;
}

ParsedAssistantMessage ChatTemplate::parse_tool_calls(std::string_view text) const {
    const ToolCallDialect dialect = tool_call_dialect();
    if (dialect == ToolCallDialect::None) throw ChatError("template defines no tool-call dialect");

    ParsedAssistantMessage out;
    std::size_t pos = 0;
    while (true) {
        const std::size_t open = text.find("<tool_call>", pos);
        if (open == std::string_view::npos) {
            out.content += text.substr(pos);
            break;
        }
        out.content += text.substr(pos, open - pos);
        const std::size_t close = text.find("</tool_call>", open);
        if (close == std::string_view::npos) throw ChatError("unterminated <tool_call> block");
        std::string_view block = text.substr(open + std::strlen("<tool_call>"),
                                             close - open - std::strlen("<tool_call>"));
        // Trim the newlines the template puts around the block body.
        while (!block.empty() && (block.front() == '\n' || block.front() == ' ')) block.remove_prefix(1);
        while (!block.empty() && (block.back() == '\n' || block.back() == ' ')) block.remove_suffix(1);
        // A template may offer both formats (e.g. a tool_call_format switch),
        // so the block's own markup decides: JSON calls start with '{', XML
        // calls with '<function='. The template-level dialect is reported to
        // callers but not needed here.
        const bool json = !block.empty() && block.front() == '{';
        out.tool_calls.push_back(json ? parse_json_tool_call(block)
                                      : parse_xml_tool_call(block));
        pos = close + std::strlen("</tool_call>");
    }
    // Strip one trailing newline the template emits after the assistant turn.
    if (!out.content.empty() && out.content.back() == '\n') out.content.pop_back();
    return out;
}

}  // namespace rocminfer::text
