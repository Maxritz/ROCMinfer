#!/usr/bin/env python3
"""Generates tests/text/chat_goldens.inc for the chat-template test.

The oracle is Python jinja2 in the exact environment Hugging Face uses
(transformers' `_compile_jinja_template`: sandboxed environment, trim_blocks,
lstrip_blocks, the AssistantTracker `generation` extension, the tojson
override and raise_exception). For every chat template found in the given
GGUF artifacts, a corpus of conversations is rendered and the input/output
pairs are emitted as C++ data. tests/text/test_chat_template.cpp replays the
same corpus through the RocmInfer renderer and requires byte-identical output.

Usage:
    python tools/gen_chat_goldens.py <artifact.gguf> [...]

Only artifacts with a Qwen chat template are expected; templates are named by
their sha256 prefix (see TEMPLATE_NAMES) and unknown templates abort the run so
a new family is never silently mixed into the Qwen goldens.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import jinja2
import transformers
from transformers.utils.chat_template_utils import _compile_jinja_template

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "tests" / "text" / "chat_goldens.inc"

# sha256(template)[:12] -> stable name. The templates are the Qwen family ones
# carried by the local GGUF artifacts.
TEMPLATE_NAMES = {
    "a4aee8afcf2e": "qwen35",            # Qwen3.5-35B-A3B
    "e84f32a23fdd": "qwen36",            # Qwen3.6-35B-A3B
    "8452ca85cb1e": "qwen35_9b",         # Qwen3.5-9B
    "af16f654968d": "qwen38_dspine",     # Qwen3.8-27B-DSpine drafter
    "12827f24b742": "qwen38_flashnext_gsq",  # Qwen3.8-Flash-Next
    "c3cf9e34abf4": "qwen38_flashnext_reap",  # Qwen3.8-Flash-Next REAP
    "fa5c7fb06ab4": "qwen4",             # Qwen4-35B-A3B
    "672e747c77e9": "qwen3_coder",       # Qwen3-Coder
    "cd8e9439f057": "qwen2_5",           # Qwen2.5-era small Qwen artifacts
    "f55f52930aa8": "qwen35_unsloth",    # Unsloth-Ornith-1.5-35B-A3B
    "71d9c4155712": "tiel_coder",        # Tiel-Coder-35B-A3B (qwen35moe)
}

# Templates that are not chat templates at all (a placeholder string some
# artifacts store under tokenizer.chat_template).
SKIP_HASHES = {"848bcf418b2f"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "days": {"type": "integer", "description": "Forecast days",
                             "enum": [1, 3, 7]},
                    "options": {"type": "object",
                                "properties": {"unit": {"type": "string",
                                                        "enum": ["c", "f"]}}},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the web.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


def system(content):
    return {"role": "system", "content": content}


def developer(content):
    return {"role": "developer", "content": content}


def user(content):
    return {"role": "user", "content": content}


def assistant(content, reasoning=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return message


def assistant_calls(content, calls):
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": args}}
            for name, args in calls
        ],
    }


def tool(content, tool_call_id):
    return {"role": "tool", "content": content, "tool_call_id": tool_call_id}


# (case name, messages, extra template variables)
CASES = [
    ("user_only", [user("Hello!")], {}),
    ("system_user", [system("You are a helpful assistant."), user("What is 2+2?")], {}),
    ("multi_turn",
     [system("Be helpful."), user("Hi"), assistant("Hello! How can I help?"),
      user("Tell me a joke")], {}),
    ("assistant_reasoning",
     [system("Be concise."), user("Why is the sky blue?"),
      assistant("Rayleigh scattering.",
                reasoning="The sky looks blue because air scatters short wavelengths more."),
      user("And at sunset?")], {}),
    ("assistant_think_inline",
     [user("Q?"), assistant("Let me think...\n\nThe answer is 42.")], {}),
    ("tools_no_call", [system("You are a bot."), user("Hi")], {"tools": TOOLS}),
    ("tool_call_roundtrip",
     [system("You are a bot."), user("Weather in Paris?"),
      assistant_calls("", [("get_weather", {"city": "Paris", "days": 3})]),
      tool("Sunny, 21C", "call_1"), user("Thanks!")], {"tools": TOOLS}),
    ("tool_multi_results",
     [user("Weather and search?"),
      assistant_calls("", [("get_weather", {"city": "Paris"}), ("search", {"query": "news"})]),
      tool("sunny", "call_1"), tool("headlines", "call_2"), user("done")],
     {"tools": TOOLS}),
    ("thinking_off",
     [system("S."), user("Q"), assistant("A"), user("Q2")], {"enable_thinking": False}),
    ("preserve_thinking_false",
     [user("Q1"), assistant("A1", reasoning="R1"), user("Q2"),
      assistant("A2", reasoning="R2")], {"preserve_thinking": False}),
    ("developer_role", [developer("You are dev."), user("Hi")], {}),
    ("reasoning_low", [system("S"), user("Q")], {"reasoning_effort": "low"}),
    ("mixed_args",
     [user("Do it"),
      assistant_calls("", [("get_weather", {"city": "Zürich", "days": 7, "ratio": 0.5,
                                            "flag": True, "tags": ["a", "b"],
                                            "nested": {"k": "v"}})]),
      tool("ok", "call_9"), user("next")], {"tools": TOOLS}),
    ("unicode_content", [user("café 日本語 😀")], {}),
    ("unicode_case",
     [system("ΣΑΣ"), user("ΑΣ ΑΣ."), assistant("İstanbul ß"),
      tool("ΟΔΟΣ ΣΟΦΟΣ.", "call_1"), user("Σ")], {}),
    ("no_generation_prompt", [system("S"), user("Q"), assistant("A")],
     {"add_generation_prompt": False}),
    ("image_content",
     [user([{"type": "text", "text": "Describe this"}, {"type": "image"}])],
     {"add_vision_id": True}),
]

# ---------------------------------------------------------------------------
# GGUF metadata reader (header only)
# ---------------------------------------------------------------------------


def _read_string(f):
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", errors="replace")


def _read_value(f, value_type):
    if value_type == 0:
        return struct.unpack("<B", f.read(1))[0]
    if value_type == 1:
        return struct.unpack("<b", f.read(1))[0]
    if value_type == 2:
        return struct.unpack("<H", f.read(2))[0]
    if value_type == 3:
        return struct.unpack("<h", f.read(2))[0]
    if value_type == 4:
        return struct.unpack("<I", f.read(4))[0]
    if value_type == 5:
        return struct.unpack("<i", f.read(4))[0]
    if value_type == 6:
        return struct.unpack("<f", f.read(4))[0]
    if value_type == 7:
        return bool(struct.unpack("<B", f.read(1))[0])
    if value_type == 8:
        return _read_string(f)
    if value_type == 9:
        (element_type,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        return [_read_value(f, element_type) for _ in range(count)]
    if value_type == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if value_type == 11:
        return struct.unpack("<q", f.read(8))[0]
    if value_type == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"unknown GGUF metadata type {value_type}")


def gguf_chat_template(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        struct.unpack("<I", f.read(4))
        struct.unpack("<Q", f.read(8))
        (count,) = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            key = _read_string(f)
            (value_type,) = struct.unpack("<I", f.read(4))
            value = _read_value(f, value_type)
            if key == "tokenizer.chat_template" and isinstance(value, str):
                return value
    return None


# ---------------------------------------------------------------------------
# C++ emission helpers
# ---------------------------------------------------------------------------


def raw_string(text, prefix):
    """A C++ raw string literal with a delimiter not present in text."""
    index = 0
    while True:
        delimiter = prefix + (str(index) if index else "")
        if f'){delimiter}"' not in text:
            return f'R"{delimiter}({text}){delimiter}"'
        index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", nargs="+", help="GGUF artifacts carrying Qwen chat templates")
    args = parser.parse_args()

    templates = {}
    sources = {}
    for artifact in args.artifacts:
        template = gguf_chat_template(artifact)
        if template is None:
            print(f"skip {artifact}: no chat template", file=sys.stderr)
            continue
        digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
        if digest in SKIP_HASHES:
            print(f"skip {artifact}: placeholder template {digest}", file=sys.stderr)
            continue
        if digest not in TEMPLATE_NAMES:
            raise SystemExit(
                f"{artifact}: unknown chat template sha256:{digest}; add it to TEMPLATE_NAMES "
                "(and confirm the renderer covers it) instead of mixing it in silently")
        name = TEMPLATE_NAMES[digest]
        if name in templates and templates[name] != template:
            raise SystemExit(f"template hash collision for {name}")
        templates[name] = template
        sources.setdefault(name, []).append(Path(artifact).name)

    if not templates:
        raise SystemExit("no Qwen chat templates found in the given artifacts")

    compiled = {name: _compile_jinja_template(template) for name, template in templates.items()}

    records = []
    for case_name, messages, extra in CASES:
        for name in sorted(templates):
            render_vars = {
                "messages": messages,
                "tools": extra.get("tools"),
                "documents": None,
                "add_generation_prompt": extra.get("add_generation_prompt", True),
            }
            for key, value in extra.items():
                if key not in ("tools", "add_generation_prompt"):
                    render_vars[key] = value
            try:
                expected = compiled[name].render(**render_vars)
                error = False
            except Exception as exc:  # noqa: BLE001 - the oracle records the failure
                expected = ""
                error = True
                print(f"note {name}/{case_name}: oracle raised {type(exc).__name__}: {exc}",
                      file=sys.stderr)
            fixture = {"messages": messages,
                       "options": {key: value for key, value in render_vars.items()
                                   if key not in ("messages", "documents", "tools")}}
            if render_vars.get("tools") is not None:
                fixture["tools"] = render_vars["tools"]
            records.append((name, case_name, json.dumps(fixture, ensure_ascii=False),
                             expected, error))

    lines = []
    lines.append("// Generated by tools/gen_chat_goldens.py. Do not edit.")
    lines.append(f"// Oracle: Python jinja2 {jinja2.__version__} in the Hugging Face environment")
    lines.append(f"// (transformers {transformers.__version__} _compile_jinja_template).")
    lines.append("// Template sources come from the GGUF artifacts listed per template.")
    lines.append("")
    lines.append("struct GoldenTemplate {")
    lines.append("    const char* name;")
    lines.append("    const char* source;")
    lines.append("};")
    lines.append("static const GoldenTemplate kGoldenTemplates[] = {")
    for name in sorted(templates):
        lines.append(f"    // {', '.join(sorted(set(sources[name])))}")
        lines.append(f"    {{\"{name}\", {raw_string(templates[name], 'JINJA')}}},")
    lines.append("};")
    lines.append("")
    lines.append("struct GoldenCase {")
    lines.append("    const char* template_name;")
    lines.append("    const char* case_name;")
    lines.append("    const char* fixture_json;")
    lines.append("    const char* expected;")
    lines.append("    bool expect_error;")
    lines.append("};")
    lines.append("static const GoldenCase kGoldenCases[] = {")
    for name, case_name, fixture, expected, error in records:
        lines.append(f"    {{\"{name}\", \"{case_name}\",")
        lines.append(f"     {raw_string(fixture, 'FIXTURE')},")
        lines.append(f"     {raw_string(expected, 'GOLDEN')}, {str(error).lower()}}},")
    lines.append("};")
    lines.append("")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    errors = sum(1 for record in records if record[4])
    print(f"wrote {OUTPUT}: {len(templates)} templates, {len(records)} cases "
          f"({errors} expected-error cases)")


if __name__ == "__main__":
    main()
