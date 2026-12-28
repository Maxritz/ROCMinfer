// rocminfer_serve: OpenAI- and Anthropic-compatible HTTP endpoints over the
// RDNA2 engine. One engine per process; generation is serialized.
#include "engine/engine.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using namespace rocminfer;
using Json = nlohmann::json;

namespace {

// Converts the request's message objects into conversation turns (text content
// only; roles are passed through so the template decides the markup).
std::vector<ChatTurn> to_turns(const Json& messages) {
    std::vector<ChatTurn> turns;
    turns.reserve(messages.size());
    for (const auto& m : messages) {
        ChatTurn turn;
        turn.role = m.value("role", "user");
        if (m.contains("content")) {
            if (m["content"].is_string()) {
                turn.content = m["content"].get<std::string>();
            } else if (m["content"].is_array()) {
                for (const auto& part : m["content"])
                    if (part.value("type", "") == "text") turn.content += part.value("text", "");
            }
        }
        turns.push_back(std::move(turn));
    }
    return turns;
}

// Removes and returns the longest valid UTF-8 prefix of `pending`; an incomplete
// trailing sequence stays buffered for the next token.
std::string take_utf8(std::string& pending) {
    std::size_t cut = 0;
    std::size_t i = 0;
    while (i < pending.size()) {
        const unsigned char c = static_cast<unsigned char>(pending[i]);
        std::size_t len = 1;
        if (c < 0x80) {
            len = 1;
        } else if ((c >> 5) == 0x6) {
            len = 2;
        } else if ((c >> 4) == 0xE) {
            len = 3;
        } else if ((c >> 3) == 0x1E) {
            len = 4;
        } else {
            ++i;  // invalid byte: pass it through
            cut = i;
            continue;
        }
        if (i + len > pending.size()) break;  // incomplete sequence
        i += len;
        cut = i;
    }
    std::string out = pending.substr(0, cut);
    pending.erase(0, cut);
    return out;
}

std::string sse(const Json& payload) { return "data: " + payload.dump() + "\n\n"; }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: rocminfer_serve <model.gguf> [--port N] [--context M] "
                             "[--chunk C] [--a8]\n");
        return 2;
    }
    EngineOptions opt;
    opt.model_path = argv[1];
    int port = 8080;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (a == "--context" && i + 1 < argc) {
            opt.max_context = std::atoi(argv[++i]);
        } else if (a == "--chunk" && i + 1 < argc) {
            opt.prefill_chunk = std::atoi(argv[++i]);
        } else if (a == "--a8") {
            opt.linear_policy = LinearPolicy::AllowA8;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    try {
        Rdna2Engine engine(opt);
        std::fprintf(stderr, "%s", engine.startup_report().c_str());
        std::mutex mu;
        httplib::Server server;

        server.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
            Json body;
            body["object"] = "list";
            body["data"] = Json::array(
                {{{"id", std::string(argv[1])}, {"object", "model"}, {"owned_by", "rocminfer"}}});
            res.set_content(body.dump(), "application/json");
        });

        // Blocking generation shared by the non-streaming OpenAI and Anthropic shapes.
        auto generate = [&](const std::vector<ChatTurn>& turns, int max_tokens) {
            std::lock_guard<std::mutex> lock(mu);
            GenerationOptions go;
            go.max_new_tokens = max_tokens;
            const std::vector<int> ids =
                engine.tokenize(engine.render_chat(turns, /*enable_thinking=*/false));
            const GenerationResult r = engine.generate_tokens(ids, go);
            return std::make_pair(engine.decode(r.output_token_ids, true), r);
        };

        server.Post("/v1/chat/completions", [&](const httplib::Request& req,
                                                httplib::Response& res) {
            try {
                const Json in = Json::parse(req.body);
                const std::vector<ChatTurn> turns = to_turns(in.value("messages", Json::array()));
                const int max_tokens = in.value("max_tokens", 64);
                const bool stream = in.value("stream", false);
                const std::string model = in.value("model", "rocminfer");
                if (!stream) {
                    const auto [text, r] = generate(turns, max_tokens);
                    Json out;
                    out["id"] = "chatcmpl-rocminfer";
                    out["object"] = "chat.completion";
                    out["model"] = model;
                    out["choices"] = Json::array({{{"index", 0},
                                                    {"message", {{"role", "assistant"},
                                                                 {"content", text}}},
                                                    {"finish_reason", "stop"}}});
                    out["usage"] = {{"prompt_tokens", r.prefill_tokens},
                                    {"completion_tokens", r.decode_tokens},
                                    {"total_tokens", r.prefill_tokens + r.decode_tokens}};
                    res.set_content(out.dump(), "application/json");
                    return;
                }
                // True streaming: each committed token is written as one SSE delta.
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [&, turns, max_tokens, model](std::size_t, httplib::DataSink& sink) {
                        std::lock_guard<std::mutex> lock(mu);
                        Json head;
                        head["id"] = "chatcmpl-rocminfer";
                        head["object"] = "chat.completion.chunk";
                        head["model"] = model;
                        head["choices"] = Json::array(
                            {{{"index", 0}, {"delta", {{"role", "assistant"}}},
                              {"finish_reason", nullptr}}});
                        std::string s = sse(head);
                        sink.write(s.data(), s.size());
                        std::string pending;
                        std::string failure;
                        GenerationOptions go;
                        go.max_new_tokens = max_tokens;
                        go.on_token = [&](int id) {
                            engine.decode_single(id, false, pending);
                            const std::string piece = take_utf8(pending);
                            if (piece.empty()) return;
                            Json ch;
                            ch["id"] = "chatcmpl-rocminfer";
                            ch["object"] = "chat.completion.chunk";
                            ch["model"] = model;
                            ch["choices"] = Json::array(
                                {{{"index", 0},
                                  {"delta", {{"content", piece}}},
                                  {"finish_reason", nullptr}}});
                            const std::string payload = sse(ch);
                            sink.write(payload.data(), payload.size());
                        };
                        try {
                            const std::vector<int> ids = engine.tokenize(
                                engine.render_chat(turns, /*enable_thinking=*/false));
                            (void)engine.generate_tokens(ids, go);
                        } catch (const std::exception& e) {
                            failure = e.what();
                        }
                        Json fin;
                        fin["id"] = "chatcmpl-rocminfer";
                        fin["object"] = "chat.completion.chunk";
                        fin["model"] = model;
                        fin["choices"] = Json::array(
                            {{{"index", 0}, {"delta", Json::object()}, {"finish_reason", "stop"}}});
                        if (!failure.empty()) fin["error"] = failure;
                        const std::string tail = sse(fin) + "data: [DONE]\n\n";
                        sink.write(tail.data(), tail.size());
                        sink.done();
                        return true;
                    });
            } catch (const std::exception& e) {
                res.status = 500;
                res.set_content(Json{{"error", {{"message", e.what()}}}}.dump(),
                                "application/json");
            }
        });

        server.Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
            try {
                const Json in = Json::parse(req.body);
                const int max_tokens = in.value("max_tokens", 64);
                const std::string prompt = in.value("prompt", "");
                // Raw completion: the prompt is tokenized as-is, no chat template.
                std::lock_guard<std::mutex> lock(mu);
                GenerationOptions go;
                go.max_new_tokens = max_tokens;
                const GenerationResult r = engine.generate_tokens(engine.tokenize(prompt), go);
                const std::string text = engine.decode(r.output_token_ids, true);
                Json out;
                out["id"] = "cmpl-rocminfer";
                out["object"] = "text_completion";
                out["model"] = in.value("model", "rocminfer");
                out["choices"] = Json::array(
                    {{{"index", 0}, {"text", text}, {"finish_reason", "stop"}}});
                out["usage"] = {{"prompt_tokens", r.prefill_tokens},
                                {"completion_tokens", r.decode_tokens},
                                {"total_tokens", r.prefill_tokens + r.decode_tokens}};
                res.set_content(out.dump(), "application/json");
            } catch (const std::exception& e) {
                res.status = 500;
                res.set_content(Json{{"error", {{"message", e.what()}}}}.dump(),
                                "application/json");
            }
        });

        // Anthropic Messages API (non-streaming).
        server.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
            try {
                const Json in = Json::parse(req.body);
                std::string system;
                if (in.contains("system")) {
                    if (in["system"].is_string()) system = in["system"].get<std::string>();
                    else if (in["system"].is_array())
                        for (const auto& part : in["system"])
                            if (part.value("type", "") == "text") system += part.value("text", "");
                }
                std::vector<ChatTurn> turns;
                if (!system.empty()) turns.push_back({"system", system});
                for (auto& turn : to_turns(in.value("messages", Json::array())))
                    turns.push_back(std::move(turn));
                const int max_tokens = in.value("max_tokens", 64);
                const auto [text, r] = generate(turns, max_tokens);
                Json out;
                out["id"] = "msg_rocminfer";
                out["type"] = "message";
                out["role"] = "assistant";
                out["model"] = in.value("model", "rocminfer");
                out["content"] = Json::array({{{"type", "text"}, {"text", text}}});
                out["stop_reason"] = "end_turn";
                out["usage"] = {{"input_tokens", r.prefill_tokens},
                                {"output_tokens", r.decode_tokens}};
                res.set_content(out.dump(), "application/json");
            } catch (const std::exception& e) {
                res.status = 500;
                res.set_content(Json{{"type", "error"}, {"error", {{"message", e.what()}}}}.dump(),
                                "application/json");
            }
        });

        std::fprintf(stderr, "rocminfer_serve listening on http://127.0.0.1:%d\n", port);
        if (!server.listen("127.0.0.1", port)) {
            std::fprintf(stderr, "ERROR: cannot bind port %d\n", port);
            return 1;
        }
        // Server shut down cleanly: persist the learned profile before exit.
        engine.write_trace();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
