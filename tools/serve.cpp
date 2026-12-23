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
#include <vector>

using namespace rocminfer::engine;
using Json = nlohmann::json;

namespace {

// Last user message becomes the prompt; system messages become the system text.
std::pair<std::string, std::string> split_messages(const Json& messages) {
    std::string system;
    std::string user;
    for (const auto& m : messages) {
        const std::string role = m.value("role", "user");
        std::string content;
        if (m.contains("content")) {
            if (m["content"].is_string()) {
                content = m["content"].get<std::string>();
            } else if (m["content"].is_array()) {
                for (const auto& part : m["content"])
                    if (part.value("type", "") == "text") content += part.value("text", "");
            }
        }
        if (role == "system") {
            if (!system.empty()) system += "\n";
            system += content;
        } else if (role == "user") {
            user = content;
        }
    }
    return {system, user};
}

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

        // Shared generation for the OpenAI and Anthropic shapes.
        auto generate = [&](const std::string& system, const std::string& user, int max_tokens) {
            std::lock_guard<std::mutex> lock(mu);
            GenerationOptions go;
            go.max_new_tokens = max_tokens;
            const std::vector<int> ids = engine.tokenize(
                engine.render_chat(user, system, /*enable_thinking=*/false));
            const GenerationResult r = engine.generate_tokens(ids, go);
            return std::make_pair(engine.decode(r.output_token_ids, true), r);
        };

        server.Post("/v1/chat/completions", [&](const httplib::Request& req,
                                                httplib::Response& res) {
            try {
                const Json in = Json::parse(req.body);
                const auto [system, user] = split_messages(in.value("messages", Json::array()));
                const int max_tokens = in.value("max_tokens", 64);
                const bool stream = in.value("stream", false);
                const auto [text, r] = generate(system, user, max_tokens);
                const std::string id = "chatcmpl-rocminfer";
                if (!stream) {
                    Json out;
                    out["id"] = id;
                    out["object"] = "chat.completion";
                    out["model"] = in.value("model", "rocminfer");
                    out["choices"] = Json::array({{{"index", 0},
                                                    {"message", {{"role", "assistant"},
                                                                 {"content", text}}},
                                                    {"finish_reason", "stop"}}});
                    out["usage"] = {{"prompt_tokens", r.prefill_tokens},
                                    {"completion_tokens", r.decode_tokens},
                                    {"total_tokens", r.prefill_tokens + r.decode_tokens}};
                    res.set_content(out.dump(), "application/json");
                } else {
                    Json chunk;
                    chunk["id"] = id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["model"] = in.value("model", "rocminfer");
                    chunk["choices"] = Json::array(
                        {{{"index", 0},
                          {"delta", {{"role", "assistant"}, {"content", text}}},
                          {"finish_reason", "stop"}}});
                    std::string sse = "data: " + chunk.dump() + "\n\n";
                    Json done;
                    done["choices"] = Json::array({{{"index", 0}, {"delta", Json::object()},
                                                    {"finish_reason", "stop"}}});
                    sse += "data: " + done.dump() + "\n\ndata: [DONE]\n\n";
                    res.set_content(sse, "text/event-stream");
                }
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
                const auto [text, r] = generate("", prompt, max_tokens);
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
                const auto [ignored_sys, user] = split_messages(in.value("messages", Json::array()));
                (void)ignored_sys;
                const int max_tokens = in.value("max_tokens", 64);
                const auto [text, r] = generate(system, user, max_tokens);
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
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
