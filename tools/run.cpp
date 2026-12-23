// rocminfer_run: load a GGUF, generate from a text prompt, print the result.
#include "engine/engine.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

using namespace rocminfer::engine;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: rocminfer_run <model.gguf> <prompt> [--tokens N] "
                     "[--context M] [--chunk C]\n");
        return 2;
    }
    EngineOptions opt;
    opt.model_path = argv[1];
    const std::string prompt = argv[2];
    int tokens = 32;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) {
            tokens = std::atoi(argv[++i]);
        } else if (a == "--context" && i + 1 < argc) {
            opt.max_context = std::atoi(argv[++i]);
        } else if (a == "--chunk" && i + 1 < argc) {
            opt.prefill_chunk = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    try {
        Rdna2Engine engine(opt);
        std::printf("%s", engine.startup_report().c_str());
        GenerationOptions go;
        go.max_new_tokens = tokens;
        const GenerationResult result = engine.generate_text(prompt, go);
        std::printf("--- prompt ---\n%s\n--- output ---\n%s\n", prompt.c_str(),
                    engine.decode(result.output_token_ids, false).c_str());
        const double pre_tps =
            result.prefill_seconds > 0 ? result.prefill_tokens / result.prefill_seconds : 0.0;
        const double dec_tps =
            result.decode_seconds > 0 ? result.decode_tokens / result.decode_seconds : 0.0;
        std::printf("prefill %.1f tok/s  decode %.2f tok/s  (%d + %d tokens)\n", pre_tps,
                    dec_tps, result.prefill_tokens, result.decode_tokens);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
