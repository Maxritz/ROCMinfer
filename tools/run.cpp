// rocminfer_run: load a GGUF, generate from a text prompt, print the result.
// Options mirror the engine's tuned surface (linear policy, memory envelope,
// speculation, batching, tracing) so every measured configuration can be
// reproduced from this tree.
#include "engine/engine.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

using namespace rocminfer::engine;

namespace {

std::vector<int> parse_ids(const char* text) {
    std::vector<int> ids;
    const std::string list = text;
    std::size_t pos = 0;
    while (pos < list.size()) {
        const std::size_t comma = list.find(',', pos);
        ids.push_back(std::atoi(list.substr(pos, comma - pos).c_str()));
        pos = comma == std::string::npos ? list.size() : comma + 1;
    }
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: rocminfer_run <model.gguf> <prompt> [--tokens N] [--context M] "
                     "[--chunk C] [--a8] [--vram-mib N] [--host-mib N] [--requests N] "
                     "[--spec N] [--mtp FILE] [--lookup N] [--trace FILE] [--seed IDS] "
                     "[--requant N]\n");
        return 2;
    }
    EngineOptions opt;
    opt.model_path = argv[1];
    const std::string prompt = argv[2];
    int tokens = 32;
    int warmup = 0;
    int requests = 1;
    int spec = 0;
    int lookup = 0;
    std::vector<int> seed_ids;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--tokens" && i + 1 < argc) {
            tokens = std::atoi(next());
        } else if (a == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(next());
        } else if (a == "--context" && i + 1 < argc) {
            opt.max_context = std::atoi(next());
        } else if (a == "--chunk" && i + 1 < argc) {
            opt.prefill_chunk = std::atoi(next());
        } else if (a == "--a8") {
            opt.linear_policy = LinearPolicy::AllowA8;
        } else if (a == "--vram-mib" && i + 1 < argc) {
            opt.vram_weight_cache_mib = static_cast<std::uint64_t>(std::atoll(next()));
        } else if (a == "--host-mib" && i + 1 < argc) {
            opt.host_expert_cache_mib = static_cast<std::uint64_t>(std::atoll(next()));
        } else if (a == "--requests" && i + 1 < argc) {
            requests = std::atoi(next());
            opt.max_sequences = requests;
        } else if (a == "--spec" && i + 1 < argc) {
            spec = std::atoi(next());
            opt.mtp_draft_tokens = spec;
        } else if (a == "--mtp" && i + 1 < argc) {
            opt.mtp_model_path = next();
        } else if (a == "--lookup" && i + 1 < argc) {
            lookup = std::atoi(next());
            opt.lookup_draft_tokens = lookup;
        } else if (a == "--seed" && i + 1 < argc) {
            seed_ids = parse_ids(next());
        } else if (a == "--requant" && i + 1 < argc) {
            opt.requant_bits = std::atoi(next());
        } else if (a == "--trace" && i + 1 < argc) {
            opt.trace.enabled = true;
            opt.trace.path = next();
            opt.trace.format = TraceFormat::Jsonl;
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
        for (int w = 0; w < warmup; ++w) {
            GenerationOptions warm = go;
            (void)engine.generate_tokens(seed_ids.empty() ? engine.tokenize(prompt) : seed_ids, warm);
        }
        const std::vector<int> prompt_ids =
            seed_ids.empty() ? engine.tokenize(prompt) : seed_ids;
        int total_prefill = 0, total_decode = 0;
        double prefill_s = 0.0, decode_s = 0.0;
        if (requests > 1) {
            std::vector<std::vector<int>> prompts(
                static_cast<std::size_t>(requests), prompt_ids);
            std::vector<GenerationOptions> opts(static_cast<std::size_t>(requests), go);
            const auto results = engine.generate_multi_tokens(prompts, opts);
            for (std::size_t r = 0; r < results.size(); ++r) {
                std::printf("--- request %zu ---\n%s\n", r,
                            engine.decode(results[r].output_token_ids, false).c_str());
                total_prefill += results[r].prefill_tokens;
                total_decode += results[r].decode_tokens;
                prefill_s += results[r].prefill_seconds;
                decode_s += results[r].decode_seconds;
            }
        } else {
            const GenerationResult result = engine.generate_tokens(prompt_ids, go);
            std::printf("--- prompt ---\n%s\n--- output ---\n%s\n", prompt.c_str(),
                        engine.decode(result.output_token_ids, false).c_str());
            total_prefill = result.prefill_tokens;
            total_decode = result.decode_tokens;
            prefill_s = result.prefill_seconds;
            decode_s = result.decode_seconds;
        }
        std::printf("prefill %.1f tok/s  decode %.2f tok/s  (%d + %d tokens)\n",
                    prefill_s > 0 ? total_prefill / prefill_s : 0.0,
                    decode_s > 0 ? total_decode / decode_s : 0.0, total_prefill,
                    total_decode);
        engine.write_trace();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
