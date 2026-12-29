// rocminfer_run: load a GGUF, generate from a text prompt, print the result.
// Options mirror the engine's tuned surface (linear policy, memory envelope,
// speculation, batching, tracing) so every measured configuration can be
// reproduced from this tree.
#include "engine/engine.h"
#include "adaptive/adaptive.h"

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace rocminfer;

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
                     "[--spec N] [--mtp FILE] [--dflash FILE] [--dflash-tokens N] [--lookup N] "
                     "[--trace FILE] [--seed IDS] [--requant N] [--prompt-file FILE] "
                     "[--chat-template] [--chat-template-file FILE] [--tokenizer-model FILE] "
                     "[--temperature T] [--top-p P] [--top-k K] [--rng-seed N] "
                     "[--seed-repeat IDS COUNT] [--ignore-stop-tokens]\n");
        return 2;
    }
    EngineOptions opt;
    opt.model_path = argv[1];
    std::string prompt = argv[2];
    int tokens = 32;
    int warmup = 0;
    int bench_runs = 1;
    int requests = 1;
    int spec = 0;
    int lookup = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    std::uint64_t rng_seed = 0;
    bool print_ids = false;
    bool chat_template = false;
    bool ignore_stop_tokens = false;
    bool ppl_mode = false;
    bool ppl_bos = false;
    int ppl_bos_id = -1;
    std::string ppl_file;
    int gen_bos_id = -1;
    std::string adaptive_path;
    std::string capability_manifest_path;
    std::string prompt_file;
    std::vector<int> seed_ids;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--tokens" && i + 1 < argc) {
            tokens = std::atoi(next());
        } else if (a == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(next());
        } else if (a == "--bench-runs" && i + 1 < argc) {
            bench_runs = std::atoi(next());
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
        } else if (a == "--dflash" && i + 1 < argc) {
            opt.dflash_model_path = next();
        } else if (a == "--dflash-tokens" && i + 1 < argc) {
            opt.dflash_draft_tokens = std::atoi(next());
        } else if (a == "--lookup" && i + 1 < argc) {
            lookup = std::atoi(next());
            opt.lookup_draft_tokens = lookup;
        } else if (a == "--temperature" && i + 1 < argc) {
            temperature = std::strtof(next(), nullptr);
        } else if (a == "--top-p" && i + 1 < argc) {
            top_p = std::strtof(next(), nullptr);
        } else if (a == "--top-k" && i + 1 < argc) {
            top_k = std::atoi(next());
        } else if (a == "--rng-seed" && i + 1 < argc) {
            rng_seed = static_cast<std::uint64_t>(std::strtoull(next(), nullptr, 10));
        } else if (a == "--ignore-stop-tokens") {
            // For fixed-length performance runs only; this intentionally permits
            // output past EOS so all models perform the same decode work.
            // Applied to GenerationOptions below.
            ignore_stop_tokens = true;
        } else if (a == "--seed" && i + 1 < argc) {
            seed_ids = parse_ids(next());
        } else if (a == "--seed-repeat" && i + 2 < argc) {
            const std::vector<int> pattern = parse_ids(next());
            const int repeats = std::atoi(next());
            if (pattern.empty() || repeats <= 0 ||
                static_cast<std::size_t>(repeats) >
                    std::numeric_limits<std::size_t>::max() / pattern.size()) {
                std::fprintf(stderr,
                             "--seed-repeat requires a non-empty IDS pattern and positive COUNT\n");
                return 2;
            }
            seed_ids.clear();
            seed_ids.reserve(pattern.size() * static_cast<std::size_t>(repeats));
            for (int r = 0; r < repeats; ++r)
                seed_ids.insert(seed_ids.end(), pattern.begin(), pattern.end());
        } else if (a == "--requant" && i + 1 < argc) {
            opt.requant_bits = std::atoi(next());
        } else if (a == "--trace" && i + 1 < argc) {
            opt.trace.enabled = true;
            opt.trace.path = next();
            opt.trace.format = TraceFormat::Jsonl;
        } else if (a == "--adaptive" && i + 1 < argc) {
            adaptive_path = next();
        } else if (a == "--capability-manifest" && i + 1 < argc) {
            capability_manifest_path = next();
        } else if (a == "--ppl") {
            ppl_mode = true;
        } else if (a == "--ppl-bos" && i + 1 < argc) {
            ppl_mode = true;
            ppl_bos = true;
            ppl_bos_id = std::atoi(next());
        } else if (a == "--ppl-file" && i + 1 < argc) {
            ppl_mode = true;
            ppl_file = next();
        } else if (a == "--prompt-file" && i + 1 < argc) {
            prompt_file = next();
        } else if (a == "--bos" && i + 1 < argc) {
            gen_bos_id = std::atoi(next());
        } else if (a == "--ids") {
            print_ids = true;
        } else if (a == "--chat-template") {
            chat_template = true;
        } else if (a == "--chat-template-file" && i + 1 < argc) {
            opt.chat_template_path = next();
            chat_template = true;
        } else if (a == "--tokenizer-model" && i + 1 < argc) {
            opt.tokenizer_model_path = next();
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    try {
        if (!std::isfinite(temperature) || temperature < 0.0f ||
            !std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f || top_k < 0) {
            throw std::invalid_argument(
                "sampling requires finite temperature >= 0, top-p in (0, 1], and top-k >= 0");
        }
        std::string prompt_text;
        if (!prompt_file.empty()) {
            std::ifstream f(prompt_file, std::ios::binary);
            if (!f) {
                std::fprintf(stderr, "cannot open %s\n", prompt_file.c_str());
                return 2;
            }
            prompt_text.assign((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
            prompt = prompt_text;
        }
        if (chat_template && (!seed_ids.empty() || requests != 1 || gen_bos_id >= 0)) {
            std::fprintf(stderr,
                         "--chat-template requires one text prompt; do not combine with --seed, "
                         "--requests, or --bos\n");
            return 2;
        }
        Rdna2Engine engine(opt);        std::printf("%s", engine.startup_report().c_str());
        if (ppl_mode) {
            // Accuracy check for lossy-path comparisons: mean negative log-likelihood
            // of the token sequence under the model (lower is better; PPL = exp(nll)).
            std::vector<int> ids;
            if (!ppl_file.empty()) {
                std::ifstream f(ppl_file, std::ios::binary);
                if (!f) {
                    std::fprintf(stderr, "cannot open %s\n", ppl_file.c_str());
                    return 2;
                }
                std::string text((std::istreambuf_iterator<char>(f)),
                                 std::istreambuf_iterator<char>());
                ids = engine.tokenize(text);
            } else {
                ids = seed_ids.empty() ? engine.tokenize(prompt) : seed_ids;
            }
            if (ids.size() < 2) {
                std::fprintf(stderr, "--ppl needs at least 2 tokens\n");
                return 2;
            }
            std::vector<int> seq = ids;
            if (ppl_bos && ppl_bos_id >= 0 && seq[0] != ppl_bos_id) {
                // Some templates begin with a BOS token; scoring prepends it explicitly.
                seq.insert(seq.begin(), ppl_bos_id);
            }
            // Non-overlapping windows of max_context tokens (same chunking as
            // llama-perplexity with -c N): token NLL is weighted by token count.
            const int ctx = std::max(2, opt.max_context);
            double sum = 0.0;
            std::size_t total = 0;
            for (std::size_t start = 0; start + 1 < seq.size(); start += static_cast<std::size_t>(ctx)) {
                const std::size_t len = std::min(static_cast<std::size_t>(ctx), seq.size() - start);
                std::vector<int> win(seq.begin() + static_cast<std::ptrdiff_t>(start),
                                     seq.begin() + static_cast<std::ptrdiff_t>(start + len));
                const std::vector<float> logp = engine.score_tokens(win, 1);
                for (float v : logp) sum += -double(v);
                total += logp.size();
            }
            const double nll = total ? sum / double(total) : 0.0;
            std::printf("ppl: tokens=%zu nll=%.6f ppl=%.4f\n", total, nll, std::exp(nll));
            return 0;
        }
        GenerationOptions go;
        go.max_new_tokens = tokens;
        go.temperature = temperature;
        go.top_p = top_p;
        go.top_k = top_k;
        go.seed = rng_seed;
        go.ignore_stop_tokens = ignore_stop_tokens;
        for (int w = 0; w < warmup; ++w) {
            GenerationOptions warm = go;
            if (chat_template)
                (void)engine.generate_text(prompt, warm);
            else
                (void)engine.generate_tokens(seed_ids.empty() ? engine.tokenize(prompt) : seed_ids,
                                             warm);
        }
        const std::vector<int> prompt_ids =
            seed_ids.empty() ? engine.tokenize(prompt) : seed_ids;
        std::vector<int> gen_ids = prompt_ids;
        if (gen_bos_id >= 0 && (gen_ids.empty() || gen_ids[0] != gen_bos_id)) {
            gen_ids.insert(gen_ids.begin(), gen_bos_id);
        }
        int total_prefill = 0, total_decode = 0, total_decode_generated = 0;
        double prefill_s = 0.0, decode_s = 0.0, prepare_s = 0.0;
        const int measured_runs = std::max(1, bench_runs);
        std::vector<std::vector<int>> last_outputs;
        for (int run = 0; run < measured_runs; ++run) {
            last_outputs.clear();
            if (requests > 1) {
                std::vector<std::vector<int>> prompts(
                    static_cast<std::size_t>(requests), prompt_ids);
                std::vector<GenerationOptions> opts(static_cast<std::size_t>(requests), go);
                const auto results = engine.generate_multi_tokens(prompts, opts);
                for (const auto& result : results) {
                    last_outputs.push_back(result.output_token_ids);
                    total_prefill += result.prefill_tokens;
                    total_decode += result.decode_tokens;
                    total_decode_generated += result.decode_generated_tokens;
                    prefill_s += result.prefill_seconds;
                    decode_s += result.decode_seconds;
                    prepare_s += result.prepare_seconds;
                }
            } else {
                const GenerationResult result = chat_template
                    ? engine.generate_text(prompt, go)
                    : engine.generate_tokens(gen_ids, go);
                last_outputs.push_back(result.output_token_ids);
                total_prefill += result.prefill_tokens;
                total_decode += result.decode_tokens;
                total_decode_generated += result.decode_generated_tokens;
                prefill_s += result.prefill_seconds;
                decode_s += result.decode_seconds;
                prepare_s += result.prepare_seconds;
            }
        }
        if (requests > 1) {
            for (std::size_t r = 0; r < last_outputs.size(); ++r) {
                std::printf("--- request %zu ---\n%s\n", r,
                            engine.decode(last_outputs[r], false).c_str());
                if (print_ids) {
                    std::printf("ids:");
                    for (int id : last_outputs[r]) std::printf(" %d", id);
                    std::printf("\n");
                }
            }
        } else if (!last_outputs.empty()) {
            std::printf("--- prompt ---\n%s\n--- output ---\n%s\n", prompt.c_str(),
                        engine.decode(last_outputs.front(), false).c_str());
            if (print_ids) {
                std::printf("ids:");
                for (int id : last_outputs.front()) std::printf(" %d", id);
                std::printf("\n");
            }
        }
        char decode_report[64];
        if (total_decode_generated > 0 && decode_s > 0.0)
            std::snprintf(decode_report, sizeof(decode_report), "%.2f tok/s",
                          total_decode_generated / decode_s);
        else
            std::snprintf(decode_report, sizeof(decode_report), "n/a");
        std::printf("prefill %.1f tok/s  decode %s  (%d + %d tokens, %d measured run%s)\n",
                    prefill_s > 0 ? total_prefill / prefill_s : 0.0, decode_report,
                    total_prefill, total_decode, measured_runs, measured_runs == 1 ? "" : "s");
        // Report tokenization time so users can see it's not the bottleneck
        // (decode is memory-bound on weight streaming, not tokenization-bound).
        if (prepare_s > 0.0)
            std::printf("tokenize %.2f ms  (vs prefill %.1f ms = %.1fx smaller)\n",
                        prepare_s * 1000.0, prefill_s * 1000.0,
                        prefill_s > 0 ? prefill_s / prepare_s : 0.0);
        if (!capability_manifest_path.empty()) {
            rocminfer::adaptive::CapabilityManifest cm;
            cm.model_fingerprint = opt.model_path.string();
            cm.arch = "llama";
            auto add = [&](const char* n, rocminfer::adaptive::CapabilityState s, const char* note) {
                rocminfer::adaptive::Capability c; c.name = n; c.state = s; c.note = note; cm.caps.push_back(c);
            };
            using S = rocminfer::adaptive::CapabilityState;
            add("dense_matmul", S::Supported, "quantized i8/A8 path");
            add("moe_streaming", S::Supported, "active experts only");
            add("dense_in_ram", S::Supported, "host tier fallback");
            add("kv_rot4", S::Supported, "ROT4 KV quant");
            add("graph_capture", S::Experimental, "opt-in, correctness issue");
            std::ofstream mf(capability_manifest_path);
            if (mf) { mf << cm.to_json(); mf.close();
                std::printf("capability manifest: wrote %s\\n", capability_manifest_path.c_str()); }
        }
        engine.set_adaptive_perf(prefill_s > 0 ? total_prefill / prefill_s : 0.0,
                                 (total_decode_generated > 0 && decode_s > 0.0)
                                     ? total_decode_generated / decode_s : 0.0);
        if (!adaptive_path.empty()) {
            // Finalize the live engine's profile (routing counts, reward, sidecar)
            // instead of a throwaway engine that never saw a single token.
            engine.write_adaptive(adaptive_path);
            std::printf("adaptive: wrote %s\n", adaptive_path.c_str());
        }
        engine.write_trace();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
