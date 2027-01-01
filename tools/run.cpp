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
                     "[--trace FILE] [--seed IDS] [--requant N] [--prompt-file FILE] [--stats]\n");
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
    bool print_ids = false;
    bool use_chat = false;
    bool print_final_stats = false;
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
            // An MTP head without a width silently does nothing: q35m_mtp_active stays 0,
            // the head's VRAM is still reserved, and benchmarks read as a net loss.
            // Default the width to the measured sweet spot (4) unless --spec also given.
            if (spec == 0) spec = 4;
            opt.mtp_draft_tokens = spec;
        } else if (a == "--dflash" && i + 1 < argc) {
            opt.dflash_model_path = next();
        } else if (a == "--dflash-tokens" && i + 1 < argc) {
            opt.dflash_draft_tokens = std::atoi(next());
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
        } else if (a == "--chat") {
            use_chat = true;
        } else if (a == "--stats") {
            print_final_stats = true;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (bench_runs < 1 || requests < 1 || warmup < 0 || tokens < 0) {
        std::fprintf(stderr, "--bench-runs/--requests must be positive; --warmup/--tokens nonnegative\n");
        return 2;
    }
    try {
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
        Rdna2Engine engine(opt);        std::printf("%s", engine.startup_report().c_str());
        if (use_chat && !ppl_mode && seed_ids.empty()) {
            try {
                const std::string rendered = engine.render_chat(prompt);
                if (!rendered.empty() && rendered != engine.render_chat(""))
                    prompt = rendered;
            } catch (...) {
            }
        }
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
        for (int w = 0; w < warmup; ++w) {
            GenerationOptions warm = go;
            (void)engine.generate_tokens(seed_ids.empty() ? engine.tokenize(prompt) : seed_ids, warm);
        }
        const std::vector<int> prompt_ids =
            seed_ids.empty() ? engine.tokenize(prompt) : seed_ids;
        std::vector<int> gen_ids = prompt_ids;
        if (gen_bos_id >= 0 && (gen_ids.empty() || gen_ids[0] != gen_bos_id)) {
            gen_ids.insert(gen_ids.begin(), gen_bos_id);
        }
        int total_prefill = 0, total_decode = 0, total_decode_generated = 0;
        double prefill_s = 0.0, decode_s = 0.0, prepare_s = 0.0;
        for (int bench_run = 0; bench_run < bench_runs; ++bench_run) {
        if (requests > 1) {
            std::vector<std::vector<int>> prompts(
                static_cast<std::size_t>(requests), prompt_ids);
            std::vector<GenerationOptions> opts(static_cast<std::size_t>(requests), go);
            const auto results = engine.generate_multi_tokens(prompts, opts);
            for (std::size_t r = 0; r < results.size(); ++r) {
                std::printf("--- request %zu ---\n%s\n", r,
                            engine.decode(results[r].output_token_ids, false).c_str());
                if (print_ids) {
                    std::printf("ids:");
                    for (int id : results[r].output_token_ids) std::printf(" %d", id);
                    std::printf("\n");
                }
                total_prefill += results[r].prefill_tokens;
                total_decode += results[r].decode_tokens;
                total_decode_generated += results[r].decode_generated_tokens;
                prefill_s += results[r].prefill_seconds;
                decode_s += results[r].decode_seconds;
                prepare_s += results[r].prepare_seconds;
            }
        } else {
            const GenerationResult result = engine.generate_tokens(gen_ids, go);
            std::printf("--- prompt ---\n%s\n--- output ---\n%s\n", prompt.c_str(),
                        engine.decode(result.output_token_ids, false).c_str());
            if (print_ids) {
                std::printf("ids:");
                for (int id : result.output_token_ids) std::printf(" %d", id);
                std::printf("\n");
            }
            total_prefill += result.prefill_tokens;
            total_decode += result.decode_tokens;
            total_decode_generated += result.decode_generated_tokens;
            prefill_s += result.prefill_seconds;
            decode_s += result.decode_seconds;
            prepare_s += result.prepare_seconds;
        }
        }
        char decode_report[64];
        if (total_decode_generated > 0 && decode_s > 0.0)
            std::snprintf(decode_report, sizeof(decode_report), "%.2f tok/s",
                          total_decode_generated / decode_s);
        else
            std::snprintf(decode_report, sizeof(decode_report), "n/a");
        std::printf("prefill %.1f tok/s  decode %s  (%d + %d tokens)\n",
                    prefill_s > 0 ? total_prefill / prefill_s : 0.0, decode_report,
                    total_prefill, total_decode);
        if (bench_runs > 1)
            std::printf("benchmark_runs=%d (rates are pooled over measured runs)\n", bench_runs);
        // Report tokenization time so users can see it's not the bottleneck
        // (decode is memory-bound on weight streaming, not tokenization-bound).
        if (prepare_s > 0.0)
            std::printf("tokenize %.2f ms  (vs prefill %.1f ms = %.1fx smaller)\n",
                        prepare_s * 1000.0, prefill_s * 1000.0,
                        prefill_s > 0 ? prefill_s / prepare_s : 0.0);
        if (print_final_stats) {
            // startup_report() reads live cache counters, so printing it after
            // generation exposes actual expert reads/fills and VRAM residency
            // instead of only the zeroed startup snapshot.
            std::printf("--- final runtime stats ---\n%s", engine.startup_report().c_str());
        }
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
