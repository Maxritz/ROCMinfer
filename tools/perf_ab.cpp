// ROCmInfer End-to-End A/B Comparison Harness
// =============================================================================
// Measures the real tok/s impact of any optimization knob (env var) by running
// the full engine with env=0 (baseline) vs env=1 (optimized), back-to-back with
// a shared warm weight cache.
//
// This complements rocminfer_perf_chase (kernel-level roofline/sweep) by testing
// optimizations that only take effect at the runtime dispatch level — attention
// modes, KV strategies, MoE policies, expert prefetch, etc. — where the kernel
// wrappers themselves don't read the env var.
//
// Usage:
//   rocminfer_perf_ab <model.gguf> --env <VAR> [--env2 <VAR2>] \
//                      [--prompt IDS] [--text TEXT] [--tokens N] [--context M] \
//                      [--chunk C] [--runs R] [--warmup W] [--json]
//
// The harness runs the same prompt through the engine twice per run:
//   1. Baseline: all listed env vars set to "0"
//   2. Optimized: all listed env vars set to "1"
// It repeats for --runs iterations and reports median tok/s for each + delta.
//
// Examples:
//   rocminfer_perf_ab model.gguf --env ATTN_DOT2 --text "Hello world" --tokens 128
//   rocminfer_perf_ab model.gguf --env A8_DECODE --env2 A8_X2 --tokens 64 --json
//   rocminfer_perf_ab model.gguf --env SPARSE_ATTN --prompt 1,2,3,4 --tokens 256
//
#include "engine/engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace rocminfer;

namespace {

#ifdef _WIN32
void set_env_var(const char* name, const char* value) { _putenv_s(name, value); }
void unset_env_var(const char* name) { _putenv_s(name, ""); }
#else
void set_env_var(const char* name, const char* value) { setenv(name, value, 1); }
void unset_env_var(const char* name) { unsetenv(name); }
#endif

struct AbResult {
    std::string env_var;
    double baseline_prefill_tps = 0;
    double baseline_decode_tps = 0;
    double optimized_prefill_tps = 0;
    double optimized_decode_tps = 0;
    double prefill_speedup = 0;
    double decode_speedup = 0;
};

void print_result(const AbResult& r, bool json) {
    if (json) {
        std::printf("{\"env\":\"%s\",\"base_prefill_tps\":%.1f,\"base_decode_tps\":%.2f,"
                    "\"opt_prefill_tps\":%.1f,\"opt_decode_tps\":%.2f,"
                    "\"prefill_speedup\":%.3f,\"decode_speedup\":%.3f}\n",
                    r.env_var.c_str(), r.baseline_prefill_tps, r.baseline_decode_tps,
                    r.optimized_prefill_tps, r.optimized_decode_tps,
                    r.prefill_speedup, r.decode_speedup);
    } else {
        std::printf("=== A/B: %s ===\n", r.env_var.c_str());
        std::printf("  prefill: base=%.1f  opt=%.1f  tok/s  speedup=%.3fx\n",
                    r.baseline_prefill_tps, r.optimized_prefill_tps, r.prefill_speedup);
        std::printf("  decode:  base=%.2f  opt=%.2f  tok/s  speedup=%.3fx\n",
                    r.baseline_decode_tps, r.optimized_decode_tps, r.decode_speedup);
        if (r.decode_speedup > 1.01)
            std::printf("  >> optimization HELPS decode (+%.1f%%)\n",
                        (r.decode_speedup - 1) * 100);
        else if (r.decode_speedup < 0.99)
            std::printf("  >> optimization HURTS decode (%.1f%%)\n",
                        (1 - r.decode_speedup) * 100);
        else
            std::printf("  >> no significant decode change\n");
    }
}

// Run one generation and extract prefill/decode tok/s.
struct PhaseSpeed {
    double prefill_tps = 0;
    double decode_tps = 0;
};

PhaseSpeed run_once(Rdna2Engine& engine, const std::vector<int>& ids, int tokens) {
    GenerationOptions go;
    go.max_new_tokens = tokens;
    go.skip_text_decode = true; // skip text decode for pure benchmarking
    GenerationResult result = engine.generate_tokens(ids, go);
    PhaseSpeed s;
    if (result.prefill_seconds > 0)
        s.prefill_tps = result.prefill_tokens / result.prefill_seconds;
    if (result.decode_seconds > 0 && result.decode_generated_tokens > 0)
        s.decode_tps = result.decode_generated_tokens / result.decode_seconds;
    return s;
}

double median(std::vector<double>& v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::vector<std::string> env_vars;
    std::string prompt_text = "The quick brown fox jumps over the lazy dog.";
    std::string seed_ids_str;
    int tokens = 128;
    int context = 4096;
    int chunk = 0;
    int runs = 3;
    int warmup = 1;
    bool json = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (a == "--env" || a == "--env1") env_vars.push_back(next());
        else if (a == "--env2") env_vars.push_back(next());
        else if (a == "--env3") env_vars.push_back(next());
        else if (a == "--text") prompt_text = next();
        else if (a == "--prompt") seed_ids_str = next();
        else if (a == "--tokens") tokens = std::atoi(next().c_str());
        else if (a == "--context") context = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--runs") runs = std::atoi(next().c_str());
        else if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--json") json = true;
        else if (a == "--help" || a == "-h") {
            std::fprintf(stderr,
                "usage: rocminfer_perf_ab <model.gguf> --env <VAR> [--env2 <VAR2>] "
                "[--text TEXT] [--prompt IDS] [--tokens N] [--context M] "
                "[--chunk C] [--runs R] [--warmup W] [--json]\n");
            return 0;
        } else if (a[0] != '-' && model_path.empty()) {
            model_path = a;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "error: model path required\n");
        return 2;
    }
    if (env_vars.empty()) {
        std::fprintf(stderr, "error: at least one --env required\n");
        return 2;
    }

    // Build full env var names (prefix ROCMINFER_RDNA2_ if not already prefixed).
    std::vector<std::string> full_envs;
    for (const auto& e : env_vars) {
        full_envs.push_back(e.find("ROCMINFER_") == 0
            ? e : std::string("ROCMINFER_RDNA2_") + e);
    }
    std::string env_label;
    for (std::size_t i = 0; i < full_envs.size(); ++i) {
        if (i > 0) env_label += "+";
        env_label += full_envs[i];
    }

    // Parse seed IDs if provided, else tokenize the prompt text.
    std::vector<int> ids;
    if (!seed_ids_str.empty()) {
        std::string s = seed_ids_str;
        for (char& c : s) if (c == ',') c = ' ';
        std::istringstream iss(s);
        int id;
        while (iss >> id) ids.push_back(id);
    }

    try {
        // Construct the engine once with baseline env. The engine is reused
        // across A and B runs — only the env vars change between runs.
        // This means env vars consumed at engine construction time (like VRAM
        // cache sizing) won't see the toggle; only per-dispatch env vars will.
        // For construction-time knobs, run the tool twice with different env.
        EngineOptions opts;
        opts.model_path = model_path;
        opts.max_context = context;
        if (chunk > 0) opts.prefill_chunk = chunk;
        opts.trace.enabled = false;

        Rdna2Engine engine(opts);
        std::fprintf(stderr, "GPU: %s (%s), %zu MiB VRAM\n",
                     engine.facts().name.c_str(),
                     engine.facts().gfx.c_str(),
                     engine.facts().vram_total >> 20);

        if (ids.empty())
            ids = engine.tokenize(prompt_text);

        std::fprintf(stderr, "Prompt: %zu tokens, generating %d + warmup %d\n",
                     ids.size(), tokens, warmup);

        // --- Baseline: all env vars = "0" ---
        for (const auto& e : full_envs) set_env_var(e.c_str(), "0");
        std::vector<double> base_prefill, base_decode;
        for (int w = 0; w < warmup; ++w) {
            engine.reset_state();
            (void)run_once(engine, ids, tokens);
        }
        for (int r = 0; r < runs; ++r) {
            engine.reset_state();
            PhaseSpeed s = run_once(engine, ids, tokens);
            base_prefill.push_back(s.prefill_tps);
            base_decode.push_back(s.decode_tps);
        }

        // --- Optimized: all env vars = "1" ---
        for (const auto& e : full_envs) set_env_var(e.c_str(), "1");
        std::vector<double> opt_prefill, opt_decode;
        for (int w = 0; w < warmup; ++w) {
            engine.reset_state();
            (void)run_once(engine, ids, tokens);
        }
        for (int r = 0; r < runs; ++r) {
            engine.reset_state();
            PhaseSpeed s = run_once(engine, ids, tokens);
            opt_prefill.push_back(s.prefill_tps);
            opt_decode.push_back(s.decode_tps);
        }

        // Restore env.
        for (const auto& e : full_envs) unset_env_var(e.c_str());

        AbResult result;
        result.env_var = env_label;
        result.baseline_prefill_tps = median(base_prefill);
        result.baseline_decode_tps = median(base_decode);
        result.optimized_prefill_tps = median(opt_prefill);
        result.optimized_decode_tps = median(opt_decode);
        result.prefill_speedup = result.optimized_prefill_tps /
            (result.baseline_prefill_tps > 0 ? result.baseline_prefill_tps : 1);
        result.decode_speedup = result.optimized_decode_tps /
            (result.baseline_decode_tps > 0 ? result.baseline_decode_tps : 1);

        print_result(result, json);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
