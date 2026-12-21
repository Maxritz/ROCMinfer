// Full-model end-to-end multi-sequence generation benchmark and oracle: uses the public
// Rdna2Engine::generate_multi_tokens path (shared bounded paged KV pool + per-(sequence, layer)
// tables; Qwen4 also carries per-sequence GDN/PLE state) on Laguna or Qwen4, compares token IDs
// with a single-sequence engine run sequentially on the same prompts, and reports VRAM/KV pool
// counters and aggregate tokens/s.
#include "ninfer/rdna2/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer::rdna2;

namespace {
double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
std::string report_value(const std::string& report, const std::string& key) {
    const std::size_t p = report.find(key);
    if (p == std::string::npos) return "?";
    const std::size_t begin = p + key.size();
    std::size_t end = begin;
    while (end < report.size() && report[end] != ' ' && report[end] != '\n' && report[end] != '\r')
        ++end;
    return report.substr(begin, end - begin);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::fprintf(stderr,
                         "usage: %s <model> [sequences=3] [new_tokens=8] [max_context=1024] "
                         "[pool_pages=1024] [reps=1]\n",
                         argv[0]);
            return 2;
        }
        const std::string model = argv[1];
        const int seqs = argc > 2 ? std::atoi(argv[2]) : 3;
        const int new_tokens = argc > 3 ? std::atoi(argv[3]) : 8;
        const int max_context = argc > 4 ? std::atoi(argv[4]) : 1024;
        const int pool_pages = argc > 5 ? std::atoi(argv[5]) : 1024;
        const int reps = argc > 6 ? std::atoi(argv[6]) : 1;
        if (seqs <= 0 || new_tokens < 0 || max_context <= 0) return 2;

        const std::vector<std::string> prompt_pool = {
            "Write a short story about a cat.",
            "Explain why the sky is blue in one sentence.",
            "List three uses for a wooden crate.",
            "What is the capital of France?",
            "Describe how rain forms.",
            "Give a short recipe for soup.",
        };
        set_env("NINFER_RDNA2_KV_POOL_MIB", "");
        set_env("NINFER_RDNA2_KV_PAGED", "");
        set_env("NINFER_RDNA2_KV_ROT_MODE", "");
        set_env("NINFER_RDNA2_DOT4", "");
        set_env("NINFER_RDNA2_TRACE", "");
        if (pool_pages > 0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d", pool_pages);
            set_env("NINFER_RDNA2_KV_POOL_PAGES", buf);
        } else {
            set_env("NINFER_RDNA2_KV_POOL_PAGES", "");
        }

        int max_slots = seqs;
        if (const char* v = std::getenv("NINFER_RDNA2_MAX_SEQ_SLOTS")) {
            const int m = std::atoi(v);
            if (m > max_slots) max_slots = m;
        }
        EngineOptions opt;
        opt.model_path = model;
        opt.max_context = max_context;
        opt.prefill_chunk = 64;
        opt.max_sequences = max_slots;
        opt.mtp_draft_tokens = 0;
        opt.lookup_draft_tokens = 0;
        if (const char* lookup = std::getenv("NINFER_RDNA2_LOOKUP_DRAFTS"))
            opt.lookup_draft_tokens = std::atoi(lookup);
        if (const char* dflash = std::getenv("NINFER_RDNA2_DFLASH")) {
            if (*dflash) opt.dflash_model_path = dflash;
        }
        if (const char* dflash_tokens = std::getenv("NINFER_RDNA2_DFLASH_TOKENS"))
            opt.dflash_draft_tokens = std::atoi(dflash_tokens);
        if (const char* min_prob = std::getenv("NINFER_RDNA2_DFLASH_MIN_PROB"))
            opt.dflash_multi_min_prob = static_cast<float>(std::atof(min_prob));
        if (const char* rel_drop = std::getenv("NINFER_RDNA2_DFLASH_REL_DROP"))
            opt.dflash_multi_min_rel_prob = static_cast<float>(std::atof(rel_drop));
        if (std::getenv("NINFER_RDNA2_OFFLOAD_MULTI_STATE") != nullptr)
            opt.offload_multi_sequence_state = true;
        if (const char* cache = std::getenv("NINFER_RDNA2_CACHE_MIB"))
            opt.vram_weight_cache_mib = std::strtoull(cache, nullptr, 10);
        if (const char* prof = std::getenv("NINFER_RDNA2_PROFILE"))
            opt.expert_profile_path = prof;
        std::vector<std::vector<int>> prompts;
        std::vector<GenerationOptions> go(static_cast<std::size_t>(seqs));
        std::vector<GenerationResult> multi_last;
        double multi_seconds = 0.0;
        std::string multi_report;
        double multi_tokens = 0.0;
        {
            Rdna2Engine engine(opt);
            for (int s = 0; s < seqs; ++s) {
                const std::string rendered = engine.render_chat(
                    prompt_pool[static_cast<std::size_t>(s) % prompt_pool.size()]);
                prompts.push_back(engine.tokenize(rendered));
                go[static_cast<std::size_t>(s)].max_new_tokens = new_tokens;
            }
            for (int rep = 0; rep < reps; ++rep) {
                const double t0 = now_seconds();
                multi_last = engine.generate_multi_tokens(prompts, go);
                multi_seconds = now_seconds() - t0;
            }
            multi_report = engine.startup_report();
            for (const auto& r : multi_last) multi_tokens += double(r.output_token_ids.size());
            std::printf("multi-seq engine: model=%s sequences=%d max_slots=%d max_context=%d "
                        "new_tokens=%d pool_pages=%d\n",
                        model.c_str(), seqs, max_slots, max_context, new_tokens, pool_pages);
            std::printf("  multi: time=%.4f s tokens=%.0f tok/s=%.2f "
                        "pool_bytes=%s pool_evictions=%s pool_host_loads=%s "
                        "pool_h2d=%s pool_d2h=%s host_pages=%s host_pinned=%s kv_bytes=%s "
                        "cache_budget_mib=%s cache_slots=%s pinned_slots=%s "
                        "dflash_vram_mib=%s workspace_bytes=%s "
                        "spec_batches=%s spec_verified=%s spec_accepted=%s\n",
                        multi_seconds, multi_tokens,
                        multi_seconds > 0 ? multi_tokens / multi_seconds : 0.0,
                        report_value(multi_report, "multi_seq_pool_bytes=").c_str(),
                        report_value(multi_report, "multi_seq_evictions=").c_str(),
                        report_value(multi_report, "multi_seq_host_loads=").c_str(),
                        report_value(multi_report, "multi_seq_h2d_bytes=").c_str(),
                        report_value(multi_report, "multi_seq_d2h_bytes=").c_str(),
                        report_value(multi_report, "multi_seq_host_pages=").c_str(),
                        report_value(multi_report, "multi_seq_host_pinned_bytes=").c_str(),
                        report_value(multi_report, "kv_bytes=").c_str(),
                        report_value(multi_report, "cache_budget_mib=").c_str(),
                        report_value(multi_report, "cache_slots=").c_str(),
                        report_value(multi_report, "pinned_slots=").c_str(),
                        report_value(multi_report, "dflash_vram_mib=").c_str(),
                        report_value(multi_report, "workspace_bytes=").c_str(),
                        report_value(multi_report, "spec_batches=").c_str(),
                        report_value(multi_report, "spec_verified=").c_str(),
                        report_value(multi_report, "spec_accepted=").c_str());
            if (std::getenv("NINFER_RDNA2_OFFLOAD_MULTI_STATE") != nullptr)
                std::printf("  q4 offload: host_state=%s h2d=%s d2h=%s\n",
                            report_value(multi_report, "q4_host_state_bytes=").c_str(),
                            report_value(multi_report, "q4_state_h2d_bytes=").c_str(),
                            report_value(multi_report, "q4_state_d2h_bytes=").c_str());
            for (int s = 0; s < seqs; ++s) {
                const auto& r = multi_last[static_cast<std::size_t>(s)];
                std::printf("  seq%d: prompt=%d out=%d prefill=%.4fs service_decode=%.4fs "
                            "text=%.60s\n",
                            s, r.prefill_tokens, r.decode_tokens, r.prefill_seconds,
                            r.decode_seconds, r.text.c_str());
            }
        }

        if (seqs > 1 && reps > 0) {
            // Sequential single-sequence reference engine with contiguous flat BF16 KV caches
            // (clear the pool env so the original single-sequence path is used).
            set_env("NINFER_RDNA2_KV_POOL_PAGES", "");
            EngineOptions ref_opt = opt;
            ref_opt.max_sequences = 1;
            ref_opt.dflash_model_path.clear();
            ref_opt.lookup_draft_tokens = 0;
            ref_opt.mtp_draft_tokens = 0;
            Rdna2Engine ref_engine(ref_opt);
            std::vector<GenerationResult> ref_last;
            double ref_seconds = 0.0;
            for (int rep = 0; rep < reps; ++rep) {
                ref_last.clear();
                const double t0 = now_seconds();
                for (int s = 0; s < seqs; ++s)
                    ref_last.push_back(ref_engine.generate_tokens(
                        prompts[static_cast<std::size_t>(s)],
                        go[static_cast<std::size_t>(s)]));
                ref_seconds = now_seconds() - t0;
            }
            const std::string ref_report = ref_engine.startup_report();
            bool match = true;
            for (int s = 0; s < seqs; ++s) {
                if (multi_last[static_cast<std::size_t>(s)].output_token_ids !=
                    ref_last[static_cast<std::size_t>(s)].output_token_ids) {
                    match = false;
                    std::fprintf(stderr, "seq%d output mismatch multi vs single\n", s);
                }
            }
            std::printf("  single-seq sequential: time=%.4f s tokens=%.0f tok/s=%.2f kv_bytes=%s "
                        "tokens_match=%d\n",
                        ref_seconds, multi_tokens,
                        ref_seconds > 0 ? multi_tokens / ref_seconds : 0.0,
                        report_value(ref_report, "kv_bytes=").c_str(), int(match));
            if (!match) return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
