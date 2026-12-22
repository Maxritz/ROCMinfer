#include "ninfer/rdna2/engine.h"
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        const char* model = argc > 1 ? argv[1] : std::getenv("NINFER_RDNA2_MODEL");
        if (!model) {
            std::cerr << "usage: ninfer_rdna2_test_smoke <model.gguf> [prompt] [gen_tokens]\n";
            return 2;
        }
        ninfer::rdna2::EngineOptions opt;
        opt.model_path = model;
        opt.max_context = 1024;
        opt.prefill_chunk = 64;
        if (const char* cache = std::getenv("NINFER_RDNA2_CACHE_MIB"))
            opt.vram_weight_cache_mib = std::strtoull(cache, nullptr, 10);
        if (const char* host = std::getenv("NINFER_RDNA2_HOST_CACHE_MIB"))
            opt.host_expert_cache_mib = std::strtoull(host, nullptr, 10);
        if (const char* plan = std::getenv("NINFER_RDNA2_QUERY_PLAN_S"))
            opt.query_plan_seconds = std::atof(plan);
        if (const char* ctx = std::getenv("NINFER_RDNA2_MAX_CONTEXT"))
            opt.max_context = std::atoi(ctx);
        if (const char* chunk = std::getenv("NINFER_RDNA2_CHUNK"))
            opt.prefill_chunk = std::atoi(chunk);
        if (const char* prof = std::getenv("NINFER_RDNA2_PROFILE"))
            opt.expert_profile_path = prof;
        if (const char* purpose = std::getenv("NINFER_RDNA2_PURPOSE"))
            opt.expert_profile_purpose = purpose;
        if (const char* drafts = std::getenv("NINFER_RDNA2_LOOKUP_DRAFTS"))
            opt.lookup_draft_tokens = std::atoi(drafts);
        if (const char* mtp = std::getenv("NINFER_RDNA2_MTP_TOKENS"))
            opt.mtp_draft_tokens = std::atoi(mtp);
        if (const char* mtp_file = std::getenv("NINFER_RDNA2_MTP_FILE"))
            opt.mtp_model_path = mtp_file;
        if (const char* dflash = std::getenv("NINFER_RDNA2_DFLASH"))
            opt.dflash_model_path = dflash;
        if (const char* dflash_tokens = std::getenv("NINFER_RDNA2_DFLASH_TOKENS"))
            opt.dflash_draft_tokens = std::atoi(dflash_tokens);
        if (const char* trace = std::getenv("NINFER_RDNA2_TRACE")) {
            opt.trace.enabled = true;
            opt.trace.path = trace;
            opt.trace.format = ninfer::rdna2::TraceFormat::Jsonl;
        }
        ninfer::rdna2::Rdna2Engine engine(opt);
        std::cout << engine.startup_report();
        const std::string text = "Hello, world!";
        auto ids = engine.tokenize(text);
        std::cout << "encode(" << text << ") ->";
        for (int id : ids) std::cout << ' ' << id;
        std::cout << "\ndecode -> [" << engine.decode(ids) << "]\n";
        std::cout << "public_tokens=" << engine.public_token_count()
                  << " eos=" << engine.eos_token_id() << "\n";
        const std::string rendered = engine.render_chat("What is 2+2?");
        std::cout << "rendered_chat=[" << rendered << "]\n";
        if (argc > 2) {
            std::string prompt_text = argv[2];
            if (const char* pf = std::getenv("NINFER_RDNA2_PROMPT_FILE")) {
                std::ifstream in(pf, std::ios::binary);
                if (!in) throw std::runtime_error(std::string("cannot read prompt file ") + pf);
                prompt_text.assign(std::istreambuf_iterator<char>(in),
                                   std::istreambuf_iterator<char>());
            }
            if (std::getenv("NINFER_RDNA2_SCORE_ONLY")) {
                std::vector<int> sids = engine.tokenize(prompt_text);
                const auto logp = engine.score_tokens(sids, 1);
                double sum = 0.0;
                for (float v : logp) sum += v;
                const int n = static_cast<int>(logp.size());
                std::cout << "score tokens=" << sids.size() << " scored=" << n
                          << " mean_nll=" << (n > 0 ? -sum / n : 0.0)
                          << " sum_nll=" << -sum << "\n";
                return 0;
            }
            int runs = 1;
            if (const char* r = std::getenv("NINFER_RDNA2_RUNS")) runs = std::max(1, std::atoi(r));
            for (int run = 1; run <= runs; ++run) {
                ninfer::rdna2::GenerationOptions go;
                go.max_new_tokens = argc > 3 ? std::atoi(argv[3]) : 4;
                go.use_chat_template = true;
                auto r = engine.generate_text(prompt_text, go);
                const double prefill_tok_s =
                    r.prefill_seconds > 0.0
                        ? double(r.prompt_token_ids.size()) / r.prefill_seconds
                        : 0.0;
                const double decode_tok_s =
                    r.decode_seconds > 0.0
                        ? double(r.output_token_ids.size()) / r.decode_seconds
                        : 0.0;
                std::cout << "run=" << run
                          << " prompt_tokens=" << r.prompt_token_ids.size()
                          << " prefill_s=" << r.prefill_seconds
                          << " prefill_tok_s=" << prefill_tok_s
                          << " decode_s=" << r.decode_seconds
                          << " decode_tok_s=" << decode_tok_s
                          << " output_tokens=" << r.output_token_ids.size()
                          << " hit_stop=" << r.hit_stop << "\n";
                std::cout << "output_ids:";
                for (int id : r.output_token_ids) std::cout << ' ' << id;
                std::cout << "\ntext=[" << r.text << "]\n";
                if (run == runs || runs == 1) {
                    std::cout << "post=" << engine.startup_report() << "\n";
                    engine.write_trace();
                }
            }
        }
        if (std::getenv("NINFER_RDNA2_PREFIX_TEST")) {
            // Partial-prefix regression: a cold run of `b`, then a run of `a` that seeds the
            // cache, then `b` again; the warm run must resume from the shared prefix, match
            // the cold ids and beat the cold prefill.
            const std::string a = "The quick brown fox jumps";
            // Pick a suffix whose tokenization keeps every seed token as a prefix.
            const char* suffixes[] = {" over the lazy dog", " and then", ".", "!", " 12345"};
            std::string b;
            std::vector<int> ids_a, ids_b;
            int lcp = 0;
            bool hit_expected = false;
            for (const char* suffix : suffixes) {
                b = a + suffix;
                ids_a = engine.tokenize(a);
                ids_b = engine.tokenize(b);
                lcp = 0;
                while (lcp < static_cast<int>(ids_a.size()) &&
                       lcp < static_cast<int>(ids_b.size()) &&
                       ids_a[static_cast<std::size_t>(lcp)] ==
                           ids_b[static_cast<std::size_t>(lcp)])
                    ++lcp;
                if (lcp == static_cast<int>(ids_a.size())) {
                    hit_expected = true;
                    break;
                }
            }
            ninfer::rdna2::GenerationOptions go;
            go.max_new_tokens = 4;
            go.use_chat_template = false;
            auto set_cache = [](const char* value) {
#ifdef _WIN32
                _putenv_s("NINFER_RDNA2_PREFIX_CACHE", value);
#else
                if (value[0] != '\0')
                    setenv("NINFER_RDNA2_PREFIX_CACHE", value, 1);
                else
                    unsetenv("NINFER_RDNA2_PREFIX_CACHE");
#endif
            };
            set_cache("");
            auto cold = engine.generate_text(b, go);
            set_cache("1");
            auto seed = engine.generate_text(a, go);
            (void)seed;
            auto warm = engine.generate_text(b, go);
            set_cache("");
            const bool ids_match = cold.output_token_ids == warm.output_token_ids;
            std::cout << "prefix_test lcp=" << lcp << " seed=" << ids_a.size()
                      << " hit_expected=" << (hit_expected ? 1 : 0)
                      << " cold_prefill_s=" << cold.prefill_seconds
                      << " warm_prefill_s=" << warm.prefill_seconds
                      << " ids_match=" << (ids_match ? 1 : 0) << "\n";
            std::cout << "prefix_test cold_ids:";
            for (int id : cold.output_token_ids) std::cout << ' ' << id;
            std::cout << "\nprefix_test warm_ids:";
            for (int id : warm.output_token_ids) std::cout << ' ' << id;
            std::cout << "\n";
            if (!ids_match) return 1;
            if (hit_expected && warm.prefill_seconds >= cold.prefill_seconds) return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
