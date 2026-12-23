// Repeatable end-to-end dense 2B prefill/decode benchmark (no trace by default).
#include "ninfer/rdna2/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer::rdna2;

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
    try {
        const char* model_path = argc > 1 ? argv[1] : nullptr;
        if (!model_path) {
            std::cerr << "usage: ninfer_rdna2_bench_e2e <model.gguf> [--prompt N] [--decode N] "
                         "[--chunk C] [--context M] [--repeats R] [--warmup W] [--trace FILE]\n";
            return 2;
        }
        int prompt_n = 24;
        int decode_n = 32;
        int repeats = 5;
        int warmup = 1;
        int requests_n = 1;
        std::vector<int> seed_ids;
        EngineOptions opt;
        opt.model_path = model_path;
        opt.max_context = 4096;
        opt.prefill_chunk = 1024;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto next_int = [&]() { return std::atoi(argv[++i]); };
            if (a == "--prompt" && i + 1 < argc) prompt_n = next_int();
            else if (a == "--decode" && i + 1 < argc) decode_n = next_int();
            else if (a == "--chunk" && i + 1 < argc) opt.prefill_chunk = next_int();
            else if (a == "--context" && i + 1 < argc) opt.max_context = next_int();
            else if (a == "--repeats" && i + 1 < argc) repeats = next_int();
            else if (a == "--warmup" && i + 1 < argc) warmup = next_int();
            else if (a == "--lanes" && i + 1 < argc) opt.lanes_per_row = next_int();
            else if (a == "--vram-mib" && i + 1 < argc) opt.vram_weight_cache_mib = std::uint64_t(next_int());
            else if (a == "--host-mib" && i + 1 < argc) opt.host_expert_cache_mib = std::uint64_t(next_int());
            else if (a == "--seed" && i + 1 < argc) {
                std::string list = argv[++i];
                seed_ids.clear();
                std::size_t pos = 0;
                while (pos < list.size()) {
                    const std::size_t comma = list.find(',', pos);
                    seed_ids.push_back(std::atoi(list.substr(pos, comma - pos).c_str()));
                    pos = comma == std::string::npos ? list.size() : comma + 1;
                }
            }
            else if (a == "--requests" && i + 1 < argc) {
                requests_n = next_int();
                opt.max_sequences = requests_n;
            }
            else if (a == "--a8") opt.linear_policy = LinearPolicy::AllowA8;
            else if (a == "--requant" && i + 1 < argc) opt.requant_bits = next_int();
            else if (a == "--lookup" && i + 1 < argc) opt.lookup_draft_tokens = next_int();
            else if (a == "--spec" && i + 1 < argc) opt.mtp_draft_tokens = next_int();
            else if (a == "--mtp" && i + 1 < argc) opt.mtp_model_path = argv[++i];
            else if (a == "--dflash" && i + 1 < argc) opt.dflash_model_path = argv[++i];
            else if (a == "--trace" && i + 1 < argc) {
                opt.trace.enabled = true;
                opt.trace.path = argv[++i];
                opt.trace.format = TraceFormat::Jsonl;
            }
        }
        if (prompt_n <= 0 || prompt_n > opt.max_context - decode_n - 1 || repeats <= 0)
            throw std::invalid_argument("invalid benchmark geometry");
        const std::vector<int> vocab_seed = seed_ids.empty()
                                                ? std::vector<int>{9419, 11, 1814, 0, 353, 2688, 264, 220}
                                                : seed_ids;
        std::vector<int> prompt(static_cast<std::size_t>(prompt_n));
        for (int i = 0; i < prompt_n; ++i)
            prompt[static_cast<std::size_t>(i)] = vocab_seed[i % vocab_seed.size()];
        GenerationOptions go;
        go.max_new_tokens = decode_n;
        go.use_chat_template = false;
        go.stop_token_ids = {-1};
        go.skip_text_decode = true;

        const auto t_construct0 = std::chrono::steady_clock::now();
        Rdna2Engine engine(opt);
        const auto t_construct1 = std::chrono::steady_clock::now();
        const double construct_s = std::chrono::duration<double>(t_construct1 - t_construct0).count();

        std::vector<double> pre, dec, tot;
        GenerationResult last;
        std::vector<GenerationResult> last_multi;
        for (int r = -warmup; r < repeats; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            if (requests_n > 1) {
                std::vector<std::vector<int>> prompts(static_cast<std::size_t>(requests_n), prompt);
                std::vector<GenerationOptions> gos(static_cast<std::size_t>(requests_n), go);
                auto res = engine.generate_multi_tokens(prompts, gos);
                const auto t1 = std::chrono::steady_clock::now();
                if (r < 0) continue;
                double p = 0.0, dr = 0.0;
                for (const auto& x : res) {
                    p = std::max(p, x.prefill_seconds);
                    dr = std::max(dr, x.decode_seconds);
                }
                pre.push_back(p);
                dec.push_back(dr);
                tot.push_back(std::chrono::duration<double>(t1 - t0).count());
                last_multi = std::move(res);
            } else {
                auto res = engine.generate_tokens(prompt, go);
                const auto t1 = std::chrono::steady_clock::now();
                if (r < 0) continue;
                pre.push_back(res.prefill_seconds);
                dec.push_back(res.decode_seconds);
                tot.push_back(std::chrono::duration<double>(t1 - t0).count());
                last = std::move(res);
            }
        }
        const double pre_med = median(pre), dec_med = median(dec), tot_med = median(tot);
        std::cout << std::fixed << std::setprecision(6)
                  << "module=rdna2_e2e model=" << model_path << " prompt_tokens=" << prompt_n
                  << " decode_tokens=" << decode_n << " chunk=" << opt.prefill_chunk
                  << " max_context=" << opt.max_context
                  << " policy=" << (opt.linear_policy == LinearPolicy::A16Only ? "a16" : "a8")
                  << " construct_s=" << construct_s << " warmup=" << warmup
                  << " repeats=" << repeats << " requests=" << requests_n << "\n";
        std::cout << std::fixed << std::setprecision(9)
                  << "prefill_median_s=" << pre_med << " prefill_tps=" << (prompt_n / pre_med)
                  << " decode_median_s=" << dec_med
                  << " decode_tps=" << ((decode_n - 1) / dec_med)
                  << " decode_ms_per_tok=" << (dec_med * 1000.0 / (decode_n - 1))
                  << " total_median_s=" << tot_med << "\n";
        std::cout << "prefill_runs_s=";
        for (std::size_t i = 0; i < pre.size(); ++i) std::cout << (i ? "," : "") << pre[i];
        std::cout << "\ndecode_runs_s=";
        for (std::size_t i = 0; i < dec.size(); ++i) std::cout << (i ? "," : "") << dec[i];
        std::cout << "\n";
        if (requests_n > 1) {
            std::cout << std::fixed << std::setprecision(9)
                      << "requests_agg=" << requests_n
                      << " prefill_tps_agg=" << (requests_n * prompt_n / pre_med)
                      << " decode_tps_agg=" << (requests_n * (decode_n - 1) / dec_med)
                      << " decode_tps_per_req=" << ((decode_n - 1) / dec_med) << "\n";
            for (std::size_t q = 0; q < last_multi.size(); ++q) {
                std::cout << "generated_ids_req" << q << "=";
                for (std::size_t i = 0; i < last_multi[q].output_token_ids.size(); ++i)
                    std::cout << (i ? "," : "") << last_multi[q].output_token_ids[i];
                std::cout << "\n";
            }
        } else {
            std::cout << "generated_ids=";
            for (std::size_t i = 0; i < last.output_token_ids.size(); ++i)
                std::cout << (i ? "," : "") << last.output_token_ids[i];
            std::cout << "\n";
        }
        if (std::getenv("NINFER_BENCH_REPORT"))
            std::cout << engine.startup_report() << "\n";
        engine.write_trace();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
