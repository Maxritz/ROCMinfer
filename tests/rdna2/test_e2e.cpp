#include "ninfer/rdna2/engine.h"
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        const char* model = argc > 1 ? argv[1] : std::getenv("NINFER_RDNA2_MODEL");
        if (!model) return 2;
        const std::string mode = argc > 2 ? argv[2] : "scores";
        ninfer::rdna2::EngineOptions opt;
        opt.model_path = model;
        opt.max_context = 256;
        opt.prefill_chunk = 64;
        int max_new = 8;
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--chunk" && i + 1 < argc) opt.prefill_chunk = std::atoi(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) max_new = std::atoi(argv[++i]);
            else if (a == "--context" && i + 1 < argc) opt.max_context = std::atoi(argv[++i]);
            else if (a == "--cache-mib" && i + 1 < argc)
                opt.vram_weight_cache_mib = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--trace" && i + 1 < argc) {
                opt.trace.enabled = true;
                opt.trace.path = argv[++i];
                opt.trace.format = ninfer::rdna2::TraceFormat::Jsonl;
            } else if (a == "--lanes" && i + 1 < argc) opt.lanes_per_row = std::atoi(argv[++i]);
            else if (a == "--a8") opt.linear_policy = ninfer::rdna2::LinearPolicy::AllowA8;
        }
        ninfer::rdna2::Rdna2Engine engine(opt);
        if (mode == "scores") {
            std::vector<int> ids = {9419, 0, 1814};
            auto scores = engine.score_tokens(ids, 1);
            std::cout << std::setprecision(9);
            std::cout << "scores";
            for (float s : scores) std::cout << ' ' << s;
            std::cout << "\n";
            auto gen = engine.generate_tokens(ids, {1, false, false, {}, {}});
            std::cout << "next_after_three=";
            if (!gen.output_token_ids.empty()) std::cout << gen.output_token_ids[0];
            std::cout << "\n";
        } else if (mode == "gen") {
            ninfer::rdna2::GenerationOptions go;
            go.max_new_tokens = max_new;
            go.use_chat_template = false;
            std::vector<int> ids = {9419, 0};
            const auto r = engine.generate_tokens(ids, go);
            std::cout << std::setprecision(9)
                      << "prefill_s=" << r.prefill_seconds << " decode_s=" << r.decode_seconds
                      << " prefill_tokens=" << r.prefill_tokens
                      << " decode_tokens=" << r.decode_tokens << " hit_stop=" << r.hit_stop
                      << " text=[" << r.text << "]\n";
            std::cout << "ids";
            for (int id : r.output_token_ids) std::cout << ' ' << id;
            std::cout << "\n";
        }
        engine.write_trace();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
