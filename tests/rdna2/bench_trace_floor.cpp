// In-process interleaved trace-off/on floor on the identical dense-2B workload.
#include "ninfer/rdna2/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer::rdna2;

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double mad(std::vector<double> v) {
    const double m = median(v);
    for (auto& x : v) x = std::abs(x - m);
    return median(v);
}

int main(int argc, char** argv) {
    try {
        const char* model = argc > 1 ? argv[1] : nullptr;
        if (!model) return 2;
        const std::string trace_path =
            argc > 2 ? argv[2] : "trace_floor_tmp.jsonl";
        const int prompt_n = 24, decode_n = 32, repeats = 5;
        const int chunk = 64, context = 256;
        EngineOptions base;
        base.model_path = model;
        base.max_context = context;
        base.prefill_chunk = chunk;
        EngineOptions traced = base;
        traced.trace.enabled = true;
        traced.trace.path = trace_path;
        traced.trace.format = TraceFormat::Jsonl;

        Rdna2Engine off(base);
        Rdna2Engine on(traced);
        const int vocab_seed[] = {9419, 11, 1814, 0, 353, 2688, 264, 220};
        std::vector<int> prompt(static_cast<std::size_t>(prompt_n));
        for (int i = 0; i < prompt_n; ++i)
            prompt[static_cast<std::size_t>(i)] = vocab_seed[i % 8];
        GenerationOptions go;
        go.max_new_tokens = decode_n;
        go.use_chat_template = false;
        go.stop_token_ids = {-1};

        auto run = [&](Rdna2Engine& e) {
            auto r = e.generate_tokens(prompt, go);
            const double pre = r.prefill_seconds * 1000.0;
            const double dec = r.decode_seconds * 1000.0 / (decode_n - 1);
            return std::pair<double, double>{pre, dec};
        };
        // Warm both engines and the GPU clocks.
        run(off);
        run(on);
        std::vector<double> pre_off, dec_off, pre_on, dec_on, tot_off, tot_on;
        std::vector<int> ids_off, ids_on;
        for (int r = 0; r < repeats; ++r) {
            const auto a = run(off);
            const auto b = run(on);
            pre_off.push_back(a.first);
            dec_off.push_back(a.second);
            pre_on.push_back(b.first);
            dec_on.push_back(b.second);
            tot_off.push_back(a.first + a.second * (decode_n - 1));
            tot_on.push_back(b.first + b.second * (decode_n - 1));
        }
        GenerationOptions small_go = go;
        small_go.max_new_tokens = 8;
        ids_off = off.generate_tokens({9419, 0, 1814}, small_go).output_token_ids;
        ids_on = on.generate_tokens({9419, 0, 1814}, small_go).output_token_ids;
        const bool parity = ids_off == ids_on;
        std::printf("module=rdna2_trace_floor prompt=%d decode=%d chunk=%d context=%d repeats=%d\n",
                    prompt_n, decode_n, chunk, context, repeats);
        std::printf("prefill_off_ms=%.4f prefill_on_ms=%.4f prefill_delta_ms=%.4f "
                    "prefill_overhead_pct=%.2f\n",
                    median(pre_off), median(pre_on), median(pre_on) - median(pre_off),
                    100.0 * (median(pre_on) - median(pre_off)) / median(pre_off));
        std::printf("decode_off_ms_per_tok=%.4f decode_on_ms_per_tok=%.4f "
                    "decode_delta_ms_per_tok=%.4f decode_overhead_pct=%.2f\n",
                    median(dec_off), median(dec_on), median(dec_on) - median(dec_off),
                    100.0 * (median(dec_on) - median(dec_off)) / median(dec_off));
        std::printf("prefill_off_mad_ms=%.4f prefill_on_mad_ms=%.4f "
                    "decode_off_mad_ms=%.4f decode_on_mad_ms=%.4f\n",
                    mad(pre_off), mad(pre_on), mad(dec_off), mad(dec_on));
        std::printf("off_decode_runs=");
        for (std::size_t i = 0; i < dec_off.size(); ++i)
            std::printf("%s%.4f", i ? "," : "", dec_off[i]);
        std::printf("\non_decode_runs=");
        for (std::size_t i = 0; i < dec_on.size(); ++i)
            std::printf("%s%.4f", i ? "," : "", dec_on[i]);
        std::printf("\noutput_id_parity=%s\n", parity ? "PASS" : "FAIL");
        on.write_trace();
        return parity ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
