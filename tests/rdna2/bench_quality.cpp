// FP32-vs-A8 quality closure harness. `dump` runs a model over raw text lines from a prompt
// file and writes every causal logits row plus the target token id to a binary file. `compare`
// reads two dumps and reports logit error, top-1 agreement, KL divergence and NLL/perplexity.
#include "ninfer/rdna2/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::int32_t kQualityMagic = 0x514C4F47; // "GOLQ"

struct Dump {
    std::int32_t rows = 0;
    std::int32_t vocab = 0;
    std::vector<std::int32_t> targets;
    std::vector<float> logits;
};

void write_dump(const std::string& path, const Dump& d) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(&kQualityMagic), sizeof(kQualityMagic));
    f.write(reinterpret_cast<const char*>(&d.rows), sizeof(d.rows));
    f.write(reinterpret_cast<const char*>(&d.vocab), sizeof(d.vocab));
    for (std::int32_t r = 0; r < d.rows; ++r) {
        f.write(reinterpret_cast<const char*>(&d.targets[static_cast<std::size_t>(r)]),
                sizeof(std::int32_t));
        f.write(reinterpret_cast<const char*>(
                    d.logits.data() + static_cast<std::size_t>(r) * d.vocab),
                static_cast<std::streamsize>(d.vocab) * std::streamsize(sizeof(float)));
    }
    if (!f) throw std::runtime_error("failed writing " + path);
}

Dump read_dump(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    Dump d;
    std::int32_t magic = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    f.read(reinterpret_cast<char*>(&d.rows), sizeof(d.rows));
    f.read(reinterpret_cast<char*>(&d.vocab), sizeof(d.vocab));
    if (!f || magic != kQualityMagic || d.rows <= 0 || d.vocab <= 0)
        throw std::runtime_error("bad quality dump: " + path);
    d.targets.resize(static_cast<std::size_t>(d.rows));
    d.logits.resize(static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.vocab));
    for (std::int32_t r = 0; r < d.rows; ++r) {
        f.read(reinterpret_cast<char*>(&d.targets[static_cast<std::size_t>(r)]),
               sizeof(std::int32_t));
        f.read(reinterpret_cast<char*>(d.logits.data() +
                                       static_cast<std::size_t>(r) * d.vocab),
               static_cast<std::streamsize>(d.vocab) * std::streamsize(sizeof(float)));
    }
    if (!f) throw std::runtime_error("truncated quality dump: " + path);
    return d;
}

int cmd_dump(int argc, char** argv) {
    // dump <model> <prompt_file> <out.bin> [max_rows_per_prompt]
    if (argc < 5) throw std::invalid_argument("usage: dump <model> <prompt_file> <out.bin> [max_pos]");
    const char* model = argv[2];
    const char* prompt_file = argv[3];
    const char* out_path = argv[4];
    const int max_pos = argc > 5 ? std::atoi(argv[5]) : 0;
    ninfer::rdna2::EngineOptions opt;
    opt.model_path = model;
    opt.max_context = 512;
    opt.prefill_chunk = 64;
    if (const char* cache = std::getenv("NINFER_RDNA2_CACHE_MIB"))
        opt.vram_weight_cache_mib = std::strtoull(cache, nullptr, 10);
    if (const char* host = std::getenv("NINFER_RDNA2_HOST_CACHE_MIB"))
        opt.host_expert_cache_mib = std::strtoull(host, nullptr, 10);
    if (const char* prof = std::getenv("NINFER_RDNA2_PROFILE"))
        opt.expert_profile_path = prof;
    if (const char* lp = std::getenv("NINFER_RDNA2_LINEAR_POLICY")) {
        if (std::string(lp) == "a8")
            opt.linear_policy = ninfer::rdna2::LinearPolicy::AllowA8;
    }
    if (const char* ctx = std::getenv("NINFER_RDNA2_MAX_CONTEXT"))
        opt.max_context = std::atoi(ctx);
    ninfer::rdna2::Rdna2Engine engine(opt);
    const std::size_t valid = engine.public_token_count();
    std::ifstream pf(prompt_file);
    if (!pf) throw std::runtime_error(std::string("cannot read prompt file ") + prompt_file);
    Dump d;
    d.vocab = static_cast<std::int32_t>(valid);
    std::string line;
    while (std::getline(pf, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        const bool chat_mode = std::getenv("NINFER_RDNA2_QUALITY_CHAT") != nullptr;
        std::vector<int> ids =
            chat_mode ? engine.tokenize(engine.render_chat(line)) : engine.tokenize(line);
        if (ids.size() < 2) continue;
        for (int id : ids)
            if (id < 0 || id >= static_cast<int>(valid))
                throw std::runtime_error("token id outside public domain");
        if (static_cast<int>(ids.size()) > opt.max_context)
            ids.resize(static_cast<std::size_t>(opt.max_context));
        // Restrict the scored positions per prompt to bound dump size. first_target = 1
        // predicts tokens[1..]: rows correspond to targets tokens[1], tokens[2], ...
        int n = static_cast<int>(ids.size());
        int first = std::max(1, n - (max_pos > 0 ? max_pos : n) );
        // score_logits(ids, first) runs the prefix one token at a time.
        std::vector<float> logits = engine.score_logits(ids, first);
        const int rows = n - first;
        d.targets.reserve(d.targets.size() + static_cast<std::size_t>(rows));
        d.logits.insert(d.logits.end(), logits.begin(), logits.end());
        for (int r = 0; r < rows; ++r)
            d.targets.push_back(ids[static_cast<std::size_t>(first + r)]);
        std::printf("prompt_tokens=%d scored_rows=%d\n", n, rows);
    }
    d.rows = static_cast<std::int32_t>(d.targets.size());
    if (d.rows <= 0) throw std::runtime_error("no scored rows");
    write_dump(out_path, d);
    std::printf("wrote %s rows=%d vocab=%d\n", out_path, int(d.rows), int(d.vocab));
    return 0;
}

void summarize(const Dump& d, const char* tag, double& nll_sum) {
    nll_sum = 0.0;
    for (std::int32_t r = 0; r < d.rows; ++r) {
        const float* row = d.logits.data() + static_cast<std::size_t>(r) * d.vocab;
        float mx = -std::numeric_limits<float>::infinity();
        for (std::int32_t v = 0; v < d.vocab; ++v) mx = std::max(mx, row[v]);
        double sum = 0.0;
        for (std::int32_t v = 0; v < d.vocab; ++v) sum += std::exp(double(row[v]) - double(mx));
        const double lse = double(mx) + std::log(sum);
        const int target = d.targets[static_cast<std::size_t>(r)];
        nll_sum += lse - double(row[target]);
    }
    nll_sum /= double(d.rows);
    const double nll = nll_sum;
    std::printf("%s: rows=%d nll=%.8f ppl=%.6f\n", tag, int(d.rows), nll, std::exp(nll));
}

int cmd_compare(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("usage: compare <fp32.bin> <a8.bin>");
    Dump a = read_dump(argv[2]);
    Dump b = read_dump(argv[3]);
    if (a.rows != b.rows || a.vocab != b.vocab || a.targets != b.targets)
        throw std::runtime_error("dumps are not comparable (rows/vocab/targets differ)");
    double nll_a = 0.0, nll_b = 0.0;
    summarize(a, "fp32", nll_a);
    summarize(b, "a8", nll_b);
    double max_abs = 0.0, sum_abs = 0.0;
    std::int64_t top1_same = 0, top5_common_sum = 0;
    double kl_sum = 0.0, max_kl = 0.0;
    for (std::int32_t r = 0; r < a.rows; ++r) {
        const float* x = a.logits.data() + static_cast<std::size_t>(r) * a.vocab;
        const float* y = b.logits.data() + static_cast<std::size_t>(r) * a.vocab;
        float xmax = -std::numeric_limits<float>::infinity();
        float ymax = -std::numeric_limits<float>::infinity();
        int x1 = 0, y1 = 0;
        for (std::int32_t v = 0; v < a.vocab; ++v) {
            max_abs = std::max(max_abs, std::fabs(double(x[v]) - double(y[v])));
            sum_abs += std::fabs(double(x[v]) - double(y[v]));
            if (x[v] > xmax) { xmax = x[v]; x1 = v; }
            if (y[v] > ymax) { ymax = y[v]; y1 = v; }
        }
        if (x1 == y1) ++top1_same;
        double zx = 0.0, zy = 0.0;
        for (std::int32_t v = 0; v < a.vocab; ++v) {
            zx += std::exp(double(x[v]) - double(xmax));
            zy += std::exp(double(y[v]) - double(ymax));
        }
        const double lzx = double(xmax) + std::log(zx);
        const double lzy = double(ymax) + std::log(zy);
        double kl = 0.0;
        for (std::int32_t v = 0; v < a.vocab; ++v) {
            const double p = std::exp(double(x[v]) - lzx);
            if (p > 0.0) {
                const double lpy = double(y[v]) - lzy;
                kl += p * ((double(x[v]) - lzx) - lpy);
            }
        }
        kl_sum += kl;
        max_kl = std::max(max_kl, kl);
        // top-5 overlap
        auto top5 = [&](const float* row, bool invert) {
            std::pair<float, int> best[5];
            for (int k = 0; k < 5; ++k)
                best[k] = {invert ? std::numeric_limits<float>::infinity()
                                  : -std::numeric_limits<float>::infinity(), -1};
            for (std::int32_t v = 0; v < a.vocab; ++v) {
                const float val = row[v];
                for (int k = 0; k < 5; ++k) {
                    const bool better = invert ? (val < best[k].first) : (val > best[k].first);
                    if (better) {
                        for (int j = 4; j > k; --j) best[j] = best[j - 1];
                        best[k] = {val, v};
                        break;
                    }
                }
            }
            return best;
        };
        auto ta = top5(x, false);
        auto tb = top5(y, false);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j)
                if (ta[i].second == tb[j].second) ++top5_common_sum;
    }
    const double n = double(a.rows);
    const double nll_a_avg = nll_a, nll_b_avg = nll_b;
    const double ppl_a = std::exp(nll_a_avg), ppl_b = std::exp(nll_b_avg);
    std::printf("rows=%d vocab=%d\n", int(a.rows), int(a.vocab));
    std::printf("logit_abs_diff mean=%.8f max=%.8f\n",
                sum_abs / (n * double(a.vocab)), max_abs);
    std::printf("top1_agreement=%.4f%% (%lld/%lld)\n",
                100.0 * double(top1_same) / n, (long long)top1_same, (long long)a.rows);
    std::printf("top5_overlap_mean=%.4f/5\n", double(top5_common_sum) / n);
    std::printf("kl_fp32_to_a8 mean=%.8f max=%.8f nats (mean_bits=%.8f)\n",
                kl_sum / n, max_kl, kl_sum / n / std::log(2.0));
    std::printf("nll_delta(a8-fp32)=%.8f ppl_delta=%.6f ppl_ratio=%.6f\n",
                nll_b_avg - nll_a_avg, ppl_b - ppl_a, ppl_b / ppl_a);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::fprintf(stderr,
                         "usage: %s dump <model> <prompt_file> <out.bin> [max_pos]\n"
                         "       %s compare <fp32.bin> <a8.bin>\n",
                         argv[0], argv[0]);
            return 2;
        }
        const std::string mode = argv[1];
        if (mode == "dump") return cmd_dump(argc, argv);
        if (mode == "compare") return cmd_compare(argc, argv);
        throw std::invalid_argument("unknown mode: " + mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
