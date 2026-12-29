#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace rocminfer::runtime::detail {

inline int argmax_logits(const float* logits, int count) {
    if (!logits || count <= 0) return 0;
    int best = 0;
    for (int i = 1; i < count; ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

// Host multinomial sampling over one target-logit row. Kept GPU-independent so
// temperature/top-k/top-p semantics and seeded repeatability have CPU tests.
template <class RandomEngine>
int sample_logits(const float* logits, int valid, float temperature, int top_k,
                  float top_p, RandomEngine& rng) {
    if (!logits || valid <= 0) return 0;
    if (temperature <= 0.0f || valid <= 1) return argmax_logits(logits, valid);

    std::vector<float> probs(static_cast<std::size_t>(valid));
    float mx = logits[0];
    for (int i = 1; i < valid; ++i)
        if (logits[i] > mx) mx = logits[i];
    for (int i = 0; i < valid; ++i)
        probs[static_cast<std::size_t>(i)] = std::exp((logits[i] - mx) / temperature);

    if (top_k > 0 && top_k < valid) {
        std::vector<float> tmp = probs;
        std::nth_element(tmp.begin(), tmp.begin() + (top_k - 1), tmp.end(),
                         std::greater<float>());
        const float cutoff = tmp[static_cast<std::size_t>(top_k - 1)];
        for (int i = 0; i < valid; ++i)
            if (probs[static_cast<std::size_t>(i)] < cutoff)
                probs[static_cast<std::size_t>(i)] = 0.0f;
    }

    double sum = 0.0;
    for (float p : probs) sum += p;
    if (sum <= 0.0) return argmax_logits(logits, valid);
    for (float& p : probs) p = static_cast<float>(p / sum);

    if (top_p < 1.0f) {
        std::vector<int> order(static_cast<std::size_t>(valid));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return probs[static_cast<std::size_t>(a)] > probs[static_cast<std::size_t>(b)];
        });
        double cumulative = 0.0;
        for (int j = 0; j < valid; ++j) {
            cumulative += probs[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])];
            if (cumulative >= top_p) {
                for (int k = j + 1; k < valid; ++k)
                    probs[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] = 0.0f;
                break;
            }
        }
    }

    sum = 0.0;
    for (float p : probs) sum += p;
    if (sum <= 0.0) return argmax_logits(logits, valid);
    for (float& p : probs) p = static_cast<float>(p / sum);
    std::uniform_real_distribution<double> dist(0.0, sum);
    const double draw = dist(rng);
    double cumulative = 0.0;
    for (int i = 0; i < valid; ++i) {
        cumulative += probs[static_cast<std::size_t>(i)];
        if (draw < cumulative) return i;
    }
    return argmax_logits(logits, valid);
}

} // namespace rocminfer::runtime::detail
