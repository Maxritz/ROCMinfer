#include "runtime/sampler.h"

#include <array>
#include <cstdio>
#include <random>

int main() {
    using rocminfer::runtime::detail::sample_logits;
    bool ok = true;
    const std::array<float, 4> logits = {8.0f, 4.0f, 0.0f, -1.0f};
    std::mt19937_64 rng(17);

    ok = sample_logits(logits.data(), 4, 0.0f, 0, 1.0f, rng) == 0 && ok;
    for (int i = 0; i < 64; ++i)
        ok = sample_logits(logits.data(), 4, 0.6f, 1, 1.0f, rng) == 0 && ok;
    for (int i = 0; i < 64; ++i)
        ok = sample_logits(logits.data(), 4, 0.6f, 0, 0.5f, rng) == 0 && ok;

    const std::array<float, 4> flat = {0.0f, 0.0f, 0.0f, 0.0f};
    std::mt19937_64 a(0x51A7u), b(0x51A7u);
    bool same_seed = true;
    bool reached_multiple = false;
    int first = -1;
    for (int i = 0; i < 128; ++i) {
        const int x = sample_logits(flat.data(), 4, 1.0f, 0, 1.0f, a);
        const int y = sample_logits(flat.data(), 4, 1.0f, 0, 1.0f, b);
        same_seed = same_seed && x == y;
        if (first < 0) first = x;
        else reached_multiple = reached_multiple || x != first;
        ok = ok && x >= 0 && x < 4;
    }
    ok = ok && same_seed && reached_multiple;
    ok = sample_logits(nullptr, 4, 0.6f, 0, 1.0f, rng) == 0 && ok;
    std::printf("sampler greedy/top-k/top-p/seed checks: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
