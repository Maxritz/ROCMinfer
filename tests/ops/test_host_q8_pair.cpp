#include "ops/ggml_host.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(0x51A7u);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.0001f, 0.02f);
    bool ok = true;

    for (const int k : {32, 256, 2048}) {
        const int blocks = k / 32;
        std::vector<std::uint8_t> row(static_cast<std::size_t>(blocks) * 34);
        std::vector<std::int8_t> qa0(k), qa1(k), qb0(k), qb1(k);
        std::vector<float> sa0(blocks), sa1(blocks), sb0(blocks), sb1(blocks);
        for (int b = 0; b < blocks; ++b) {
            // Q8_0 scale = 1.0 (little-endian fp16), then 32 signed weights.
            row[static_cast<std::size_t>(b) * 34] = 0x00;
            row[static_cast<std::size_t>(b) * 34 + 1] = 0x3c;
            for (int i = 0; i < 32; ++i)
                row[static_cast<std::size_t>(b) * 34 + 2 + i] =
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
            sa0[b] = sdist(rng); sa1[b] = sdist(rng);
            sb0[b] = sdist(rng); sb1[b] = sdist(rng);
        }
        for (auto* q : {&qa0, &qa1, &qb0, &qb1})
            for (auto& v : *q) v = static_cast<std::int8_t>(qdist(rng));

        float got_a = 0.0f, got_b = 0.0f;
        rocminfer::ops::host::dot_q8_0_i8_row_x2_pair(
            row.data(), qa0.data(), sa0.data(), qa1.data(), sa1.data(),
            qb0.data(), sb0.data(), qb1.data(), sb1.data(), k, got_a, got_b);
        const float ref_a = rocminfer::ops::host::dot_q8_0_i8_row_x2(
            row.data(), qa0.data(), sa0.data(), qa1.data(), sa1.data(), k);
        const float ref_b = rocminfer::ops::host::dot_q8_0_i8_row_x2(
            row.data(), qb0.data(), sb0.data(), qb1.data(), sb1.data(), k);
        const auto within = [](float a, float b) {
            return std::isfinite(a) && std::isfinite(b) &&
                   std::fabs(a - b) <= 1.0e-3f + 2.0e-5f * std::max(std::fabs(a), std::fabs(b));
        };
        if (!within(got_a, ref_a) || !within(got_b, ref_b)) {
            std::fprintf(stderr, "Q8 pair mismatch k=%d: a %.8g/%.8g b %.8g/%.8g\n",
                         k, got_a, ref_a, got_b, ref_b);
            ok = false;
        }
    }
    if (ok) std::puts("CPU Q8 two-token AVX2 pair parity PASS");
    return ok ? 0 : 1;
}
