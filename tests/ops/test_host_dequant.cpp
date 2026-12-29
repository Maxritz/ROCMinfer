#include "ops/ggml_host.h"
#include "ops/ggml_requant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

struct Format {
    std::uint32_t type;
    const char* name;
    int block_elems;
    int block_bytes;
};

struct Gold {
    std::uint32_t type;
    double sum, sum_sq, weighted;
};

// Independent fixed gold values generated from gguf-py gguf.quants.dequantize
// on the deterministic blocks below. These catch shared-layout mistakes that
// a comparison against this file's dot routines alone cannot detect.
constexpr Gold kGold[] = {
    {2, -9.75, 89.5625, 6.79411764706}, {3, 111.25, 275.25, -4.59803921569},
    {6, -19.75, 386.0625, -18.8725490196}, {7, 249.25, 1287.25, 19.3946078431},
    {8, -64.0, 21454.0, 13.9950980392}, {10, 1007.0, 6552.625, -29.6323529412},
    {11, -37.25, 63130.3125, -108.62745098}, {12, 30614.0, 3293363.25, -48.0098039216},
    {13, 64386.0, 13880005.25, 911.144607843}, {14, -5515.0, 60459339.75, -4031.48039216},
    {16, -224.21875, 87086.2099609, -113.118259804},
    {17, 391.90625, 112492.989258, -117.804534314},
    {18, 545.875, 722094.578125, -127.549019608}, {19, -3.5, 1729.4375, 3.51348039216},
    {20, -127.25, 19017.5625, 53.7303921569}, {21, 469.5, 645094.5, 333.450980392},
    {22, -682.75, 115193.972656, 122.786764706},
    {23, 4507.75, 59680145.0625, 6500.50490196},
    {29, 1.12652778625e-5, 2.25979235324e-11, 5.67471279817e-6},
    {34, -1.0, 21.75, 2.93137254902}, {35, 66.25, 47.9375, 1.19607843137},
    {39, 0.0, 542.0, -9.12745098039}, {40, -13.0, 1074.0, 7.25490196078},
};

constexpr Format kFormats[] = {
    {2, "Q4_0", 32, 18}, {3, "Q4_1", 32, 20}, {6, "Q5_0", 32, 22},
    {7, "Q5_1", 32, 24}, {8, "Q8_0", 32, 34}, {11, "Q3_K", 256, 110},
    {12, "Q4_K", 256, 144}, {13, "Q5_K", 256, 176}, {14, "Q6_K", 256, 210},
    {10, "Q2_K", 256, 84}, {16, "IQ2_XXS", 256, 66}, {17, "IQ2_XS", 256, 74},
    {18, "IQ3_XXS", 256, 98}, {19, "IQ1_S", 256, 50}, {21, "IQ3_S", 256, 110},
    {22, "IQ2_S", 256, 82}, {23, "IQ4_XS", 256, 136}, {29, "IQ1_M", 256, 56},
    {20, "IQ4_NL", 32, 18}, {39, "MXFP4", 32, 17}, {40, "NVFP4", 64, 36},
    {34, "TQ1_0", 256, 54}, {35, "TQ2_0", 256, 66}, {41, "Q1_0", 128, 18},
    {42, "Q2_0", 64, 18}, {142, "PQ2_0", 128, 34}, {143, "PTQ1_0", 128, 28},
    {144, "PQ1_0", 64, 10}, {145, "PQ2_0M", 128, 36},
};

void set_half(std::uint8_t* p, std::uint16_t h) {
    p[0] = static_cast<std::uint8_t>(h & 0xffu);
    p[1] = static_cast<std::uint8_t>(h >> 8);
}

void make_block(const Format& f, std::uint8_t* b, unsigned seed) {
    for (int i = 0; i < f.block_bytes; ++i)
        b[i] = static_cast<std::uint8_t>((i * 73u + seed * 29u + 11u) & 255u);
    switch (f.type) {
    case 2: case 6: case 8: case 20: set_half(b, 0x3400); break;
    case 3: case 7: set_half(b, 0x3400); set_half(b + 2, 0xb000); break;
    case 11: set_half(b + 108, 0x3400); break;
    case 12: case 13: set_half(b, 0x3400); set_half(b + 2, 0x3000); break;
    case 14: set_half(b + 208, 0x3400); break;
    case 10: set_half(b + 80, 0x3400); set_half(b + 82, 0x3000); break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 23:
        set_half(b, 0x3400); break;
    case 29: std::memset(b + 48, 0, 8); set_half(b + 48, 0x3400); break;
    case 40: for (int i = 0; i < 4; ++i) b[i] = 0x38; break;
    case 34: set_half(b + 52, 0x3400); break;
    case 35: set_half(b + 64, 0x3400); break;
    case 41: case 42: case 142: case 143: case 144: case 145: set_half(b, 0x3400); break;
    case 39: b[0] = 127; break;
    default: break;
    }
}

bool check_format(const Format& f) {
    std::vector<std::uint8_t> row(static_cast<std::size_t>(2 * f.block_bytes));
    make_block(f, row.data(), 1);
    make_block(f, row.data() + f.block_bytes, 2);
    std::vector<float> x(static_cast<std::size_t>(2 * f.block_elems));
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = 0.01f * std::sin(float(i * 17u + f.type));

    std::vector<float> decoded(x.size(), -999.0f);
    if (!rocminfer::ops::host::dequant_row_host(
            f.type, row.data(), static_cast<int>(x.size()), decoded.data())) {
        std::fprintf(stderr, "%s dequant_row_host returned unsupported\n", f.name);
        return false;
    }
    for (float v : decoded) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "%s dequant_row_host produced a non-finite value\n", f.name);
            return false;
        }
    }
    double decoded_dot = 0.0;
    double sum = 0.0, sum_sq = 0.0, weighted = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        decoded_dot += double(decoded[i]) * double(x[i]);
        sum += decoded[i];
        sum_sq += double(decoded[i]) * decoded[i];
        weighted += double(decoded[i]) * (double((i * 17u + f.type) % 101u) - 50.0) / 51.0;
    }
    const Gold* gold = nullptr;
    for (const Gold& candidate : kGold) if (candidate.type == f.type) gold = &candidate;
    if (gold && (std::abs(sum - gold->sum) > 2e-5 * std::max(1.0, std::abs(gold->sum)) ||
        std::abs(sum_sq - gold->sum_sq) > 2e-5 * std::max(1.0, std::abs(gold->sum_sq)) ||
        std::abs(weighted - gold->weighted) > 2e-5 * std::max(1.0, std::abs(gold->weighted)))) {
        std::fprintf(stderr, "%s differs from gguf-py gold: sum %.9g/%.9g, sq %.9g/%.9g, "
                             "weighted %.9g/%.9g\n", f.name, sum, gold->sum,
                     sum_sq, gold->sum_sq, weighted, gold->weighted);
        return false;
    }
    double dot = 0.0;
    for (int b = 0; b < 2; ++b) {
        const auto* wb = row.data() + std::size_t(b) * f.block_bytes;
        const float* xb = x.data() + std::size_t(b) * f.block_elems;
        switch (f.type) {
        case 2: dot += rocminfer::ops::host::dot_q4_0(wb, xb); break;
        case 3: dot += rocminfer::ops::host::dot_q4_1(wb, xb); break;
        case 6: dot += rocminfer::ops::host::dot_q5_0(wb, xb); break;
        case 7: dot += rocminfer::ops::host::dot_q5_1(wb, xb); break;
        case 8: dot += rocminfer::ops::host::dot_q8_0(wb, xb); break;
        case 11: dot += rocminfer::ops::host::dot_q3_k(wb, xb); break;
        case 12: dot += rocminfer::ops::host::dot_q4_k(wb, xb); break;
        case 13: dot += rocminfer::ops::host::dot_q5_k(wb, xb); break;
        case 14: dot += rocminfer::ops::host::dot_q6_k(wb, xb); break;
        case 20: dot += rocminfer::ops::host::dot_iq4_nl(wb, xb); break;
        case 39: dot += rocminfer::ops::host::dot_mxfp4(wb, xb); break;
        default: break; // no direct-dot kernel; decoder still has to cover the full row
        }
    }
    const bool has_dot = f.type == 2 || f.type == 3 || f.type == 6 || f.type == 7 ||
        f.type == 8 || f.type == 11 || f.type == 12 || f.type == 13 || f.type == 14 ||
        f.type == 20 || f.type == 39;
    if (!has_dot) {
        bool any_nonzero = false;
        for (float v : decoded) any_nonzero = any_nonzero || v != 0.0f;
        if (!any_nonzero) {
            std::fprintf(stderr, "%s decoder returned an all-zero row for nonzero codes\n", f.name);
            return false;
        }
        std::printf("%s decoded finite/nonzero\n", f.name);
        return true;
    }
    const double error = std::abs(decoded_dot - dot);
    const double tolerance = 2e-4 + 2e-5 * std::abs(dot);
    if (!(error <= tolerance)) {
        std::fprintf(stderr, "%s decoded dot mismatch: dequant=%.9g dot=%.9g error=%.6g tol=%.6g\n",
                     f.name, decoded_dot, dot, error, tolerance);
        return false;
    }
    std::printf("%s ok abs_error=%.6g\n", f.name, error);
    return true;
}

} // namespace

int main() {
    bool ok = true;
    for (const auto& f : kFormats) ok = check_format(f) && ok;
    using rocminfer::ops::host::requant_blocks;
    using rocminfer::ops::host::requant_detail::f32_to_f16;
    using rocminfer::ops::host::fp16_to_f32;
    const float tiny = 4.077e-5f;
    const std::uint16_t tiny_h = f32_to_f16(tiny);
    if (tiny_h == 0 || std::abs(fp16_to_f32(tiny_h) - tiny) > 2.0e-7f) {
        std::fprintf(stderr, "FP32->FP16 subnormal conversion failed: bits=0x%04x value=%.9g\n",
                     unsigned(tiny_h), fp16_to_f32(tiny_h));
        ok = false;
    }
    if (f32_to_f16(1.0f) != 0x3c00u || f32_to_f16(-2.0f) != 0xc000u ||
        f32_to_f16(std::numeric_limits<float>::infinity()) != 0x7c00u) {
        std::fprintf(stderr, "FP32->FP16 normal/Inf conversion failed\n");
        ok = false;
    }
    std::uint8_t src[34]{};
    std::uint8_t dst[2048];
    std::memset(dst, 0xa5, sizeof(dst));
    if (requant_blocks(8, 12, src, dst, 32) || dst[0] != 0xa5) {
        std::fprintf(stderr, "requant accepted unsupported Q4_K encoder or wrote output\n");
        ok = false;
    }
    if (requant_blocks(8, 2, src, dst, 31) || dst[0] != 0xa5) {
        std::fprintf(stderr, "requant accepted a partial quant block or wrote output\n");
        ok = false;
    }
    if (!requant_blocks(8, 2, src, dst, 32) || dst[2] != 0x88) {
        std::fprintf(stderr, "requant rejected supported Q4_0 encoder\n");
        ok = false;
    }
    return ok ? 0 : 1;
}
