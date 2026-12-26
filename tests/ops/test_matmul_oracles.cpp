// Matmul correctness oracles across stored block formats used by real GGUF artifacts.
// Compares ops::ggml::matmul_f32 against an independent CPU decoder for F32/F16/BF16 and
// block-32 formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4), across decode and prefill shapes.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace rocminfer;

namespace {

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kF16 = 1;
constexpr std::uint32_t kBF16 = 30;
constexpr std::uint32_t kQ4_0 = 2;
constexpr std::uint32_t kQ4_1 = 3;
constexpr std::uint32_t kQ5_0 = 6;
constexpr std::uint32_t kQ5_1 = 7;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kIQ4_NL = 20;
constexpr std::uint32_t kMXFP4 = 39;

const std::int8_t kIq4nl[16] = {-0x7f, -0x68, -0x53, -0x41, -0x31, -0x23,
                                  -0x16, -0xa,  1,     13,    25,    38,
                                  53,    69,    89,    113};

float bits_to_f32(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t man = h & 0x3ffu;
    if (exp == 0) {
        if (man == 0) return bits_to_f32(sign);
        const float v = std::ldexp(float(man), -24);
        return sign ? -v : v;
    }
    if (exp == 31) return bits_to_f32(sign | 0x7f800000u | (man << 13));
    return bits_to_f32(sign | ((exp + 112u) << 23) | (man << 13));
}

float mxfp4_e2m1(unsigned n) {
    static const float kVal[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kVal[n & 15u];
}

int block_elems(std::uint32_t type) { return type == kF32 || type == kF16 || type == kBF16 ? 1 : 32; }
int block_bytes(std::uint32_t type) {
    switch (type) {
    case kF32: return 4;
    case kF16: case kBF16: return 2;
    case kQ4_0: return 18;
    case kQ4_1: return 20;
    case kQ5_0: return 22;
    case kQ5_1: return 24;
    case kQ8_0: return 34;
    case kIQ4_NL: return 18;
    case kMXFP4: return 17;
    default: return 0;
    }
}

void decode_block(std::uint32_t type, const std::uint8_t* b, float* out) {
    auto half = [&](const std::uint8_t* p) {
        std::uint16_t h;
        std::memcpy(&h, p, 2);
        return f16_to_f32(h);
    };
    auto u32 = [&](const std::uint8_t* p) {
        std::uint32_t v;
        std::memcpy(&v, p, 4);
        return v;
    };
    switch (type) {
    case kF32:
        std::memcpy(out, b, 4);
        return;
    case kF16: {
        std::uint16_t h;
        std::memcpy(&h, b, 2);
        out[0] = f16_to_f32(h);
        return;
    }
    case kBF16: {
        std::uint16_t h;
        std::memcpy(&h, b, 2);
        out[0] = bits_to_f32(std::uint32_t(h) << 16);
        return;
    }
    case kQ4_0: {
        const float d = half(b);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t q = b[2 + j];
            out[j] = (float(q & 15) - 8.0f) * d;
            out[j + 16] = (float(q >> 4) - 8.0f) * d;
        }
        return;
    }
    case kQ4_1: {
        const float d = half(b), m = half(b + 2);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t q = b[4 + j];
            out[j] = float(q & 15) * d + m;
            out[j + 16] = float(q >> 4) * d + m;
        }
        return;
    }
    case kQ5_0: {
        const float d = half(b);
        const std::uint32_t qh = u32(b + 2);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t q = b[6 + j];
            const int lo = int(q & 15) | (int((qh >> j) & 1u) << 4);
            const int hi = int(q >> 4) | (int((qh >> (j + 16)) & 1u) << 4);
            out[j] = (float(lo) - 16.0f) * d;
            out[j + 16] = (float(hi) - 16.0f) * d;
        }
        return;
    }
    case kQ5_1: {
        const float d = half(b), m = half(b + 2);
        const std::uint32_t qh = u32(b + 4);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t q = b[8 + j];
            const int lo = int(q & 15) | (int((qh >> j) & 1u) << 4);
            const int hi = int(q >> 4) | (int((qh >> (j + 16)) & 1u) << 4);
            out[j] = float(lo) * d + m;
            out[j + 16] = float(hi) * d + m;
        }
        return;
    }
    case kQ8_0: {
        const float d = half(b);
        const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(b + 2);
        for (int j = 0; j < 32; ++j) out[j] = d * float(int(qs[j]));
        return;
    }
    case kIQ4_NL: {
        const float d = half(b);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t q = b[2 + j];
            out[j] = d * float(kIq4nl[q & 15]);
            out[j + 16] = d * float(kIq4nl[q >> 4]);
        }
        return;
    }
    case kMXFP4: {
        const int e = int(b[0]);
        const float d = e == 0 ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, e - 127);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t q = b[1 + j];
            out[j] = mxfp4_e2m1(q & 15) * d;
            out[j + 16] = mxfp4_e2m1(q >> 4) * d;
        }
        return;
    }
    default:
        return;
    }
}

std::uint32_t type_seed(std::uint32_t type) { return 0x9E3779B9u ^ (type * 2654435761u); }

bool run_case(const char* name, std::uint32_t type, int rows, int k, int tokens) {
    const int be = block_elems(type);
    const int bb = block_bytes(type);
    const std::size_t wbytes = std::size_t(rows) * (std::size_t(k) / be) * bb;
    const std::size_t xbytes = std::size_t(tokens) * k * 4;
    const std::size_t obytes = std::size_t(tokens) * rows * 4;

    std::mt19937 rng(type_seed(type) + rows * 131 + k * 7 + tokens);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<std::uint8_t> w(wbytes);
    for (auto& b : w) b = static_cast<std::uint8_t>(rng() & 0xFFu);

    // Dense formats need valid float encodings (random bytes can be NaN/Inf).
    if (type == kF32 || type == kF16 || type == kBF16) {
        for (std::size_t i = 0; i < wbytes / std::size_t(block_bytes(type)); ++i) {
            const float f = fdist(rng) * 0.25f;
            std::uint8_t* p = w.data() + i * std::size_t(block_bytes(type));
            if (type == kF32) {
                std::memcpy(p, &f, 4);
            } else if (type == kBF16) {
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                const std::uint16_t h = static_cast<std::uint16_t>(u >> 16);
                std::memcpy(p, &h, 2);
            } else {
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                const std::uint32_t sign = (u >> 16) & 0x8000u;
                const int exp = int((u >> 23) & 0xffu) - 127;
                const std::uint32_t man = (u >> 13) & 0x3ffu;
                std::uint16_t h;
                if (exp < -14) h = static_cast<std::uint16_t>(sign);
                else if (exp > 15) h = static_cast<std::uint16_t>(sign | 0x7c00u);
                else h = static_cast<std::uint16_t>(sign | (std::uint32_t(exp + 15) << 10) | man);
                std::memcpy(p, &h, 2);
            }
        }
    }

    // Overwrite every block's scale/offset fields with valid finite values.
    const std::size_t blocks_per_row = std::size_t(k) / be;
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * bb;
            const std::uint16_t one = 0x3c00u; // fp16 1.0
            const std::uint16_t small = 0x3400u; // fp16 0.25
            if (type == kQ4_0 || type == kQ5_0 || type == kQ8_0 || type == kIQ4_NL) {
                std::memcpy(blk, &one, 2);
            } else if (type == kQ4_1 || type == kQ5_1) {
                std::memcpy(blk, &one, 2);
                std::memcpy(blk + 2, &small, 2);
            } else if (type == kMXFP4) {
                blk[0] = static_cast<std::uint8_t>(120 + int((r + b) % 5)); // 2^-7 .. 2^-3
            }
        }
    }
    std::vector<float> x(std::size_t(tokens) * k);
    for (auto& v : x) v = fdist(rng);

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer wd = DeviceBuffer::allocate(std::max<std::size_t>(wbytes, 16), "mm_w");
    DeviceBuffer xd = DeviceBuffer::allocate(xbytes, "mm_x");
    DeviceBuffer od = DeviceBuffer::allocate(obytes, "mm_o");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(wd.data(), w.data(), wbytes, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), x.data(), xbytes, hipMemcpyHostToDevice,
                                        stream->handle()));
    stream->synchronize();
    ops::ggml::matmul_f32(type, wd.data(), rows, k, xd.as<float>(), tokens, rows,
                           od.as<float>(), stream->handle());
    stream->synchronize();
    std::vector<float> got(std::size_t(tokens) * rows);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), obytes, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    std::vector<float> ref(std::size_t(tokens) * rows, 0.0f);
    std::vector<float> wblock(32);
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * bb;
            decode_block(type, blk, wblock.data());
            for (int j = 0; j < be; ++j) {
                const int d = int(b * std::size_t(be)) + j;
                for (int t = 0; t < tokens; ++t)
                    ref[std::size_t(t) * rows + r] += wblock[j] * x[std::size_t(t) * k + d];
            }
        }
    }

    double max_abs = 0.0, peak = 0.0;
    int bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) ++bad;
        const double a = ref[i], b = got[i];
        peak = std::max(peak, std::abs(a));
        max_abs = std::max(max_abs, std::abs(a - b));
    }
    const double tol = 1e-5 + 1e-5 * peak;
    const bool pass = bad == 0 && std::isfinite(max_abs) && max_abs <= tol;
    std::printf("matmul %-5s %-10s rows=%4d k=%4d tokens=%3d bad=%d max_abs=%.3g peak=%.4g %s\n",
                name, "", rows, k, tokens, bad, max_abs, peak, pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    struct T { std::uint32_t id; const char* name; };
    const T types[] = {{kF32, "F32"}, {kF16, "F16"}, {kBF16, "BF16"}, {kQ4_0, "Q4_0"},
                        {kQ4_1, "Q4_1"}, {kQ5_0, "Q5_0"}, {kQ5_1, "Q5_1"},
                        {kQ8_0, "Q8_0"}, {kIQ4_NL, "IQ4_NL"}, {kMXFP4, "MXFP4"}};
    struct S { int rows, k, tokens; };
    const S shapes[] = {{16, 256, 1}, {1024, 256, 1}, {16, 256, 2}, {16, 256, 4},
                          {16, 256, 8}, {64, 256, 9}, {64, 256, 32}, {64, 256, 128},
                          {256, 512, 64}};
    bool ok = true;
    for (const auto& ty : types) {
        for (const auto& sh : shapes)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens) && ok;
    }
    std::printf("%s\n", ok ? "matmul oracles PASS" : "matmul oracles FAIL");
    return ok ? 0 : 1;
}
