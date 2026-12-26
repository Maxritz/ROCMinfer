// Matmul correctness oracles across stored block formats used by real GGUF artifacts.
// Compares ops::ggml::matmul_f32 against an independent CPU decoder for dense
// (F32/F16/BF16), block-32 (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL/MXFP4) and block-256
// (Q4_K/Q5_K/Q6_K) formats, across decode and prefill shapes.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
constexpr std::uint32_t kQ4_K = 12;
constexpr std::uint32_t kQ5_K = 13;
constexpr std::uint32_t kQ6_K = 14;
constexpr std::uint32_t kIQ4_NL = 20;
constexpr std::uint32_t kMXFP4 = 39;

const std::int8_t kIq4nl[16] = {-0x7f, -0x68, -0x53, -0x41, -0x31, -0x23,
                                  -0x16, -0xa,  1,     13,    25,    38,
                                  53,    69,    89,    113};

void set_env(const char* n, const char* v) {
#if defined(_WIN32)
    if (_putenv_s(n, v) != 0) throw std::runtime_error("_putenv_s failed");
#else
    if (v == nullptr) unsetenv(n);
    else setenv(n, v, 1);
#endif
}
void clear_env(const char* n) {
#if defined(_WIN32)
    if (_putenv_s(n, "") != 0) throw std::runtime_error("_putenv_s failed");
#else
    unsetenv(n);
#endif
}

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

int block_elems(std::uint32_t type) {
    if (type == kF32 || type == kF16 || type == kBF16) return 1;
    if (type == kQ4_K || type == kQ5_K || type == kQ6_K) return 256;
    return 32;
}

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
    case kQ4_K: return 144;
    case kQ5_K: return 176;
    case kQ6_K: return 210;
    default: return 0;
    }
}

void get_scale_min_k4(const std::uint8_t* q, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Decodes one block of `type` into block_elems(type) floats.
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
    case kQ4_K: {
        const float d = half(b), dmin = half(b + 2);
        for (int seg = 0; seg < 4; ++seg) {
            int sc0, mn0, sc1, mn1;
            get_scale_min_k4(b + 4, 2 * seg, sc0, mn0);
            get_scale_min_k4(b + 4, 2 * seg + 1, sc1, mn1);
            const std::uint8_t* qs = b + 16 + seg * 32;
            for (int l = 0; l < 32; ++l) {
                out[seg * 64 + l] = d * float(sc0) * float(qs[l] & 15) - dmin * float(mn0);
                out[seg * 64 + 32 + l] =
                    d * float(sc1) * float(qs[l] >> 4) - dmin * float(mn1);
            }
        }
        return;
    }
    case kQ5_K: {
        const float d = half(b), dmin = half(b + 2);
        const std::uint8_t* qh = b + 16;
        for (int seg = 0; seg < 4; ++seg) {
            int sc0, mn0, sc1, mn1;
            get_scale_min_k4(b + 4, 2 * seg, sc0, mn0);
            get_scale_min_k4(b + 4, 2 * seg + 1, sc1, mn1);
            const std::uint8_t* qs = b + 48 + seg * 32;
            for (int l = 0; l < 32; ++l) {
                const int lo = int(qs[l] & 15) +
                                (((qh[l] >> (2 * seg)) & 1u) != 0 ? 16 : 0);
                const int hi = int(qs[l] >> 4) +
                                (((qh[l] >> (2 * seg + 1)) & 1u) != 0 ? 16 : 0);
                out[seg * 64 + l] = d * float(sc0) * float(lo) - dmin * float(mn0);
                out[seg * 64 + 32 + l] = d * float(sc1) * float(hi) - dmin * float(mn1);
            }
        }
        return;
    }
    case kQ6_K: {
        const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192);
        const float d = half(b + 208);
        for (int n = 0; n < 2; ++n) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const std::uint8_t ql0 = b[n * 64 + l];
                const std::uint8_t ql1 = b[n * 64 + l + 32];
                const std::uint8_t qh = b[128 + n * 32 + l];
                const int q1 = int((ql0 & 0xF) | (((qh >> 0) & 3u) << 4)) - 32;
                const int q2 = int((ql1 & 0xF) | (((qh >> 2) & 3u) << 4)) - 32;
                const int q3 = int((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
                const int q4 = int((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
                out[n * 128 + l] = d * float(int(sc[8 * n + is + 0])) * float(q1);
                out[n * 128 + l + 32] = d * float(int(sc[8 * n + is + 2])) * float(q2);
                out[n * 128 + l + 64] = d * float(int(sc[8 * n + is + 4])) * float(q3);
                out[n * 128 + l + 96] = d * float(int(sc[8 * n + is + 6])) * float(q4);
            }
        }
        return;
    }
    default:
        return;
    }
}

std::uint32_t type_seed(std::uint32_t type) { return 0x9E3779B9u ^ (type * 2654435761u); }

bool run_case(const char* name, std::uint32_t type, int rows, int k, int tokens,
               const char* env_label = "") {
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
        for (std::size_t i = 0; i < wbytes / std::size_t(bb); ++i) {
            const float f = fdist(rng) * 0.25f;
            std::uint8_t* p = w.data() + i * std::size_t(bb);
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
            const std::uint16_t one = 0x3c00u;   // fp16 1.0
            const std::uint16_t small = 0x3400u; // fp16 0.25
            if (type == kQ4_0 || type == kQ5_0 || type == kQ8_0 || type == kIQ4_NL) {
                std::memcpy(blk, &one, 2);
            } else if (type == kQ4_1 || type == kQ5_1) {
                std::memcpy(blk, &one, 2);
                std::memcpy(blk + 2, &small, 2);
            } else if (type == kMXFP4) {
                blk[0] = static_cast<std::uint8_t>(120 + int((r + b) % 5)); // 2^-7 .. 2^-3
            } else if (type == kQ4_K || type == kQ5_K) {
                std::memcpy(blk, &one, 2);
                std::memcpy(blk + 2, &small, 2);
            } else if (type == kQ6_K) {
                std::memcpy(blk + 208, &one, 2);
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
    std::vector<float> wblock(256);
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
    std::printf("matmul %-6s %-4s rows=%4d k=%4d tokens=%3d bad=%d max_abs=%.3g peak=%.4g %s\n",
                name, env_label, rows, k, tokens, bad, max_abs, peak, pass ? "PASS" : "FAIL");

    // Optional A8 (V_DOT4_I32_I8) route for the types it supports: quantize the same
    // activation rows in the engine's per-32-block int8 format and compare against a CPU
    // reference using the decoded weights.
    const bool i8_type = type == kQ8_0 || type == kQ4_K || type == kQ5_K ||
                          type == kQ6_K || type == kIQ4_NL;
    if (!i8_type) return pass;

    const int blocks32 = k / 32;
    std::vector<std::int8_t> xq(std::size_t(tokens) * k);
    std::vector<float> sx(std::size_t(tokens) * blocks32);
    std::vector<std::int32_t> sumq(std::size_t(tokens) * blocks32);
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (auto& v : xq) v = static_cast<std::int8_t>(qdist(rng));
    for (int t = 0; t < tokens; ++t) {
        for (int b = 0; b < blocks32; ++b) {
            sx[std::size_t(t) * blocks32 + b] = 0.002f + 0.0001f * float((t + b) % 11);
            std::int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += xq[std::size_t(t) * k + b * 32 + j];
            sumq[std::size_t(t) * blocks32 + b] = s;
        }
    }
    DeviceBuffer xqd = DeviceBuffer::allocate(xq.size(), "mm_xq");
    DeviceBuffer sxd = DeviceBuffer::allocate(sx.size() * 4, "mm_sx");
    DeviceBuffer sumd = DeviceBuffer::allocate(sumq.size() * 4, "mm_sum");
    DeviceBuffer od_i8 = DeviceBuffer::allocate(obytes, "mm_oi8");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xqd.data(), xq.data(), xq.size(), hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sxd.data(), sx.data(), sx.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sumd.data(), sumq.data(), sumq.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    stream->synchronize();
    const bool ok_i8 = ops::ggml::matmul_i8_dense_f32(
        type, wd.data(), rows, k, xqd.as<std::int8_t>(), nullptr, sxd.as<float>(), nullptr,
        sumd.as<std::int32_t>(), nullptr, tokens, rows, od_i8.as<float>(), stream->handle());
    stream->synchronize();
    if (!ok_i8) {
        std::printf("matmul %-6s i8   rows=%4d k=%4d tokens=%3d UNSUPPORTED\n", name, rows,
                    k, tokens);
        return pass;
    }
    std::vector<float> got_i8(std::size_t(tokens) * rows);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got_i8.data(), od_i8.data(), obytes,
                                        hipMemcpyDeviceToHost, stream->handle()));
    stream->synchronize();
    std::vector<float> ref_i8(std::size_t(tokens) * rows, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * bb;
            decode_block(type, blk, wblock.data());
            for (int t = 0; t < tokens; ++t) {
                double acc = 0.0;
                for (int j = 0; j < be; ++j) {
                    const int d = int(b * std::size_t(be)) + j;
                    const int b32 = d / 32;
                    acc += double(wblock[j]) * double(xq[std::size_t(t) * k + d]) *
                           double(sx[std::size_t(t) * blocks32 + b32]);
                }
                ref_i8[std::size_t(t) * rows + r] += float(acc);
            }
        }
    }
    double i8_max_abs = 0.0, i8_peak = 0.0;
    int i8_bad = 0;
    for (std::size_t i = 0; i < got_i8.size(); ++i) {
        if (!std::isfinite(got_i8[i])) ++i8_bad;
        i8_peak = std::max(i8_peak, std::abs(double(ref_i8[i])));
        i8_max_abs = std::max(i8_max_abs, std::abs(double(ref_i8[i]) - double(got_i8[i])));
    }
    const double i8_tol = 1e-5 + 1e-5 * i8_peak;
    const bool pass_i8 = i8_bad == 0 && std::isfinite(i8_max_abs) && i8_max_abs <= i8_tol;
    std::printf("matmul %-6s i8   rows=%4d k=%4d tokens=%3d bad=%d max_abs=%.3g peak=%.4g %s\n",
                name, rows, k, tokens, i8_bad, i8_max_abs, i8_peak, pass_i8 ? "PASS" : "FAIL");
    return pass && pass_i8;
}

} // namespace

int main() {
    struct T { std::uint32_t id; const char* name; };
    const T types[] = {{kF32, "F32"},     {kF16, "F16"},     {kBF16, "BF16"},
                        {kQ4_0, "Q4_0"},   {kQ4_1, "Q4_1"},   {kQ5_0, "Q5_0"},
                        {kQ5_1, "Q5_1"},   {kQ8_0, "Q8_0"},   {kIQ4_NL, "IQ4_NL"},
                        {kMXFP4, "MXFP4"}, {kQ4_K, "Q4_K"},   {kQ5_K, "Q5_K"},
                        {kQ6_K, "Q6_K"}};
    struct S { int rows, k, tokens; };
    const S shapes[] = {{16, 256, 1}, {1024, 256, 1}, {16, 256, 2}, {16, 256, 4},
                          {16, 256, 8}, {64, 256, 9},  {64, 256, 28}, {64, 256, 32},
                          {64, 256, 128}, {256, 512, 64}};
    bool ok = true;
    clear_env("ROCMINFER_RDNA2_PREFILL_TILE");
    clear_env("ROCMINFER_RDNA2_TILE2_PREFILL");
    for (const auto& ty : types) {
        for (const auto& sh : shapes)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens) && ok;
    }
    // Exercise the tile2 short-prefill route for the K-quants with tokens 9..32.
    set_env("ROCMINFER_RDNA2_TILE2_PREFILL", "1");
    const T ktypes[] = {{kQ4_K, "Q4_K"}, {kQ5_K, "Q5_K"}, {kQ6_K, "Q6_K"}};
    const S tsp[] = {{64, 256, 9}, {64, 256, 28}, {64, 256, 32}, {1024, 512, 28}};
    for (const auto& ty : ktypes) {
        for (const auto& sh : tsp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "t2") && ok;
    }
    clear_env("ROCMINFER_RDNA2_TILE2_PREFILL");
    std::printf("%s\n", ok ? "matmul oracles PASS" : "matmul oracles FAIL");
    return ok ? 0 : 1;
}
