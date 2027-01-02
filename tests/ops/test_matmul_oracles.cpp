// Matmul correctness oracles across stored block formats used by real GGUF artifacts.
// Compares ops::ggml::matmul_f32 against an independent CPU decoder for dense
// (F32/F16/BF16), block-32 (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL/MXFP4) and block-256
// (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS) formats, across
// decode and prefill shapes.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"
#include "ops/ggml_tables_host.h"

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
constexpr std::uint32_t kQ2_K = 10;
constexpr std::uint32_t kQ3_K = 11;
constexpr std::uint32_t kQ4_K = 12;
constexpr std::uint32_t kQ4_K_NATIVE = 150;
constexpr std::uint32_t kQ5_K = 13;
constexpr std::uint32_t kQ6_K = 14;
constexpr std::uint32_t kIQ2_XXS = 16;
constexpr std::uint32_t kIQ2_XS = 17;
constexpr std::uint32_t kIQ3_XXS = 18;
constexpr std::uint32_t kIQ1_S = 19;
constexpr std::uint32_t kIQ4_NL = 20;
constexpr std::uint32_t kIQ3_S = 21;
constexpr std::uint32_t kIQ2_S = 22;
constexpr std::uint32_t kIQ4_XS = 23;
constexpr std::uint32_t kIQ1_M = 29;
constexpr std::uint32_t kTQ1_0 = 34;
constexpr std::uint32_t kTQ2_0 = 35;
constexpr std::uint32_t kMXFP4 = 39;
constexpr std::uint32_t kNVFP4 = 40;
constexpr std::uint32_t kQ2_0 = 42;
constexpr std::uint32_t kIQ2_XXS_128 = 116;
constexpr std::uint32_t kIQ2_XS_128 = 117;
constexpr std::uint32_t kQ4_0_ROCMFP4 = 100;
constexpr std::uint32_t kQ4_0_ROCMFP4_FAST = 101;
constexpr std::uint32_t kQ6_0_ROCMFPX = 102;
constexpr std::uint32_t kQ8_0_ROCMFPX = 103;
constexpr std::uint32_t kQ3_0_ROCMFPX = 104;
constexpr std::uint32_t kQ2_0_ROCMFPX = 107;
constexpr std::uint32_t kQ4_0_ROCMI4 = 108;
constexpr std::uint32_t kPQ2_0 = 142;
constexpr std::uint32_t kPTQ1_0 = 143;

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
    rocminfer::ops::ggml::refresh_dispatch_env();
}
void clear_env(const char* n) {
#if defined(_WIN32)
    if (_putenv_s(n, "") != 0) throw std::runtime_error("_putenv_s failed");
#else
    unsetenv(n);
#endif
    rocminfer::ops::ggml::refresh_dispatch_env();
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

float f32_to_f16_to_f32(float value) {
    std::uint32_t u;
    std::memcpy(&u, &value, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xffu) - 127;
    std::uint32_t man = (u >> 13) & 0x3ffu;
    std::uint16_t h;
    if (exp < -14) {
        // Half subnormal: value = sig * 2^(exp-23) = m * 2^-24, round the discarded bits RNE.
        const std::uint64_t sig = (std::uint64_t(1) << 23) | std::uint64_t(u & 0x7fffffu);
        const int shift = -(exp + 1);
        if (shift >= 64) {
            h = static_cast<std::uint16_t>(sign);
        } else {
            std::uint64_t m = sig >> shift;
            const std::uint64_t rem = sig & ((std::uint64_t(1) << shift) - 1u);
            const std::uint64_t halfway = std::uint64_t(1) << (shift - 1);
            if (rem > halfway || (rem == halfway && (m & 1u))) ++m;
            if (m >= 0x400u) h = static_cast<std::uint16_t>(sign | 0x0400u);
            else h = static_cast<std::uint16_t>(sign | std::uint32_t(m));
        }
    } else if (exp > 15) {
        h = static_cast<std::uint16_t>(sign | 0x7c00u);
    } else {
        // round to nearest even on the 13 discarded bits
        const std::uint32_t rest = u & 0x1fffu;
        std::uint32_t m = man;
        if (rest > 0x1000u || (rest == 0x1000u && (m & 1u))) ++m;
        int e = exp + 15;
        if (m >= 0x400u) { m = 0; ++e; }
        h = static_cast<std::uint16_t>(sign | (std::uint32_t(e) << 10) | m);
    }
    return f16_to_f32(h);
}

float mxfp4_e2m1(unsigned n) {
    static const float kVal[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kVal[n & 15u];
}

float nvfp4_ue4m3(unsigned x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const unsigned e = (x >> 3) & 15u, m = x & 7u;
    if (e == 0) return float(m) * 0.001953125f;
    return bits_to_f32(((e - 7u + 127u) << 23) | (m << 20));
}

float rocmfpx_scale(unsigned e) {
    if (e > 0x7eu) return 0.0f;
    const unsigned exp = (e >> 3) & 15u;
    const unsigned mant = e & 7u;
    if (exp == 0) return float(mant) * 0.0009765625f;
    return bits_to_f32(((exp - 7u + 127u) << 23) | (mant << 20)) * 0.5f;
}

int rocmfp4_code(unsigned q) {
    const int mag3 = int(q & 7u);
    const int mag = mag3 <= 4 ? mag3 : 2 * mag3 - 4;
    return (q & 8u) ? -mag : mag;
}

int rocmi4_code(unsigned q) {
    return int(static_cast<std::int8_t>((q & 8u) ? (q | 0xF0u) : (q & 7u)));
}

int rocmfpx_fp2(unsigned c) {
    static const int kVal[4] = {-4, -1, 1, 4};
    return kVal[c & 3u];
}

int rocmfpx_fp3(unsigned c) {
    static const int kMag[4] = {0, 1, 2, 4};
    const int v = kMag[c & 3u];
    return (c & 4u) ? -v : v;
}

int rocmfpx_fp6(unsigned c) {
    const int mag = int(c & 31u);
    return (c & 32u) ? -(mag == 0 ? 32 : mag) : mag;
}

int block_elems(std::uint32_t type) {
    if (type == kF32 || type == kF16 || type == kBF16) return 1;
    if (type == kQ2_0) return 64;
    if (type == kNVFP4) return 64;
    if (type == kPQ2_0 || type == kPTQ1_0 || type == kIQ2_XXS_128 ||
        type == kIQ2_XS_128)
        return 128;
    if (type == kQ2_K || type == kQ3_K || type == kQ4_K || type == kQ5_K ||
        type == kQ6_K || type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS ||
        type == kIQ3_S || type == kIQ2_S || type == kIQ4_XS || type == kIQ1_S ||
        type == kIQ1_M || type == kTQ1_0 || type == kTQ2_0)
        return 256;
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
    case kQ2_K: return 84;
    case kQ3_K: return 110;
    case kQ4_K: return 144;
    case kQ5_K: return 176;
    case kQ6_K: return 210;
    case kIQ2_XXS: return 66;
    case kIQ2_XS: return 74;
    case kIQ3_XXS: return 98;
    case kIQ3_S: return 110;
    case kIQ2_S: return 82;
    case kIQ4_XS: return 136;
    case kIQ1_S: return 50;
    case kIQ1_M: return 56;
    case kTQ1_0: return 54;
    case kTQ2_0: return 66;
    case kNVFP4: return 36;
    case kQ2_0: return 18;
    case kIQ2_XXS_128: return 34;
    case kIQ2_XS_128: return 38;
    case kPQ2_0: return 34;
    case kPTQ1_0: return 28;
    case kQ4_0_ROCMFP4: return 18;
    case kQ4_0_ROCMFP4_FAST: case kQ4_0_ROCMI4: return 17;
    case kQ6_0_ROCMFPX: return 26;
    case kQ8_0_ROCMFPX: return 33;
    case kQ3_0_ROCMFPX: return 14;
    case kQ2_0_ROCMFPX: return 10;
    default: return 0;
    }
}

// True for every stored quant type staged by matmul_i8_tiled64_kernel (the A8 dense path).
bool is_a8_type(std::uint32_t type) {
    return type == kQ4_0 || type == kQ4_1 || type == kQ5_0 || type == kQ5_1 ||
           type == kQ8_0 || type == kIQ4_NL || type == kMXFP4 || type == kQ2_K ||
           type == kQ3_K || type == kQ4_K || type == kQ5_K || type == kQ6_K ||
           type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS || type == kIQ3_S ||
           type == kIQ2_S || type == kIQ4_XS || type == kIQ1_S || type == kIQ1_M ||
           type == kTQ1_0 || type == kTQ2_0 || type == kQ2_0 || type == kPQ2_0 ||
           type == kPTQ1_0 || type == kNVFP4 || type == kIQ2_XXS_128 ||
           type == kIQ2_XS_128 || type == kQ4_0_ROCMFP4 ||
           type == kQ4_0_ROCMFP4_FAST || type == kQ4_0_ROCMI4 ||
           type == kQ6_0_ROCMFPX || type == kQ8_0_ROCMFPX ||
           type == kQ3_0_ROCMFPX || type == kQ2_0_ROCMFPX;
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
    case kQ2_K: {
        const float d = half(b + 80), dmin = half(b + 82);
        for (int j = 0; j < 256; ++j) {
            const int s = j >> 5, v = j & 31;
            const int h = s >> 2, jj = s & 3;
            const int code = (int(b[16 + 32 * h + v]) >> (2 * jj)) & 3;
            const unsigned sc = b[2 * s + (v >> 4)];
            out[j] = d * float(sc & 15u) * float(code) - dmin * float(sc >> 4);
        }
        return;
    }
    case kQ3_K: {
        const float d = half(b + 108);
        for (int j = 0; j < 256; ++j) {
            const int s = j >> 5, v = j & 31;
            const int h = s >> 2, jj = s & 3;
            const int low = (int(b[32 + 32 * h + v]) >> (2 * jj)) & 3;
            const int high = (int(b[v]) >> (4 * h + jj)) & 1;
            const int kk = 8 * h + 2 * jj + (v >> 4);
            const int sc = int(((b[96 + (kk & 7)] >> (4 * (kk / 8))) & 15u) |
                                (((b[104 + (kk & 3)] >> (2 * (kk / 4))) & 3u) << 4)) - 32;
            out[j] = d * float(sc) * float(low + 4 * high - 4);
        }
        return;
    }
    case kIQ4_XS: {
        const float d = half(b);
        const unsigned sh = unsigned(b[2]) | (unsigned(b[3]) << 8);
        for (int j = 0; j < 256; ++j) {
            const int s = j >> 5, v = j & 31;
            const unsigned ls =
                ((unsigned(b[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) | (((sh >> (2 * s)) & 3u) << 4);
            const std::uint8_t q = b[8 + 16 * s + (v & 15)];
            const int code = (v < 16) ? int(q & 15u) : int(q >> 4);
            out[j] = d * float(int(ls) - 32) * float(ops::ggml::kValuesIq4nl[code]);
        }
        return;
    }
    case kIQ3_S: {
        const float d = half(b);
        for (int j = 0; j < 256; ++j) {
            const int s = j >> 5, v = j & 31;
            const int g = v >> 2, jj = v & 3;
            const unsigned qh = b[66 + s];
            const int idx = int(b[2 + 8 * s + g]) | ((int((qh >> g) & 1u)) << 8);
            const int gv = int((ops::ggml::kIq3sGrid[idx] >> (8 * jj)) & 0xFFu);
            const unsigned sign_byte = b[74 + 4 * s + (v >> 3)];
            const int sign = (int(sign_byte) >> (v & 7)) & 1;
            const int sc = (int(b[106 + (s >> 1)]) >> (4 * (s & 1))) & 15;
            out[j] = d * float(1 + 2 * sc) * float(gv) * (sign ? -1.0f : 1.0f);
        }
        return;
    }
    case kIQ2_S: {
        const float d = half(b);
        for (int j = 0; j < 256; ++j) {
            const int s = j >> 5, v = j & 31;
            const int l = v >> 3, jj = v & 7;
            const unsigned qh = b[66 + s];
            const int idx = int(b[2 + 4 * s + l]) | ((int(qh) << (8 - 2 * l)) & 0x300);
            const int gv = int((ops::ggml::kIq2sGrid[idx] >> (8 * jj)) & 0xFFu);
            const unsigned sign_byte = b[34 + 4 * s + l];
            const int sign = (int(sign_byte) >> jj) & 1;
            const unsigned sc = b[74 + s];
            const float factor = d * (0.5f + float((l < 2) ? (sc & 15u) : (sc >> 4))) * 0.25f;
            out[j] = factor * float(gv) * (sign ? -1.0f : 1.0f);
        }
        return;
    }
    case kIQ2_XXS: {
        const float d0 = half(b);
        for (int j = 0; j < 256; ++j) {
            const int il = (j >> 3) & 3, ib = j >> 5, t = j & 7;
            const std::uint8_t* q2 = b + 2 + 8 * ib;
            const std::uint32_t aux32 = u32(q2 + 4);
            const float d = d0 * (0.5f + float(aux32 >> 28)) * 0.25f;
            const std::uint32_t signs = ops::ggml::kSignsIq2xs[(aux32 >> (7 * il)) & 127u];
            const std::uint64_t grid = ops::ggml::kIq2xxsGrid[q2[il]];
            const float g = float((grid >> (8 * t)) & 0xFFu);
            out[j] = d * g * ((signs & (1u << t)) ? -1.0f : 1.0f);
        }
        return;
    }
    case kIQ2_XS: {
        const float d0 = half(b);
        for (int j = 0; j < 256; ++j) {
            const int il = (j >> 3) & 3, ib = j >> 5, t = j & 7;
            const std::uint16_t q2 = std::uint16_t(b[2 + 8 * ib + 2 * il]) |
                                      (std::uint16_t(b[3 + 8 * ib + 2 * il]) << 8);
            const std::uint8_t sc = b[66 + ib];
            const float d = d0 * (0.5f + float((sc >> (4 * (il >> 1))) & 0xF)) * 0.25f;
            const std::uint32_t signs = ops::ggml::kSignsIq2xs[q2 >> 9];
            const std::uint64_t grid = ops::ggml::kIq2xsGrid[q2 & 511u];
            const float g = float((grid >> (8 * t)) & 0xFFu);
            out[j] = d * g * ((signs & (1u << t)) ? -1.0f : 1.0f);
        }
        return;
    }
    case kIQ3_XXS: {
        const float d = half(b);
        for (int j = 0; j < 256; ++j) {
            const int s = j >> 5, v = j & 31;
            const int l = v >> 3, g = (v >> 2) & 1, jj = v & 3;
            const std::uint32_t aux =
                u32(b + 66 + 4 * s);
            const int gi = b[2 + 8 * s + 2 * l + g];
            const int gv = int((ops::ggml::kIq3xxsGrid[gi] >> (8 * jj)) & 0xFFu);
            const std::uint32_t signs = ops::ggml::kSignsIq2xs[(aux >> (7 * l)) & 127u];
            const bool neg = ((signs >> (4 * g + jj)) & 1u) != 0;
            const float factor = d * (0.5f + float(aux >> 28)) * 0.5f;
            out[j] = factor * float(gv) * (neg ? -1.0f : 1.0f);
        }
        return;
    }
    case kIQ1_S: {
        const float d = half(b);
        for (int j = 0; j < 256; ++j) {
            const int s = j >> 5, v = j & 31, l = v >> 3, jj = v & 7;
            const std::uint16_t qh = std::uint16_t(b[34 + 2 * s]) |
                                      (std::uint16_t(b[35 + 2 * s]) << 8);
            const unsigned idx = unsigned(b[2 + 4 * s + l]) |
                                  ((unsigned(qh) >> (3 * l) & 7u) << 8);
            const std::uint32_t grid = ops::ggml::kIq1sGridGpu[idx];
            const int code = (jj < 4) ? int((grid >> (8 * jj)) & 0xFu)
                                       : int((grid >> (8 * (jj - 4) + 4)) & 0xFu);
            const float factor = d * float(2 * ((qh >> 12) & 7u) + 1u);
            const float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
            out[j] = factor * (float(code) + delta);
        }
        return;
    }
    case kIQ1_M: {
        const std::uint8_t* qs = b;
        const std::uint8_t* qh = b + 32;
        const std::uint8_t* sbytes = b + 48;
        std::uint16_t sc[4];
        for (int i = 0; i < 4; ++i)
            sc[i] = std::uint16_t(sbytes[2 * i]) | (std::uint16_t(sbytes[2 * i + 1]) << 8);
        const std::uint16_t scale_bits =
            std::uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                           ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float scale_f16 = f16_to_f32(scale_bits);
        for (int ib = 0; ib < 8; ++ib) {
            for (int il = 0; il < 4; ++il) {
                const int ib16 = 2 * ib + (il >> 1);
                const float d = scale_f16 *
                    float(2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7u) + 1u);
                const std::uint8_t qhb = qh[2 * ib + (il >> 1)];
                const int shift = 4 * (il & 1);
                const float delta = (qhb & (0x08u << shift)) ? -1.125f : -0.875f;
                const std::uint32_t grid_index =
                    std::uint32_t(qs[4 * ib + il]) |
                    (std::uint32_t((qhb >> shift) & 7u) << 8);
                const std::uint32_t grid = ops::ggml::kIq1sGridGpu[grid_index];
                const std::uint32_t g0 = grid & 0x0F0F0F0Fu;
                const std::uint32_t g1 = (grid >> 4) & 0x0F0F0F0Fu;
                const int base = 32 * ib + 8 * il;
                for (int j = 0; j < 4; ++j) {
                    const int q0 = int((g0 >> (8 * j)) & 0xFFu);
                    const int q1 = int((g1 >> (8 * j)) & 0xFFu);
                    out[base + j] = d * (float(q0) + delta);
                    out[base + 4 + j] = d * (float(q1) + delta);
                }
            }
        }
        return;
    }
    case kTQ1_0: {
        const float d = half(b + 52);
        static const int kPow3[5] = {1, 3, 9, 27, 81};
        for (int j = 0; j < 256; ++j) {
            int n = 0, byte = 0;
            if (j < 160) {
                n = j / 32;
                byte = b[j % 32];
            } else if (j < 240) {
                const int t = j - 160;
                n = t / 16;
                byte = b[32 + (t % 16)];
            } else {
                const int t = j - 240;
                n = t / 4;
                byte = b[48 + (t & 3)];
            }
            const std::uint8_t q = static_cast<std::uint8_t>(byte * kPow3[n]);
            const int xi = (int(q) * 3) >> 8;
            out[j] = float(xi - 1) * d;
        }
        return;
    }
    case kTQ2_0: {
        const float d = half(b + 64);
        for (int j = 0; j < 256; ++j) {
            const int chunk = j >> 7;
            const int rem = j & 127;
            const int l = rem >> 5;
            const int m = rem & 31;
            const unsigned code = (unsigned(b[chunk * 32 + m]) >> (2 * l)) & 3u;
            out[j] = (float(code) - 1.0f) * d;
        }
        return;
    }
    case kQ2_0: {
        const float d = half(b);
        for (int j = 0; j < 64; ++j) {
            const int code = (int(b[2 + (j >> 2)]) >> (2 * (j & 3))) & 3;
            out[j] = float(code - 1) * d;
        }
        return;
    }
    case kPQ2_0: {
        const float d = half(b);
        for (int j = 0; j < 128; ++j) {
            const int code = (int(b[2 + (j >> 2)]) >> (2 * (j & 3))) & 3;
            out[j] = float(code - 1) * d;
        }
        return;
    }
    case kPTQ1_0: {
        const float d = half(b + 26);
        static const int kPow3[5] = {1, 3, 9, 27, 81};
        for (int j = 0; j < 128; ++j) {
            unsigned q = 0;
            int t = 0;
            if (j < 80) {
                t = j / 16;
                q = b[j - t * 16];
            } else if (j < 120) {
                const int jj = j - 80;
                t = jj / 8;
                q = b[16 + jj - t * 8];
            } else {
                const int jj = j - 120;
                t = jj / 2;
                q = b[24 + (jj & 1)];
            }
            const unsigned rem = (q * unsigned(kPow3[t])) & 0xFFu;
            const int digit = int((rem * 3u) >> 8);
            out[j] = float(digit - 1) * d;
        }
        return;
    }
    case kNVFP4: {
        for (int j = 0; j < 64; ++j) {
            const int sub = j >> 4;
            const float d = nvfp4_ue4m3(b[sub]);
            const int jj = j & 15;
            const unsigned byte = b[4 + sub * 8 + (jj & 7)];
            const unsigned nib = (jj < 8) ? (byte & 15u) : (byte >> 4);
            out[j] = mxfp4_e2m1(nib) * d;
        }
        return;
    }
    case kIQ2_XXS_128: {
        const float df = half(b) * 0.25f;
        for (int j = 0; j < 128; ++j) {
            const int ib = j >> 5;
            const int l = (j >> 3) & 3;
            const int jj = j & 7;
            const std::uint32_t q2_lo = u32(b + 2 + 8 * ib);
            const std::uint32_t q2_hi = u32(b + 6 + 8 * ib);
            const float db = df * (0.5f + float(q2_hi >> 28));
            const std::uint64_t grid = ops::ggml::kIq2xxsGrid[(q2_lo >> (8 * l)) & 0xFFu];
            const std::uint32_t signs = ops::ggml::kSignsIq2xs[(q2_hi >> (7 * l)) & 127u];
            const float g = float((grid >> (8 * jj)) & 0xFFu);
            out[j] = db * g * ((signs & (1u << jj)) ? -1.0f : 1.0f);
        }
        return;
    }
    case kIQ2_XS_128: {
        const float df = half(b) * 0.25f;
        for (int j = 0; j < 128; ++j) {
            const int ib = j >> 4;
            const int kbit = (j >> 3) & 1;
            const int jj = j & 7;
            const int l = (b[34 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
            const float db = df * (0.5f + float(l));
            const std::uint16_t q = std::uint16_t(b[2 + 2 * (2 * ib + kbit)]) |
                                     (std::uint16_t(b[3 + 2 * (2 * ib + kbit)]) << 8);
            const std::uint64_t grid = ops::ggml::kIq2xsGrid[q & 511u];
            const std::uint32_t signs = ops::ggml::kSignsIq2xs[q >> 9];
            const float g = float((grid >> (8 * jj)) & 0xFFu);
            out[j] = db * g * ((signs & (1u << jj)) ? -1.0f : 1.0f);
        }
        return;
    }
    case kQ4_0_ROCMFP4: case kQ4_0_ROCMFP4_FAST: case kQ4_0_ROCMI4: {
        for (int j = 0; j < 32; ++j) {
            const unsigned byte = b[j & 15];
            const unsigned nib = (j < 16) ? (byte & 15u) : (byte >> 4);
            const unsigned e = (type == kQ4_0_ROCMFP4) ? b[16 + (j >= 16 ? 1 : 0)] : b[16];
            const int code = (type == kQ4_0_ROCMI4) ? rocmi4_code(nib) : rocmfp4_code(nib);
            out[j] = float(code) * rocmfpx_scale(e);
        }
        return;
    }
    case kQ8_0_ROCMFPX: {
        const float d = rocmfpx_scale(b[32]);
        for (int j = 0; j < 32; ++j) out[j] = float(int(static_cast<std::int8_t>(b[j]))) * d;
        return;
    }
    case kQ2_0_ROCMFPX: {
        for (int j = 0; j < 32; ++j) {
            const int half = j >> 4;
            const int jj = j & 15;
            const unsigned byte = b[half * 4 + (jj >> 2)];
            const unsigned code = (byte >> (2 * (jj & 3))) & 3u;
            out[j] = float(rocmfpx_fp2(code)) * rocmfpx_scale(b[8 + half]);
        }
        return;
    }
    case kQ3_0_ROCMFPX: {
        for (int j = 0; j < 32; ++j) {
            const int group = j >> 3;
            const int ln = j & 7;
            const std::uint8_t* g = b + group * 3;
            const unsigned c = (ln == 0) ? (g[0] & 7u)
                               : (ln == 1) ? ((g[0] >> 3) & 7u)
                               : (ln == 2) ? (((g[0] >> 6) & 3u) | ((g[1] & 1u) << 2))
                               : (ln == 3) ? ((g[1] >> 1) & 7u)
                               : (ln == 4) ? ((g[1] >> 4) & 7u)
                               : (ln == 5) ? (((g[1] >> 7) & 1u) | ((g[2] & 3u) << 1))
                               : (ln == 6) ? ((g[2] >> 2) & 7u)
                                            : ((g[2] >> 5) & 7u);
            out[j] = float(rocmfpx_fp3(c)) * rocmfpx_scale(b[12 + (j >= 16 ? 1 : 0)]);
        }
        return;
    }
    case kQ6_0_ROCMFPX: {
        for (int j = 0; j < 32; ++j) {
            const int group = j >> 2;
            const int ln = j & 3;
            const std::uint8_t* g = b + group * 3;
            const unsigned c = (ln == 0) ? (g[0] & 63u)
                               : (ln == 1) ? (((g[0] >> 6) & 3u) | ((g[1] & 15u) << 2))
                               : (ln == 2) ? (((g[1] >> 4) & 15u) | ((g[2] & 3u) << 4))
                                            : ((g[2] >> 2) & 63u);
            out[j] = float(rocmfpx_fp6(c)) * rocmfpx_scale(b[24 + (j >= 16 ? 1 : 0)]);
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
            } else if (type == kQ2_K) {
                std::memcpy(blk + 80, &one, 2);
                std::memcpy(blk + 82, &small, 2);
            } else if (type == kQ3_K) {
                std::memcpy(blk + 108, &one, 2);
            } else if (type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS ||
                       type == kIQ3_S || type == kIQ2_S || type == kIQ4_XS ||
                       type == kIQ1_S || type == kIQ2_XXS_128 || type == kIQ2_XS_128) {
                std::memcpy(blk, &one, 2);
            } else if (type == kIQ1_M) {
                for (int i = 0; i < 4; ++i) std::memcpy(blk + 48 + 2 * i, &one, 2);
            } else if (type == kTQ1_0) {
                std::memcpy(blk + 52, &one, 2);
            } else if (type == kTQ2_0) {
                std::memcpy(blk + 64, &one, 2);
            } else if (type == kQ2_0 || type == kPQ2_0) {
                std::memcpy(blk, &one, 2);
            } else if (type == kPTQ1_0) {
                std::memcpy(blk + 26, &one, 2);
            } else if (type == kNVFP4) {
                for (int i = 0; i < 4; ++i) blk[i] = 0x38u; // E4M3 1.0
            } else if (type == kQ4_0_ROCMFP4) {
                blk[16] = 0x38u;
                blk[17] = 0x38u;
            } else if (type == kQ4_0_ROCMFP4_FAST || type == kQ4_0_ROCMI4) {
                blk[16] = 0x38u;
            } else if (type == kQ8_0_ROCMFPX) {
                blk[32] = 0x38u;
            } else if (type == kQ2_0_ROCMFPX) {
                blk[8] = 0x38u;
                blk[9] = 0x38u;
            } else if (type == kQ3_0_ROCMFPX) {
                blk[12] = 0x38u;
                blk[13] = 0x38u;
            } else if (type == kQ6_0_ROCMFPX) {
                blk[24] = 0x38u;
                blk[25] = 0x38u;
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
    // Device buffers are reused across cases (different weight content at the same
    // address), so drop any cached PTQ1_0 trit sidecar before the call.
    ops::ggml::reset_ptq1_sidecar_cache();
    ops::ggml::matmul_f32(type, wd.data(), rows, k, xd.as<float>(), tokens, rows,
                           od.as<float>(), stream->handle());
    stream->synchronize();
    std::vector<float> got(std::size_t(tokens) * rows);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), obytes, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    // O0 reference: float64 accumulation so the reference is more accurate than the
    // device path (HARNESS_SPEC Rev 0.3, O0 reference).
    std::vector<double> ref(std::size_t(tokens) * rows, 0.0);
    std::vector<float> wblock(256);
    // Block-256 prefill shapes (tokens >= 9) run the FP16-operand V_DOT2_F32_F16 tile unless
    // ROCMINFER_RDNA2_NO_F16_DOT2 is set, so the reference rounds the operands the same way.
    // Dense prefill uses that tile only when k is a multiple of 128; for other aligned K
    // (for example k=96) dispatch falls back to FP32 decode/tile kernels. Block-32 MXFP4
    // uses the same FP16 tile by the shape-aware default (tokens >= 16 or rows <= 1024), or
    // when ROCMINFER_RDNA2_MXFP4_PREFILL=1 / ROCMINFER_RDNA2_PREFILL_TILE=64x128 forces it.
    const bool no_f16_dot2 = std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") != nullptr;
    const bool is_dense_type = type == kF32 || type == kF16 || type == kBF16;
    const bool dense_f16 = is_dense_type && tokens >= 9 && (k & 127) == 0;
    const char* tile_mode = std::getenv("ROCMINFER_RDNA2_PREFILL_TILE");
    const bool force_f16_tile =
        tile_mode != nullptr &&
        (std::strcmp(tile_mode, "64x128") == 0 || std::strcmp(tile_mode, "mxfp4") == 0);
    const bool tile4s_or_decode =
        tile_mode != nullptr &&
        (std::strcmp(tile_mode, "tile4s") == 0 || std::strcmp(tile_mode, "decode") == 0);
    const char* mxfp4_env = std::getenv("ROCMINFER_RDNA2_MXFP4_PREFILL");
    const bool forced_mxfp4_f16 =
        type == kMXFP4 && mxfp4_env != nullptr && std::strcmp(mxfp4_env, "1") == 0;
    // Mirrors launch_matmul_type's shared small-M guard for block-32/block-256 types.
    const bool small_m_decode =
        !is_dense_type && tile_mode == nullptr && !forced_mxfp4_f16 &&
        (tokens <= 16 || (tokens <= 32 && rows <= 1024) ||
         (tokens <= 64 && rows <= 512));
    bool block32_f16 = false;
    if (be == 32 && tokens >= 9 && (k & 127) == 0 && !no_f16_dot2 && !small_m_decode) {
        if (force_f16_tile) {
            block32_f16 = true;
        } else if (tile4s_or_decode) {
            block32_f16 = false;
        } else if (type == kMXFP4 && mxfp4_env != nullptr &&
                   std::strcmp(mxfp4_env, "0") == 0) {
            block32_f16 = false;
        } else {
            block32_f16 = true;
        }
    }
    const bool block256_f16 =
        be == 256 && tokens >= 9 && !small_m_decode && !no_f16_dot2 &&
        (tile_mode == nullptr || force_f16_tile);
    const bool f16_operands =
        (block256_f16 || dense_f16 || block32_f16) && tokens >= 9 && !no_f16_dot2;
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * bb;
            decode_block(type, blk, wblock.data());
            for (int j = 0; j < be; ++j) {
                const int d = int(b * std::size_t(be)) + j;
                const float wv = f16_operands ? f32_to_f16_to_f32(wblock[j]) : wblock[j];
                for (int t = 0; t < tokens; ++t) {
                    const double xv = x[std::size_t(t) * k + d];
                    ref[std::size_t(t) * rows + r] +=
                        double(wv) * double(f16_operands ? f32_to_f16_to_f32(float(xv)) : float(xv));
                }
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
    const bool i8_type = is_a8_type(type);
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
    std::vector<double> ref_i8(std::size_t(tokens) * rows, 0.0);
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
                ref_i8[std::size_t(t) * rows + r] += acc;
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

// Native Q4_K is engine-internal (type 150), so the stored-Q4_K matrix is generated
// once and then converted with q4k_native_convert. Decode uses decode256/load_x8; prefill
// uses tile64x128_f16. Both must match the stored-Q4_K reference.
bool run_native_q4k_case(int rows, int k, int tokens) {
    constexpr int bb = 144;
    const int be = 256;
    const std::size_t blocks_per_row = std::size_t(k) / be;
    const std::size_t wbytes = std::size_t(rows) * blocks_per_row * bb;
    std::mt19937 rng(0x7A11u + rows * 131 + k * 7 + tokens);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<std::uint8_t> w(wbytes);
    for (auto& b : w) b = static_cast<std::uint8_t>(rng() & 0xFFu);
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * bb;
            const std::uint16_t one = 0x3c00u;
            const std::uint16_t small = 0x3400u;
            std::memcpy(blk, &one, 2);
            std::memcpy(blk + 2, &small, 2);
        }
    }
    std::vector<std::uint8_t> wn(std::size_t(rows) * blocks_per_row * 148);
    ops::ggml::q4k_native_convert(w.data(), std::uint64_t(rows) * blocks_per_row, wn.data());

    std::vector<float> x(std::size_t(tokens) * k);
    for (auto& v : x) v = fdist(rng);
    Device device;
    auto stream = device.create_stream();
    const std::size_t xbytes = x.size() * 4;
    const std::size_t obytes = std::size_t(tokens) * rows * 4;
    DeviceBuffer wd = DeviceBuffer::allocate(wn.size(), "native_w");
    DeviceBuffer xd = DeviceBuffer::allocate(xbytes, "native_x");
    DeviceBuffer od = DeviceBuffer::allocate(obytes, "native_o");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(wd.data(), wn.data(), wn.size(), hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), x.data(), xbytes, hipMemcpyHostToDevice,
                                        stream->handle()));
    stream->synchronize();
    ops::ggml::matmul_f32(kQ4_K_NATIVE, wd.data(), rows, k, xd.as<float>(), tokens, rows,
                           od.as<float>(), stream->handle());
    stream->synchronize();
    std::vector<float> got(std::size_t(tokens) * rows);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), obytes, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    std::vector<double> ref(std::size_t(tokens) * rows, 0.0);
    std::vector<float> wblock(256);
    const bool small_m_decode =
        tokens <= 16 || (tokens <= 32 && rows <= 1024) || (tokens <= 64 && rows <= 512);
    const bool f16_operands = tokens >= 9 && !small_m_decode &&
                               std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") == nullptr;
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * bb;
            decode_block(kQ4_K, blk, wblock.data());
            for (int j = 0; j < be; ++j) {
                const int d = int(b * std::size_t(be)) + j;
                const float wv = f16_operands ? f32_to_f16_to_f32(wblock[j]) : wblock[j];
                for (int t = 0; t < tokens; ++t) {
                    const double xv = x[std::size_t(t) * k + d];
                    ref[std::size_t(t) * rows + r] +=
                        double(wv) * double(f16_operands ? f32_to_f16_to_f32(float(xv)) : float(xv));
                }
            }
        }
    }
    double max_abs = 0.0, peak = 0.0;
    int bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) ++bad;
        peak = std::max(peak, std::abs(double(ref[i])));
        max_abs = std::max(max_abs, std::abs(double(ref[i]) - double(got[i])));
    }
    const double tol = 1e-5 + 1e-5 * peak;
    const bool pass = bad == 0 && std::isfinite(max_abs) && max_abs <= tol;
    std::printf("matmul %-12s rows=%4d k=%4d tokens=%3d bad=%d max_abs=%.3g peak=%.4g %s\n",
                "Q4_K_NATIVE", rows, k, tokens, bad, max_abs, peak, pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    struct T { std::uint32_t id; const char* name; };
    const T types[] = {{kF32, "F32"},     {kF16, "F16"},     {kBF16, "BF16"},
                        {kQ4_0, "Q4_0"},   {kQ4_1, "Q4_1"},   {kQ5_0, "Q5_0"},
                        {kQ5_1, "Q5_1"},   {kQ8_0, "Q8_0"},   {kIQ4_NL, "IQ4_NL"},
                        {kMXFP4, "MXFP4"}, {kQ2_K, "Q2_K"},   {kQ3_K, "Q3_K"},
                        {kQ4_K, "Q4_K"},   {kQ5_K, "Q5_K"},   {kQ6_K, "Q6_K"},
                        {kIQ2_XXS, "IQ2_XXS"}, {kIQ2_XS, "IQ2_XS"},
                        {kIQ3_XXS, "IQ3_XXS"}, {kIQ3_S, "IQ3_S"},
                        {kIQ2_S, "IQ2_S"}, {kIQ4_XS, "IQ4_XS"},
                        {kIQ1_S, "IQ1_S"}, {kIQ1_M, "IQ1_M"},
                        {kTQ1_0, "TQ1_0"}, {kTQ2_0, "TQ2_0"},
                        {kQ2_0, "Q2_0"}, {kPQ2_0, "PQ2_0"},
                        {kPTQ1_0, "PTQ1_0"}, {kNVFP4, "NVFP4"},
                        {kIQ2_XXS_128, "IQ2_XXS_128"},
                        {kIQ2_XS_128, "IQ2_XS_128"},
                        {kQ4_0_ROCMFP4, "Q4_0_ROCMFP4"},
                        {kQ4_0_ROCMFP4_FAST, "Q4_0_ROCMFP4F"},
                        {kQ4_0_ROCMI4, "Q4_0_ROCMI4"},
                        {kQ6_0_ROCMFPX, "Q6_0_ROCMFPX"},
                        {kQ8_0_ROCMFPX, "Q8_0_ROCMFPX"},
                        {kQ3_0_ROCMFPX, "Q3_0_ROCMFPX"},
                        {kQ2_0_ROCMFPX, "Q2_0_ROCMFPX"}};
    struct S { int rows, k, tokens; };
    const S shapes[] = {{16, 256, 1}, {1024, 256, 1}, {16, 256, 2}, {16, 256, 4},
                          {16, 256, 8}, {64, 256, 9},  {64, 256, 28}, {64, 256, 32},
                          {64, 256, 128}, {256, 512, 64}, {2048, 256, 256}};
    bool ok = true;
    clear_env("ROCMINFER_RDNA2_PREFILL_TILE");
    clear_env("ROCMINFER_RDNA2_NO_TILE2_PREFILL");
    for (const auto& ty : types) {
        for (const auto& sh : shapes)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens) && ok;
    }
    // Native Q4_K decode/prefill oracle (engine-internal type 150).
    for (const auto& sh : shapes)
        ok = run_native_q4k_case(sh.rows, sh.k, sh.tokens) && ok;
    // Exercise the tile2 short-prefill route (default) for the K-quants with tokens 9..32,
    // then verify the explicit fallback route selected by ROCMINFER_RDNA2_NO_TILE2_PREFILL=1.
    const T ktypes[] = {{kQ4_K, "Q4_K"}, {kQ5_K, "Q5_K"}, {kQ6_K, "Q6_K"}};
    const S tsp[] = {{64, 256, 9}, {64, 256, 28}, {64, 256, 32}, {1024, 512, 28}};
    for (const auto& ty : ktypes) {
        for (const auto& sh : tsp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "t2") && ok;
    }
    set_env("ROCMINFER_RDNA2_NO_TILE2_PREFILL", "1");
    for (const auto& ty : ktypes) {
        for (const auto& sh : tsp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "not2") && ok;
    }
    clear_env("ROCMINFER_RDNA2_NO_TILE2_PREFILL");
    // Explicit tile2 route (some shapes are otherwise steered to the small-M decode range).
    set_env("ROCMINFER_RDNA2_PREFILL_TILE", "tile2");
    for (const auto& ty : ktypes) {
        for (const auto& sh : tsp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "tile2") && ok;
    }
    clear_env("ROCMINFER_RDNA2_PREFILL_TILE");
    // MXFP4 multi-token prefill candidate (opt-in until benchmarked at M=12/16/28/32/64).
    set_env("ROCMINFER_RDNA2_MXFP4_PREFILL", "1");
    const S mxsp[] = {{64, 256, 12},  {64, 256, 16},  {64, 256, 28},
                       {64, 256, 32},  {64, 256, 64},  {256, 512, 28}};
    for (const auto& sh : mxsp)
        ok = run_case("MXFP4", kMXFP4, sh.rows, sh.k, sh.tokens, "mxpre") && ok;
    clear_env("ROCMINFER_RDNA2_MXFP4_PREFILL");
    // Explicit forced tile for another block-32 type verifies the generic block-32 branch.
    set_env("ROCMINFER_RDNA2_PREFILL_TILE", "64x128");
    ok = run_case("Q8_0", kQ8_0, 64, 256, 28, "f64") && ok;
    ok = run_case("MXFP4", kMXFP4, 64, 256, 28, "f64") && ok;
    clear_env("ROCMINFER_RDNA2_PREFILL_TILE");
    // K tails that are aligned to 32 but not to 64/128 (k=96/192/320) must still pass:
    // matmul_tile4s has no K tail, so dispatch must route unaligned K to the decode range.
    const T b32align[] = {{kQ4_0, "Q4_0"},   {kQ4_1, "Q4_1"},   {kQ5_0, "Q5_0"},
                             {kQ5_1, "Q5_1"},   {kQ8_0, "Q8_0"},   {kIQ4_NL, "IQ4_NL"},
                             {kMXFP4, "MXFP4"}};
    const S alignsp[] = {{64, 96, 1},  {64, 96, 9},  {64, 96, 28},
                           {64, 192, 9}, {64, 192, 64}, {64, 320, 33}};
    for (const auto& ty : b32align) {
        for (const auto& sh : alignsp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "k64") && ok;
    }
    const T densitypes[] = {{kF32, "F32"}, {kF16, "F16"}, {kBF16, "BF16"}};
    const S densesp[] = {{64, 96, 9}, {64, 96, 32}, {64, 192, 28}, {64, 320, 64}};
    for (const auto& ty : densitypes) {
        for (const auto& sh : densesp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "k64") && ok;
    }
    const T b64align[] = {{kQ2_0, "Q2_0"}};
    const S b64sp[] = {{64, 192, 9}, {64, 320, 28}};
    for (const auto& ty : b64align) {
        for (const auto& sh : b64sp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "k64") && ok;
    }
    const T b128align[] = {{kIQ2_XXS_128, "IQ2_XXS_128"}, {kIQ2_XS_128, "IQ2_XS_128"},
                             {kPQ2_0, "PQ2_0"},           {kPTQ1_0, "PTQ1_0"}};
    const S b128sp[] = {{64, 384, 9}, {64, 384, 64}};
    for (const auto& ty : b128align) {
        for (const auto& sh : b128sp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "k128") && ok;
    }
    // FP32 fallback route (block-256 tile kernels, ROCMINFER_RDNA2_NO_F16_DOT2=1) must still
    // pass the strict FP32 reference.
    set_env("ROCMINFER_RDNA2_NO_F16_DOT2", "1");
    const T b256types[] = {{kQ2_K, "Q2_K"},     {kQ3_K, "Q3_K"},     {kQ4_K, "Q4_K"},
                             {kQ5_K, "Q5_K"},   {kQ6_K, "Q6_K"},   {kIQ2_XXS, "IQ2_XXS"},
                             {kIQ2_XS, "IQ2_XS"}, {kIQ3_XXS, "IQ3_XXS"}, {kIQ3_S, "IQ3_S"},
                             {kIQ2_S, "IQ2_S"}, {kIQ4_XS, "IQ4_XS"}};
    const S f32sp[] = {{64, 256, 28}, {2048, 256, 256}};
    for (const auto& ty : b256types)
        for (const auto& sh : f32sp)
            ok = run_case(ty.name, ty.id, sh.rows, sh.k, sh.tokens, "f32") && ok;
    clear_env("ROCMINFER_RDNA2_NO_F16_DOT2");
    std::printf("%s\n", ok ? "matmul oracles PASS" : "matmul oracles FAIL");
    return ok ? 0 : 1;
}
