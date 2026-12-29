// Host (CPU) dot products over the stored GGUF block formats, for the CPU expert share.
//
// Portable C++ run on the host: the same stored block layout the device kernels decode,
// read directly from the weight planes (no repacking). Zen 3 (AVX2) is the current CPU
// target: the dots carry explicit AVX2 kernels behind a runtime dispatch (measured
// 4.8-10.6x over the scalar loops), with the scalar loops as the portable fallback.
// Host code in the ROCm tree.
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#include "ops/ggml_tables_host.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define ROCMINFER_HOST_X86 1
#else
#define ROCMINFER_HOST_X86 0
#endif

namespace rocminfer::ops::host {

inline float fp16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 31u;
    const std::uint32_t man = h & 1023u;
    std::uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // Subnormal half: normalize into an FP32.
            int e = -1;
            std::uint32_t m = man;
            do {
                ++e;
                m <<= 1;
            } while ((m & 1024u) == 0);
            bits = sign | std::uint32_t(127 - 15 - e) << 23 | (m & 1023u) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | (exp + 112u) << 23 | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// The 6-bit scale/min pair `j` (0..7) of the K-quant superblock scale area.
inline void scale_min_k4(const std::uint8_t* s, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// One 256-value Q4_K superblock (144 B) dotted with x[0..255].
inline float dot_q4_k(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    const float dmin = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* qs = blk + 16;
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int sc0, m0, sc1, m1;
        scale_min_k4(scales, 2 * j, sc0, m0);
        scale_min_k4(scales, 2 * j + 1, sc1, m1);
        const float d1 = d * float(sc0), mm1 = dmin * float(m0);
        const float d2 = d * float(sc1), mm2 = dmin * float(m1);
        const std::uint8_t* q = qs + 32 * j;
        for (int l = 0; l < 32; ++l) {
            acc += (d1 * float(q[l] & 0xF) - mm1) * x[64 * j + l];
            acc += (d2 * float(q[l] >> 4) - mm2) * x[64 * j + l + 32];
        }
    }
    return acc;
}

// One 256-value Q5_K superblock (176 B) dotted with x[0..255].
inline float dot_q5_k(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    const float dmin = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* qh = blk + 16;
    const std::uint8_t* ql = blk + 48;
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int sc0, m0, sc1, m1;
        scale_min_k4(scales, 2 * j, sc0, m0);
        scale_min_k4(scales, 2 * j + 1, sc1, m1);
        const float d1 = d * float(sc0), mm1 = dmin * float(m0);
        const float d2 = d * float(sc1), mm2 = dmin * float(m1);
        const int u1 = 1 << (2 * j), u2 = 2 << (2 * j);
        for (int l = 0; l < 32; ++l) {
            const int q = ql[32 * j + l];
            const int hi = qh[l];
            acc += (d1 * float((q & 0xF) + ((hi & u1) ? 16 : 0)) - mm1) * x[64 * j + l];
            acc += (d2 * float((q >> 4) + ((hi & u2) ? 16 : 0)) - mm2) * x[64 * j + l + 32];
        }
    }
    return acc;
}

// One 256-value Q6_K superblock (210 B) dotted with x[0..255].
inline float dot_q6_k(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[208] | (blk[209] << 8)));
    const std::uint8_t* ql = blk;
    const std::uint8_t* qh = blk + 128;
    const std::int8_t* scales = reinterpret_cast<const std::int8_t*>(blk + 192);
    float acc = 0.0f;
    for (int p = 0; p < 256; ++p) {
        const int ip = p >> 7;
        const int nib = (p & 64) ? (ql[64 * ip + (p & 63)] >> 4) : (ql[64 * ip + (p & 63)] & 15);
        const int hi = (qh[32 * ip + (p & 31)] >> (2 * ((p >> 5) & 3))) & 3;
        const int code = nib | (hi << 4);
        acc += d * float(scales[p >> 4]) * float(code - 32) * x[p];
    }
    return acc;
}

// One 32-value Q4_0 block (18 B: binary16 scale + 16 packed nibbles) dotted with x[0..31].
inline float dot_q4_0(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
        acc += d * float(int(blk[2 + j] & 0xF) - 8) * x[j];
        acc += d * float(int(blk[2 + j] >> 4) - 8) * x[j + 16];
    }
    return acc;
}

// One 32-value Q8_0 block (34 B: binary16 scale + 32 signed bytes) dotted with x[0..31].
inline float dot_q8_0(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    float acc = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const int v = blk[2 + j] < 128 ? int(blk[2 + j]) : int(blk[2 + j]) - 256;
        acc += d * float(v) * x[j];
    }
    return acc;
}

// One 32-value Q5_0 block (22 B: binary16 scale, 4 high-bit bytes, 16 packed nibbles).
inline float dot_q5_0(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    const std::uint8_t* qh = blk + 2;
    const std::uint8_t* ql = blk + 6;
    float acc = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const int nib = j < 16 ? (ql[j] & 0xF) : (ql[j - 16] >> 4);
        const int hi = (qh[j >> 3] >> (j & 7)) & 1;
        acc += d * float((nib | (hi << 4)) - 16) * x[j];
    }
    return acc;
}

// One 32-value Q5_1 block (24 B: binary16 scale and min, 4 high-bit bytes, 16 nibbles).
inline float dot_q5_1(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    const float m = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
    const std::uint8_t* qh = blk + 4;
    const std::uint8_t* ql = blk + 8;
    float acc = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const int nib = j < 16 ? (ql[j] & 0xF) : (ql[j - 16] >> 4);
        const int hi = (qh[j >> 3] >> (j & 7)) & 1;
        acc += (d * float(nib | (hi << 4)) + m) * x[j];
    }
    return acc;
}

// One 256-value Q3_K superblock (110 B: 32 mask bytes, 64 packed 2-bit bytes, 12
// six-bit scale bytes, binary16 d) dotted with x[0..255].
inline float dot_q3_k(const std::uint8_t* blk, const float* x) {
    const std::uint8_t* masks = blk;
    const std::uint8_t* qs = blk + 32;
    const std::uint8_t* scales = blk + 96;
    const float d = fp16_to_f32(std::uint16_t(blk[108] | (blk[109] << 8)));
    float acc = 0.0f;
    for (int group = 0; group < 16; ++group) {
        const int lo = (scales[group % 8] >> (group < 8 ? 0 : 4)) & 15;
        const int hi = (scales[8 + group % 4] >> (2 * (group / 4))) & 3;
        const float scale = d * float((lo | (hi << 4)) - 32);
        const int half = group / 8, chunk = (group % 8) / 2, lane = (group % 2) * 16;
        const std::uint8_t* packed = qs + half * 32 + lane;
        const std::uint8_t* high = masks + lane;
        const unsigned mask = 1u << (half * 4 + chunk);
        for (int i = 0; i < 16; ++i) {
            const int q = int((packed[i] >> (2 * chunk)) & 3) - ((high[i] & mask) ? 0 : 4);
            acc += scale * float(q) * x[group * 16 + i];
        }
    }
    return acc;
}

// The 16-entry non-linear IQ4_NL codebook (ggml's kvalues_iq4nl).
inline constexpr std::int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                 1, 13, 25, 38, 53, 69, 89, 113};

// E8M0 scale byte -> float (2^(e-127); e = 0 is the subnormal-exponent case).
// Defined outside the AVX2 region so the scalar MXFP4 paths are portable.
inline float e8m0_to_f32(unsigned e) {
    if (e == 0) return std::ldexp(1.0f, -127);
    const std::uint32_t bits = std::uint32_t(e) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// One 32-value IQ4_NL block (18 B: binary16 scale + 16 packed nibbles) dotted with x[0..31].
inline float dot_iq4_nl(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const int q = blk[2 + j];
        acc += d * float(kvalues_iq4nl[q & 15]) * x[j];
        acc += d * float(kvalues_iq4nl[q >> 4]) * x[j + 16];
    }
    return acc;
}

// --- AVX2 specializations of the dots (runtime-dispatched, same results up to
// floating-point association). The host build is baseline x86-64, so the vector paths
// carry their own target attribute instead of requiring -mavx2 globally.
#if ROCMINFER_HOST_X86 && (defined(__clang__) || defined(__GNUC__))
#define ROCMINFER_HOST_AVX2 __attribute__((target("avx2,fma")))
#else
#define ROCMINFER_HOST_AVX2
#endif

#if ROCMINFER_HOST_X86 && (defined(__clang__) || defined(__GNUC__))
inline bool host_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
#elif ROCMINFER_HOST_X86
inline bool host_has_avx2() { return false; }
#endif

#if ROCMINFER_HOST_X86
ROCMINFER_HOST_AVX2 inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// One 256-value Q4_K superblock, 8 outputs per step: (d*sc*q - dmin*mn) * x.
ROCMINFER_HOST_AVX2 inline float dot_q4_k_avx2(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    const float dmin = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* qs = blk + 16;
    const __m256i mask = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int j = 0; j < 4; ++j) {
        int sc0, m0, sc1, m1;
        scale_min_k4(scales, 2 * j, sc0, m0);
        scale_min_k4(scales, 2 * j + 1, sc1, m1);
        const __m256 d1 = _mm256_set1_ps(d * float(sc0));
        const __m256 mm1 = _mm256_set1_ps(dmin * float(m0));
        const __m256 d2 = _mm256_set1_ps(d * float(sc1));
        const __m256 mm2 = _mm256_set1_ps(dmin * float(m1));
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * j));
        const __m256i lo = _mm256_and_si256(qv, mask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
        const __m128i lo0 = _mm256_castsi256_si128(lo);
        const __m128i lo1 = _mm256_extracti128_si256(lo, 1);
        const __m128i hi0 = _mm256_castsi256_si128(hi);
        const __m128i hi1 = _mm256_extracti128_si256(hi, 1);
        for (int g = 0; g < 4; ++g) {
            const __m128i b8 = (g < 2) ? ((g == 0) ? lo0 : _mm_srli_si128(lo0, 8))
                                      : ((g == 2) ? lo1 : _mm_srli_si128(lo1, 8));
            const __m128i b8h = (g < 2) ? ((g == 0) ? hi0 : _mm_srli_si128(hi0, 8))
                                       : ((g == 2) ? hi1 : _mm_srli_si128(hi1, 8));
            const __m256 xl = _mm256_loadu_ps(x + 64 * j + 8 * g);
            const __m256 xh = _mm256_loadu_ps(x + 64 * j + 32 + 8 * g);
            const __m256 ql = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
            const __m256 qh = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8h));
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(ql, d1, mm1), xl, acc);
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(qh, d2, mm2), xh, acc);
        }
    }
    return hsum256_ps(acc);
}

// One 256-value Q5_K superblock with the high bit gathered from qh.
ROCMINFER_HOST_AVX2 inline float dot_q5_k_avx2(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
    const float dmin = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
    const std::uint8_t* scales = blk + 4;
    const std::uint8_t* qh = blk + 16;
    const std::uint8_t* ql = blk + 48;
    const __m256i mask = _mm256_set1_epi8(0x0F);
    const __m256i sixteen = _mm256_set1_epi32(16);
    __m256 acc = _mm256_setzero_ps();
    for (int j = 0; j < 4; ++j) {
        int sc0, m0, sc1, m1;
        scale_min_k4(scales, 2 * j, sc0, m0);
        scale_min_k4(scales, 2 * j + 1, sc1, m1);
        const __m256 d1 = _mm256_set1_ps(d * float(sc0));
        const __m256 mm1 = _mm256_set1_ps(dmin * float(m0));
        const __m256 d2 = _mm256_set1_ps(d * float(sc1));
        const __m256 mm2 = _mm256_set1_ps(dmin * float(m1));
        const __m256i u1 = _mm256_set1_epi32(1 << (2 * j));
        const __m256i u2 = _mm256_set1_epi32(2 << (2 * j));
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32 * j));
        const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
        const __m256i lo = _mm256_and_si256(qv, mask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
        const __m128i lo0 = _mm256_castsi256_si128(lo);
        const __m128i lo1 = _mm256_extracti128_si256(lo, 1);
        const __m128i hi0 = _mm256_castsi256_si128(hi);
        const __m128i hi1 = _mm256_extracti128_si256(hi, 1);
        const __m128i hh0 = _mm256_castsi256_si128(hv);
        const __m128i hh1 = _mm256_extracti128_si256(hv, 1);
        for (int g = 0; g < 4; ++g) {
            const __m128i b8 = (g < 2) ? ((g == 0) ? lo0 : _mm_srli_si128(lo0, 8))
                                      : ((g == 2) ? lo1 : _mm_srli_si128(lo1, 8));
            const __m128i b8h = (g < 2) ? ((g == 0) ? hi0 : _mm_srli_si128(hi0, 8))
                                       : ((g == 2) ? hi1 : _mm_srli_si128(hi1, 8));
            const __m128i h8 = (g < 2) ? ((g == 0) ? hh0 : _mm_srli_si128(hh0, 8))
                                      : ((g == 2) ? hh1 : _mm_srli_si128(hh1, 8));
            const __m256i hv32 = _mm256_cvtepu8_epi32(h8);
            const __m256 xl = _mm256_loadu_ps(x + 64 * j + 8 * g);
            const __m256 xh = _mm256_loadu_ps(x + 64 * j + 32 + 8 * g);
            __m256i qlo = _mm256_cvtepu8_epi32(b8);
            __m256i qhi = _mm256_cvtepu8_epi32(b8h);
            qlo = _mm256_add_epi32(
                qlo, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(hv32, u1), u1),
                                     sixteen));
            qhi = _mm256_add_epi32(
                qhi, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(hv32, u2), u2),
                                     sixteen));
            const __m256 qlf = _mm256_cvtepi32_ps(qlo);
            const __m256 qhf = _mm256_cvtepi32_ps(qhi);
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(qlf, d1, mm1), xl, acc);
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(qhf, d2, mm2), xh, acc);
        }
    }
    return hsum256_ps(acc);
}

// One 256-value Q6_K superblock: signed 6-bit codes, per-16 scales.
ROCMINFER_HOST_AVX2 inline float dot_q6_k_avx2(const std::uint8_t* blk, const float* x) {
    const float d = fp16_to_f32(std::uint16_t(blk[208] | (blk[209] << 8)));
    const std::uint8_t* ql = blk;
    const std::uint8_t* qh = blk + 128;
    const std::int8_t* scales = reinterpret_cast<const std::int8_t*>(blk + 192);
    const __m256i mask = _mm256_set1_epi32(0x0F);
    const __m256i three = _mm256_set1_epi32(3);
    const __m256i c32 = _mm256_set1_epi32(32);
    __m256 acc = _mm256_setzero_ps();
    for (int seg = 0; seg < 8; ++seg) {
        const int ip = seg >> 2;
        const int shift = 2 * (seg & 3);
        const bool high = (seg & 2) != 0;
        const std::uint8_t* qlp = ql + 64 * ip + 32 * (seg & 1);
        const std::uint8_t* qhp = qh + 32 * ip;
        for (int g = 0; g < 4; ++g) {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qlp + 8 * g));
            const __m128i h8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qhp + 8 * g));
            __m256i qv = _mm256_cvtepu8_epi32(q8);
            if (high) qv = _mm256_srli_epi32(qv, 4);
            qv = _mm256_and_si256(qv, mask);
            __m256i hv = _mm256_cvtepu8_epi32(h8);
            hv = _mm256_and_si256(_mm256_srli_epi32(hv, shift), three);
            qv = _mm256_sub_epi32(_mm256_or_si256(qv, _mm256_slli_epi32(hv, 4)), c32);
            const float sc = d * float(scales[2 * seg + (g >> 1)]);
            const __m256 xv = _mm256_loadu_ps(x + 32 * seg + 8 * g);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(qv), _mm256_set1_ps(sc)),
                                 xv, acc);
        }
    }
    return hsum256_ps(acc);
}
// One 32-value Q4_0 block, 8 values per step: (q - 8) * d * x.
ROCMINFER_HOST_AVX2 inline float dot_q4_0_avx2(const std::uint8_t* blk, const float* x) {
    const __m256 d = _mm256_set1_ps(fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8))));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m256i eight = _mm256_set1_epi32(8);
    const __m256i q0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight);
    const __m256i q1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), eight);
    const __m256i q2 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight);
    const __m256i q3 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), eight);
    __m256 acc = _mm256_setzero_ps();
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q0), d), _mm256_loadu_ps(x), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q1), d), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q2), d), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q3), d), _mm256_loadu_ps(x + 24), acc);
    return hsum256_ps(acc);
}

// One 32-value Q8_0 block, 8 values per step: d * signed byte * x.
ROCMINFER_HOST_AVX2 inline float dot_q8_0_avx2(const std::uint8_t* blk, const float* x) {
    const __m256 d = _mm256_set1_ps(fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8))));
    const std::uint8_t* q = blk + 2;
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < 4; ++g) {
        const __m256 qv = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8 * g))));
        acc = _mm256_fmadd_ps(_mm256_mul_ps(qv, d), _mm256_loadu_ps(x + 8 * g), acc);
    }
    return hsum256_ps(acc);
}

// One 32-value Q5_0 block, 8 values per step: ((nibble | high<<4) - 16) * d * x.
ROCMINFER_HOST_AVX2 inline float dot_q5_0_avx2(const std::uint8_t* blk, const float* x) {
    const __m256 d = _mm256_set1_ps(fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8))));
    const std::uint32_t bits = std::uint32_t(blk[2]) | (std::uint32_t(blk[3]) << 8) |
                               (std::uint32_t(blk[4]) << 16) | (std::uint32_t(blk[5]) << 24);
    const __m256i bitsvec = _mm256_set1_epi32(static_cast<int>(bits));
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i sixteen = _mm256_set1_epi32(16);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < 4; ++g) {
        __m128i b8 = g < 2 ? lo : hi;
        if (g & 1) b8 = _mm_srli_si128(b8, 8);
        __m256i q = _mm256_cvtepu8_epi32(b8);
        const __m256i shift = _mm256_add_epi32(lanes, _mm256_set1_epi32(g * 8));
        q = _mm256_or_si256(
            q, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bitsvec, shift), one), 4));
        q = _mm256_sub_epi32(q, sixteen);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q), d),
                             _mm256_loadu_ps(x + 8 * g), acc);
    }
    return hsum256_ps(acc);
}

// One 32-value Q5_1 block, 8 values per step: (d * (nibble | high<<4) + min) * x.
ROCMINFER_HOST_AVX2 inline float dot_q5_1_avx2(const std::uint8_t* blk, const float* x) {
    const __m256 d = _mm256_set1_ps(fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8))));
    const __m256 m = _mm256_set1_ps(fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8))));
    const std::uint32_t bits = std::uint32_t(blk[4]) | (std::uint32_t(blk[5]) << 8) |
                               (std::uint32_t(blk[6]) << 16) | (std::uint32_t(blk[7]) << 24);
    const __m256i bitsvec = _mm256_set1_epi32(static_cast<int>(bits));
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i one = _mm256_set1_epi32(1);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < 4; ++g) {
        __m128i b8 = g < 2 ? lo : hi;
        if (g & 1) b8 = _mm_srli_si128(b8, 8);
        __m256i q = _mm256_cvtepu8_epi32(b8);
        const __m256i shift = _mm256_add_epi32(lanes, _mm256_set1_epi32(g * 8));
        q = _mm256_or_si256(
            q, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bitsvec, shift), one), 4));
        const __m256 w = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q), d), m);
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + 8 * g), acc);
    }
    return hsum256_ps(acc);
}

// One 256-value Q3_K superblock: 16 groups of 16 values, 8 per vector step.
ROCMINFER_HOST_AVX2 inline float dot_q3_k_avx2(const std::uint8_t* blk, const float* x) {
    const std::uint8_t* masks = blk;
    const std::uint8_t* qs = blk + 32;
    const std::uint8_t* scales = blk + 96;
    const float d = fp16_to_f32(std::uint16_t(blk[108] | (blk[109] << 8)));
    const __m256i three = _mm256_set1_epi32(3);
    const __m256i four = _mm256_set1_epi32(4);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();
    for (int group = 0; group < 16; ++group) {
        const int lo = (scales[group % 8] >> (group < 8 ? 0 : 4)) & 15;
        const int hi = (scales[8 + group % 4] >> (2 * (group / 4))) & 3;
        const __m256 vs = _mm256_set1_ps(d * float((lo | (hi << 4)) - 32));
        const int half = group / 8, chunk = (group % 8) / 2, lane = (group % 2) * 16;
        const std::uint8_t* packed = qs + half * 32 + lane;
        const std::uint8_t* high = masks + lane;
        const __m256i shift = _mm256_set1_epi32(2 * chunk);
        const __m256i mask = _mm256_set1_epi32(1 << (half * 4 + chunk));
        for (int g = 0; g < 2; ++g) {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed + 8 * g));
            const __m128i h8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(high + 8 * g));
            __m256i qv = _mm256_and_si256(_mm256_srlv_epi32(_mm256_cvtepu8_epi32(q8), shift), three);
            const __m256i hv = _mm256_and_si256(_mm256_cvtepu8_epi32(h8), mask);
            qv = _mm256_sub_epi32(
                qv, _mm256_and_si256(_mm256_cmpeq_epi32(hv, zero), four));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(qv), vs),
                                 _mm256_loadu_ps(x + group * 16 + 8 * g), acc);
        }
    }
    return hsum256_ps(acc);
}

// One 32-value IQ4_NL block, 8 values per step: codebook lookup, then d * x.
ROCMINFER_HOST_AVX2 inline float dot_iq4_nl_avx2(const std::uint8_t* blk, const float* x) {
    const __m128i table = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25,
                                       38, 53, 69, 89, 113);
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(raw, mask));
    const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    const __m256 d = _mm256_set1_ps(fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8))));
    const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
    const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
    const __m256 v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
    const __m256 v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
    __m256 acc = _mm256_setzero_ps();
    acc = _mm256_fmadd_ps(_mm256_mul_ps(v0, d), _mm256_loadu_ps(x), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(v1, d), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(v2, d), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(v3, d), _mm256_loadu_ps(x + 24), acc);
    return hsum256_ps(acc);
}

// 8 E2M1 codes -> floats through the 16-entry value table (two 8-entry vpermps halves).
ROCMINFER_HOST_AVX2 inline __m256 e2m1_lookup8(__m256i code, __m256 t0, __m256 t1) {
    const __m256i idx = _mm256_and_si256(code, _mm256_set1_epi32(7));
    const __m256i neg = _mm256_cmpgt_epi32(code, _mm256_set1_epi32(7));
    return _mm256_blendv_ps(_mm256_permutevar8x32_ps(t0, idx),
                           _mm256_permutevar8x32_ps(t1, idx), _mm256_castsi256_ps(neg));
}


// One 32-value MXFP4 block, 8 values per step: nibble->E2M1 table lookup plus FMA,
// accumulated into a caller vector so a whole row pays one horizontal sum.
ROCMINFER_HOST_AVX2 inline __m256 dot_mxfp4_avx2_acc(const std::uint8_t* blk, const float* x,
                                                 __m256 acc) {
    const __m256 d = _mm256_set1_ps(e8m0_to_f32(blk[0]));
    const __m256 t0 = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m256 t1 = _mm256_setr_ps(-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
    const __m128i qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    __m256 vsum = _mm256_setzero_ps();
    for (int g = 0; g < 2; ++g) {
        const __m128i b8 = g == 0 ? qv : _mm_srli_si128(qv, 8);
        const __m256i b = _mm256_cvtepu8_epi32(b8);
        const __m256i lo = _mm256_and_si256(b, _mm256_set1_epi32(0x0F));
        const __m256i hi = _mm256_srli_epi32(b, 4);
        vsum = _mm256_fmadd_ps(e2m1_lookup8(lo, t0, t1), _mm256_loadu_ps(x + 8 * g), vsum);
        vsum = _mm256_fmadd_ps(e2m1_lookup8(hi, t0, t1), _mm256_loadu_ps(x + 16 + 8 * g), vsum);
    }
    return _mm256_fmadd_ps(vsum, d, acc);
}

ROCMINFER_HOST_AVX2 inline float dot_mxfp4_avx2(const std::uint8_t* blk, const float* x) {
    return hsum256_ps(dot_mxfp4_avx2_acc(blk, x, _mm256_setzero_ps()));
}

// Whole row of MXFP4 blocks with one horizontal sum.
ROCMINFER_HOST_AVX2 inline float dot_mxfp4_row_avx2(const std::uint8_t* row, const float* x,
                                                int blocks) {
    __m256 vacc = _mm256_setzero_ps();
    for (int b = 0; b < blocks; ++b)
        vacc = dot_mxfp4_avx2_acc(row + std::size_t(b) * 17, x + 32 * b, vacc);
    return hsum256_ps(vacc);
}
#endif // ROCMINFER_HOST_X86

// Exact E2M1 value of a 4-bit MXFP4/NVFP4 code (code 8 is -0).
inline float e2m1_value(unsigned n) {
    const unsigned e = (n >> 1) & 3u, m = n & 1u;
    const float a = e == 0 ? (m != 0 ? 0.5f : 0.0f)
                          : std::ldexp(1.0f + 0.5f * float(m), int(e) - 1);
    return (n & 8u) != 0 ? -a : a;
}

// One 32-value MXFP4 block (17 B: E8M0 scale byte + 16 packed nibbles) dotted with x[0..31].
inline float dot_mxfp4(const std::uint8_t* blk, const float* x) {
    const float d = e8m0_to_f32(blk[0]);
    const std::uint8_t* qs = blk + 1;
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const unsigned q = qs[j];
        acc += e2m1_value(q & 15) * x[j];
        acc += e2m1_value(q >> 4) * x[j + 16];
    }
    return acc * d;
}

// Dot of one stored row of `type` with the activation row x (k values). Unsupported
// formats return 0 and `handled` false so callers can fall back explicitly.
inline bool dot_stored_row(std::uint32_t type, const std::uint8_t* row, const float* x,
                           int k, float& out) {
    out = 0.0f;
    int block_elems = 0;
    int block_bytes = 0;
    float (*fn)(const std::uint8_t*, const float*) = nullptr;
    switch (type) {
    case 2: // Q4_0
        block_elems = 32;
        block_bytes = 18;
        fn = &dot_q4_0;
        break;
    case 6: // Q5_0
        block_elems = 32;
        block_bytes = 22;
        fn = &dot_q5_0;
        break;
    case 7: // Q5_1
        block_elems = 32;
        block_bytes = 24;
        fn = &dot_q5_1;
        break;
    case 8: // Q8_0
        block_elems = 32;
        block_bytes = 34;
        fn = &dot_q8_0;
        break;
    case 11: // Q3_K
        block_elems = 256;
        block_bytes = 110;
        fn = &dot_q3_k;
        break;
    case 12: // Q4_K
        block_elems = 256;
        block_bytes = 144;
        fn = &dot_q4_k;
        break;
    case 13: // Q5_K
        block_elems = 256;
        block_bytes = 176;
        fn = &dot_q5_k;
        break;
    case 14: // Q6_K
        block_elems = 256;
        block_bytes = 210;
        fn = &dot_q6_k;
        break;
    case 20: // IQ4_NL
        block_elems = 32;
        block_bytes = 18;
        fn = &dot_iq4_nl;
        break;
    case 39: // MXFP4
        block_elems = 32;
        block_bytes = 17;
        fn = &dot_mxfp4;
        break;
    default:
        return false;
    }
    if (block_elems == 0 || (k % block_elems) != 0) return false;
    float acc = 0.0f;
#if ROCMINFER_HOST_X86
    if (type == 39 && host_has_avx2()) {
        out = dot_mxfp4_row_avx2(row, x, k / block_elems);
        return true;
    }
    if (host_has_avx2()) {
        float (*avx2_fn)(const std::uint8_t*, const float*) = nullptr;
        switch (type) {
        case 2: avx2_fn = &dot_q4_0_avx2; break;
        case 6: avx2_fn = &dot_q5_0_avx2; break;
        case 7: avx2_fn = &dot_q5_1_avx2; break;
        case 8: avx2_fn = &dot_q8_0_avx2; break;
        case 11: avx2_fn = &dot_q3_k_avx2; break;
        case 12: avx2_fn = &dot_q4_k_avx2; break;
        case 13: avx2_fn = &dot_q5_k_avx2; break;
        case 14: avx2_fn = &dot_q6_k_avx2; break;
        case 20: avx2_fn = &dot_iq4_nl_avx2; break;
        default: break;
        }
        if (avx2_fn) {
            for (int b = 0; b < k / block_elems; ++b)
                acc += avx2_fn(row + std::size_t(b) * block_bytes, x + block_elems * b);
            out = acc;
            return true;
        }
    }
#endif
    for (int b = 0; b < k / block_elems; ++b)
        acc += fn(row + std::size_t(b) * block_bytes, x + block_elems * b);
    out = acc;
    return true;
}

// Block elements of a supported stored format (0 when unsupported).
inline int stored_block_elems(std::uint32_t type) {
    switch (type) {
    case 2: case 3: case 6: case 7: case 8: case 20: return 32; // Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / IQ4_NL
    case 10: case 11: case 12: case 13: case 14: return 256;     // Q2_K / Q3_K / Q4_K / Q5_K / Q6_K
    case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29: return 256; // IQ2_XXS/XS, IQ3_XXS/S, IQ1_S, IQ2_S, IQ4_XS, IQ1_M
    case 40: return 64;                                // NVFP4
    case 34: case 35: return 256;                       // TQ1_0 / TQ2_0
    case 41: case 142: case 143: case 145: return 128;  // Q1_0 / PQ2_0 / PTQ1_0 / PQ2_0M
    case 42: case 144: return 64;                       // Q2_0 / PQ1_0
    case 39: return 32;                                // MXFP4
    default: return 0;
    }
}

// Block bytes of a supported stored format (0 when unsupported).
inline int stored_block_bytes(std::uint32_t type) {
    switch (type) {
    case 2: return 18;   // Q4_0
    case 3: return 20;   // Q4_1
    case 6: return 22;   // Q5_0
    case 7: return 24;   // Q5_1
    case 8: return 34;   // Q8_0
    case 10: return 84;  // Q2_K
    case 11: return 110; // Q3_K
    case 12: return 144; // Q4_K
    case 13: return 176; // Q5_K
    case 14: return 210; // Q6_K
    case 16: return 66;  // IQ2_XXS
    case 17: return 74;  // IQ2_XS
    case 18: return 98;  // IQ3_XXS
    case 19: return 50;  // IQ1_S
    case 21: return 110; // IQ3_S
    case 22: return 82;  // IQ2_S
    case 23: return 136; // IQ4_XS
    case 29: return 56;  // IQ1_M
    case 40: return 36;  // NVFP4
    case 20: return 18;  // IQ4_NL
    case 34: return 54;  // TQ1_0
    case 35: return 66;  // TQ2_0
    case 41: return 18;  // Q1_0
    case 42: return 18;  // Q2_0
    case 142: return 34; // PQ2_0
    case 143: return 28; // PTQ1_0
    case 144: return 10; // PQ1_0
    case 145: return 36; // PQ2_0M
    case 39: return 17;  // MXFP4
    default: return 0;
    }
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

// Defined below (after dequant_block_host); forward-declared for the MoE helpers.
inline bool dequant_row_host(std::uint32_t type, const std::uint8_t* row, int row_elems,
                             float* out);

// Dot one stored row with x, falling back to dequantize+dot for formats without a
// registered dot kernel. False only when neither path supports the format (callers
// must not silently treat the row as zero).
inline bool dot_row_or_dequant(std::uint32_t type, const std::uint8_t* row, const float* x,
                               int k, float& out) {
    if (dot_stored_row(type, row, x, k, out)) return true;
    std::vector<float> w(static_cast<std::size_t>(k));
    if (!dequant_row_host(type, row, k, w.data())) return false;
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) acc += w[static_cast<std::size_t>(i)] * x[i];
    out = acc;
    return true;
}

// Routed SwiGLU expert FFN on the host, reading the stored expert planes directly (no
// repacking). Gate/up row i of expert e is gate_up[e*gu_stride + i*gu_row_bytes]; rows
// [0, inter) are the gate and [inter, 2*inter) the up projection. Down row h is
// down[e*d_stride + h*d_row_bytes] over the `inter` activations. Route tables use the
// engine layout ids/coeffs[j*tokens + t]; ids < 0 are skipped and every destination row is
// written (accumulated with the route coefficient). Returns false on an unsupported
// format or geometry.
inline bool moe_swiglu_host(std::uint32_t gu_type, const std::uint8_t* gate_up,
                            std::uint64_t gu_expert_stride, std::uint32_t d_type,
                            const std::uint8_t* down, std::uint64_t d_expert_stride,
                            const std::int32_t* ids, const float* coeffs, const float* x,
                            int tokens, int hidden, int inter, int topk, float* out) {
    const int gu_be = stored_block_elems(gu_type);
    const int d_be = stored_block_elems(d_type);
    const int gu_bb = stored_block_bytes(gu_type);
    const int d_bb = stored_block_bytes(d_type);
    if (gu_be == 0 || d_be == 0 || (hidden % gu_be) != 0 || (inter % gu_be) != 0 ||
        (inter % d_be) != 0)
        return false;
    const std::uint64_t gu_row = std::uint64_t(hidden / gu_be) * std::uint64_t(gu_bb);
    const std::uint64_t d_row = std::uint64_t(inter / d_be) * std::uint64_t(d_bb);
    std::vector<float> act(static_cast<std::size_t>(inter));
    for (int t = 0; t < tokens; ++t) {
        float* dst = out + std::size_t(t) * hidden;
        for (int h = 0; h < hidden; ++h) dst[h] = 0.0f;
        const float* xt = x + std::size_t(t) * hidden;
        for (int j = 0; j < topk; ++j) {
            const int e = ids[std::size_t(j) * tokens + t];
            if (e < 0) continue;
            const float coeff = coeffs[std::size_t(j) * tokens + t];
            const std::uint8_t* gu = gate_up + std::uint64_t(e) * gu_expert_stride;
            const std::uint8_t* dn = down + std::uint64_t(e) * d_expert_stride;
            for (int i = 0; i < inter; ++i) {
                float g = 0.0f, u = 0.0f;
                if (!dot_row_or_dequant(gu_type, gu + std::uint64_t(i) * gu_row, xt, hidden, g) ||
                    !dot_row_or_dequant(gu_type, gu + std::uint64_t(inter + i) * gu_row, xt,
                                        hidden, u))
                    return false;
                act[std::size_t(i)] = silu(g) * u;
            }
            for (int h = 0; h < hidden; ++h) {
                float y = 0.0f;
                if (!dot_row_or_dequant(d_type, dn + std::uint64_t(h) * d_row, act.data(), inter,
                                        y))
                    return false;
                dst[h] += coeff * y;
            }
        }
    }
    return true;
}

// One routed expert over its routes: token_ids[r] selects the x row, coeffs[r] scales the
// contribution. out rows are accumulated (the caller zeroes them), act is `inter` floats of
// caller-owned scratch so a worker thread reuses it across routes. Returns false on an
// unsupported format or geometry.
inline bool moe_swiglu_host_expert(std::uint32_t gu_type, const std::uint8_t* gate,
                                   const std::uint8_t* up, std::uint32_t d_type,
                                   const std::uint8_t* down, const std::int32_t* token_ids,
                                   const float* coeffs, int n_routes, const float* x,
                                   int hidden, int inter, float* out, float* act) {
    const int gu_be = stored_block_elems(gu_type);
    const int d_be = stored_block_elems(d_type);
    const int gu_bb = stored_block_bytes(gu_type);
    const int d_bb = stored_block_bytes(d_type);
    if (gu_be == 0 || d_be == 0 || (hidden % gu_be) != 0 || (inter % gu_be) != 0 ||
        (inter % d_be) != 0)
        return false;
    const std::uint64_t gu_row = std::uint64_t(hidden / gu_be) * std::uint64_t(gu_bb);
    const std::uint64_t d_row = std::uint64_t(inter / d_be) * std::uint64_t(d_bb);
    for (int r = 0; r < n_routes; ++r) {
        const int t = token_ids[r];
        if (t < 0) continue;
        const float coeff = coeffs[r];
        const float* xt = x + std::size_t(t) * hidden;
        for (int i = 0; i < inter; ++i) {
            float g = 0.0f, u = 0.0f;
            if (!dot_row_or_dequant(gu_type, gate + std::uint64_t(i) * gu_row, xt, hidden, g) ||
                !dot_row_or_dequant(gu_type, up + std::uint64_t(i) * gu_row, xt, hidden, u))
                return false;
            act[i] = silu(g) * u;
        }
        float* dst = out + std::size_t(t) * hidden;
        for (int h = 0; h < hidden; ++h) {
            float y = 0.0f;
            if (!dot_row_or_dequant(d_type, down + std::uint64_t(h) * d_row, act,
                                        inter, y))
                return false;
            dst[h] += coeff * y;
        }
    }
    return true;
}

// Dequantize one stored block into a float array (up to 32 values).
// Returns the number of values written (block_elems), or 0 if unsupported.
inline int dequant_block_host(std::uint32_t type, const std::uint8_t* blk, float* out) {
    switch (type) {
    case 1: // F16
        out[0] = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
        return 1;
    case 30: // BF16
        {   std::uint32_t bits = std::uint32_t(blk[1]) << 24 | std::uint32_t(blk[0]) << 16;
            std::memcpy(out, &bits, 4); // bf16 → f32 by zero-extending mantissa
            out[0] *= 1.0f; // normalize denormals
            // Actually need proper bf16→f32: the bits are sign(1) exp(8) man(7) → f32 sign(1) exp(8) man(23)
            // BF16 is just the top 16 bits of F32, so: f32_bits = bf16 << 16
            std::uint32_t f32_bits = (std::uint32_t(blk[1]) << 24) | (std::uint32_t(blk[0]) << 16);
            std::memcpy(&out[0], &f32_bits, 4);
        }
        return 1;
    case 2: // Q4_0 (32 values, 18 bytes)
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 16; ++j) {
                out[j]      = d * float(int(blk[2 + j] & 0xF) - 8);
                out[j + 16] = d * float(int(blk[2 + j] >> 4) - 8);
            }
        }
        return 32;
    case 8: // Q8_0 (32 values, 34 bytes)
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 32; ++j) {
                const int v = blk[2 + j] < 128 ? int(blk[2 + j]) : int(blk[2 + j]) - 256;
                out[j] = d * float(v);
            }
        }
        return 32;
    case 6: // Q5_0 (32 values, 22 bytes)
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const std::uint8_t* qh = blk + 2;
            const std::uint8_t* ql = blk + 6;
            for (int j = 0; j < 32; ++j) {
                const int nib = j < 16 ? (ql[j] & 0xF) : (ql[j - 16] >> 4);
                const int hi = (qh[j >> 3] >> (j & 7)) & 1;
                out[j] = d * float((nib | (hi << 4)) - 16);
            }
        }
        return 32;
    case 12: // Q4_K (256 values, 144 bytes)
        {   // Layout mirrors dot_q4_k (verified vs upstream gguf-py): pairs of
            // 32-element sub-blocks share 32 packed bytes — low nibbles are the
            // first sub-block's elements, high nibbles the second's; value is
            // d*sc*q - dmin*mn (NOT d*sc*(q-8) + dmin*mn).
            const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const float dmin = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* qs = blk + 16; // 128 bytes of packed 4-bit weights
            for (int j = 0; j < 4; ++j) {
                int sc0, m0, sc1, m1;
                scale_min_k4(scales, 2 * j, sc0, m0);
                scale_min_k4(scales, 2 * j + 1, sc1, m1);
                const float d1 = d * float(sc0), mm1 = dmin * float(m0);
                const float d2 = d * float(sc1), mm2 = dmin * float(m1);
                const std::uint8_t* q = qs + 32 * j;
                for (int l = 0; l < 32; ++l) {
                    out[64 * j + l] = d1 * float(q[l] & 0xF) - mm1;
                    out[64 * j + l + 32] = d2 * float(q[l] >> 4) - mm2;
                }
            }
        }
        return 256;
    case 14: // Q6_K (256 values, 210 bytes)
        {   // Layout mirrors dot_q6_k (verified vs upstream gguf-py): ql[128]
            // at 0, qh[64] at 128, scales[16] int8 at 192, d (f16) at 208.
            const float d = fp16_to_f32(std::uint16_t(blk[208] | (blk[209] << 8)));
            const std::uint8_t* ql = blk;        // 128 bytes low nibbles
            const std::uint8_t* qh = blk + 128;  // 64 bytes high 2 bits/elem
            const std::int8_t* scales = reinterpret_cast<const std::int8_t*>(blk + 192); // 16 bytes
            for (int p = 0; p < 256; ++p) {
                const int ip = p >> 7;
                const int nib = (p & 64) ? (ql[64 * ip + (p & 63)] >> 4) : (ql[64 * ip + (p & 63)] & 15);
                const int hi = (qh[32 * ip + (p & 31)] >> (2 * ((p >> 5) & 3))) & 3;
                out[p] = d * float(scales[p >> 4]) * float((nib | (hi << 4)) - 32);
            }
        }
        return 256;
    case 13: // Q5_K (256 values, 176 bytes)
        {   // Layout mirrors dot_q5_k (verified vs upstream gguf-py): qh[l]
            // holds bit 2j for element 64j+l and bit 2j+1 for 64j+l+32.
            const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const float dmin = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* qh = blk + 16;   // 32 bytes high bits
            const std::uint8_t* ql = blk + 48;   // 128 bytes packed nibbles
            for (int j = 0; j < 4; ++j) {
                int sc0, m0, sc1, m1;
                scale_min_k4(scales, 2 * j, sc0, m0);
                scale_min_k4(scales, 2 * j + 1, sc1, m1);
                const float d1 = d * float(sc0), mm1 = dmin * float(m0);
                const float d2 = d * float(sc1), mm2 = dmin * float(m1);
                const int u1 = 1 << (2 * j), u2 = 2 << (2 * j);
                for (int l = 0; l < 32; ++l) {
                    const int q = ql[32 * j + l];
                    const int hi = qh[l];
                    out[64 * j + l] = d1 * float((q & 0xF) + ((hi & u1) ? 16 : 0)) - mm1;
                    out[64 * j + l + 32] = d2 * float((q >> 4) + ((hi & u2) ? 16 : 0)) - mm2;
                }
            }
        }
        return 256;
    case 7: // Q5_1 (32 values, 24 bytes): mirrors dot_q5_1
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const float m = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
            const std::uint8_t* qh = blk + 4;
            const std::uint8_t* ql = blk + 8;
            for (int j = 0; j < 32; ++j) {
                const int nib = j < 16 ? (ql[j] & 0xF) : (ql[j - 16] >> 4);
                const int hi = (qh[j >> 3] >> (j & 7)) & 1;
                out[j] = d * float(nib | (hi << 4)) + m;
            }
        }
        return 32;
    case 11: // Q3_K (256 values, 110 bytes): mirrors dot_q3_k
        {   const std::uint8_t* masks = blk;
            const std::uint8_t* qs = blk + 32;
            const std::uint8_t* scales = blk + 96;
            const float d = fp16_to_f32(std::uint16_t(blk[108] | (blk[109] << 8)));
            for (int group = 0; group < 16; ++group) {
                const int lo = (scales[group % 8] >> (group < 8 ? 0 : 4)) & 15;
                const int hi = (scales[8 + group % 4] >> (2 * (group / 4))) & 3;
                const float scale = d * float((lo | (hi << 4)) - 32);
                const int half = group / 8, chunk = (group % 8) / 2, lane = (group % 2) * 16;
                const std::uint8_t* packed = qs + half * 32 + lane;
                const std::uint8_t* high = masks + lane;
                const unsigned mask = 1u << (half * 4 + chunk);
                for (int i = 0; i < 16; ++i) {
                    const int q = int((packed[i] >> (2 * chunk)) & 3) - ((high[i] & mask) ? 0 : 4);
                    out[group * 16 + i] = scale * float(q);
                }
            }
        }
        return 256;
    case 20: // IQ4_NL (32 values, 18 bytes): mirrors dot_iq4_nl
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 16; ++j) {
                const int q = blk[2 + j];
                out[j] = d * float(kvalues_iq4nl[q & 15]);
                out[j + 16] = d * float(kvalues_iq4nl[q >> 4]);
            }
        }
        return 32;
    case 39: // MXFP4 (32 values, 17 bytes): mirrors dot_mxfp4
        {   const float d = e8m0_to_f32(blk[0]);
            const std::uint8_t* qs = blk + 1;
            for (int j = 0; j < 16; ++j) {
                const unsigned q = qs[j];
                out[j] = d * e2m1_value(q & 15);
                out[j + 16] = d * e2m1_value(q >> 4);
            }
        }
        return 32;
    case 3: // Q4_1 (32 values, 20 bytes): mirrors HIP decode32
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const float m = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
            for (int j = 0; j < 16; ++j) {
                const int q = blk[4 + j];
                out[j] = float(q & 15) * d + m;
                out[j + 16] = float(q >> 4) * d + m;
            }
        }
        return 32;
    case 10: // Q2_K (256 values, 84 bytes): mirrors HIP decode_value_256
        {   const float d = fp16_to_f32(std::uint16_t(blk[80] | (blk[81] << 8)));
            const float dmin = fp16_to_f32(std::uint16_t(blk[82] | (blk[83] << 8)));
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31, h = s >> 2, jj = s & 3;
                const int code = (int(blk[16 + 32 * h + v]) >> (2 * jj)) & 3;
                const unsigned sc = blk[2 * s + (v >> 4)];
                out[j] = d * float(sc & 15u) * float(code) - dmin * float(sc >> 4);
            }
        }
        return 256;
    case 23: // IQ4_XS (256 values, 136 bytes): mirrors HIP decode_value_256
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const unsigned sh = unsigned(blk[2]) | (unsigned(blk[3]) << 8);
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31;
                const unsigned ls =
                    ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
                    (((sh >> (2 * s)) & 3u) << 4);
                const std::uint8_t q = blk[8 + 16 * s + (v & 15)];
                const int code = (v < 16) ? int(q & 15u) : int(q >> 4);
                out[j] = d * float(int(ls) - 32) * float(kvalues_iq4nl[code]);
            }
        }
        return 256;
    case 19: // IQ1_S (256 values, 50 bytes): mirrors HIP decode_value_256
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31, l = v >> 3, jj = v & 7;
                const unsigned qh = unsigned(blk[34 + 2 * s]) | (unsigned(blk[35 + 2 * s]) << 8);
                const unsigned idx = unsigned(blk[2 + 4 * s + l]) |
                                     (((qh >> (3 * l)) & 7u) << 8);
                const std::uint32_t grid = ggml::kIq1sGridGpu[idx];
                const int code = (jj < 4) ? int((grid >> (8 * jj)) & 0xFu)
                                          : int((grid >> (8 * (jj - 4) + 4)) & 0xFu);
                const float factor = d * float(2 * ((qh >> 12) & 7u) + 1u);
                const float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
                out[j] = factor * (float(code) + delta);
            }
        }
        return 256;
    case 22: // IQ2_S (256 values, 82 bytes): mirrors HIP decode_value_256
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31, l = v >> 3, jj = v & 7;
                const unsigned qh = blk[66 + s];
                const unsigned idx = unsigned(blk[2 + 4 * s + l]) |
                                     ((qh << (8 - 2 * l)) & 0x300u);
                const std::uint64_t grid = ggml::kIq2sGrid[idx];
                const int gv = int((grid >> (8 * jj)) & 0xFFu);
                const int sign = (int(blk[34 + 4 * s + l]) >> jj) & 1;
                const unsigned sc = blk[74 + s];
                const float factor = d * (0.5f + float(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
                out[j] = factor * float(gv) * (sign ? -1.0f : 1.0f);
            }
        }
        return 256;
    case 18: // IQ3_XXS (256 values, 98 bytes): mirrors HIP decode_value_256
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31, l = v >> 3, g = (v >> 2) & 1, jj = v & 3;
                const std::uint32_t aux = std::uint32_t(blk[66 + 4 * s]) |
                    (std::uint32_t(blk[67 + 4 * s]) << 8) |
                    (std::uint32_t(blk[68 + 4 * s]) << 16) |
                    (std::uint32_t(blk[69 + 4 * s]) << 24);
                const int gi = blk[2 + 8 * s + 2 * l + g];
                const int gv = int((ggml::kIq3xxsGrid[gi] >> (8 * jj)) & 0xFFu);
                const unsigned signs = ggml::kSignsIq2xs[(aux >> (7 * l)) & 127u];
                const bool neg = ((signs >> (4 * g + jj)) & 1u) != 0;
                const float factor = d * (0.5f + float(aux >> 28)) * 0.5f;
                out[j] = factor * float(gv) * (neg ? -1.0f : 1.0f);
            }
        }
        return 256;
    case 21: // IQ3_S (256 values, 110 bytes): mirrors HIP decode_value_256
        {   const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31, g = v >> 2, jj = v & 3;
                const unsigned qh = blk[66 + s];
                const unsigned idx = unsigned(blk[2 + 8 * s + g]) |
                                     (((qh >> g) & 1u) << 8);
                const int gv = int((ggml::kIq3sGrid[idx] >> (8 * jj)) & 0xFFu);
                const int sign = (int(blk[74 + 4 * s + (v >> 3)]) >> (v & 7)) & 1;
                const int sc = (int(blk[106 + (s >> 1)]) >> (4 * (s & 1))) & 15;
                out[j] = d * float(1 + 2 * sc) * float(gv) * (sign ? -1.0f : 1.0f);
            }
        }
        return 256;
    case 16: // IQ2_XXS (256 values, 66 bytes): per-element form of HIP decode256
        {   const float d0 = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 256; ++j) {
                const int ib = j >> 5, il = (j >> 3) & 3, jj = j & 7;
                const std::uint8_t* q2 = blk + 2 + 8 * ib;
                const std::uint32_t aux32 = std::uint32_t(q2[4]) |
                    (std::uint32_t(q2[5]) << 8) | (std::uint32_t(q2[6]) << 16) |
                    (std::uint32_t(q2[7]) << 24);
                const float d = d0 * (0.5f + float(aux32 >> 28)) * 0.25f;
                const std::uint32_t signs = ggml::kSignsIq2xs[(aux32 >> (7 * il)) & 127u];
                const std::uint64_t grid = ggml::kIq2xxsGrid[q2[il]];
                const int gv = int((grid >> (8 * jj)) & 0xFFu);
                out[j] = d * float(gv) * ((signs & (1u << jj)) ? -1.0f : 1.0f);
            }
        }
        return 256;
    case 17: // IQ2_XS (256 values, 74 bytes): per-element form of HIP decode256
        {   const float d0 = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 256; ++j) {
                const int ib = j >> 5, il = (j >> 3) & 3, jj = j & 7;
                const unsigned q2 = unsigned(blk[2 + 8 * ib + 2 * il]) |
                                    (unsigned(blk[3 + 8 * ib + 2 * il]) << 8);
                const unsigned sc = blk[66 + ib];
                const float d = d0 * (0.5f + float((sc >> (4 * (il >> 1))) & 0xFu)) * 0.25f;
                const std::uint32_t signs = ggml::kSignsIq2xs[q2 >> 9];
                const std::uint64_t grid = ggml::kIq2xsGrid[q2 & 511u];
                const int gv = int((grid >> (8 * jj)) & 0xFFu);
                out[j] = d * float(gv) * ((signs & (1u << jj)) ? -1.0f : 1.0f);
            }
        }
        return 256;
    case 29: // IQ1_M (256 values, 56 bytes): per-element form of HIP decode256
        {   const std::uint8_t* qs = blk;
            const std::uint8_t* qh = blk + 32;
            const std::uint8_t* sbytes = blk + 48;
            const std::uint16_t sc[4] = {
                std::uint16_t(sbytes[0] | (sbytes[1] << 8)),
                std::uint16_t(sbytes[2] | (sbytes[3] << 8)),
                std::uint16_t(sbytes[4] | (sbytes[5] << 8)),
                std::uint16_t(sbytes[6] | (sbytes[7] << 8))};
            const std::uint16_t scale_bits =
                std::uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                              ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float scale_f16 = fp16_to_f32(scale_bits);
            for (int j = 0; j < 256; ++j) {
                const int ib = j >> 5, r = j & 31, il = r >> 3, o = r & 7;
                const int ib16 = 2 * ib + (il >> 1);
                const float d = scale_f16 *
                    float(2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7) + 1);
                const std::uint8_t qhb = qh[2 * ib + (il >> 1)];
                const int shift = 4 * (il & 1);
                const float delta = (qhb & (0x08u << shift)) ? -1.125f : -0.875f;
                const std::uint32_t grid_index =
                    std::uint32_t(qs[4 * ib + il]) | (std::uint32_t((qhb >> shift) & 7) << 8);
                const std::uint32_t grid = ggml::kIq1sGridGpu[grid_index];
                const int q = (o < 4) ? int((grid >> (8 * o)) & 0xFu)
                                      : int((grid >> (8 * (o - 4) + 4)) & 0xFu);
                out[j] = d * (float(q) + delta);
            }
        }
        return 256;
    case 40: // NVFP4 (64 values, 36 bytes): mirrors HIP decode_nvfp4_value
        {   auto ue4m3 = [](unsigned x) {
                if (x == 0u || x == 0x7Fu) return 0.0f;
                const unsigned e = (x >> 3) & 15u, m = x & 7u;
                return e == 0 ? float(m) * 0.001953125f
                              : std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
            };
            for (int j = 0; j < 64; ++j) {
                const int sub = j >> 4, jj = j & 15;
                const float d = ue4m3(blk[sub]);
                const unsigned b = blk[4 + sub * 8 + (jj & 7)];
                out[j] = e2m1_value((jj < 8) ? (b & 15u) : (b >> 4)) * d;
            }
        }
        return 64;
    case 0: // F32
        std::memcpy(out, blk, 4);
        return 1;
    case 34: // TQ1_0 (256 ternary weights, 54 bytes)
        {   // Block layout: qs[48] + qh[4] + d(f16 at byte 52) = 54 bytes
            // (ggml-common.h block_tq1_0). Base-3 trits with the x256/243
            // rescaled byte packing (gguf-py TQ1_0): the stored byte is
            // floor(packed*256/243), so digit extraction is the multiply
            // trick (((byte * 3^pos) & 0xFF) * 3) >> 8, NOT division.
            // Interleave: trit j maps to byte j%32 (pos j/32), then
            // 32+(j-160)%16 (pos (j-160)/16), then qh[(j-240)%4] (pos (j-240)/4).
            static constexpr int pow3[5] = {1, 3, 9, 27, 81};
            const float d = fp16_to_f32(std::uint16_t(blk[52] | (blk[53] << 8)));
            const std::uint8_t* qs = blk;       // 48 bytes (32 + 16)
            const std::uint8_t* qh = blk + 48;  // 4 bytes (last 16 trits)
            for (int j = 0; j < 256; ++j) {
                int byte_val, trit_pos;
                if (j < 160) {
                    trit_pos = j / 32;
                    byte_val = qs[j % 32];
                } else if (j < 240) {
                    const int jj = j - 160;
                    trit_pos = jj / 16;
                    byte_val = qs[32 + (jj % 16)];
                } else {
                    const int jj = j - 240;
                    trit_pos = jj / 4;
                    byte_val = qh[jj % 4];
                }
                const int trit = (((byte_val * pow3[trit_pos]) & 0xFF) * 3) >> 8;
                out[j] = d * float(trit - 1); // {0,1,2} → {-1,0,+1}
            }
        }
        return 256;
    case 35: // TQ2_0 (256 ternary weights, 66 bytes)
        {   // Block layout: qs[64] + d(f16 at byte 64) = 66 bytes
            // (ggml-common.h block_tq2_0; the scale is last, not first).
            // 2 bits per trit, 4 per byte, interleaved: trit j maps to
            // byte chunk*32 + j%32, shift 2*(j%128/32).
            const float d = fp16_to_f32(std::uint16_t(blk[64] | (blk[65] << 8)));
            const std::uint8_t* qs = blk;  // 64 bytes (scale is last)
            for (int j = 0; j < 256; ++j) {
                const int chunk  = j / 128;
                const int within = j % 128;
                const int shift  = 2 * (within / 32);
                const int byte_idx = chunk * 32 + (within % 32);
                const int code = (qs[byte_idx] >> shift) & 3;
                out[j] = d * float(code - 1); // {0,1,2} → {-1,0,+1}
            }
        }
        return 256;
    case 41: // Q1_0 (128 sign bits, 18 bytes): [d f16][qs 16 bytes]
    case 144: // PQ1_0 (64 sign bits, 10 bytes): same codec at group 64
        {   // One sign bit per weight, LSB first; bit=1 -> +d, bit=0 -> -d.
            const int n = (type == 41) ? 128 : 64;
            const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const std::uint8_t* qs = blk + 2;
            for (int j = 0; j < n; ++j)
                out[j] = ((qs[j >> 3] >> (j & 7)) & 1) ? d : -d;
            return n;
        }
    case 42: // Q2_0 (64 values, 18 bytes): [d f16][qs 16 bytes, 2 bits/elem]
    case 142: // PQ2_0 (128 values, 34 bytes): same codec at group 128
        {   // Element j: byte qs[j/4], code at shift 2*(j%4); value d*(code-1),
            // i.e. codes {0,1,2,3} -> {-1,0,1,2}*d (fork ggml_vec_dot_*_generic).
            const int n = (type == 42) ? 64 : 128;
            const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const std::uint8_t* qs = blk + 2;
            for (int j = 0; j < n; ++j) {
                const int code = (qs[j >> 2] >> (2 * (j & 3))) & 3;
                out[j] = float(code - 1) * d;
            }
            return n;
        }
    case 145: // PQ2_0M (128 values, 36 bytes): [d f16][m f16][qs 32 bytes]
        {   // Min/max range variant (fork: KV-cache use): value = m + code*d
            // with raw codes {0,1,2,3} spanning [min, max].
            const float d = fp16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const float m = fp16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
            const std::uint8_t* qs = blk + 4;
            for (int j = 0; j < 128; ++j) {
                const int code = (qs[j >> 2] >> (2 * (j & 3))) & 3;
                out[j] = m + float(code) * d;
            }
            return 128;
        }
    case 143: // PTQ1_0 (128 ternary values, 28 bytes): [qs 24][qh 2][d f16 @26]
        {   // Group-128 sibling of TQ1_0 (same rescaled base-3 packing).
            // Stages: elems 0..79 from qs[0..15] (pos e/16), 80..119 from
            // qs[16..23] (pos (e-80)/8), 120..127 from qh[0..1] (pos (e-120)/2).
            static constexpr int pow3[5] = {1, 3, 9, 27, 81};
            const float d = fp16_to_f32(std::uint16_t(blk[26] | (blk[27] << 8)));
            for (int j = 0; j < 128; ++j) {
                int byte_val, trit_pos;
                if (j < 80) {
                    trit_pos = j / 16;
                    byte_val = blk[j % 16];
                } else if (j < 120) {
                    const int jj = j - 80;
                    trit_pos = jj / 8;
                    byte_val = blk[16 + (jj % 8)];
                } else {
                    const int jj = j - 120;
                    trit_pos = jj / 2;
                    byte_val = blk[24 + (jj % 2)];
                }
                const int trit = (((byte_val * pow3[trit_pos]) & 0xFF) * 3) >> 8;
                out[j] = d * float(trit - 1); // {0,1,2} → {-1,0,+1}
            }
            return 128;
        }
    default:
        // For unsupported types, zero-fill (caller should check return).
        return 0;
    }
}

// Dequantize a full row (dims[0] elements) from stored format to F32.
// `out` must hold at least dims[0] floats. Returns true on success.
inline bool dequant_row_host(std::uint32_t type, const std::uint8_t* row,
                             int row_elems, float* out) {
    const int be = stored_block_elems(type);
    const int bb = stored_block_bytes(type);
    if (be == 0 || bb == 0) {
        // Try F16/BF16/F32 directly
        if (type == 1) { // F16
            for (int i = 0; i < row_elems; ++i)
                out[i] = fp16_to_f32(std::uint16_t(row[i*2] | (row[i*2+1] << 8)));
            return true;
        }
        if (type == 30) { // BF16
            for (int i = 0; i < row_elems; ++i) {
                std::uint32_t bits = (std::uint32_t(row[i*2+1]) << 24) | (std::uint32_t(row[i*2]) << 16);
                std::memcpy(&out[i], &bits, 4);
            }
            return true;
        }
        if (type == 0) { // F32
            std::memcpy(out, row, std::size_t(row_elems) * 4);
            return true;
        }
        return false;
    }
    const int nblocks = row_elems / be;
    for (int b = 0; b < nblocks; ++b) {
        float tmp[256];
        const int n = dequant_block_host(type, row + std::size_t(b) * bb, tmp);
        if (n <= 0) return false;
        for (int j = 0; j < n && b * be + j < row_elems; ++j)
            out[b * be + j] = tmp[j];
    }
    return true;
}

// Host linear layer: output[rows][out_dim] = weight[rows][in_dim] × input[in_dim].
// Uses dot_stored_row for AVX2-accelerated quantized dot products.
// weight is the stored (quantized) tensor data, accessed via files.at().
inline void linear_host(std::uint32_t weight_type, const std::uint8_t* weight,
                        int rows, int in_dim, const float* input, float* output) {
    const int be = stored_block_elems(weight_type);
    const int bb = stored_block_bytes(weight_type);
    std::uint64_t row_bytes;
    if (be > 0) row_bytes = std::uint64_t(in_dim / be) * bb;
    else if (weight_type == 1) row_bytes = std::uint64_t(in_dim) * 2; // F16
    else if (weight_type == 30) row_bytes = std::uint64_t(in_dim) * 2; // BF16
    else row_bytes = std::uint64_t(in_dim) * 4; // F32 fallback
    for (int r = 0; r < rows; ++r) {
        const std::uint8_t* wrow = weight + std::uint64_t(r) * row_bytes;
        float dot_val = 0.0f;
        // dot_stored_row handles all quant types with AVX2
        if (!dot_stored_row(weight_type, wrow, input, in_dim, dot_val)) {
            // Fallback: dequant + dot
            std::vector<float> wvals(static_cast<std::size_t>(in_dim));
            if (dequant_row_host(weight_type, wrow, in_dim, wvals.data())) {
                for (int i = 0; i < in_dim; ++i) dot_val += wvals[static_cast<std::size_t>(i)] * input[i];
            }
        }
        output[static_cast<std::size_t>(r)] = dot_val;
    }
}

// =========================================================================
// Trellis-coded quantization (Fermion / Neutrino-2 packed format)
//
// Experts are stored as trellis-coded tiles: 576 consecutive weights per tile,
// packed into 18*r 32-bit words for rate r=4..8 (1.34 bits/weight average).
// Each tile step produces 4 weights via a scramble + 1024-entry codebook lookup.
// Matrices are stored as W*R where R = diag(s)(Q^T ⊗ H), so the input must be
// rotated (R^T*x) before the matmul. See FORMAT.md in neutrino2-vulkan.
// =========================================================================

// Decode one tile: 576 weights from 18*rate 32-bit words (32 interleaved rows).
// `tile` points to the words for ONE row (stride 32 within the interleaved block).
// `codebook` is 1024 entries of 4 packed int8 values (as one uint32 per entry).
// Output: 576 floats (unscaled — multiply by alpha[row] afterwards).
inline void trellis_decode_tile_host(const std::uint32_t* tile, int rate,
                                      const std::uint32_t* codebook, float* out) {
    const int n_words = (144 * rate + 31) / 32;
    const int lead    = (rate & 1) ? 16 : 0;
    std::uint64_t window = (std::uint64_t(tile[32 * (n_words - 1)]) << 32) | tile[0];
    int k = 0;
    for (int t = 0; t < 144; ++t) {
        const int end = lead + (t + 1) * rate;
        if (end > 32 * (k + 1)) {
            window = (window << 32) | tile[32 * (++k)];
        }
        std::uint32_t m = static_cast<std::uint32_t>(window >> (32 * (k + 1) - end)) & 0xFFFF;
        m ^= m >> 8;
        m  = (m * 0x88B5) & 0xFFFF;
        m ^= m >> 7;
        m  = (m * 0xDB2D) & 0xFFFF;
        m ^= m >> 9;
        const std::uint32_t entry = codebook[m & 1023];
        const int8_t* entry8 = reinterpret_cast<const int8_t*>(&entry);
        const int rotate = (m >> 14) & 3;
        for (int i = 0; i < 4; ++i) {
            const float v = static_cast<float>(entry8[(i + rotate) & 3]);
            out[4 * t + i] = ((m >> (10 + i)) & 1) ? -v : v;
        }
    }
}

// Apply the rotation R^T = (Q^T ⊗ H)(sign ⊙ x) to a vector.
// H is the normalized Sylvester-Hadamard matrix of size n_h,
// Q is a small n_q×n_q orthogonal matrix. n = n_q * n_h.
inline void trellis_rotate_host(const float* x, const float* sign,
                                 const float* q, int n_q, int n_h, float* y) {
    const int n = n_q * n_h;
    for (int i = 0; i < n; ++i) y[i] = sign[i] * x[i];
    for (int len = 1; len < n_h; len *= 2) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float a = y[j];
                const float b = y[j + len];
                y[j]       = a + b;
                y[j + len] = a - b;
            }
        }
    }
    const float norm = 1.0f / std::sqrt(static_cast<float>(n_h));
    std::vector<float> col(static_cast<std::size_t>(n_q));
    for (int j = 0; j < n_h; ++j) {
        for (int i = 0; i < n_q; ++i)
            col[static_cast<std::size_t>(i)] = norm * y[static_cast<std::size_t>(i) * n_h + j];
        for (int i = 0; i < n_q; ++i) {
            float s = 0.0f;
            for (int k = 0; k < n_q; ++k)
                s += q[static_cast<std::size_t>(i) * n_q + k] * col[static_cast<std::size_t>(k)];
            y[static_cast<std::size_t>(i) * n_h + j] = s;
        }
    }
}

// Full trellis-coded MoE matmul on host.
// For each routed expert, decode its tile rows and compute dot products with
// the rotated input vectors. Tokens are grouped by expert so a decoded row
// serves multiple tokens.
inline void trellis_moe_matmul_host(
    const std::uint32_t* tb_data, const std::int32_t* tb_index,
    const float* tb_scale, const std::uint32_t* codebook,
    const float* rot_sign, const float* rot_q,
    const std::int32_t* ids, const float* x,
    int n_cols, int n_b, int n_tokens, int n_used,
    int n_rows, int n_as, int n_tiles, int n_q, int n_h,
    float* out) {
    std::vector<float> rotated(static_cast<std::size_t>(n_b) * n_tokens * n_cols);
    for (int64_t i = 0; i < int64_t(n_b) * n_tokens; ++i) {
        trellis_rotate_host(x + i * n_cols, rot_sign, rot_q, n_q, n_h,
                            rotated.data() + i * n_cols);
    }
    std::vector<std::vector<std::pair<int, int>>> uses(static_cast<std::size_t>(n_as));
    for (int t = 0; t < n_tokens; ++t) {
        for (int u = 0; u < n_used; ++u) {
            const int id = ids[static_cast<std::size_t>(t) * n_used + u];
            if (id >= 0 && id < n_as)
                uses[static_cast<std::size_t>(id)].emplace_back(t, u);
        }
    }
    float w[576];
    for (int a = 0; a < n_as; ++a) {
        if (uses[static_cast<std::size_t>(a)].empty()) continue;
        const std::int32_t first = tb_index[2 * a];
        const std::int32_t rate  = tb_index[2 * a + 1];
        if (rate < 4 || rate > 8) continue;
        const int n_words = (144 * rate + 31) / 32;
        const std::uint32_t* words = tb_data + first;
        const float* scales = tb_scale + a * n_rows;
        std::vector<float> sums(uses[static_cast<std::size_t>(a)].size());
        for (int r = 0; r < n_rows; ++r) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            for (int j = 0; j < n_tiles; ++j) {
                trellis_decode_tile_host(
                    words + (r / 32 * n_tiles + j) * n_words * 32 + r % 32,
                    rate, codebook, w);
                for (std::size_t i = 0; i < uses[static_cast<std::size_t>(a)].size(); ++i) {
                    const auto [t, u] = uses[static_cast<std::size_t>(a)][i];
                    const float* xr = rotated.data() + (t * n_b + (n_b == 1 ? 0 : u)) * n_cols;
                    float s = 0.0f;
                    for (int d = 0; d < 576; ++d) s += w[d] * xr[576 * j + d];
                    sums[i] += s;
                }
            }
            for (std::size_t i = 0; i < uses[static_cast<std::size_t>(a)].size(); ++i) {
                const auto [t, u] = uses[static_cast<std::size_t>(a)][i];
                out[static_cast<std::size_t>(t) * n_used * n_rows +
                    static_cast<std::size_t>(u) * n_rows + r] =
                    sums[i] * scales[r];
            }
        }
    }
}

} // namespace rocminfer::ops::host
