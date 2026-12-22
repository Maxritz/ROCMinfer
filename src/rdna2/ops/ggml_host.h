// Host (CPU) dot products over the stored GGUF block formats, for the CPU expert share.
//
// Portable C++ run on the host: the same stored block layout the device kernels decode,
// read directly from the weight planes (no repacking). Zen 3 (AVX2) is the current CPU
// target: the dots carry explicit AVX2 kernels behind a runtime dispatch (measured
// 4.8-10.6x over the scalar loops), with the scalar loops as the portable fallback.
// Not a CUDA port - host code in the ROCm tree.
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NINFER_HOST_X86 1
#else
#define NINFER_HOST_X86 0
#endif

namespace ninfer::rdna2::ops::host {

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

// --- AVX2 specializations of the three dots (runtime-dispatched, same results up to
// floating-point association). The host build is baseline x86-64, so the vector paths
// carry their own target attribute instead of requiring -mavx2 globally.
#if NINFER_HOST_X86 && (defined(__clang__) || defined(__GNUC__))
#define NINFER_HOST_AVX2 __attribute__((target("avx2,fma")))
#else
#define NINFER_HOST_AVX2
#endif

#if NINFER_HOST_X86 && (defined(__clang__) || defined(__GNUC__))
inline bool host_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
#elif NINFER_HOST_X86
inline bool host_has_avx2() { return false; }
#endif

#if NINFER_HOST_X86
NINFER_HOST_AVX2 inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// One 256-value Q4_K superblock, 8 outputs per step: (d*sc*q - dmin*mn) * x.
NINFER_HOST_AVX2 inline float dot_q4_k_avx2(const std::uint8_t* blk, const float* x) {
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
NINFER_HOST_AVX2 inline float dot_q5_k_avx2(const std::uint8_t* blk, const float* x) {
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
NINFER_HOST_AVX2 inline float dot_q6_k_avx2(const std::uint8_t* blk, const float* x) {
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
// 8 E2M1 codes -> floats through the 16-entry value table (two 8-entry vpermps halves).
NINFER_HOST_AVX2 inline __m256 e2m1_lookup8(__m256i code, __m256 t0, __m256 t1) {
    const __m256i idx = _mm256_and_si256(code, _mm256_set1_epi32(7));
    const __m256i neg = _mm256_cmpgt_epi32(code, _mm256_set1_epi32(7));
    return _mm256_blendv_ps(_mm256_permutevar8x32_ps(t0, idx),
                           _mm256_permutevar8x32_ps(t1, idx), _mm256_castsi256_ps(neg));
}

// E8M0 scale byte -> float (2^(e-127); e = 0 is the subnormal-exponent case).
NINFER_HOST_AVX2 inline float e8m0_to_f32(unsigned e) {
    if (e == 0) return std::ldexp(1.0f, -127);
    const std::uint32_t bits = std::uint32_t(e) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// One 32-value MXFP4 block, 8 values per step: nibble->E2M1 table lookup plus FMA,
// accumulated into a caller vector so a whole row pays one horizontal sum.
NINFER_HOST_AVX2 inline __m256 dot_mxfp4_avx2_acc(const std::uint8_t* blk, const float* x,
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

NINFER_HOST_AVX2 inline float dot_mxfp4_avx2(const std::uint8_t* blk, const float* x) {
    return hsum256_ps(dot_mxfp4_avx2_acc(blk, x, _mm256_setzero_ps()));
}

// Whole row of MXFP4 blocks with one horizontal sum.
NINFER_HOST_AVX2 inline float dot_mxfp4_row_avx2(const std::uint8_t* row, const float* x,
                                                int blocks) {
    __m256 vacc = _mm256_setzero_ps();
    for (int b = 0; b < blocks; ++b)
        vacc = dot_mxfp4_avx2_acc(row + std::size_t(b) * 17, x + 32 * b, vacc);
    return hsum256_ps(vacc);
}
#endif // NINFER_HOST_X86

// Exact E2M1 value of a 4-bit MXFP4/NVFP4 code (code 8 is -0).
inline float e2m1_value(unsigned n) {
    const unsigned e = (n >> 1) & 3u, m = n & 1u;
    const float a = e == 0 ? (m != 0 ? 0.5f : 0.0f)
                          : std::ldexp(1.0f + 0.5f * float(m), int(e) - 1);
    return (n & 8u) != 0 ? -a : a;
}

// One 32-value MXFP4 block (17 B: E8M0 scale byte + 16 packed nibbles) dotted with x[0..31].
inline float dot_mxfp4(const std::uint8_t* blk, const float* x) {
    const float d = std::ldexp(1.0f, int(blk[0]) - 127);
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
#if NINFER_HOST_X86
    if (type == 39 && host_has_avx2()) {
        out = dot_mxfp4_row_avx2(row, x, k / block_elems);
        return true;
    }
    if (host_has_avx2()) {
        float (*avx2_fn)(const std::uint8_t*, const float*) = nullptr;
        switch (type) {
        case 12: avx2_fn = &dot_q4_k_avx2; break;
        case 13: avx2_fn = &dot_q5_k_avx2; break;
        case 14: avx2_fn = &dot_q6_k_avx2; break;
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
    case 12: case 13: case 14: return 256; // Q4_K / Q5_K / Q6_K
    case 39: return 32;                    // MXFP4
    default: return 0;
    }
}

// Block bytes of a supported stored format (0 when unsupported).
inline int stored_block_bytes(std::uint32_t type) {
    switch (type) {
    case 12: return 144; // Q4_K
    case 13: return 176; // Q5_K
    case 14: return 210; // Q6_K
    case 39: return 17;  // MXFP4
    default: return 0;
    }
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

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
                dot_stored_row(gu_type, gu + std::uint64_t(i) * gu_row, xt, hidden, g);
                dot_stored_row(gu_type, gu + std::uint64_t(inter + i) * gu_row, xt, hidden, u);
                act[std::size_t(i)] = silu(g) * u;
            }
            for (int h = 0; h < hidden; ++h) {
                float y = 0.0f;
                dot_stored_row(d_type, dn + std::uint64_t(h) * d_row, act.data(), inter, y);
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
            dot_stored_row(gu_type, gate + std::uint64_t(i) * gu_row, xt, hidden, g);
            dot_stored_row(gu_type, up + std::uint64_t(i) * gu_row, xt, hidden, u);
            act[i] = silu(g) * u;
        }
        float* dst = out + std::size_t(t) * hidden;
        for (int h = 0; h < hidden; ++h) {
            float y = 0.0f;
            dot_stored_row(d_type, down + std::uint64_t(h) * d_row, act, inter, y);
            dst[h] += coeff * y;
        }
    }
    return true;
}

} // namespace ninfer::rdna2::ops::host
