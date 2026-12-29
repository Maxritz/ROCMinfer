#pragma once
// Device-side decoders for the GGML block formats stored verbatim in GGUF.
// Formulas follow ggml-quants.c / llama.cpp's GPU dequantize kernels (MIT license,
// ggml-org/llama.cpp commit a25c9865fe03c954c93fd755b5d79ae86ba99750).
#include "ops/device_math.cuh"
#include "ops/ggml_tables_device.cuh"
#include <cstdint>

namespace rocminfer::ops::ggml {

namespace detail {
template <class T>
__device__ __forceinline__ T load_bytes(const std::uint8_t* p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}
__device__ __forceinline__ float half_at(const std::uint8_t* p) {
    return dev::fp16_to_f32(load_bytes<std::uint16_t>(p));
}
__device__ __forceinline__ void scale_min_k4(const std::uint8_t* s, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}
// Branchless extraction of the two 6-bit scales/mins owned by quarter `il` (0..3)
// from the 12 scale bytes loaded as three aligned dwords.
__device__ __forceinline__ void k_scale_min6(std::uint32_t w0, std::uint32_t w1,
                                             std::uint32_t w2, int il, int& sc0, int& mn0,
                                             int& sc1, int& mn1) {
    const int sh = (il & 1) * 16;
    const std::uint32_t psc = (w0 >> sh) & 0xFFFFu;
    const std::uint32_t pmn = (w1 >> sh) & 0xFFFFu;
    const std::uint32_t phi = (w2 >> sh) & 0xFFFFu;
    const int b0 = int(psc & 0xFFu), b1 = int(psc >> 8);
    const int m0 = int(pmn & 0xFFu), m1 = int(pmn >> 8);
    const int h0 = int(phi & 0xFFu), h1 = int(phi >> 8);
    const bool hi = il >= 2;
    sc0 = hi ? ((h0 & 15) | ((b0 >> 6) << 4)) : (b0 & 63);
    mn0 = hi ? ((h0 >> 4) | ((m0 >> 6) << 4)) : (m0 & 63);
    sc1 = hi ? ((h1 & 15) | ((b1 >> 6) << 4)) : (b1 & 63);
    mn1 = hi ? ((h1 >> 4) | ((m1 >> 6) << 4)) : (m1 & 63);
}
} // namespace detail

enum GgmlType : std::uint32_t {
    kF32 = 0,
    kF16 = 1,
    kQ4_0 = 2,
    kQ4_1 = 3,
    kQ5_0 = 6,
    kQ5_1 = 7,
    kQ8_0 = 8,
    kQ2_K = 10,
    kQ3_K = 11,
    kQ4_K = 12,
    kQ5_K = 13,
    kQ6_K = 14,
    kIQ2_XXS = 16,
    kIQ2_XS = 17,
    kIQ3_XXS = 18,
    kIQ1_S = 19,
    kIQ4_NL = 20,
    kIQ3_S = 21,
    kIQ2_S = 22,
    kIQ4_XS = 23,
    kIQ1_M = 29,
    kBF16 = 30,
    kTQ1_0 = 34,
    kTQ2_0 = 35,
    kMXFP4 = 39,
    kNVFP4 = 40,
    kQ1_0 = 41,
    kQ2_0 = 42,
    kQ4_0_ROCMFP4 = 100,
    kQ4_0_ROCMFP4_FAST = 101,
    kQ6_0_ROCMFPX = 102,
    kQ8_0_ROCMFPX = 103,
    kQ3_0_ROCMFPX = 104,
    kQ2_0_ROCMFPX = 107,
    kQ4_0_ROCMI4 = 108,
    kIQ2_XXS_128 = 116,
    kIQ2_XS_128 = 117,
    kPQ2_0 = 142,
    kPTQ1_0 = 143,
    kPQ1_0 = 144,
    kPQ2_0M = 145,
    // Engine-internal native layouts (never stored in artifacts).
    kQ4_K_NATIVE = 150,
};

template <std::uint32_t Type> struct IsBlock256 {
    static constexpr bool value =
        Type == kQ2_K || Type == kQ3_K || Type == kQ4_K || Type == kQ5_K ||
        Type == kQ6_K || Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
        Type == kIQ1_S || Type == kIQ3_S || Type == kIQ2_S || Type == kIQ4_XS ||
        Type == kIQ1_M || Type == kTQ1_0 || Type == kTQ2_0 || Type == kQ4_K_NATIVE;
};
template <std::uint32_t Type> struct IsBlock32 {
    static constexpr bool value =
        Type == kQ4_0 || Type == kQ4_1 || Type == kQ5_0 || Type == kQ5_1 ||
        Type == kQ8_0 || Type == kIQ4_NL || Type == kMXFP4 ||
        Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST ||
        Type == kQ6_0_ROCMFPX || Type == kQ8_0_ROCMFPX || Type == kQ3_0_ROCMFPX ||
        Type == kQ2_0_ROCMFPX || Type == kQ4_0_ROCMI4;
};
template <std::uint32_t Type> struct IsBlock64 {
    static constexpr bool value = Type == kQ2_0 || Type == kPQ1_0;
};
template <std::uint32_t Type> struct IsBlock128 {
    static constexpr bool value =
        Type == kIQ2_XXS_128 || Type == kIQ2_XS_128 || Type == kPQ2_0 || Type == kPTQ1_0 ||
        Type == kQ1_0 || Type == kPQ2_0M;
};
template <std::uint32_t Type> struct IsNvfp4 {
    static constexpr bool value = Type == kNVFP4;
};
template <std::uint32_t Type> struct IsRocmBlock32 {
    static constexpr bool value =
        Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST ||
        Type == kQ6_0_ROCMFPX || Type == kQ8_0_ROCMFPX || Type == kQ3_0_ROCMFPX ||
        Type == kQ2_0_ROCMFPX || Type == kQ4_0_ROCMI4;
};
template <std::uint32_t Type> struct IsDense {
    static constexpr bool value = Type == kF32 || Type == kF16 || Type == kBF16;
};
template <std::uint32_t Type> struct BlockBytes;
template <> struct BlockBytes<kF32> { static constexpr int value = 4; };
template <> struct BlockBytes<kF16> { static constexpr int value = 2; };
template <> struct BlockBytes<kBF16> { static constexpr int value = 2; };
template <> struct BlockBytes<kQ4_0> { static constexpr int value = 18; };
template <> struct BlockBytes<kQ4_1> { static constexpr int value = 20; };
template <> struct BlockBytes<kQ5_0> { static constexpr int value = 22; };
template <> struct BlockBytes<kQ5_1> { static constexpr int value = 24; };
template <> struct BlockBytes<kQ2_K> { static constexpr int value = 84; };
template <> struct BlockBytes<kQ3_K> { static constexpr int value = 110; };
template <> struct BlockBytes<kIQ3_XXS> { static constexpr int value = 98; };
template <> struct BlockBytes<kIQ1_S> { static constexpr int value = 50; };
template <> struct BlockBytes<kIQ3_S> { static constexpr int value = 110; };
template <> struct BlockBytes<kIQ2_S> { static constexpr int value = 82; };
template <> struct BlockBytes<kIQ4_XS> { static constexpr int value = 136; };
template <> struct BlockBytes<kTQ1_0> { static constexpr int value = 54; };
template <> struct BlockBytes<kTQ2_0> { static constexpr int value = 66; };
template <> struct BlockBytes<kQ1_0> { static constexpr int value = 18; };
template <> struct BlockBytes<kPQ1_0> { static constexpr int value = 10; };
template <> struct BlockBytes<kPQ2_0M> { static constexpr int value = 36; };
template <> struct BlockBytes<kQ2_0> { static constexpr int value = 18; };
template <> struct BlockBytes<kIQ2_XXS_128> { static constexpr int value = 34; };
template <> struct BlockBytes<kIQ2_XS_128> { static constexpr int value = 38; };
template <> struct BlockBytes<kPQ2_0> { static constexpr int value = 34; };
template <> struct BlockBytes<kPTQ1_0> { static constexpr int value = 28; };
template <> struct BlockBytes<kQ8_0> { static constexpr int value = 34; };
template <> struct BlockBytes<kIQ4_NL> { static constexpr int value = 18; };
template <> struct BlockBytes<kQ4_0_ROCMFP4> { static constexpr int value = 18; };
template <> struct BlockBytes<kQ4_0_ROCMFP4_FAST> { static constexpr int value = 17; };
template <> struct BlockBytes<kQ6_0_ROCMFPX> { static constexpr int value = 26; };
template <> struct BlockBytes<kQ8_0_ROCMFPX> { static constexpr int value = 33; };
template <> struct BlockBytes<kQ3_0_ROCMFPX> { static constexpr int value = 14; };
template <> struct BlockBytes<kQ2_0_ROCMFPX> { static constexpr int value = 10; };
template <> struct BlockBytes<kQ4_0_ROCMI4> { static constexpr int value = 17; };
template <> struct BlockBytes<kQ4_K> { static constexpr int value = 144; };
// Native Q4_K: f16 d, f16 dmin, 8 u8 scales, 8 u8 mins, 128 code bytes.
template <> struct BlockBytes<kQ4_K_NATIVE> { static constexpr int value = 148; };
template <> struct BlockBytes<kQ5_K> { static constexpr int value = 176; };
template <> struct BlockBytes<kQ6_K> { static constexpr int value = 210; };
template <> struct BlockBytes<kIQ2_XXS> { static constexpr int value = 66; };
template <> struct BlockBytes<kIQ2_XS> { static constexpr int value = 74; };
template <> struct BlockBytes<kIQ1_M> { static constexpr int value = 56; };
template <> struct BlockBytes<kMXFP4> { static constexpr int value = 17; };
template <> struct BlockBytes<kNVFP4> { static constexpr int value = 36; };

__device__ __forceinline__ float mxfp4_e8m0(unsigned e) {
    // E8M0 scale byte: 0 is the subnormal 2^-127 (bits 0x00400000); 1..254
    // are normal powers of two; 255 is +inf, matching ldexpf(1.0f, e - 127).
    return e == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(e << 23);
}

// E8M0 scale directly as FP16. Values outside the FP16 range underflow to zero
// or overflow to +inf exactly as __float2half_rn(mxfp4_e8m0(e)) would.
__device__ __forceinline__ __half mxfp4_e8m0_half(unsigned e) {
    unsigned short bits;
    if (e == 0u || e < 103u) {
        bits = 0u; // below half minimum subnormal 2^-24
    } else if (e <= 112u) {
        bits = static_cast<unsigned short>(1u << (e - 103u)); // half subnormals
    } else if (e <= 142u) {
        bits = static_cast<unsigned short>((e - 112u) << 10u); // normal powers of two
    } else {
        bits = 0x7C00u; // +inf
    }
    return __ushort_as_half(bits);
}

// E2M1 code -> FP16 bit pattern. The codebook is the 16-entry table
// {0, .5, 1, 1.5, 2, 3, 4, 6} with sign in bit 3.
//
// Every E2M1 magnitude has low byte 0x00 as FP16; only the high byte varies:
//   mag 0..7 -> high byte {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}
// and the sign is bit 15. The two 32-bit tables below hold those eight high bytes, so
// V_PERM_B32 (__builtin_amdgcn_perm) performs the lookup in one instruction:
// byte 0 of the result is always table[0] = 0x00 (the half's low byte), bytes 1/3 are the
// high bytes of the two codes. This mirrors the IQ4_NL nibble lookup (iq4nl_lookup4).
namespace mxfp4_lut {
constexpr std::uint32_t kHigh03 = 0x3E3C3800u; // high bytes of magnitudes 0..3
constexpr std::uint32_t kHigh47 = 0x46444240u; // high bytes of magnitudes 4..7
} // namespace mxfp4_lut

__device__ __forceinline__ unsigned short mxfp4_e2m1_half_bits(unsigned n) {
    const std::uint32_t hi =
        __builtin_amdgcn_perm(mxfp4_lut::kHigh47, mxfp4_lut::kHigh03, n & 7u) & 0xFFu;
    return static_cast<unsigned short>((hi << 8) | ((n & 8u) << 12));
}

__device__ __forceinline__ __half mxfp4_e2m1_half(unsigned n) {
    return __ushort_as_half(mxfp4_e2m1_half_bits(n));
}

// Decode two E2M1 codes directly into a __half2 for V_DOT2_F32_F16 with one V_PERM_B32.
__device__ __forceinline__ __half2 mxfp4_e2m1_half2(unsigned a, unsigned b) {
    const std::uint32_t sel = ((a & 7u) << 8) | ((b & 7u) << 24);
    std::uint32_t bits =
        __builtin_amdgcn_perm(mxfp4_lut::kHigh47, mxfp4_lut::kHigh03, sel);
    bits |= ((a & 8u) << 12) | ((b & 8u) << 28);
    __half2 out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

// True when `v` is representable as a finite FP16 value (max 65504). Used by the grouped
// MoE kernels: their fast path stages activations and decoded weights as FP16 for
// V_DOT2_F32_F16, so a block with an activation outside this range must fall back to FP32
// FMA instead of converting to +/-inf and producing NaN when sums cancel.
__device__ __forceinline__ bool fits_fp16(float v) {
    return v >= -65504.0f && v <= 65504.0f;
}

// Decode 8 values of a MXFP4 block for one quarter-lane directly to half2 pairs.
// The low nibbles are K positions 0..15, the high nibbles positions 16..31. The
// returned pairs map to K positions {sub*4+0..3, sub*4+16..19} / 16..31 as expected
// by grouped_gate_up_r2_kernel and grouped_down_r2_kernel.
__device__ __forceinline__ void decode32_sub8_mxfp4_half(const std::uint8_t* blk, int sub,
                                                         __half2 (&w)[4]) {
    const std::uint32_t qw = detail::load_bytes<std::uint32_t>(blk + 1 + sub * 4);
    const __half sc = mxfp4_e8m0_half(blk[0]);
    const __half2 s2 = __halves2half2(sc, sc);
    w[0] = __hmul2(mxfp4_e2m1_half2(qw & 15u, (qw >> 8) & 15u), s2);
    w[1] = __hmul2(mxfp4_e2m1_half2((qw >> 16) & 15u, (qw >> 24) & 15u), s2);
    w[2] = __hmul2(mxfp4_e2m1_half2((qw >> 4) & 15u, (qw >> 12) & 15u), s2);
    w[3] = __hmul2(mxfp4_e2m1_half2((qw >> 20) & 15u, (qw >> 28) & 15u), s2);
}

// Decode one MXFP4 value for `lane` directly to half (used by the 64x128 FP16 tile).
__device__ __forceinline__ __half decode32_lane_mxfp4_half(const std::uint8_t* blk, int lane) {
    const std::uint8_t q = blk[1 + (lane & 15)];
    const unsigned code = (lane < 16) ? (q & 15u) : (q >> 4);
    return __hmul(mxfp4_e2m1_half(code), mxfp4_e8m0_half(blk[0]));
}

// NVFP4 / MXFP4 codecs. Exact E2M1 values (code 8 is -0), E4M3 / UE4M3 scales including
// subnormals. Layout matches GGUF block_nvfp4 {d[4], qs[32]} (64 values) and block_mxfp4
// {e, qs[16]} (32 values); each 16-value NVFP4 sub-block stores value j in the low nibble of
// qs[j] and value j+8 in the high nibble. NVFP4 decode math follows Nibbler (MIT, Copyright
// (c) 2026 Helge Keck) docs/spec/05-nvfp4.md and llama.cpp ggml-quants.c.
__device__ __forceinline__ float nvfp4_e2m1(unsigned n) {
    // Branchless E2M1 -> FP32 bit construction.
    //   magnitude 0 -> 0.0
    //   magnitude 1 -> 0.5 (exponent -1, mantissa 0)
    //   magnitudes 2..7 -> exponent (e+126), where e = mag>>1, mantissa bit (mag&1)
    // Sign is bit 3 of the nibble.
    const unsigned mag = n & 7u;
    const unsigned e = mag >> 1;
    const unsigned mant = mag & 1u;
    const unsigned mag_bits =
        (e == 0u) ? (mant ? 0x3F000000u : 0u) : (((e + 126u) << 23) | (mant << 22));
    return __uint_as_float(mag_bits | ((n & 8u) << 28));
}
__device__ __forceinline__ float nvfp4_ue4m3(unsigned x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const unsigned e = (x >> 3) & 15u, m = x & 7u;
    return e == 0 ? float(m) * 0.001953125f
                  : __uint_as_float(((e - 7u + 127u) << 23) | (m << 20));
}
__device__ __forceinline__ void decode_nvfp4_half(const std::uint8_t* blk64, int half,
                                                  float (&v)[32]) {
    for (int sub = 0; sub < 2; ++sub) {
        const int s = 2 * half + sub;
        const float d = nvfp4_ue4m3(blk64[s]);
        const std::uint8_t* qs = blk64 + 4 + s * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned b = qs[j];
            v[sub * 16 + j] = nvfp4_e2m1(b & 15) * d;
            v[sub * 16 + 8 + j] = nvfp4_e2m1(b >> 4) * d;
        }
    }
}
// Decode one value (j in [0,64)) of a 64-value NVFP4 block {d[4], qs[32]}.
__device__ __forceinline__ float decode_nvfp4_value(const std::uint8_t* blk64, int j) {
    const int sub = j >> 4;
    const float d = nvfp4_ue4m3(blk64[sub]);
    const int jj = j & 15;
    const unsigned b = blk64[4 + sub * 8 + (jj & 7)];
    return nvfp4_e2m1((jj < 8) ? (b & 15u) : (b >> 4)) * d;
}

// ROCmFPX / ROCmFP4 block-32 formats: unsigned E4M3 scale at half scale (0x7f is
// invalid and decodes to zero), integer codebooks.
__device__ __forceinline__ float rocmfpx_scale_half_f32(unsigned e) {
    if (e > 0x7eu) return 0.0f;
    const unsigned exp = (e >> 3) & 15u;
    const unsigned mant = e & 7u;
    if (exp == 0) return float(mant) * 0.0009765625f; // mant * 2^-10
    return __uint_as_float(((exp - 7u + 127u) << 23) | (mant << 20)) * 0.5f;
}

__device__ __forceinline__ int rocmfp4_decode_code(unsigned q) {
    const int mag3 = int(q & 7u);
    const int mag = mag3 <= 4 ? mag3 : 2 * mag3 - 4;
    return (q & 8u) ? -mag : mag;
}

__device__ __forceinline__ int rocmi4_nibble_signed(unsigned q) {
    return int(static_cast<std::int8_t>((q & 8u) ? (q | 0xF0u) : (q & 7u)));
}

__device__ __forceinline__ int rocmfpx_fp3_code(unsigned code) {
    const int mag[4] = {0, 1, 2, 4};
    const int v = mag[code & 3u];
    return (code & 4u) ? -v : v;
}

__device__ __forceinline__ int rocmfpx_fp6_code(unsigned code) {
    const int mag = int(code & 31u);
    return (code & 32u) ? -(mag == 0 ? 32 : mag) : mag;
}

__device__ __forceinline__ int rocmfpx_fp2_code(unsigned code) {
    static constexpr int kValues[4] = {-4, -1, 1, 4};
    return kValues[code & 3u];
}

template <std::uint32_t Type>
__device__ __forceinline__ float decode_rocm_block32_value(const std::uint8_t* blk, int j) {
    if constexpr (Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST ||
                  Type == kQ4_0_ROCMI4) {
        const unsigned byte = blk[j & 15];
        const unsigned nib = (j < 16) ? (byte & 15u) : (byte >> 4);
        const unsigned e = (Type == kQ4_0_ROCMFP4) ? blk[16 + (j >= 16 ? 1 : 0)] : blk[16];
        const int code = Type == kQ4_0_ROCMI4 ? rocmi4_nibble_signed(nib)
                                              : rocmfp4_decode_code(nib);
        return float(code) * rocmfpx_scale_half_f32(e);
    } else if constexpr (Type == kQ8_0_ROCMFPX) {
        return float(int(static_cast<std::int8_t>(blk[j]))) *
               rocmfpx_scale_half_f32(blk[32]);
    } else if constexpr (Type == kQ2_0_ROCMFPX) {
        const int half = j >> 4;
        const int jj = j & 15;
        const unsigned byte = blk[half * 4 + (jj >> 2)];
        const unsigned code = (byte >> (2 * (jj & 3))) & 3u;
        return float(rocmfpx_fp2_code(code)) *
               rocmfpx_scale_half_f32(blk[8 + half]);
    } else if constexpr (Type == kQ3_0_ROCMFPX) {
        const int group = j >> 3;
        const int lane = j & 7;
        const std::uint8_t* g = blk + group * 3;
        const unsigned c = (lane == 0) ? (g[0] & 7u)
                           : (lane == 1) ? ((g[0] >> 3) & 7u)
                           : (lane == 2) ? (((g[0] >> 6) & 3u) | ((g[1] & 1u) << 2))
                           : (lane == 3) ? ((g[1] >> 1) & 7u)
                           : (lane == 4) ? ((g[1] >> 4) & 7u)
                           : (lane == 5) ? (((g[1] >> 7) & 1u) | ((g[2] & 3u) << 1))
                           : (lane == 6) ? ((g[2] >> 2) & 7u)
                                         : ((g[2] >> 5) & 7u);
        return float(rocmfpx_fp3_code(c)) *
               rocmfpx_scale_half_f32(blk[12 + (j >= 16 ? 1 : 0)]);
    } else if constexpr (Type == kQ6_0_ROCMFPX) {
        const int group = j >> 2;
        const int lane = j & 3;
        const std::uint8_t* g = blk + group * 3;
        const unsigned c = (lane == 0) ? (g[0] & 63u)
                           : (lane == 1) ? (((g[0] >> 6) & 3u) | ((g[1] & 15u) << 2))
                           : (lane == 2) ? (((g[1] >> 4) & 15u) | ((g[2] & 3u) << 4))
                                         : ((g[2] >> 2) & 63u);
        return float(rocmfpx_fp6_code(c)) *
               rocmfpx_scale_half_f32(blk[24 + (j >= 16 ? 1 : 0)]);
    } else {
        return 0.0f;
    }
}

// Decode 32 consecutive values of a 32-value block format.
template <std::uint32_t Type>
__device__ __forceinline__ void decode32(const std::uint8_t* blk, float (&v)[32]) {
    if constexpr (Type == kQ4_0) {
        const float d = detail::half_at(blk);
        const std::uint8_t* qs = blk + 2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = qs[j];
            v[j] = (float(q & 0xF) - 8.0f) * d;
            v[j + 16] = (float(q >> 4) - 8.0f) * d;
        }
    } else if constexpr (Type == kQ4_1) {
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint8_t* qs = blk + 4;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = qs[j];
            v[j] = float(q & 0xF) * d + m;
            v[j + 16] = float(q >> 4) * d + m;
        }
    } else if constexpr (Type == kQ5_1) {
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
        const std::uint8_t* qs = blk + 8;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = qs[j];
            const int xh0 = int((qh >> j) & 1u) << 4;
            const int xh1 = int((qh >> (j + 16)) & 1u) << 4;
            v[j] = float((q & 0xF) | xh0) * d + m;
            v[j + 16] = float((q >> 4) | xh1) * d + m;
        }
    } else if constexpr (Type == kQ5_0) {
        const float d = detail::half_at(blk);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
        const std::uint8_t* qs = blk + 6;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = int(((qh >> j) << 4) & 0x10u);
            const int xh1 = int((qh >> (j + 12)) & 0x10u);
            const int q = qs[j];
            v[j] = (float((q & 0xF) | xh0) - 16.0f) * d;
            v[j + 16] = (float((q >> 4) | xh1) - 16.0f) * d;
        }
    } else if constexpr (Type == kQ8_0) {
        const float d = detail::half_at(blk);
        const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = d * float(int(qs[j]));
    } else if constexpr (Type == kIQ4_NL) {
        const float d = detail::half_at(blk);
        const std::uint8_t* qs = blk + 2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = qs[j];
            v[j] = d * float(kValuesIq4nl[q & 0xF]);
            v[j + 16] = d * float(kValuesIq4nl[q >> 4]);
        }
    } else if constexpr (Type == kMXFP4) {
        const float d = mxfp4_e8m0(blk[0]);
        const std::uint8_t* qs = blk + 1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned q = qs[j];
            v[j] = nvfp4_e2m1(q & 15) * d;
            v[j + 16] = nvfp4_e2m1(q >> 4) * d;
        }
    } else if constexpr (Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST ||
                         Type == kQ6_0_ROCMFPX || Type == kQ8_0_ROCMFPX ||
                         Type == kQ3_0_ROCMFPX || Type == kQ2_0_ROCMFPX ||
                         Type == kQ4_0_ROCMI4) {
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = decode_rocm_block32_value<Type>(blk, j);
    } else {
        static_assert(Type == 0xFFFFFFFFu, "decode32: unsupported type");
    }
}

// Decode one value of a 32-value block for `lane`: lane is the value index 0..31. All lanes
// read contiguous bytes of the block, so every warp load is coalesced across the block.
template <std::uint32_t Type>
__device__ __forceinline__ float decode32_lane(const std::uint8_t* blk, int lane) {
    if constexpr (Type == kQ8_0) {
        const float d = detail::half_at(blk);
        const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        return d * float(int(qs[lane]));
    } else if constexpr (Type == kQ4_1) {
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint8_t q = blk[4 + (lane & 15)];
        const int nib = (lane < 16) ? (q & 15) : (q >> 4);
        return float(nib) * d + m;
    } else if constexpr (Type == kQ5_1) {
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
        const std::uint8_t q = blk[8 + (lane & 15)];
        const int nib = (lane < 16) ? (q & 15) : (q >> 4);
        const int high = int((qh >> lane) & 1u) << 4;
        return float(nib | high) * d + m;
    } else if constexpr (Type == kQ4_0) {
        const float d = detail::half_at(blk);
        const std::uint8_t q = blk[2 + (lane & 15)];
        const int nib = (lane < 16) ? (q & 15) : (q >> 4);
        return (float(nib) - 8.0f) * d;
    } else if constexpr (Type == kQ5_0) {
        const float d = detail::half_at(blk);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
        const std::uint8_t q = blk[6 + (lane & 15)];
        const int nib = (lane < 16) ? (q & 15) : (q >> 4);
        const int high = int((qh >> lane) & 1u) << 4;
        return (float(nib | high) - 16.0f) * d;
    } else if constexpr (Type == kIQ4_NL) {
        const float d = detail::half_at(blk);
        const std::uint8_t q = blk[2 + (lane & 15)];
        const int code = (lane < 16) ? (q & 15) : (q >> 4);
        return d * float(kValuesIq4nl[code]);
    } else if constexpr (Type == kMXFP4) {
        const float d = mxfp4_e8m0(blk[0]);
        const std::uint8_t q = blk[1 + (lane & 15)];
        const int code = (lane < 16) ? (q & 15) : (q >> 4);
        return nvfp4_e2m1(code) * d;
    } else if constexpr (Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST ||
                         Type == kQ6_0_ROCMFPX || Type == kQ8_0_ROCMFPX ||
                         Type == kQ3_0_ROCMFPX || Type == kQ2_0_ROCMFPX ||
                         Type == kQ4_0_ROCMI4) {
        return decode_rocm_block32_value<Type>(blk, lane);
    } else {
        static_assert(Type == 0xFFFFFFFFu, "decode32_lane: unsupported type");
        return 0.0f;
    }
}

// The K index of decoded value `j` (0..7) that `owner` lane holds from decode256.
template <std::uint32_t Type>
__device__ __forceinline__ int decode256_index(int owner, int j) {
    if constexpr (Type == kQ4_K || Type == kQ4_K_NATIVE) {
        const int il = owner >> 3;
        const int ir = owner & 7;
        return 64 * il + 4 * ir + ((j < 4) ? j : (32 + j - 4));
    } else if constexpr (Type == kQ5_K || Type == kQ6_K) {
        return 8 * owner + j;
    } else if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ1_M) {
        const int il = owner >> 3;
        const int ib = owner & 7;
        const int base = 32 * ib + 8 * il;
        return base + ((j < 4) ? j : (Type == kIQ1_M ? j : j));
    } else {
        return 0;
    }
}

// Newer Block256 codecs: decode logical value `j` (0..255) directly from the stored block.
template <std::uint32_t Type>
__device__ __forceinline__ float decode_value_256(const std::uint8_t* blk, int j) {
    const int s = j >> 5;        // 32-value slice 0..7
    const int v = j & 31;        // value within slice
    if constexpr (Type == kQ2_K) {
        const float d = detail::half_at(blk + 80);
        const float dmin = detail::half_at(blk + 82);
        const int h = s >> 2;
        const int jj = s & 3;
        const int code = (int(blk[16 + 32 * h + v]) >> (2 * jj)) & 3;
        const unsigned sc = blk[2 * s + (v >> 4)];
        return d * float(sc & 15u) * float(code) - dmin * float(sc >> 4);
    } else if constexpr (Type == kQ3_K) {
        const float d = detail::half_at(blk + 108);
        const int h = s >> 2;
        const int jj = s & 3;
        const int low = (int(blk[32 + 32 * h + v]) >> (2 * jj)) & 3;
        const int high = (int(blk[v]) >> (4 * h + jj)) & 1;
        const int k = 8 * h + 2 * jj + (v >> 4);
        const int sc = int(((blk[96 + (k & 7)] >> (4 * (k / 8))) & 15u) |
                           (((blk[104 + (k & 3)] >> (2 * (k / 4))) & 3u) << 4)) -
                       32;
        return d * float(sc) * float(low + 4 * high - 4);
    } else if constexpr (Type == kIQ4_XS) {
        const float d = detail::half_at(blk);
        const unsigned sh = detail::load_bytes<std::uint16_t>(blk + 2);
        const unsigned ls =
            ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
            (((sh >> (2 * s)) & 3u) << 4);
        const std::uint8_t q = blk[8 + 16 * s + (v & 15)];
        const int code = (v < 16) ? int(q & 15u) : int(q >> 4);
        return d * float(int(ls) - 32) * float(kValuesIq4nl[code]);
    } else if constexpr (Type == kIQ1_S) {
        const float d = detail::half_at(blk);
        const std::uint16_t qh =
            detail::load_bytes<std::uint16_t>(blk + 34 + 2 * s);
        const int l = v >> 3;
        const int jj = v & 7;
        const unsigned idx = unsigned(blk[2 + 4 * s + l]) |
                             (((unsigned(qh) >> (3 * l)) & 7u) << 8);
        const std::uint32_t grid = kIq1sGridGpu[idx];
        const int code = (jj < 4) ? int((grid >> (8 * jj)) & 0xFu)
                                  : int((grid >> (8 * (jj - 4) + 4)) & 0xFu);
        const float factor = d * float(2 * ((qh >> 12) & 7u) + 1u);
        const float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
        return factor * (float(code) + delta);
    } else if constexpr (Type == kIQ2_S) {
        const float d = detail::half_at(blk);
        const int l = v >> 3;
        const int jj = v & 7;
        const unsigned qh = blk[66 + s];
        const unsigned idx = unsigned(blk[2 + 4 * s + l]) |
                             ((qh << (8 - 2 * l)) & 0x300u);
        const std::uint64_t grid = kIq2sGrid[idx];
        const int gv = int((grid >> (8 * jj)) & 0xFFu);
        const unsigned sign_byte = blk[34 + 4 * s + l];
        const int sign = (sign_byte >> jj) & 1u;
        const unsigned sc = blk[74 + s];
        const float factor = d * (0.5f + float((l < 2) ? (sc & 15u) : (sc >> 4))) * 0.25f;
        return factor * float(gv) * (sign ? -1.0f : 1.0f);
    } else if constexpr (Type == kIQ3_XXS) {
        const float d = detail::half_at(blk);
        const unsigned aux = detail::load_bytes<std::uint32_t>(blk + 66 + 4 * s);
        const int l = v >> 3;
        const int g = (v >> 2) & 1;
        const int jj = v & 3;
        const int gi = blk[2 + 8 * s + 2 * l + g];
        const int gv = int((kIq3xxsGrid[gi] >> (8 * jj)) & 0xFFu);
        const unsigned signs = kSignsIq2xs[(aux >> (7 * l)) & 127u];
        const bool neg = ((signs >> (4 * g + jj)) & 1u) != 0;
        const float factor = d * (0.5f + float(aux >> 28)) * 0.5f;
        return factor * float(gv) * (neg ? -1.0f : 1.0f);
    } else if constexpr (Type == kIQ3_S) {
        const float d = detail::half_at(blk);
        const int g = v >> 2;
        const int jj = v & 3;
        const unsigned qh = blk[66 + s];
        const unsigned idx = unsigned(blk[2 + 8 * s + g]) |
                             (((qh >> g) & 1u) << 8);
        const int gv = int((kIq3sGrid[idx] >> (8 * jj)) & 0xFFu);
        const unsigned sign_byte = blk[74 + 4 * s + (v >> 3)];
        const int sign = (sign_byte >> (v & 7)) & 1u;
        const int sc = (int(blk[106 + (s >> 1)]) >> (4 * (s & 1))) & 15;
        return d * float(1 + 2 * sc) * float(gv) * (sign ? -1.0f : 1.0f);
    } else if constexpr (Type == kTQ1_0) {
        const float d = detail::half_at(blk + 52);
        const std::uint8_t* qs = blk;
        const std::uint8_t* qh = blk + 48;
        int byte = 0, n = 0;
        if (j < 160) {
            n = j / 32;
            byte = qs[j % 32];
        } else if (j < 240) {
            const int t = j - 160;
            n = t / 16;
            byte = qs[32 + (t % 16)];
        } else {
            const int t = j - 240;
            n = t / 4;
            byte = qh[t & 3];
        }
        static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
        const std::uint8_t q = static_cast<std::uint8_t>(byte * kPow3[n]);
        const int xi = (int(q) * 3) >> 8;
        return float(xi - 1) * d;
    } else if constexpr (Type == kTQ2_0) {
        const float d = detail::half_at(blk + 64);
        const int chunk = j >> 7;
        const int rem = j & 127;
        const int l = rem >> 5;
        const int m = rem & 31;
        const unsigned code = (unsigned(blk[chunk * 32 + m]) >> (2 * l)) & 3u;
        return (float(code) - 1.0f) * d;
    } else {
        return 0.0f;
    }
}

__device__ __forceinline__ float decode_ptq1_0_value(const std::uint8_t* blk, int j) {
    static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
    const float d = detail::half_at(blk + 26);
    unsigned q = 0;
    int t = 0;
    if (j < 80) {
        t = j / 16;
        q = blk[j - t * 16];
    } else if (j < 120) {
        const int jj = j - 80;
        t = jj / 8;
        q = blk[16 + jj - t * 8];
    } else {
        const int jj = j - 120;
        t = jj / 2;
        q = blk[24 + (jj - t * 2)];
    }
    const unsigned rem = (q * unsigned(kPow3[t])) & 0xFFu;
    const int digit = int((rem * 3u) >> 8);
    return float(digit - 1) * d;
}

// Decode one value of a 64- or 128-value block format.
template <std::uint32_t Type>
__device__ __forceinline__ float decode_value_small(const std::uint8_t* blk, int j) {
    if constexpr (Type == kQ2_0 || Type == kPQ2_0) {
        const float d = detail::half_at(blk);
        const int code = (int(blk[2 + (j >> 2)]) >> (2 * (j & 3))) & 3;
        return float(code - 1) * d;
    } else if constexpr (Type == kPTQ1_0) {
        return decode_ptq1_0_value(blk, j);
    } else if constexpr (Type == kQ1_0 || Type == kPQ1_0) {
        const float d = detail::half_at(blk);
        return ((blk[2 + (j >> 3)] >> (j & 7)) & 1u) ? d : -d;
    } else if constexpr (Type == kPQ2_0M) {
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const int code = (int(blk[4 + (j >> 2)]) >> (2 * (j & 3))) & 3;
        return m + float(code) * d;
    } else if constexpr (Type == kIQ2_XXS_128) {
        const float df = detail::half_at(blk) * 0.25f;
        const int ib = j >> 5;
        const int l = (j >> 3) & 3;
        const int jj = j & 7;
        const std::uint32_t q2_lo = detail::load_bytes<std::uint32_t>(blk + 2 + 8 * ib);
        const std::uint32_t q2_hi = detail::load_bytes<std::uint32_t>(blk + 2 + 8 * ib + 4);
        const float db = df * (0.5f + float(q2_hi >> 28));
        const std::uint64_t grid = kIq2xxsGrid[(q2_lo >> (8 * l)) & 0xFFu];
        const std::uint32_t signs = kSignsIq2xs[(q2_hi >> (7 * l)) & 127u];
        const float g = float((grid >> (8 * jj)) & 0xFFu);
        return db * g * ((signs & (1u << jj)) ? -1.0f : 1.0f);
    } else if constexpr (Type == kIQ2_XS_128) {
        const float df = detail::half_at(blk) * 0.25f;
        const int ib = j >> 4;
        const int k = (j >> 3) & 1;
        const int jj = j & 7;
        const int l = (blk[34 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
        const float db = df * (0.5f + float(l));
        const std::uint16_t q = detail::load_bytes<std::uint16_t>(blk + 2 + 2 * (2 * ib + k));
        const std::uint64_t grid = kIq2xsGrid[q & 511u];
        const std::uint32_t signs = kSignsIq2xs[q >> 9];
        const float g = float((grid >> (8 * jj)) & 0xFFu);
        return db * g * ((signs & (1u << jj)) ? -1.0f : 1.0f);
    } else {
        return 0.0f;
    }
}

/**
 * @brief Pointers to the small read-only IQ lookup tables used by the block-256 decoders.
 *
 * The tables are normally declared `__constant__`, but on AMD GPUs a divergent constant load
 * (every lane indexing a different entry) is serialized. Kernels that decode IQ formats mirror
 * the tables they need into shared memory once per block and pass this descriptor to
 * `decode128`/`decode256`; callers that do not stage tables use `iq_tables_global()`.
 */
struct IqTables {
    const std::uint32_t* iq3s_grid;   // kIq3sGrid, 512 entries
    const std::uint64_t* iq2s_grid;   // kIq2sGrid, 1024 entries
    const std::uint64_t* iq2xxs_grid; // kIq2xxsGrid, 256 entries
    const std::uint64_t* iq2xs_grid;  // kIq2xsGrid, 512 entries
    const std::uint32_t* iq3xxs_grid; // kIq3xxsGrid, 256 entries
    const std::uint8_t* signs;        // kSignsIq2xs, 128 entries
    const std::int8_t* iq4nl;         // kValuesIq4nl, 16 entries
    const std::uint32_t* iq1s_grid;   // kIq1sGridGpu, 2048 entries
};

__device__ __forceinline__ IqTables iq_tables_global() {
    return IqTables{kIq3sGrid, kIq2sGrid, kIq2xxsGrid, kIq2xsGrid, kIq3xxsGrid, kSignsIq2xs,
                     kValuesIq4nl, kIq1sGridGpu};
}

/**
 * @brief Number of 32-bit shared-memory words needed to mirror the IQ tables of `Type`.
 *
 * The layout packs the tables in this fixed order: IQ grid (u32 words), signs (32 words for
 * 128 bytes), IQ4_NL values (4 words for 16 bytes). Kernels use this compile-time size so
 * only the tables relevant to their template `Type` consume LDS.
 */
template <std::uint32_t Type>
constexpr int iq_table_words() {
    if constexpr (Type == kIQ2_S) return 2048;
    else if constexpr (Type == kIQ2_XS) return 1024;
    else if constexpr (Type == kIQ2_XXS) return 512;
    else if constexpr (Type == kIQ1_S || Type == kIQ1_M) return 2048;
    else if constexpr (Type == kIQ3_S) return 512;
    else if constexpr (Type == kIQ3_XXS) return 256;
    else return 0;
}

/**
 * @brief Mirror the IQ lookup tables needed by `Type` into shared memory and build a descriptor.
 *
 * @param s_grid  Shared array of at least `iq_table_words<Type>()` 32-bit words.
 * @param s_signs Shared array of at least 32 32-bit words (128 sign bytes).
 * @param s_iq4nl Shared array of at least 4 32-bit words (16 IQ4_NL values).
 * @param tid      Thread index in the block; all threads of the block must call this together.
 * @param nthreads Threads per block.
 * @return Descriptor pointing at the shared-memory copies for the tables `Type` needs and at
 *         the global constant tables otherwise.
 */
template <std::uint32_t Type>
__device__ __forceinline__ IqTables load_iq_tables(std::uint32_t* s_grid,
                                                   std::uint8_t* s_signs,
                                                   std::int8_t* s_iq4nl, int tid,
                                                   int nthreads) {
    if constexpr (Type == kIQ2_S) {
        auto* g64 = reinterpret_cast<std::uint64_t*>(s_grid);
        for (int i = tid; i < 1024; i += nthreads) g64[i] = kIq2sGrid[i];
    } else if constexpr (Type == kIQ2_XS) {
        auto* g64 = reinterpret_cast<std::uint64_t*>(s_grid);
        for (int i = tid; i < 512; i += nthreads) g64[i] = kIq2xsGrid[i];
        for (int i = tid; i < 128; i += nthreads) s_signs[i] = kSignsIq2xs[i];
    } else if constexpr (Type == kIQ2_XXS) {
        auto* g64 = reinterpret_cast<std::uint64_t*>(s_grid);
        for (int i = tid; i < 256; i += nthreads) g64[i] = kIq2xxsGrid[i];
        for (int i = tid; i < 128; i += nthreads) s_signs[i] = kSignsIq2xs[i];
    } else if constexpr (Type == kIQ3_S) {
        for (int i = tid; i < 512; i += nthreads) s_grid[i] = kIq3sGrid[i];
    } else if constexpr (Type == kIQ3_XXS) {
        for (int i = tid; i < 256; i += nthreads) s_grid[i] = kIq3xxsGrid[i];
        for (int i = tid; i < 128; i += nthreads) s_signs[i] = kSignsIq2xs[i];
    } else if constexpr (Type == kIQ1_S || Type == kIQ1_M) {
        for (int i = tid; i < 2048; i += nthreads) s_grid[i] = kIq1sGridGpu[i];
    } else if constexpr (Type == kIQ4_NL || Type == kIQ4_XS) {
        for (int i = tid; i < 16; i += nthreads) s_iq4nl[i] = kValuesIq4nl[i];
    }
    IqTables tab = iq_tables_global();
    if constexpr (Type == kIQ2_S) tab.iq2s_grid = reinterpret_cast<const std::uint64_t*>(s_grid);
    else if constexpr (Type == kIQ2_XS) tab.iq2xs_grid = reinterpret_cast<const std::uint64_t*>(s_grid);
    else if constexpr (Type == kIQ2_XXS) tab.iq2xxs_grid = reinterpret_cast<const std::uint64_t*>(s_grid);
    else if constexpr (Type == kIQ1_S || Type == kIQ1_M) tab.iq1s_grid = s_grid;
    else if constexpr (Type == kIQ3_S) tab.iq3s_grid = s_grid;
    else if constexpr (Type == kIQ3_XXS) tab.iq3xxs_grid = s_grid;
    else if constexpr (Type == kIQ4_NL || Type == kIQ4_XS) tab.iq4nl = s_iq4nl;
    if constexpr (Type == kIQ2_XS || Type == kIQ2_XXS || Type == kIQ3_XXS)
        tab.signs = reinterpret_cast<const std::uint8_t*>(s_signs);
    return tab;
}

// Decode one 128-value half of a 256-value superblock across a warp: each lane receives four
// values (K-quant formats). `half` selects K values [0,128) or [128,256); idx is local to 0..127.
template <std::uint32_t Type>
__device__ __forceinline__ void decode128(const std::uint8_t* blk, int half, int lane,
                                          float (&v)[4], int (&idx)[4],
                                          const IqTables& tab) {
    if constexpr (Type == kQ4_K || Type == kQ4_K_NATIVE) {
        const std::uint32_t d2w = detail::load_bytes<std::uint32_t>(blk);
        const float dall = dev::fp16_to_f32(std::uint16_t(d2w & 0xFFFFu));
        const float dmin = dev::fp16_to_f32(std::uint16_t(d2w >> 16));
        const int il = half * 2 + (lane >> 4);
        const int ir = lane & 15;
        const int base = 64 * il + 2 * ir;
        int sc0, m0, sc1, m1;
        if constexpr (Type == kQ4_K) {
            const std::uint32_t w0 = detail::load_bytes<std::uint32_t>(blk + 4);
            const std::uint32_t w1 = detail::load_bytes<std::uint32_t>(blk + 8);
            const std::uint32_t w2 = detail::load_bytes<std::uint32_t>(blk + 12);
            detail::k_scale_min6(w0, w1, w2, il, sc0, m0, sc1, m1);
        } else {
            sc0 = blk[4 + 2 * il]; m0 = blk[12 + 2 * il];
            sc1 = blk[5 + 2 * il]; m1 = blk[13 + 2 * il];
        }
        const float d1 = dall * float(sc0), mm1 = dmin * float(m0);
        const float d2 = dall * float(sc1), mm2 = dmin * float(m1);
        const std::uint16_t q16 =
            detail::load_bytes<std::uint16_t>(blk + (Type == kQ4_K ? 16 : 20) + 32 * il + 2 * ir);
        idx[0] = base - half * 128;
        idx[1] = idx[0] + 1;
        idx[2] = idx[0] + 32;
        idx[3] = idx[0] + 33;
        v[0] = d1 * float(q16 & 0xF) - mm1;
        v[1] = d1 * float((q16 >> 8) & 0xF) - mm1;
        v[2] = d2 * float((q16 >> 4) & 0xF) - mm2;
        v[3] = d2 * float((q16 >> 12) & 0xF) - mm2;
    } else if constexpr (Type == kQ5_K) {
        const std::uint32_t d2w = detail::load_bytes<std::uint32_t>(blk);
        const float dall = dev::fp16_to_f32(std::uint16_t(d2w & 0xFFFFu));
        const float dmin = dev::fp16_to_f32(std::uint16_t(d2w >> 16));
        const std::uint32_t w0 = detail::load_bytes<std::uint32_t>(blk + 4);
        const std::uint32_t w1 = detail::load_bytes<std::uint32_t>(blk + 8);
        const std::uint32_t w2 = detail::load_bytes<std::uint32_t>(blk + 12);
        const int tid = half * 32 + lane;
        const int il = tid >> 4;
        const int ir = tid & 15;
        const int base = 64 * il + 2 * ir;
        int sc0, m0, sc1, m1;
        detail::k_scale_min6(w0, w1, w2, il, sc0, m0, sc1, m1);
        const float d1 = dall * float(sc0), mm1 = dmin * float(m0);
        const float d2 = dall * float(sc1), mm2 = dmin * float(m1);
        const std::uint16_t ql16 =
            detail::load_bytes<std::uint16_t>(blk + 48 + 32 * il + 2 * ir);
        const std::uint16_t qh16 = detail::load_bytes<std::uint16_t>(blk + 16 + 2 * ir);
        const int bit = 2 * il;
        const int qh0 = int((qh16 >> bit) & 1) << 4;
        const int qh1 = int((qh16 >> (bit + 8)) & 1) << 4;
        const int qh2 = int((qh16 >> (bit + 1)) & 1) << 4;
        const int qh3 = int((qh16 >> (bit + 9)) & 1) << 4;
        idx[0] = base - half * 128;
        idx[1] = idx[0] + 1;
        idx[2] = idx[0] + 32;
        idx[3] = idx[0] + 33;
        v[0] = d1 * float((ql16 & 0xF) + qh0) - mm1;
        v[1] = d1 * float(((ql16 >> 8) & 0xF) + qh1) - mm1;
        v[2] = d2 * float(((ql16 >> 4) & 0xF) + qh2) - mm2;
        v[3] = d2 * float(((ql16 >> 12) & 0xF) + qh3) - mm2;
    } else if constexpr (Type == kQ6_K) {
        const std::uint8_t* ql = blk;
        const std::uint8_t* qh = blk + 128;
        const std::int8_t* scales = reinterpret_cast<const std::int8_t*>(blk + 192);
        const float d = detail::half_at(blk + 208);
        const int il = lane;
        const int is = 8 * half + (il >> 4);
        const std::uint8_t* qlp = ql + 64 * half + il;
        const int qhv = qh[32 * half + il];
        const int q0 = qlp[0];
        const int q1 = qlp[32];
        idx[0] = il;
        idx[1] = il + 32;
        idx[2] = il + 64;
        idx[3] = il + 96;
        v[0] = d * float(scales[is + 0]) *
               float(int((q0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
        v[1] = d * float(scales[is + 2]) *
               float(int((q1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
        v[2] = d * float(scales[is + 4]) *
               float(int((q0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32);
        v[3] = d * float(scales[is + 6]) *
               float(int((q1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32);
    } else if constexpr (Type == kQ2_K) {
        // Lane l owns four consecutive values starting at half*128 + 4*l, all inside one
        // 32-value slice; the 4 values share scale, min and code shift.
        const int j0 = half * 128 + 4 * lane;
        const int s = j0 >> 5;
        const int v0 = j0 & 31;
        const int h = s >> 2;
        const int jj = s & 3;
        const unsigned sc = blk[2 * s + (v0 >> 4)];
        const float dw = detail::half_at(blk + 80) * float(sc & 15u);
        const float mb = detail::half_at(blk + 82) * float(sc >> 4);
        const std::uint8_t* cp = blk + 16 + 32 * h + v0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = (int(cp[j]) >> (2 * jj)) & 3;
            idx[j] = 4 * lane + j;
            v[j] = dw * float(code) - mb;
        }
    } else if constexpr (Type == kQ3_K) {
        const int j0 = half * 128 + 4 * lane;
        const int s = j0 >> 5;
        const int v0 = j0 & 31;
        const int h = s >> 2;
        const int jj = s & 3;
        const int kk = 8 * h + 2 * jj + (v0 >> 4);
        const int sc = int(((blk[96 + (kk & 7)] >> (4 * (kk / 8))) & 15u) |
                            (((blk[104 + (kk & 3)] >> (2 * (kk / 4))) & 3u) << 4)) - 32;
        const float fac = detail::half_at(blk + 108) * float(sc);
        const std::uint8_t* lop = blk + 32 + 32 * h + v0;
        const std::uint8_t* hip = blk + v0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int low = (int(lop[j]) >> (2 * jj)) & 3;
            const int high = (int(hip[j]) >> (4 * h + jj)) & 1;
            idx[j] = 4 * lane + j;
            v[j] = fac * float(low + 4 * high - 4);
        }
    } else if constexpr (Type == kIQ4_XS) {
        const int j0 = half * 128 + 4 * lane;
        const int s = j0 >> 5;
        const int v0 = j0 & 31;
        const unsigned sh = detail::load_bytes<std::uint16_t>(blk + 2);
        const unsigned ls =
            ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
            (((sh >> (2 * s)) & 3u) << 4);
        const float fac = detail::half_at(blk) * float(int(ls) - 32);
        const bool high = v0 >= 16;
        const std::uint8_t* qp = blk + 8 + 16 * s + (v0 & 15);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = high ? int(qp[j] >> 4) : int(qp[j] & 15u);
            idx[j] = 4 * lane + j;
            v[j] = fac * float(int(tab.iq4nl[code]));
        }
    } else if constexpr (Type == kIQ3_XXS) {
        const int j0 = half * 128 + 4 * lane;
        const int s = j0 >> 5;
        const int v0 = j0 & 31;
        const int l = v0 >> 3;
        const int g = (v0 >> 2) & 1;
        const std::uint32_t aux = detail::load_bytes<std::uint32_t>(blk + 66 + 4 * s);
        const std::uint32_t signs = tab.signs[(aux >> (7 * l)) & 127u];
        const float fac = detail::half_at(blk) * (0.5f + float(aux >> 28)) * 0.5f;
        const std::uint32_t grid = tab.iq3xxs_grid[blk[2 + 8 * s + 2 * l + g]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gv = float((grid >> (8 * j)) & 0xFFu);
            idx[j] = 4 * lane + j;
            v[j] = fac * gv * (((signs >> (4 * g + j)) & 1u) ? -1.0f : 1.0f);
        }
    } else if constexpr (Type == kIQ3_S) {
        const int j0 = half * 128 + 4 * lane;
        const int s = j0 >> 5;
        const int v0 = j0 & 31;
        const int g = v0 >> 2;
        const int qh = blk[66 + s];
        const int gi = blk[2 + 8 * s + g] | (((qh >> g) & 1) << 8);
        const std::uint32_t grid = tab.iq3s_grid[gi];
        const unsigned sign_byte = blk[74 + 4 * s + (v0 >> 3)];
        const int sbit0 = v0 & 7;
        const int sc = (int(blk[106 + (s >> 1)]) >> (4 * (s & 1))) & 15;
        const float fac = detail::half_at(blk) * float(1 + 2 * sc);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gv = float((grid >> (8 * j)) & 0xFFu);
            idx[j] = 4 * lane + j;
            v[j] = fac * gv * (((sign_byte >> (sbit0 + j)) & 1u) ? -1.0f : 1.0f);
        }
    } else if constexpr (Type == kIQ2_S) {
        const int j0 = half * 128 + 4 * lane;
        const int s = j0 >> 5;
        const int v0 = j0 & 31;
        const int l = v0 >> 3;
        const int jj0 = v0 & 7;
        const int qh = blk[66 + s];
        const int gi = blk[2 + 4 * s + l] | ((qh << (8 - 2 * l)) & 0x300);
        const std::uint64_t grid = tab.iq2s_grid[gi];
        const unsigned sign_byte = blk[34 + 4 * s + l];
        const unsigned sc = blk[74 + s];
        const float fac = detail::half_at(blk) *
            (0.5f + float(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int jj = jj0 + j;
            const float gv = float((grid >> (8 * jj)) & 0xFFu);
            idx[j] = 4 * lane + j;
            v[j] = fac * gv * (((sign_byte >> jj) & 1u) ? -1.0f : 1.0f);
        }
    } else if constexpr (Type == kIQ1_S || Type == kTQ1_0 || Type == kTQ2_0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            idx[j] = 4 * lane + j;
            v[j] = decode_value_256<Type>(blk, half * 128 + idx[j]);
        }
    } else if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ1_M) {
        // Four 32-value codebooks per half: 8 lanes per codebook, each lane takes one iq2/iq1
        // sub-lane (il) and one 4-value part of its eight values.
        const int ib_local = lane >> 3;
        const int ib = half * 4 + ib_local;
        const int sub = lane & 7;
        const int il = sub >> 1;
        const int part = sub & 1;
        const int base_local = 32 * ib_local + 8 * il + 4 * part;
        if constexpr (Type == kIQ2_XXS) {
            const float d0 = detail::half_at(blk);
            const std::uint8_t* q2 = blk + 2 + 8 * ib;
            const std::uint32_t aux32 = detail::load_bytes<std::uint32_t>(q2 + 4);
            const float d = d0 * (0.5f + float(aux32 >> 28)) * 0.25f;
            const std::uint32_t signs = tab.signs[(aux32 >> (7 * il)) & 127u];
            const std::uint64_t grid = tab.iq2xxs_grid[q2[il]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = part * 4 + j;
                const float g = float((grid >> (8 * jj)) & 0xFFu);
                idx[j] = base_local + j;
                v[j] = d * g * ((signs & (1u << jj)) ? -1.0f : 1.0f);
            }
        } else if constexpr (Type == kIQ2_XS) {
            const float d0 = detail::half_at(blk);
            const std::uint16_t q2 =
                detail::load_bytes<std::uint16_t>(blk + 2 + 8 * ib + 2 * il);
            const std::uint8_t sc = blk[66 + ib];
            const float d =
                d0 * (0.5f + float((sc >> (4 * (il >> 1))) & 0xF)) * 0.25f;
            const std::uint32_t signs = tab.signs[q2 >> 9];
            const std::uint64_t grid = tab.iq2xs_grid[q2 & 511u];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = part * 4 + j;
                const float g = float((grid >> (8 * jj)) & 0xFFu);
                idx[j] = base_local + j;
                v[j] = d * g * ((signs & (1u << jj)) ? -1.0f : 1.0f);
            }
        } else {
            const std::uint8_t* qs = blk;
            const std::uint8_t* qh = blk + 32;
            const std::uint8_t* sbytes = blk + 48;
            const std::uint16_t sc0 = detail::load_bytes<std::uint16_t>(sbytes + 0);
            const std::uint16_t sc1 = detail::load_bytes<std::uint16_t>(sbytes + 2);
            const std::uint16_t sc2 = detail::load_bytes<std::uint16_t>(sbytes + 4);
            const std::uint16_t sc3 = detail::load_bytes<std::uint16_t>(sbytes + 6);
            const std::uint16_t sc[4] = {sc0, sc1, sc2, sc3};
            const std::uint16_t scale_bits =
                std::uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                              ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float scale_f16 =
                detail::half_at(reinterpret_cast<const std::uint8_t*>(&scale_bits));
            const int ib16 = 2 * ib + (il >> 1);
            const float d =
                scale_f16 * float(2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7) + 1);
            const std::uint8_t qhb = qh[2 * ib + (il >> 1)];
            const int shift = 4 * (il & 1);
            const float delta =
                (qhb & (0x08u << shift)) ? (-1.125f) : (-0.875f);
            const std::uint32_t grid_index =
                std::uint32_t(qs[4 * ib + il]) | (std::uint32_t((qhb >> shift) & 7) << 8);
            const std::uint32_t grid = tab.iq1s_grid[grid_index];
            const std::uint32_t g = part == 0 ? (grid & 0x0F0F0F0Fu)
                                              : ((grid >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((g >> (8 * j)) & 0xFFu);
                idx[j] = base_local + j;
                v[j] = d * (float(q) + delta);
            }
        }
    } else {
        static_assert(Type == 0xFFFFFFFFu, "decode128: unsupported type");
    }
}

// Four-argument overload for callers that use the global constant tables.
template <std::uint32_t Type>
__device__ __forceinline__ void decode128(const std::uint8_t* blk, int half, int lane,
                                          float (&v)[4], int (&idx)[4]) {
    decode128<Type>(blk, half, lane, v, idx, iq_tables_global());
}

/**
 * @brief Decode a 256-value superblock across a full warp: each lane receives 8 values at `idx`.
 *
 * The order in which lanes decode the block matters because `load_x8`/`load_x8_padded` load
 * the matching activation values. Q2_K, Q3_K, IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S each decode
 * eight consecutive values per lane with one shared scale/sign/grid load per lane (instead of
 * eight independent `decode_value_256` calls), matching the `idx = 8*lane + j` activation order.
 *
 * @param tab Lookup-table pointers (shared-memory copies where the kernel mirrors them).
 */
template <std::uint32_t Type>
__device__ __forceinline__ void decode256(const std::uint8_t* blk, int lane, float (&v)[8],
                                          int (&idx)[8], const IqTables& tab) {
    if constexpr (Type == kQ4_K || Type == kQ4_K_NATIVE) {
        const std::uint32_t d2w = detail::load_bytes<std::uint32_t>(blk);
        const float dall = dev::fp16_to_f32(std::uint16_t(d2w & 0xFFFFu));
        const float dmin = dev::fp16_to_f32(std::uint16_t(d2w >> 16));
        const int il = lane >> 3;
        const int ir = lane & 7;
        const int base = 64 * il + 4 * ir;
        int sc0, m0, sc1, m1;
        if constexpr (Type == kQ4_K) {
            const std::uint32_t w0 = detail::load_bytes<std::uint32_t>(blk + 4);
            const std::uint32_t w1 = detail::load_bytes<std::uint32_t>(blk + 8);
            const std::uint32_t w2 = detail::load_bytes<std::uint32_t>(blk + 12);
            detail::k_scale_min6(w0, w1, w2, il, sc0, m0, sc1, m1);
        } else {
            sc0 = blk[4 + 2 * il]; m0 = blk[12 + 2 * il];
            sc1 = blk[5 + 2 * il]; m1 = blk[13 + 2 * il];
        }
        const float d1 = dall * float(sc0), mm1 = dmin * float(m0);
        const float d2 = dall * float(sc1), mm2 = dmin * float(m1);
        const std::uint32_t q4 =
            detail::load_bytes<std::uint32_t>(blk + (Type == kQ4_K ? 16 : 20) + 32 * il + 4 * ir);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int qb = int((q4 >> (8 * j)) & 0xFFu);
            v[j] = d1 * float(qb & 0xF) - mm1;
            v[j + 4] = d2 * float(qb >> 4) - mm2;
            idx[j] = base + j;
            idx[j + 4] = base + 32 + j;
        }
    } else if constexpr (Type == kQ5_K) {
        // Lane l owns the eight consecutive values [8*l, 8*l+8), all inside one 32-value
        // scale block (j = l >> 2, group g = l & 3): one 6-bit scale/min pair per lane and
        // contiguous 8-byte storage slices (no scattered half-nibble gathers).
        const std::uint32_t d2w = detail::load_bytes<std::uint32_t>(blk);
        const float dall = dev::fp16_to_f32(std::uint16_t(d2w & 0xFFFFu));
        const float dmin = dev::fp16_to_f32(std::uint16_t(d2w >> 16));
        const int j = lane >> 2;
        const int g = lane & 3;
        const int jj = j & 3;
        const std::uint8_t* qp = blk + 4;
        const int qlo = int(qp[jj]);
        const int qmid = int(qp[4 + jj]);
        const int qhi = int(qp[8 + jj]);
        // Branchless unified k4 scale/min decode: upper half (j>=4) pulls its low four
        // bits from qhi and its top two bits from qlo/qmid shifted by 6.
        const int u = j >> 2;
        const int mask = 63 - 60 * u;
        const int sh6 = 6 * u;
        const int sh4 = 4 * u;
        const int sc = (((qlo >> sh6) & mask) << sh4) | ((qhi & 15) * u);
        const int mn = (((qmid >> sh6) & mask) << sh4) | (((qhi >> 4) & 15) * u);
        const float wscale = dall * float(sc);
        const float wbias = -(dmin * float(mn));
        const std::uint64_t ql =
            detail::load_bytes<std::uint64_t>(blk + 48 + 32 * (j >> 1) + 8 * g);
        const std::uint64_t qh = detail::load_bytes<std::uint64_t>(blk + 16 + 8 * g);
        const std::uint64_t nib =
            ((j & 1) ? (ql >> 4) : ql) & 0x0F0F0F0F0F0F0F0FULL;
        const std::uint64_t codes =
            nib | (((qh >> j) & 0x0101010101010101ULL) << 4);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int code = int((codes >> (8 * t)) & 0xFFu);
            idx[t] = 8 * lane + t;
            v[t] = fmaf(wscale, float(code), wbias);
        }
    } else if constexpr (Type == kQ6_K) {
        // Lane l owns the eight consecutive values [8*l, 8*l+8), all sharing one int8
        // 16-value scale (grp = l >> 1), stored as contiguous ql/qh byte slices.
        const int ip = lane >> 4;
        const int q = (lane >> 2) & 3;
        const int j0 = 8 * (lane & 7);
        const std::uint64_t ql =
            detail::load_bytes<std::uint64_t>(blk + 64 * ip + j0);
        const std::uint64_t qh = detail::load_bytes<std::uint64_t>(
            blk + 128 + 32 * ip + 8 * (lane & 3));
        const std::uint64_t nib =
            ((lane & 8) ? (ql >> 4) : ql) & 0x0F0F0F0F0F0F0F0FULL;
        const std::uint64_t codes =
            nib | (((qh >> (2 * q)) & 0x0303030303030303ULL) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
        const float ds = detail::half_at(blk + 208) * float(int(scales[lane >> 1]));
        const float bias = -32.0f * ds;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int code = int((codes >> (8 * t)) & 0xFFu);
            idx[t] = 8 * lane + t;
            v[t] = fmaf(ds, float(code), bias);
        }
    } else if constexpr (Type == kQ2_K) {
        // Lane l owns [8*l, 8*l+8): within one 32-value slice (s = l>>2); halves of the slice
        // share one 4-bit scale (sc = blk[2*s + (lane&3)>>1]).
        const int s = lane >> 2;
        const int h = s >> 2;
        const int jj = s & 3;
        const unsigned sc = blk[2 * s + ((lane & 3) >> 1)];
        const float dw = detail::half_at(blk + 80) * float(sc & 15u);
        const float mb = detail::half_at(blk + 82) * float(sc >> 4);
        const std::uint8_t* cp = blk + 16 + 32 * h + 8 * (lane & 3);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int code = (int(cp[t]) >> (2 * jj)) & 3;
            idx[t] = 8 * lane + t;
            v[t] = dw * float(code) - mb;
        }
    } else if constexpr (Type == kQ3_K) {
        const int s = lane >> 2;
        const int h = s >> 2;
        const int jj = s & 3;
        const int kk = 8 * h + 2 * jj + ((lane & 3) >> 1);
        const int sc = int(((blk[96 + (kk & 7)] >> (4 * (kk / 8))) & 15u) |
                            (((blk[104 + (kk & 3)] >> (2 * (kk / 4))) & 3u) << 4)) - 32;
        const float fac = detail::half_at(blk + 108) * float(sc);
        const int sh = 4 * h + jj;
        const std::uint8_t* lop = blk + 32 + 32 * h + 8 * (lane & 3);
        const std::uint8_t* hip = blk + 8 * (lane & 3);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int low = (int(lop[t]) >> (2 * jj)) & 3;
            const int high = (int(hip[t]) >> sh) & 1;
            idx[t] = 8 * lane + t;
            v[t] = fac * float(low + 4 * high - 4);
        }
    } else if constexpr (Type == kIQ4_XS) {
        const int s = lane >> 2;
        const int lb = lane & 3;
        const unsigned sh = detail::load_bytes<std::uint16_t>(blk + 2);
        const unsigned ls =
            ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
            (((sh >> (2 * s)) & 3u) << 4);
        const float fac = detail::half_at(blk) * float(int(ls) - 32);
        const std::uint8_t* qp = blk + 8 + 16 * s + 8 * (lb & 1);
        const bool high = lb >= 2;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int code = high ? int(qp[t] >> 4) : int(qp[t] & 15u);
            idx[t] = 8 * lane + t;
            v[t] = fac * float(int(tab.iq4nl[code]));
        }
    } else if constexpr (Type == kIQ3_XXS) {
        const int s = lane >> 2;
        const int lb = lane & 3;
        const std::uint32_t aux = detail::load_bytes<std::uint32_t>(blk + 66 + 4 * s);
        const std::uint32_t signs = tab.signs[(aux >> (7 * lb)) & 127u];
        const float fac = detail::half_at(blk) * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const std::uint32_t grid = tab.iq3xxs_grid[blk[2 + 8 * s + 2 * lb + g]];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float gv = float((grid >> (8 * jj)) & 0xFFu);
                const int pos = 4 * g + jj;
                idx[pos] = 8 * lane + pos;
                v[pos] = fac * gv * (((signs >> (4 * g + jj)) & 1u) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (Type == kIQ3_S) {
        const int s = lane >> 2;
        const int g0 = 2 * (lane & 3);
        const int qh = blk[66 + s];
        const int n0 = blk[2 + 8 * s + g0] | (((qh >> g0) & 1) << 8);
        const int n1 = blk[2 + 8 * s + g0 + 1] | (((qh >> (g0 + 1)) & 1) << 8);
        const std::uint32_t grid0 = tab.iq3s_grid[n0];
        const std::uint32_t grid1 = tab.iq3s_grid[n1];
        const unsigned sign_byte = blk[74 + 4 * s + (lane & 3)];
        const float fac = detail::half_at(blk) *
            float(1 + 2 * ((blk[106 + (s >> 1)] >> (4 * (s & 1))) & 15));
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float g0v = float((grid0 >> (8 * t)) & 0xFFu);
            const float g1v = float((grid1 >> (8 * t)) & 0xFFu);
            idx[t] = 8 * lane + t;
            idx[t + 4] = 8 * lane + t + 4;
            v[t] = fac * g0v * ((sign_byte >> t) & 1u ? -1.0f : 1.0f);
            v[t + 4] = fac * g1v * ((sign_byte >> (t + 4)) & 1u ? -1.0f : 1.0f);
        }
    } else if constexpr (Type == kIQ2_S) {
        const int s = lane >> 2;
        const int lb = lane & 3;
        const int qh = blk[66 + s];
        const int gi = blk[2 + 4 * s + lb] | ((qh << (8 - 2 * lb)) & 0x300);
        const std::uint64_t grid = tab.iq2s_grid[gi];
        const unsigned sign_byte = blk[34 + 4 * s + lb];
        const unsigned sc = blk[74 + s];
        const float fac = detail::half_at(blk) *
            (0.5f + float(lb < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float gv = float((grid >> (8 * t)) & 0xFFu);
            idx[t] = 8 * lane + t;
            v[t] = fac * gv * ((sign_byte >> t) & 1u ? -1.0f : 1.0f);
        }
    } else if constexpr (Type == kIQ1_S || Type == kTQ1_0 || Type == kTQ2_0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            idx[j] = 8 * lane + j;
            v[j] = decode_value_256<Type>(blk, idx[j]);
        }
    } else if constexpr (Type == kIQ2_XXS) {
        const float d0 = detail::half_at(blk);
        const int il = lane >> 3;
        const int ib = lane & 7;
        const std::uint8_t* q2 = blk + 2 + 8 * ib;
        const std::uint32_t aux32 = detail::load_bytes<std::uint32_t>(q2 + 4);
        const float d = d0 * (0.5f + float(aux32 >> 28)) * 0.25f;
        const std::uint32_t signs = tab.signs[(aux32 >> (7 * il)) & 127u];
        const std::uint64_t grid = tab.iq2xxs_grid[q2[il]];
        const int base = 32 * ib + 8 * il;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = float((grid >> (8 * j)) & 0xFFu);
            idx[j] = base + j;
            v[j] = d * g * ((signs & (1u << j)) ? -1.0f : 1.0f);
        }
    } else if constexpr (Type == kIQ2_XS) {
        const float d0 = detail::half_at(blk);
        const int il = lane >> 3;
        const int ib = lane & 7;
        const std::uint16_t q2 =
            detail::load_bytes<std::uint16_t>(blk + 2 + 8 * ib + 2 * il);
        const std::uint8_t sc = blk[66 + ib];
        const float d =
            d0 * (0.5f + float((sc >> (4 * (il >> 1))) & 0xF)) * 0.25f;
        const std::uint32_t signs = tab.signs[q2 >> 9];
        const std::uint64_t grid = tab.iq2xs_grid[q2 & 511u];
        const int base = 32 * ib + 8 * il;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = float((grid >> (8 * j)) & 0xFFu);
            idx[j] = base + j;
            v[j] = d * g * ((signs & (1u << j)) ? -1.0f : 1.0f);
        }
    } else if constexpr (Type == kIQ1_M) {
        const int il = lane >> 3;
        const int ib = lane & 7;
        const std::uint8_t* qs = blk;       // 32 bytes
        const std::uint8_t* qh = blk + 32;  // 16 bytes
        const std::uint8_t* sbytes = blk + 48; // 8 bytes = 4 x u16
        const std::uint16_t sc0 = detail::load_bytes<std::uint16_t>(sbytes + 0);
        const std::uint16_t sc1 = detail::load_bytes<std::uint16_t>(sbytes + 2);
        const std::uint16_t sc2 = detail::load_bytes<std::uint16_t>(sbytes + 4);
        const std::uint16_t sc3 = detail::load_bytes<std::uint16_t>(sbytes + 6);
        const std::uint16_t sc[4] = {sc0, sc1, sc2, sc3};
        const std::uint16_t scale_bits =
            std::uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                          ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float scale_f16 = detail::half_at(reinterpret_cast<const std::uint8_t*>(&scale_bits));
        const int ib16 = 2 * ib + (il >> 1);
        const float d =
            scale_f16 * float(2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7) + 1);
        const std::uint8_t qhb = qh[2 * ib + (il >> 1)];
        const int shift = 4 * (il & 1);
        const float delta =
            (qhb & (0x08u << shift)) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
        const std::uint32_t grid_index =
            std::uint32_t(qs[4 * ib + il]) | (std::uint32_t((qhb >> shift) & 7) << 8);
        const std::uint32_t grid = tab.iq1s_grid[grid_index];
        const std::uint32_t g0 = grid & 0x0F0F0F0Fu;
        const std::uint32_t g1 = (grid >> 4) & 0x0F0F0F0Fu;
        const int base = 32 * ib + 8 * il;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = int((g0 >> (8 * j)) & 0xFFu);
            const int q1 = int((g1 >> (8 * j)) & 0xFFu);
            idx[j] = base + j;
            idx[j + 4] = base + 4 + j;
            v[j] = d * (float(q0) + delta);
            v[j + 4] = d * (float(q1) + delta);
        }
    } else {
        static_assert(Type == 0xFFFFFFFFu, "decode256: unsupported type");
    }
}

// Four-argument overload for callers that use the global constant tables.
template <std::uint32_t Type>
__device__ __forceinline__ void decode256(const std::uint8_t* blk, int lane, float (&v)[8],
                                          int (&idx)[8]) {
    decode256<Type>(blk, lane, v, idx, iq_tables_global());
}

// Load the eight activation values that match the decoded v[0..7] ordering of decode256.
// Uses aligned float4/float2 vector loads wherever the superblock layout keeps values contiguous.
template <std::uint32_t Type>
__device__ __forceinline__ void load_x8(const float* xr, int lane, float (&x)[8]) {
    if constexpr (Type == kQ4_K || Type == kQ4_K_NATIVE) {
        const int il = lane >> 3;
        const int ir = lane & 7;
        const int base = 64 * il + 4 * ir;
        const float4 a = *reinterpret_cast<const float4*>(xr + base);
        const float4 b = *reinterpret_cast<const float4*>(xr + base + 32);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else if constexpr (Type == kQ5_K || Type == kQ6_K) {
        const int base = 8 * lane;
        const float4 a = *reinterpret_cast<const float4*>(xr + base);
        const float4 b = *reinterpret_cast<const float4*>(xr + base + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else if constexpr (Type == kQ2_K || Type == kQ3_K || Type == kIQ3_XXS ||
                         Type == kIQ1_S || Type == kIQ3_S || Type == kIQ2_S ||
                         Type == kIQ4_XS || Type == kTQ1_0 || Type == kTQ2_0) {
        const float4 a = *reinterpret_cast<const float4*>(xr + 8 * lane);
        const float4 b = *reinterpret_cast<const float4*>(xr + 8 * lane + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ1_M) {
        const int il = lane >> 3;
        const int ib = lane & 7;
        const int base = 32 * ib + 8 * il;
        const float4 a = *reinterpret_cast<const float4*>(xr + base);
        const float4 b = *reinterpret_cast<const float4*>(xr + base + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else {
        for (int j = 0; j < 8; ++j) x[j] = 0.0f;
    }
}

// Load eight activation values matching decode256's per-lane ordering from a padded shared
// k-block staged with physical offset (k >> 5) * 36 + (k & 31). The 4-float padding removes
// the bank conflicts of the raw [32*ib + 8*il] layouts (especially IQ2_XS / generic 8*lane)
// while keeping every vector load float4/float2 aligned.
template <std::uint32_t Type>
__device__ __forceinline__ void load_x8_padded(const float* sx, int lane, float (&x)[8]) {
    if constexpr (Type == kQ4_K || Type == kQ4_K_NATIVE) {
        const int il = lane >> 3;
        const int ir = lane & 7;
        const int b0 = 2 * il;
        const int off = 4 * ir;
        const float4 a = *reinterpret_cast<const float4*>(sx + b0 * 36 + off);
        const float4 b = *reinterpret_cast<const float4*>(sx + (b0 + 1) * 36 + off);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else if constexpr (Type == kQ5_K || Type == kQ6_K) {
        const int base = (lane >> 2) * 36 + 8 * (lane & 3);
        const float4 a = *reinterpret_cast<const float4*>(sx + base);
        const float4 b = *reinterpret_cast<const float4*>(sx + base + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ1_M) {
        const int il = lane >> 3;
        const int ib = lane & 7;
        const int base = ib * 36 + 8 * il;
        const float4 a = *reinterpret_cast<const float4*>(sx + base);
        const float4 b = *reinterpret_cast<const float4*>(sx + base + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else if constexpr (Type == kQ2_K || Type == kQ3_K || Type == kIQ3_XXS ||
                         Type == kIQ1_S || Type == kIQ3_S || Type == kIQ2_S ||
                         Type == kIQ4_XS || Type == kTQ1_0 || Type == kTQ2_0) {
        const int base = (lane >> 2) * 36 + (lane & 3) * 8;
        const float4 a = *reinterpret_cast<const float4*>(sx + base);
        const float4 b = *reinterpret_cast<const float4*>(sx + base + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = 0.0f;
    }
}

// Load eight activation values as four half2 pairs from a padded shared-memory k-block of
// FP16 values (same physical layout and per-format index mapping as load_x8_padded above).
// Used by the V_DOT2_F32_F16 grouped-MoE path.
template <std::uint32_t Type>
__device__ __forceinline__ void load_x8_h_padded(const __half* sx, int lane,
                                                 __half2 (&x)[4]) {
    if constexpr (Type == kQ4_K || Type == kQ4_K_NATIVE) {
        const int il = lane >> 3;
        const int ir = lane & 7;
        const int b0 = 2 * il;
        const int off = 4 * ir;
        x[0] = *reinterpret_cast<const __half2*>(sx + b0 * 36 + off);
        x[1] = *reinterpret_cast<const __half2*>(sx + b0 * 36 + off + 2);
        x[2] = *reinterpret_cast<const __half2*>(sx + (b0 + 1) * 36 + off);
        x[3] = *reinterpret_cast<const __half2*>(sx + (b0 + 1) * 36 + off + 2);
    } else if constexpr (Type == kQ5_K || Type == kQ6_K) {
        const int base = (lane >> 2) * 36 + 8 * (lane & 3);
        x[0] = *reinterpret_cast<const __half2*>(sx + base);
        x[1] = *reinterpret_cast<const __half2*>(sx + base + 2);
        x[2] = *reinterpret_cast<const __half2*>(sx + base + 4);
        x[3] = *reinterpret_cast<const __half2*>(sx + base + 6);
    } else if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ1_M) {
        const int base = (lane & 7) * 36 + 8 * (lane >> 3);
        x[0] = *reinterpret_cast<const __half2*>(sx + base);
        x[1] = *reinterpret_cast<const __half2*>(sx + base + 2);
        x[2] = *reinterpret_cast<const __half2*>(sx + base + 4);
        x[3] = *reinterpret_cast<const __half2*>(sx + base + 6);
    } else {
        const int base = (lane >> 2) * 36 + (lane & 3) * 8;
        x[0] = *reinterpret_cast<const __half2*>(sx + base);
        x[1] = *reinterpret_cast<const __half2*>(sx + base + 2);
        x[2] = *reinterpret_cast<const __half2*>(sx + base + 4);
        x[3] = *reinterpret_cast<const __half2*>(sx + base + 6);
    }
}

} // namespace rocminfer::ops::ggml
