// Host-side requantization codecs for stored GGML block formats.
//
// Runtime requantization is lossy and opt-in (`-RQ` / EngineOptions::requant_bits): the
// stored blocks of a tensor are decoded to FP32 and re-encoded in a smaller target format
// once, at load time, and the normal target-format kernels consume the result. This header
// owns only the pure codecs; placement and dispatch live in the runtime.
//
// The Q2_K/Q3_K bit layouts mirror the in-tree device decode (`decode_value_256` in
// ggml_quant.cuh); the Q4_K/Q5_K/Q6_K layouts mirror their dot references in ggml_host.h.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ggml_host.h"

namespace rocminfer::ops::host {

namespace requant_detail {
using fp16_to_f32_fn = float (*)(std::uint16_t);

inline float f16_to_f32(std::uint16_t h) { return fp16_to_f32(h); }
inline std::uint16_t f32_to_f16(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp32 = (bits >> 23) & 0xffu;
    std::uint32_t man = bits & 0x7fffffu;
    if (exp32 == 0xffu)
        return static_cast<std::uint16_t>(sign | (man ? 0x7e00u : 0x7c00u)); // NaN / Inf
    if (exp32 == 0) return static_cast<std::uint16_t>(sign); // zero (f32 subnormals flush)
    int exp = int(exp32) - 127 + 15; // fp16 biased exponent
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
        // fp16 subnormal: value = mant10 * 2^-24; significand (with implicit
        // leading 1) shifts right by 14-exp bits, round-to-nearest-even. A
        // carry out of the 10-bit field lands exactly on the min normal
        // encoding (0x0400), so no special case is needed. Shifts >= 25
        // cannot reach half of the smallest subnormal and flush to zero.
        const int shift = 14 - exp;
        if (shift > 24) return static_cast<std::uint16_t>(sign);
        const std::uint32_t m = man | 0x800000u;
        const std::uint32_t half = 1u << (shift - 1);
        const std::uint32_t v = (m >> shift) + ((m & ((half << 1) - 1u)) >
                                                half ||
                                            ((m & ((half << 1) - 1u)) == half &&
                                             ((m >> shift) & 1u))
                                                ? 1u
                                                : 0u);
        return static_cast<std::uint16_t>(sign | v);
    }
    man += 0xfffu + ((man >> 13) & 1u); // round to nearest even on the retained bits
    if (man & 0x800000u) {
        man = 0;
        ++exp;
        if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    return static_cast<std::uint16_t>(sign | (std::uint32_t(exp) << 10) | (man >> 13));
}
inline void store_f16(std::uint8_t* p, float f) {
    const std::uint16_t h = f32_to_f16(f);
    std::memcpy(p, &h, 2);
}
inline std::int32_t quant_round(float v) {
    return static_cast<std::int32_t>(std::lrintf(v));
}
} // namespace requant_detail

// Block geometry of the formats the codec matrix supports (0 = unsupported).
inline int requant_block_elems(std::uint32_t type) {
    switch (type) {
    case 0: return 1;   // F32
    case 1: return 1;   // F16
    case 2: return 32;  // Q4_0
    case 8: return 32;  // Q8_0
    case 10: return 256; // Q2_K
    case 11: return 256; // Q3_K
    case 12: return 256; // Q4_K
    case 13: return 256; // Q5_K
    case 14: return 256; // Q6_K
    default: return 0;
    }
}
inline int requant_block_bytes(std::uint32_t type) {
    switch (type) {
    case 0: return 4;
    case 1: return 2;
    case 2: return 18;
    case 8: return 34;
    case 10: return 84;
    case 11: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    default: return 0;
    }
}
// Bytes a row of `elems` values occupies in `type` (0 when unsupported or not whole blocks).
inline std::uint64_t requant_row_bytes(std::uint32_t type, std::uint64_t elems) {
    const int be = requant_block_elems(type);
    const int bb = requant_block_bytes(type);
    if (be == 0 || elems % std::uint64_t(be) != 0) return 0;
    return elems / std::uint64_t(be) * std::uint64_t(bb);
}

// Decode `elems` values of `type` from src into out (FP32).
inline void requant_decode(std::uint32_t type, const std::uint8_t* src, float* out,
                           std::uint64_t elems) {
    using namespace requant_detail;
    switch (type) {
    case 0:
        std::memcpy(out, src, std::size_t(elems) * 4);
        return;
    case 1:
        for (std::uint64_t i = 0; i < elems; ++i) {
            std::uint16_t h;
            std::memcpy(&h, src + i * 2, 2);
            out[i] = f16_to_f32(h);
        }
        return;
    case 8: {
        for (std::uint64_t b = 0; b < elems / 32; ++b) {
            const std::uint8_t* blk = src + b * 34;
            std::uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            const auto* q = reinterpret_cast<const std::int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + std::size_t(j)] = d * float(q[j]);
        }
        return;
    }
    case 2: {
        for (std::uint64_t b = 0; b < elems / 32; ++b) {
            const std::uint8_t* blk = src + b * 18;
            std::uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (int j = 0; j < 16; ++j) {
                const std::uint8_t v = blk[2 + j];
                out[b * 32 + std::size_t(j)] = d * float(int(v & 15) - 8);
                out[b * 32 + std::size_t(j) + 16] = d * float(int(v >> 4) - 8);
            }
        }
        return;
    }
    case 10: { // Q2_K: scales[16] @0, qs[64] @16, d @80, dmin @82
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const std::uint8_t* blk = src + b * 84;
            const float d = f16_to_f32(std::uint16_t(blk[80] | (blk[81] << 8)));
            const float dmin = f16_to_f32(std::uint16_t(blk[82] | (blk[83] << 8)));
            for (int s = 0; s < 8; ++s) {
                const int h = s >> 2, jj = s & 3;
                for (int v = 0; v < 32; ++v) {
                    const int code = (int(blk[16 + 32 * h + v]) >> (2 * jj)) & 3;
                    const unsigned sc = blk[2 * s + (v >> 4)];
                    out[b * 256 + std::size_t(s * 32 + v)] =
                        d * float(sc & 15u) * float(code) - dmin * float(sc >> 4);
                }
            }
        }
        return;
    }
    case 11: { // Q3_K: hmask[32] @0, qs[64] @32, scales[12] @96, d @108
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const std::uint8_t* blk = src + b * 110;
            const float d = f16_to_f32(std::uint16_t(blk[108] | (blk[109] << 8)));
            for (int s = 0; s < 8; ++s) {
                const int h = s >> 2, jj = s & 3;
                for (int v = 0; v < 32; ++v) {
                    const int low = (int(blk[32 + 32 * h + v]) >> (2 * jj)) & 3;
                    const int high = (int(blk[v]) >> (4 * h + jj)) & 1;
                    const int k = 8 * h + 2 * jj + (v >> 4);
                    const int sc = int(((blk[96 + (k & 7)] >> (4 * (k >> 3))) & 15u) |
                                       (((blk[104 + (k & 3)] >> (2 * (k >> 2))) & 3u) << 4)) -
                                   32;
                    out[b * 256 + std::size_t(s * 32 + v)] =
                        d * float(sc) * float(low + 4 * high - 4);
                }
            }
        }
        return;
    }
    case 12: { // Q4_K
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const std::uint8_t* blk = src + b * 144;
            const float d = f16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const float dmin = f16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* qs = blk + 16;
            for (int j = 0; j < 4; ++j) {
                int sc0, m0, sc1, m1;
                scale_min_k4(scales, 2 * j, sc0, m0);
                scale_min_k4(scales, 2 * j + 1, sc1, m1);
                const float d1 = d * float(sc0), mm1 = dmin * float(m0);
                const float d2 = d * float(sc1), mm2 = dmin * float(m1);
                const std::uint8_t* q = qs + 32 * j;
                for (int l = 0; l < 32; ++l) {
                    out[b * 256 + std::size_t(64 * j + l)] =
                        d1 * float(q[l] & 0xF) - mm1;
                    out[b * 256 + std::size_t(64 * j + l + 32)] = d2 * float(q[l] >> 4) - mm2;
                }
            }
        }
        return;
    }
    case 13: { // Q5_K
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const std::uint8_t* blk = src + b * 176;
            const float d = f16_to_f32(std::uint16_t(blk[0] | (blk[1] << 8)));
            const float dmin = f16_to_f32(std::uint16_t(blk[2] | (blk[3] << 8)));
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* qh = blk + 16;
            const std::uint8_t* ql = blk + 48;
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
                    out[b * 256 + std::size_t(64 * j + l)] =
                        d1 * float((q & 0xF) + ((hi & u1) ? 16 : 0)) - mm1;
                    out[b * 256 + std::size_t(64 * j + l + 32)] =
                        d2 * float((q >> 4) + ((hi & u2) ? 16 : 0)) - mm2;
                }
            }
        }
        return;
    }
    case 14: { // Q6_K
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const std::uint8_t* blk = src + b * 210;
            const float d = f16_to_f32(std::uint16_t(blk[208] | (blk[209] << 8)));
            const std::uint8_t* ql = blk;
            const std::uint8_t* qh = blk + 128;
            const auto* scales = reinterpret_cast<const std::int8_t*>(blk + 192);
            for (int p = 0; p < 256; ++p) {
                const int ip = p >> 7;
                const int nib = (p & 64) ? (ql[64 * ip + (p & 63)] >> 4)
                                        : (ql[64 * ip + (p & 63)] & 15);
                const int hi = (qh[32 * ip + (p & 31)] >> (2 * ((p >> 5) & 3))) & 3;
                const int code = nib | (hi << 4);
                out[b * 256 + std::size_t(p)] = d * float(scales[p >> 4]) * float(code - 32);
            }
        }
        return;
    }
    default:
        break;
    }
}

// True when requant_encode has a case for `type` (Q4_K notably has none: it is
// decodable but RQ4 targets Q4_0; encoding to it would silently write nothing).
inline bool requant_encodable(std::uint32_t type) {
    switch (type) {
    case 1: case 8: case 2: case 10: case 11: case 13: case 14: return true;
    default: return false;
    }
}

// Encode `elems` FP32 values into `type`. Targets used by `-RQ`: F16 (16), Q8_0 (8),
// Q4_0 (4), Q2_K (2), Q3_K (3), Q5_K (5) and Q6_K (6).
inline void requant_encode(std::uint32_t type, const float* in, std::uint8_t* dst,
                           std::uint64_t elems) {
    using namespace requant_detail;
    switch (type) {
    case 1:
        for (std::uint64_t i = 0; i < elems; ++i) {
            const std::uint16_t h = f32_to_f16(in[i]);
            std::memcpy(dst + i * 2, &h, 2);
        }
        return;
    case 8: {
        for (std::uint64_t b = 0; b < elems / 32; ++b) {
            const float* x = in + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
            const float d = amax / 127.0f;
            const float inv = d > 0 ? 1.0f / d : 0.0f;
            std::uint8_t* blk = dst + b * 34;
            const std::uint16_t dh = f32_to_f16(d);
            std::memcpy(blk, &dh, 2);
            auto* q = reinterpret_cast<std::int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) {
                int v = int(std::lrintf(x[j] * inv));
                v = std::clamp(v, -127, 127);
                q[j] = std::int8_t(v);
            }
        }
        return;
    }
    case 2: {
        for (std::uint64_t b = 0; b < elems / 32; ++b) {
            const float* x = in + b * 32;
            float amax = 0.0f;
            int imax = 0;
            for (int j = 0; j < 32; ++j) {
                const float a = std::fabs(x[j]);
                if (a > amax) { amax = a; imax = j; }
            }
            // Standard ggml Q4_0: d = max_signed / -8 so the largest magnitude maps to
            // code 0 or 15 exactly.
            const float d = x[imax] / -8.0f;
            const float inv = d != 0 ? 1.0f / d : 0.0f;
            std::uint8_t* blk = dst + b * 18;
            const std::uint16_t dh = f32_to_f16(d);
            std::memcpy(blk, &dh, 2);
            std::uint8_t nib[32];
            for (int j = 0; j < 32; ++j) {
                int v = int(std::lrintf(x[j] * inv)) + 8;
                nib[j] = static_cast<std::uint8_t>(std::clamp(v, 0, 15));
            }
            for (int j = 0; j < 16; ++j)
                blk[2 + j] = static_cast<std::uint8_t>((nib[j] & 15u) | ((nib[j + 16] & 15u) << 4));
        }
        return;
    }
    case 10: { // Q2_K: per-16-value affine groups, 4-bit scale/min nibbles.
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const float* x = in + b * 256;
            float gs[16], gm[16];
            for (int g = 0; g < 16; ++g) {
                float mn = x[16 * g], mx = x[16 * g];
                for (int l = 1; l < 16; ++l) {
                    mn = std::min(mn, x[16 * g + l]);
                    mx = std::max(mx, x[16 * g + l]);
                }
                gs[g] = (mx - mn) / 3.0f;
                gm[g] = std::max(0.0f, -mn);
            }
            float dmax = 0.0f, mmin = 0.0f;
            for (int g = 0; g < 16; ++g) {
                dmax = std::max(dmax, gs[g]);
                mmin = std::max(mmin, gm[g]);
            }
            const float d = dmax / 15.0f;
            const float dmin = mmin / 15.0f;
            std::uint8_t* blk = dst + b * 84;
            std::memset(blk, 0, 84);
            for (int g = 0; g < 16; ++g) {
                const int sc = d > 0 ? std::clamp(quant_round(gs[g] / d), 1, 15) : 0;
                const int mn = dmin > 0 ? std::clamp(quant_round(gm[g] / dmin), 0, 15) : 0;
                blk[g] = static_cast<std::uint8_t>(sc | (mn << 4));
            }
            for (int s = 0; s < 8; ++s) {
                for (int v = 0; v < 32; ++v) {
                    const int j = s * 32 + v;
                    const int g = 2 * s + (v >> 4);
                    const float dl = d * float(blk[g] & 15);
                    const float ml = dmin * float(blk[g] >> 4);
                    const int code =
                        dl > 0 ? std::clamp(quant_round((x[j] + ml) / dl), 0, 3) : 0;
                    blk[16 + 32 * (s >> 2) + v] |= std::uint8_t(code << (2 * (s & 3)));
                }
            }
            store_f16(blk + 80, d);
            store_f16(blk + 82, dmin);
        }
        return;
    }
    case 11: { // Q3_K: 6-bit signed group scales, 3-bit signed codes.
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const float* x = in + b * 256;
            float gmax[16] = {0.0f};
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31;
                const int k = 8 * (s >> 2) + 2 * (s & 3) + (v >> 4);
                gmax[k] = std::max(gmax[k], std::fabs(x[j]));
            }
            float dmax = 0.0f;
            for (int k = 0; k < 16; ++k) dmax = std::max(dmax, gmax[k]);
            const float d = dmax > 0 ? dmax / (4.0f * 31.0f) : 0.0f;
            int s6[16];
            for (int k = 0; k < 16; ++k)
                s6[k] = d > 0 ? std::clamp(quant_round(gmax[k] / (4.0f * d)), 1, 31) : 0;
            std::uint8_t* blk = dst + b * 110;
            std::memset(blk, 0, 110);
            for (int k = 0; k < 16; ++k) {
                const int sv = s6[k] + 32; // decode subtracts 32
                blk[96 + (k & 7)] |= std::uint8_t((sv & 15) << (4 * (k >> 3)));
                blk[104 + (k & 3)] |= std::uint8_t(((sv >> 4) & 3) << (2 * (k >> 2)));
            }
            for (int j = 0; j < 256; ++j) {
                const int s = j >> 5, v = j & 31, h = s >> 2, jj = s & 3;
                const int k = 8 * h + 2 * jj + (v >> 4);
                const float dl = d * float(s6[k]);
                const int q = dl > 0 ? std::clamp(quant_round(x[j] / dl), -4, 3) : 0;
                const int low = q & 3;
                const int high = q >= 0 ? 1 : 0;
                blk[32 + 32 * h + v] |= std::uint8_t(low << (2 * jj));
                blk[v] |= std::uint8_t(high << (4 * h + jj));
            }
            store_f16(blk + 108, d);
        }
        return;
    }
    case 13: { // Q5_K
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const float* x = in + b * 256;
            float gs[8], gm[8];
            for (int g = 0; g < 8; ++g) {
                float mn = x[32 * g], mx = x[32 * g];
                for (int l = 1; l < 32; ++l) {
                    mn = std::min(mn, x[32 * g + l]);
                    mx = std::max(mx, x[32 * g + l]);
                }
                gs[g] = (mx - mn) / 31.0f;
                gm[g] = std::max(0.0f, -mn);
            }
            float smax = 0.0f, mmax = 0.0f;
            for (int g = 0; g < 8; ++g) {
                smax = std::max(smax, gs[g]);
                mmax = std::max(mmax, gm[g]);
            }
            const float d = smax / 63.0f;
            const float dmin = mmax / 63.0f;
            int sc[8], mn8[8];
            for (int g = 0; g < 8; ++g) {
                sc[g] = d > 0 ? std::clamp(quant_round(gs[g] / d), 1, 63) : 0;
                mn8[g] = dmin > 0 ? std::clamp(quant_round(gm[g] / dmin), 0, 63) : 0;
            }
            std::uint8_t* blk = dst + b * 176;
            std::memset(blk, 0, 176);
            store_f16(blk, d);
            store_f16(blk + 2, dmin);
            std::uint8_t* q = blk + 4;
            for (int j = 0; j < 4; ++j) {
                q[j] = static_cast<std::uint8_t>(sc[j] & 63);
                q[j + 4] = static_cast<std::uint8_t>(mn8[j] & 63);
                q[j + 8] = static_cast<std::uint8_t>((sc[j + 4] & 0xF) | ((mn8[j + 4] & 0xF) << 4));
            }
            for (int j = 0; j < 4; ++j) {
                q[j] |= static_cast<std::uint8_t>((sc[j + 4] >> 4) << 6);
                q[j + 4] |= static_cast<std::uint8_t>((mn8[j + 4] >> 4) << 6);
            }
            for (int jq = 0; jq < 4; ++jq) {
                const float dl0 = d * float(sc[2 * jq]), ml0 = dmin * float(mn8[2 * jq]);
                const float dl1 = d * float(sc[2 * jq + 1]), ml1 = dmin * float(mn8[2 * jq + 1]);
                for (int l = 0; l < 32; ++l) {
                    const int c0 = dl0 > 0
                                       ? std::clamp(quant_round((x[64 * jq + l] + ml0) / dl0), 0, 31)
                                       : 0;
                    const int c1 = dl1 > 0
                                       ? std::clamp(quant_round((x[64 * jq + l + 32] + ml1) / dl1), 0, 31)
                                       : 0;
                    blk[48 + 32 * jq + l] = static_cast<std::uint8_t>((c0 & 15) | ((c1 & 15) << 4));
                    blk[16 + l] |= static_cast<std::uint8_t>(((c0 >> 4) << (2 * jq)) |
                                                            ((c1 >> 4) << (2 * jq + 1)));
                }
            }
        }
        return;
    }
    case 14: { // Q6_K
        for (std::uint64_t b = 0; b < elems / 256; ++b) {
            const float* x = in + b * 256;
            float gmax[16] = {0.0f};
            for (int g = 0; g < 16; ++g)
                for (int l = 0; l < 16; ++l) gmax[g] = std::max(gmax[g], std::fabs(x[16 * g + l]));
            float dmax = 0.0f;
            for (int g = 0; g < 16; ++g) dmax = std::max(dmax, gmax[g]);
            const float d = dmax > 0 ? dmax / (127.0f * 31.0f) : 0.0f;
            int sc[16];
            for (int g = 0; g < 16; ++g)
                sc[g] = d > 0 ? std::clamp(quant_round(gmax[g] / (31.0f * d)), 1, 127) : 0;
            std::uint8_t* blk = dst + b * 210;
            std::memset(blk, 0, 210);
            for (int g = 0; g < 16; ++g)
                reinterpret_cast<std::int8_t*>(blk + 192)[g] = static_cast<std::int8_t>(sc[g]);
            for (int p = 0; p < 256; ++p) {
                const float dl = d * float(sc[p >> 4]);
                const int code =
                    dl > 0 ? std::clamp(quant_round(x[p] / dl) + 32, 0, 63) : 32;
                const int ip = p >> 7;
                const int nib = code & 15;
                const int hi = code >> 4;
                if (p & 64)
                    blk[64 * ip + (p & 63)] |= std::uint8_t(nib << 4);
                else
                    blk[64 * ip + (p & 63)] |= std::uint8_t(nib);
                blk[128 + 32 * ip + (p & 31)] |= std::uint8_t(hi << (2 * ((p >> 5) & 3)));
            }
            store_f16(blk + 208, d);
        }
        return;
    }
    default:
        return;
    }
}

// Decode src, re-encode as dst. Returns false when either side is unsupported or the
// element count is not whole blocks. Chunks the intermediate to bound temporary memory.
inline bool requant_blocks(std::uint32_t src_type, std::uint32_t dst_type,
                           const std::uint8_t* src, std::uint8_t* dst, std::uint64_t elems) {
    const int sbe = requant_block_elems(src_type);
    const int dbe = requant_block_elems(dst_type);
    if (sbe == 0 || dbe == 0) return false;
    if (!requant_encodable(dst_type)) return false;
    if (elems % std::uint64_t(sbe) != 0 || elems % std::uint64_t(dbe) != 0) return false;
    const std::uint64_t chunk = 8192; // multiple of 256
    std::vector<float> tmp(static_cast<std::size_t>(chunk));
    std::uint64_t done = 0;
    while (done < elems) {
        const std::uint64_t n = std::min(chunk, elems - done);
        requant_decode(src_type, src + done / std::uint64_t(sbe) * std::uint64_t(requant_block_bytes(src_type)),
                       tmp.data(), n);
        requant_encode(dst_type, tmp.data(),
                       dst + done / std::uint64_t(dbe) * std::uint64_t(requant_block_bytes(dst_type)),
                       n);
        done += n;
    }
    return true;
}

} // namespace rocminfer::ops::host

