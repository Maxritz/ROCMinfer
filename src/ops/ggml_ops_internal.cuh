// Shared internal declarations and inline device helpers for src/ops/*.hip TUs.
#pragma once

#include "ops/ggml_kernels.h"
#include "ops/ggml_quant.cuh"
#include "kv/kivi_layout.cuh"
#include "ops/device_math.cuh"
#include "core/hip_check.h"
#include "core/trace_device.cuh"
#include "core/trace_slot.h"
#include "ops/gpu_vocab.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <hip/hip_runtime.h>

namespace rocminfer::ops::ggml {

using namespace dev;

extern int g_device_compute_units;

enum class PrefillTileMode : std::uint8_t {
    None = 0,
    Decode,
    Tile4s,
    Tile64x128,
    Mxfp4,
    Tile2,
    Tile8_128,
    Tile32x128,
    Other,
};


struct OpsDispatchEnv {
    int f16_toks = 0;
    int f16_tpt = 0;
    int f16_rg = 0;
    bool exagemm = false;
    bool cascade_lut = false;
    bool no_multirow_nt = false;
    PrefillTileMode prefill_tile = PrefillTileMode::None;
    int mxfp4_prefill = -1; // -1 unset, 0 off, 1 on
    bool no_f16_dot2 = false;
    bool muse_gemm_128x64 = false;
    bool no_tile2_prefill = false;
    bool sparse_attn = false;
    bool dispatch_log = false;
    bool moe_nt_set = false;
    int moe_nt = 0;
    bool moe_split_gate_up = false;
    bool q8_mmq = false;
    bool q8_tiled_off = false;
    bool no_tile64 = false;
    bool no_sidecar = false;
    bool tile32 = false;
    bool no_tiled_moe = false;
    bool no_tile_attn = false;
    bool no_flash_attn = false;
    char tile_attn_mode = 0;
    bool attn_dot2 = false;
    bool attn_doublebuf = false;
    bool mla_absorb_nt_set = false;
    int mla_absorb_nt = 4;
    bool mla_share_set = false;
    bool mla_share_off = false;
    bool mla_share_decode = false;
    bool mla_heads_set = false;
    int mla_heads = 8;
    bool mla_decode_share_set = false;
    bool mla_decode_share_on = true;
    bool mla_decode_heads_set = false;
    int mla_decode_heads = 4;
    bool mla_decode_split_set = false;
    int mla_decode_split = 0;
};


struct IntRows32 {
    int p[32];
};


struct IntRows64 {
    int p[64];
};


struct PageTableRows32 {
    const std::uint64_t* p[32];
};


OpsDispatchEnv& mutable_ops_dispatch_env();
const OpsDispatchEnv& ops_dispatch_env();

// Cross-TU internal helpers (defined in their respective .hip TUs).
void launch_rot_split_finalize(int R, bool is_rot, const float* state_m, const float* state_l,
                               const float* state_acc, int tokens, int q_heads,
                               int n_chunks, float* out, std::size_t read_bytes,
                               hipStream_t stream);
void launch_bitpacked_gemv_2bit(const std::uint32_t* w_packed, const float* scales,
                                const float* x, int rows, int k, int tokens, float* out,
                                hipStream_t stream);
void launch_ternary_lut_gemv(const std::uint8_t* w_packed, const float* x,
                             int rows, int k, int tokens, float* out,
                             hipStream_t stream);
bool launch_grouped_gate_up_tiled_i8_x2(
    std::uint32_t type, bool geglu,
    const std::uint8_t* const* wg, const std::uint8_t* const* wu, const int* counts,
    const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1,
    int x_tokens, int max_count, const int* x_row_ids, int out_stride, float* out,
    hipStream_t stream);
bool launch_grouped_down_tiled_i8_x2(
    std::uint32_t type,
    const std::uint8_t* const* w, const int* counts, const int* slot_offsets,
    int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1,
    int max_count, float* out, int out_stride, hipStream_t stream);

// Round an FP32 value to the nearest BF16 representable value (ties to even).
__device__ __forceinline__ float bf16_round_rne(float x) {
    return bf16_to_f32(f32_to_bf16_rne(x));
}


// ── Device-side sparse attention mask (LongCat/HiSparse/SPIN/DART) ──────
// When ROCMINFER_RDNA2_SPARSE_ATTN is set, attention kernels call this to
// check whether a (query_pos, key_pos) pair should compute attention.
// This implements the "chunks of data in different extensions" idea at the
// device level: each position pair is a chunk, and the mask determines which
// extension (full compute vs skip) applies.
//
// Patterns supported (selected by env var value):
//   "longcat" — sliding window + global sinks + block-sparse (LongCat, 2608.01662)
//   "window"  — simple sliding window (HiSparse, 2608.07009)
//   "block"   — block-sparse: only attend to same/adjacent blocks (DART, 2608.02032)
//
// When the env var is not set, returns true (attend to all — default).
__device__ __forceinline__ bool sparse_attn_should_attend(
    int query_pos, int key_pos, int seq_len,
    int window_size, int global_tokens, int block_size) {
    // Global tokens (sinks): always attend
    if (key_pos < global_tokens) return true;
    // Sliding window: attend to recent positions
    if (std::abs(query_pos - key_pos) < window_size) return true;
    // Block-sparse: attend to same/adjacent blocks
    int q_block = query_pos / block_size;
    int k_block = key_pos / block_size;
    return std::abs(q_block - k_block) < 2;
}


// Decode eight values for one sub-block (four lanes per 32-value block) matching the manual
// block-32 path of matmul_decode_kernel. Q8_0 values are contiguous eight; other formats split
// into four low-nibble values at x offset 0 and four high-nibble values at x offset 16.
template <std::uint32_t Type>
__device__ __forceinline__ void decode32_sub8(const std::uint8_t* blk, int sub, float (&w)[8]) {
    if constexpr (Type == kQ8_0) {
        const float d = detail::half_at(blk);
        const std::uint8_t* q = blk + 2 + sub * 8;
        const std::uint32_t qlo = detail::load_bytes<std::uint32_t>(q);
        const std::uint32_t qhi = detail::load_bytes<std::uint32_t>(q + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = d * float(int(std::int8_t((qlo >> (8 * j)) & 0xFFu)));
            w[j + 4] = d * float(int(std::int8_t((qhi >> (8 * j)) & 0xFFu)));
        }
    } else {
        const float d = (Type == kMXFP4) ? mxfp4_e8m0(blk[0])
                                         : detail::half_at(blk);
        constexpr int kQOff = (Type == kQ5_0) ? 6 : ((Type == kQ5_1) ? 8 : ((Type == kQ4_1) ? 4 : ((Type == kMXFP4) ? 1 : 2)));
        const std::uint8_t* qp = blk + kQOff + sub * 4;
        const std::uint32_t qw = detail::load_bytes<std::uint32_t>(qp);
        if constexpr (Type == kQ4_0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = d * (float(q & 15) - 8.0f);
                w[j + 4] = d * (float(q >> 4) - 8.0f);
            }
        } else if constexpr (Type == kQ4_1) {
            const float m = detail::half_at(blk + 2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = float(q & 15) * d + m;
                w[j + 4] = float(q >> 4) * d + m;
            }
        } else if constexpr (Type == kQ5_1) {
            const float m = detail::half_at(blk + 2);
            const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
            const int jbase = sub * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                w[j] = float(lo) * d + m;
                w[j + 4] = float(hi) * d + m;
            }
        } else if constexpr (Type == kQ5_0) {
            const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
            const int jbase = sub * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                w[j] = d * (float(lo) - 16.0f);
                w[j + 4] = d * (float(hi) - 16.0f);
            }
        } else if constexpr (Type == kIQ4_NL) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = d * float(kValuesIq4nl[q & 15]);
                w[j + 4] = d * float(kValuesIq4nl[q >> 4]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = nvfp4_e2m1(q & 15) * d;
                w[j + 4] = nvfp4_e2m1(q >> 4) * d;
            }
        }
    }
}


__device__ __forceinline__ float dflash_sanitize(float v) {
    if (!isfinite(v)) return v != v ? 0.0f : (v > 0.0f ? 65504.0f : -65504.0f);
    return v;
}


__device__ __forceinline__ float prefill_fast_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}


// ---------------------------------------------------------------------------
// Int8 activation quantization + RDNA2 dot products for GGML block formats.
// Activations are quantized per 32-value block: x_i ~= sx * xq_i. Weight
// codes stay in their stored nibble/byte layout and feed V_DOT4_I32_I8.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int i8_sdot4(std::uint32_t a, std::uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}


// Per-lane partial float accumulation for one warp row across NROW weight rows
// and NT token rows. Each lane owns a deterministic slice of every block.
__device__ __forceinline__ std::uint32_t iq4nl_lookup4(std::uint32_t nibs) {
    // Map four 4-bit nibbles (one per byte, low 4 bits) to their IQ4_NL int8 table
    // values packed in byte order, using two register byte-permutes instead of an
    // LDS lookup table (no bank conflicts, no per-block table staging).
    constexpr std::uint32_t t03 = 0xBFAD9881u;   // values 0..3
    constexpr std::uint32_t t47 = 0xF6EADDCFu;   // values 4..7
    constexpr std::uint32_t t811 = 0x26190D01u;  // values 8..11
    constexpr std::uint32_t t1215 = 0x71594535u; // values 12..15
    const std::uint32_t sel = nibs & 0x07070707u;
    const std::uint32_t lo = __builtin_amdgcn_perm(t47, t03, sel);
    const std::uint32_t hi = __builtin_amdgcn_perm(t1215, t811, sel);
    const std::uint32_t mask = ((nibs & 0x08080808u) >> 3) * 0xFFu;
    return lo ^ ((lo ^ hi) & mask);
}


// Map four 4-bit MXFP4 (E2M1) codes (one per byte, low 4 bits) to twice their
// decoded value as signed int8, so the result is an exact integer in [-12, 12].
// Two byte permutes pick the magnitude and the negative table, then blend on the
// sign bit (same pattern as iq4nl_lookup4). The per-32 E8M0 scale is applied after
// the int8 dot product as `mxfp4_e8m0(e) * 0.5f`.
__device__ __forceinline__ std::uint32_t mxfp4_code2_lookup4(std::uint32_t nibs) {
    constexpr std::uint32_t kPos03 = 0x03020100u; // 2 * {0, .5, 1, 1.5}
    constexpr std::uint32_t kPos47 = 0x0C080604u; // 2 * {2, 3, 4, 6}
    constexpr std::uint32_t kNeg03 = 0xFDFEFF00u; // 2 * {-0, -.5, -1, -1.5}
    constexpr std::uint32_t kNeg47 = 0xF4F8FAFCu; // 2 * {-2, -3, -4, -6}
    const std::uint32_t sel = nibs & 0x07070707u;
    const std::uint32_t pos = __builtin_amdgcn_perm(kPos47, kPos03, sel);
    const std::uint32_t neg = __builtin_amdgcn_perm(kNeg47, kNeg03, sel);
    const std::uint32_t mask = ((nibs & 0x08080808u) >> 3) * 0xFFu;
    return pos ^ ((pos ^ neg) & mask);
}


// Convert four 4-bit Q4_0 nibbles (in [0..15], one per byte) to signed int8 (nib - 8).
__device__ __forceinline__ std::uint32_t q4_0_signed_bytes4(std::uint32_t nibs) {
    const std::uint32_t b = nibs ^ 0x08080808u;
    return b | ((b & 0x08080808u) * 0x1Eu);
}


// Expand a 4-bit sign mask to four 0xFF/0x00 bytes (bit j -> byte j).
__device__ __forceinline__ std::uint32_t iq_sign_mask4(unsigned nib) {
    return (((nib & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
}


// Apply a packed byte sign mask to small positive grid bytes, producing signed int8 lanes.
// Every IQ grid byte is >= 1, so (byte ^ 0xFF) + 1 never carries between lanes.
__device__ __forceinline__ std::uint32_t iq_signed_grid4(std::uint32_t bytes,
                                                           std::uint32_t mask) {
    return (bytes ^ mask) + (mask & 0x01010101u);
}


template <std::uint32_t Type, int NT, int NROW, bool X2 = false>
__device__ __forceinline__ void dot4_rows_partial(
    const std::uint8_t* const (&wrow)[NROW], int k, int lane,
    const std::int8_t* const (&xq)[NT], const float* const (&sx)[NT],
    const std::int32_t* const (&sumq)[NT], const std::int8_t* const (&xq2)[NT],
    const float* const (&sx2)[NT], const std::int32_t* const (&sumq2)[NT],
    float (&out)[NROW][NT], const std::uint64_t* __restrict__ iq2_grid,
    const std::uint8_t* __restrict__ iq2_signs,
    const std::uint64_t* __restrict__ iq2_masks) {
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;

    if constexpr (Type == kQ8_0) {
        const int blocks = k >> 5;
        const int ngroups = (blocks + 7) >> 3;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        for (int g = 0; g < ngroups; ++g) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            std::uint32_t wc0[NROW], wc1[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 34;
                dw[r] = detail::half_at(blk);
                wc0[r] = detail::load_bytes<std::uint32_t>(blk + 2 + sub * 8);
                wc1[r] = detail::load_bytes<std::uint32_t>(blk + 6 + sub * 8);
            }
            const int off = b * 32 + sub * 8;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint32_t x0 =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xq[t]) + off);
                const std::uint32_t x1 =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xq[t]) + off + 4);
                const float xscale = sx[t][b];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale2 = 0.0f;
                if constexpr (X2) {
                    x0b = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + off);
                    x1b = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + off + 4);
                    xscale2 = sx2[t][b];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(wc0[r], x0, 0);
                    dp = i8_sdot4(wc1[r], x1, dp);
                    float c = dw[r] * xscale * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(wc0[r], x0b, 0);
                        dp2 = i8_sdot4(wc1[r], x1b, dp2);
                        c += dw[r] * xscale2 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ4_NL) {
        // Each lane owns the eight values encoded by four consecutive qs bytes: four low
        // nibbles (block positions 4*sub..+3) and the four matching high nibbles (+16).
        // A 256-entry byte->(low,high) table and two byte permutes replace eight scalar
        // byte-table lookups and bit packing per row.
        const int blocks = k >> 5;
        const int ngroups = (blocks + 7) >> 3;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        for (int g = 0; g < ngroups; ++g) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            std::uint32_t cwlo[NROW], cwhi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 18;
                dw[r] = detail::half_at(blk);
                const std::uint32_t qw =
                    detail::load_bytes<std::uint32_t>(blk + 2 + 4 * sub);
                cwlo[r] = iq4nl_lookup4(qw & 0x0F0F0F0Fu);
                cwhi[r] = iq4nl_lookup4((qw >> 4) & 0x0F0F0F0Fu);
            }
            const int kbase = b * 32 + sub * 4;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + kbase;
                const std::uint32_t xlo = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t xhi = detail::load_bytes<std::uint32_t>(xp + 16);
                const float xscale0 = sx[t][b];
                std::uint32_t xlob = 0, xhib = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + kbase;
                    xlob = detail::load_bytes<std::uint32_t>(xp2);
                    xhib = detail::load_bytes<std::uint32_t>(xp2 + 16);
                    xscale1 = sx2[t][b];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(cwlo[r], xlo, 0);
                    dp = i8_sdot4(cwhi[r], xhi, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(cwlo[r], xlob, 0);
                        dp2 = i8_sdot4(cwhi[r], xhib, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ4_0) {
        const int blocks = k >> 5;
        const int ngroups = (blocks + 7) >> 3;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        for (int g = 0; g < ngroups; ++g) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            std::uint32_t wc0[NROW], wc1[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 18ull;
                dw[r] = detail::half_at(blk);
                const std::uint32_t qw = detail::load_bytes<std::uint32_t>(blk + 2 + sub * 4);
                wc0[r] = q4_0_signed_bytes4(qw & 0x0F0F0F0Fu);
                wc1[r] = q4_0_signed_bytes4((qw >> 4) & 0x0F0F0F0Fu);
            }
            const int kbase = b * 32 + sub * 4;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + kbase;
                const std::uint32_t xlo = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t xhi = detail::load_bytes<std::uint32_t>(xp + 16);
                const float xscale0 = sx[t][b];
                std::uint32_t xlob = 0, xhib = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + kbase;
                    xlob = detail::load_bytes<std::uint32_t>(xp2);
                    xhib = detail::load_bytes<std::uint32_t>(xp2 + 16);
                    xscale1 = sx2[t][b];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(wc0[r], xlo, 0);
                    dp = i8_sdot4(wc1[r], xhi, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(wc0[r], xlob, 0);
                        dp2 = i8_sdot4(wc1[r], xhib, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kMXFP4) {
        // MXFP4: 17-byte blocks {E8M0 scale, 16 bytes of nibbles}. Each lane owns one
        // 32-value block (four lanes per block) and decodes its eight values to exact
        // twice-code int8 [-12, 12] for V_DOT4_I32_I8. The block scale matches the dense
        // A8 tiled64 staging: code2 * (mxfp4_e8m0(e) * 0.5f) * scale_x.
        const int blocks = k >> 5;
        const int ngroups = (blocks + 7) >> 3;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        for (int g = 0; g < ngroups; ++g) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            std::uint32_t wc0[NROW], wc1[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 17ull;
                dw[r] = mxfp4_e8m0(blk[0]) * 0.5f;
                const std::uint32_t qw = detail::load_bytes<std::uint32_t>(blk + 1 + sub * 4);
                wc0[r] = mxfp4_code2_lookup4(qw & 0x0F0F0F0Fu);
                wc1[r] = mxfp4_code2_lookup4((qw >> 4) & 0x0F0F0F0Fu);
            }
            const int kbase = b * 32 + sub * 4;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + kbase;
                const std::uint32_t xlo = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t xhi = detail::load_bytes<std::uint32_t>(xp + 16);
                const float xscale0 = sx[t][b];
                std::uint32_t xlob = 0, xhib = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + kbase;
                    xlob = detail::load_bytes<std::uint32_t>(xp2);
                    xhib = detail::load_bytes<std::uint32_t>(xp2 + 16);
                    xscale1 = sx2[t][b];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(wc0[r], xlo, 0);
                    dp = i8_sdot4(wc1[r], xhi, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(wc0[r], xlob, 0);
                        dp2 = i8_sdot4(wc1[r], xhib, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ4_K) {
        const int blocks = k >> 8;
        const int il = lane >> 3;
        const int ir = lane & 7;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t lo[NROW], hi[NROW];
            float d1[NROW], m1[NROW], d2[NROW], m2[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 144;
                const float dall = detail::half_at(blk);
                const float dmin = detail::half_at(blk + 2);
                int sc0, mn0, sc1, mn1;
                detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                d1[r] = dall * float(sc0);
                m1[r] = dmin * float(mn0);
                d2[r] = dall * float(sc1);
                m2[r] = dmin * float(mn1);
                const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(
                    blk + 16 + 32 * il + 4 * ir);
                lo[r] = q4 & 0x0F0F0F0Fu;
                hi[r] = (q4 >> 4) & 0x0F0F0F0Fu;
            }
            const int xb0 = b * 8 + 2 * il;
            const int xb1 = xb0 + 1;
            const int xpos0 = 64 * il + 4 * ir;
            const int xpos1 = xpos0 + 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::int8_t* xrow = xq[t] + b * 256;
                const std::uint32_t xlo =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos0);
                const std::uint32_t xhi =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos1);
                const float s0 = sx[t][xb0];
                const float s1 = sx[t][xb1];
                float s0b = 0.0f, s1b = 0.0f;
                float sum0b = 0.0f, sum1b = 0.0f;
                std::uint32_t xlob = 0, xhib = 0;
                if constexpr (X2) {
                    const std::int8_t* xrow2 = xq2[t] + b * 256;
                    xlob = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos0);
                    xhib = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos1);
                    s0b = sx2[t][xb0];
                    s1b = sx2[t][xb1];
                    sum0b = float(sumq2[t][xb0]);
                    sum1b = float(sumq2[t][xb1]);
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const int d0 = i8_sdot4(lo[r], xlo, 0);
                    const int d1v = i8_sdot4(hi[r], xhi, 0);
                    float c = d1[r] * s0 * float(d0) + d2[r] * s1 * float(d1v);
                    if (ir == 0) c -= m1[r] * s0 * float(sumq[t][xb0]) +
                                      m2[r] * s1 * float(sumq[t][xb1]);
                    if constexpr (X2) {
                        const int d0b = i8_sdot4(lo[r], xlob, 0);
                        const int d1b = i8_sdot4(hi[r], xhib, 0);
                        float c2 = d1[r] * s0b * float(d0b) + d2[r] * s1b * float(d1b);
                        if (ir == 0) c2 -= m1[r] * s0b * sum0b + m2[r] * s1b * sum1b;
                        c += c2;
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ4_K_NATIVE) {
        // Prepacked Q4_K: scales/mins already unpacked to u8, codes unchanged.
        const int blocks = k >> 8;
        const int il = lane >> 3;
        const int ir = lane & 7;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t lo[NROW], hi[NROW];
            float d1[NROW], m1[NROW], d2[NROW], m2[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 148;
                const float dall = detail::half_at(blk);
                const float dmin = detail::half_at(blk + 2);
                d1[r] = dall * float(blk[4 + 2 * il]);
                m1[r] = dmin * float(blk[12 + 2 * il]);
                d2[r] = dall * float(blk[5 + 2 * il]);
                m2[r] = dmin * float(blk[13 + 2 * il]);
                const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(
                    blk + 20 + 32 * il + 4 * ir);
                lo[r] = q4 & 0x0F0F0F0Fu;
                hi[r] = (q4 >> 4) & 0x0F0F0F0Fu;
            }
            const int xb0 = b * 8 + 2 * il;
            const int xb1 = xb0 + 1;
            const int xpos0 = 64 * il + 4 * ir;
            const int xpos1 = xpos0 + 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::int8_t* xrow = xq[t] + b * 256;
                const std::uint32_t xlo = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xrow) + xpos0);
                const std::uint32_t xhi = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xrow) + xpos1);
                const float s0 = sx[t][xb0];
                const float s1 = sx[t][xb1];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const int d0 = i8_sdot4(lo[r], xlo, 0);
                    const int d1v = i8_sdot4(hi[r], xhi, 0);
                    float c = d1[r] * s0 * float(d0) + d2[r] * s1 * float(d1v);
                    if (ir == 0) c -= m1[r] * s0 * float(sumq[t][xb0]) +
                                      m2[r] * s1 * float(sumq[t][xb1]);
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ5_K) {
        const int blocks = k >> 8;
        const int il = lane >> 3;
        const int ir = lane & 7;
        const int bit0 = 2 * il;
        const int bit1 = 2 * il + 1;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t lo[NROW], hi[NROW];
            float d1[NROW], m1[NROW], d2[NROW], m2[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 176;
                const float dall = detail::half_at(blk);
                const float dmin = detail::half_at(blk + 2);
                int sc0, mn0, sc1, mn1;
                detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                d1[r] = dall * float(sc0);
                m1[r] = dmin * float(mn0);
                d2[r] = dall * float(sc1);
                m2[r] = dmin * float(mn1);
                const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(
                    blk + 48 + 32 * il + 4 * ir);
                const std::uint32_t qh4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                std::uint32_t hb0 = qh4 & (0x01010101u << bit0);
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4 & (0x01010101u << bit1);
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                lo[r] = (q4 & 0x0F0F0F0Fu) | hb0;
                hi[r] = ((q4 >> 4) & 0x0F0F0F0Fu) | hb1;
            }
            const int xb0 = b * 8 + 2 * il;
            const int xb1 = xb0 + 1;
            const int xpos0 = 64 * il + 4 * ir;
            const int xpos1 = xpos0 + 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::int8_t* xrow = xq[t] + b * 256;
                const std::uint32_t xlo =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos0);
                const std::uint32_t xhi =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos1);
                const float s0 = sx[t][xb0];
                const float s1 = sx[t][xb1];
                const float sum0 = float(sumq[t][xb0]);
                const float sum1 = float(sumq[t][xb1]);
                float s0b = 0.0f, s1b = 0.0f, sum0b = 0.0f, sum1b = 0.0f;
                std::uint32_t xlob = 0, xhib = 0;
                if constexpr (X2) {
                    const std::int8_t* xrow2 = xq2[t] + b * 256;
                    xlob = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos0);
                    xhib = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos1);
                    s0b = sx2[t][xb0];
                    s1b = sx2[t][xb1];
                    sum0b = float(sumq2[t][xb0]);
                    sum1b = float(sumq2[t][xb1]);
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const int d0 = i8_sdot4(lo[r], xlo, 0);
                    const int d1v = i8_sdot4(hi[r], xhi, 0);
                    float c = d1[r] * s0 * float(d0) + d2[r] * s1 * float(d1v);
                    if (ir == 0) c -= m1[r] * s0 * sum0 + m2[r] * s1 * sum1;
                    if constexpr (X2) {
                        const int d0b = i8_sdot4(lo[r], xlob, 0);
                        const int d1b = i8_sdot4(hi[r], xhib, 0);
                        float c2 = d1[r] * s0b * float(d0b) + d2[r] * s1b * float(d1b);
                        if (ir == 0) c2 -= m1[r] * s0b * sum0b + m2[r] * s1b * sum1b;
                        c += c2;
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ6_K) {
        const int blocks = k >> 8;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c = lane + pass * 32;
            const int g = c >> 2;
            const int kk = c & 3;
            const int ip = g >> 3;
            const int h = g & 7;
            const int ql_off = 64 * ip + ((h & 2) ? 32 : 0) + (h & 1) * 16 + 4 * kk;
            const int qh_off = 32 * ip + (h & 1) * 16 + 4 * kk;
            const int shift = (h >= 4 ? 4 : 0) + ((h & 2) ? 2 : 0);
            const bool high_nibble = (h >= 4);
            const int xb_rel = c >> 3;
            const int xpos = c * 4;
            for (int b = 0; b < blocks; ++b) {
                std::uint32_t codes[NROW];
                float sw[NROW];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 210;
                    const std::uint32_t qlb =
                        detail::load_bytes<std::uint32_t>(blk + ql_off);
                    const std::uint32_t nib =
                        high_nibble ? ((qlb >> 4) & 0x0F0F0F0Fu)
                                    : (qlb & 0x0F0F0F0Fu);
                    const std::uint32_t qhb =
                        detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
                    const std::uint32_t hb =
                        ((qhb >> shift) & 0x03030303u) << 4;
                    // Convert the unsigned 6-bit code q (0..63) to signed q-32 (-32..31)
                    // bytewise: XOR maps q<->-q range into 0..63; sign-extending bit5 turns
                    // codes >=32 into negative int8 values for V_DOT4_I32_I8.
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    codes[r] = sgn;
                    const std::int8_t* sc =
                        reinterpret_cast<const std::int8_t*>(blk + 192);
                    sw[r] = detail::half_at(blk + 208) * float(sc[g]);
                }
                const int xb = b * 8 + xb_rel;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xq[t] == nullptr) continue;
                    const std::uint32_t x4 = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xq[t]) + b * 256 + xpos);
                    const float xscale = sx[t][xb];
                    std::uint32_t x4b = 0;
                    float xscale2 = 0.0f;
                    if constexpr (X2) {
                        x4b = detail::load_bytes<std::uint32_t>(
                            reinterpret_cast<const std::uint8_t*>(xq2[t]) + b * 256 + xpos);
                        xscale2 = sx2[t][xb];
                    }
#pragma unroll
                    for (int r = 0; r < NROW; ++r) {
                        const int dp = i8_sdot4(codes[r], x4, 0);
                        float v = sw[r] * xscale * float(dp);
                        if constexpr (X2) {
                            const int dp2 = i8_sdot4(codes[r], x4b, 0);
                            v += sw[r] * xscale2 * float(dp2);
                        }
                        out[r][t] += v;
                    }
                }
            }
        }
    } else if constexpr (Type == kIQ3_XXS) {
        // Each lane owns one 8-value group (0..3) of one 32-value slice (0..7):
        // two 4-value grid entries decoded through kIq3xxsGrid with the slice's
        // sign byte; the shared slice scale is d*(0.5+aux>>28)*0.5.
        const int blocks = k >> 8;
        const int group = lane >> 3;   // 8-value group within the 32-value slice
        const int slice = lane & 7;    // 32-value slice == activation block
        const int kbase_in_block = 32 * slice + 8 * group;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 98;
                const float d0 = detail::half_at(blk);
                const std::uint32_t aux =
                    detail::load_bytes<std::uint32_t>(blk + 66 + 4 * slice);
                const std::uint32_t signs = iq2_signs[(aux >> (7 * group)) & 127u];
                const auto* grid32 = reinterpret_cast<const std::uint32_t*>(iq2_grid);
                const std::uint32_t grid0 =
                    grid32[blk[2 + 8 * slice + 2 * group]];
                const std::uint32_t grid1 =
                    grid32[blk[3 + 8 * slice + 2 * group]];
                dw[r] = d0 * (0.5f + float(aux >> 28)) * 0.5f;
                auto decode4 = [](std::uint32_t grid, std::uint32_t nib) {
                    const std::uint32_t mask =
                        ((nib * 0x00204081u) & 0x01010101u) * 0xFFu;
                    return (grid ^ mask) + (mask & 0x01010101u);
                };
                code_lo[r] = decode4(grid0, signs & 0xFu);
                code_hi[r] = decode4(grid1, (signs >> 4) & 0xFu);
            }
            const int xpos = b * 256 + kbase_in_block;
            const int xb = b * 8 + slice;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale = sx[t][xb];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale2 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    x0b = detail::load_bytes<std::uint32_t>(xp2);
                    x1b = detail::load_bytes<std::uint32_t>(xp2 + 4);
                    xscale2 = sx2[t][xb];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float c = dw[r] * xscale * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        c += dw[r] * xscale2 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ2_XXS) {
        // IQ2_XXS grid codes are Â±{8,25,43} (exact int8 values) scaled by one FP32 group
        // scale d = d0*(0.5+scale4)*0.25 per 32-value block. Unpack each lane's 8 codes to
        // two int8x4 words, then dot with the quantized activation block through sdot4.
        const int blocks = k >> 8;
        const int part = lane >> 3;  // 8-value sub-block within a 32-value group
        const int ib = lane & 7;     // 32-value group within the 256-value superblock
        const int kbase_in_block = 32 * ib + 8 * part;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 66;
                const float d0 = detail::half_at(blk);
                const std::uint8_t* q2 = blk + 2 + 8 * ib;
                const std::uint32_t aux32 = detail::load_bytes<std::uint32_t>(q2 + 4);
                dw[r] = d0 * (0.5f + float(aux32 >> 28)) * 0.25f;
                const std::uint64_t grid = iq2_grid[q2[part]];
                const std::uint32_t signs =
                    iq2_signs[(aux32 >> (7 * part)) & 127u];
                auto signed_bytes = [](std::uint32_t bytes, std::uint32_t nibble) {
                    std::uint32_t mask =
                        ((nibble * 0x00204081u) & 0x01010101u) * 0xFFu;
                    // Every grid byte is in {8,25,43}, so (~g + 1) per byte never carries
                    // into the neighbouring byte.
                    return (bytes ^ mask) + (mask & 0x01010101u);
                };
                code_lo[r] = signed_bytes(static_cast<std::uint32_t>(grid), signs & 0xFu);
                code_hi[r] = signed_bytes(static_cast<std::uint32_t>(grid >> 32),
                                          (signs >> 4) & 0xFu);
            }
            const int xpos = b * 256 + kbase_in_block;
            const int xb = b * 8 + ib;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xbptr =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xbptr);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xbptr + 4);
                const float xscale = sx[t][xb];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale2 = 0.0f;
                if constexpr (X2) {
                    const auto* xbptr2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    x0b = detail::load_bytes<std::uint32_t>(xbptr2);
                    x1b = detail::load_bytes<std::uint32_t>(xbptr2 + 4);
                    xscale2 = sx2[t][xb];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float v = dw[r] * xscale * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        v += dw[r] * xscale2 * float(dp2);
                    }
                    out[r][t] += v;
                }
            }
        }
    } else if constexpr (Type == kIQ2_XS) {
        const int blocks = k >> 8;
        const int part = lane >> 3;
        const int ib = lane & 7;
        const int kbase_in_block = 32 * ib + 8 * part;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 74;
                const float d0 = detail::half_at(blk);
                const std::uint16_t q2 = detail::load_bytes<std::uint16_t>(
                    blk + 2 + 8 * ib + 2 * part);
                const std::uint8_t sc = blk[66 + ib];
                dw[r] = d0 * (0.5f + float((sc >> (4 * (part >> 1))) & 0xFu));
                const std::uint64_t grid = iq2_grid[q2 & 511u];
                const std::uint64_t mask = iq2_masks[q2 >> 9];
                const std::uint32_t glo = static_cast<std::uint32_t>(grid);
                const std::uint32_t ghi = static_cast<std::uint32_t>(grid >> 32);
                const std::uint32_t mlo = static_cast<std::uint32_t>(mask);
                const std::uint32_t mhi = static_cast<std::uint32_t>(mask >> 32);
                code_lo[r] = (glo ^ mlo) + (mlo & 0x01010101u);
                code_hi[r] = (ghi ^ mhi) + (mhi & 0x01010101u);
            }
            const int xpos = b * 256 + kbase_in_block;
            const int xb = b * 8 + ib;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint64_t xw = *reinterpret_cast<const std::uint64_t*>(xp);
                const std::uint32_t x0 = static_cast<std::uint32_t>(xw);
                const std::uint32_t x1 = static_cast<std::uint32_t>(xw >> 32);
                const float xscale0 = sx[t][xb] * 0.25f;
                std::uint32_t x0b = 0, x1b = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    const std::uint64_t xw2 = *reinterpret_cast<const std::uint64_t*>(xp2);
                    x0b = static_cast<std::uint32_t>(xw2);
                    x1b = static_cast<std::uint32_t>(xw2 >> 32);
                    xscale1 = sx2[t][xb] * 0.25f;
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ3_S) {
        const int blocks = k >> 8;
        const int s = lane >> 2;
        const int sub = lane & 3;
        const int xpos_in_block = 8 * lane;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 110;
                const int qh = blk[66 + s];
                const int g0 = 2 * sub;
                const int n0 = blk[2 + 8 * s + g0] | (((qh >> g0) & 1) << 8);
                const int n1 = blk[2 + 8 * s + g0 + 1] | (((qh >> (g0 + 1)) & 1) << 8);
                const std::uint32_t grid0 = reinterpret_cast<const std::uint32_t*>(iq2_grid)[n0];
                const std::uint32_t grid1 = reinterpret_cast<const std::uint32_t*>(iq2_grid)[n1];
                const unsigned sign_byte = blk[74 + 4 * s + sub];
                dw[r] = detail::half_at(blk) *
                         float(1 + 2 * ((blk[106 + (s >> 1)] >> (4 * (s & 1))) & 15));
                code_lo[r] = iq_signed_grid4(grid0, iq_sign_mask4(sign_byte & 0xFu));
                code_hi[r] = iq_signed_grid4(grid1, iq_sign_mask4(sign_byte >> 4));
            }
            const int xpos = b * 256 + xpos_in_block;
            const int xb = b * 8 + s;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale0 = sx[t][xb];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const auto* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    x0b = detail::load_bytes<std::uint32_t>(xp2);
                    x1b = detail::load_bytes<std::uint32_t>(xp2 + 4);
                    xscale1 = sx2[t][xb];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ2_S) {
        const int blocks = k >> 8;
        const int s = lane >> 2;
        const int lb = lane & 3;
        const int xpos_in_block = 8 * lane;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 82;
                const int qh = blk[66 + s];
                const int gi = blk[2 + 4 * s + lb] | ((qh << (8 - 2 * lb)) & 0x300);
                const std::uint64_t grid = iq2_grid[gi];
                const unsigned sign_byte = blk[34 + 4 * s + lb];
                const unsigned sc = blk[74 + s];
                dw[r] = detail::half_at(blk) *
                         (0.5f + float(lb < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
                code_lo[r] = iq_signed_grid4(static_cast<std::uint32_t>(grid),
                                              iq_sign_mask4(sign_byte & 0xFu));
                code_hi[r] = iq_signed_grid4(static_cast<std::uint32_t>(grid >> 32),
                                              iq_sign_mask4(sign_byte >> 4));
            }
            const int xpos = b * 256 + xpos_in_block;
            const int xb = b * 8 + s;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale0 = sx[t][xb];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const auto* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    x0b = detail::load_bytes<std::uint32_t>(xp2);
                    x1b = detail::load_bytes<std::uint32_t>(xp2 + 4);
                    xscale1 = sx2[t][xb];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ4_XS) {
        const int blocks = k >> 8;
        const int s = lane >> 2;
        const int lb = lane & 3;
        const int xpos_in_block = 8 * lane;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 136;
                const unsigned sh = detail::load_bytes<std::uint16_t>(blk + 2);
                const unsigned ls =
                    ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
                    (((sh >> (2 * s)) & 3u) << 4);
                dw[r] = detail::half_at(blk) * float(int(ls) - 32);
                const std::uint8_t* qp = blk + 8 + 16 * s + 8 * (lb & 1);
                std::uint32_t w0 = detail::load_bytes<std::uint32_t>(qp);
                std::uint32_t w1 = detail::load_bytes<std::uint32_t>(qp + 4);
                if (lb >= 2) {
                    w0 = (w0 >> 4) & 0x0F0F0F0Fu;
                    w1 = (w1 >> 4) & 0x0F0F0F0Fu;
                } else {
                    w0 &= 0x0F0F0F0Fu;
                    w1 &= 0x0F0F0F0Fu;
                }
                code_lo[r] = iq4nl_lookup4(w0);
                code_hi[r] = iq4nl_lookup4(w1);
            }
            const int xpos = b * 256 + xpos_in_block;
            const int xb = b * 8 + s;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale0 = sx[t][xb];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const auto* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    x0b = detail::load_bytes<std::uint32_t>(xp2);
                    x1b = detail::load_bytes<std::uint32_t>(xp2 + 4);
                    xscale1 = sx2[t][xb];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    }
}


// Expert-grouped, LDS-tiled i8 MoE prefill kernels. Each workgroup decodes a 256-wide K
// slice of one expert's gate/up (or down) rows into int8 codes + FP32 scales once and reuses
// it across up to NT routes of that expert. Warps own contiguous route subsets so warps past
// the expert's active route count skip the dot loop while still participating in the shared
// staging barriers. IQ2_XS codes use the stored 9-bit grid / 7-bit sign fields via the same
// signed-byte formula as dot4_rows_partial; IQ4_NL nibbles use the stored 16-entry code table.
__device__ __forceinline__ std::uint32_t iq2xs_signed_bytes(std::uint32_t bytes,
                                                             std::uint32_t nibble) {
    const std::uint32_t mask = ((nibble * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (bytes ^ mask) + (mask & 0x01010101u);
}


template <std::uint32_t Type>
std::uint64_t grouped_row_bytes(int k) {
    if constexpr (IsBlock256<Type>::value)
        return std::uint64_t(k >> 8) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        return std::uint64_t(k >> 5) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        return std::uint64_t(k >> 6) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        return std::uint64_t(k >> 7) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        return std::uint64_t(k >> 6) * 36;
    else
        return std::uint64_t(k) * BlockBytes<Type>::value;
}


} // namespace rocminfer::ops::ggml
