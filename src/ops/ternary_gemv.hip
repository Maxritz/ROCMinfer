#include "ops/ggml_kernels.h"
#include "ops/ggml_quant.cuh"
#include "core/hip_check.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace rocminfer::ops::ggml {
namespace {

// Fast GPU GEMV / small-batch (tokens 1..8) kernels for PTQ1_0 (143), PQ2_0 (142),
// TQ1_0 (34), and TQ2_0 (35).
// Uses Walk (__builtin_amdgcn_perm + base-3 carry-less multiply) + pure register byte
// extraction for PTQ1_0/TQ1_0 (no shared-memory LUT bank conflicts), and word-parallel
// 2-bit extraction for PQ2_0/TQ2_0, with K-strip padded LDS activation staging so all
// 16 rows in a CTA reuse X from LDS with zero global re-reads across arbitrary K widths
// (2048, 5120, 6144, 11008, 17408, ...).

struct Walk4 {
    std::uint32_t lo;
    std::uint32_t hi;
};

__device__ __forceinline__ Walk4 walk4_start(std::uint32_t word) {
    Walk4 w;
    w.lo = __builtin_amdgcn_perm(0u, word, 0x04010400u); // [w0, 0, w1, 0]
    w.hi = __builtin_amdgcn_perm(0u, word, 0x04030402u); // [w2, 0, w3, 0]
    return w;
}

template <bool Last>
__device__ __forceinline__ std::uint32_t walk4_next(Walk4& w) {
    const std::uint32_t lo = w.lo * 3u;
    const std::uint32_t hi = w.hi * 3u;
    if constexpr (!Last) {
        w.lo = lo & 0x00ff00ffu;
        w.hi = hi & 0x00ff00ffu;
    }
    return __builtin_amdgcn_perm(hi, lo, 0x07050301u); // [lo.b1, lo.b3, hi.b1, hi.b3]
}

__device__ __forceinline__ float4 trits_to_f4(std::uint32_t digits) {
    return make_float4(
        static_cast<float>(static_cast<int>(digits & 0xFFu) - 1),
        static_cast<float>(static_cast<int>((digits >> 8) & 0xFFu) - 1),
        static_cast<float>(static_cast<int>((digits >> 16) & 0xFFu) - 1),
        static_cast<float>(static_cast<int>((digits >> 24) & 0xFFu) - 1));
}

__device__ __forceinline__ float4 decode_pq2_f4(std::uint32_t word, int shift) {
    return make_float4(
        static_cast<float>(static_cast<int>((word >> shift) & 3u) - 1),
        static_cast<float>(static_cast<int>((word >> (shift + 2)) & 3u) - 1),
        static_cast<float>(static_cast<int>((word >> (shift + 4)) & 3u) - 1),
        static_cast<float>(static_cast<int>((word >> (shift + 6)) & 3u) - 1));
}

__device__ __forceinline__ float4 decode_tq2_f4(std::uint32_t word, int l) {
    const int s = 2 * l;
    return make_float4(
        static_cast<float>(static_cast<int>((word >> s) & 3u) - 1),
        static_cast<float>(static_cast<int>((word >> (s + 8)) & 3u) - 1),
        static_cast<float>(static_cast<int>((word >> (s + 16)) & 3u) - 1),
        static_cast<float>(static_cast<int>((word >> (s + 24)) & 3u) - 1));
}

// Padded stride per 128-float activation chunk in LDS (eliminates 32-bank conflicts).
constexpr int kLdsChunkStride = 132;

template <int NT>
__device__ __forceinline__ void accum_f4_lds(const float4& wv, const float* __restrict__ x_lds,
                                             int tok_stride, int off, float (&part)[NT]) {
    float4 xv[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        xv[t] = *reinterpret_cast<const float4*>(x_lds + t * tok_stride + off);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        part[t] = fmaf(wv.x, xv[t].x, part[t]);
        part[t] = fmaf(wv.y, xv[t].y, part[t]);
        part[t] = fmaf(wv.z, xv[t].z, part[t]);
        part[t] = fmaf(wv.w, xv[t].w, part[t]);
    }
}

template <int NT>
__device__ __forceinline__ void block_dot_ptq1_0(const std::uint8_t* blk,
                                                 const float* __restrict__ xb,
                                                 int tok_stride, float (&acc)[NT]) {
    const auto* wp = reinterpret_cast<const std::uint32_t*>(blk);
    std::uint32_t w[7];
#pragma unroll
    for (int i = 0; i < 7; ++i) w[i] = wp[i];

    float part[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) part[t] = 0.0f;

    Walk4 q0 = walk4_start(w[0]);
    Walk4 q1 = walk4_start(w[1]);
    Walk4 q2 = walk4_start(w[2]);
    Walk4 q3 = walk4_start(w[3]);
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        const std::uint32_t d0 = (n == 4) ? walk4_next<true>(q0) : walk4_next<false>(q0);
        const std::uint32_t d1 = (n == 4) ? walk4_next<true>(q1) : walk4_next<false>(q1);
        const std::uint32_t d2 = (n == 4) ? walk4_next<true>(q2) : walk4_next<false>(q2);
        const std::uint32_t d3 = (n == 4) ? walk4_next<true>(q3) : walk4_next<false>(q3);
        const int base = n * 16;
        accum_f4_lds<NT>(trits_to_f4(d0), xb, tok_stride, base + 0, part);
        accum_f4_lds<NT>(trits_to_f4(d1), xb, tok_stride, base + 4, part);
        accum_f4_lds<NT>(trits_to_f4(d2), xb, tok_stride, base + 8, part);
        accum_f4_lds<NT>(trits_to_f4(d3), xb, tok_stride, base + 12, part);
    }
    Walk4 q4 = walk4_start(w[4]);
    Walk4 q5 = walk4_start(w[5]);
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        const std::uint32_t d4 = (n == 4) ? walk4_next<true>(q4) : walk4_next<false>(q4);
        const std::uint32_t d5 = (n == 4) ? walk4_next<true>(q5) : walk4_next<false>(q5);
        const int base = 80 + n * 8;
        accum_f4_lds<NT>(trits_to_f4(d4), xb, tok_stride, base + 0, part);
        accum_f4_lds<NT>(trits_to_f4(d5), xb, tok_stride, base + 4, part);
    }
    std::uint32_t h = __builtin_amdgcn_perm(0u, w[6], 0x04010400u);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const std::uint32_t m0 = h * 3u;
        h = m0 & 0x00ff00ffu;
        const std::uint32_t m1 = h * 3u;
        h = m1 & 0x00ff00ffu;
        const std::uint32_t dqh = __builtin_amdgcn_perm(m1, m0, 0x07050301u);
        accum_f4_lds<NT>(trits_to_f4(dqh), xb, tok_stride, 120 + pair * 4, part);
    }
    const float d = dev::fp16_to_f32(static_cast<std::uint16_t>(w[6] >> 16));
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = fmaf(part[t], d, acc[t]);
}

template <int NT>
__device__ __forceinline__ void block_dot_pq2_0(const std::uint8_t* blk,
                                                const float* __restrict__ xb,
                                                int tok_stride, float (&acc)[NT]) {
    float part[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) part[t] = 0.0f;

#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const std::uint32_t word = detail::load_bytes<std::uint32_t>(blk + 2 + 4 * w);
        const int base = w * 16;
        accum_f4_lds<NT>(decode_pq2_f4(word, 0), xb, tok_stride, base + 0, part);
        accum_f4_lds<NT>(decode_pq2_f4(word, 8), xb, tok_stride, base + 4, part);
        accum_f4_lds<NT>(decode_pq2_f4(word, 16), xb, tok_stride, base + 8, part);
        accum_f4_lds<NT>(decode_pq2_f4(word, 24), xb, tok_stride, base + 12, part);
    }
    const float d = detail::half_at(blk);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = fmaf(part[t], d, acc[t]);
}

template <int NT>
__device__ __forceinline__ void block_dot_tq1_0(const std::uint8_t* blk,
                                                const float* __restrict__ xb0,
                                                const float* __restrict__ xb1,
                                                int tok_stride, float (&acc)[NT]) {
    float part[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) part[t] = 0.0f;

    // qs[0..31]: 8 dwords -> 5 trit layers at stride 32 (elems 0..159).
    // Elem 0..127 live in xb0 (offset 0..127), elem 128..159 live in xb1 (offset 0..31).
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        Walk4 w = walk4_start(detail::load_bytes<std::uint32_t>(blk + 4 * g));
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const std::uint32_t dig = walk4_next<false>(w);
            accum_f4_lds<NT>(trits_to_f4(dig), xb0, tok_stride, n * 32 + 4 * g, part);
        }
        const std::uint32_t dig4 = walk4_next<true>(w);
        accum_f4_lds<NT>(trits_to_f4(dig4), xb1, tok_stride, 4 * g, part);
    }
    // qs[32..47]: 4 dwords -> 5 trit layers at stride 16 (elems 160..239 -> xb1 + 32..111).
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        Walk4 w = walk4_start(detail::load_bytes<std::uint32_t>(blk + 32 + 4 * g));
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            const std::uint32_t dig = (n == 4) ? walk4_next<true>(w) : walk4_next<false>(w);
            accum_f4_lds<NT>(trits_to_f4(dig), xb1, tok_stride, 32 + n * 16 + 4 * g, part);
        }
    }
    // qh[0..3]: 1 dword -> 4 trit layers at stride 4 (elems 240..255 -> xb1 + 112..127).
    {
        Walk4 w = walk4_start(detail::load_bytes<std::uint32_t>(blk + 48));
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const std::uint32_t dig = (n == 3) ? walk4_next<true>(w) : walk4_next<false>(w);
            accum_f4_lds<NT>(trits_to_f4(dig), xb1, tok_stride, 112 + n * 4, part);
        }
    }
    const float d = detail::half_at(blk + 52);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = fmaf(part[t], d, acc[t]);
}

template <int NT>
__device__ __forceinline__ void block_dot_tq2_0(const std::uint8_t* blk,
                                                const float* __restrict__ xb0,
                                                const float* __restrict__ xb1,
                                                int tok_stride, float (&acc)[NT]) {
    float part[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) part[t] = 0.0f;

    // chunk 0 -> xb0 (elems 0..127), chunk 1 -> xb1 (elems 128..255)
#pragma unroll
    for (int m4 = 0; m4 < 8; ++m4) {
        const std::uint32_t w0 = detail::load_bytes<std::uint32_t>(blk + 4 * m4);
        const std::uint32_t w1 = detail::load_bytes<std::uint32_t>(blk + 32 + 4 * m4);
        const int off = 4 * m4;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            accum_f4_lds<NT>(decode_tq2_f4(w0, l), xb0, tok_stride, l * 32 + off, part);
            accum_f4_lds<NT>(decode_tq2_f4(w1, l), xb1, tok_stride, l * 32 + off, part);
        }
    }
    const float d = detail::half_at(blk + 64);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = fmaf(part[t], d, acc[t]);
}

template <std::uint32_t Type, int NT, int StripChunks128>
__launch_bounds__(256) __global__ void ternary_gemv_kernel(
    const std::uint8_t* __restrict__ weight, int rows, int k,
    const float* __restrict__ x, int tokens, int out_stride,
    float* __restrict__ out) {
    constexpr int kBlockElems = (Type == kTQ1_0 || Type == kTQ2_0) ? 256 : 128;
    constexpr int kBlockBytes = BlockBytes<Type>::value;
    constexpr int kGroup = 16;              // 16 threads cooperatively reduce 1 row
    constexpr int kRowsPerCta = 256 / kGroup; // 16 rows per CTA
    constexpr int kTokStride = StripChunks128 * kLdsChunkStride;
    constexpr int kStripElems = StripChunks128 * 128;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* x_lds = reinterpret_cast<float*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane_in_group = tid & (kGroup - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + (tid >> 4);
    const bool valid_row = row < rows;
    const int clamped_row = valid_row ? row : (rows - 1);
    const std::uint64_t row_bytes =
        static_cast<std::uint64_t>(k / kBlockElems) * static_cast<std::uint64_t>(kBlockBytes);
    const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(clamped_row) * row_bytes;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int active_toks = tokens < NT ? tokens : NT;
    for (int k0 = 0; k0 < k; k0 += kStripElems) {
        const int strip_elems = min(kStripElems, k - k0);
        const int strip_chunks128 = strip_elems >> 7;
        const int total_vec = active_toks * strip_chunks128 * 32;
        for (int i = tid; i < total_vec; i += 256) {
            const int ch = i >> 5;
            const int j = i & 31;
            const int t = ch / strip_chunks128;
            const int c = ch - t * strip_chunks128;
            reinterpret_cast<uint4*>(x_lds + t * kTokStride + c * kLdsChunkStride)[j] =
                reinterpret_cast<const uint4*>(
                    x + static_cast<std::uint64_t>(t) * k + k0 + c * 128)[j];
        }
        __syncthreads();

        if constexpr (kBlockElems == 128) {
            const int b0 = k0 >> 7;
            for (int c = lane_in_group; c < strip_chunks128; c += kGroup) {
                const std::uint8_t* blk =
                    wrow + static_cast<std::uint64_t>(b0 + c) * kBlockBytes;
                const float* xb = x_lds + c * kLdsChunkStride;
                if constexpr (Type == kPTQ1_0) {
                    block_dot_ptq1_0<NT>(blk, xb, kTokStride, acc);
                } else {
                    block_dot_pq2_0<NT>(blk, xb, kTokStride, acc);
                }
            }
        } else {
            const int strip_blocks = strip_elems >> 8;
            const int b0 = k0 >> 8;
            for (int c = lane_in_group; c < strip_blocks; c += kGroup) {
                const std::uint8_t* blk =
                    wrow + static_cast<std::uint64_t>(b0 + c) * kBlockBytes;
                const float* xb0 = x_lds + (2 * c) * kLdsChunkStride;
                const float* xb1 = x_lds + (2 * c + 1) * kLdsChunkStride;
                if constexpr (Type == kTQ1_0) {
                    block_dot_tq1_0<NT>(blk, xb0, xb1, kTokStride, acc);
                } else {
                    block_dot_tq2_0<NT>(blk, xb0, xb1, kTokStride, acc);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 1; off < kGroup; off <<= 1)
            acc[t] += __shfl_xor(acc[t], off, 32);
    }
    if (lane_in_group == 0 && valid_row) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < tokens)
                out[static_cast<std::uint64_t>(t) * out_stride + row] = acc[t];
        }
    }
}

template <std::uint32_t Type, int NT, int StripChunks128>
void launch_ternary_nt(const std::uint8_t* w, int rows, int k, const float* x,
                       int tokens, int out_stride, float* out, hipStream_t stream) {
    const std::size_t smem =
        std::size_t(NT) * std::size_t(StripChunks128) * kLdsChunkStride * sizeof(float);
    const unsigned grid = static_cast<unsigned>((rows + 15) / 16);
    ternary_gemv_kernel<Type, NT, StripChunks128><<<grid, 256, smem, stream>>>(
        w, rows, k, x, tokens, out_stride, out);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type>
void launch_ternary_type(const std::uint8_t* w, int rows, int k, const float* x,
                         int tokens, int out_stride, float* out, hipStream_t stream) {
    if (tokens == 1) {
        launch_ternary_nt<Type, 1, 32>(w, rows, k, x, tokens, out_stride, out, stream);
    } else if (tokens == 2) {
        launch_ternary_nt<Type, 2, 32>(w, rows, k, x, tokens, out_stride, out, stream);
    } else if (tokens <= 4) {
        launch_ternary_nt<Type, 4, 16>(w, rows, k, x, tokens, out_stride, out, stream);
    } else {
        launch_ternary_nt<Type, 8, 8>(w, rows, k, x, tokens, out_stride, out, stream);
    }
}

} // namespace

bool ternary_matmul_small_m_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                                const float* x_dev, int tokens, int out_stride,
                                float* out_dev, hipStream_t stream) {
    if (!w_dev || !x_dev || !out_dev || rows <= 0 || k <= 0 ||
        tokens <= 0 || tokens > 8)
        return false;
    // x must be 16-byte aligned for float4/uint4 staging.
    if ((reinterpret_cast<std::uintptr_t>(x_dev) & 15u) != 0u) return false;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    switch (type) {
    case kPTQ1_0:
        if ((k & 127) != 0 || (reinterpret_cast<std::uintptr_t>(w) & 3u) != 0u) return false;
        launch_ternary_type<kPTQ1_0>(w, rows, k, x_dev, tokens, out_stride, out_dev, stream);
        return true;
    case kPQ2_0:
        if ((k & 127) != 0) return false;
        launch_ternary_type<kPQ2_0>(w, rows, k, x_dev, tokens, out_stride, out_dev, stream);
        return true;
    case kTQ1_0:
        if ((k & 255) != 0) return false;
        launch_ternary_type<kTQ1_0>(w, rows, k, x_dev, tokens, out_stride, out_dev, stream);
        return true;
    case kTQ2_0:
        if ((k & 255) != 0) return false;
        launch_ternary_type<kTQ2_0>(w, rows, k, x_dev, tokens, out_stride, out_dev, stream);
        return true;
    default:
        return false;
    }
}

} // namespace rocminfer::ops::ggml
