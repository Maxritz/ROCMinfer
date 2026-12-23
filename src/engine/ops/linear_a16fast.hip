#include "engine/ops/kernels.h"
#include "engine/ops/device_math.cuh"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace rocminfer::engine::ops {
namespace {
using namespace dev;

// ---------------------------------------------------------------------------
// A16-fast folded PTQ1_0 route (inside LinearPolicy::A16Only; probe-gated).
//
// Producer: normalized rotated R(x) FP32 slices of 32 values get a per-slice
// power-of-two scale 2^p putting the slice maximum in [2^14, 2^15) (FP16 normal),
// and are rounded to FP16 RNE. Non-finite / subnormal / excessively wide or
// out-of-range slices set a token fallback flag; that token's linear tiles then
// run the exact FP32 trit FMA route from the original FP32 workspace.
//
// Weights: Walk + base-3 index -> 81-entry uint2 LUT of four FP16 trits {-1,0,+1}.
// V_DOT2_F32_F16 accumulates two exact trit*activation products into FP32 per
// instruction; per-slice postscale is d_f32 * 2^-p.
// ---------------------------------------------------------------------------

struct Walk {
    std::uint32_t lo;
    std::uint32_t hi;
};

__device__ __forceinline__ Walk walk_start(std::uint32_t word) {
    Walk w;
    w.lo = __builtin_amdgcn_perm(0u, word, 0x04010400u);
    w.hi = __builtin_amdgcn_perm(0u, word, 0x04030402u);
    return w;
}

template <bool Last>
__device__ __forceinline__ std::uint32_t walk_next(Walk& w) {
    const std::uint32_t lo = w.lo * 3u;
    const std::uint32_t hi = w.hi * 3u;
    if constexpr (!Last) {
        w.lo = lo & 0x00ff00ffu;
        w.hi = hi & 0x00ff00ffu;
    }
    return __builtin_amdgcn_perm(hi, lo, 0x07050301u);
}

// Unconditional walk step: masks state for the next step but returns the same perm as the
// final step. Keeps loops branch-free (the prior t==4 ternary generated per-word exec branches).
__device__ __forceinline__ std::uint32_t walk_next_keep(Walk& w) {
    const std::uint32_t lo = w.lo * 3u;
    const std::uint32_t hi = w.hi * 3u;
    w.lo = lo & 0x00ff00ffu;
    w.hi = hi & 0x00ff00ffu;
    return __builtin_amdgcn_perm(hi, lo, 0x07050301u);
}

__device__ __forceinline__ std::uint32_t trit_lut_index(std::uint32_t digits) {
    return (digits * 0x0103091Bu) >> 24u;
}

__device__ __forceinline__ std::uint32_t trit_half_bits(int d) {
    return (d == 1) ? 0u : ((d == 2) ? 0x3c00u : 0xbc00u);
}

__device__ __forceinline__ void init_trit_half_lut(uint2* lut) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 81) {
        const int d0 = tid % 3;
        const int d1 = (tid / 3) % 3;
        const int d2 = (tid / 9) % 3;
        const int d3 = (tid / 27) % 3;
        lut[tid] = make_uint2(trit_half_bits(d0) | (trit_half_bits(d1) << 16),
                              trit_half_bits(d2) | (trit_half_bits(d3) << 16));
    }
}

__device__ __forceinline__ uint2 lut_half4(const uint2* __restrict__ lut, std::uint32_t digits) {
    return lut[trit_lut_index(digits)];
}

__device__ const uint2 g_fast_lut_base[81] = {
    {0xbc00bc00u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u},
    {0x00000000u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u},
    {0x3c003c00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u},
    {0x0000bc00u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u},
    {0x3c000000u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u},
    {0xbc003c00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u},
    {0x3c00bc00u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0xbc00bc00u, 0x0000bc00u},
    {0xbc000000u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u},
    {0x00003c00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u},
    {0xbc00bc00u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0x0000bc00u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c000000u, 0x00000000u},
    {0x3c003c00u, 0x00000000u}, {0xbc00bc00u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u},
    {0x0000bc00u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u},
    {0x3c000000u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u},
    {0xbc003c00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u},
    {0x3c00bc00u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c000000u},
    {0xbc000000u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x00000000u, 0x3c000000u},
    {0x00003c00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u},
    {0xbc00bc00u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u},
    {0x00000000u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u},
    {0x3c003c00u, 0x3c003c00u},
};

__device__ const uint2 g_fast_lut_swz[16 * 81] = {
    {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u},
    {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u},
    {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u},
    {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u}, {0xbc00bc00u, 0xbc00bc00u},
    {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u},
    {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u},
    {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u},
    {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u}, {0xbc000000u, 0xbc00bc00u},
    {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u},
    {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u},
    {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u},
    {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u}, {0xbc003c00u, 0xbc00bc00u},
    {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u},
    {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u},
    {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u},
    {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u}, {0x0000bc00u, 0xbc00bc00u},
    {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u},
    {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u},
    {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u},
    {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u}, {0x00000000u, 0xbc00bc00u},
    {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u},
    {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u},
    {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u},
    {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u}, {0x00003c00u, 0xbc00bc00u},
    {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u},
    {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u},
    {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u},
    {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u}, {0x3c00bc00u, 0xbc00bc00u},
    {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u},
    {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u},
    {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u},
    {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u}, {0x3c000000u, 0xbc00bc00u},
    {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u},
    {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u},
    {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u},
    {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u}, {0x3c003c00u, 0xbc00bc00u},
    {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u},
    {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u},
    {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u},
    {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u}, {0xbc00bc00u, 0xbc000000u},
    {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u},
    {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u},
    {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u},
    {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u}, {0xbc000000u, 0xbc000000u},
    {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u},
    {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u},
    {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u},
    {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u}, {0xbc003c00u, 0xbc000000u},
    {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u},
    {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u},
    {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u},
    {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u}, {0x0000bc00u, 0xbc000000u},
    {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u},
    {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u},
    {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u},
    {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u}, {0x00000000u, 0xbc000000u},
    {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u},
    {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u},
    {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u},
    {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u}, {0x00003c00u, 0xbc000000u},
    {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u},
    {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u},
    {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u},
    {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u}, {0x3c00bc00u, 0xbc000000u},
    {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u},
    {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u},
    {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u},
    {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u}, {0x3c000000u, 0xbc000000u},
    {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u},
    {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u},
    {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u},
    {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u}, {0x3c003c00u, 0xbc000000u},
    {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u},
    {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u},
    {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u},
    {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u}, {0xbc00bc00u, 0xbc003c00u},
    {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u},
    {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u},
    {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u},
    {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u}, {0xbc000000u, 0xbc003c00u},
    {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u},
    {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u},
    {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u},
    {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u}, {0xbc003c00u, 0xbc003c00u},
    {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u},
    {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u},
    {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u},
    {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u}, {0x0000bc00u, 0xbc003c00u},
    {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u},
    {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u},
    {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u},
    {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u}, {0x00000000u, 0xbc003c00u},
    {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u},
    {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u},
    {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u},
    {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u}, {0x00003c00u, 0xbc003c00u},
    {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u},
    {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u},
    {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u},
    {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u}, {0x3c00bc00u, 0xbc003c00u},
    {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u},
    {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u},
    {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u},
    {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u}, {0x3c000000u, 0xbc003c00u},
    {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u},
    {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u},
    {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u},
    {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u}, {0x3c003c00u, 0xbc003c00u},
    {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u},
    {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u},
    {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u},
    {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u}, {0xbc00bc00u, 0x0000bc00u},
    {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u},
    {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u},
    {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u},
    {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u}, {0xbc000000u, 0x0000bc00u},
    {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u},
    {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u},
    {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u},
    {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u}, {0xbc003c00u, 0x0000bc00u},
    {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u},
    {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u},
    {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u},
    {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u}, {0x0000bc00u, 0x0000bc00u},
    {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u},
    {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u},
    {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u},
    {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u}, {0x00000000u, 0x0000bc00u},
    {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u},
    {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u},
    {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u},
    {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u}, {0x00003c00u, 0x0000bc00u},
    {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u},
    {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u},
    {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u},
    {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u}, {0x3c00bc00u, 0x0000bc00u},
    {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u},
    {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u},
    {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u},
    {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u}, {0x3c000000u, 0x0000bc00u},
    {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u},
    {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u},
    {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u},
    {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u}, {0x3c003c00u, 0x0000bc00u},
    {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u},
    {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u},
    {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u},
    {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u}, {0xbc00bc00u, 0x00000000u},
    {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u},
    {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u},
    {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u},
    {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u}, {0xbc000000u, 0x00000000u},
    {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u},
    {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u},
    {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u},
    {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u}, {0xbc003c00u, 0x00000000u},
    {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u},
    {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u},
    {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u},
    {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u}, {0x0000bc00u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
    {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u},
    {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u},
    {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u},
    {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u}, {0x00003c00u, 0x00000000u},
    {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u},
    {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u},
    {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u},
    {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u}, {0x3c00bc00u, 0x00000000u},
    {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u},
    {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u},
    {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u},
    {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u}, {0x3c000000u, 0x00000000u},
    {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u},
    {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u},
    {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u},
    {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u}, {0x3c003c00u, 0x00000000u},
    {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u},
    {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u},
    {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u},
    {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u}, {0xbc00bc00u, 0x00003c00u},
    {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u},
    {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u},
    {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u},
    {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u}, {0xbc000000u, 0x00003c00u},
    {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u},
    {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u},
    {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u},
    {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u}, {0xbc003c00u, 0x00003c00u},
    {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u},
    {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u},
    {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u},
    {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u}, {0x0000bc00u, 0x00003c00u},
    {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u},
    {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u},
    {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u},
    {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u}, {0x00000000u, 0x00003c00u},
    {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u},
    {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u},
    {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u},
    {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u}, {0x00003c00u, 0x00003c00u},
    {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u},
    {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u},
    {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u},
    {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u}, {0x3c00bc00u, 0x00003c00u},
    {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u},
    {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u},
    {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u},
    {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u}, {0x3c000000u, 0x00003c00u},
    {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u},
    {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u},
    {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u},
    {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u}, {0x3c003c00u, 0x00003c00u},
    {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u},
    {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u},
    {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u},
    {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u}, {0xbc00bc00u, 0x3c00bc00u},
    {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u},
    {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u},
    {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u},
    {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u}, {0xbc000000u, 0x3c00bc00u},
    {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u},
    {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u},
    {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u},
    {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u}, {0xbc003c00u, 0x3c00bc00u},
    {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u},
    {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u},
    {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u},
    {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u}, {0x0000bc00u, 0x3c00bc00u},
    {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u},
    {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u},
    {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u},
    {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u}, {0x00000000u, 0x3c00bc00u},
    {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u},
    {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u},
    {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u},
    {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u}, {0x00003c00u, 0x3c00bc00u},
    {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u},
    {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u},
    {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u},
    {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u}, {0x3c00bc00u, 0x3c00bc00u},
    {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u},
    {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u},
    {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u},
    {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u}, {0x3c000000u, 0x3c00bc00u},
    {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u},
    {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u},
    {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u},
    {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u}, {0x3c003c00u, 0x3c00bc00u},
    {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u},
    {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u},
    {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u},
    {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u}, {0xbc00bc00u, 0x3c000000u},
    {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u},
    {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u},
    {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u},
    {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u}, {0xbc000000u, 0x3c000000u},
    {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u},
    {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u},
    {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u},
    {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u}, {0xbc003c00u, 0x3c000000u},
    {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u},
    {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u},
    {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u},
    {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u}, {0x0000bc00u, 0x3c000000u},
    {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u},
    {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u},
    {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u},
    {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u}, {0x00000000u, 0x3c000000u},
    {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u},
    {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u},
    {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u},
    {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u}, {0x00003c00u, 0x3c000000u},
    {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u},
    {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u},
    {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u},
    {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u}, {0x3c00bc00u, 0x3c000000u},
    {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u},
    {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u},
    {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u},
    {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u}, {0x3c000000u, 0x3c000000u},
    {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u},
    {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u},
    {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u},
    {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u}, {0x3c003c00u, 0x3c000000u},
    {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u},
    {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u},
    {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u},
    {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u}, {0xbc00bc00u, 0x3c003c00u},
    {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u},
    {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u},
    {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u},
    {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u}, {0xbc000000u, 0x3c003c00u},
    {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u},
    {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u},
    {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u},
    {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u}, {0xbc003c00u, 0x3c003c00u},
    {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u},
    {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u},
    {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u},
    {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u}, {0x0000bc00u, 0x3c003c00u},
    {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u},
    {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u},
    {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u},
    {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u}, {0x00000000u, 0x3c003c00u},
    {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u},
    {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u},
    {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u},
    {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u}, {0x00003c00u, 0x3c003c00u},
    {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u},
    {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u},
    {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u},
    {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u}, {0x3c00bc00u, 0x3c003c00u},
    {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u},
    {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u},
    {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u},
    {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u}, {0x3c000000u, 0x3c003c00u},
    {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u},
    {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u},
    {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u},
    {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u}, {0x3c003c00u, 0x3c003c00u},
};

__device__ __forceinline__ void init_trit_half_lut_swz(uint2* lut) {
    // Copy the pre-expanded interleaved LUT (10,368 B) with vector loads/stores.
    const int tid = static_cast<int>(threadIdx.x);
    const uint4* src = reinterpret_cast<const uint4*>(g_fast_lut_swz);
    uint4* dst = reinterpret_cast<uint4*>(lut);
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx = tid + it * 256;
        if (idx < 16 * 81 / 2) dst[idx] = src[idx];
    }
}

template <int LutMode>
__device__ __forceinline__ uint2 lut_get(const uint2* __restrict__ lut, std::uint32_t digits,
                                         int lane) {
    const std::uint32_t idx = trit_lut_index(digits);
    if constexpr (LutMode == 1) {
        // Interleaved layout [idx][copy]: bank pair = entry_index mod 16 = copy = lane & 15,
        // so each 16-lane half-wave hits all 16 bank pairs for every idx (conflict-free).
        // Address = idx * 128 B + (lane & 15) * 8 B: one shift plus a lane-hoisted base.
        return lut[(idx << 4) + (static_cast<std::uint32_t>(lane) & 15u)];
    } else if constexpr (LutMode == 2) {
        // Direct read-only global LUT (648 B, L1/L2 cached): skips the per-block LDS copy
        // for multi-token GEMM, where throughput outweighs added load latency.
        (void)lut;
        (void)lane;
        return g_fast_lut_base[idx];
    } else {
        return lut[idx];
    }
}

__device__ __forceinline__ std::uint32_t walk_step(Walk& w) {
    const std::uint32_t lo = w.lo * 3u;
    const std::uint32_t hi = w.hi * 3u;
    w.lo = lo & 0x00ff00ffu;
    w.hi = hi & 0x00ff00ffu;
    return __builtin_amdgcn_perm(hi, lo, 0x07050301u);
}

__device__ __forceinline__ float dot2_bits(std::uint32_t a, std::uint32_t b, float acc) {
    __half2 ha = *reinterpret_cast<__half2*>(&a);
    __half2 hb = *reinterpret_cast<__half2*>(&b);
    return __builtin_amdgcn_fdot2(ha, hb, acc, false);
}

constexpr int kFastLutBytes = 656;  // 81 * 8 = 648 rounded to 16
constexpr int kFastSwzLutBytes = 16 * 81 * 8;
constexpr int kFastHalfBlock = 136; // 128 FP16 + 8 padding (272 B, 16-B aligned)

__device__ __forceinline__ void load_words7(const std::uint8_t* p, std::uint32_t (&w)[7]) {
    const unsigned int* wp = reinterpret_cast<const unsigned int*>(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) w[i] = wp[i];
}

template <int NB>
__device__ __forceinline__ bool token_any_flag(const std::int32_t* __restrict__ flags, int token,
                                               int k) {
    int any = 0;
    if constexpr (NB > 0) {
        constexpr int bb = (NB >= 4) ? (NB / 4) : 1;
#pragma unroll
        for (int i = 0; i < bb; ++i) any |= flags[token * bb + i];
    } else {
        const int bb = (k / 512) > 0 ? (k / 512) : 1;
#pragma unroll 1
        for (int i = 0; i < bb; ++i) any |= flags[token * bb + i];
    }
    return any != 0;
}

template <int Mode>
__device__ __forceinline__ void store_fast(float value, std::uint64_t idx, float* out_f32,
                                           std::uint16_t* out_bf16, std::uint16_t* residual) {
    if constexpr (Mode == 0) {
        out_f32[idx] = value;
    } else if constexpr (Mode == 1) {
        out_bf16[idx] = f32_to_bf16_rne(value);
    } else {
        residual[idx] = f32_to_bf16_rne(value + bf16_to_f32(residual[idx]));
    }
}

// ---------------------------------------------------------------------------
// Exact FP32 fallback for flagged tiles: deliberately small scalar loop (not
// unrolled) so the hot fast path keeps a low VGPR footprint. Sequential channel
// order and block accumulation match the A16-exact route.
// ---------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t pow3_u32(int t) {
    return (t == 0) ? 1u : (t == 1) ? 3u : (t == 2) ? 9u : (t == 3) ? 27u : 81u;
}

__device__ __forceinline__ float fallback_block_dot(const std::uint8_t* __restrict__ blk,
                                                    const float* __restrict__ xrow) {
    float acc = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 128; ++j) {
        int t = 0;
        int q = 0;
        if (j < 80) {
            t = j / 16;
            q = blk[j & 15];
        } else if (j < 120) {
            const int jj = j - 80;
            t = jj / 8;
            q = blk[16 + (jj & 7)];
        } else {
            const int jj = j - 120;
            t = jj / 2;
            q = blk[24 + (jj & 1)];
        }
        const std::uint32_t rem = (static_cast<std::uint32_t>(q) * pow3_u32(t)) & 0xffu;
        const int digit = static_cast<int>((rem * 3u) >> 8u);
        acc = fmaf(static_cast<float>(digit) - 1.0f, xrow[j], acc);
    }
    const std::uint16_t db = static_cast<std::uint16_t>(blk[26]) |
                             (static_cast<std::uint16_t>(blk[27]) << 8);
    return acc * fp16_to_f32(db);
}

// ---------------------------------------------------------------------------
// Producer: prepare scaled FP16 activation slices + inverse scales + token flags.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void a16fast_prepare_kernel(
    const float* __restrict__ x_f32, int tokens, int k, std::uint16_t* __restrict__ x_half,
    float* __restrict__ inv_scale, std::int32_t* __restrict__ token_flags, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ int warp_bad[8];
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slices = k >> 5;
    const float* row = x_f32 + static_cast<std::uint64_t>(token) * k;
    std::uint16_t* hrow = x_half + static_cast<std::uint64_t>(token) * k;
    float* srow = inv_scale + static_cast<std::uint64_t>(token) * slices;
    bool bad_any = false;
    for (int s = warp; s < slices; s += 8) {
        const int idx = (s << 5) + lane;
        const float v = row[idx];
        const std::uint32_t bits = __float_as_uint(v);
        const std::uint32_t exp_bits = bits & 0x7f800000u;
        bool bad = (exp_bits == 0x7f800000u) || (exp_bits == 0u && (bits & 0x007fffffu) != 0u);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        float inv = 1.0f;
        std::uint16_t hbits = 0;
        if (amax != 0.0f && !bad) {
            const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu);
            const int p = 141 - e;
            if (p < -100 || p > 100 || e <= 0 || e >= 255) {
                bad = true;
            } else {
                const float scale = __uint_as_float(static_cast<std::uint32_t>(127 + p) << 23);
                inv = __uint_as_float(static_cast<std::uint32_t>(127 - p) << 23);
                const float sv = v * scale;
                if (v != 0.0f && fabsf(sv) < 6.103515625e-5f) bad = true;
                if (!isfinite(sv)) bad = true;
                if (!bad) {
                    const __half h = __float2half_rn(sv);
                    hbits = *reinterpret_cast<const std::uint16_t*>(&h);
                }
            }
        }
        int wb = bad ? 1 : 0;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) wb |= __shfl_xor(wb, off, 32);
        if (wb) {
            bad_any = true;
            inv = 1.0f;
            hbits = 0;
        }
        hrow[idx] = hbits;
        if (lane == 0) srow[s] = inv;
    }
    if (lane == 0) warp_bad[warp] = bad_any ? 1 : 0;
    __syncthreads();
    if (tid == 0) {
        int any = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) any |= warp_bad[w];
        const int bb = (k / 512) > 0 ? (k / 512) : 1;
        for (int b = 0; b < bb; ++b) token_flags[token * bb + b] = any;
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Fast block dot: 4 slices of eight 4-trit chunks; d_f32 * 2^-p postscale.
// ---------------------------------------------------------------------------
template <int Cols>
__device__ __forceinline__ void fast_layer4(const uint2& w0, const uint2& w1,
                                            const uint2& w2, const uint2& w3,
                                            const std::uint16_t* __restrict__ xbase,
                                            int token_stride_half, int base,
                                            float (&part)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        const std::uint16_t* xp = xbase + c * token_stride_half + base;
        const uint2 x0 = *reinterpret_cast<const uint2*>(xp + 0);
        const uint2 x1 = *reinterpret_cast<const uint2*>(xp + 4);
        const uint2 x2 = *reinterpret_cast<const uint2*>(xp + 8);
        const uint2 x3 = *reinterpret_cast<const uint2*>(xp + 12);
        part[c] = dot2_bits(w0.x, x0.x, part[c]);
        part[c] = dot2_bits(w0.y, x0.y, part[c]);
        part[c] = dot2_bits(w1.x, x1.x, part[c]);
        part[c] = dot2_bits(w1.y, x1.y, part[c]);
        part[c] = dot2_bits(w2.x, x2.x, part[c]);
        part[c] = dot2_bits(w2.y, x2.y, part[c]);
        part[c] = dot2_bits(w3.x, x3.x, part[c]);
        part[c] = dot2_bits(w3.y, x3.y, part[c]);
    }
}

template <int Cols>
__device__ __forceinline__ void fast_layer1(const uint2& w0,
                                            const std::uint16_t* __restrict__ xbase,
                                            int token_stride_half, int base,
                                            float (&part)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        const uint2 x0 = *reinterpret_cast<const uint2*>(xbase + c * token_stride_half + base);
        part[c] = dot2_bits(w0.x, x0.x, part[c]);
        part[c] = dot2_bits(w0.y, x0.y, part[c]);
    }
}

template <int Cols>
__device__ __forceinline__ void fast_layer2(const uint2& w0, const uint2& w1,
                                            const std::uint16_t* __restrict__ xbase,
                                            int token_stride_half, int base,
                                            float (&part)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        const std::uint16_t* xp = xbase + c * token_stride_half + base;
        const uint2 x0 = *reinterpret_cast<const uint2*>(xp + 0);
        const uint2 x1 = *reinterpret_cast<const uint2*>(xp + 4);
        part[c] = dot2_bits(w0.x, x0.x, part[c]);
        part[c] = dot2_bits(w0.y, x0.y, part[c]);
        part[c] = dot2_bits(w1.x, x1.x, part[c]);
        part[c] = dot2_bits(w1.y, x1.y, part[c]);
    }
}

template <int Cols>
__device__ __forceinline__ void apply_slice_fast(const float* __restrict__ scbase, int sc_stride,
                                                 int slice, float d, float (&part)[Cols],
                                                 float (&acc)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        const float inv = scbase[c * sc_stride + slice];
        acc[c] = fmaf(part[c], inv * d, acc[c]);
        part[c] = 0.0f;
    }
}

template <int Cols, int LutMode = 0>
__device__ __forceinline__ void block_fast_cols(const std::uint32_t (&w)[7],
                                                const uint2* __restrict__ lut,
                                                const std::uint16_t* __restrict__ xbase,
                                                int token_stride_half,
                                                const float* __restrict__ scbase, int sc_stride,
                                                float (&acc)[Cols], int lane) {
    float part[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) part[c] = 0.0f;
    const float d = fp16_to_f32(static_cast<std::uint16_t>(w[6] >> 16));

    Walk q0 = walk_start(w[0]);
    Walk q1 = walk_start(w[1]);
    Walk q2 = walk_start(w[2]);
    Walk q3 = walk_start(w[3]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d0 = walk_next_keep(q0);
        const std::uint32_t d1 = walk_next_keep(q1);
        const std::uint32_t d2 = walk_next_keep(q2);
        const std::uint32_t d3 = walk_next_keep(q3);
        const uint2 w0 = lut_get<LutMode>(lut, d0, lane), w1 = lut_get<LutMode>(lut, d1, lane);
        const uint2 w2 = lut_get<LutMode>(lut, d2, lane), w3 = lut_get<LutMode>(lut, d3, lane);
        fast_layer4<Cols>(w0, w1, w2, w3, xbase, token_stride_half, t * 16, part);
        if (t == 1) apply_slice_fast<Cols>(scbase, sc_stride, 0, d, part, acc);
        if (t == 3) apply_slice_fast<Cols>(scbase, sc_stride, 1, d, part, acc);
    }
    Walk qa = walk_start(w[4]);
    Walk qb = walk_start(w[5]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t da = walk_next_keep(qa);
        const std::uint32_t db = walk_next_keep(qb);
        fast_layer2<Cols>(lut_get<LutMode>(lut, da, lane), lut_get<LutMode>(lut, db, lane),
                          xbase, token_stride_half, 80 + t * 8, part);
        if (t == 1) apply_slice_fast<Cols>(scbase, sc_stride, 2, d, part, acc);
    }
    std::uint32_t h = __builtin_amdgcn_perm(0u, w[6], 0x04010400u);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const std::uint32_t m0 = h * 3u;
        h = m0 & 0x00ff00ffu;
        const std::uint32_t m1 = h * 3u;
        h = m1 & 0x00ff00ffu;
        const std::uint32_t dqh = __builtin_amdgcn_perm(m1, m0, 0x07050301u);
        fast_layer1<Cols>(lut_get<LutMode>(lut, dqh, lane), xbase, token_stride_half,
                          120 + pair * 4, part);
    }
    apply_slice_fast<Cols>(scbase, sc_stride, 3, d, part, acc);
}

// Two-chain dot2 accumulation for the single-token GEMV: alternating dot2
// instructions between two FP32 accumulators halves the dependent-chain depth.
template <int LutMode>
__device__ __forceinline__ void block_fast_cols1_2chain(
    const std::uint32_t (&w)[7], const uint2* __restrict__ lut,
    const std::uint16_t* __restrict__ xbase, const float* __restrict__ scbase, int lane,
    float& acc) {
    float partA = 0.0f, partB = 0.0f;
    const float d = fp16_to_f32(static_cast<std::uint16_t>(w[6] >> 16));
    Walk q0 = walk_start(w[0]), q1 = walk_start(w[1]);
    Walk q2 = walk_start(w[2]), q3 = walk_start(w[3]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d0 = walk_next_keep(q0);
        const std::uint32_t d1 = walk_next_keep(q1);
        const std::uint32_t d2 = walk_next_keep(q2);
        const std::uint32_t d3 = walk_next_keep(q3);
        const uint2 w0 = lut_get<LutMode>(lut, d0, lane);
        const uint2 w1 = lut_get<LutMode>(lut, d1, lane);
        const uint2 w2 = lut_get<LutMode>(lut, d2, lane);
        const uint2 w3 = lut_get<LutMode>(lut, d3, lane);
        const int base = t * 16;
        const uint2 x0 = *reinterpret_cast<const uint2*>(xbase + base + 0);
        const uint2 x1 = *reinterpret_cast<const uint2*>(xbase + base + 4);
        const uint2 x2 = *reinterpret_cast<const uint2*>(xbase + base + 8);
        const uint2 x3 = *reinterpret_cast<const uint2*>(xbase + base + 12);
        partA = dot2_bits(w0.x, x0.x, partA);
        partB = dot2_bits(w0.y, x0.y, partB);
        partA = dot2_bits(w1.x, x1.x, partA);
        partB = dot2_bits(w1.y, x1.y, partB);
        partA = dot2_bits(w2.x, x2.x, partA);
        partB = dot2_bits(w2.y, x2.y, partB);
        partA = dot2_bits(w3.x, x3.x, partA);
        partB = dot2_bits(w3.y, x3.y, partB);
        if (t == 1) {
            acc = fmaf(partA + partB, scbase[0] * d, acc);
            partA = 0.0f; partB = 0.0f;
        }
        if (t == 3) {
            acc = fmaf(partA + partB, scbase[1] * d, acc);
            partA = 0.0f; partB = 0.0f;
        }
    }
    Walk qa = walk_start(w[4]), qb = walk_start(w[5]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t da = walk_next_keep(qa);
        const std::uint32_t db = walk_next_keep(qb);
        const uint2 wa = lut_get<LutMode>(lut, da, lane);
        const uint2 wb = lut_get<LutMode>(lut, db, lane);
        const int base = 80 + t * 8;
        const uint2 x0 = *reinterpret_cast<const uint2*>(xbase + base + 0);
        const uint2 x1 = *reinterpret_cast<const uint2*>(xbase + base + 4);
        partA = dot2_bits(wa.x, x0.x, partA);
        partB = dot2_bits(wa.y, x0.y, partB);
        partA = dot2_bits(wb.x, x1.x, partA);
        partB = dot2_bits(wb.y, x1.y, partB);
        if (t == 1) {
            acc = fmaf(partA + partB, scbase[2] * d, acc);
            partA = 0.0f; partB = 0.0f;
        }
    }
    std::uint32_t h = __builtin_amdgcn_perm(0u, w[6], 0x04010400u);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const std::uint32_t m0 = h * 3u;
        h = m0 & 0x00ff00ffu;
        const std::uint32_t m1 = h * 3u;
        h = m1 & 0x00ff00ffu;
        const std::uint32_t dqh = __builtin_amdgcn_perm(m1, m0, 0x07050301u);
        const uint2 wq = lut_get<LutMode>(lut, dqh, lane);
        const uint2 xq = *reinterpret_cast<const uint2*>(xbase + 120 + pair * 4);
        partA = dot2_bits(wq.x, xq.x, partA);
        partB = dot2_bits(wq.y, xq.y, partB);
    }
    acc = fmaf(partA + partB, scbase[3] * d, acc);
}

// ---------------------------------------------------------------------------
// GEMV T=1 fast kernel (whole half row + scales in LDS; grid-strides row tiles).
// ---------------------------------------------------------------------------
template <int Group, int Mode, int NB, int LutMode = 0>
__launch_bounds__(256) __global__ void linear_a16fast_gemv_kernel(
    const std::uint8_t* __restrict__ weight, int n, int k,
    const std::uint16_t* __restrict__ x_half, const float* __restrict__ inv_scale,
    const std::int32_t* __restrict__ token_flags, const float* __restrict__ x_f32,
    float* __restrict__ out_f32, std::uint16_t* __restrict__ out_bf16,
    std::uint16_t* __restrict__ residual, int num_row_blocks, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    constexpr int kRowsPerBlock = 256 / Group;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_in_group = tid % Group;
    const int group_in_block = tid / Group;
    const int nb = (NB > 0) ? NB : (k / 128);
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(nb) * 28ull;
    const bool fallback = token_any_flag<NB>(token_flags, 0, k);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int kLutBytes =
        (LutMode == 1) ? kFastSwzLutBytes : ((LutMode == 2) ? 0 : kFastLutBytes);
    uint2* lut = reinterpret_cast<uint2*>(smem_raw);
    std::uint16_t* xh_lds = reinterpret_cast<std::uint16_t*>(smem_raw + kLutBytes);
    const int slices = k >> 5;
    const int xh_bytes = nb * kFastHalfBlock * 2;
    float* sc_lds = reinterpret_cast<float*>(smem_raw + kLutBytes + xh_bytes);

    if (fallback) {
        for (int tile = static_cast<int>(blockIdx.x); tile < num_row_blocks;
             tile += static_cast<int>(gridDim.x)) {
            int row = tile * kRowsPerBlock + group_in_block;
            const bool valid = row < n;
            if (!valid) row = n - 1;
            const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(row) * row_bytes;
            float total = 0.0f;
#pragma unroll 1
            for (int b = lane_in_group; b < nb; b += Group) {
                total += fallback_block_dot(wrow + static_cast<std::uint64_t>(b) * 28ull,
                                            x_f32 + b * 128);
            }
#pragma unroll
            for (int off = 1; off < Group; off <<= 1)
                total += __shfl_xor(total, off, 32);
            if (lane_in_group == 0 && valid)
                store_fast<Mode>(total, row, out_f32, out_bf16, residual);
        }
        trace_slot_end(trace_slot, trace_block_end);
        return;
    }

    if constexpr (LutMode == 1) init_trit_half_lut_swz(lut);
    else if constexpr (LutMode == 0) init_trit_half_lut(lut);
    const int total_vec = nb * 16; // 16 uint4 per 128-half block
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (NB > 0) {
        constexpr int kIters = NB / 8; // nb*16 / 256 == NB/16? copy loop below uses uint4 per 8 half
        constexpr int kVecIters = (NB * 16 + 255) / 256;
        uint4 vals[kVecIters];
#pragma unroll
        for (int it = 0; it < kVecIters; ++it) {
            const int idx = tid + it * 256;
            const int b = idx >> 4;
            const int j = idx & 15;
            vals[it] = reinterpret_cast<const uint4*>(x_half + b * 128)[j];
        }
#pragma unroll
        for (int it = 0; it < kVecIters; ++it) {
            const int idx = tid + it * 256;
            const int b = idx >> 4;
            const int j = idx & 15;
            reinterpret_cast<uint4*>(xh_lds + b * kFastHalfBlock)[j] = vals[it];
        }
        (void)kIters;
        (void)total_vec;
    } else {
        for (int it = 0; it < (total_vec + 255) / 256; ++it) {
            const int idx = tid + it * 256;
            if (idx < total_vec) {
                const int b = idx >> 4;
                const int j = idx & 15;
                reinterpret_cast<uint4*>(xh_lds + b * kFastHalfBlock)[j] =
                    reinterpret_cast<const uint4*>(x_half + b * 128)[j];
            }
        }
    }
    for (int idx = tid; idx < slices; idx += 256) sc_lds[idx] = inv_scale[idx];
    __syncthreads();
    (void)warp;
    (void)lane;

    for (int tile = static_cast<int>(blockIdx.x); tile < num_row_blocks;
         tile += static_cast<int>(gridDim.x)) {
        int row = tile * kRowsPerBlock + group_in_block;
        const bool valid = row < n;
        if (!valid) row = n - 1;
        const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(row) * row_bytes;
        float total = 0.0f;
        const int first_b = lane_in_group;
        if (first_b < nb) {
            std::uint32_t wcur[7];
            load_words7(wrow + static_cast<std::uint64_t>(first_b) * 28ull, wcur);
            for (int b = first_b; b < nb; b += Group) {
                const int bnext = b + Group;
                std::uint32_t wnext[7];
                if (bnext < nb)
                    load_words7(wrow + static_cast<std::uint64_t>(bnext) * 28ull, wnext);
                float blk = 0.0f;
                block_fast_cols1_2chain<LutMode>(
                    wcur, lut, xh_lds + b * kFastHalfBlock, sc_lds + b * 4,
                    static_cast<int>(threadIdx.x & 31), blk);
                total += blk;
                if (bnext < nb) {
#pragma unroll
                    for (int i = 0; i < 7; ++i) wcur[i] = wnext[i];
                }
            }
        }
#pragma unroll
        for (int off = 1; off < Group; off <<= 1)
            total += __shfl_xor(total, off, 32);
        if (lane_in_group == 0 && valid)
            store_fast<Mode>(total, row, out_f32, out_bf16, residual);
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GEMM fast full Cols-token tiles.
// ---------------------------------------------------------------------------
template <int Group, int Mode, int Cols, int NB, int LutMode = 0>
__launch_bounds__(256) __global__ void linear_a16fast_gemm_kernel(
    const std::uint8_t* __restrict__ weight, int n, int k,
    const std::uint16_t* __restrict__ x_half, const float* __restrict__ inv_scale,
    const std::int32_t* __restrict__ token_flags, const float* __restrict__ x_f32,
    int token_offset, float* __restrict__ out_f32, std::uint16_t* __restrict__ out_bf16,
    std::uint16_t* __restrict__ residual, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    constexpr int kRowsPerBlock = 256 / Group;
    const int token_base = token_offset + static_cast<int>(blockIdx.y) * Cols;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_in_group = tid % Group;
    const int group_in_block = tid / Group;
    int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + group_in_block;
    const bool valid = row < n;
    if (!valid) row = n - 1;
    const int nb = (NB > 0) ? NB : (k / 128);
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(nb) * 28ull;
    const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(row) * row_bytes;

    int bad = 0;
#pragma unroll
    for (int c = 0; c < Cols; ++c) bad |= token_any_flag<NB>(token_flags, token_base + c, k);
    if (bad != 0) {
#pragma unroll 1
        for (int c = 0; c < Cols; ++c) {
            float total = 0.0f;
            const float* xrow_base =
                x_f32 + static_cast<std::uint64_t>(token_base + c) * k;
#pragma unroll 1
            for (int b = lane_in_group; b < nb; b += Group) {
                total += fallback_block_dot(wrow + static_cast<std::uint64_t>(b) * 28ull,
                                            xrow_base + b * 128);
            }
#pragma unroll
            for (int off = 1; off < Group; off <<= 1)
                total += __shfl_xor(total, off, 32);
            if (lane_in_group == 0 && valid) {
                const std::uint64_t idx = static_cast<std::uint64_t>(token_base + c) * n + row;
                store_fast<Mode>(total, idx, out_f32, out_bf16, residual);
            }
        }
        trace_slot_end(trace_slot, trace_block_end);
        return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int kLutBytes =
        (LutMode == 1) ? kFastSwzLutBytes : ((LutMode == 2) ? 0 : kFastLutBytes);
    uint2* lut = reinterpret_cast<uint2*>(smem_raw);
    const int slices = k >> 5;
    const int xh_bytes = Cols * Group * kFastHalfBlock * 2;
    std::uint16_t* xh_lds = reinterpret_cast<std::uint16_t*>(smem_raw + kLutBytes);
    float* sc_lds =
        reinterpret_cast<float*>(smem_raw + kLutBytes + ((xh_bytes + 15) & ~15));
    if constexpr (LutMode == 1) init_trit_half_lut_swz(lut);
    else if constexpr (LutMode == 0) init_trit_half_lut(lut);
    float acc[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) acc[c] = 0.0f;

    constexpr int kTotalVec = Cols * Group * 16;
    constexpr int kCopyIters = (kTotalVec + 255) / 256;
    if constexpr (NB > 0 && (Group == 4 || Group == 8)) {
        constexpr int kGroups = NB / Group;
        std::uint32_t wcur[7];
        load_words7(wrow + static_cast<std::uint64_t>(lane_in_group) * 28ull, wcur);
#pragma unroll 1
        for (int g = 0; g < kGroups; ++g) {
            if (g > 0) __syncthreads();
            const int b0 = g * Group;
            uint4 vals[kCopyIters];
#pragma unroll
            for (int it = 0; it < kCopyIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kTotalVec) {
                    const int c = idx / (Group * 16);
                    const int rem = idx - c * (Group * 16);
                    const int q = rem >> 4;
                    const int j = rem & 15;
                    vals[it] = reinterpret_cast<const uint4*>(
                        x_half + static_cast<std::uint64_t>(token_base + c) * k +
                        (b0 + q) * 128)[j];
                }
            }
            if (tid < Cols * Group) {
                const int c = tid / Group;
                const int q = tid - c * Group;
                reinterpret_cast<float4*>(sc_lds)[c * Group + q] =
                    reinterpret_cast<const float4*>(
                        inv_scale + static_cast<std::uint64_t>(token_base + c) * slices)[b0 + q];
            }
#pragma unroll
            for (int it = 0; it < kCopyIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kTotalVec) {
                    const int c = idx / (Group * 16);
                    const int rem = idx - c * (Group * 16);
                    const int q = rem >> 4;
                    const int j = rem & 15;
                    reinterpret_cast<uint4*>(xh_lds + (c * Group + q) * kFastHalfBlock)[j] =
                        vals[it];
                }
            }
            __syncthreads();
            std::uint32_t wnext[7];
            if (g + 1 < kGroups)
                load_words7(wrow + static_cast<std::uint64_t>((g + 1) * Group + lane_in_group) * 28ull,
                            wnext);
            const std::uint16_t* xbase = xh_lds + lane_in_group * kFastHalfBlock;
            const float* scbase = sc_lds + lane_in_group * 4;
            block_fast_cols<Cols, LutMode>(wcur, lut, xbase, Group * kFastHalfBlock, scbase,
                                           Group * 4, acc,
                                           static_cast<int>(threadIdx.x & 31));
            if (g + 1 < kGroups) {
#pragma unroll
                for (int i = 0; i < 7; ++i) wcur[i] = wnext[i];
            }
        }
    }
#pragma unroll
    for (int off = 1; off < Group; off <<= 1) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) acc[c] += __shfl_xor(acc[c], off, 32);
    }
    if (lane_in_group == 0 && valid) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const std::uint64_t idx = static_cast<std::uint64_t>(token_base + c) * n + row;
            store_fast<Mode>(acc[c], idx, out_f32, out_bf16, residual);
        }
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Fused decode GEMV (T=1, k=2048): two or three matrices sharing the same activation.
// Rows from all matrices are concatenated into one tile space so one launch reuses the
// activation/LUT LDS load and grid-stride schedule across the combined weight stream.
// Matrix modes are compile-time: 0 -> FP32 output, 1 -> BF16 output (no residual add).
// ---------------------------------------------------------------------------
template <int Mode0, int Mode1, int Mode2>
__launch_bounds__(256) __global__ void linear_a16fast_gemv_fused_kernel(
    const std::uint8_t* __restrict__ w0, int n0, const std::uint8_t* __restrict__ w1, int n1,
    const std::uint8_t* __restrict__ w2, int n2, float* __restrict__ o0f,
    std::uint16_t* __restrict__ o0h, float* __restrict__ o1f, std::uint16_t* __restrict__ o1h,
    float* __restrict__ o2f, std::uint16_t* __restrict__ o2h,
    const std::uint16_t* __restrict__ x_half, const float* __restrict__ inv_scale,
    const std::int32_t* __restrict__ token_flags, const float* __restrict__ x_f32,
    int rb0, int rb1, int total_rb, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    constexpr int Group = 16;
    constexpr int NB = 16;
    constexpr int kRowsPerBlock = 256 / Group;
    constexpr std::uint64_t kRowBytes = static_cast<std::uint64_t>(NB) * 28ull; // 448 B
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_in_group = tid & (Group - 1);
    const int group_in_block = tid / Group;
    const int warp_lane = tid & 31;
    const bool fallback = token_any_flag<NB>(token_flags, 0, 2048);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int kLutBytes = kFastSwzLutBytes;
    uint2* lut = reinterpret_cast<uint2*>(smem_raw);
    std::uint16_t* xh_lds = reinterpret_cast<std::uint16_t*>(smem_raw + kLutBytes);
    constexpr int kXhBytes = NB * kFastHalfBlock * 2;
    float* sc_lds = reinterpret_cast<float*>(smem_raw + kLutBytes + kXhBytes);

    if (fallback) {
        for (int tile = static_cast<int>(blockIdx.x); tile < total_rb;
             tile += static_cast<int>(gridDim.x)) {
            const std::uint8_t* wm = w0;
            int nm = n0;
            int lt = tile;
            int m = 0;
            if (tile >= rb0) {
                if (tile < rb0 + rb1) {
                    wm = w1;
                    nm = n1;
                    lt = tile - rb0;
                    m = 1;
                } else {
                    wm = w2;
                    nm = n2;
                    lt = tile - rb0 - rb1;
                    m = 2;
                }
            }
            int row = lt * kRowsPerBlock + group_in_block;
            const bool valid = row < nm;
            if (!valid) row = nm - 1;
            const std::uint8_t* wrow = wm + static_cast<std::uint64_t>(row) * kRowBytes;
            float total = 0.0f;
            if (lane_in_group < NB) {
                if (lane_in_group < 1) {
                }
#if 1
                total = fallback_block_dot(wrow + static_cast<std::uint64_t>(lane_in_group) * 28ull,
                                           x_f32 + lane_in_group * 128);
#endif
            }
#pragma unroll
            for (int off = 1; off < Group; off <<= 1)
                total += __shfl_xor(total, off, 32);
            if (lane_in_group == 0 && valid) {
                if (m == 0)
                    store_fast<Mode0>(total, row, o0f, o0h, nullptr);
                else if (m == 1)
                    store_fast<Mode1>(total, row, o1f, o1h, nullptr);
                else
                    store_fast<Mode2>(total, row, o2f, o2h, nullptr);
            }
        }
        trace_slot_end(trace_slot, trace_block_end);
        return;
    }

    init_trit_half_lut_swz(lut);
    // One uint4 per thread covers the 256 uint4 (=16*16) x_half blocks.
    {
        const int idx = tid;
        const int b = idx >> 4;
        const int j = idx & 15;
        reinterpret_cast<uint4*>(xh_lds + b * kFastHalfBlock)[j] =
            reinterpret_cast<const uint4*>(x_half + b * 128)[j];
    }
    if (tid < NB * 4) sc_lds[tid] = inv_scale[tid];
    __syncthreads();

    const std::uint16_t* xbase = xh_lds + lane_in_group * kFastHalfBlock;
    const float* scbase = sc_lds + lane_in_group * 4;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_rb;
         tile += static_cast<int>(gridDim.x)) {
        const std::uint8_t* wm = w0;
        int nm = n0;
        int lt = tile;
        int m = 0;
        if (tile >= rb0) {
            if (tile < rb0 + rb1) {
                wm = w1;
                nm = n1;
                lt = tile - rb0;
                m = 1;
            } else {
                wm = w2;
                nm = n2;
                lt = tile - rb0 - rb1;
                m = 2;
            }
        }
        int row = lt * kRowsPerBlock + group_in_block;
        const bool valid = row < nm;
        if (!valid) row = nm - 1;
        const std::uint8_t* wrow = wm + static_cast<std::uint64_t>(row) * kRowBytes;
        float total = 0.0f;
        if (lane_in_group < NB) {
            std::uint32_t wcur[7];
            load_words7(wrow + static_cast<std::uint64_t>(lane_in_group) * 28ull, wcur);
            block_fast_cols1_2chain<1>(wcur, lut, xbase, scbase, warp_lane, total);
        }
#pragma unroll
        for (int off = 1; off < Group; off <<= 1) total += __shfl_xor(total, off, 32);
        if (lane_in_group == 0 && valid) {
            if (m == 0)
                store_fast<Mode0>(total, row, o0f, o0h, nullptr);
            else if (m == 1)
                store_fast<Mode1>(total, row, o1f, o1h, nullptr);
            else
                store_fast<Mode2>(total, row, o2f, o2h, nullptr);
        }
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------
template <int Group, int Mode, int NB, int LutMode = 0>
void launch_fast_gemv_nb(const std::uint8_t* w, int n, int k, const std::uint16_t* x_half,
                         const float* inv_scale, const std::int32_t* token_flags,
                         const float* x_f32, float* out_f32, std::uint16_t* out_bf16,
                         std::uint16_t* residual, hipStream_t stream) {
    constexpr int kRowsPerBlock = 256 / Group;
    const int row_blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
    const int nb = (NB > 0) ? NB : (k / 128);
    constexpr int kLutBytes =
        (LutMode == 1) ? kFastSwzLutBytes : ((LutMode == 2) ? 0 : kFastLutBytes);
    const std::size_t smem = kLutBytes + static_cast<std::size_t>(nb) * kFastHalfBlock * 2 +
                             static_cast<std::size_t>(nb) * 4 * sizeof(float);
    if (smem > 65536) throw std::invalid_argument("a16fast: GEMV shared memory exceeds LDS");
    const int grid_x = std::min(row_blocks, 256);
    static const std::string kname =
        "linear_a16fast_gemv_kernel<G" + std::to_string(Group) + ",M" + std::to_string(Mode) +
        ",NB" + std::to_string(NB) + ",L" + std::to_string(LutMode) + ">";
    const std::uint64_t flags = static_cast<std::uint64_t>((k / 512) > 0 ? (k / 512) : 1) * 4ull;
    const std::uint64_t act = static_cast<std::uint64_t>(k) * 2ull + (k / 32) * 4ull + flags;
    const std::uint64_t outb = static_cast<std::uint64_t>(n) * (Mode == 0 ? 4ull : 2ull);
    const std::uint64_t resread = Mode == 2 ? static_cast<std::uint64_t>(n) * 2ull : 0ull;
    const std::uint64_t rb = static_cast<std::uint64_t>(n) * nb * 28ull + act + resread;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        kname.c_str(), grid_x, 1, 1, 256, 1, 1, static_cast<unsigned>(smem), rb, outb);
    linear_a16fast_gemv_kernel<Group, Mode, NB, LutMode><<<grid_x, 256, smem, stream>>>(
        w, n, k, x_half, inv_scale, token_flags, x_f32, out_f32, out_bf16, residual, row_blocks, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
}

template <int Group, int Mode, int LutMode = 0>
void launch_fast_gemv(const std::uint8_t* w, int n, int k, const std::uint16_t* x_half,
                      const float* inv_scale, const std::int32_t* token_flags,
                      const float* x_f32, float* out_f32, std::uint16_t* out_bf16,
                      std::uint16_t* residual, hipStream_t stream) {
    if (k == 2048)
        launch_fast_gemv_nb<Group, Mode, 16, LutMode>(w, n, k, x_half, inv_scale, token_flags, x_f32,
                                                      out_f32, out_bf16, residual, stream);
    else if (k == 6144)
        launch_fast_gemv_nb<Group, Mode, 48, LutMode>(w, n, k, x_half, inv_scale, token_flags, x_f32,
                                                      out_f32, out_bf16, residual, stream);
    else
        launch_fast_gemv_nb<Group, Mode, 0, LutMode>(w, n, k, x_half, inv_scale, token_flags, x_f32,
                                                     out_f32, out_bf16, residual, stream);
}

template <int Group, int Mode, int Cols, int NB, int LutMode = 0>
void launch_fast_gemm_nb(const std::uint8_t* w, int n, int k, const std::uint16_t* x_half,
                         const float* inv_scale, const std::int32_t* token_flags,
                         const float* x_f32, int tiles, int token_offset, float* out_f32,
                         std::uint16_t* out_bf16, std::uint16_t* residual, hipStream_t stream) {
    constexpr int kRowsPerBlock = 256 / Group;
    constexpr int kLutBytes =
        (LutMode == 1) ? kFastSwzLutBytes : ((LutMode == 2) ? 0 : kFastLutBytes);
    const std::size_t xh_bytes = static_cast<std::size_t>(Cols) * Group * kFastHalfBlock * 2;
    const std::size_t smem = kLutBytes + ((xh_bytes + 15) & ~15) +
                             static_cast<std::size_t>(Cols) * Group * 4 * sizeof(float);
    if (smem > 65536) throw std::invalid_argument("a16fast: GEMM shared memory exceeds LDS");
    const int nb = (NB > 0) ? NB : (k / 128);
    dim3 grid(static_cast<unsigned>((n + kRowsPerBlock - 1) / kRowsPerBlock),
              static_cast<unsigned>(tiles), 1);
    static const std::string kname =
        "linear_a16fast_gemm_kernel<G" + std::to_string(Group) + ",M" + std::to_string(Mode) +
        ",C" + std::to_string(Cols) + ",NB" + std::to_string(NB) + ",L" +
        std::to_string(LutMode) + ">";
    const std::uint64_t tok = static_cast<std::uint64_t>(tiles) * Cols;
    const std::uint64_t flags = static_cast<std::uint64_t>((k / 512) > 0 ? (k / 512) : 1) * 4ull;
    const std::uint64_t act = tok * (static_cast<std::uint64_t>(k) * 2ull + (k / 32) * 4ull + flags);
    const std::uint64_t outb = tok * static_cast<std::uint64_t>(n) * (Mode == 0 ? 4ull : 2ull);
    const std::uint64_t resread = Mode == 2 ? tok * static_cast<std::uint64_t>(n) * 2ull : 0ull;
    const std::uint64_t rb = static_cast<std::uint64_t>(n) * nb * 28ull *
                                 static_cast<std::uint64_t>(tiles) +
                             act + resread;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        kname.c_str(), grid.x, grid.y, grid.z, 256, 1, 1, static_cast<unsigned>(smem), rb, outb);
    linear_a16fast_gemm_kernel<Group, Mode, Cols, NB, LutMode><<<grid, 256, smem, stream>>>(
        w, n, k, x_half, inv_scale, token_flags, x_f32, token_offset, out_f32, out_bf16,
        residual, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
}

template <int Group, int Mode, int Cols, int LutMode = 0>
void launch_fast_gemm(const std::uint8_t* w, int n, int k, const std::uint16_t* x_half,
                      const float* inv_scale, const std::int32_t* token_flags,
                      const float* x_f32, int tiles, int token_offset, float* out_f32,
                      std::uint16_t* out_bf16, std::uint16_t* residual, hipStream_t stream) {
    if (k == 2048)
        launch_fast_gemm_nb<Group, Mode, Cols, 16, LutMode>(w, n, k, x_half, inv_scale,
                                                             token_flags, x_f32, tiles,
                                                             token_offset, out_f32, out_bf16,
                                                             residual, stream);
    else if (k == 6144)
        launch_fast_gemm_nb<Group, Mode, Cols, 48, LutMode>(w, n, k, x_half, inv_scale,
                                                             token_flags, x_f32, tiles,
                                                             token_offset, out_f32, out_bf16,
                                                             residual, stream);
    else
        launch_fast_gemm_nb<Group, Mode, Cols, 0, LutMode>(w, n, k, x_half, inv_scale, token_flags,
                                                            x_f32, tiles, token_offset, out_f32,
                                                            out_bf16, residual, stream);
}

template <int Group, int Mode, int MaxCols, int LutMode = 0>
void fast_dispatch_impl(const std::uint8_t* w, int n, int k, const std::uint16_t* x_half,
                        const float* inv_scale, const std::int32_t* token_flags,
                        const float* x_f32, int tokens, float* out_f32,
                        std::uint16_t* out_bf16, std::uint16_t* residual, hipStream_t stream) {
    int offset = 0;
    if constexpr (MaxCols >= 16) {
        if (tokens - offset >= 16) {
            const int tiles = (tokens - offset) / 16;
            launch_fast_gemm<Group, Mode, 16, LutMode>(w, n, k, x_half, inv_scale, token_flags, x_f32, tiles,
                                               offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 16;
        }
    }
    if constexpr (MaxCols >= 8) {
        if (tokens - offset >= 8) {
            const int tiles = (tokens - offset) / 8;
            launch_fast_gemm<Group, Mode, 8, LutMode>(w, n, k, x_half, inv_scale, token_flags, x_f32, tiles,
                                              offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 8;
        }
    }
    if constexpr (MaxCols >= 4) {
        if (tokens - offset >= 4) {
            const int tiles = (tokens - offset) / 4;
            launch_fast_gemm<Group, Mode, 4, LutMode>(w, n, k, x_half, inv_scale, token_flags, x_f32, tiles,
                                              offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 4;
        }
    }
    if constexpr (MaxCols >= 2) {
        if (tokens - offset >= 2) {
            const int tiles = (tokens - offset) / 2;
            launch_fast_gemm<Group, Mode, 2, LutMode>(w, n, k, x_half, inv_scale, token_flags, x_f32, tiles,
                                              offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 2;
        }
    }
    if (tokens - offset > 0) {
        const std::size_t o = static_cast<std::size_t>(offset) * n;
        const std::size_t xo = static_cast<std::size_t>(offset) * k;
        const std::size_t so = static_cast<std::size_t>(offset) * (k >> 5);
        launch_fast_gemv<Group, Mode, LutMode>(w, n, k, x_half + xo, inv_scale + so, token_flags + offset * (k / 512),
                                      x_f32 + xo, out_f32 ? out_f32 + o : nullptr,
                                      out_bf16 ? out_bf16 + o : nullptr,
                                      residual ? residual + o : nullptr, stream);
    }
}

template <int Mode0, int Mode1, int Mode2>
void launch_fast_fused(const std::uint8_t* w0, int n0, const std::uint8_t* w1, int n1,
                       const std::uint8_t* w2, int n2, float* o0f, std::uint16_t* o0h,
                       float* o1f, std::uint16_t* o1h, float* o2f, std::uint16_t* o2h,
                       const std::uint16_t* x_half, const float* inv_scale,
                       const std::int32_t* token_flags, const float* x_f32, hipStream_t stream) {
    constexpr std::uint64_t kRowBytes = 16ull * 28ull; // 448 B
    const int rb0 = n0 / 16;
    const int rb1 = n1 / 16;
    const int rb2 = n2 / 16;
    const int total_rb = rb0 + rb1 + rb2;
    constexpr std::size_t kSmem = kFastSwzLutBytes + 16 * kFastHalfBlock * 2 + 64 * 4;
    int grid_x = std::min(total_rb, 256);
    static const std::string kname = "linear_a16fast_gemv_fused_kernel<M" +
                                     std::to_string(Mode0) + ",M" + std::to_string(Mode1) +
                                     ",M" + std::to_string(Mode2) + ">";
    const std::uint64_t wbytes = static_cast<std::uint64_t>(n0 + n1 + n2) * kRowBytes;
    const std::uint64_t act = 2048ull * 2ull + 64ull * 4ull + 4ull;
    const std::uint64_t outb =
        static_cast<std::uint64_t>(n0) * (Mode0 == 0 ? 4ull : 2ull) +
        static_cast<std::uint64_t>(n1) * (Mode1 == 0 ? 4ull : 2ull) +
        static_cast<std::uint64_t>(n2) * (Mode2 == 0 ? 4ull : 2ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        kname.c_str(), grid_x, 1, 1, 256, 1, 1, static_cast<unsigned>(kSmem), wbytes + act, outb);
    linear_a16fast_gemv_fused_kernel<Mode0, Mode1, Mode2><<<grid_x, 256, kSmem, stream>>>(
        w0, n0, w1, n1, w2, n2, o0f, o0h, o1f, o1h, o2f, o2h, x_half, inv_scale, token_flags,
        x_f32, rb0, rb1, total_rb, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
}

template <int Mode>
void linear_fast_impl(const void* weight_ptq_dev, int n, int k, const std::uint16_t* x_half,
                      const float* inv_scale, const std::int32_t* token_flags,
                      const float* x_f32, int tokens, float* out_f32, std::uint16_t* out_bf16,
                      std::uint16_t* residual, int lanes_per_row, hipStream_t stream) {
    const auto* w = static_cast<const std::uint8_t*>(weight_ptq_dev);
    if (tokens == 1) {
        if (lanes_per_row == 16)
            launch_fast_gemv<16, Mode, 1>(w, n, k, x_half, inv_scale, token_flags, x_f32,
                                          out_f32, out_bf16, residual, stream);
        else
            launch_fast_gemv<8, Mode, 1>(w, n, k, x_half, inv_scale, token_flags, x_f32, out_f32,
                                         out_bf16, residual, stream);
        NINFER_HIP_CHECK(hipGetLastError());
        return;
    }
    fast_dispatch_impl<4, Mode, 4, 2>(w, n, k, x_half, inv_scale, token_flags, x_f32, tokens,
                                       out_f32, out_bf16, residual, stream);
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace

void a16fast_prepare(const float* x_f32, int tokens, int k, std::uint16_t* x_half,
                     float* inv_scale, std::int32_t* token_flags, hipStream_t stream) {
    if (!x_f32 || !x_half || !inv_scale || !token_flags || tokens <= 0 || k <= 0 || k % 32 != 0)
        throw std::invalid_argument("a16fast_prepare: invalid geometry");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * k * 4ull;
    const int fb = (k / 512) > 0 ? (k / 512) : 1;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) *
                             (static_cast<std::uint64_t>(k) * 2ull + (k / 32) * 4ull +
                              static_cast<std::uint64_t>(fb) * 4ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "a16fast_prepare_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0, rb, wb);
    a16fast_prepare_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        x_f32, tokens, k, x_half, inv_scale, token_flags, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void linear_ptq_a16fast_f32(const void* weight_ptq_dev, int n, int k,
                            const std::uint16_t* x_half, const float* inv_scale,
                            const std::int32_t* token_flags, int tokens,
                            const float* x_f32_original, float* out_f32, int lanes_per_row,
                            hipStream_t stream) {
    if (!weight_ptq_dev || !x_half || !inv_scale || !token_flags || !x_f32_original || !out_f32 ||
        n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq_a16fast_f32: invalid geometry");
    if (lanes_per_row != 8 && lanes_per_row != 16 && lanes_per_row != 4)
        throw std::invalid_argument("linear_ptq_a16fast_f32: lanes_per_row invalid");
    linear_fast_impl<0>(weight_ptq_dev, n, k, x_half, inv_scale, token_flags, x_f32_original,
                        tokens, out_f32, nullptr, nullptr, lanes_per_row, stream);
}

void linear_ptq_a16fast_bf16(const void* weight_ptq_dev, int n, int k,
                             const std::uint16_t* x_half, const float* inv_scale,
                             const std::int32_t* token_flags, int tokens,
                             const float* x_f32_original, std::uint16_t* out_bf16,
                             int lanes_per_row, hipStream_t stream) {
    if (!weight_ptq_dev || !x_half || !inv_scale || !token_flags || !x_f32_original || !out_bf16 ||
        n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq_a16fast_bf16: invalid geometry");
    if (lanes_per_row != 8 && lanes_per_row != 16 && lanes_per_row != 4)
        throw std::invalid_argument("linear_ptq_a16fast_bf16: lanes_per_row invalid");
    linear_fast_impl<1>(weight_ptq_dev, n, k, x_half, inv_scale, token_flags, x_f32_original,
                        tokens, nullptr, out_bf16, nullptr, lanes_per_row, stream);
}

void linear_ptq_a16fast_add_bf16(const void* weight_ptq_dev, int n, int k,
                                 const std::uint16_t* x_half, const float* inv_scale,
                                 const std::int32_t* token_flags, int tokens,
                                 const float* x_f32_original, std::uint16_t* residual_bf16,
                                 int lanes_per_row, hipStream_t stream) {
    if (!weight_ptq_dev || !x_half || !inv_scale || !token_flags || !x_f32_original ||
        !residual_bf16 || n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq_a16fast_add_bf16: invalid geometry");
    if (lanes_per_row != 8 && lanes_per_row != 16 && lanes_per_row != 4)
        throw std::invalid_argument("linear_ptq_a16fast_add_bf16: lanes_per_row invalid");
    linear_fast_impl<2>(weight_ptq_dev, n, k, x_half, inv_scale, token_flags, x_f32_original,
                        tokens, nullptr, nullptr, residual_bf16, lanes_per_row, stream);
}


void linear_ptq_a16fast_gemv_fused(const void* w0, int n0, float* o0f, std::uint16_t* o0h,
                                   int mode0, const void* w1, int n1, float* o1f,
                                   std::uint16_t* o1h, int mode1, const void* w2, int n2,
                                   float* o2f, std::uint16_t* o2h, int mode2,
                                   const std::uint16_t* x_half, const float* inv_scale,
                                   const std::int32_t* token_flags, int tokens,
                                   const float* x_f32_original, int lanes_per_row,
                                   hipStream_t stream) {
    if (!w0 || !w1 || !x_half || !inv_scale || !token_flags || !x_f32_original || tokens != 1 ||
        n0 <= 0 || n0 % 16 != 0 || n1 <= 0 || n1 % 16 != 0)
        throw std::invalid_argument("linear_ptq_a16fast_gemv_fused: invalid geometry");
    if (n2 > 0 && (!w2 || n2 % 16 != 0))
        throw std::invalid_argument("linear_ptq_a16fast_gemv_fused: invalid third geometry");
    if (lanes_per_row != 16)
        throw std::invalid_argument("linear_ptq_a16fast_gemv_fused: requires lanes_per_row=16");
    const auto* a = static_cast<const std::uint8_t*>(w0);
    const auto* b = static_cast<const std::uint8_t*>(w1);
    const auto* c = static_cast<const std::uint8_t*>(w2);
    if (n2 == 0) {
        if (mode0 == 0 && mode1 == 0)
            launch_fast_fused<0, 0, 0>(a, n0, b, n1, nullptr, 0, o0f, o0h, o1f, o1h, nullptr,
                                       nullptr, x_half, inv_scale, token_flags, x_f32_original,
                                       stream);
        else if (mode0 == 0 && mode1 == 1)
            launch_fast_fused<0, 1, 0>(a, n0, b, n1, nullptr, 0, o0f, o0h, o1f, o1h, nullptr,
                                       nullptr, x_half, inv_scale, token_flags, x_f32_original,
                                       stream);
        else if (mode0 == 1 && mode1 == 1)
            launch_fast_fused<1, 1, 0>(a, n0, b, n1, nullptr, 0, o0f, o0h, o1f, o1h, nullptr,
                                       nullptr, x_half, inv_scale, token_flags, x_f32_original,
                                       stream);
        else
            throw std::invalid_argument("linear_ptq_a16fast_gemv_fused: unsupported mode pair");
    } else {
        if (mode0 != 1 || mode1 != 1 || mode2 != 1)
            throw std::invalid_argument("linear_ptq_a16fast_gemv_fused: third matrix requires BF16");
        launch_fast_fused<1, 1, 1>(a, n0, b, n1, c, n2, o0f, o0h, o1f, o1h, o2f, o2h, x_half,
                                   inv_scale, token_flags, x_f32_original, stream);
    }
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::engine::ops
