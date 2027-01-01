// Tiled INT8 x2 (dual-pass activation) MoE kernels for Q4_0 and Q4_K.
// Keeps weights in LDS across both x0 and x1 passes so Gemma-4 / Qwen4 Q4_0/Q4_K
// prefill achieves tiled throughput with exact a8_x2 accuracy.
#include "ops/ggml_ops_internal.cuh"

namespace rocminfer::ops::ggml {
namespace {

template <std::uint32_t Type, int NT, bool LoopTiles, bool GeGLU = true>
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
__global__ void grouped_gate_up_i8_x2_tiled_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k,
    const std::int8_t* __restrict__ xq0, const std::int8_t* __restrict__ xq1,
    const float* __restrict__ sx0, const float* __restrict__ sx1,
    const std::int32_t* __restrict__ sumq0, const std::int32_t* __restrict__ sumq1,
    int x_tokens, const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    static_assert(Type == kQ4_0 || Type == kQ4_K,
                  "grouped gate/up x2 tiled kernel: Q4_0 or Q4_K only");
    static_assert(NT == 16 || NT == 32,
                  "grouped gate/up x2 tiled kernel: NT 16 or 32");
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int RT = 16;
    constexpr int RPW = NT / 8;
    constexpr int NJ = RPW / 2;
    constexpr int kRowStride = 272;
    constexpr int kScaleStride = 17;
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0 || int(blockIdx.z) * NT >= count) return;
    const int route_base = slot_offsets[expert];
    const int row_base = int(blockIdx.x) * RT;
    if (row_base >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = lane & 15;
    const int half = lane >> 4;
    const int warp_route0 = warp * RPW;

    __shared__ __align__(16) std::int8_t sw[2 * RT * kRowStride];
    __shared__ __align__(16) float sws[2 * RT * kScaleStride];
    __shared__ __align__(16) float swm[Type == kQ4_K ? 2 * RT * kScaleStride : 1];
    __shared__ __align__(16) std::int8_t sxq0[NT * kRowStride];
    __shared__ __align__(16) std::int8_t sxq1[NT * kRowStride];
    __shared__ __align__(16) float sxs0[NT * 9];
    __shared__ __align__(16) float sxs1[NT * 9];
    __shared__ __align__(16) std::int32_t ssum0[Type == kQ4_K ? NT * 9 : 1];
    __shared__ __align__(16) std::int32_t ssum1[Type == kQ4_K ? NT * 9 : 1];
    __shared__ int s_xtok[NT];

    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    const int nblocks = k >> 8;
    const std::uint64_t row_bytes = std::uint64_t(nblocks) * 144ull;
    const int rp = row_base + pair;
    const bool rp_ok = rp < rows;
    int route_tile = int(blockIdx.z) * NT;
    for (;;) {
        const int rem_routes = count - route_tile;
        if (tid < NT) {
            int xt = 0;
            const int local = route_tile + tid;
            if (local < count) {
                const int route = route_base + local;
                xt = x_row_ids ? x_row_ids[route] : 0;
                if (xt < 0 || xt >= x_tokens) xt = 0;
            }
            s_xtok[tid] = xt;
        }
        float ag[NJ];
        float au[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            ag[j] = 0.0f;
            au[j] = 0.0f;
        }
        __syncthreads();
        for (int kb = 0; kb < nblocks; ++kb) {
            constexpr int kChunks = NT * 16;
            constexpr int kChunkIters = (kChunks + 255) / 256;
#pragma unroll
            for (int it = 0; it < kChunkIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kChunks) {
                    const int sr = idx >> 4;
                    const int chunk = idx & 15;
                    const int local = route_tile + sr;
                    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                    if (local < count) {
                        const std::uint64_t off_x =
                            std::uint64_t(s_xtok[sr]) * k + kb * 256 + chunk * 16;
                        v0 = *reinterpret_cast<const uint4*>(xq0 + off_x);
                        v1 = *reinterpret_cast<const uint4*>(xq1 + off_x);
                    }
                    *reinterpret_cast<uint4*>(sxq0 + sr * kRowStride + chunk * 16) = v0;
                    *reinterpret_cast<uint4*>(sxq1 + sr * kRowStride + chunk * 16) = v1;
                }
            }
            constexpr int kScales = NT * 8;
            constexpr int kScaleIters = (kScales + 255) / 256;
#pragma unroll
            for (int it = 0; it < kScaleIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kScales) {
                    const int sr = idx >> 3;
                    const int ss = idx & 7;
                    float sc0 = 0.0f, sc1 = 0.0f;
                    std::int32_t sq0 = 0, sq1 = 0;
                    if (route_tile + sr < count) {
                        const std::size_t off_s =
                            std::uint64_t(s_xtok[sr]) * nblocks * 8 + kb * 8 + ss;
                        sc0 = sx0[off_s];
                        sc1 = sx1[off_s];
                        if constexpr (Type == kQ4_K) {
                            sq0 = sumq0[off_s];
                            sq1 = sumq1[off_s];
                        }
                    }
                    sxs0[sr * 9 + ss] = sc0;
                    sxs1[sr * 9 + ss] = sc1;
                    if constexpr (Type == kQ4_K) {
                        ssum0[sr * 9 + ss] = sq0;
                        ssum1[sr * 9 + ss] = sq1;
                    }
                }
            }
            if constexpr (Type == kQ4_K) {
                const int il = lane >> 3;
                const int ir = lane & 7;
                uint4 head[4];
                std::uint32_t q4v[4];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int row_local = warp * 4 + ri;
                    const bool is_up = row_local >= RT;
                    const int rpair = is_up ? row_local - RT : row_local;
                    int gr = row_base + rpair;
                    if (gr >= rows) gr = rows - 1;
                    const std::uint8_t* blk =
                        (is_up ? wu : wg) + std::uint64_t(gr) * row_bytes +
                        std::uint64_t(kb) * 144ull;
                    head[ri] = *reinterpret_cast<const uint4*>(blk);
                    q4v[ri] = detail::load_bytes<std::uint32_t>(blk + 16 + 32 * il + 4 * ir);
                }
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int row_local = warp * 4 + ri;
                    std::int8_t* dst = sw + row_local * kRowStride + 64 * il + 4 * ir;
                    *reinterpret_cast<std::uint32_t*>(dst) = q4v[ri] & 0x0F0F0F0Fu;
                    *reinterpret_cast<std::uint32_t*>(dst + 32) = (q4v[ri] >> 4) & 0x0F0F0F0Fu;
                    if (ir == 0) {
                        const float dall =
                            dev::fp16_to_f32(static_cast<std::uint16_t>(head[ri].x));
                        const float dmin =
                            dev::fp16_to_f32(static_cast<std::uint16_t>(head[ri].x >> 16));
                        int sc0, mn0, sc1, mn1;
                        detail::k_scale_min6(head[ri].y, head[ri].z, head[ri].w, il, sc0, mn0,
                                             sc1, mn1);
                        sws[row_local * kScaleStride + 2 * il] = dall * float(sc0);
                        swm[row_local * kScaleStride + 2 * il] = dmin * float(mn0);
                        sws[row_local * kScaleStride + 2 * il + 1] = dall * float(sc1);
                        swm[row_local * kScaleStride + 2 * il + 1] = dmin * float(mn1);
                    }
                }
            } else {
                const int row_local = tid >> 3;
                const int blk32 = tid & 7;
                const bool is_up = row_local >= RT;
                const int rpair = is_up ? row_local - RT : row_local;
                int gr = row_base + rpair;
                if (gr >= rows) gr = rows - 1;
                const std::uint8_t* blk =
                    (is_up ? wu : wg) + std::uint64_t(gr) * row_bytes +
                    std::uint64_t(kb) * 144ull + std::uint64_t(blk32) * 18ull;
                const std::uint32_t q0 = detail::load_bytes<std::uint32_t>(blk + 2);
                const std::uint32_t q1 = detail::load_bytes<std::uint32_t>(blk + 6);
                const std::uint32_t q2 = detail::load_bytes<std::uint32_t>(blk + 10);
                const std::uint32_t q3 = detail::load_bytes<std::uint32_t>(blk + 14);
                const uint4 lo4 =
                    make_uint4(q4_0_signed_bytes4(q0 & 0x0F0F0F0Fu),
                               q4_0_signed_bytes4(q1 & 0x0F0F0F0Fu),
                               q4_0_signed_bytes4(q2 & 0x0F0F0F0Fu),
                               q4_0_signed_bytes4(q3 & 0x0F0F0F0Fu));
                const uint4 hi4 =
                    make_uint4(q4_0_signed_bytes4((q0 >> 4) & 0x0F0F0F0Fu),
                               q4_0_signed_bytes4((q1 >> 4) & 0x0F0F0F0Fu),
                               q4_0_signed_bytes4((q2 >> 4) & 0x0F0F0F0Fu),
                               q4_0_signed_bytes4((q3 >> 4) & 0x0F0F0F0Fu));
                std::int8_t* dst = sw + row_local * kRowStride + blk32 * 32;
                *reinterpret_cast<uint4*>(dst) = lo4;
                *reinterpret_cast<uint4*>(dst + 16) = hi4;
                sws[row_local * kScaleStride + blk32] = detail::half_at(blk);
            }
            __syncthreads();
            if (warp_route0 < rem_routes) {
                for (int s = 0; s < 8; ++s) {
                    int ig0[NJ], iu0[NJ], ig1[NJ], iu1[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        ig0[j] = 0; iu0[j] = 0;
                        ig1[j] = 0; iu1[j] = 0;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int off = s * 32 + h * 16;
                        const uint4 wgv =
                            *reinterpret_cast<const uint4*>(sw + pair * kRowStride + off);
                        const uint4 wuv =
                            *reinterpret_cast<const uint4*>(sw + (RT + pair) * kRowStride + off);
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const uint4 xv0 =
                                *reinterpret_cast<const uint4*>(sxq0 + rloc * kRowStride + off);
                            const uint4 xv1 =
                                *reinterpret_cast<const uint4*>(sxq1 + rloc * kRowStride + off);
                            int dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
                            dg0 = i8_sdot4(wgv.x, xv0.x, dg0);
                            dg0 = i8_sdot4(wgv.y, xv0.y, dg0);
                            dg0 = i8_sdot4(wgv.z, xv0.z, dg0);
                            dg0 = i8_sdot4(wgv.w, xv0.w, dg0);
                            du0 = i8_sdot4(wuv.x, xv0.x, du0);
                            du0 = i8_sdot4(wuv.y, xv0.y, du0);
                            du0 = i8_sdot4(wuv.z, xv0.z, du0);
                            du0 = i8_sdot4(wuv.w, xv0.w, du0);
                            dg1 = i8_sdot4(wgv.x, xv1.x, dg1);
                            dg1 = i8_sdot4(wgv.y, xv1.y, dg1);
                            dg1 = i8_sdot4(wgv.z, xv1.z, dg1);
                            dg1 = i8_sdot4(wgv.w, xv1.w, dg1);
                            du1 = i8_sdot4(wuv.x, xv1.x, du1);
                            du1 = i8_sdot4(wuv.y, xv1.y, du1);
                            du1 = i8_sdot4(wuv.z, xv1.z, du1);
                            du1 = i8_sdot4(wuv.w, xv1.w, du1);
                            ig0[j] += dg0; iu0[j] += du0;
                            ig1[j] += dg1; iu1[j] += du1;
                        }
                    }
                    const float wsg = sws[pair * kScaleStride + s];
                    const float wsu = sws[(RT + pair) * kScaleStride + s];
                    if constexpr (Type == kQ4_K) {
                        const float wmg = swm[pair * kScaleStride + s];
                        const float wmu = swm[(RT + pair) * kScaleStride + s];
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const float xs0 = sxs0[rloc * 9 + s];
                            const float xs1 = sxs1[rloc * 9 + s];
                            const float sq0f = float(ssum0[rloc * 9 + s]);
                            const float sq1f = float(ssum1[rloc * 9 + s]);
                            ag[j] = fmaf(xs0, fmaf(wsg, float(ig0[j]), -(wmg * sq0f)), ag[j]);
                            ag[j] = fmaf(xs1, fmaf(wsg, float(ig1[j]), -(wmg * sq1f)), ag[j]);
                            au[j] = fmaf(xs0, fmaf(wsu, float(iu0[j]), -(wmu * sq0f)), au[j]);
                            au[j] = fmaf(xs1, fmaf(wsu, float(iu1[j]), -(wmu * sq1f)), au[j]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const float xs0 = sxs0[rloc * 9 + s];
                            const float xs1 = sxs1[rloc * 9 + s];
                            ag[j] = fmaf(wsg, fmaf(xs0, float(ig0[j]), xs1 * float(ig1[j])), ag[j]);
                            au[j] = fmaf(wsu, fmaf(xs0, float(iu0[j]), xs1 * float(iu1[j])), au[j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (rp_ok) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (warp_route0 + 2 * j >= rem_routes) continue;
                const int rloc = warp_route0 + 2 * j + half;
                if (route_tile + rloc >= count) continue;
                const int route = route_base + route_tile + rloc;
                const float g = ag[j];
                const float u = au[j];
                float actv;
                if constexpr (GeGLU) {
                    const float g3 = g * g * g;
                    const float inner = 0.7978845608028654f * (g + 0.044715f * g3);
                    actv = 0.5f * g * (1.0f + tanhf(inner));
                } else {
                    actv = silu_f32(g);
                }
                out[std::uint64_t(route) * out_stride + rp] = actv * u;
            }
        }
        if constexpr (!LoopTiles) break;
        route_tile += int(gridDim.z) * NT;
        if (route_tile >= count) break;
    }
}

template <std::uint32_t Type, int NT, bool LoopTiles>
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
__global__ void grouped_down_i8_x2_tiled_kernel(
    const std::uint8_t* const* __restrict__ w_ptrs, const int* __restrict__ counts,
    const int* __restrict__ slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* __restrict__ xq0, const std::int8_t* __restrict__ xq1,
    const float* __restrict__ sx0, const float* __restrict__ sx1,
    const std::int32_t* __restrict__ sumq0, const std::int32_t* __restrict__ sumq1,
    int max_count, float* __restrict__ out, int out_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    static_assert(Type == kQ4_0 || Type == kQ4_K,
                  "grouped down x2 tiled kernel: Q4_0 or Q4_K only");
    static_assert(NT == 16 || NT == 32,
                  "grouped down x2 tiled kernel: NT 16 or 32");
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int RT = 64;
    constexpr int RPW = NT / 8;
    constexpr int NJ = RPW / 2;
    constexpr int kRowStride = 272;
    constexpr int kScaleStride = 9;
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0 || int(blockIdx.z) * NT >= count) return;
    const int route_base = slot_offsets[expert];
    const int row_base = int(blockIdx.x) * RT;
    if (row_base >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = lane & 15;
    const int half = lane >> 4;
    const int warp_route0 = warp * RPW;

    __shared__ __align__(16) std::int8_t sw[RT * kRowStride];
    __shared__ __align__(16) float sws[RT * kScaleStride];
    __shared__ __align__(16) float swm[Type == kQ4_K ? RT * kScaleStride : 1];
    __shared__ __align__(16) std::int8_t sxq0[NT * kRowStride];
    __shared__ __align__(16) std::int8_t sxq1[NT * kRowStride];
    __shared__ __align__(16) float sxs0[NT * 9];
    __shared__ __align__(16) float sxs1[NT * 9];
    __shared__ __align__(16) std::int32_t ssum0[Type == kQ4_K ? NT * 9 : 1];
    __shared__ __align__(16) std::int32_t ssum1[Type == kQ4_K ? NT * 9 : 1];

    const std::uint8_t* w = w_ptrs[expert];
    const int sb_per_row = k >> 5;
    const std::uint64_t row_bytes =
        Type == kQ4_K ? std::uint64_t(k >> 8) * 144ull
                      : std::uint64_t(sb_per_row) * 18ull;
    const int nkblocks = (k + 255) >> 8;
    int route_tile = int(blockIdx.z) * NT;
    for (;;) {
        const int rem_routes = count - route_tile;
        float acc[4][NJ];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) acc[i][j] = 0.0f;
        for (int kb = 0; kb < nkblocks; ++kb) {
            const int k0 = kb * 256;
            const int blocks32 = min(8, (k - k0) >> 5);
            const int rem_bytes = min(256, k - k0);
            constexpr int kChunks = NT * 16;
            constexpr int kChunkIters = (kChunks + 255) / 256;
#pragma unroll
            for (int it = 0; it < kChunkIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kChunks) {
                    const int sr = idx >> 4;
                    const int chunk = idx & 15;
                    const int local = route_tile + sr;
                    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                    if (local < count && chunk * 16 < rem_bytes) {
                        const std::uint64_t off_x =
                            std::uint64_t(route_base + local) * k + k0 + chunk * 16;
                        v0 = *reinterpret_cast<const uint4*>(xq0 + off_x);
                        v1 = *reinterpret_cast<const uint4*>(xq1 + off_x);
                    }
                    *reinterpret_cast<uint4*>(sxq0 + sr * kRowStride + chunk * 16) = v0;
                    *reinterpret_cast<uint4*>(sxq1 + sr * kRowStride + chunk * 16) = v1;
                }
            }
            constexpr int kScales = NT * 8;
            constexpr int kScaleIters = (kScales + 255) / 256;
#pragma unroll
            for (int it = 0; it < kScaleIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kScales) {
                    const int sr = idx >> 3;
                    const int ss = idx & 7;
                    float sc0 = 0.0f, sc1 = 0.0f;
                    std::int32_t sq0 = 0, sq1 = 0;
                    if (route_tile + sr < count && ss < blocks32) {
                        const std::size_t off_s =
                            std::uint64_t(route_base + route_tile + sr) * sb_per_row +
                            kb * 8 + ss;
                        sc0 = sx0[off_s];
                        sc1 = sx1[off_s];
                        if constexpr (Type == kQ4_K) {
                            sq0 = sumq0[off_s];
                            sq1 = sumq1[off_s];
                        }
                    }
                    sxs0[sr * 9 + ss] = sc0;
                    sxs1[sr * 9 + ss] = sc1;
                    if constexpr (Type == kQ4_K) {
                        ssum0[sr * 9 + ss] = sq0;
                        ssum1[sr * 9 + ss] = sq1;
                    }
                }
            }
            if constexpr (Type == kQ4_K) {
                const int il = lane >> 3;
                const int ir = lane & 7;
                uint4 head[8];
                std::uint32_t q4v[8];
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    const int row_local = warp * 8 + ri;
                    int gr = row_base + row_local;
                    if (gr >= rows) gr = rows - 1;
                    const std::uint8_t* blk =
                        w + std::uint64_t(gr) * row_bytes + std::uint64_t(kb) * 144ull;
                    head[ri] = *reinterpret_cast<const uint4*>(blk);
                    q4v[ri] = detail::load_bytes<std::uint32_t>(blk + 16 + 32 * il + 4 * ir);
                }
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    const int row_local = warp * 8 + ri;
                    std::int8_t* dst = sw + row_local * kRowStride + 64 * il + 4 * ir;
                    *reinterpret_cast<std::uint32_t*>(dst) = q4v[ri] & 0x0F0F0F0Fu;
                    *reinterpret_cast<std::uint32_t*>(dst + 32) = (q4v[ri] >> 4) & 0x0F0F0F0Fu;
                    if (ir == 0) {
                        const float dall =
                            dev::fp16_to_f32(static_cast<std::uint16_t>(head[ri].x));
                        const float dmin =
                            dev::fp16_to_f32(static_cast<std::uint16_t>(head[ri].x >> 16));
                        int sc0, mn0, sc1, mn1;
                        detail::k_scale_min6(head[ri].y, head[ri].z, head[ri].w, il, sc0, mn0,
                                             sc1, mn1);
                        sws[row_local * kScaleStride + 2 * il] = dall * float(sc0);
                        swm[row_local * kScaleStride + 2 * il] = dmin * float(mn0);
                        sws[row_local * kScaleStride + 2 * il + 1] = dall * float(sc1);
                        swm[row_local * kScaleStride + 2 * il + 1] = dmin * float(mn1);
                    }
                }
            } else {
                const int b = lane >> 2;
                const int sub = lane & 3;
                std::uint32_t q4v[8];
                float d0v[8];
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    const int row_local = warp * 8 + ri;
                    int gr = row_base + row_local;
                    if (gr >= rows) gr = rows - 1;
                    q4v[ri] = 0u;
                    d0v[ri] = 0.0f;
                    if (b < blocks32) {
                        const std::uint8_t* blk = w + std::uint64_t(gr) * row_bytes +
                                                  std::uint64_t(kb * 8 + b) * 18ull;
                        q4v[ri] = detail::load_bytes<std::uint32_t>(blk + 2 + sub * 4);
                        if (sub == 0) d0v[ri] = detail::half_at(blk);
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (b >= blocks32) continue;
                    const int row_local = warp * 8 + ri;
                    if (sub == 0) sws[row_local * kScaleStride + b] = d0v[ri];
                    const std::uint32_t q4 = q4v[ri];
                    const std::uint32_t lo = q4_0_signed_bytes4(q4 & 0x0F0F0F0Fu);
                    const std::uint32_t hi = q4_0_signed_bytes4((q4 >> 4) & 0x0F0F0F0Fu);
                    const int dst_off = row_local * kRowStride + b * 32 + sub * 4;
                    *reinterpret_cast<std::uint32_t*>(sw + dst_off) = lo;
                    *reinterpret_cast<std::uint32_t*>(sw + dst_off + 16) = hi;
                }
            }
            __syncthreads();
            if (warp_route0 < rem_routes) {
                for (int s = 0; s < blocks32; ++s) {
                    const int off = s * 32;
                    uint4 x0_0[NJ], x0_1[NJ], x1_0[NJ], x1_1[NJ];
                    float xs0[NJ], xs1[NJ], sq0[NJ], sq1[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int rloc = warp_route0 + 2 * j + half;
                        x0_0[j] = *reinterpret_cast<const uint4*>(sxq0 + rloc * kRowStride + off);
                        x0_1[j] = *reinterpret_cast<const uint4*>(sxq0 + rloc * kRowStride + off + 16);
                        x1_0[j] = *reinterpret_cast<const uint4*>(sxq1 + rloc * kRowStride + off);
                        x1_1[j] = *reinterpret_cast<const uint4*>(sxq1 + rloc * kRowStride + off + 16);
                        xs0[j] = sxs0[rloc * 9 + s];
                        xs1[j] = sxs1[rloc * 9 + s];
                        if constexpr (Type == kQ4_K) {
                            sq0[j] = float(ssum0[rloc * 9 + s]);
                            sq1[j] = float(ssum1[rloc * 9 + s]);
                        } else {
                            sq0[j] = 0.0f;
                            sq1[j] = 0.0f;
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int rloc = pair + 16 * i;
                        const uint4 w0 =
                            *reinterpret_cast<const uint4*>(sw + rloc * kRowStride + off);
                        const uint4 w1 =
                            *reinterpret_cast<const uint4*>(sw + rloc * kRowStride + off + 16);
                        const float ws = sws[rloc * kScaleStride + s];
                        const float wm = (Type == kQ4_K) ? swm[rloc * kScaleStride + s] : 0.0f;
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            int d0 = 0, d1 = 0;
                            d0 = i8_sdot4(w0.x, x0_0[j].x, d0);
                            d0 = i8_sdot4(w0.y, x0_0[j].y, d0);
                            d0 = i8_sdot4(w0.z, x0_0[j].z, d0);
                            d0 = i8_sdot4(w0.w, x0_0[j].w, d0);
                            d0 = i8_sdot4(w1.x, x0_1[j].x, d0);
                            d0 = i8_sdot4(w1.y, x0_1[j].y, d0);
                            d0 = i8_sdot4(w1.z, x0_1[j].z, d0);
                            d0 = i8_sdot4(w1.w, x0_1[j].w, d0);
                            d1 = i8_sdot4(w0.x, x1_0[j].x, d1);
                            d1 = i8_sdot4(w0.y, x1_0[j].y, d1);
                            d1 = i8_sdot4(w0.z, x1_0[j].z, d1);
                            d1 = i8_sdot4(w0.w, x1_0[j].w, d1);
                            d1 = i8_sdot4(w1.x, x1_1[j].x, d1);
                            d1 = i8_sdot4(w1.y, x1_1[j].y, d1);
                            d1 = i8_sdot4(w1.z, x1_1[j].z, d1);
                            d1 = i8_sdot4(w1.w, x1_1[j].w, d1);
                            if constexpr (Type == kQ4_K) {
                                acc[i][j] = fmaf(xs0[j], fmaf(ws, float(d0), -(wm * sq0[j])),
                                                 acc[i][j]);
                                acc[i][j] = fmaf(xs1[j], fmaf(ws, float(d1), -(wm * sq1[j])),
                                                 acc[i][j]);
                            } else {
                                acc[i][j] = fmaf(ws, fmaf(xs0[j], float(d0), xs1[j] * float(d1)),
                                                 acc[i][j]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if (warp_route0 + 2 * j >= rem_routes) continue;
            const int rloc_r = warp_route0 + 2 * j + half;
            if (route_tile + rloc_r >= count) continue;
            const int route = route_base + route_tile + rloc_r;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int grow = row_base + pair + 16 * i;
                if (grow >= rows) continue;
                out[std::uint64_t(route) * out_stride + grow] = acc[i][j];
            }
        }
        if constexpr (!LoopTiles) break;
        route_tile += int(gridDim.z) * NT;
        if (route_tile >= count) break;
    }
}

template <std::uint32_t Type, int NT, bool GeGLU, bool LoopTiles>
void launch_gu_x2_impl(
    const std::uint8_t* const* wg, const std::uint8_t* const* wu, const int* counts,
    const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1,
    int x_tokens, int max_count, const int* x_row_ids, int out_stride, float* out,
    hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const unsigned gz = static_cast<unsigned>((max_count + NT - 1) / NT);
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) *
        std::uint64_t(k / 256) * 144ull * std::uint64_t(gz);
    const std::uint64_t out_bytes = std::uint64_t(max_count) * std::uint64_t(rows) * 4ull;
    const char* kname = GeGLU ? "grouped_moe_gate_up_geglu_i8_x2_tiled_kernel"
                              : "grouped_moe_gate_up_silu_i8_x2_tiled_kernel";
    constexpr std::size_t kStaticSmem =
        std::size_t(2 * 16 * 272) + std::size_t(2 * 16 * 17) * sizeof(float) +
        std::size_t(Type == kQ4_K ? 2 * 16 * 17 : 1) * sizeof(float) +
        std::size_t(2 * NT * 272) + std::size_t(2 * NT * 9) * sizeof(float) +
        std::size_t(Type == kQ4_K ? 2 * NT * 9 : 1) * sizeof(std::int32_t) +
        std::size_t(NT) * sizeof(int);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        kname, gx, gy, gz, 256, 1, 1, static_cast<unsigned>(kStaticSmem), wbytes, out_bytes);
    grouped_gate_up_i8_x2_tiled_kernel<Type, NT, LoopTiles, GeGLU>
        <<<dim3(gx, gy, gz), 256, 0, stream>>>(
            wg, wu, counts, slot_offsets, n_experts, rows, k,
            xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, x_row_ids, out_stride, out,
            ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type, int NT, bool LoopTiles>
void launch_down_x2_impl(
    const std::uint8_t* const* w, const int* counts, const int* slot_offsets,
    int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1,
    int max_count, float* out, int out_stride, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const unsigned gz = static_cast<unsigned>((max_count + NT - 1) / NT);
    const std::uint64_t wbytes =
        std::uint64_t(n_experts) * std::uint64_t(rows) *
        std::uint64_t(k / 32) * 18ull * std::uint64_t(gz);
    const std::uint64_t out_bytes = std::uint64_t(max_count) * std::uint64_t(rows) * 4ull;
    constexpr std::size_t kStaticSmem =
        std::size_t(64 * 272) + std::size_t(2 * NT * 272) +
        std::size_t(64 * 9) * sizeof(float) +
        std::size_t(Type == kQ4_K ? 64 * 9 : 1) * sizeof(float) +
        std::size_t(2 * NT * 9) * sizeof(float) +
        std::size_t(Type == kQ4_K ? 2 * NT * 9 : 1) * sizeof(std::int32_t);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "grouped_moe_down_i8_x2_tiled_kernel", gx, gy, gz, 256, 1, 1,
        static_cast<unsigned>(kStaticSmem), wbytes, out_bytes);
    grouped_down_i8_x2_tiled_kernel<Type, NT, LoopTiles>
        <<<dim3(gx, gy, gz), 256, 0, stream>>>(
            w, counts, slot_offsets, n_experts, rows, k,
            xq0, xq1, sx0, sx1, sumq0, sumq1, max_count, out, out_stride,
            ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace

bool launch_grouped_gate_up_tiled_i8_x2(
    std::uint32_t type, bool geglu,
    const std::uint8_t* const* wg, const std::uint8_t* const* wu, const int* counts,
    const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1,
    int x_tokens, int max_count, const int* x_row_ids, int out_stride, float* out,
    hipStream_t stream) {
    if ((k & 255) != 0) return false;
    const bool use32 = max_count >= 24;
    if (type == kQ4_0) {
        if (geglu) {
            if (use32) launch_gu_x2_impl<kQ4_0, 32, true, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
            else launch_gu_x2_impl<kQ4_0, 16, true, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
        } else {
            if (use32) launch_gu_x2_impl<kQ4_0, 32, false, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
            else launch_gu_x2_impl<kQ4_0, 16, false, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
        }
        return true;
    }
    if (type == kQ4_K) {
        if (geglu) {
            if (use32) launch_gu_x2_impl<kQ4_K, 32, true, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
            else launch_gu_x2_impl<kQ4_K, 16, true, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
        } else {
            if (use32) launch_gu_x2_impl<kQ4_K, 32, false, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
            else launch_gu_x2_impl<kQ4_K, 16, false, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, x_tokens, max_count, x_row_ids, out_stride, out, stream);
        }
        return true;
    }
    return false;
}

bool launch_grouped_down_tiled_i8_x2(
    std::uint32_t type,
    const std::uint8_t* const* w, const int* counts, const int* slot_offsets,
    int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1,
    int max_count, float* out, int out_stride, hipStream_t stream) {
    const bool use32 = max_count >= 24;
    if (type == kQ4_0) {
        if (use32) launch_down_x2_impl<kQ4_0, 32, true>(w, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, max_count, out, out_stride, stream);
        else launch_down_x2_impl<kQ4_0, 16, true>(w, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, max_count, out, out_stride, stream);
        return true;
    }
    if (type == kQ4_K) {
        if (use32) launch_down_x2_impl<kQ4_K, 32, true>(w, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, max_count, out, out_stride, stream);
        else launch_down_x2_impl<kQ4_K, 16, true>(w, counts, slot_offsets, n_experts, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, max_count, out, out_stride, stream);
        return true;
    }
    return false;
}

} // namespace rocminfer::ops::ggml
