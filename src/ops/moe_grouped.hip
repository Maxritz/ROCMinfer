// Grouped/fused MoE INT8 & FP32 kernels, routing, and scatter-add.
#include "ops/ggml_ops_internal.cuh"

namespace rocminfer::ops::ggml {

// Fused routed-expert gate+up+SiLU: decodes both weight rows per output row, loads each
// activation x once per token and stores silu(gate)*up. Same warp/reduction order as
// matmul_decode_kernel, so results are bitwise identical to gate GEMM + up GEMM + silu_mul.
template <std::uint32_t Type, int NT, int SK, bool GeGLU = false, int RPW = 1>
__launch_bounds__(SK == 1 ? 256 : 128) __global__ void fused_gate_up_silu_kernel(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu, int rows, int k,
    const float* __restrict__ x, int tokens, int token0, int out_stride, float* __restrict__ out,
    const int* __restrict__ x_row_ids, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_src[NT];
    __shared__ float s_g[SK > 1 ? SK : 1][NT];
    __shared__ float s_u[SK > 1 ? SK : 1][NT];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    __syncthreads();
    int row = 0;
    int split_id = 0;
    bool row_active = true;
    if constexpr (SK == 1) {
        row = int(blockIdx.x) * 8 + warp;
        row_active = row < rows;
        if (!row_active) row = 0;
    } else {
        row = int(blockIdx.x);
        split_id = warp;
    }
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int sr = s_src[t];
        xp[t] = sr >= 0 ? x + std::uint64_t(sr) * k : nullptr;
    }
    float ag[NT];
    float au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }

    if constexpr (RPW == 2) {
        static_assert(SK == 1 && NT == 1 && IsBlock256<Type>::value,
                      "fused_gate_up_silu_kernel RPW=2: SK1 NT1 block256");
        if (xp[0] == nullptr) return;
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const int row0 = (int(blockIdx.x) * 8 + warp) * 2;
        if (row0 >= rows) return;
        const bool row1_ok = row0 + 1 < rows;
        const std::uint8_t* g0 = wg + std::uint64_t(row0) * blocks * kBlockBytes;
        const std::uint8_t* u0 = wu + std::uint64_t(row0) * blocks * kBlockBytes;
        const std::uint8_t* g1 =
            row1_ok ? g0 + std::uint64_t(blocks) * kBlockBytes : g0;
        const std::uint8_t* u1 =
            row1_ok ? u0 + std::uint64_t(blocks) * kBlockBytes : u0;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            float xv[8];
            load_x8<Type>(xp[0] + b * 256, lane, xv);
            float vg[8], vu[8];
            int idx[8];
            decode256<Type>(g0 + std::uint64_t(b) * kBlockBytes, lane, vg, idx);
            decode256<Type>(u0 + std::uint64_t(b) * kBlockBytes, lane, vu, idx);
            const float sg0 = fmaf(vg[0], xv[0], vg[1] * xv[1]);
            const float sg1 = fmaf(vg[2], xv[2], vg[3] * xv[3]);
            const float sg2 = fmaf(vg[4], xv[4], vg[5] * xv[5]);
            const float sg3 = fmaf(vg[6], xv[6], vg[7] * xv[7]);
            ag0 += (sg0 + sg1) + (sg2 + sg3);
            const float su0 = fmaf(vu[0], xv[0], vu[1] * xv[1]);
            const float su1 = fmaf(vu[2], xv[2], vu[3] * xv[3]);
            const float su2 = fmaf(vu[4], xv[4], vu[5] * xv[5]);
            const float su3 = fmaf(vu[6], xv[6], vu[7] * xv[7]);
            au0 += (su0 + su1) + (su2 + su3);
            if (row1_ok) {
                decode256<Type>(g1 + std::uint64_t(b) * kBlockBytes, lane, vg, idx);
                decode256<Type>(u1 + std::uint64_t(b) * kBlockBytes, lane, vu, idx);
                const float tg0 = fmaf(vg[0], xv[0], vg[1] * xv[1]);
                const float tg1 = fmaf(vg[2], xv[2], vg[3] * xv[3]);
                const float tg2 = fmaf(vg[4], xv[4], vg[5] * xv[5]);
                const float tg3 = fmaf(vg[6], xv[6], vg[7] * xv[7]);
                ag1 += (tg0 + tg1) + (tg2 + tg3);
                const float tu0 = fmaf(vu[0], xv[0], vu[1] * xv[1]);
                const float tu1 = fmaf(vu[2], xv[2], vu[3] * xv[3]);
                const float tu2 = fmaf(vu[4], xv[4], vu[5] * xv[5]);
                const float tu3 = fmaf(vu[6], xv[6], vu[7] * xv[7]);
                au1 += (tu0 + tu1) + (tu2 + tu3);
            }
        }
        const auto act_value = [](float sg) {
            if constexpr (GeGLU) {
                const float g3 = sg * sg * sg;
                const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                return 0.5f * sg * (1.0f + tanhf(inner));
            } else {
                return silu_f32(sg);
            }
        };
        const float sg0 = warp_sum_32(ag0);
        const float su0 = warp_sum_32(au0);
        if (lane == 0)
            out[std::uint64_t(token0) * out_stride + row0] = act_value(sg0) * su0;
        if (row1_ok) {
            const float sg1 = warp_sum_32(ag1);
            const float su1 = warp_sum_32(au1);
            if (lane == 0)
                out[std::uint64_t(token0) * out_stride + row0 + 1] =
                    act_value(sg1) * su1;
        }
        return;
    }

    if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const std::uint8_t* wgr = wg + std::uint64_t(row) * blocks * kBlockBytes;
        const std::uint8_t* wur = wu + std::uint64_t(row) * blocks * kBlockBytes;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        const int ngroups = (blocks + 7) >> 3;
        for (int g = split_id; g < ngroups; g += SK) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            float vg[8];
            float vu[8];
            decode32_sub8<Type>(wgr + std::uint64_t(b) * kBlockBytes, sub, vg);
            decode32_sub8<Type>(wur + std::uint64_t(b) * kBlockBytes, sub, vu);
            if constexpr (Type == kQ8_0) {
                const int kbase = b * 32 + sub * 8;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                    const float tg0 = fmaf(vg[0], xa.x, vg[1] * xa.y);
                    const float tg1 = fmaf(vg[2], xa.z, vg[3] * xa.w);
                    const float tg2 = fmaf(vg[4], xb.x, vg[5] * xb.y);
                    const float tg3 = fmaf(vg[6], xb.z, vg[7] * xb.w);
                    ag[t] += (tg0 + tg1) + (tg2 + tg3);
                    const float tu0 = fmaf(vu[0], xa.x, vu[1] * xa.y);
                    const float tu1 = fmaf(vu[2], xa.z, vu[3] * xa.w);
                    const float tu2 = fmaf(vu[4], xb.x, vu[5] * xb.y);
                    const float tu3 = fmaf(vu[6], xb.z, vu[7] * xb.w);
                    au[t] += (tu0 + tu1) + (tu2 + tu3);
                }
            } else {
                const int kbase = b * 32 + sub * 4;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                    const float tg0 = fmaf(vg[0], xl.x, vg[4] * xh.x);
                    const float tg1 = fmaf(vg[1], xl.y, vg[5] * xh.y);
                    const float tg2 = fmaf(vg[2], xl.z, vg[6] * xh.z);
                    const float tg3 = fmaf(vg[3], xl.w, vg[7] * xh.w);
                    ag[t] += (tg0 + tg1) + (tg2 + tg3);
                    const float tu0 = fmaf(vu[0], xl.x, vu[4] * xh.x);
                    const float tu1 = fmaf(vu[1], xl.y, vu[5] * xh.y);
                    const float tu2 = fmaf(vu[2], xl.z, vu[6] * xh.z);
                    const float tu3 = fmaf(vu[3], xl.w, vu[7] * xh.w);
                    au[t] += (tu0 + tu1) + (tu2 + tu3);
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const std::uint8_t* wgr =
            row_active ? wg + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        const std::uint8_t* wur =
            row_active ? wu + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int b = split_id; b < blocks; b += SK) {
            if (!row_active) continue;
            const int kbase = b * 256;
            float vg[8], vu[8];
            int idxg[8], idxu[8];
            decode256<Type>(wgr + std::uint64_t(b) * kBlockBytes, lane, vg, idxg);
            decode256<Type>(wur + std::uint64_t(b) * kBlockBytes, lane, vu, idxu);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                float xv[8];
                load_x8<Type>(xp[t] + kbase, lane, xv);
                float sg0 = fmaf(vg[0], xv[0], vg[1] * xv[1]);
                float sg1 = fmaf(vg[2], xv[2], vg[3] * xv[3]);
                float sg2 = fmaf(vg[4], xv[4], vg[5] * xv[5]);
                float sg3 = fmaf(vg[6], xv[6], vg[7] * xv[7]);
                ag[t] += (sg0 + sg1) + (sg2 + sg3);
                float su0 = fmaf(vu[0], xv[0], vu[1] * xv[1]);
                float su1 = fmaf(vu[2], xv[2], vu[3] * xv[3]);
                float su2 = fmaf(vu[4], xv[4], vu[5] * xv[5]);
                float su3 = fmaf(vu[6], xv[6], vu[7] * xv[7]);
                au[t] += (su0 + su1) + (su2 + su3);
            }
        }
    } else {
        const std::uint8_t* wgr = nullptr;
        const std::uint8_t* wur = nullptr;
        if constexpr (Type == kF32) {
            wgr = wg + std::uint64_t(row) * k * 4;
            wur = wu + std::uint64_t(row) * k * 4;
            const float* fg = reinterpret_cast<const float*>(wgr);
            const float* fu = reinterpret_cast<const float*>(wur);
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float gv = fg[kk], uv = fu[kk];
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) {
                        ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                        au[t] = fmaf(uv, xp[t][kk], au[t]);
                    }
            }
        } else if constexpr (Type == kF16) {
            wgr = wg + std::uint64_t(row) * k * 2;
            wur = wu + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float gv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                const float uv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) {
                        ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                        au[t] = fmaf(uv, xp[t][kk], au[t]);
                    }
            }
        } else {
            wgr = wg + std::uint64_t(row) * k * 2;
            wur = wu + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float gv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                const float uv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) {
                        ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                        au[t] = fmaf(uv, xp[t][kk], au[t]);
                    }
            }
        }
    }

    if constexpr (SK == 1) {
        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sg = warp_sum_32(ag[t]);
                const float su = warp_sum_32(au[t]);
                if (lane == 0) {
                    float act;
                    if constexpr (GeGLU) {
                        const float g3 = sg * sg * sg;
                        const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                        act = 0.5f * sg * (1.0f + tanhf(inner));
                    } else {
                        act = silu_f32(sg);
                    }
                    out[std::uint64_t(token0 + t) * out_stride + row] = act * su;
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sg = warp_sum_32(ag[t]);
            const float su = warp_sum_32(au[t]);
            if (lane == 0) {
                s_g[warp][t] = sg;
                s_u[warp][t] = su;
            }
        }
        __syncthreads();
        if (tid < NT && s_src[tid] >= 0) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int w = 0; w < SK; ++w) {
                sg += s_g[w][tid];
                su += s_u[w][tid];
            }
            float act;
            if constexpr (GeGLU) {
                const float g3 = sg * sg * sg;
                const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                act = 0.5f * sg * (1.0f + tanhf(inner));
            } else {
                act = silu_f32(sg);
            }
            out[std::uint64_t(token0 + tid) * out_stride + row] = act * su;
        }
    }
}


// Fused routed-expert down projection + weighted scatter-add into ffn_out.
template <std::uint32_t Type, int NT, int SK>
__launch_bounds__(SK == 1 ? 256 : 128) __global__ void fused_down_scatter_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int token0, int out_stride, float* __restrict__ out,
    const std::int32_t* __restrict__ token_ids, const float* __restrict__ weights,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_valid[NT];
    __shared__ float s_part[SK > 1 ? SK : 1][NT];
    __shared__ float s_x[(SK == 1 && IsBlock256<Type>::value) ? NT * 256 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) s_valid[tid] = (token0 + tid < tokens) ? 1 : 0;
    __syncthreads();
    int row = 0;
    int split_id = 0;
    bool row_active = true;
    if constexpr (SK == 1) {
        row = int(blockIdx.x) * 8 + warp;
        row_active = row < rows;
        if (!row_active) row = 0;
    } else {
        row = int(blockIdx.x);
        split_id = warp;
    }
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        xp[t] = s_valid[t] ? x + std::uint64_t(token0 + t) * k : nullptr;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * kBlockBytes;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        const int ngroups = (blocks + 7) >> 3;
        for (int g = split_id; g < ngroups; g += SK) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            float vw[8];
            decode32_sub8<Type>(wrow + std::uint64_t(b) * kBlockBytes, sub, vw);
            if constexpr (Type == kQ8_0) {
                const int kbase = b * 32 + sub * 8;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                    const float s0 = fmaf(vw[0], xa.x, vw[1] * xa.y);
                    const float s1 = fmaf(vw[2], xa.z, vw[3] * xa.w);
                    const float s2 = fmaf(vw[4], xb.x, vw[5] * xb.y);
                    const float s3 = fmaf(vw[6], xb.z, vw[7] * xb.w);
                    acc[t] += (s0 + s1) + (s2 + s3);
                }
            } else {
                const int kbase = b * 32 + sub * 4;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                    const float s0 = fmaf(vw[0], xl.x, vw[4] * xh.x);
                    const float s1 = fmaf(vw[1], xl.y, vw[5] * xh.y);
                    const float s2 = fmaf(vw[2], xl.z, vw[6] * xh.z);
                    const float s3 = fmaf(vw[3], xl.w, vw[7] * xh.w);
                    acc[t] += (s0 + s1) + (s2 + s3);
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const std::uint8_t* wrow =
            row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int b = split_id; b < blocks; b += SK) {
            const int kbase = b * 256;
            if constexpr (SK == 1) {
                __syncthreads();
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) s_x[t * 256 + tid] = xp[t][kbase + tid];
                __syncthreads();
            }
            if (!row_active) continue;
            float vw[8];
            int idx[8];
            decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, vw, idx);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                float xv[8];
                if constexpr (SK == 1)
                    load_x8<Type>(s_x + t * 256, lane, xv);
                else
                    load_x8<Type>(xp[t] + kbase, lane, xv);
                float s0 = fmaf(vw[0], xv[0], vw[1] * xv[1]);
                float s1 = fmaf(vw[2], xv[2], vw[3] * xv[3]);
                float s2 = fmaf(vw[4], xv[4], vw[5] * xv[5]);
                float s3 = fmaf(vw[6], xv[6], vw[7] * xv[7]);
                acc[t] += (s0 + s1) + (s2 + s3);
            }
        }
    } else {
        if constexpr (Type == kF32) {
            const float* wr = reinterpret_cast<const float*>(w + std::uint64_t(row) * k * 4);
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float wv = wr[kk];
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        } else if constexpr (Type == kF16) {
            const std::uint8_t* wr = w + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float wv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        } else {
            const std::uint8_t* wr = w + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float wv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        }
    }

    if constexpr (SK == 1) {
        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sum = warp_sum_32(acc[t]);
                if (lane == 0) {
                    const int token = token_ids ? token_ids[token0 + t] : (token0 + t);
                    out[std::uint64_t(token) * out_stride + row] += weights[token0 + t] * sum;
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sum = warp_sum_32(acc[t]);
            if (lane == 0) s_part[warp][t] = sum;
        }
        __syncthreads();
        if (tid < NT && s_valid[tid]) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SK; ++w) sum += s_part[w][tid];
            const int token = token_ids ? token_ids[token0 + tid] : (token0 + tid);
            out[std::uint64_t(token) * out_stride + row] += weights[token0 + tid] * sum;
        }
    }
}


template <std::uint32_t Type, int NT, int SK, bool GeGLU = false, int RPW = 1>
void launch_fused_gate_up_silu(const std::uint8_t* wg, const std::uint8_t* wu, int rows, int k,
                               const float* x, int tokens, int token0, int out_stride, float* out,
                               const int* x_row_ids, hipStream_t stream, std::uint64_t wbytes,
                               std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 8 * RPW - 1) / (8 * RPW))
                                  : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        GeGLU ? "fused_gate_up_geglu_kernel" : "fused_gate_up_silu_kernel", grid, 1, 1, block,
        1, 1, 0, 2 * wbytes + std::uint64_t(tokens) * k * 4ull, out_bytes);
    fused_gate_up_silu_kernel<Type, NT, SK, GeGLU, RPW><<<grid, block, 0, stream>>>(
        wg, wu, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


template <std::uint32_t Type, bool GeGLU = false>
void launch_fused_gate_up_silu_type(const void* wg, const void* wu, int rows, int k,
                                    const float* x, int tokens, int out_stride, float* out,
                                    const int* x_row_ids, hipStream_t stream) {
    const auto* g = static_cast<const std::uint8_t*>(wg);
    const auto* u = static_cast<const std::uint8_t*>(wu);
    std::uint64_t row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        row_bytes = std::uint64_t(k / 256) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        row_bytes = std::uint64_t(k / 32) * BlockBytes<Type>::value;
    else
        row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes;
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    int t0 = 0;
    while (t0 < tokens) {
        const int rem = tokens - t0;
        int nt = 1;
        if (rem >= 8) nt = 8;
        else if (rem >= 4) nt = 4;
        else if (rem >= 2) nt = 2;
        const bool split = rows < 1024;
        if (split) {
            switch (nt) {
            case 8: launch_fused_gate_up_silu<Type, 8, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 4: launch_fused_gate_up_silu<Type, 4, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 2: launch_fused_gate_up_silu<Type, 2, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            default: launch_fused_gate_up_silu<Type, 1, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            }
        } else {
            switch (nt) {
            case 8: launch_fused_gate_up_silu<Type, 8, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 4: launch_fused_gate_up_silu<Type, 4, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 2: launch_fused_gate_up_silu<Type, 2, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            default: launch_fused_gate_up_silu<Type, 1, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            }
        }
        t0 += nt;
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <std::uint32_t Type, int NT, int SK>
void launch_fused_down_scatter(const std::uint8_t* w, int rows, int k, const float* x, int tokens,
                               int token0, int out_stride, float* out,
                               const std::int32_t* token_ids, const float* weights,
                               hipStream_t stream, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 7) / 8)
                                  : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "fused_down_scatter_kernel", grid, 1, 1, block, 1, 1, 0,
        wbytes + std::uint64_t(tokens) * k * 4ull, out_bytes);
    fused_down_scatter_kernel<Type, NT, SK><<<grid, block, 0, stream>>>(
        w, rows, k, x, tokens, token0, out_stride, out, token_ids, weights, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


template <std::uint32_t Type>
void launch_fused_down_scatter_type(const void* w_dev, int rows, int k, const float* x,
                                    int tokens, int out_stride, float* out,
                                    const std::int32_t* token_ids, const float* weights,
                                    hipStream_t stream) {
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    std::uint64_t row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        row_bytes = std::uint64_t(k / 256) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        row_bytes = std::uint64_t(k / 32) * BlockBytes<Type>::value;
    else
        row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes;
    // fused_down_scatter writes FP32 output.
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    int t0 = 0;
    while (t0 < tokens) {
        const int rem = tokens - t0;
        int nt = 1;
        if (rem >= 8) nt = 8;
        else if (rem >= 4) nt = 4;
        else if (rem >= 2) nt = 2;
        const bool split = rows < 1024;
        if (split) {
            switch (nt) {
            case 8: launch_fused_down_scatter<Type, 8, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 4: launch_fused_down_scatter<Type, 4, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 2: launch_fused_down_scatter<Type, 2, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            default: launch_fused_down_scatter<Type, 1, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            }
        } else {
            switch (nt) {
            case 8: launch_fused_down_scatter<Type, 8, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 4: launch_fused_down_scatter<Type, 4, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 2: launch_fused_down_scatter<Type, 2, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            default: launch_fused_down_scatter<Type, 1, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            }
        }
        t0 += nt;
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// ---------------------------------------------------------------------------
// MoE routing and scatter/gather
// ---------------------------------------------------------------------------
template <int kMaxLocal>
__launch_bounds__(256) __global__ void route_topk_kernel(const float* __restrict__ logits,
                                                         int tokens, int n_experts, int top_k,
                                                         bool normalize,
                                                         std::int32_t* __restrict__ out_ids,
                                                         float* __restrict__ out_weights,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int token = int(blockIdx.x) * 8 + warp;
    if (token >= tokens) return;
    const float* row = logits + std::uint64_t(token) * n_experts;
    // Keep every per-lane slot in a register with compile-time indices and track the used
    // slots in a bitmask. The previous dynamic local arrays spilled to scratch memory and made
    // this one-block routing kernel take ~25-30 us per token; static-unrolled registers are a
    // few microseconds while preserving the exact softmax/top-k arithmetic.
    float vals[kMaxLocal];
    unsigned valid_mask = 0;
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        const int e = lane + 32 * j;
        if (e < n_experts) {
            const float v = row[e];
            vals[j] = v;
            valid_mask |= (1u << j);
            local_max = fmaxf(local_max, v);
        } else {
            vals[j] = -INFINITY;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        if (valid_mask & (1u << j)) {
            vals[j] = expf(vals[j] - local_max);
            local_sum += vals[j];
        }
    }
    float sum = local_sum;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 32);
    const float norm = 1.0f / sum;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        if (valid_mask & (1u << j)) vals[j] *= norm;
    }

    float selected_sum = 0.0f;
    unsigned used_mask = 0;
    for (int k = 0; k < top_k; ++k) {
        float best = -INFINITY;
        int best_local = -1;
#pragma unroll
        for (int j = 0; j < kMaxLocal; ++j) {
            if ((valid_mask & (1u << j)) && !(used_mask & (1u << j)) && vals[j] > best) {
                best = vals[j];
                best_local = j;
            }
        }
        float wbest = best;
        int wexpert = (best_local >= 0) ? (lane + 32 * best_local) : 0x7fffffff;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float pv = __shfl_xor(wbest, off, 32);
            const int pi = __shfl_xor(wexpert, off, 32);
            if (pv > wbest || (pv == wbest && pi < wexpert)) {
                wbest = pv;
                wexpert = pi;
            }
        }
        if (lane == 0) {
            out_ids[std::uint64_t(token) * top_k + k] = wexpert;
            out_weights[std::uint64_t(token) * top_k + k] = wbest;
            selected_sum += wbest;
        }
        if (wexpert >= 0 && (wexpert & 31) == lane)
            used_mask |= (1u << (wexpert >> 5));
    }
    if (normalize && lane == 0 && selected_sum != 0.0f) {
        const float inv = 1.0f / selected_sum;
        float* w = out_weights + std::uint64_t(token) * top_k;
        for (int k = 0; k < top_k; ++k) w[k] *= inv;
    }
}


// Laguna sigmoid router with auxiliary-loss-free selection bias. Selection ranks
// sigmoid(logit) + bias; emitted weights are the unbiased sigmoid scores of the selected
// experts, optionally renormalized to sum 1 and scaled by routed_scaling_factor.
__launch_bounds__(256) __global__ void route_sigmoid_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int tokens,
    int n_experts, int top_k, bool normalize, float scale,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxLocal = 16;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int token = int(blockIdx.x) * 8 + warp;
    if (token >= tokens) return;
    const float* row = logits + std::uint64_t(token) * n_experts;
    float score[kMaxLocal];
    float sel[kMaxLocal];
    unsigned valid_mask = 0;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        const int e = lane + 32 * j;
        if (e < n_experts) {
            const float s = sigmoid_f32(row[e]);
            score[j] = s;
            sel[j] = s + bias[e];
            valid_mask |= (1u << j);
        } else {
            score[j] = 0.0f;
            sel[j] = -INFINITY;
        }
    }
    float selected_sum = 0.0f;
    unsigned used_mask = 0;
    for (int k = 0; k < top_k; ++k) {
        float best = -INFINITY;
        int best_local = -1;
#pragma unroll
        for (int j = 0; j < kMaxLocal; ++j) {
            if ((valid_mask & (1u << j)) && !(used_mask & (1u << j)) && sel[j] > best) {
                best = sel[j];
                best_local = j;
            }
        }
        float wbest = best;
        float wscore = best_local >= 0 ? score[best_local] : 0.0f;
        int wexpert = best_local >= 0 ? (lane + 32 * best_local) : 0x7fffffff;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float pv = __shfl_xor(wbest, off, 32);
            const float ps = __shfl_xor(wscore, off, 32);
            const int pi = __shfl_xor(wexpert, off, 32);
            if (pv > wbest || (pv == wbest && pi < wexpert)) {
                wbest = pv;
                wscore = ps;
                wexpert = pi;
            }
        }
        if (lane == 0) {
            out_ids[std::uint64_t(token) * top_k + k] = wexpert;
            out_weights[std::uint64_t(token) * top_k + k] = wscore;
            selected_sum += wscore;
        }
        if (wexpert >= 0 && wexpert < n_experts && (wexpert & 31) == lane)
            used_mask |= (1u << (wexpert >> 5));
    }
    if (lane == 0) {
        float* w = out_weights + std::uint64_t(token) * top_k;
        if (normalize && selected_sum != 0.0f) {
            const float denom = fmaxf(selected_sum, 6.103515625e-5f);
            const float factor = scale / denom;
            for (int k = 0; k < top_k; ++k) w[k] *= factor;
        } else if (scale != 1.0f) {
            for (int k = 0; k < top_k; ++k) w[k] *= scale;
        }
    }
}


__launch_bounds__(256) __global__ void route_normalize_kernel(float* weights, int tokens,
                                                              int top_k,
                                                              TraceSlot* __restrict__ trace_slot,
                                                              unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int token = int(blockIdx.x) * 256 + threadIdx.x;
    if (token >= tokens) return;
    float* w = weights + std::uint64_t(token) * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += w[k];
    if (sum != 0.0f) {
        const float inv = 1.0f / sum;
        for (int k = 0; k < top_k; ++k) w[k] *= inv;
    }
}


__launch_bounds__(256) __global__ void moe_scatter_add_kernel(float* __restrict__ dst,
                                                              const float* __restrict__ src,
                                                              const std::int32_t* __restrict__ ids,
                                                              const float* __restrict__ weights,
                                                              int count, int width,
                                                              TraceSlot* __restrict__ trace_slot,
                                                              unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(count) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int row = int(i / width);
        const int col = int(i % width);
        const int token = ids[row];
        dst[std::uint64_t(token) * width + col] += weights[row] * src[i];
    }
}


bool fused_moe_supported(std::uint32_t type) {
    switch (type) {
    case kF32: case kF16: case kBF16:
    case kQ4_0: case kQ4_1: case kQ5_0: case kQ5_1: case kQ8_0: case kIQ4_NL: case kMXFP4:
    case kQ2_K: case kQ3_K: case kQ4_K: case kQ4_K_NATIVE: case kQ5_K: case kQ6_K:
    case kIQ2_XXS: case kIQ2_XS: case kIQ3_XXS: case kIQ1_S:
    case kIQ3_S: case kIQ2_S: case kIQ4_XS: case kIQ1_M:
    case kTQ1_0: case kTQ2_0:
        return true;
    default:
        return false;
    }
}


bool grouped_moe_supported(std::uint32_t type) {
    return fused_moe_supported(type) || type == kQ2_0 || type == kNVFP4;
}


bool fused_moe_gate_up_silu_f32(std::uint32_t type, const void* gate_w, const void* up_w,
                                int rows, int k, const float* x, int tokens, int out_stride,
                                float* out, const int* x_row_ids, hipStream_t stream) {
    if (rows <= 0 || tokens <= 0 || tokens > 8) return false;
    switch (type) {
    case kF32: launch_fused_gate_up_silu_type<kF32>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kF16: launch_fused_gate_up_silu_type<kF16>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kBF16: launch_fused_gate_up_silu_type<kBF16>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_0: launch_fused_gate_up_silu_type<kQ4_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_1: launch_fused_gate_up_silu_type<kQ4_1>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_1: launch_fused_gate_up_silu_type<kQ5_1>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_0: launch_fused_gate_up_silu_type<kQ5_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ8_0: launch_fused_gate_up_silu_type<kQ8_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_NL: launch_fused_gate_up_silu_type<kIQ4_NL>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kMXFP4: launch_fused_gate_up_silu_type<kMXFP4>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ2_K: launch_fused_gate_up_silu_type<kQ2_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ3_K: launch_fused_gate_up_silu_type<kQ3_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K: launch_fused_gate_up_silu_type<kQ4_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K_NATIVE: launch_fused_gate_up_silu_type<kQ4_K_NATIVE>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_K: launch_fused_gate_up_silu_type<kQ5_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ6_K: launch_fused_gate_up_silu_type<kQ6_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XXS: launch_fused_gate_up_silu_type<kIQ2_XXS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XS: launch_fused_gate_up_silu_type<kIQ2_XS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_XXS: launch_fused_gate_up_silu_type<kIQ3_XXS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_S: launch_fused_gate_up_silu_type<kIQ1_S>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_S: launch_fused_gate_up_silu_type<kIQ3_S>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_S: launch_fused_gate_up_silu_type<kIQ2_S>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_XS: launch_fused_gate_up_silu_type<kIQ4_XS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_M: launch_fused_gate_up_silu_type<kIQ1_M>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ1_0: launch_fused_gate_up_silu_type<kTQ1_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ2_0: launch_fused_gate_up_silu_type<kTQ2_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    default: return false;
    }
}


bool fused_moe_gate_up_geglu_f32(std::uint32_t type, const void* gate_w, const void* up_w,
                                 int rows, int k, const float* x, int tokens, int out_stride,
                                 float* out, const int* x_row_ids, hipStream_t stream) {
    if (rows <= 0 || tokens <= 0 || tokens > 8) return false;
    switch (type) {
    case kF32: launch_fused_gate_up_silu_type<kF32, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kF16: launch_fused_gate_up_silu_type<kF16, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kBF16: launch_fused_gate_up_silu_type<kBF16, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_0: launch_fused_gate_up_silu_type<kQ4_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_1: launch_fused_gate_up_silu_type<kQ4_1, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_1: launch_fused_gate_up_silu_type<kQ5_1, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_0: launch_fused_gate_up_silu_type<kQ5_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ8_0: launch_fused_gate_up_silu_type<kQ8_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_NL: launch_fused_gate_up_silu_type<kIQ4_NL, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kMXFP4: launch_fused_gate_up_silu_type<kMXFP4, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ2_K: launch_fused_gate_up_silu_type<kQ2_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ3_K: launch_fused_gate_up_silu_type<kQ3_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K: launch_fused_gate_up_silu_type<kQ4_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K_NATIVE: launch_fused_gate_up_silu_type<kQ4_K_NATIVE, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_K: launch_fused_gate_up_silu_type<kQ5_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ6_K: launch_fused_gate_up_silu_type<kQ6_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XXS: launch_fused_gate_up_silu_type<kIQ2_XXS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XS: launch_fused_gate_up_silu_type<kIQ2_XS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_XXS: launch_fused_gate_up_silu_type<kIQ3_XXS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_S: launch_fused_gate_up_silu_type<kIQ1_S, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_S: launch_fused_gate_up_silu_type<kIQ3_S, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_S: launch_fused_gate_up_silu_type<kIQ2_S, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_XS: launch_fused_gate_up_silu_type<kIQ4_XS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_M: launch_fused_gate_up_silu_type<kIQ1_M, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ1_0: launch_fused_gate_up_silu_type<kTQ1_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ2_0: launch_fused_gate_up_silu_type<kTQ2_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    default: return false;
    }
}


bool fused_moe_down_scatter_f32(std::uint32_t type, const void* w, int rows, int k,
                                const float* x, int tokens, int out_stride, float* out,
                                const std::int32_t* token_ids, const float* weights,
                                hipStream_t stream) {
    if (rows <= 0 || tokens <= 0 || tokens > 8) return false;
    switch (type) {
    case kF32: launch_fused_down_scatter_type<kF32>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kF16: launch_fused_down_scatter_type<kF16>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kBF16: launch_fused_down_scatter_type<kBF16>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_0: launch_fused_down_scatter_type<kQ4_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_1: launch_fused_down_scatter_type<kQ4_1>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ5_1: launch_fused_down_scatter_type<kQ5_1>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ5_0: launch_fused_down_scatter_type<kQ5_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ8_0: launch_fused_down_scatter_type<kQ8_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ4_NL: launch_fused_down_scatter_type<kIQ4_NL>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kMXFP4: launch_fused_down_scatter_type<kMXFP4>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ2_K: launch_fused_down_scatter_type<kQ2_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ3_K: launch_fused_down_scatter_type<kQ3_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_K: launch_fused_down_scatter_type<kQ4_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_K_NATIVE: launch_fused_down_scatter_type<kQ4_K_NATIVE>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ5_K: launch_fused_down_scatter_type<kQ5_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ6_K: launch_fused_down_scatter_type<kQ6_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ2_XXS: launch_fused_down_scatter_type<kIQ2_XXS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ2_XS: launch_fused_down_scatter_type<kIQ2_XS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ3_XXS: launch_fused_down_scatter_type<kIQ3_XXS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ1_S: launch_fused_down_scatter_type<kIQ1_S>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ3_S: launch_fused_down_scatter_type<kIQ3_S>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ2_S: launch_fused_down_scatter_type<kIQ2_S>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ4_XS: launch_fused_down_scatter_type<kIQ4_XS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ1_M: launch_fused_down_scatter_type<kIQ1_M>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kTQ1_0: launch_fused_down_scatter_type<kTQ1_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kTQ2_0: launch_fused_down_scatter_type<kTQ2_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    default: return false;
    }
}


template <std::uint32_t Type, int NT, bool X2 = false, bool GeGLU = false, int RPW = 2>
__launch_bounds__(256) __global__ void grouped_gate_up_silu_i8_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    const std::int32_t* __restrict__ sumq, const std::int8_t* __restrict__ xq2,
    const float* __restrict__ sx2, const std::int32_t* __restrict__ sumq2, int x_tokens,
    const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // RPW output rows (gate+up each) per warp: one x load feeds 2*RPW weight rows.
    const int row0 = (int(blockIdx.x) * 8 + warp) * RPW;
    bool row_ok[RPW];
    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    constexpr int kBlockElems = IsBlock32<Type>::value ? 32 : 256;
    const std::uint64_t row_bytes =
        std::uint64_t(k / kBlockElems) * BlockBytes<Type>::value;
    const std::uint8_t* wrows[2 * RPW];
#pragma unroll
    for (int rp = 0; rp < RPW; ++rp) {
        row_ok[rp] = row0 + rp < rows;
        const int rr = row_ok[rp] ? row0 + rp : rows - 1;
        wrows[2 * rp] = wg + std::uint64_t(rr) * row_bytes;
        wrows[2 * rp + 1] = wu + std::uint64_t(rr) * row_bytes;
    }
    // IQ2_XXS grid/sign tables are read with per-lane indices. Mirror the small read-only
    // tables into shared memory once per workgroup instead of issuing divergent constant-cache
    // reads in every row/token superblock (UnhobbleX-style per-worker shadow of read-only state).
    constexpr int kGridN =
        Type == kIQ2_S ? 1024
        : (Type == kIQ2_XS ? 512
                           : ((Type == kIQ2_XXS || Type == kIQ3_XXS || Type == kIQ3_S) ? 256 : 1));
    constexpr int kSignN =
        (Type == kIQ2_XS || Type == kIQ2_XXS || Type == kIQ3_XXS) ? 128 : 1;
    __shared__ std::uint64_t s_iq2_grid[kGridN];
    __shared__ std::uint8_t s_iq2_signs[kSignN];
    __shared__ std::uint64_t s_iq2_masks[Type == kIQ2_XS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_iq2_grid[i] = kIq2xsGrid[i];
        if (tid < 128) {
            const std::uint32_t signs = kSignsIq2xs[tid];
            const std::uint32_t mlo =
                (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const std::uint32_t mhi =
                ((((signs >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            s_iq2_masks[tid] = std::uint64_t(mlo) | (std::uint64_t(mhi) << 32);
        }
    } else if constexpr (Type == kIQ3_XXS) {
        if (tid < 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[tid] = kIq3xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ3_S) {
        for (int i = tid; i < 512; i += 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[i] = kIq3sGrid[i];
    } else if constexpr (Type == kIQ2_S) {
        for (int i = tid; i < 1024; i += 256) s_iq2_grid[i] = kIq2sGrid[i];
    }
    if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                  Type == kIQ3_S || Type == kIQ2_S || Type == kIQ4_NL || Type == kIQ4_XS)
        __syncthreads();
    const int sb_per_row = k >> 5;
    for (int t0 = 0; t0 < count; t0 += NT) {
        const std::int8_t* xqt[NT];
        const float* sxt[NT];
        const std::int32_t* sqt[NT];
        const std::int8_t* xqt2[NT];
        const float* sxt2[NT];
        const std::int32_t* sqt2[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                int tok = x_row_ids ? x_row_ids[route] : 0;
                if (tok < 0 || tok >= x_tokens) tok = 0;
                xqt[t] = xq + std::uint64_t(tok) * k;
                sxt[t] = sx + std::uint64_t(tok) * sb_per_row;
                sqt[t] = sumq + std::uint64_t(tok) * sb_per_row;
                xqt2[t] = X2 ? (xq2 + std::uint64_t(tok) * k) : nullptr;
                sxt2[t] = X2 ? (sx2 + std::uint64_t(tok) * sb_per_row) : nullptr;
                sqt2[t] = X2 ? (sumq2 + std::uint64_t(tok) * sb_per_row) : nullptr;
            } else {
                out_route[t] = 0;
                xqt[t] = nullptr;
                sxt[t] = nullptr;
                sqt[t] = nullptr;
                xqt2[t] = nullptr;
                sxt2[t] = nullptr;
                sqt2[t] = nullptr;
            }
        }
        float acc[2 * RPW][NT];
        dot4_rows_partial<Type, NT, 2 * RPW, X2>(wrows, k, lane, xqt, sxt, sqt, xqt2,
                                                 sxt2, sqt2, acc, s_iq2_grid, s_iq2_signs,
                                                 s_iq2_masks);
#pragma unroll
        for (int rp = 0; rp < RPW; ++rp) {
            if (!row_ok[rp]) continue;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xqt[t] == nullptr) continue;
                const float sg = warp_sum_32(acc[2 * rp][t]);
                const float su = warp_sum_32(acc[2 * rp + 1][t]);
                if (lane == 0) {
                    float actv;
                    if constexpr (GeGLU) {
                        const float g3 = sg * sg * sg;
                        const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                        actv = 0.5f * sg * (1.0f + tanhf(inner));
                    } else {
                        actv = silu_f32(sg);
                    }
                    out[std::uint64_t(out_route[t]) * out_stride + row0 + rp] = actv * su;
                }
            }
        }
    }
}


template <std::uint32_t Type, int NT, bool X2 = false>
__launch_bounds__(256) __global__ void grouped_down_i8_kernel(
    const std::uint8_t* const* __restrict__ w_ptrs, const int* __restrict__ counts,
    const int* __restrict__ slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    const std::int32_t* __restrict__ sumq, const std::int8_t* __restrict__ xq2,
    const float* __restrict__ sx2, const std::int32_t* __restrict__ sumq2,
    float* __restrict__ out, int out_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int NROW = 4;
    const int row0 = (int(blockIdx.x) * 8 + warp) * NROW;
    const std::uint8_t* w = w_ptrs[expert];
    constexpr int kBlockElems = IsBlock32<Type>::value ? 32 : 256;
    const std::uint64_t row_bytes =
        std::uint64_t(k / kBlockElems) * BlockBytes<Type>::value;
    bool row_ok[NROW];
    const std::uint8_t* wrows[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        row_ok[r] = row0 + r < rows;
        const int rr = row_ok[r] ? row0 + r : rows - 1;
        wrows[r] = w + std::uint64_t(rr) * row_bytes;
    }
    constexpr int kGridN =
        Type == kIQ2_S ? 1024
        : (Type == kIQ2_XS ? 512
                           : ((Type == kIQ2_XXS || Type == kIQ3_XXS || Type == kIQ3_S) ? 256 : 1));
    constexpr int kSignN =
        (Type == kIQ2_XS || Type == kIQ2_XXS || Type == kIQ3_XXS) ? 128 : 1;
    __shared__ std::uint64_t s_iq2_grid[kGridN];
    __shared__ std::uint8_t s_iq2_signs[kSignN];
    __shared__ std::uint64_t s_iq2_masks[Type == kIQ2_XS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_iq2_grid[i] = kIq2xsGrid[i];
        if (tid < 128) {
            const std::uint32_t signs = kSignsIq2xs[tid];
            const std::uint32_t mlo =
                (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const std::uint32_t mhi =
                ((((signs >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            s_iq2_masks[tid] = std::uint64_t(mlo) | (std::uint64_t(mhi) << 32);
        }
    } else if constexpr (Type == kIQ3_XXS) {
        if (tid < 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[tid] = kIq3xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ3_S) {
        for (int i = tid; i < 512; i += 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[i] = kIq3sGrid[i];
    } else if constexpr (Type == kIQ2_S) {
        for (int i = tid; i < 1024; i += 256) s_iq2_grid[i] = kIq2sGrid[i];
    }
    if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                  Type == kIQ3_S || Type == kIQ2_S || Type == kIQ4_NL || Type == kIQ4_XS)
        __syncthreads();
    const int sb_per_row = k >> 5;
    for (int t0 = 0; t0 < count; t0 += NT) {
        const std::int8_t* xqt[NT];
        const float* sxt[NT];
        const std::int32_t* sqt[NT];
        const std::int8_t* xqt2[NT];
        const float* sxt2[NT];
        const std::int32_t* sqt2[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                xqt[t] = xq + std::uint64_t(route) * k;
                sxt[t] = sx + std::uint64_t(route) * sb_per_row;
                sqt[t] = sumq + std::uint64_t(route) * sb_per_row;
                xqt2[t] = X2 ? (xq2 + std::uint64_t(route) * k) : nullptr;
                sxt2[t] = X2 ? (sx2 + std::uint64_t(route) * sb_per_row) : nullptr;
                sqt2[t] = X2 ? (sumq2 + std::uint64_t(route) * sb_per_row) : nullptr;
            } else {
                out_route[t] = 0;
                xqt[t] = nullptr;
                sxt[t] = nullptr;
                sqt[t] = nullptr;
                xqt2[t] = nullptr;
                sxt2[t] = nullptr;
                sqt2[t] = nullptr;
            }
        }
        float acc[NROW][NT];
        dot4_rows_partial<Type, NT, NROW, X2>(wrows, k, lane, xqt, sxt, sqt, xqt2, sxt2,
                                              sqt2, acc, s_iq2_grid, s_iq2_signs, s_iq2_masks);
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) continue;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xqt[t] == nullptr) continue;
                const float sum = warp_sum_32(acc[r][t]);
                if (lane == 0)
                    out[std::uint64_t(out_route[t]) * out_stride + row0 + r] = sum;
            }
        }
    }
}


template <std::uint32_t Type, int NT, bool LoopTiles, bool GeGLU = true>
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
__global__ void grouped_gate_up_geglu_i8_tiled_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    const std::int32_t* __restrict__ sumq,
    int x_tokens, const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    static_assert(Type == kIQ2_XS || Type == kIQ3_XXS || Type == kMXFP4 ||
                      Type == kQ4_0 || Type == kQ4_K,
                  "grouped gate/up tiled kernel: IQ2_XS, IQ3_XXS, MXFP4, Q4_0 or Q4_K");
    static_assert(NT == 16 || NT == 32 || NT == 48 || NT == 64,
                  "grouped gate/up tiled kernel: NT 16, 32, 48 or 64");
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int RT = 16;          // row pairs (gate row + matching up row) per block
    constexpr int RPW = NT / 8;     // routes owned by each of the 8 warps (2 or 4)
    constexpr int NJ = RPW / 2;     // route columns computed per thread (1 or 2)
    constexpr int kRowStride = 272; // 256 int8 codes + 16 B pad (bank-conflict-free rows)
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
    const int pair = lane & 15; // row pair in tile
    const int half = lane >> 4; // route offset within a pair of routes
    const int warp_route0 = warp * RPW;
    __shared__ __align__(16) std::int8_t sw[2 * RT * kRowStride];
    __shared__ __align__(16) float sws[2 * RT * kScaleStride];
    __shared__ __align__(16) float swm[Type == kQ4_K ? 2 * RT * kScaleStride : 1];
    __shared__ __align__(16) std::int8_t sxq[NT * kRowStride];
    __shared__ __align__(16) float sxs[NT * 9];
    __shared__ __align__(16) std::int32_t ssum[Type == kQ4_K ? NT * 9 : 1];
    __shared__ __align__(16) std::uint64_t s_grid[Type == kIQ2_XS ? 512 : 1];
    __shared__ __align__(16) std::uint32_t s_grid3[Type == kIQ3_XXS ? 256 : 1];
    __shared__ __align__(16) std::uint8_t s_signs[Type == kIQ3_XXS ? 128 : 1];
    __shared__ int s_xtok[NT];
    if constexpr (Type == kIQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_grid[i] = kIq2xsGrid[i];
    } else if constexpr (Type == kIQ3_XXS) {
        for (int i = tid; i < 256; i += 256) s_grid3[i] = kIq3xxsGrid[i];
        if (tid < 128) s_signs[tid] = kSignsIq2xs[tid];
    }
    __syncthreads();

    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    const int nblocks = k >> 8;
    const std::uint64_t row_bytes =
        std::uint64_t(nblocks) *
        (Type == kIQ3_XXS ? 98ull
                          : (Type == kMXFP4 ? 136ull
                                            : ((Type == kQ4_0 || Type == kQ4_K) ? 144ull : 74ull)));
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
        uint4 xv[kChunkIters];
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                const int local = route_tile + sr;
                if (local < count) {
                    xv[it] = *reinterpret_cast<const uint4*>(
                        xq + std::uint64_t(s_xtok[sr]) * k + kb * 256 + chunk * 16);
                } else {
                    xv[it] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                *reinterpret_cast<uint4*>(sxq + sr * kRowStride + chunk * 16) = xv[it];
            }
        }
        constexpr int kScales = NT * 8;
        constexpr int kScaleIters = (kScales + 255) / 256;
        float scv[kScaleIters];
        std::int32_t sqv_stage[kScaleIters];
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            float sc = 0.0f;
            std::int32_t sq = 0;
            if (idx < kScales) {
                const int sr = idx >> 3;
                if (route_tile + sr < count) {
                    const std::size_t off_s =
                        std::uint64_t(s_xtok[sr]) * nblocks * 8 + kb * 8 + (idx & 7);
                    sc = sx[off_s];
                    if constexpr (Type == kQ4_K) sq = sumq[off_s];
                }
            }
            scv[it] = sc;
            sqv_stage[it] = sq;
        }
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kScales) {
                sxs[(idx >> 3) * 9 + (idx & 7)] = scv[it];
                if constexpr (Type == kQ4_K) ssum[(idx >> 3) * 9 + (idx & 7)] = sqv_stage[it];
            }
        }
        if constexpr (Type == kIQ2_XS) {
            std::uint16_t q2v[4];
            float d0v[4];
            std::uint8_t scbv[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row_local = warp * 4 + ri;
                const bool is_up = row_local >= RT;
                const int rpair = is_up ? row_local - RT : row_local;
                int gr = row_base + rpair;
                if (gr >= rows) gr = rows - 1;
                const std::uint8_t* blk =
                    (is_up ? wu : wg) + std::uint64_t(gr) * row_bytes +
                    std::uint64_t(kb) * 74ull;
                q2v[ri] = detail::load_bytes<std::uint16_t>(blk + 2 + 2 * lane);
                d0v[ri] = detail::half_at(blk);
                scbv[ri] = (lane < 16) ? blk[66 + (lane >> 1)] : std::uint8_t(0);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const std::uint16_t q2 = q2v[ri];
                const std::uint32_t idx = q2 >> 9;
                const std::uint32_t signs =
                    idx | (static_cast<std::uint32_t>(__builtin_parity(idx)) << 7);
                const std::uint64_t grid = s_grid[q2 & 511u];
                const std::uint32_t lo =
                    iq2xs_signed_bytes(static_cast<std::uint32_t>(grid), signs & 0xFu);
                const std::uint32_t hi =
                    iq2xs_signed_bytes(static_cast<std::uint32_t>(grid >> 32),
                                       (signs >> 4) & 0xFu);
                const int row_local = warp * 4 + ri;
                std::int8_t* dst = sw + row_local * kRowStride + lane * 8;
                *reinterpret_cast<std::uint32_t*>(dst) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + 4) = hi;
                if (lane < 16) {
                    const std::uint32_t nib = (scbv[ri] >> (4 * (lane & 1))) & 0xFu;
                    sws[row_local * kScaleStride + lane] =
                        d0v[ri] * (0.5f + float(nib)) * 0.25f;
                }
            }
        } else if constexpr (Type == kIQ3_XXS) {
            const int slice = lane >> 2;
            const int group = lane & 3;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row_local = warp * 4 + ri;
                const bool is_up = row_local >= RT;
                const int rpair = is_up ? row_local - RT : row_local;
                int gr = row_base + rpair;
                if (gr >= rows) gr = rows - 1;
                const std::uint8_t* blk =
                    (is_up ? wu : wg) + std::uint64_t(gr) * row_bytes +
                    std::uint64_t(kb) * 98ull;
                const float d0 = detail::half_at(blk);
                const std::uint32_t aux =
                    detail::load_bytes<std::uint32_t>(blk + 66 + 4 * slice);
                const std::uint32_t grid0 = s_grid3[blk[2 + 8 * slice + 2 * group]];
                const std::uint32_t grid1 = s_grid3[blk[3 + 8 * slice + 2 * group]];
                const std::uint32_t signs = s_signs[(aux >> (7 * group)) & 127u];
                auto decode4 = [](std::uint32_t grid, std::uint32_t nib) {
                    const std::uint32_t mask =
                        ((nib * 0x00204081u) & 0x01010101u) * 0xFFu;
                    return (grid ^ mask) + (mask & 0x01010101u);
                };
                const std::uint32_t lo = decode4(grid0, signs & 0xFu);
                const std::uint32_t hi = decode4(grid1, (signs >> 4) & 0xFu);
                std::int8_t* dst = sw + row_local * kRowStride + lane * 8;
                *reinterpret_cast<std::uint32_t*>(dst) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + 4) = hi;
                if (group == 0) {
                    sws[row_local * kScaleStride + 2 * slice] =
                        d0 * (0.5f + float(aux >> 28)) * 0.5f;
                }
            }
        } else if constexpr (Type == kQ4_K) {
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
        } else if constexpr (Type == kQ4_0) {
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
        } else {
            // MXFP4: 32 weight rows x 8 blocks of 32 values = 256 blocks; one thread
            // decodes one block into the staged int8 tile. Low nibbles of bytes 0..15
            // are positions 0..15, high nibbles are positions 16..31.
            const int row_local = tid >> 3;
            const int blk32 = tid & 7;
            const bool is_up = row_local >= RT;
            const int rpair = is_up ? row_local - RT : row_local;
            int gr = row_base + rpair;
            if (gr >= rows) gr = rows - 1;
            const std::uint8_t* blk =
                (is_up ? wu : wg) + std::uint64_t(gr) * row_bytes +
                std::uint64_t(kb) * 136ull + std::uint64_t(blk32) * 17ull;
            const std::uint32_t q0 = detail::load_bytes<std::uint32_t>(blk + 1);
            const std::uint32_t q1 = detail::load_bytes<std::uint32_t>(blk + 5);
            const std::uint32_t q2 = detail::load_bytes<std::uint32_t>(blk + 9);
            const std::uint32_t q3 = detail::load_bytes<std::uint32_t>(blk + 13);
            const uint4 lo4 =
                make_uint4(mxfp4_code2_lookup4(q0 & 0x0F0F0F0Fu),
                            mxfp4_code2_lookup4(q1 & 0x0F0F0F0Fu),
                            mxfp4_code2_lookup4(q2 & 0x0F0F0F0Fu),
                            mxfp4_code2_lookup4(q3 & 0x0F0F0F0Fu));
            const uint4 hi4 =
                make_uint4(mxfp4_code2_lookup4((q0 >> 4) & 0x0F0F0F0Fu),
                            mxfp4_code2_lookup4((q1 >> 4) & 0x0F0F0F0Fu),
                            mxfp4_code2_lookup4((q2 >> 4) & 0x0F0F0F0Fu),
                            mxfp4_code2_lookup4((q3 >> 4) & 0x0F0F0F0Fu));
            std::int8_t* dst = sw + row_local * kRowStride + blk32 * 32;
            *reinterpret_cast<uint4*>(dst) = lo4;
            *reinterpret_cast<uint4*>(dst + 16) = hi4;
            sws[row_local * kScaleStride + blk32] = mxfp4_e8m0(blk[0]) * 0.5f;
        }
        __syncthreads();
        if (warp_route0 < rem_routes) {
            if constexpr (Type == kIQ2_XS) {
                for (int s = 0; s < 8; ++s) {
                    float tg[NJ];
                    float tu[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        tg[j] = 0.0f;
                        tu[j] = 0.0f;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int off = s * 32 + h * 16;
                        const int sidx = 2 * s + h;
                        const uint4 wgv =
                            *reinterpret_cast<const uint4*>(sw + pair * kRowStride + off);
                        const uint4 wuv = *reinterpret_cast<const uint4*>(
                            sw + (RT + pair) * kRowStride + off);
                        const float wsg = sws[pair * kScaleStride + sidx];
                        const float wsu = sws[(RT + pair) * kScaleStride + sidx];
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const uint4 xv =
                                *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off);
                            int dg = 0;
                            int du = 0;
                            dg = i8_sdot4(wgv.x, xv.x, dg);
                            dg = i8_sdot4(wgv.y, xv.y, dg);
                            dg = i8_sdot4(wgv.z, xv.z, dg);
                            dg = i8_sdot4(wgv.w, xv.w, dg);
                            du = i8_sdot4(wuv.x, xv.x, du);
                            du = i8_sdot4(wuv.y, xv.y, du);
                            du = i8_sdot4(wuv.z, xv.z, du);
                            du = i8_sdot4(wuv.w, xv.w, du);
                            tg[j] = fmaf(wsg, float(dg), tg[j]);
                            tu[j] = fmaf(wsu, float(du), tu[j]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int rloc = warp_route0 + 2 * j + half;
                        const float xs = sxs[rloc * 9 + s];
                        ag[j] = fmaf(xs, tg[j], ag[j]);
                        au[j] = fmaf(xs, tu[j], au[j]);
                    }
                }
            } else {
                constexpr int kScaleStep =
                    (Type == kMXFP4 || Type == kQ4_0 || Type == kQ4_K) ? 1 : 2;
                for (int s = 0; s < 8; ++s) {
                    int ig[NJ];
                    int iu[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        ig[j] = 0;
                        iu[j] = 0;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int off = s * 32 + h * 16;
                        const uint4 wgv =
                            *reinterpret_cast<const uint4*>(sw + pair * kRowStride + off);
                        const uint4 wuv = *reinterpret_cast<const uint4*>(
                            sw + (RT + pair) * kRowStride + off);
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const uint4 xv =
                                *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off);
                            int dg = 0;
                            int du = 0;
                            dg = i8_sdot4(wgv.x, xv.x, dg);
                            dg = i8_sdot4(wgv.y, xv.y, dg);
                            dg = i8_sdot4(wgv.z, xv.z, dg);
                            dg = i8_sdot4(wgv.w, xv.w, dg);
                            du = i8_sdot4(wuv.x, xv.x, du);
                            du = i8_sdot4(wuv.y, xv.y, du);
                            du = i8_sdot4(wuv.z, xv.z, du);
                            du = i8_sdot4(wuv.w, xv.w, du);
                            ig[j] += dg;
                            iu[j] += du;
                        }
                    }
                    const float wsg = sws[pair * kScaleStride + kScaleStep * s];
                    const float wsu = sws[(RT + pair) * kScaleStride + kScaleStep * s];
                    if constexpr (Type == kQ4_K) {
                        const float wmg = swm[pair * kScaleStride + s];
                        const float wmu = swm[(RT + pair) * kScaleStride + s];
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const float xs = sxs[rloc * 9 + s];
                            const float sqf = float(ssum[rloc * 9 + s]);
                            ag[j] = fmaf(xs, fmaf(wsg, float(ig[j]), -(wmg * sqf)), ag[j]);
                            au[j] = fmaf(xs, fmaf(wsu, float(iu[j]), -(wmu * sqf)), au[j]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const float xs = sxs[rloc * 9 + s];
                            ag[j] = fmaf(wsg * xs, float(ig[j]), ag[j]);
                            au[j] = fmaf(wsu * xs, float(iu[j]), au[j]);
                        }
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
__global__ void grouped_down_i8_tiled_kernel(
    const std::uint8_t* const* __restrict__ w_ptrs, const int* __restrict__ counts,
    const int* __restrict__ slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    const std::int32_t* __restrict__ sumq,
    int max_count, float* __restrict__ out, int out_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    static_assert(Type == kIQ4_NL || Type == kMXFP4 || Type == kQ6_K ||
                      Type == kQ4_0 || Type == kQ4_K,
                  "grouped down tiled kernel: IQ4_NL, MXFP4, Q6_K, Q4_0 or Q4_K only");
    static_assert(NT == 16 || NT == 32 || NT == 48 || NT == 64,
                  "grouped down tiled kernel: NT 16, 32, 48 or 64");
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int RT = 64;
    constexpr int RPW = NT / 8;
    constexpr int NJ = RPW / 2;
    constexpr int kRowStride = 272;
    // Q6_K has 16 scales per 256-value block (one per 16 values); block-32 types use one
    // scale per 32 values (stride 9 for bank spacing).
    constexpr int kScaleStride = (Type == kQ6_K) ? 16 : 9;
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
    __shared__ __align__(16) std::int8_t sxq[NT * kRowStride];
    __shared__ __align__(16) float sxs[NT * 9];
    __shared__ __align__(16) std::int32_t ssum[Type == kQ4_K ? NT * 9 : 1];


    const std::uint8_t* w = w_ptrs[expert];
    const int sb_per_row = k >> 5;
    const std::uint64_t row_bytes =
        Type == kQ6_K ? std::uint64_t(k >> 8) * 210ull
        : Type == kQ4_K ? std::uint64_t(k >> 8) * 144ull
                        : std::uint64_t(sb_per_row) * (Type == kMXFP4 ? 17ull : 18ull);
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
        uint4 xv[kChunkIters];
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                const int local = route_tile + sr;
                if (local < count && chunk * 16 < rem_bytes) {
                    xv[it] = *reinterpret_cast<const uint4*>(
                        xq + std::uint64_t(route_base + local) * k + k0 + chunk * 16);
                } else {
                    xv[it] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                *reinterpret_cast<uint4*>(sxq + sr * kRowStride + chunk * 16) = xv[it];
            }
        }
        constexpr int kScales = NT * 8;
        constexpr int kScaleIters = (kScales + 255) / 256;
        float scv[kScaleIters];
        std::int32_t sqv_stage[kScaleIters];
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            float sc = 0.0f;
            std::int32_t sq = 0;
            if (idx < kScales) {
                const int sr = idx >> 3;
                const int ss = idx & 7;
                if (route_tile + sr < count && ss < blocks32) {
                    const std::size_t off_s =
                        std::uint64_t(route_base + route_tile + sr) * sb_per_row +
                        kb * 8 + ss;
                    sc = sx[off_s];
                    if constexpr (Type == kQ4_K) sq = sumq[off_s];
                }
            }
            scv[it] = sc;
            sqv_stage[it] = sq;
        }
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kScales) {
                sxs[(idx >> 3) * 9 + (idx & 7)] = scv[it];
                if constexpr (Type == kQ4_K) ssum[(idx >> 3) * 9 + (idx & 7)] = sqv_stage[it];
            }
        }
        if constexpr (Type == kQ6_K) {
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int row_local = warp * 8 + ri;
                int gr = row_base + row_local;
                if (gr >= rows) gr = rows - 1;
                const std::uint8_t* blk = w + std::uint64_t(gr) * row_bytes +
                                            std::uint64_t(kb) * 210ull;
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int c = lane + pass * 32;
                    const int g = c >> 2;
                    const int kk = c & 3;
                    const int ip = g >> 3;
                    const int h = g & 7;
                    const int ql_off =
                        64 * ip + ((h & 2) ? 32 : 0) + (h & 1) * 16 + 4 * kk;
                    const int qh_off = 32 * ip + (h & 1) * 16 + 4 * kk;
                    const int shift = (h >= 4 ? 4 : 0) + ((h & 2) ? 2 : 0);
                    const std::uint32_t qlb =
                        detail::load_bytes<std::uint32_t>(blk + ql_off);
                    const std::uint32_t nib = (h >= 4) ? ((qlb >> 4) & 0x0F0F0F0Fu)
                                                        : (qlb & 0x0F0F0F0Fu);
                    const std::uint32_t qhb =
                        detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
                    const std::uint32_t hb = ((qhb >> shift) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(sw + row_local * kRowStride +
                                                       c * 4) = sgn;
                    if (kk == 0) {
                        const std::int8_t* sc =
                            reinterpret_cast<const std::int8_t*>(blk + 192);
                        sws[row_local * kScaleStride + g] =
                            detail::half_at(blk + 208) * float(sc[g]);
                    }
                }
            }
        } else if constexpr (Type == kQ4_K) {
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
                                              std::uint64_t(kb * 8 + b) *
                                                  (Type == kMXFP4 ? 17ull : 18ull);
                    if constexpr (Type == kMXFP4) {
                        q4v[ri] = detail::load_bytes<std::uint32_t>(blk + 1 + sub * 4);
                        if (sub == 0) d0v[ri] = mxfp4_e8m0(blk[0]) * 0.5f;
                    } else if constexpr (Type == kQ4_0) {
                        q4v[ri] = detail::load_bytes<std::uint32_t>(blk + 2 + sub * 4);
                        if (sub == 0) d0v[ri] = detail::half_at(blk);
                    } else {
                        const std::uint32_t qlo =
                            detail::load_bytes<std::uint16_t>(blk + 2 + sub * 4);
                        const std::uint32_t qhi =
                            detail::load_bytes<std::uint16_t>(blk + 4 + sub * 4);
                        q4v[ri] = qlo | (qhi << 16);
                        if (sub == 0) d0v[ri] = detail::half_at(blk);
                    }
                }
            }
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (b >= blocks32) continue;
                const int row_local = warp * 8 + ri;
                if (sub == 0) sws[row_local * kScaleStride + b] = d0v[ri];
                const std::uint32_t q4 = q4v[ri];
                const std::uint32_t lo =
                    Type == kMXFP4 ? mxfp4_code2_lookup4(q4 & 0x0F0F0F0Fu)
                    : Type == kQ4_0 ? q4_0_signed_bytes4(q4 & 0x0F0F0F0Fu)
                                    : iq4nl_lookup4(q4 & 0x0F0F0F0Fu);
                const std::uint32_t hi =
                    Type == kMXFP4 ? mxfp4_code2_lookup4((q4 >> 4) & 0x0F0F0F0Fu)
                    : Type == kQ4_0 ? q4_0_signed_bytes4((q4 >> 4) & 0x0F0F0F0Fu)
                                    : iq4nl_lookup4((q4 >> 4) & 0x0F0F0F0Fu);
                const int dst_off = row_local * kRowStride + b * 32 + sub * 4;
                *reinterpret_cast<std::uint32_t*>(sw + dst_off) = lo;
                *reinterpret_cast<std::uint32_t*>(sw + dst_off + 16) = hi;
            }
        }
        __syncthreads();
        if (warp_route0 < rem_routes) {
            if constexpr (Type == kQ6_K) {
                for (int g16 = 0; g16 < 16; ++g16) {
                    const int off = g16 * 16;
                    uint4 x0[NJ];
                    float xs[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int rloc = warp_route0 + 2 * j + half;
                        x0[j] =
                            *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off);
                        xs[j] = sxs[rloc * 9 + (g16 >> 1)];
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int rloc = pair + 16 * i;
                        const uint4 w0 =
                            *reinterpret_cast<const uint4*>(sw + rloc * kRowStride + off);
                        const float ws = sws[rloc * kScaleStride + g16];
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            int d = 0;
                            d = i8_sdot4(w0.x, x0[j].x, d);
                            d = i8_sdot4(w0.y, x0[j].y, d);
                            d = i8_sdot4(w0.z, x0[j].z, d);
                            d = i8_sdot4(w0.w, x0[j].w, d);
                            acc[i][j] = fmaf(ws * xs[j], float(d), acc[i][j]);
                        }
                    }
                }
            } else {
            for (int s = 0; s < blocks32; ++s) {
                const int off = s * 32;
                uint4 x0[NJ];
                uint4 x1[NJ];
                float xs[NJ];
                float sq[NJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int rloc = warp_route0 + 2 * j + half;
                    x0[j] = *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off);
                    x1[j] = *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off + 16);
                    xs[j] = sxs[rloc * 9 + s];
                    if constexpr (Type == kQ4_K) sq[j] = float(ssum[rloc * 9 + s]);
                    else sq[j] = 0.0f;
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
                        int d = 0;
                        d = i8_sdot4(w0.x, x0[j].x, d);
                        d = i8_sdot4(w0.y, x0[j].y, d);
                        d = i8_sdot4(w0.z, x0[j].z, d);
                        d = i8_sdot4(w0.w, x0[j].w, d);
                        d = i8_sdot4(w1.x, x1[j].x, d);
                        d = i8_sdot4(w1.y, x1[j].y, d);
                        d = i8_sdot4(w1.z, x1[j].z, d);
                        d = i8_sdot4(w1.w, x1[j].w, d);
                        if constexpr (Type == kQ4_K) {
                            acc[i][j] = fmaf(xs[j], fmaf(ws, float(d), -(wm * sq[j])),
                                             acc[i][j]);
                        } else {
                            acc[i][j] = fmaf(ws * xs[j], float(d), acc[i][j]);
                        }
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


// Group T*topk route entries by expert on device: counts, prefix offsets, grouped slot
// token ids and per-route slot permutation, grouped weights, and per-expert weight pointers.
// One workgroup keeps the 512-entry shared histogram/prefix/scatter tables in LDS.
__launch_bounds__(256) __global__ void moe_group_routes_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const float* __restrict__ expert_scale, float weight_scale,
    const std::uint64_t* __restrict__ slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, int experts, int jobs, int topk,
    std::uint64_t* __restrict__ wg, std::uint64_t* __restrict__ wu,
    std::uint64_t* __restrict__ wd, float* __restrict__ grouped_w,
    int* __restrict__ grouped_token, int* __restrict__ token_routes,
    int* __restrict__ counts, int* __restrict__ offsets,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < experts; i += 256) s_cnt[i] = 0;
    __syncthreads();
    for (int j = tid; j < jobs; j += 256) {
        const int e = route_ids[j];
        if (e >= 0 && e < experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int e = 0; e < experts; ++e) {
            s_off[e] = run;
            s_cur[e] = run;
            run += s_cnt[e];
        }
    }
    __syncthreads();
    for (int i = tid; i < experts; i += 256) {
        counts[i] = s_cnt[i];
        offsets[i] = s_off[i];
        const std::uint64_t base = slot_table[i];
        wg[i] = base + off_gate;
        wu[i] = base + off_up;
        wd[i] = base + off_down;
    }
    for (int j = tid; j < jobs; j += 256) {
        int e = route_ids[j];
        if (e < 0) e = 0;
        if (e >= experts) e = experts - 1;
        const int slot = atomicAdd(&s_cur[e], 1);
        token_routes[j] = slot;
        grouped_token[slot] = j / topk;
        const float es = expert_scale ? expert_scale[e] : 1.0f;
        grouped_w[slot] = route_w[j] * es * weight_scale;
    }
}


__launch_bounds__(256) __global__ void moe_group_routes_window_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const std::uint8_t* __restrict__ active, int experts, int jobs, int topk,
    const std::uint64_t* __restrict__ slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, std::uint64_t* __restrict__ wg,
    std::uint64_t* __restrict__ wu, std::uint64_t* __restrict__ wd,
    float* __restrict__ grouped_w, int* __restrict__ grouped_token,
    int* __restrict__ token_routes, int* __restrict__ counts, int* __restrict__ offsets,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < experts; i += 256) s_cnt[i] = 0;
    for (int j = tid; j < jobs; j += 256) token_routes[j] = -1;
    __syncthreads();
    for (int j = tid; j < jobs; j += 256) {
        const int e = route_ids[j];
        if (e >= 0 && e < experts && active[e]) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int e = 0; e < experts; ++e) {
            s_off[e] = run;
            s_cur[e] = run;
            run += s_cnt[e];
        }
    }
    __syncthreads();
    for (int i = tid; i < experts; i += 256) {
        counts[i] = s_cnt[i];
        offsets[i] = s_off[i];
        const std::uint64_t base = active[i] ? slot_table[i] : 0ull;
        wg[i] = base + off_gate;
        wu[i] = base + off_up;
        wd[i] = base + off_down;
    }
    for (int j = tid; j < jobs; j += 256) {
        const int e = route_ids[j];
        if (e < 0 || e >= experts || !active[e]) continue;
        const int slot = atomicAdd(&s_cur[e], 1);
        token_routes[j] = slot;
        grouped_token[slot] = j / topk;
        grouped_w[slot] = route_w[j];
    }
}


void moe_group_routes_f32(
    const int* route_ids, const float* route_w, const float* expert_scale, float weight_scale,
    const std::uint64_t* slot_table, std::uint64_t off_gate, std::uint64_t off_up,
    std::uint64_t off_down, int experts, int jobs, int topk, std::uint64_t* wg,
    std::uint64_t* wu, std::uint64_t* wd, float* grouped_w, int* grouped_token,
    int* token_routes, int* counts, int* offsets, hipStream_t stream) {
    if (experts <= 0 || experts > 512 || jobs <= 0 || topk <= 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_group_routes_kernel", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(jobs) * 12ull + std::uint64_t(experts) * 32ull,
        std::uint64_t(jobs) * 20ull + std::uint64_t(experts) * 40ull);
    moe_group_routes_kernel<<<1, 256, 0, stream>>>(
        route_ids, route_w, expert_scale, weight_scale, slot_table, off_gate, off_up, off_down,
        experts, jobs, topk, wg, wu, wd, grouped_w, grouped_token, token_routes, counts, offsets,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void moe_group_routes_window_f32(
    const int* route_ids, const float* route_w, const std::uint8_t* active, int experts,
    int jobs, int topk, const std::uint64_t* slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, std::uint64_t* wg, std::uint64_t* wu,
    std::uint64_t* wd, float* grouped_w, int* grouped_token, int* token_routes,
    int* counts, int* offsets, hipStream_t stream) {
    if (experts <= 0 || experts > 512 || jobs <= 0 || topk <= 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_group_routes_window_kernel", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(jobs) * 16ull + std::uint64_t(experts) * 32ull,
        std::uint64_t(jobs) * 20ull + std::uint64_t(experts) * 40ull);
    moe_group_routes_window_kernel<<<1, 256, 0, stream>>>(
        route_ids, route_w, active, experts, jobs, topk, slot_table, off_gate, off_up, off_down,
        wg, wu, wd, grouped_w, grouped_token, token_routes, counts, offsets, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


__launch_bounds__(64) __global__ void moe_build_device_jobs_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const std::uint64_t* __restrict__ slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, float weight_scale,
    const float* __restrict__ expert_scale, int jobs, int topk,
    std::uint64_t* __restrict__ wg, std::uint64_t* __restrict__ wu,
    std::uint64_t* __restrict__ wd, float* __restrict__ weighted_w, int* __restrict__ counts,
    int* __restrict__ offsets, int* __restrict__ token_routes, int* __restrict__ row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int j = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (j >= jobs) return;
    const int e = route_ids[j];
    const std::uint64_t base = slot_table[e];
    wg[j] = base + off_gate;
    wu[j] = base + off_up;
    wd[j] = base + off_down;
    weighted_w[j] = route_w[j] * (expert_scale ? expert_scale[e] : weight_scale);
    counts[j] = 1;
    offsets[j] = j;
    token_routes[j] = j;
    row_ids[j] = j / topk;
}


void moe_build_device_jobs_f32(const int* route_ids, const float* route_w,
                               const std::uint64_t* slot_table, std::uint64_t off_gate,
                               std::uint64_t off_up, std::uint64_t off_down,
                               float weight_scale, const float* expert_scale, int jobs, int topk,
                               std::uint64_t* wg, std::uint64_t* wu, std::uint64_t* wd,
                               float* weighted_w, int* counts, int* offsets, int* token_routes,
                               int* row_ids, hipStream_t stream) {
    if (jobs <= 0) return;
    const unsigned blocks = static_cast<unsigned>((jobs + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_build_device_jobs_kernel", blocks, 1, 1, 32, 1, 1, 0,
        std::uint64_t(jobs) * 12ull, std::uint64_t(jobs) * 36ull);
    moe_build_device_jobs_kernel<<<blocks, 32, 0, stream>>>(
        route_ids, route_w, slot_table, off_gate, off_up, off_down, weight_scale,
        expert_scale, jobs, topk, wg, wu, wd, weighted_w, counts, offsets, token_routes,
        row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Window variant of the per-route device job table: a route whose expert is not in the
// resident `active` mask is skipped (`counts = 0`, `token_routes = -1`) so its block
// exits before dereferencing the weight table. This is the compact active list for the
// decode/verify device-routed path (top-k routes <= 64): every launched block maps to one
// route and `slot_table[route_ids[j]]` is resolved on the device.
__launch_bounds__(64) __global__ void moe_build_device_jobs_window_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const std::uint8_t* __restrict__ active, const std::uint64_t* __restrict__ slot_table,
    std::uint64_t off_gate, std::uint64_t off_up, std::uint64_t off_down, float weight_scale,
    const float* __restrict__ expert_scale, int jobs, int topk,
    std::uint64_t* __restrict__ wg, std::uint64_t* __restrict__ wu,
    std::uint64_t* __restrict__ wd, float* __restrict__ weighted_w, int* __restrict__ counts,
    int* __restrict__ offsets, int* __restrict__ token_routes, int* __restrict__ row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int j = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (j >= jobs) return;
    const int e = route_ids[j];
    if (e >= 0 && active[e]) {
        const std::uint64_t base = slot_table[e];
        wg[j] = base + off_gate;
        wu[j] = base + off_up;
        wd[j] = base + off_down;
        weighted_w[j] = route_w[j] * (expert_scale ? expert_scale[e] : weight_scale);
        counts[j] = 1;
        offsets[j] = j;
        token_routes[j] = j;
    } else {
        wg[j] = 0ull;
        wu[j] = 0ull;
        wd[j] = 0ull;
        weighted_w[j] = 0.0f;
        counts[j] = 0;
        offsets[j] = j;
        token_routes[j] = -1;
    }
    row_ids[j] = j / topk;
}


void moe_build_device_jobs_window_f32(
    const int* route_ids, const float* route_w, const std::uint8_t* active,
    const std::uint64_t* slot_table, std::uint64_t off_gate, std::uint64_t off_up,
    std::uint64_t off_down, float weight_scale, const float* expert_scale, int jobs, int topk,
    std::uint64_t* wg, std::uint64_t* wu, std::uint64_t* wd, float* weighted_w, int* counts,
    int* offsets, int* token_routes, int* row_ids, hipStream_t stream) {
    if (jobs <= 0) return;
    if (!active) {
        moe_build_device_jobs_f32(route_ids, route_w, slot_table, off_gate, off_up, off_down,
                                    weight_scale, expert_scale, jobs, topk, wg, wu, wd,
                                    weighted_w, counts, offsets, token_routes, row_ids, stream);
        return;
    }
    const unsigned blocks = static_cast<unsigned>((jobs + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_build_device_jobs_window_kernel", blocks, 1, 1, 32, 1, 1, 0,
        std::uint64_t(jobs) * 16ull, std::uint64_t(jobs) * 36ull);
    moe_build_device_jobs_window_kernel<<<blocks, 32, 0, stream>>>(
        route_ids, route_w, active, slot_table, off_gate, off_up, off_down, weight_scale,
        expert_scale, jobs, topk, wg, wu, wd, weighted_w, counts, offsets, token_routes,
        row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Deterministic route-combine order for the device-routed path: sorts each token's top-k
// route slots by expert id (ties keep original route order, skipped routes stay last),
// matching the host-routed path which groups routes expert-major in ascending expert order.
// Floating-point addition is not associative; without this the reduce kernel summed the
// routes in top-k order on the device path and a 1-ulp difference could flip a greedy token.
__launch_bounds__(64) __global__ void moe_sort_token_routes_kernel(
    const int* __restrict__ route_ids, int* __restrict__ token_routes, int tokens, int topk) {
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= tokens) return;
    const int n = min(topk, 32);
    const int base = t * topk;
    int slot[32];
    int key[32];
    for (int j = 0; j < n; ++j) {
        slot[j] = token_routes[base + j];
        key[j] = slot[j] < 0 ? 0x7fffffff : route_ids[base + j];
    }
    for (int i = 1; i < n; ++i) {
        const int ks = key[i];
        const int ss = slot[i];
        int j = i - 1;
        while (j >= 0 && key[j] > ks) {
            key[j + 1] = key[j];
            slot[j + 1] = slot[j];
            --j;
        }
        key[j + 1] = ks;
        slot[j + 1] = ss;
    }
    for (int j = 0; j < n; ++j) token_routes[base + j] = slot[j];
}


void moe_sort_token_routes_i32(const int* route_ids, int* token_routes, int tokens, int topk,
                                 hipStream_t stream) {
    if (!route_ids || !token_routes || tokens <= 0 || topk <= 1) return;
    const unsigned blocks = static_cast<unsigned>((tokens + 63) / 64);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_sort_token_routes_kernel", blocks, 1, 1, 64, 1, 1, 0,
        std::uint64_t(tokens) * std::uint64_t(topk) * 8ull,
        std::uint64_t(tokens) * std::uint64_t(topk) * 4ull);
    moe_sort_token_routes_kernel<<<blocks, 64, 0, stream>>>(route_ids, token_routes, tokens,
                                                              topk);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// ---------------------------------------------------------------------------
// Grouped MoE experts: one launch covers all active experts in a batch. Each
// blockIdx.y is one expert from the device pointer table; route slots are
// expert-major with counts/slot_offsets supplied on device. Down writes raw
// per-route partials and a deterministic reduce kernel combines them in
// ascending expert order, so no per-expert launch or FP32 atomic is needed.
// ---------------------------------------------------------------------------
template <std::uint32_t Type, int NT, bool Clamped = false>
__launch_bounds__(256) __global__ void grouped_gate_up_silu_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const float* __restrict__ x, int x_tokens,
    const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    float swiglu_limit, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int row = int(blockIdx.x) * 8 + warp;
    const bool row_active = row < rows;
    if (!row_active) row = 0;
    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    __shared__ float s_x[IsBlock256<Type>::value ? NT * 288 : 1];

    for (int t0 = 0; t0 < count; t0 += NT) {
        const float* xp[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                int tok = x_row_ids ? x_row_ids[route] : 0;
                if (tok < 0 || tok >= x_tokens) tok = 0;
                xp[t] = x + std::uint64_t(tok) * k;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float ag[NT], au[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }

        if constexpr (IsBlock32<Type>::value) {
            if (row_active) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wgr = wg + std::uint64_t(row) * blocks * kBlockBytes;
                const std::uint8_t* wur = wu + std::uint64_t(row) * blocks * kBlockBytes;
                const int block_local = lane >> 2;
                const int sub = lane & 3;
                const int ngroups = (blocks + 7) >> 3;
                for (int g = 0; g < ngroups; ++g) {
                    const int b = g * 8 + block_local;
                    if (b >= blocks) continue;
                    float vg[8], vu[8];
                    decode32_sub8<Type>(wgr + std::uint64_t(b) * kBlockBytes, sub, vg);
                    decode32_sub8<Type>(wur + std::uint64_t(b) * kBlockBytes, sub, vu);
                    if constexpr (Type == kQ8_0) {
                        const int kbase = b * 32 + sub * 8;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                            ag[t] = fmaf(vg[0], xa.x, ag[t]);
                            ag[t] = fmaf(vg[1], xa.y, ag[t]);
                            ag[t] = fmaf(vg[2], xa.z, ag[t]);
                            ag[t] = fmaf(vg[3], xa.w, ag[t]);
                            ag[t] = fmaf(vg[4], xb.x, ag[t]);
                            ag[t] = fmaf(vg[5], xb.y, ag[t]);
                            ag[t] = fmaf(vg[6], xb.z, ag[t]);
                            ag[t] = fmaf(vg[7], xb.w, ag[t]);
                            au[t] = fmaf(vu[0], xa.x, au[t]);
                            au[t] = fmaf(vu[1], xa.y, au[t]);
                            au[t] = fmaf(vu[2], xa.z, au[t]);
                            au[t] = fmaf(vu[3], xa.w, au[t]);
                            au[t] = fmaf(vu[4], xb.x, au[t]);
                            au[t] = fmaf(vu[5], xb.y, au[t]);
                            au[t] = fmaf(vu[6], xb.z, au[t]);
                            au[t] = fmaf(vu[7], xb.w, au[t]);
                        }
                    } else {
                        const int kbase = b * 32 + sub * 4;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                            ag[t] = fmaf(vg[0], xl.x, ag[t]);
                            ag[t] = fmaf(vg[1], xl.y, ag[t]);
                            ag[t] = fmaf(vg[2], xl.z, ag[t]);
                            ag[t] = fmaf(vg[3], xl.w, ag[t]);
                            ag[t] = fmaf(vg[4], xh.x, ag[t]);
                            ag[t] = fmaf(vg[5], xh.y, ag[t]);
                            ag[t] = fmaf(vg[6], xh.z, ag[t]);
                            ag[t] = fmaf(vg[7], xh.w, ag[t]);
                            au[t] = fmaf(vu[0], xl.x, au[t]);
                            au[t] = fmaf(vu[1], xl.y, au[t]);
                            au[t] = fmaf(vu[2], xl.z, au[t]);
                            au[t] = fmaf(vu[3], xl.w, au[t]);
                            au[t] = fmaf(vu[4], xh.x, au[t]);
                            au[t] = fmaf(vu[5], xh.y, au[t]);
                            au[t] = fmaf(vu[6], xh.z, au[t]);
                            au[t] = fmaf(vu[7], xh.w, au[t]);
                        }
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wgr = wg + std::uint64_t(row) * blocks * kBlockBytes;
            const std::uint8_t* wur = wu + std::uint64_t(row) * blocks * kBlockBytes;
            for (int b = 0; b < blocks; ++b) {
                const int kbase = b * 256;
                float xv_direct[8];
                if constexpr (NT == 1) {
                    if (row_active && xp[0] != nullptr)
                        load_x8<Type>(xp[0] + kbase, lane, xv_direct);
                } else {
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) s_x[t * 288 + sw] = xp[t][kbase + tid];
                    __syncthreads();
                }
                if (!row_active) continue;
                float vg[8], vu[8];
                int idxg[8], idxu[8];
                decode256<Type>(wgr + std::uint64_t(b) * kBlockBytes, lane, vg, idxg);
                decode256<Type>(wur + std::uint64_t(b) * kBlockBytes, lane, vu, idxu);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    float xv[8];
                    if constexpr (NT == 1) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) xv[j] = xv_direct[j];
                    } else {
                        load_x8_padded<Type>(s_x + t * 288, lane, xv);
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) ag[t] = fmaf(vg[j], xv[j], ag[t]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) au[t] = fmaf(vu[j], xv[j], au[t]);
                }
            }
        } else {
            if (row_active) {
                const std::uint8_t* wgr = nullptr;
                const std::uint8_t* wur = nullptr;
                if constexpr (Type == kF32) {
                    wgr = wg + std::uint64_t(row) * k * 4;
                    wur = wu + std::uint64_t(row) * k * 4;
                    const float* fg = reinterpret_cast<const float*>(wgr);
                    const float* fu = reinterpret_cast<const float*>(wur);
                    for (int kk = lane; kk < k; kk += 32) {
                        const float gv = fg[kk], uv = fu[kk];
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) {
                                ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                                au[t] = fmaf(uv, xp[t][kk], au[t]);
                            }
                    }
                } else if constexpr (Type == kF16) {
                    wgr = wg + std::uint64_t(row) * k * 2;
                    wur = wu + std::uint64_t(row) * k * 2;
                    for (int kk = lane; kk < k; kk += 32) {
                        const float gv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                        const float uv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) {
                                ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                                au[t] = fmaf(uv, xp[t][kk], au[t]);
                            }
                    }
                } else {
                    wgr = wg + std::uint64_t(row) * k * 2;
                    wur = wu + std::uint64_t(row) * k * 2;
                    for (int kk = lane; kk < k; kk += 32) {
                        const float gv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                        const float uv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) {
                                ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                                au[t] = fmaf(uv, xp[t][kk], au[t]);
                            }
                    }
                }
            }
        }

        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sg = warp_sum_32(ag[t]);
                const float su = warp_sum_32(au[t]);
                if (lane == 0) {
                    float value;
                    if constexpr (Clamped) {
                        // DeepSeek-V4.1 expert activation: BF16-rounded gate/up, clamped
                        // gate/up and BF16-rounded product before the down projection.
                        const float g = bf16_round_rne(sg);
                        const float u = bf16_round_rne(su);
                        const float y = silu_f32(fminf(g, swiglu_limit)) *
                                        fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                        value = bf16_round_rne(y);
                    } else {
                        value = silu_f32(sg) * su;
                    }
                    out[std::uint64_t(out_route[t]) * out_stride + row] = value;
                }
            }
        }
    }
}


__launch_bounds__(256) __global__ void grouped_moe_reduce_kernel(
    const float* __restrict__ partial, const float* __restrict__ weights,
    const int* __restrict__ token_routes, int tokens, int top_k, int width,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int token = int(blockIdx.y);
    if (token >= tokens || col >= width) return;
    float acc = 0.0f;
    const int* routes = token_routes + std::uint64_t(token) * top_k;
    for (int j = 0; j < top_k; ++j) {
        const int slot = routes[j];
        if (slot < 0) continue; // route served by the CPU expert share
        acc = fmaf(weights[slot], partial[std::uint64_t(slot) * width + col], acc);
    }
    out[std::uint64_t(token) * width + col] = acc;
}


// Two-row-per-warp grouped gate+up+SiLU: reuses each activation load across two output rows
// and both projections; Block256 paths stage activations in a bank-conflict-free padded LDS
// layout (32-value blocks padded to 36 floats).
// MXFP4 decode is register-heavy (160 VGPRs with 25 spills when the occupancy target is 6
// waves/EU); allow it more registers per thread instead of spilling in the inner loop.
template <std::uint32_t Type> struct GroupedGateUpWaves {
    static constexpr int value = (Type == kMXFP4) ? 4 : 6;
};


template <std::uint32_t Type, int NT, int Act, int Planes = 2>
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(GroupedGateUpWaves<Type>::value, 8)))
__global__ void grouped_gate_up_r2_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const float* __restrict__ x, int x_tokens,
    const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    float swiglu_limit, const float* __restrict__ pair_scale, float gate_cap, float up_cap,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = int(blockIdx.x) * 16 + warp;
    const int row1 = row0 + 8;
    const bool active0 = row0 < rows;
    const bool active1 = row1 < rows;
    const bool any_row = active0 || active1;
    const int r0s = active0 ? row0 : 0;
    const int r1s = active1 ? row1 : 0;
    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = (Planes == 2) ? wu_ptrs[expert] : nullptr;
    __shared__ __align__(16) __half
        s_xh[(IsBlock256<Type>::value || IsBlock32<Type>::value) ? NT * 288 : 1];

    for (int t0 = 0; t0 < count; t0 += NT) {
        const float* xp[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                int tok = x_row_ids ? x_row_ids[route] : 0;
                if (tok < 0 || tok >= x_tokens) tok = 0;
                xp[t] = x + std::uint64_t(tok) * k;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float ag0[NT], au0[NT], ag1[NT], au1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f;
        }

        if constexpr (IsBlock64<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 6;
                const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wu0 =
                    (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
                const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
                const std::uint8_t* wu1 =
                    (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
                const int j0 = lane * 2;
                for (int b = 0; b < blocks; ++b) {
                    const std::uint8_t* bg0 = wg0 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* bu0 =
                        (Planes == 2) ? wu0 + std::uint64_t(b) * kBlockBytes : nullptr;
                    const std::uint8_t* bg1 = wg1 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* bu1 =
                        (Planes == 2) ? wu1 + std::uint64_t(b) * kBlockBytes : nullptr;
                    const float vg00 = decode_value_small<Type>(bg0, j0);
                    const float vg01 = decode_value_small<Type>(bg0, j0 + 1);
                    const float vu00 = (Planes == 2) ? decode_value_small<Type>(bu0, j0) : 0.0f;
                    const float vu01 =
                        (Planes == 2) ? decode_value_small<Type>(bu0, j0 + 1) : 0.0f;
                    const float vg10 = decode_value_small<Type>(bg1, j0);
                    const float vg11 = decode_value_small<Type>(bg1, j0 + 1);
                    const float vu10 = (Planes == 2) ? decode_value_small<Type>(bu1, j0) : 0.0f;
                    const float vu11 =
                        (Planes == 2) ? decode_value_small<Type>(bu1, j0 + 1) : 0.0f;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float x0 = xp[t][b * 64 + j0];
                        const float x1 = xp[t][b * 64 + j0 + 1];
                        ag0[t] = fmaf(vg00, x0, ag0[t]);
                        ag0[t] = fmaf(vg01, x1, ag0[t]);
                        if constexpr (Planes == 2) {
                            au0[t] = fmaf(vu00, x0, au0[t]);
                            au0[t] = fmaf(vu01, x1, au0[t]);
                        }
                        ag1[t] = fmaf(vg10, x0, ag1[t]);
                        ag1[t] = fmaf(vg11, x1, ag1[t]);
                        if constexpr (Planes == 2) {
                            au1[t] = fmaf(vu10, x0, au1[t]);
                            au1[t] = fmaf(vu11, x1, au1[t]);
                        }
                    }
                }
            }
        } else if constexpr (IsNvfp4<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 6;
            const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wu0 =
                (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
            const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
            const std::uint8_t* wu1 =
                (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
            const int ja = lane;
            const int jb = lane + 32;
            for (int b = 0; b < blocks; ++b) {
                const std::uint8_t* bg0 = wg0 + std::uint64_t(b) * kBlockBytes;
                const std::uint8_t* bu0 =
                    (Planes == 2) ? wu0 + std::uint64_t(b) * kBlockBytes : nullptr;
                const std::uint8_t* bg1 = wg1 + std::uint64_t(b) * kBlockBytes;
                const std::uint8_t* bu1 =
                    (Planes == 2) ? wu1 + std::uint64_t(b) * kBlockBytes : nullptr;
                const float vg00 = decode_nvfp4_value(bg0, ja);
                const float vg01 = decode_nvfp4_value(bg0, jb);
                const float vu00 = (Planes == 2) ? decode_nvfp4_value(bu0, ja) : 0.0f;
                const float vu01 = (Planes == 2) ? decode_nvfp4_value(bu0, jb) : 0.0f;
                const float vg10 = decode_nvfp4_value(bg1, ja);
                const float vg11 = decode_nvfp4_value(bg1, jb);
                const float vu10 = (Planes == 2) ? decode_nvfp4_value(bu1, ja) : 0.0f;
                const float vu11 = (Planes == 2) ? decode_nvfp4_value(bu1, jb) : 0.0f;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float xa = xp[t][b * 64 + ja];
                    const float xb = xp[t][b * 64 + jb];
                    ag0[t] = fmaf(vg00, xa, ag0[t]);
                    ag0[t] = fmaf(vg01, xb, ag0[t]);
                    if constexpr (Planes == 2) {
                        au0[t] = fmaf(vu00, xa, au0[t]);
                        au0[t] = fmaf(vu01, xb, au0[t]);
                    }
                    ag1[t] = fmaf(vg10, xa, ag1[t]);
                    ag1[t] = fmaf(vg11, xb, ag1[t]);
                    if constexpr (Planes == 2) {
                        au1[t] = fmaf(vu10, xa, au1[t]);
                        au1[t] = fmaf(vu11, xb, au1[t]);
                    }
                }
            }
        } else if constexpr (IsBlock32<Type>::value) {
            // Block-32 (MXFP4/Q8_0/Q4/Q5) grouped gate+up:
            //  - stage each 256-K activation group for all routes in padded LDS
            //    (8 blocks x 36 half) once per workgroup, then reuse it across
            //    all 8 warps;
            //  - decode the current 32-value weight block for each of the four
            //    rows owned by this warp, pair the values, and accumulate with
            //    FP16-operand V_DOT2_F32_F16 (same numeric contract as the
            //    block-256 path).
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 5;
            const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wu0 =
                (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
            const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
            const std::uint8_t* wu1 =
                (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
            const int block_local = lane >> 2;
            const int sub = lane & 3;
            const int ngroups = (blocks + 7) >> 3;
            const int sw = (tid >> 5) * 36 + (tid & 31);
            // Double-buffered per-group overflow flags: if any staged activation of a token
            // exceeds the finite FP16 range, that token's block is computed in FP32 instead of
            // staging +/-inf and accumulating NaN through V_DOT2_F32_F16.
            __shared__ int s_x_over[2][NT];
            for (int g = 0; g < ngroups; ++g) {
                if (tid < NT) s_x_over[g & 1][tid] = 0;
                __syncthreads();
                const int kbase_g = g * 256;
                const int valid = min(8, blocks - g * 8) * 32;
                if (tid < valid) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr) {
                            const float xv = xp[t][kbase_g + tid];
                            s_xh[t * 288 + sw] = __float2half_rn(xv);
                            if (!fits_fp16(xv)) s_x_over[g & 1][t] = 1;
                        }
                    }
                }
                __syncthreads();
                if (!any_row) continue;
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                __half2 hg0[4], hu0[4], hg1[4], hu1[4];
                if constexpr (Type == kMXFP4) {
                    // MXFP4: decode nibbles directly to FP16 pairs and scale in
                    // half precision; no FP32 E2M1/FMA round-trip.
                    decode32_sub8_mxfp4_half(wg0 + std::uint64_t(b) * kBlockBytes, sub, hg0);
                    if constexpr (Planes == 2)
                        decode32_sub8_mxfp4_half(wu0 + std::uint64_t(b) * kBlockBytes, sub, hu0);
                    decode32_sub8_mxfp4_half(wg1 + std::uint64_t(b) * kBlockBytes, sub, hg1);
                    if constexpr (Planes == 2)
                        decode32_sub8_mxfp4_half(wu1 + std::uint64_t(b) * kBlockBytes, sub, hu1);
                } else {
                    float vg0[8], vu0[8], vg1[8], vu1[8];
                    decode32_sub8<Type>(wg0 + std::uint64_t(b) * kBlockBytes, sub, vg0);
                    if constexpr (Planes == 2)
                        decode32_sub8<Type>(wu0 + std::uint64_t(b) * kBlockBytes, sub, vu0);
                    decode32_sub8<Type>(wg1 + std::uint64_t(b) * kBlockBytes, sub, vg1);
                    if constexpr (Planes == 2)
                        decode32_sub8<Type>(wu1 + std::uint64_t(b) * kBlockBytes, sub, vu1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hg0[j] = __floats2half2_rn(vg0[2 * j], vg0[2 * j + 1]);
                        hg1[j] = __floats2half2_rn(vg1[2 * j], vg1[2 * j + 1]);
                        if constexpr (Planes == 2) {
                            hu0[j] = __floats2half2_rn(vu0[2 * j], vu0[2 * j + 1]);
                            hu1[j] = __floats2half2_rn(vu1[2 * j], vu1[2 * j + 1]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    if (s_x_over[g & 1][t]) {
                        // FP32 fallback for this route/block: decode weights to float and dot
                        // against the original activation values (no FP16 staging involved).
                        float fg0[8], fu0[8], fg1[8], fu1[8];
                        decode32_sub8<Type>(wg0 + std::uint64_t(b) * kBlockBytes, sub, fg0);
                        if constexpr (Planes == 2)
                            decode32_sub8<Type>(wu0 + std::uint64_t(b) * kBlockBytes, sub, fu0);
                        decode32_sub8<Type>(wg1 + std::uint64_t(b) * kBlockBytes, sub, fg1);
                        if constexpr (Planes == 2)
                            decode32_sub8<Type>(wu1 + std::uint64_t(b) * kBlockBytes, sub, fu1);
                        const int kbase = b * 32;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int xo =
                                (Type == kQ8_0)
                                    ? (sub * 8 + j)
                                    : (j < 4 ? (sub * 4 + j) : (sub * 4 + 16 + (j - 4)));
                            const float xv = xp[t][kbase + xo];
                            ag0[t] = fmaf(fg0[j], xv, ag0[t]);
                            if constexpr (Planes == 2)
                                au0[t] = fmaf(fu0[j], xv, au0[t]);
                            ag1[t] = fmaf(fg1[j], xv, ag1[t]);
                            if constexpr (Planes == 2)
                                au1[t] = fmaf(fu1[j], xv, au1[t]);
                        }
                        continue;
                    }
                    __half2 xv[4];
                    if constexpr (Type == kQ8_0) {
                        const __half* xp0 =
                            s_xh + t * 288 + block_local * 36 + sub * 8;
                        xv[0] = *reinterpret_cast<const __half2*>(xp0 + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xp0 + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xp0 + 4);
                        xv[3] = *reinterpret_cast<const __half2*>(xp0 + 6);
                    } else {
                        // Low nibble owns K positions 0..15 of the block, high nibble 16..31.
                        const __half* xl =
                            s_xh + t * 288 + block_local * 36 + sub * 4;
                        xv[0] = *reinterpret_cast<const __half2*>(xl + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xl + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xl + 16);
                        xv[3] = *reinterpret_cast<const __half2*>(xl + 18);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ag0[t] = __builtin_amdgcn_fdot2(hg0[j], xv[j], ag0[t], false);
                        if constexpr (Planes == 2)
                            au0[t] = __builtin_amdgcn_fdot2(hu0[j], xv[j], au0[t], false);
                        ag1[t] = __builtin_amdgcn_fdot2(hg1[j], xv[j], ag1[t], false);
                        if constexpr (Planes == 2)
                            au1[t] = __builtin_amdgcn_fdot2(hu1[j], xv[j], au1[t], false);
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wu0 =
                (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
            const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
            const std::uint8_t* wu1 =
                (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
            // Double-buffered per-block overflow flags (see the block-32 branch above).
            __shared__ int s_x_over[2][NT];
            for (int b = 0; b < blocks; ++b) {
                const int kbase = b * 256;
                float xv_f[8];
                bool x_over = false;
                __half2 xv_direct[4];
                if constexpr (NT == 1) {
                    if (any_row && xp[0] != nullptr) {
                        load_x8<Type>(xp[0] + kbase, lane, xv_f);
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            if (!fits_fp16(xv_f[j])) x_over = true;
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            xv_direct[j] = __floats2half2_rn(xv_f[2 * j], xv_f[2 * j + 1]);
                    }
                } else {
                    if (tid < NT) s_x_over[b & 1][tid] = 0;
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr) {
                            const float xv = xp[t][kbase + tid];
                            s_xh[t * 288 + sw] = __float2half_rn(xv);
                            if (!fits_fp16(xv)) s_x_over[b & 1][t] = 1;
                        }
                    }
                    __syncthreads();
                }
                if (!any_row) continue;
                float vg0[8], vu0[8], vg1[8], vu1[8];
                int ig0[8], iu0[8], ig1[8], iu1[8];
                decode256<Type>(wg0 + std::uint64_t(b) * kBlockBytes, lane, vg0, ig0);
                if constexpr (Planes == 2) {
                    decode256<Type>(wu0 + std::uint64_t(b) * kBlockBytes, lane, vu0, iu0);
                }
                decode256<Type>(wg1 + std::uint64_t(b) * kBlockBytes, lane, vg1, ig1);
                if constexpr (Planes == 2) {
                    decode256<Type>(wu1 + std::uint64_t(b) * kBlockBytes, lane, vu1, iu1);
                }
                // Pair decoded weights for V_DOT2_F32_F16 (two FP16 products into FP32 acc).
                __half2 hg0[4], hu0[4], hg1[4], hu1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hg0[j] = __floats2half2_rn(vg0[2 * j], vg0[2 * j + 1]);
                    hg1[j] = __floats2half2_rn(vg1[2 * j], vg1[2 * j + 1]);
                    if constexpr (Planes == 2) {
                        hu0[j] = __floats2half2_rn(vu0[2 * j], vu0[2 * j + 1]);
                        hu1[j] = __floats2half2_rn(vu1[2 * j], vu1[2 * j + 1]);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const bool over = (NT == 1) ? x_over : (s_x_over[b & 1][t] != 0);
                    if (over) {
                        float xf[8];
                        if constexpr (NT == 1) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) xf[j] = xv_f[j];
                        } else {
                            load_x8<Type>(xp[t] + kbase, lane, xf);
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            ag0[t] = fmaf(vg0[j], xf[j], ag0[t]);
                            if constexpr (Planes == 2)
                                au0[t] = fmaf(vu0[j], xf[j], au0[t]);
                            ag1[t] = fmaf(vg1[j], xf[j], ag1[t]);
                            if constexpr (Planes == 2)
                                au1[t] = fmaf(vu1[j], xf[j], au1[t]);
                        }
                        continue;
                    }
                    __half2 xv[4];
                    if constexpr (NT == 1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) xv[j] = xv_direct[j];
                    } else {
                        load_x8_h_padded<Type>(s_xh + t * 288, lane, xv);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ag0[t] = __builtin_amdgcn_fdot2(hg0[j], xv[j], ag0[t], false);
                        if constexpr (Planes == 2)
                            au0[t] = __builtin_amdgcn_fdot2(hu0[j], xv[j], au0[t], false);
                        ag1[t] = __builtin_amdgcn_fdot2(hg1[j], xv[j], ag1[t], false);
                        if constexpr (Planes == 2)
                            au1[t] = __builtin_amdgcn_fdot2(hu1[j], xv[j], au1[t], false);
                    }
                }
            }
        } else {
            if (any_row) {
                for (int kk = lane; kk < k; kk += 32) {
                    float xv = 0.0f;
                    if (xp[0] != nullptr && NT == 1) xv = xp[0][kk];
                    float g0, u0, g1, u1;
                    if constexpr (Type == kF32) {
                        const float* wf = reinterpret_cast<const float*>(wg);
                        const float* uf =
                            (Planes == 2) ? reinterpret_cast<const float*>(wu) : nullptr;
                        g0 = wf[std::uint64_t(r0s) * k + kk];
                        u0 = (Planes == 2) ? uf[std::uint64_t(r0s) * k + kk] : 0.0f;
                        g1 = wf[std::uint64_t(r1s) * k + kk];
                        u1 = (Planes == 2) ? uf[std::uint64_t(r1s) * k + kk] : 0.0f;
                    } else if constexpr (Type == kF16) {
                        const std::uint8_t* g0p = wg + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* u0p =
                            (Planes == 2) ? wu + std::uint64_t(r0s) * k * 2 + 2 * kk : nullptr;
                        const std::uint8_t* g1p = wg + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        const std::uint8_t* u1p =
                            (Planes == 2) ? wu + std::uint64_t(r1s) * k * 2 + 2 * kk : nullptr;
                        g0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(g0p));
                        u0 = (Planes == 2)
                                 ? fp16_to_f32(detail::load_bytes<std::uint16_t>(u0p))
                                 : 0.0f;
                        g1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(g1p));
                        u1 = (Planes == 2)
                                 ? fp16_to_f32(detail::load_bytes<std::uint16_t>(u1p))
                                 : 0.0f;
                    } else {
                        const std::uint8_t* g0p = wg + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* u0p =
                            (Planes == 2) ? wu + std::uint64_t(r0s) * k * 2 + 2 * kk : nullptr;
                        const std::uint8_t* g1p = wg + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        const std::uint8_t* u1p =
                            (Planes == 2) ? wu + std::uint64_t(r1s) * k * 2 + 2 * kk : nullptr;
                        g0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(g0p));
                        u0 = (Planes == 2)
                                 ? bf16_to_f32(detail::load_bytes<std::uint16_t>(u0p))
                                 : 0.0f;
                        g1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(g1p));
                        u1 = (Planes == 2)
                                 ? bf16_to_f32(detail::load_bytes<std::uint16_t>(u1p))
                                 : 0.0f;
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float xv2 = xp[t][kk];
                        ag0[t] = fmaf(g0, xv2, ag0[t]);
                        if constexpr (Planes == 2) au0[t] = fmaf(u0, xv2, au0[t]);
                        ag1[t] = fmaf(g1, xv2, ag1[t]);
                        if constexpr (Planes == 2) au1[t] = fmaf(u1, xv2, au1[t]);
                    }
                }
            }
        }

        if (any_row) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sg0 = warp_sum_32(ag0[t]);
                const float su0 = (Planes == 2) ? warp_sum_32(au0[t]) : 0.0f;
                const float sg1 = warp_sum_32(ag1[t]);
                const float su1 = (Planes == 2) ? warp_sum_32(au1[t]) : 0.0f;
                if (lane == 0) {
                    auto act = [&](float sg, float su) {
                        if constexpr (Planes == 1) {
                            // Single-plane mode: write the raw projection. The caller fuses the
                            // activation across the two planes (silu_mul / gelu_tanh_mul).
                            (void)su;
                            return sg;
                        } else if constexpr (Act == 1) {
                            const float g = bf16_round_rne(sg);
                            const float u = bf16_round_rne(su);
                            const float y = silu_f32(fminf(g, swiglu_limit)) *
                                            fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                            return bf16_round_rne(y);
                        } else if constexpr (Act == 2) {
                            const float g3 = sg * sg * sg;
                            const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                            return 0.5f * sg * (1.0f + tanhf(inner)) * su;
                        } else if constexpr (Act == 3) {
                            // Inkling2 capped SwiGLU ("situ") with the expert's pair scale,
                            // matching the host loop's situ_mul(gate_cap, up_cap, pair scale).
                            // blockIdx.y is the expert ordinal for grouped launches and the job
                            // index for ungrouped launches; callers pass a buffer indexed by
                            // that same ordinal (expert-indexed scales for grouped, route-indexed
                            // for ungrouped). Never index by route_base: that is a grouped-route
                            // position, not an expert id (see FULL_CODE_REVIEW C1 / O-02).
                            const float ps = pair_scale ? pair_scale[expert] : 1.0f;
                            const float g = sg * ps;
                            const float u = su * ps;
                            const float gate =
                                gate_cap * tanhf(g / gate_cap) * (1.0f / (1.0f + expf(-g)));
                            return gate * (up_cap * tanhf(u / up_cap));
                        } else {
                            return silu_f32(sg) * su;
                        }
                    };
                    if (active0)
                        out[std::uint64_t(out_route[t]) * out_stride + row0] =
                            act(sg0, su0);
                    if (active1)
                        out[std::uint64_t(out_route[t]) * out_stride + row1] =
                            act(sg1, su1);
                }
            }
        }
    }
}


template <std::uint32_t Type, int NT>
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 8)))
__global__ void grouped_down_r2_kernel(
    const std::uint8_t* const* __restrict__ w_ptrs, const int* __restrict__ counts,
    const int* __restrict__ slot_offsets, int n_experts, int rows, int k,
    const float* __restrict__ x, int x_stride, float* __restrict__ out, int out_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = int(blockIdx.x) * 16 + warp;
    const int row1 = row0 + 8;
    const bool active0 = row0 < rows;
    const bool active1 = row1 < rows;
    const bool any_row = active0 || active1;
    const int r0s = active0 ? row0 : 0;
    const int r1s = active1 ? row1 : 0;
    const std::uint8_t* w = w_ptrs[expert];
    __shared__ __align__(16) __half
        s_xh[(IsBlock256<Type>::value || IsBlock32<Type>::value) ? NT * 288 : 1];

    for (int t0 = 0; t0 < count; t0 += NT) {
        const float* xp[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                xp[t] = x + std::uint64_t(route) * x_stride;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float acc0[NT], acc1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        if constexpr (IsBlock64<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 6;
                const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
                const int j0 = lane * 2;
                for (int b = 0; b < blocks; ++b) {
                    const int kbase = b * 64;
                    const std::uint8_t* blk0 = wrow0 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* blk1 = wrow1 + std::uint64_t(b) * kBlockBytes;
                    const float w00 = decode_value_small<Type>(blk0, j0);
                    const float w01 = decode_value_small<Type>(blk0, j0 + 1);
                    const float w10 = decode_value_small<Type>(blk1, j0);
                    const float w11 = decode_value_small<Type>(blk1, j0 + 1);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float x0 = xp[t][kbase + j0];
                        const float x1 = xp[t][kbase + j0 + 1];
                        acc0[t] = fmaf(w00, x0, acc0[t]);
                        acc0[t] = fmaf(w01, x1, acc0[t]);
                        acc1[t] = fmaf(w10, x0, acc1[t]);
                        acc1[t] = fmaf(w11, x1, acc1[t]);
                    }
                }
            }
        } else if constexpr (IsNvfp4<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 6;
                const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
                const int ja = lane;
                const int jb = lane + 32;
                for (int b = 0; b < blocks; ++b) {
                    const int kbase = b * 64;
                    const std::uint8_t* blk0 = wrow0 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* blk1 = wrow1 + std::uint64_t(b) * kBlockBytes;
                    const float w00 = decode_nvfp4_value(blk0, ja);
                    const float w01 = decode_nvfp4_value(blk0, jb);
                    const float w10 = decode_nvfp4_value(blk1, ja);
                    const float w11 = decode_nvfp4_value(blk1, jb);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float xa = xp[t][kbase + ja];
                        const float xb = xp[t][kbase + jb];
                        acc0[t] = fmaf(w00, xa, acc0[t]);
                        acc0[t] = fmaf(w01, xb, acc0[t]);
                        acc1[t] = fmaf(w10, xa, acc1[t]);
                        acc1[t] = fmaf(w11, xb, acc1[t]);
                    }
                }
            }
        } else if constexpr (IsBlock32<Type>::value) {
            // Block-32 grouped down: stage each 256-K activation group for all routes
            // in padded LDS, then accumulate with FP16-operand V_DOT2_F32_F16.
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 5;
            const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
            const int block_local = lane >> 2;
            const int sub = lane & 3;
            const int ngroups = (blocks + 7) >> 3;
            const int sw = (tid >> 5) * 36 + (tid & 31);
            // Double-buffered per-group overflow flags (see grouped_gate_up_r2_kernel).
            __shared__ int s_x_over[2][NT];
            for (int g = 0; g < ngroups; ++g) {
                if (tid < NT) s_x_over[g & 1][tid] = 0;
                __syncthreads();
                const int kbase_g = g * 256;
                const int valid = min(8, blocks - g * 8) * 32;
                if (tid < valid) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr) {
                            const float xv = xp[t][kbase_g + tid];
                            s_xh[t * 288 + sw] = __float2half_rn(xv);
                            if (!fits_fp16(xv)) s_x_over[g & 1][t] = 1;
                        }
                    }
                }
                __syncthreads();
                if (!any_row) continue;
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                __half2 hw0[4], hw1[4];
                if constexpr (Type == kMXFP4) {
                    decode32_sub8_mxfp4_half(wrow0 + std::uint64_t(b) * kBlockBytes, sub, hw0);
                    decode32_sub8_mxfp4_half(wrow1 + std::uint64_t(b) * kBlockBytes, sub, hw1);
                } else {
                    float vw0[8], vw1[8];
                    decode32_sub8<Type>(wrow0 + std::uint64_t(b) * kBlockBytes, sub, vw0);
                    decode32_sub8<Type>(wrow1 + std::uint64_t(b) * kBlockBytes, sub, vw1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hw0[j] = __floats2half2_rn(vw0[2 * j], vw0[2 * j + 1]);
                        hw1[j] = __floats2half2_rn(vw1[2 * j], vw1[2 * j + 1]);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    if (s_x_over[g & 1][t]) {
                        // FP32 fallback for this route/block (see grouped_gate_up_r2_kernel).
                        float fw0[8], fw1[8];
                        decode32_sub8<Type>(wrow0 + std::uint64_t(b) * kBlockBytes, sub, fw0);
                        decode32_sub8<Type>(wrow1 + std::uint64_t(b) * kBlockBytes, sub, fw1);
                        const int kbase = b * 32;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int xo =
                                (Type == kQ8_0)
                                    ? (sub * 8 + j)
                                    : (j < 4 ? (sub * 4 + j) : (sub * 4 + 16 + (j - 4)));
                            const float xv = xp[t][kbase + xo];
                            acc0[t] = fmaf(fw0[j], xv, acc0[t]);
                            acc1[t] = fmaf(fw1[j], xv, acc1[t]);
                        }
                        continue;
                    }
                    __half2 xv[4];
                    if constexpr (Type == kQ8_0) {
                        const __half* xp0 =
                            s_xh + t * 288 + block_local * 36 + sub * 8;
                        xv[0] = *reinterpret_cast<const __half2*>(xp0 + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xp0 + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xp0 + 4);
                        xv[3] = *reinterpret_cast<const __half2*>(xp0 + 6);
                    } else {
                        const __half* xl =
                            s_xh + t * 288 + block_local * 36 + sub * 4;
                        xv[0] = *reinterpret_cast<const __half2*>(xl + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xl + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xl + 16);
                        xv[3] = *reinterpret_cast<const __half2*>(xl + 18);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc0[t] = __builtin_amdgcn_fdot2(hw0[j], xv[j], acc0[t], false);
                        acc1[t] = __builtin_amdgcn_fdot2(hw1[j], xv[j], acc1[t], false);
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
            // Double-buffered per-block overflow flags (see grouped_gate_up_r2_kernel).
            __shared__ int s_x_over[2][NT];
            for (int b = 0; b < blocks; ++b) {
                const int kbase = b * 256;
                float xv_f[8];
                bool x_over = false;
                __half2 xv_direct[4];
                if constexpr (NT == 1) {
                    if (any_row && xp[0] != nullptr) {
                        load_x8<Type>(xp[0] + kbase, lane, xv_f);
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            if (!fits_fp16(xv_f[j])) x_over = true;
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            xv_direct[j] = __floats2half2_rn(xv_f[2 * j], xv_f[2 * j + 1]);
                    }
                } else {
                    if (tid < NT) s_x_over[b & 1][tid] = 0;
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr) {
                            const float xv = xp[t][kbase + tid];
                            s_xh[t * 288 + sw] = __float2half_rn(xv);
                            if (!fits_fp16(xv)) s_x_over[b & 1][t] = 1;
                        }
                    }
                    __syncthreads();
                }
                if (!any_row) continue;
                float vw0[8], vw1[8];
                int idx0[8], idx1[8];
                decode256<Type>(wrow0 + std::uint64_t(b) * kBlockBytes, lane, vw0, idx0);
                decode256<Type>(wrow1 + std::uint64_t(b) * kBlockBytes, lane, vw1, idx1);
                __half2 hw0[4], hw1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hw0[j] = __floats2half2_rn(vw0[2 * j], vw0[2 * j + 1]);
                    hw1[j] = __floats2half2_rn(vw1[2 * j], vw1[2 * j + 1]);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const bool over = (NT == 1) ? x_over : (s_x_over[b & 1][t] != 0);
                    if (over) {
                        float xf[8];
                        if constexpr (NT == 1) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) xf[j] = xv_f[j];
                        } else {
                            load_x8<Type>(xp[t] + kbase, lane, xf);
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc0[t] = fmaf(vw0[j], xf[j], acc0[t]);
                            acc1[t] = fmaf(vw1[j], xf[j], acc1[t]);
                        }
                        continue;
                    }
                    __half2 xv[4];
                    if constexpr (NT == 1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) xv[j] = xv_direct[j];
                    } else {
                        load_x8_h_padded<Type>(s_xh + t * 288, lane, xv);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc0[t] = __builtin_amdgcn_fdot2(hw0[j], xv[j], acc0[t], false);
                        acc1[t] = __builtin_amdgcn_fdot2(hw1[j], xv[j], acc1[t], false);
                    }
                }
            }
        } else {
            if (any_row) {
                for (int kk = lane; kk < k; kk += 32) {
                    float w0, w1;
                    if constexpr (Type == kF32) {
                        const float* wf = reinterpret_cast<const float*>(w);
                        w0 = wf[std::uint64_t(r0s) * k + kk];
                        w1 = wf[std::uint64_t(r1s) * k + kk];
                    } else if constexpr (Type == kF16) {
                        const std::uint8_t* wr = w + std::uint64_t(r0s) * k * 2;
                        const std::uint8_t* wr1 = w + std::uint64_t(r1s) * k * 2;
                        w0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
                        w1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr1 + 2 * kk));
                    } else {
                        const std::uint8_t* wr = w + std::uint64_t(r0s) * k * 2;
                        const std::uint8_t* wr1 = w + std::uint64_t(r1s) * k * 2;
                        w0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
                        w1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr1 + 2 * kk));
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float xv = xp[t][kk];
                        acc0[t] = fmaf(w0, xv, acc0[t]);
                        acc1[t] = fmaf(w1, xv, acc1[t]);
                    }
                }
            }
        }

        if (any_row) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                if (active0) {
                    const float sum = warp_sum_32(acc0[t]);
                    if (lane == 0) out[std::uint64_t(out_route[t]) * out_stride + row0] = sum;
                }
                if (active1) {
                    const float sum = warp_sum_32(acc1[t]);
                    if (lane == 0) out[std::uint64_t(out_route[t]) * out_stride + row1] = sum;
                }
            }
        }
    }
}


template <std::uint32_t Type, int Act, int Planes = 2>
void launch_grouped_gate_up_impl(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                                 const int* counts, const int* offsets, int n_experts, int rows,
                                 int k, const float* x, int x_tokens, int max_count,
                                 const int* x_row_ids, int out_stride, float* out,
                                 float swiglu_limit, const float* pair_scale, float gate_cap,
                                 float up_cap, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) * grouped_row_bytes<Type>(k);
    const char* kernel_name = Act == 1   ? "grouped_moe_gate_up_clamped_r2_kernel"
                              : Act == 2 ? "grouped_moe_gate_up_geglu_r2_kernel"
                              : Act == 3 ? "grouped_moe_gate_up_situ_r2_kernel"
                                         : "grouped_moe_gate_up_silu_r2_kernel";
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            kernel_name, gx, gy, 1, 256, 1, 1,
            static_cast<unsigned>((IsBlock256<Type>::value || IsBlock32<Type>::value)
                                       ? NT * 288 * sizeof(__half)
                                       : sizeof(__half)),
            wbytes + std::uint64_t(x_tokens) * k * 4ull,
            std::uint64_t(x_tokens) * rows * 4ull);
        grouped_gate_up_r2_kernel<Type, NT, Act, Planes><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            wg, wu, counts, offsets, n_experts, rows, k, x, x_tokens, x_row_ids, out_stride,
            out, swiglu_limit, pair_scale, gate_cap, up_cap, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
    };
    const int force_nt = ops_dispatch_env().moe_nt_set ? ops_dispatch_env().moe_nt : 0;
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else if (force_nt >= 32)
        launch(std::integral_constant<int, 32>{});
    else if (force_nt >= 16)
        launch(std::integral_constant<int, 16>{});
    else
        launch(std::integral_constant<int, 8>{});
}


template <std::uint32_t Type>
void launch_grouped_gate_up(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                            const int* counts, const int* offsets, int n_experts, int rows,
                            int k, const float* x, int x_tokens, int max_count,
                            const int* x_row_ids, int out_stride, float* out,
                            hipStream_t stream) {
    launch_grouped_gate_up_impl<Type, 0>(wg, wu, counts, offsets, n_experts, rows, k, x,
                                         x_tokens, max_count, x_row_ids, out_stride, out,
                                         0.0f, stream);
}


template <std::uint32_t Type>
void launch_grouped_gate_up_clamped(const std::uint8_t* const* wg,
                                    const std::uint8_t* const* wu, const int* counts,
                                    const int* offsets, int n_experts, int rows, int k,
                                    const float* x, int x_tokens, int max_count,
                                    const int* x_row_ids, int out_stride, float* out,
                                    float swiglu_limit, hipStream_t stream) {
    launch_grouped_gate_up_impl<Type, 1>(wg, wu, counts, offsets, n_experts, rows, k, x,
                                         x_tokens, max_count, x_row_ids, out_stride, out,
                                         swiglu_limit, stream);
}


template <std::uint32_t Type>
void launch_grouped_gate_up_geglu(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                                  const int* counts, const int* offsets, int n_experts, int rows,
                                  int k, const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  hipStream_t stream) {
    launch_grouped_gate_up_impl<Type, 2>(wg, wu, counts, offsets, n_experts, rows, k, x,
                                         x_tokens, max_count, x_row_ids, out_stride, out,
                                         0.0f, stream);
}


template <std::uint32_t Type>
void launch_grouped_down(const std::uint8_t* const* w, const int* counts, const int* offsets,
                         int n_experts, int rows, int k, const float* x, int x_stride,
                         float* out, int out_stride, int max_count, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(n_experts) * std::uint64_t(rows) * grouped_row_bytes<Type>(k);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "grouped_moe_down_r2_kernel", gx, gy, 1, 256, 1, 1,
            static_cast<unsigned>((IsBlock256<Type>::value || IsBlock32<Type>::value)
                                       ? NT * 288 * sizeof(__half)
                                       : sizeof(__half)),
            wbytes, std::uint64_t(max_count) * rows * 4ull);
        grouped_down_r2_kernel<Type, NT><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            w, counts, offsets, n_experts, rows, k, x, x_stride, out, out_stride, ts.slot,
            ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
    };
    const int force_nt = ops_dispatch_env().moe_nt_set ? ops_dispatch_env().moe_nt : 0;
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else if (force_nt >= 32)
        launch(std::integral_constant<int, 32>{});
    else if (force_nt >= 16)
        launch(std::integral_constant<int, 16>{});
    else if (max_count <= 8)
        launch(std::integral_constant<int, 8>{});
    else if constexpr (IsBlock64<Type>::value || IsNvfp4<Type>::value)
        launch(std::integral_constant<int, 16>{});
    else
        launch(std::integral_constant<int, 8>{});
}


template <int Act, int Planes = 2>
bool grouped_moe_gate_up_impl_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  float swiglu_limit, const float* pair_scale, float gate_cap,
                                  float up_cap, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0) return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    auto run = [&](auto type_tag) {
        constexpr std::uint32_t Type = decltype(type_tag)::value;
        launch_grouped_gate_up_impl<Type, Act, Planes>(wg, wu, counts, slot_offsets, n_experts,
                                                        rows, k, x, x_tokens, max_count,
                                                        x_row_ids, out_stride, out,
                                                        swiglu_limit, pair_scale, gate_cap,
                                                        up_cap, stream);
    };
    switch (type) {
    case kF32: run(std::integral_constant<std::uint32_t, kF32>{}); return true;
    case kF16: run(std::integral_constant<std::uint32_t, kF16>{}); return true;
    case kBF16: run(std::integral_constant<std::uint32_t, kBF16>{}); return true;
    case kQ4_0: run(std::integral_constant<std::uint32_t, kQ4_0>{}); return true;
    case kQ4_1: run(std::integral_constant<std::uint32_t, kQ4_1>{}); return true;
    case kQ5_0: run(std::integral_constant<std::uint32_t, kQ5_0>{}); return true;
    case kQ5_1: run(std::integral_constant<std::uint32_t, kQ5_1>{}); return true;
    case kQ8_0: run(std::integral_constant<std::uint32_t, kQ8_0>{}); return true;
    case kIQ4_NL: run(std::integral_constant<std::uint32_t, kIQ4_NL>{}); return true;
    case kMXFP4: run(std::integral_constant<std::uint32_t, kMXFP4>{}); return true;
    case kQ2_0: run(std::integral_constant<std::uint32_t, kQ2_0>{}); return true;
    case kNVFP4: run(std::integral_constant<std::uint32_t, kNVFP4>{}); return true;
    case kQ2_K: run(std::integral_constant<std::uint32_t, kQ2_K>{}); return true;
    case kQ3_K: run(std::integral_constant<std::uint32_t, kQ3_K>{}); return true;
    case kQ4_K: run(std::integral_constant<std::uint32_t, kQ4_K>{}); return true;
    case kQ4_K_NATIVE: run(std::integral_constant<std::uint32_t, kQ4_K_NATIVE>{}); return true;
    case kQ5_K: run(std::integral_constant<std::uint32_t, kQ5_K>{}); return true;
    case kQ6_K: run(std::integral_constant<std::uint32_t, kQ6_K>{}); return true;
    case kIQ2_XXS: run(std::integral_constant<std::uint32_t, kIQ2_XXS>{}); return true;
    case kIQ2_XS: run(std::integral_constant<std::uint32_t, kIQ2_XS>{}); return true;
    case kIQ3_XXS: run(std::integral_constant<std::uint32_t, kIQ3_XXS>{}); return true;
    case kIQ1_S: run(std::integral_constant<std::uint32_t, kIQ1_S>{}); return true;
    case kIQ3_S: run(std::integral_constant<std::uint32_t, kIQ3_S>{}); return true;
    case kIQ2_S: run(std::integral_constant<std::uint32_t, kIQ2_S>{}); return true;
    case kIQ4_XS: run(std::integral_constant<std::uint32_t, kIQ4_XS>{}); return true;
    case kIQ1_M: run(std::integral_constant<std::uint32_t, kIQ1_M>{}); return true;
    case kTQ1_0: run(std::integral_constant<std::uint32_t, kTQ1_0>{}); return true;
    case kTQ2_0: run(std::integral_constant<std::uint32_t, kTQ2_0>{}); return true;
    default: return false;
    }
}


bool grouped_moe_gate_up_silu_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  hipStream_t stream) {
    // Split variant (opt-in, ROCMINFER_RDNA2_MOE_SPLIT_GATE_UP=1): run the single-plane form of
    // this kernel twice and fuse silu*mul. Motivation: the merged kernel decodes both planes per
    // block and is the lowest-bandwidth kernel in every MoE family measured (184-222 GB/s) while
    // the down kernel on the same layers reaches 254-333 GB/s.
    //
    // Buffer sizing (this was the bug in the first attempt, which produced corrupt tokens): the
    // kernel writes to `out + route * out_stride + row`, where `route` runs over the *route*
    // space (slot_offsets[e] + counts[e], i.e. up to T*topk), NOT over x_tokens. Sizing the
    // scratch by x_tokens * out_stride under-allocates by the top-k factor in decode and writes
    // out of bounds.
    if (ops_dispatch_env().moe_split_gate_up) {
        // `counts` and `slot_offsets` are DEVICE pointers (this is the fused-launch API); the
        // first version of this path dereferenced counts[] on the host, which crashed. Only the
        // host-known bound is available here: routes <= x_tokens * max_count? No - be exact:
        // the caller's `out` is sized by the caller for the whole route space, so the scratch
        // must match the same bound. `max_count` is the max routes per expert and n_experts is
        // the batch size, so n_experts * max_count is a conservative upper bound on routes.
        const std::size_t max_routes = std::size_t(n_experts) * std::size_t(max_count);
        const std::size_t elems = max_routes * std::size_t(out_stride);
        static float* up_dev = nullptr;
        static std::size_t up_cap = 0;
        if (up_cap < elems) {
            if (up_dev != nullptr) (void)hipFree(up_dev);
            if (hipMalloc(reinterpret_cast<void**>(&up_dev), elems * sizeof(float)) !=
                hipSuccess) {
                up_dev = nullptr;
                up_cap = 0;
                return false;
            }
            up_cap = elems;
        }
        const bool ok_g = grouped_moe_gate_up_impl_f32<0, 1>(
            type, gate_ptrs, up_ptrs, counts, slot_offsets, n_experts, rows, k, x, x_tokens,
            max_count, x_row_ids, out_stride, out, 0.0f, nullptr, 0.0f, 0.0f, stream);
        if (!ok_g) return false;
        const bool ok_u = grouped_moe_gate_up_impl_f32<0, 1>(
            type, up_ptrs, up_ptrs, counts, slot_offsets, n_experts, rows, k, x, x_tokens,
            max_count, x_row_ids, out_stride, up_dev, 0.0f, nullptr, 0.0f, 0.0f, stream);
        if (!ok_u) return false;
        silu_mul_f32(out, up_dev, static_cast<int>(elems), out, stream);
        return true;
    }
    return grouped_moe_gate_up_impl_f32<0>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, 0.0f, nullptr, 0.0f,
                                            0.0f, stream);
}


bool grouped_moe_gate_up_geglu_f32(std::uint32_t type, const void* const* gate_ptrs,
                                   const void* const* up_ptrs, const int* counts,
                                   const int* slot_offsets, int n_experts, int rows, int k,
                                   const float* x, int x_tokens, int max_count,
                                   const int* x_row_ids, int out_stride, float* out,
                                   hipStream_t stream) {
    return grouped_moe_gate_up_impl_f32<2>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, 0.0f, nullptr, 0.0f,
                                            0.0f, stream);
}


bool grouped_moe_gate_up_clamped_f32(std::uint32_t type, const void* const* gate_ptrs,
                                     const void* const* up_ptrs, const int* counts,
                                     const int* slot_offsets, int n_experts, int rows, int k,
                                     const float* x, int x_tokens, int max_count,
                                     const int* x_row_ids, int out_stride, float* out,
                                     float swiglu_limit, hipStream_t stream) {
    return grouped_moe_gate_up_impl_f32<1>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, swiglu_limit, nullptr,
                                            0.0f, 0.0f, stream);
}


// Inkling2 capped SwiGLU ("situ"): out = cap(gate)*sigmoid(gate) * cap(up), gate/up scaled
// by the expert's pair scale. `pair_scale` is indexed by blockIdx.y (expert id for grouped
// launches, job index for ungrouped launches), matching grouped_gate_up_r2_kernel.
bool grouped_moe_gate_up_situ_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  const float* pair_scale, float gate_cap, float up_cap,
                                  hipStream_t stream) {
    return grouped_moe_gate_up_impl_f32<3>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, 0.0f, pair_scale,
                                            gate_cap, up_cap, stream);
}


bool grouped_moe_down_f32(std::uint32_t type, const void* const* w_ptrs, const int* counts,
                          const int* slot_offsets, int n_experts, int rows, int k,
                          const float* x, int x_stride, float* out, int out_stride,
                          int max_count, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || max_count <= 0) return false;
    const auto* w = reinterpret_cast<const std::uint8_t* const*>(w_ptrs);
    switch (type) {
    case kF32: launch_grouped_down<kF32>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kF16: launch_grouped_down<kF16>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kBF16: launch_grouped_down<kBF16>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_0: launch_grouped_down<kQ4_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_1: launch_grouped_down<kQ4_1>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ5_1: launch_grouped_down<kQ5_1>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ5_0: launch_grouped_down<kQ5_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ8_0: launch_grouped_down<kQ8_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ4_NL: launch_grouped_down<kIQ4_NL>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kMXFP4: launch_grouped_down<kMXFP4>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ2_0: launch_grouped_down<kQ2_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kNVFP4: launch_grouped_down<kNVFP4>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ2_K: launch_grouped_down<kQ2_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ3_K: launch_grouped_down<kQ3_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_K: launch_grouped_down<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_K_NATIVE: launch_grouped_down<kQ4_K_NATIVE>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ5_K: launch_grouped_down<kQ5_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ6_K: launch_grouped_down<kQ6_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ2_XXS: launch_grouped_down<kIQ2_XXS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ2_XS: launch_grouped_down<kIQ2_XS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ3_XXS: launch_grouped_down<kIQ3_XXS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ1_S: launch_grouped_down<kIQ1_S>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ3_S: launch_grouped_down<kIQ3_S>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ2_S: launch_grouped_down<kIQ2_S>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ4_XS: launch_grouped_down<kIQ4_XS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ1_M: launch_grouped_down<kIQ1_M>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kTQ1_0: launch_grouped_down<kTQ1_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kTQ2_0: launch_grouped_down<kTQ2_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    default: return false;
    }
}


void grouped_moe_reduce_f32(const float* partial, const float* weights,
                            const int* token_routes, int tokens, int top_k, int width,
                            float* out, hipStream_t stream) {
    if (tokens <= 0 || top_k <= 0 || width <= 0) return;
    const unsigned gx = static_cast<unsigned>((width + 255) / 256);
    const unsigned gy = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "grouped_moe_reduce_kernel", gx, gy, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * top_k * width * 4ull,
        std::uint64_t(tokens) * width * 4ull);
    grouped_moe_reduce_kernel<<<dim3(gx, gy, 1), 256, 0, stream>>>(
        partial, weights, token_routes, tokens, top_k, width, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


__global__ void grouped_moe_reduce_add_window_kernel(
    const float* __restrict__ partial, const float* __restrict__ weights,
    const int* __restrict__ token_routes, int tokens, int top_k, int width,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int token = int(blockIdx.y);
    if (token >= tokens || col >= width) return;
    float acc = 0.0f;
    const int* routes = token_routes + std::uint64_t(token) * top_k;
    for (int j = 0; j < top_k; ++j) {
        const int slot = routes[j];
        if (slot >= 0)
            acc = fmaf(weights[slot], partial[std::uint64_t(slot) * width + col], acc);
    }
    out[std::uint64_t(token) * width + col] += acc;
}


void grouped_moe_reduce_add_window_f32(const float* partial, const float* weights,
                                       const int* token_routes, int tokens, int top_k,
                                       int width, float* out, hipStream_t stream) {
    if (tokens <= 0 || top_k <= 0 || width <= 0) return;
    const unsigned gx = static_cast<unsigned>((width + 255) / 256);
    const unsigned gy = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "grouped_moe_reduce_add_window_kernel", gx, gy, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * top_k * width * 4ull,
        std::uint64_t(tokens) * width * 4ull);
    grouped_moe_reduce_add_window_kernel<<<dim3(gx, gy, 1), 256, 0, stream>>>(
        partial, weights, token_routes, tokens, top_k, width, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


/**
 * @brief True for types handled by `grouped_moe_gate_up_*_i8_f32` and
 *        `grouped_moe_down_i8_f32` (the int8 dot4 grouped-MoE route).
 *
 * @param type GGML tensor type id.
 */
bool ggml_i8_grouped_type_supported(std::uint32_t type) {
    return type == kQ8_0 || type == kQ4_0 || type == kQ4_K || type == kQ4_K_NATIVE ||
           type == kQ5_K || type == kQ6_K || type == kIQ2_XXS || type == kIQ2_XS ||
           type == kIQ3_XXS || type == kIQ3_S || type == kIQ2_S ||
           type == kIQ4_NL || type == kIQ4_XS || type == kMXFP4;
}


template <std::uint32_t Type, bool GeGLU = false, int RPW = 2>
void launch_grouped_gate_up_i8(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                               const int* counts, const int* offsets, int n_experts,
                               int rows, int k, const std::int8_t* xq, const float* sx,
                               const std::int32_t* sumq, int x_tokens, int max_count,
                               const int* x_row_ids, int out_stride, float* out,
                               hipStream_t stream, const std::int8_t* xq2 = nullptr,
                               const float* sx2 = nullptr,
                               const std::int32_t* sumq2 = nullptr) {
    const unsigned gx = static_cast<unsigned>((rows + 8 * RPW - 1) / (8 * RPW));
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) *
        grouped_row_bytes<Type>(k);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        const char* kname = GeGLU ? "grouped_moe_gate_up_geglu_i8_kernel"
                                  : "grouped_moe_gate_up_silu_i8_kernel";
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            kname, gx, gy, 1, 256, 1, 1, 0, wbytes + std::uint64_t(x_tokens) * k,
            std::uint64_t(x_tokens) * rows * 4ull);
        if (xq2) {
            grouped_gate_up_silu_i8_kernel<Type, NT, true, GeGLU, RPW>
                <<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    wg, wu, counts, offsets, n_experts, rows, k, xq, sx, sumq, xq2, sx2,
                    sumq2, x_tokens, x_row_ids, out_stride, out, ts.slot, ts.block_end);
        } else {
            grouped_gate_up_silu_i8_kernel<Type, NT, false, GeGLU, RPW>
                <<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    wg, wu, counts, offsets, n_experts, rows, k, xq, sx, sumq, nullptr,
                    nullptr, nullptr, x_tokens, x_row_ids, out_stride, out, ts.slot,
                    ts.block_end);
        }
        ::rocminfer::detail::trace_end_kernel();
    };
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else
        launch(std::integral_constant<int, 8>{});
}


template <std::uint32_t Type>
void launch_grouped_down_i8(const std::uint8_t* const* w, const int* counts,
                            const int* offsets, int n_experts, int rows, int k,
                            const std::int8_t* xq, const float* sx, const std::int32_t* sumq,
                            int max_count, float* out, int out_stride, hipStream_t stream,
                            const std::int8_t* xq2 = nullptr, const float* sx2 = nullptr,
                            const std::int32_t* sumq2 = nullptr) {
    const unsigned gx = static_cast<unsigned>((rows + 31) / 32);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(n_experts) * std::uint64_t(rows) * grouped_row_bytes<Type>(k);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "grouped_moe_down_i8_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes,
            std::uint64_t(max_count) * rows * 4ull);
        if (xq2) {
            grouped_down_i8_kernel<Type, NT, true><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, counts, offsets, n_experts, rows, k, xq, sx, sumq, xq2, sx2, sumq2, out,
                out_stride, ts.slot, ts.block_end);
        } else {
            grouped_down_i8_kernel<Type, NT, false><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, counts, offsets, n_experts, rows, k, xq, sx, sumq, nullptr, nullptr,
                nullptr, out, out_stride, ts.slot, ts.block_end);
        }
        ::rocminfer::detail::trace_end_kernel();
    };
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else
        launch(std::integral_constant<int, 8>{});
}


template <std::uint32_t Type, int NT, bool GeGLU, bool LoopTiles = false>
void launch_grouped_gate_up_tiled_i8(
    const std::uint8_t* const* wg, const std::uint8_t* const* wu, const int* counts,
    const int* slot_offsets, int n_experts, int rows, int k, const std::int8_t* xq,
    const float* sx, const std::int32_t* sumq, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const unsigned gz = static_cast<unsigned>((max_count + NT - 1) / NT);
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) *
        std::uint64_t(k / 256) *
        (Type == kIQ3_XXS ? 98ull
                          : (Type == kMXFP4 ? 136ull
                                            : ((Type == kQ4_0 || Type == kQ4_K) ? 144ull : 74ull))) *
        std::uint64_t(gz);
    const std::uint64_t out_bytes = std::uint64_t(max_count) * std::uint64_t(rows) * 4ull;
    const char* kname = GeGLU ? "grouped_moe_gate_up_geglu_i8_tiled_kernel"
                              : "grouped_moe_gate_up_silu_i8_tiled_kernel";
    constexpr std::size_t kStaticSmem =
        std::size_t(2 * 16 * 272) + std::size_t(2 * 16 * 17) * sizeof(float) +
        std::size_t(Type == kQ4_K ? 2 * 16 * 17 : 1) * sizeof(float) +
        std::size_t(NT * 272) + std::size_t(NT * 9) * sizeof(float) +
        std::size_t(Type == kQ4_K ? NT * 9 : 1) * sizeof(std::int32_t) +
        std::size_t(Type == kIQ2_XS ? 512 : 1) * sizeof(std::uint64_t) +
        std::size_t(Type == kIQ3_XXS ? 256 : 1) * sizeof(std::uint32_t) +
        std::size_t(Type == kIQ3_XXS ? 128 : 1) * sizeof(std::uint8_t) +
        std::size_t(NT) * sizeof(int);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        kname, gx, gy, gz, 256, 1, 1, static_cast<unsigned>(kStaticSmem), wbytes, out_bytes);
    grouped_gate_up_geglu_i8_tiled_kernel<Type, NT, LoopTiles, GeGLU>
        <<<dim3(gx, gy, gz), 256, 0, stream>>>(
            wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens,
            x_row_ids, out_stride, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <std::uint32_t Type, int NT, bool LoopTiles = false>
void launch_grouped_gate_up_geglu_tiled_i8(
    const std::uint8_t* const* wg, const std::uint8_t* const* wu, const int* counts,
    const int* slot_offsets, int n_experts, int rows, int k, const std::int8_t* xq,
    const float* sx, const std::int32_t* sumq, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream) {
    launch_grouped_gate_up_tiled_i8<Type, NT, true, LoopTiles>(
        wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count,
        x_row_ids, out_stride, out, stream);
}


template <std::uint32_t Type, int NT, bool LoopTiles = false>
void launch_grouped_down_tiled_i8(const std::uint8_t* const* w, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const std::int8_t* xq, const float* sx,
                                  const std::int32_t* sumq, int max_count, float* out,
                                  int out_stride, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const unsigned gz = static_cast<unsigned>((max_count + NT - 1) / NT);
    const std::uint64_t wbytes =
        std::uint64_t(n_experts) * std::uint64_t(rows) *
        std::uint64_t(k / 32) * (Type == kMXFP4 ? 17ull : 18ull) *
        std::uint64_t(gz);
    const std::uint64_t out_bytes = std::uint64_t(max_count) * std::uint64_t(rows) * 4ull;
    constexpr std::size_t kStaticSmem =
        std::size_t(64 * 272) + std::size_t(NT * 272) +
        std::size_t(64 * (Type == kQ6_K ? 16 : 9)) * sizeof(float) +
        std::size_t(Type == kQ4_K ? 64 * 9 : 1) * sizeof(float) +
        std::size_t(NT * 9) * sizeof(float) +
        std::size_t(Type == kQ4_K ? NT * 9 : 1) * sizeof(std::int32_t);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "grouped_moe_down_i8_tiled_kernel", gx, gy, gz, 256, 1, 1,
        static_cast<unsigned>(kStaticSmem), wbytes, out_bytes);
    grouped_down_i8_tiled_kernel<Type, NT, LoopTiles><<<dim3(gx, gy, gz), 256, 0, stream>>>(
        w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out,
        out_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


bool grouped_moe_gate_up_silu_i8_f32(std::uint32_t type, const void* const* gate_ptrs,
                                     const void* const* up_ptrs, const int* counts,
                                     const int* slot_offsets, int n_experts, int rows, int k,
                                     const std::int8_t* xq, const float* sx,
                                     const std::int32_t* sumq, int x_tokens, int max_count,
                                     const int* x_row_ids, int out_stride, float* out,
                                     hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    const auto& denv = ops_dispatch_env();
    if ((type == kIQ2_XS || type == kIQ3_XXS || type == kMXFP4 || type == kQ4_0 ||
         type == kQ4_K) &&
        (k & 255) == 0 && max_count > 8 && !denv.no_tiled_moe) {
        const int nt = denv.moe_nt_set
                           ? denv.moe_nt
                           : (max_count <= 16 ? 16 : (max_count <= 32 ? 32 : (max_count <= 48 ? 48 : 64)));
        auto go = [&](auto type_tag) {
            constexpr std::uint32_t Type = decltype(type_tag)::value;
            auto dispatch_nt = [&](auto nt_tag) {
                constexpr int N = decltype(nt_tag)::value;
                // LoopTiles=true: a fixed grid (gz from max_count=48/64) must still cover every
                // route tile when an expert receives more than NT routes.
                launch_grouped_gate_up_tiled_i8<Type, N, false, true>(
                    wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq,
                    x_tokens, max_count, x_row_ids, out_stride, out, stream);
            };
            if (nt <= 16) dispatch_nt(std::integral_constant<int, 16>{});
            else if (nt <= 32) dispatch_nt(std::integral_constant<int, 32>{});
            else if (nt <= 48) dispatch_nt(std::integral_constant<int, 48>{});
            else dispatch_nt(std::integral_constant<int, 64>{});
        };
        if (type == kIQ3_XXS)
            go(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
        else if (type == kMXFP4)
            go(std::integral_constant<std::uint32_t, kMXFP4>{});
        else if (type == kQ4_0)
            go(std::integral_constant<std::uint32_t, kQ4_0>{});
        else if (type == kQ4_K)
            go(std::integral_constant<std::uint32_t, kQ4_K>{});
        else
            go(std::integral_constant<std::uint32_t, kIQ2_XS>{});
        return true;
    }
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_0: launch_grouped_gate_up_i8<kQ4_0>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_K_NATIVE: launch_grouped_gate_up_i8<kQ4_K_NATIVE>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ3_S: launch_grouped_gate_up_i8<kIQ3_S>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_S: launch_grouped_gate_up_i8<kIQ2_S>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ4_XS: launch_grouped_gate_up_i8<kIQ4_XS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kMXFP4: launch_grouped_gate_up_i8<kMXFP4>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    default: return false;
    }
}


bool grouped_moe_gate_up_geglu_i8_f32(std::uint32_t type, const void* const* gate_ptrs,
                                      const void* const* up_ptrs, const int* counts,
                                      const int* slot_offsets, int n_experts, int rows, int k,
                                      const std::int8_t* xq, const float* sx,
                                      const std::int32_t* sumq, int x_tokens, int max_count,
                                      const int* x_row_ids, int out_stride, float* out,
                                      hipStream_t stream, bool loop_tiles) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    const auto& denv = ops_dispatch_env();
    if ((type == kIQ2_XS || type == kIQ3_XXS || type == kQ4_0 || type == kQ4_K) &&
        (k & 255) == 0 && max_count > 8 && !denv.no_tiled_moe) {
        const int nt = denv.moe_nt_set
                           ? denv.moe_nt
                           : (max_count <= 16 ? 16 : (max_count <= 32 ? 32 : (max_count <= 48 ? 48 : 64)));
        auto dispatch = [&](auto type_tag) {
            constexpr std::uint32_t Type = decltype(type_tag)::value;
            auto go = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                if (loop_tiles)
                    launch_grouped_gate_up_geglu_tiled_i8<Type, NT, true>(
                        wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq,
                        x_tokens, max_count, x_row_ids, out_stride, out, stream);
                else
                    launch_grouped_gate_up_geglu_tiled_i8<Type, NT, false>(
                        wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq,
                        x_tokens, max_count, x_row_ids, out_stride, out, stream);
            };
            if (nt <= 16) go(std::integral_constant<int, 16>{});
            else if (nt <= 32) go(std::integral_constant<int, 32>{});
            else if (nt <= 48) go(std::integral_constant<int, 48>{});
            else go(std::integral_constant<int, 64>{});
        };
        if (type == kIQ3_XXS)
            dispatch(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
        else if (type == kQ4_0)
            dispatch(std::integral_constant<std::uint32_t, kQ4_0>{});
        else if (type == kQ4_K)
            dispatch(std::integral_constant<std::uint32_t, kQ4_K>{});
        else
            dispatch(std::integral_constant<std::uint32_t, kIQ2_XS>{});
        return true;
    }
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_0: launch_grouped_gate_up_i8<kQ4_0, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ3_S: launch_grouped_gate_up_i8<kIQ3_S, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_S: launch_grouped_gate_up_i8<kIQ2_S, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ4_XS: launch_grouped_gate_up_i8<kIQ4_XS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kMXFP4: launch_grouped_gate_up_i8<kMXFP4, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    default: return false;
    }
}


bool grouped_moe_down_i8_f32(std::uint32_t type, const void* const* w_ptrs, const int* counts,
                             const int* slot_offsets, int n_experts, int rows, int k,
                             const std::int8_t* xq, const float* sx, const std::int32_t* sumq,
                             int max_count, float* out, int out_stride, hipStream_t stream,
                             bool loop_tiles) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || max_count <= 0 || (k & 31) != 0)
        return false;
    const auto* w = reinterpret_cast<const std::uint8_t* const*>(w_ptrs);
    const auto& denv = ops_dispatch_env();
    const bool tiled_ok =
        !denv.no_tiled_moe && max_count > 8 &&
        (type == kIQ4_NL || type == kMXFP4 || type == kQ4_0 ||
         ((type == kQ6_K || type == kQ4_K) && (k & 255) == 0));
    if (tiled_ok) {
        const int nt = denv.moe_nt_set
                           ? denv.moe_nt
                           : (max_count <= 16 ? 16 : (max_count <= 32 ? 32 : (max_count <= 48 ? 48 : 64)));
        auto go_type = [&](auto type_tag) {
            constexpr std::uint32_t Type = decltype(type_tag)::value;
            auto go = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                if (loop_tiles)
                    launch_grouped_down_tiled_i8<Type, NT, true>(
                        w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq,
                        max_count, out, out_stride, stream);
                else
                    launch_grouped_down_tiled_i8<Type, NT, false>(
                        w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq,
                        max_count, out, out_stride, stream);
            };
            if (nt <= 16) go(std::integral_constant<int, 16>{});
            else if (nt <= 32) go(std::integral_constant<int, 32>{});
            else if (nt <= 48) go(std::integral_constant<int, 48>{});
            else go(std::integral_constant<int, 64>{});
        };
        if (type == kMXFP4)
            go_type(std::integral_constant<std::uint32_t, kMXFP4>{});
        else if (type == kQ6_K)
            go_type(std::integral_constant<std::uint32_t, kQ6_K>{});
        else if (type == kQ4_0)
            go_type(std::integral_constant<std::uint32_t, kQ4_0>{});
        else if (type == kQ4_K)
            go_type(std::integral_constant<std::uint32_t, kQ4_K>{});
        else
            go_type(std::integral_constant<std::uint32_t, kIQ4_NL>{});
        return true;
    }
    switch (type) {
    case kQ8_0: launch_grouped_down_i8<kQ8_0>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ4_0: launch_grouped_down_i8<kQ4_0>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ4_K: launch_grouped_down_i8<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ4_K_NATIVE: launch_grouped_down_i8<kQ4_K_NATIVE>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ5_K: launch_grouped_down_i8<kQ5_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ6_K: launch_grouped_down_i8<kQ6_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ2_XXS: launch_grouped_down_i8<kIQ2_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ2_XS: launch_grouped_down_i8<kIQ2_XS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ3_XXS: launch_grouped_down_i8<kIQ3_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ3_S: launch_grouped_down_i8<kIQ3_S>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ2_S: launch_grouped_down_i8<kIQ2_S>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ4_NL: launch_grouped_down_i8<kIQ4_NL>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ4_XS: launch_grouped_down_i8<kIQ4_XS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kMXFP4: launch_grouped_down_i8<kMXFP4>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    default: return false;
    }
}


bool grouped_moe_gate_up_silu_i8_x2_f32(
    std::uint32_t type, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* counts, const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    if (max_count > 8 && !ops_dispatch_env().no_tiled_moe &&
        launch_grouped_gate_up_tiled_i8_x2(type, false, wg, wu, counts, slot_offsets,
                                           n_experts, rows, k, xq0, xq1, sx0, sx1,
                                           sumq0, sumq1, x_tokens, max_count, x_row_ids,
                                           out_stride, out, stream))
        return true;
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ4_0: launch_grouped_gate_up_i8<kQ4_0>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ3_S: launch_grouped_gate_up_i8<kIQ3_S>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_S: launch_grouped_gate_up_i8<kIQ2_S>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ4_XS: launch_grouped_gate_up_i8<kIQ4_XS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kMXFP4: launch_grouped_gate_up_i8<kMXFP4>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    default: return false;
    }
}


bool grouped_moe_gate_up_geglu_i8_x2_f32(
    std::uint32_t type, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* counts, const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    if (max_count > 8 && !ops_dispatch_env().no_tiled_moe &&
        launch_grouped_gate_up_tiled_i8_x2(type, true, wg, wu, counts, slot_offsets,
                                           n_experts, rows, k, xq0, xq1, sx0, sx1,
                                           sumq0, sumq1, x_tokens, max_count, x_row_ids,
                                           out_stride, out, stream))
        return true;
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ4_0: launch_grouped_gate_up_i8<kQ4_0, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ3_S: launch_grouped_gate_up_i8<kIQ3_S, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_S: launch_grouped_gate_up_i8<kIQ2_S, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ4_XS: launch_grouped_gate_up_i8<kIQ4_XS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kMXFP4: launch_grouped_gate_up_i8<kMXFP4, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    default: return false;
    }
}


bool grouped_moe_down_i8_x2_f32(
    std::uint32_t type, const void* const* w_ptrs, const int* counts, const int* slot_offsets,
    int n_experts, int rows, int k, const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1, const std::int32_t* sumq0,
    const std::int32_t* sumq1, int max_count, float* out, int out_stride,
    hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || max_count <= 0 || (k & 31) != 0)
        return false;
    const auto* w = reinterpret_cast<const std::uint8_t* const*>(w_ptrs);
    if (max_count > 8 && !ops_dispatch_env().no_tiled_moe &&
        launch_grouped_down_tiled_i8_x2(type, w, counts, slot_offsets, n_experts, rows,
                                        k, xq0, xq1, sx0, sx1, sumq0, sumq1, max_count,
                                        out, out_stride, stream))
        return true;
    switch (type) {
    case kQ8_0: launch_grouped_down_i8<kQ8_0>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kQ4_0: launch_grouped_down_i8<kQ4_0>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kQ4_K: launch_grouped_down_i8<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kQ5_K: launch_grouped_down_i8<kQ5_K>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kQ6_K: launch_grouped_down_i8<kQ6_K>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XXS: launch_grouped_down_i8<kIQ2_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XS: launch_grouped_down_i8<kIQ2_XS>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ3_XXS: launch_grouped_down_i8<kIQ3_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ3_S: launch_grouped_down_i8<kIQ3_S>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ2_S: launch_grouped_down_i8<kIQ2_S>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ4_NL: launch_grouped_down_i8<kIQ4_NL>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ4_XS: launch_grouped_down_i8<kIQ4_XS>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kMXFP4: launch_grouped_down_i8<kMXFP4>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    default: return false;
    }
}


void route_sigmoid_topk_f32(const float* logits, const float* bias, int tokens, int n_experts,
                            int top_k, bool normalize, float scale, std::int32_t* out_ids,
                            float* out_weights, hipStream_t stream) {
    if (tokens <= 0) return;
    if (n_experts > 512)
        throw std::invalid_argument("ggml::route_sigmoid_topk_f32: >512 experts not supported");
    const unsigned blocks = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "route_sigmoid_topk_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * n_experts * 8ull,
        std::uint64_t(tokens) * top_k * 8ull);
    route_sigmoid_topk_kernel<<<blocks, 256, 0, stream>>>(
        logits, bias, tokens, n_experts, top_k, normalize, scale, out_ids, out_weights, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void route_topk_f32(const float* logits, int tokens, int n_experts, int top_k, bool normalize,
                    std::int32_t* out_ids, float* out_weights, hipStream_t stream) {
    if (tokens <= 0) return;
    if (n_experts > 512)
        throw std::invalid_argument("ggml::route_topk_f32: >512 experts not supported");
    const unsigned blocks = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "route_topk_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * n_experts * 4ull,
        std::uint64_t(tokens) * top_k * 8ull);
    const int local = (n_experts + 31) / 32;
    if (local <= 1) {
        route_topk_kernel<1><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 2) {
        route_topk_kernel<2><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 4) {
        route_topk_kernel<4><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 8) {
        route_topk_kernel<8><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 10) {
        route_topk_kernel<10><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                          normalize, out_ids, out_weights,
                                                          ts.slot, ts.block_end);
    } else {
        route_topk_kernel<16><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                          normalize, out_ids, out_weights,
                                                          ts.slot, ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void moe_scatter_add_f32(float* dst, const float* src, const std::int32_t* token_ids,
                         const float* weights, int count, int width, hipStream_t stream) {
    if (count <= 0) return;
    const std::int64_t total = std::int64_t(count) * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_scatter_add_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    moe_scatter_add_kernel<<<blocks, 256, 0, stream>>>(dst, src, token_ids, weights, count,
                                                       width, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// 32-lane warp: one expert id per lane, atomic increment into the 32-bit histogram.
// Bounded to n_experts entries; launched as a single warp for 1-token decode and
// once per token-block for prefill chunks. No host sync.
__global__ void route_histogram_kernel(const std::int32_t* __restrict__ ids, int count,
                                       int n_experts, std::uint32_t* __restrict__ counts) {
    const int idx = int(blockIdx.x) * 32 + int(threadIdx.x);
    if (idx >= count) return;
    const int e = ids[idx];
    if (e >= 0 && e < n_experts) atomicAdd(&counts[e], 1u);
}


void route_histogram_i32(const std::int32_t* ids, int count, int n_experts,
                         std::uint32_t* counts, hipStream_t stream) {
    if (!ids || !counts || count <= 0 || n_experts <= 0) return;
    const unsigned blocks = static_cast<unsigned>((count + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "route_histogram_kernel", blocks, 1, 1, 32, 1, 1, 0,
        std::uint64_t(count) * 4ull, std::uint64_t(count) * 4ull);
    route_histogram_kernel<<<blocks, 32, 0, stream>>>(ids, count, n_experts, counts);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


} // namespace rocminfer::ops::ggml
