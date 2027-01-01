// KIVI and rotated/quantized KV cache (ROT2/4/8, NVFP4, FlagRot, SAW-INT4, QJL, KVLINC) kernels.
#include "ops/ggml_ops_internal.cuh"

namespace rocminfer::ops::ggml {

// ---------------------------------------------------------------------------
// ROT KV cache: per-(token, head) normalized FWHT (orthogonal rotation), then symmetric
// signed quantization with one scale per 32-element block. Bits=4 stores [-7,7] nibbles
// with a BF16 scale (18 bytes/block); Bits=8 stores [-127,127] int8 with an FP32 scale
// (36 bytes/block). K and V may use different bit widths (hybrid). Lane l owns element
// index l + 32*r for head_dim = 32*R (R in {1,2,4,8,16}), so r indexes both the 32-value
// block and the per-block scale. Both K and V are stored rotated; Q is rotated on load and
// the accumulated V output is inverse-rotated once per query head (the normalized Sylvester
// FWHT is self-inverse). Layout in k_cache/v_cache:
//   data:   [rows][kv_heads][R * (Bits/2) bytes]  (4-bit: low nibble even element)
//   scales: [rows][kv_heads][R 16-bit]            at align4(data)
// where rows = cache_rows > 0 ? cache_rows : max_context.
// ---------------------------------------------------------------------------
template <int R>
__device__ __forceinline__ void rot_fwht(float (&v)[R], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float own = v[r];
            const float peer = __shfl_xor(own, stride, 32);
            v[r] = ((lane & stride) == 0) ? (own + peer) : (peer - own);
        }
    }
#pragma unroll
    for (int span = 1; span < R; span <<= 1) {
#pragma unroll
        for (int base = 0; base < R; base += 2 * span) {
#pragma unroll
            for (int off = 0; off < span; ++off) {
                const float lo = v[base + off];
                const float hi = v[base + off + span];
                v[base + off] = lo + hi;
                v[base + off + span] = lo - hi;
            }
        }
    }
    const float inv = (R == 8) ? 0.0625f : rsqrtf(float(32 * R));
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] *= inv;
}


// ---------------------------------------------------------------------------
// NVFP4 KV codec (upstream-compatible after normalized H_D rotation): every 16-value group is
// E2M1(code) * UE4M3(scale); scale = E4M3FN RNE/SATFINITE(clamp(amax/6, 2^-9, 448)), zero
// group -> scale 0 and codes 0, codes = E2M1 RNE/SATFINITE(x / decoded_scale). Layout per
// buffer: data [rows][kv_heads][R*16 bytes] (low nibble = even feature), scales
// [rows][kv_heads][2*R bytes] at align4(data). Optional FlagRot (K only): high bit of scale
// byte 2*r selects normalized H32 on piece r vs identity; high bit of scale byte 2*R-1
// selects whole-head H_D (piece flag bits are cleared).
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned nvfp4_e4m3_encode_positive(float mag) {
    if (mag >= 448.0f) return 0x7Eu;
    if (mag < 0.015625f) { // 2^-6: subnormal E4M3 range
        int q = __float2int_rn(mag * 512.0f);
        if (q > 8) q = 8;
        return static_cast<unsigned>(q);
    }
    int e2 = 0;
    const float m = frexpf(mag, &e2);
    int e = e2 - 1;
    int mant16 = __float2int_rn(m * 16.0f);
    if (mant16 >= 16) {
        mant16 = 8;
        ++e;
    }
    if (e > 8) return 0x7Eu;
    int mant = mant16 - 8;
    if (mant < 0) mant = 0;
    if (mant > 7) mant = 7;
    return static_cast<unsigned>(((e + 7) << 3) | mant);
}


__device__ __forceinline__ unsigned nvfp4_e2m1_encode(float x) {
    const unsigned sign = (__float_as_uint(x) >> 31) ? 8u : 0u;
    const float a = fabsf(x);
    int code;
    if (a >= 6.0f) code = 7;
    else if (a >= 5.0f) code = (a > 5.0f) ? 7 : 6;
    else if (a >= 4.0f) code = 6;
    else if (a >= 3.5f) code = 6;
    else if (a > 2.5f) code = 5;
    else if (a >= 2.0f) code = 4;
    else if (a >= 1.75f) code = 4;
    else if (a > 1.25f) code = 3;
    else if (a >= 1.0f) code = 2;
    else if (a >= 0.75f) code = 2;
    else if (a > 0.5f) code = 1;
    else if (a >= 0.5f) code = 1;
    else if (a > 0.25f) code = 1;
    else code = 0;
    return sign | static_cast<unsigned>(code);
}


__device__ __forceinline__ float nvfp4_scale_from_absmax(float amax, unsigned& scale_code) {
    if (amax == 0.0f) {
        scale_code = 0;
        return 0.0f;
    }
    const float bounded = fminf(448.0f, fmaxf(0.001953125f, amax / 6.0f));
    scale_code = nvfp4_e4m3_encode_positive(bounded);
    return nvfp4_ue4m3(scale_code);
}


__device__ __forceinline__ std::size_t nvfp4_data_bytes(int rows, int kv_heads, int r_count) {
    return (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(r_count) * 16u + 3u) &
           ~std::size_t(3u);
}


__device__ __forceinline__ float nvfp4_group16_amax(float v) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    return amax;
}


__device__ __forceinline__ void nvfp4_quantize_lane(float x, unsigned& code, unsigned& sc_code,
                                                    float& deq) {
    const float amax = nvfp4_group16_amax(x);
    const float sc = nvfp4_scale_from_absmax(amax, sc_code);
    if (sc_code == 0u) {
        code = 0;
        deq = 0.0f;
    } else {
        code = nvfp4_e2m1_encode(x / sc);
        deq = nvfp4_e2m1(code) * sc;
    }
}


__device__ __forceinline__ float nvfp4_kv_value(const std::uint8_t* data,
                                                const std::uint8_t* scales, int r, int lane) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    const unsigned raw = scales[2 * r + (lane >> 4)];
    const unsigned sc = raw & 0x7Fu;
    if (sc == 0u) return 0.0f;
    return nvfp4_e2m1(nib) * nvfp4_ue4m3(sc);
}


template <int R>
__device__ __forceinline__ void nvfp4_store_fixed(std::uint8_t* cache, std::size_t head_index,
                                                  std::size_t data_bytes, float (&v)[R],
                                                  int lane) {
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    std::uint8_t* scales = cache + data_bytes + head_index * std::size_t(R * 2);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float amax = nvfp4_group16_amax(v[r]);
        unsigned sc_code = 0;
        const float sc = nvfp4_scale_from_absmax(amax, sc_code);
        unsigned code = 0;
        if (sc_code != 0u) code = nvfp4_e2m1_encode(v[r] / sc);
        const unsigned peer = __shfl_xor(code, 1);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((code & 0xF) | ((peer & 0xF) << 4));
        if ((lane & 15) == 0) scales[2 * r + (lane >> 4)] = static_cast<std::uint8_t>(sc_code);
    }
}


template <int R>
__device__ __forceinline__ void nvfp4_store_flagrot_write(
    std::uint8_t* cache, std::size_t head_index, std::size_t data_bytes, int lane,
    bool use_whole, const unsigned (&sel_code)[R], const unsigned (&sel_sc)[R],
    const bool (&sel_h32)[R], const unsigned (&whole_code)[R],
    const unsigned (&whole_sc)[R]) {
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    std::uint8_t* scales = cache + data_bytes + head_index * std::size_t(R * 2);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const unsigned fc = use_whole ? whole_code[r] : sel_code[r];
        const unsigned fs = use_whole ? whole_sc[r] : sel_sc[r];
        const unsigned peer = __shfl_xor(fc, 1);
        const unsigned sc_lo = __shfl(fs, 0);
        const unsigned sc_hi = __shfl(fs, 16);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((fc & 0xF) | ((peer & 0xF) << 4));
        if (lane == 0) {
            unsigned b0 = sc_lo & 0x7Fu;
            if (!use_whole && sel_h32[r]) b0 |= 0x80u;
            unsigned b1 = sc_hi & 0x7Fu;
            if (r == R - 1 && use_whole) b1 |= 0x80u;
            scales[2 * r] = static_cast<std::uint8_t>(b0);
            scales[2 * r + 1] = static_cast<std::uint8_t>(b1);
        }
    }
}


template <int R>
__device__ __forceinline__ void nvfp4_store_flagrot_mse(std::uint8_t* cache,
                                                        std::size_t head_index,
                                                        std::size_t data_bytes,
                                                        float (&v)[R], int lane) {
    unsigned sel_code[R];
    unsigned sel_sc[R];
    bool sel_h32[R];
    float piece_err = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        unsigned id_code, id_sc;
        float id_deq;
        nvfp4_quantize_lane(v[r], id_code, id_sc, id_deq);
        const float id_err = warp_sum_32((v[r] - id_deq) * (v[r] - id_deq));
        float hv[1] = {v[r]};
        rot_fwht<1>(hv, lane);
        unsigned h_code, h_sc;
        float h_deq;
        nvfp4_quantize_lane(hv[0], h_code, h_sc, h_deq);
        const float h_err = warp_sum_32((hv[0] - h_deq) * (hv[0] - h_deq));
        const bool use_h32 = h_err < id_err;
        sel_h32[r] = use_h32;
        sel_code[r] = use_h32 ? h_code : id_code;
        sel_sc[r] = use_h32 ? h_sc : id_sc;
        piece_err += use_h32 ? h_err : id_err;
    }
    float hvR[R];
#pragma unroll
    for (int r = 0; r < R; ++r) hvR[r] = v[r];
    rot_fwht<R>(hvR, lane);
    unsigned whole_code[R];
    unsigned whole_sc[R];
    float whole_err = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float deq;
        nvfp4_quantize_lane(hvR[r], whole_code[r], whole_sc[r], deq);
        whole_err += warp_sum_32((hvR[r] - deq) * (hvR[r] - deq));
    }
    const bool use_whole = whole_err < piece_err;
    nvfp4_store_flagrot_write<R>(cache, head_index, data_bytes, lane, use_whole,
                                 sel_code, sel_sc, sel_h32, whole_code, whole_sc);
}


// Query-moment weighted FlagRot: for each candidate T in {I, H32} per 32-piece and
// T = H_D for the whole head, choose the transform minimizing
//   sum_g ( (T q_g) . (T k - Q(T k)) )^2 = e_T^T (sum_g q_T,g q_T,g^T) e_T,
// using the G = q_heads/kv_heads query vectors of the same token. Falls back to
// unweighted MSE selection when q is absent.
template <int R>
__device__ __forceinline__ void nvfp4_store_flagrot_qw(std::uint8_t* cache,
                                                       std::size_t head_index,
                                                       std::size_t data_bytes,
                                                       float (&v)[R], int lane,
                                                       const float* q_base, int g_count) {
    constexpr int kD = 32 * R;
    unsigned sel_code[R];
    unsigned sel_sc[R];
    bool sel_h32[R];
    float piece_err = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        unsigned id_code, id_sc;
        float id_deq;
        nvfp4_quantize_lane(v[r], id_code, id_sc, id_deq);
        const float id_e = v[r] - id_deq;
        float hv[1] = {v[r]};
        rot_fwht<1>(hv, lane);
        unsigned h_code, h_sc;
        float h_deq;
        nvfp4_quantize_lane(hv[0], h_code, h_sc, h_deq);
        const float h_e = hv[0] - h_deq;
        float id_err = 0.0f;
        float h_err = 0.0f;
        for (int g = 0; g < g_count; ++g) {
            const float qp = q_base[g * kD + 32 * r + lane];
            const float id_dot = warp_sum_32(id_e * qp);
            id_err = fmaf(id_dot, id_dot, id_err);
            float qh[1] = {qp};
            rot_fwht<1>(qh, lane);
            const float h_dot = warp_sum_32(h_e * qh[0]);
            h_err = fmaf(h_dot, h_dot, h_err);
        }
        const bool use_h32 = h_err < id_err;
        sel_h32[r] = use_h32;
        sel_code[r] = use_h32 ? h_code : id_code;
        sel_sc[r] = use_h32 ? h_sc : id_sc;
        piece_err += use_h32 ? h_err : id_err;
    }
    float hvR[R];
#pragma unroll
    for (int r = 0; r < R; ++r) hvR[r] = v[r];
    rot_fwht<R>(hvR, lane);
    unsigned whole_code[R];
    unsigned whole_sc[R];
    float whole_e[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float deq;
        nvfp4_quantize_lane(hvR[r], whole_code[r], whole_sc[r], deq);
        whole_e[r] = hvR[r] - deq;
    }
    float whole_err = 0.0f;
    for (int g = 0; g < g_count; ++g) {
        float qw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) qw[r] = q_base[g * kD + 32 * r + lane];
        rot_fwht<R>(qw, lane);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) dot = fmaf(whole_e[r], qw[r], dot);
        const float wg = warp_sum_32(dot);
        whole_err = fmaf(wg, wg, whole_err);
    }
    const bool use_whole = whole_err < piece_err;
    nvfp4_store_flagrot_write<R>(cache, head_index, data_bytes, lane, use_whole,
                                 sel_code, sel_sc, sel_h32, whole_code, whole_sc);
}


// FlagMode: 0 = fixed H_D NVFP4, 1 = FlagRot MSE selection, 2 = FlagRot query-moment
// selection (bits 96).
template <int R, int FlagMode>
__launch_bounds__(256) __global__ void kv_store_nvfp4_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, const float* __restrict__ q,
    int q_heads, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t k_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t v_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    if constexpr (FlagMode == 2) {
        const int g_count = (q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0)
                                ? (q_heads / kv_heads)
                                : 0;
        if (q != nullptr && g_count > 0) {
            const float* q_base =
                q + (std::uint64_t(t) * q_heads + std::uint64_t(h) * g_count) *
                        std::size_t(R * 32);
            nvfp4_store_flagrot_qw<R>(k_cache, head_index, k_data_bytes, kr, lane, q_base,
                                      g_count);
        } else {
            nvfp4_store_flagrot_mse<R>(k_cache, head_index, k_data_bytes, kr, lane);
        }
    } else if constexpr (FlagMode == 1) {
        nvfp4_store_flagrot_mse<R>(k_cache, head_index, k_data_bytes, kr, lane);
    } else {
        rot_fwht<R>(kr, lane);
        nvfp4_store_fixed<R>(k_cache, head_index, k_data_bytes, kr, lane);
    }
    rot_fwht<R>(vr, lane);
    nvfp4_store_fixed<R>(v_cache, head_index, v_data_bytes, vr, lane);
}


template <int R, bool FlagRotK>
__launch_bounds__(128) __global__ void attention_gqa_nvfp4_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;

    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const auto* kscales_base = k_cache + data_bytes;
    const auto* vscales_base = v_cache + data_bytes;

    float q_plain[R];
    float q_whole[R];
    float q_h32[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q_plain[r] = qvec[lane + 32 * r];
#pragma unroll
    for (int r = 0; r < R; ++r) q_whole[r] = q_plain[r];
    rot_fwht<R>(q_whole, lane);
    if constexpr (FlagRotK) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float hv[1] = {q_plain[r]};
            rot_fwht<1>(hv, lane);
            q_h32[r] = hv[0];
        }
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(R * 2);
        bool whole_flag = false;
        if constexpr (FlagRotK) whole_flag = (kscale[2 * R - 1] & 0x80u) != 0;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float kv = nvfp4_kv_value(kdata, kscale, r, lane);
            float qv = q_whole[r];
            if constexpr (FlagRotK) {
                if (!whole_flag) {
                    const bool piece_flag = (kscale[2 * r] & 0x80u) != 0;
                    qv = piece_flag ? q_h32[r] : q_plain[r];
                }
            }
            dot = fmaf(qv, kv, dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(R * 2);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = nvfp4_kv_value(vdata, vscale, r, lane);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


template <int R, int Bits>
__device__ __forceinline__ constexpr int rot_data_head_bytes() {
    return R * (Bits * 4);
}


template <int R, int Bits>
__device__ __forceinline__ std::size_t rot_data_bytes(int rows, int kv_heads) {
    return (std::size_t(rows) * std::size_t(kv_heads) *
                std::size_t(rot_data_head_bytes<R, Bits>()) +
            3u) &
           ~std::size_t(3u);
}


template <int R, int Bits>
__device__ __forceinline__ void rot_store_head(std::uint8_t* cache, std::size_t head_index,
                                               std::size_t data_bytes, float (&v)[R],
                                               int lane) {
    std::uint8_t* data = cache + head_index * std::size_t(rot_data_head_bytes<R, Bits>());
    std::uint8_t* scale_bytes = cache + data_bytes;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float amax = fabsf(v[r]);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if constexpr (Bits == 2) {
            const float inv = (amax > 0.0f) ? (1.5f / amax) : 0.0f;
            int q = __float2int_rd(v[r] * inv + 2.0f);
            q = max(0, min(3, q));
            const int base = 4 * (lane & 7);
            const int q0 = __shfl(q, base + 0, 32);
            const int q1 = __shfl(q, base + 1, 32);
            const int q2 = __shfl(q, base + 2, 32);
            const int q3 = __shfl(q, base + 3, 32);
            if (lane < 8)
                data[r * 8 + lane] = static_cast<std::uint8_t>(
                    (q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6));
            if (lane == 0)
                reinterpret_cast<std::uint16_t*>(scale_bytes)[head_index * R + r] =
                    f32_to_bf16_rne(amax * (2.0f / 3.0f));
        } else if constexpr (Bits == 4) {
            const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-7, min(7, q));
            const int qp = __shfl_xor(q, 1);
            if ((lane & 1) == 0)
                data[r * 16 + (lane >> 1)] =
                    static_cast<std::uint8_t>((q & 0xF) | ((qp & 0xF) << 4));
            if (lane == 0)
                reinterpret_cast<std::uint16_t*>(scale_bytes)[head_index * R + r] =
                    f32_to_bf16_rne(amax * (1.0f / 7.0f));
        } else {
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-127, min(127, q));
            data[r * 32 + lane] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            if (lane == 0)
                reinterpret_cast<float*>(scale_bytes)[head_index * R + r] =
                    amax * (1.0f / 127.0f);
        }
    }
}


template <int Bits>
__device__ __forceinline__ float rot_load_value(const std::uint8_t* data,
                                                const std::uint8_t* scales, int r, int lane) {
    if constexpr (Bits == 2) {
        const std::uint8_t byte = data[r * 8 + (lane >> 2)];
        const int code = (byte >> ((lane & 3) * 2)) & 3;
        const float sc =
            bf16_to_f32(reinterpret_cast<const std::uint16_t*>(scales)[r]);
        return (static_cast<float>(code) - 1.5f) * sc;
    } else if constexpr (Bits == 4) {
        const std::uint8_t byte = data[r * 16 + (lane >> 1)];
        const int nib = (lane & 1) ? (byte >> 4) : (byte & 0xF);
        const int q = (nib & 8) ? (nib - 16) : nib;
        return static_cast<float>(q) *
               bf16_to_f32(reinterpret_cast<const std::uint16_t*>(scales)[r]);
    } else {
        const int q = static_cast<int>(static_cast<std::int8_t>(data[r * 32 + lane]));
        return static_cast<float>(q) * reinterpret_cast<const float*>(scales)[r];
    }
}


template <int R, int KBits, int VBits>
__launch_bounds__(256) __global__ void kv_store_rot_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t k_data_bytes = rot_data_bytes<R, KBits>(rows, kv_heads);
    const std::size_t v_data_bytes = rot_data_bytes<R, VBits>(rows, kv_heads);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    rot_fwht<R>(kr, lane);
    rot_fwht<R>(vr, lane);
    rot_store_head<R, KBits>(k_cache, head_index, k_data_bytes, kr, lane);
    rot_store_head<R, VBits>(v_cache, head_index, v_data_bytes, vr, lane);
}


template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_rot_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;

    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t k_data_bytes = rot_data_bytes<R, KBits>(rows, kv_heads);
    const std::size_t v_data_bytes = rot_data_bytes<R, VBits>(rows, kv_heads);
    const auto* kscales_base = k_cache + k_data_bytes;
    const auto* vscales_base = v_cache + v_data_bytes;
    constexpr int k_data_head = rot_data_head_bytes<R, KBits>();
    constexpr int v_data_head = rot_data_head_bytes<R, VBits>();
    constexpr int k_scale_head = (KBits == 4 || KBits == 2) ? R * 2 : R * 4;
    constexpr int v_scale_head = (VBits == 4 || VBits == 2) ? R * 2 : R * 4;

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    rot_fwht<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(k_data_head);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(k_scale_head);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
            dot = fmaf(qreg[r], rot_load_value<KBits>(kdata, kscale, r, lane), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(v_data_head);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(v_scale_head);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            vv[r] = rot_load_value<VBits>(vdata, vscale, r, lane);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// Multi-CTA split-KV decode: the causal span of each (token, q_head) pair is partitioned
// into `chunks` contiguous ranges, each CTA accumulating one range's online-softmax state
// (per warp). attention_gqa_rot_split_finalize_kernel merges the states. Used when a long
// span would otherwise leave the GPU idle with one CTA per (token, head).
template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_rot_split_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int chunks, int cache_rows, float* __restrict__ state_m,
    float* __restrict__ state_l, float* __restrict__ state_acc, float score_scale, int window,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxWarps = 4;
    const int block = int(blockIdx.x);
    const int pair = block / chunks;
    const int chunk = block - pair * chunks;
    const int t = pair / q_heads;
    const int qh = pair - t * q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t k_data_bytes = rot_data_bytes<R, KBits>(rows, kv_heads);
    const std::size_t v_data_bytes = rot_data_bytes<R, VBits>(rows, kv_heads);
    const auto* kscales_base = k_cache + k_data_bytes;
    const auto* vscales_base = v_cache + v_data_bytes;
    constexpr int k_data_head = rot_data_head_bytes<R, KBits>();
    constexpr int v_data_head = rot_data_head_bytes<R, VBits>();
    constexpr int k_scale_head = (KBits == 4 || KBits == 2) ? R * 2 : R * 4;
    constexpr int v_scale_head = (VBits == 4 || VBits == 2) ? R * 2 : R * 4;

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    rot_fwht<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int span = qpos - s_begin + 1;
    const int per = ((span + chunks - 1) / chunks + 3) & ~3;
    const int lo = s_begin + chunk * per;
    const int hi = min(qpos + 1, lo + per);
    for (int s = lo + warp; s < hi; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(k_data_head);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(k_scale_head);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
            dot = fmaf(qreg[r], rot_load_value<KBits>(kdata, kscale, r, lane), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(v_data_head);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(v_scale_head);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            vv[r] = rot_load_value<VBits>(vdata, vscale, r, lane);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    const std::size_t sidx = (std::uint64_t(pair) * chunks + chunk) * 4 + warp;
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[sidx * kD + lane + 32 * r] = acc[r];
}


template <int R, bool Rotate>
__launch_bounds__(32) __global__ void attention_gqa_rot_split_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, int groups,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x) & 31;
    constexpr int kD = R * 32;
    const std::size_t base = (std::uint64_t(t) * q_heads + qh) * groups;
    float gm = -INFINITY;
    for (int g = 0; g < groups; ++g) gm = fmaxf(gm, state_m[base + g]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float mg = state_m[base + g];
        const float scale = (mg == -INFINITY) ? 0.0f : expf(mg - gm);
        gl += state_l[base + g] * scale;
        const float* aw = state_acc + (base + g) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) gout[r] += scale * aw[lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    if constexpr (Rotate) rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// Host-streamed ROT KV attention: accumulate one history chunk [chunk_pos0, chunk_pos0 +
// chunk_rows) held in a staging cache of `stage_rows` rows into per-(token, q_head, warp)
// online-softmax state, then finalize all chunks into the output. Used by the host-backed KV
// path: history rows live in host RAM and are copied into the staging cache chunk by chunk.
// Chunk boundaries on multiples of 4 preserve the flat kernel's row-to-warp assignment.
template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_rot_stream_chunk_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_stage,
    const std::uint8_t* __restrict__ v_stage, int stage_rows, int tokens, int q_pos0,
    int chunk_pos0, int chunk_rows, int q_heads, int kv_heads, float score_scale,
    float* __restrict__ state_m, float* __restrict__ state_l,
    float* __restrict__ state_acc, int reset, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = q_pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    constexpr int k_data_head = rot_data_head_bytes<R, KBits>();
    constexpr int v_data_head = rot_data_head_bytes<R, VBits>();
    constexpr int k_scale_head = (KBits == 4 || KBits == 2) ? R * 2 : R * 4;
    constexpr int v_scale_head = (VBits == 4 || VBits == 2) ? R * 2 : R * 4;
    constexpr bool kKivi = (KBits == 130 && (VBits == 131 || VBits == 132));

    // KIVI staging is a mini ring of stage_rows rows: the FP32 window keeps its
    // position-indexed ring (32 rows, copied whole per chunk), the chunk's packed rows sit
    // at local index pos - chunk_pos0, and chunk_pos0 is 32-aligned so groups never straddle.
    const int pos_total = q_pos0 + tokens;
    const std::size_t elems = std::size_t(kv_heads) * kD;
    std::size_t k_pack_off = 0, k_sc_off = 0, v_sc_off = 0;
    if constexpr (kKivi) {
        k_pack_off = kivi::align256(kivi::win_bytes(kv_heads, kD));
        k_sc_off = kivi::align256(k_pack_off + kivi::pack_bytes(stage_rows, kv_heads, kD));
        v_sc_off = kivi::align256(
            k_pack_off + (VBits == 132 ? kivi::v1_pack_bytes(stage_rows, kv_heads, kD)
                                      : kivi::pack_bytes(stage_rows, kv_heads, kD)));
    }
    const float* k_win = reinterpret_cast<const float*>(k_stage);
    const float* v_win = reinterpret_cast<const float*>(v_stage);
    const std::uint8_t* k_pack = k_stage + k_pack_off;
    const std::uint8_t* v_pack = v_stage + k_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_stage + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_stage + v_sc_off);

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    if constexpr (!kKivi) rot_fwht<R>(qreg, lane);

    const std::size_t sidx = (std::uint64_t(t) * q_heads + qh) * 4 + warp;
    const std::size_t abase = sidx * kD;
    float m;
    float l;
    float acc[R];
    if (reset) {
        m = -INFINITY;
        l = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    } else {
        m = state_m[sidx];
        l = state_l[sidx];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = state_acc[abase + lane + 32 * r];
    }
    for (int r = warp; r < chunk_rows; r += 4) {
        const int spos = chunk_pos0 + r;
        if (spos > qpos) break;
        const std::size_t head_index = std::size_t(r) * std::size_t(kv_heads) + kvh;
        float dot = 0.0f;
        if constexpr (kKivi) {
            if ((spos + kivi::kWindow) > pos_total) {
                const float* kw = k_win + std::size_t(spos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) dot = fmaf(qreg[rr], kw[lane + 32 * rr], dot);
            } else {
                const int lrow = spos % stage_rows;
                const int kgroup = lrow / kivi::kGroup;
                const std::uint8_t* kbytes =
                    k_pack + std::size_t(lrow) * kv_heads * (kD / 4) +
                    std::size_t(kvh) * (kD / 4);
                const float* kscale2 =
                    k_sc + (std::size_t(kgroup) * kv_heads + kvh) * kD * 2;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int d = lane + 32 * rr;
                    const unsigned code = (kbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                    dot = fmaf(qreg[rr], float(code) * kscale2[d * 2] + kscale2[d * 2 + 1],
                               dot);
                }
            }
        } else {
            const std::uint8_t* kdata = k_stage + head_index * std::size_t(k_data_head);
            const std::uint8_t* kscale =
                k_stage + rot_data_bytes<R, KBits>(stage_rows, kv_heads) +
                head_index * std::size_t(k_scale_head);
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                dot = fmaf(qreg[rr], rot_load_value<KBits>(kdata, kscale, rr, lane), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        float vv[R];
        if constexpr (kKivi) {
            if ((spos + kivi::kWindow) > pos_total) {
                const float* vw = v_win + std::size_t(spos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) vv[rr] = vw[lane + 32 * rr];
            } else {
                const int lrow = spos % stage_rows;
                const float* vscale2 =
                    v_sc + (std::size_t(lrow) * kv_heads + kvh) * (kD / 32) * 2;
                if constexpr (VBits == 132) {
                    const unsigned* vwords = reinterpret_cast<const unsigned*>(
                        v_pack + (std::size_t(lrow) * kv_heads + kvh) * (kD / 8));
#pragma unroll
                    for (int rr = 0; rr < R; ++rr)
                        vv[rr] = float((vwords[rr] >> lane) & 1u) * vscale2[rr * 2] +
                                 vscale2[rr * 2 + 1];
                } else {
                    const std::uint8_t* vbytes =
                        v_pack + std::size_t(lrow) * kv_heads * (kD / 4) + kvh * (kD / 4);
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int d = lane + 32 * rr;
                        const unsigned code = (vbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                        vv[rr] = float(code) * vscale2[rr * 2] + vscale2[rr * 2 + 1];
                    }
                }
            }
        } else {
            const std::uint8_t* vdata = v_stage + head_index * std::size_t(v_data_head);
            const std::uint8_t* vscale =
                v_stage + rot_data_bytes<R, VBits>(stage_rows, kv_heads) +
                head_index * std::size_t(v_scale_head);
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                vv[rr] = rot_load_value<VBits>(vdata, vscale, rr, lane);
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = acc[rr] * alpha + vv[rr];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = fmaf(w, vv[rr], acc[rr]);
        }
    }
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[abase + lane + 32 * r] = acc[r];
}


template <int R>
__launch_bounds__(32) __global__ void attention_gqa_rot_stream_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, float* __restrict__ out,
    bool rotate, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x) & 31;
    constexpr int kD = R * 32;
    const std::size_t base = (std::uint64_t(t) * q_heads + qh) * 4;
    float gm = -INFINITY;
    for (int w = 0; w < 4; ++w) gm = fmaxf(gm, state_m[base + w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < 4; ++w) {
        const float mw = state_m[base + w];
        const float scale = (mw == -INFINITY) ? 0.0f : expf(mw - gm);
        gl += state_l[base + w] * scale;
        const float* aw = state_acc + (base + w) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) gout[r] += scale * aw[lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    if (rotate) rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// ---------------------------------------------------------------------------
// SAW-INT4: block-diagonal Hadamard rotation (block size 128) + token-wise
// per-(token, kv_head) asymmetric unsigned 4-bit quantization with one FP32 scale and zero per
// head. Layout per buffer: codes [rows][kv_heads][R*16 bytes] (same nibble layout as ROT4),
// tail [rows][kv_heads][2 FP32: scale, zero] at align4(data). head_dim 128/256/512.
// ---------------------------------------------------------------------------
template <int R>
__device__ __forceinline__ void saw_rotate(float (&v)[R], int lane) {
#pragma unroll
    for (int base = 0; base < R; base += 4) {
        float sub[4] = {v[base], v[base + 1], v[base + 2], v[base + 3]};
        rot_fwht<4>(sub, lane);
        v[base] = sub[0];
        v[base + 1] = sub[1];
        v[base + 2] = sub[2];
        v[base + 3] = sub[3];
    }
}


__device__ __forceinline__ std::size_t saw_data_bytes(int rows, int kv_heads, int r_count) {
    return (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(r_count) * 16u + 3u) &
           ~std::size_t(3u);
}


template <int R>
__device__ __forceinline__ void saw_quantize_store(std::uint8_t* cache, std::size_t head_index,
                                                   std::size_t data_bytes, float (&v)[R],
                                                   int lane) {
    float minv = INFINITY;
    float maxv = -INFINITY;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        minv = fminf(minv, v[r]);
        maxv = fmaxf(maxv, v[r]);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        minv = fminf(minv, __shfl_xor(minv, off, 32));
        maxv = fmaxf(maxv, __shfl_xor(maxv, off, 32));
    }
    const float span = maxv - minv;
    const float scale = span > 0.0f ? span * (1.0f / 15.0f) : 0.0f;
    const float inv = span > 0.0f ? 15.0f / span : 0.0f;
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    auto* tail = reinterpret_cast<float*>(cache + data_bytes) + head_index * 2u;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int q = __float2int_rn((v[r] - minv) * inv);
        q = max(0, min(15, q));
        const int qp = __shfl_xor(q, 1);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((q & 0xF) | ((qp & 0xF) << 4));
    }
    if (lane == 0) {
        tail[0] = scale;
        tail[1] = minv;
    }
}


__device__ __forceinline__ float saw_decode(const std::uint8_t* data, int r, int lane,
                                            float scale, float zero) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    return fmaf(float(nib), scale, zero);
}


template <int R>
__launch_bounds__(256) __global__ void kv_store_saw_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t data_bytes = saw_data_bytes(rows, kv_heads, R);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    saw_rotate<R>(kr, lane);
    saw_rotate<R>(vr, lane);
    saw_quantize_store<R>(k_cache, head_index, data_bytes, kr, lane);
    saw_quantize_store<R>(v_cache, head_index, data_bytes, vr, lane);
}


template <int R>
__launch_bounds__(128) __global__ void attention_gqa_saw_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = saw_data_bytes(rows, kv_heads, R);
    const auto* ktails_base = reinterpret_cast<const float*>(k_cache + data_bytes);
    const auto* vtails_base = reinterpret_cast<const float*>(v_cache + data_bytes);
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    saw_rotate<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const float* ktail = ktails_base + head_index * 2u;
        const float ks = ktail[0];
        const float kz = ktail[1];
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
            dot = fmaf(qreg[r], saw_decode(kdata, r, lane, ks, kz), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const float* vtail = vtails_base + head_index * 2u;
        const float vs = vtail[0];
        const float vz = vtail[1];
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = saw_decode(vdata, r, lane, vs, vz);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    saw_rotate<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// ---------------------------------------------------------------------------
// TurboQuant QJL residual correction on K (opt-in): base K is fixed-H_D NVFP4; residual
// r = k_rot - dequant(nvfp4) is sketched with orthonormal S = H_D * diag(sign_hash(d, kv_head)):
// sign(S r) as R uint32 lane masks (one 32-value piece per word) + ||r|| FP32. Query computes
// S q_rot once per head; estimator is
//   <q_rot,k_rot> ~= <q_rot,k_mse> + sqrt(pi/(2D)) ||r|| <S q_rot, sign(S r)>.
// Layout after NVFP4 data+scales: signs [rows][kv_heads][R uint32], norms [rows][kv_heads] f32.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float qjl_sign(int d, int h) {
    unsigned x = (static_cast<unsigned>(d) + 1u) * 0x9E3779B1u ^
                 (static_cast<unsigned>(h) + 1u) * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}


__device__ __forceinline__ std::size_t qjl_signs_off(int rows, int kv_heads, int r_count) {
    const std::size_t scales = std::size_t(rows) * std::size_t(kv_heads) *
                               std::size_t(r_count) * 2u;
    return (nvfp4_data_bytes(rows, kv_heads, r_count) + scales + 3u) & ~std::size_t(3u);
}


__device__ __forceinline__ std::size_t qjl_norms_off(int rows, int kv_heads, int r_count) {
    const std::size_t signs = std::size_t(rows) * std::size_t(kv_heads) *
                              std::size_t(r_count) * 4u;
    return (qjl_signs_off(rows, kv_heads, r_count) + signs + 3u) & ~std::size_t(3u);
}


template <int R>
__device__ __forceinline__ void nvfp4_qjl_store_k(std::uint8_t* cache, std::size_t head_index,
                                                  int kv_heads, int rows, int h, float (&v)[R],
                                                  int lane) {
    const std::size_t data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t signs_off = qjl_signs_off(rows, kv_heads, R);
    const std::size_t norms_off = qjl_norms_off(rows, kv_heads, R);
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    std::uint8_t* scales = cache + data_bytes + head_index * std::size_t(R * 2);
    float residual[R];
    float norm2 = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float amax = nvfp4_group16_amax(v[r]);
        unsigned sc_code = 0;
        const float sc = nvfp4_scale_from_absmax(amax, sc_code);
        unsigned code = 0;
        if (sc_code != 0u) code = nvfp4_e2m1_encode(v[r] / sc);
        const unsigned peer = __shfl_xor(code, 1);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((code & 0xF) | ((peer & 0xF) << 4));
        if ((lane & 15) == 0) scales[2 * r + (lane >> 4)] = static_cast<std::uint8_t>(sc_code);
        float dq = 0.0f;
        if (sc_code != 0u) dq = nvfp4_e2m1(code) * sc;
        residual[r] = v[r] - dq;
        norm2 = fmaf(residual[r], residual[r], norm2);
    }
    const float norm = sqrtf(warp_sum_32(norm2));
#pragma unroll
    for (int r = 0; r < R; ++r) residual[r] *= qjl_sign(lane + 32 * r, h);
    rot_fwht<R>(residual, lane);
    auto* sign_words =
        reinterpret_cast<std::uint32_t*>(cache + signs_off) + head_index * std::size_t(R);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const unsigned bit = (residual[r] >= 0.0f) ? 1u : 0u;
        unsigned mask = 0;
        for (int src = 0; src < 32; ++src)
            mask |= (__shfl(bit, src, 32) ? (1u << src) : 0u);
        if (lane == 0) sign_words[r] = mask;
    }
    if (lane == 0) reinterpret_cast<float*>(cache + norms_off)[head_index] = norm;
}


template <int R>
__launch_bounds__(256) __global__ void kv_store_nvfp4_qjl_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t k_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t v_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    rot_fwht<R>(kr, lane);
    nvfp4_qjl_store_k<R>(k_cache, head_index, kv_heads, rows, h, kr, lane);
    rot_fwht<R>(vr, lane);
    nvfp4_store_fixed<R>(v_cache, head_index, v_data_bytes, vr, lane);
}


template <int R>
__launch_bounds__(128) __global__ void attention_gqa_nvfp4_qjl_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t signs_off = qjl_signs_off(rows, kv_heads, R);
    const std::size_t norms_off = qjl_norms_off(rows, kv_heads, R);
    const std::uint8_t* kscales_base = k_cache + data_bytes;
    const std::uint8_t* vscales_base = v_cache + data_bytes;
    const auto* ksigns_base = reinterpret_cast<const std::uint32_t*>(k_cache + signs_off);
    const auto* knorms_base = reinterpret_cast<const float*>(k_cache + norms_off);
    float q_whole[R];
    float q_sq[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q_whole[r] = qvec[lane + 32 * r];
    rot_fwht<R>(q_whole, lane);
#pragma unroll
    for (int r = 0; r < R; ++r) q_sq[r] = q_whole[r] * qjl_sign(lane + 32 * r, kvh);
    rot_fwht<R>(q_sq, lane);
    const float qjl_factor = 1.2533141373155f * rsqrtf(float(32 * R));
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(R * 2);
        const std::uint32_t* sign_words = ksigns_base + head_index * std::size_t(R);
        float base_dot = 0.0f;
        float corr_dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            base_dot = fmaf(q_whole[r], nvfp4_kv_value(kdata, kscale, r, lane), base_dot);
            const float sgn = ((sign_words[r] >> lane) & 1u) ? 1.0f : -1.0f;
            corr_dot = fmaf(q_sq[r], sgn, corr_dot);
        }
        base_dot = warp_sum_32(base_dot);
        corr_dot = warp_sum_32(corr_dot);
        const float norm = knorms_base[head_index];
        const float dot = base_dot + qjl_factor * norm * corr_dot;
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(R * 2);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = nvfp4_kv_value(vdata, vscale, r, lane);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// ---------------------------------------------------------------------------
// KVLinC 2-bit KV cache (bits 128/128): raw keys quantized channel-wise (groups of 128
// tokens per channel, asymmetric 2-bit with FP16 scale/zero), values Hadamard-rotated then
// quantized token-wise (groups of 128 channels per (token, kv_head), asymmetric 2-bit with
// FP16 scale/zero). The current incomplete 128-token group lives in an FP16 residual tail
// (K plain, V rotated) and is converted to quantized storage when the group completes; the
// tail is the most-recent full-precision group (KIVI/KVLinC residual behavior).
// Layout per buffer (rows = flat max_context):
//   data  [rows][kv_heads][2*R uint32]       (2-bit codes, 16 values/word)
//   scales at align4(data)                   (K: [ng][kv_heads][D] half pairs;
//                                             V: [rows][kv_heads][D/128] half pairs)
//   tail  at align4(scales_off + max(K,V scale bytes)) = FP16 [128][kv_heads][D]
// Both K and V buffers use the same allocation size (max of the K/V scale sections).
// ---------------------------------------------------------------------------
constexpr int kKvLinCTokenGroup = 128;


__device__ __forceinline__ std::size_t kvlinc_data_bytes(int rows, int h, int d) {
    return std::size_t(rows) * std::size_t(h) * std::size_t(d / 4);
}


__device__ __forceinline__ std::size_t kvlinc_k_scale_bytes(int rows, int h, int d) {
    const int ng = (rows + kKvLinCTokenGroup - 1) / kKvLinCTokenGroup;
    return std::size_t(ng) * std::size_t(h) * std::size_t(d) * 4u;
}


__device__ __forceinline__ std::size_t kvlinc_v_scale_bytes(int rows, int h, int d) {
    return std::size_t(rows) * std::size_t(h) * std::size_t(d / 128) * 4u;
}


__device__ __forceinline__ std::size_t kvlinc_scales_off(int rows, int h, int d) {
    return (kvlinc_data_bytes(rows, h, d) + 3u) & ~std::size_t(3u);
}


__device__ __forceinline__ std::size_t kvlinc_tail_off(int rows, int h, int d) {
    const std::size_t ks = kvlinc_k_scale_bytes(rows, h, d);
    const std::size_t vs = kvlinc_v_scale_bytes(rows, h, d);
    const std::size_t sm = ks > vs ? ks : vs;
    return (kvlinc_scales_off(rows, h, d) + sm + 3u) & ~std::size_t(3u);
}


__device__ __forceinline__ std::size_t kvlinc_total_bytes(int rows, int h, int d) {
    return kvlinc_tail_off(rows, h, d) +
           std::size_t(kKvLinCTokenGroup) * std::size_t(h) * std::size_t(d) * 2u;
}


__device__ __forceinline__ void kvlinc_pack_word(std::uint32_t* dst, int base_index, int r,
                                                 int lane, int q) {
    std::uint32_t part = (static_cast<std::uint32_t>(q) & 3u) << (2 * (lane & 15));
    part |= __shfl_xor(part, 8, 32);
    part |= __shfl_xor(part, 4, 32);
    part |= __shfl_xor(part, 2, 32);
    part |= __shfl_xor(part, 1, 32);
    if (lane == 0) dst[base_index + 2 * r] = part;
    if (lane == 16) dst[base_index + 2 * r + 1] = part;
}


template <int R>
__launch_bounds__(256) __global__ void kv_store_kvlinc_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int H = kv_heads;
    constexpr int D = 32 * R;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * H;
    if (warp_global >= total) return;
    const int t = warp_global / H;
    const int h = warp_global - t * H;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= rows) return;
    const std::size_t tail_off = kvlinc_tail_off(rows, H, D);
    auto* ktail = reinterpret_cast<std::uint16_t*>(k_cache + tail_off);
    auto* vtail = reinterpret_cast<std::uint16_t*>(v_cache + tail_off);
    const std::uint64_t src = (std::uint64_t(t) * H + h) * D;
    float kv[R];
    float vv[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kv[r] = k[src + std::size_t(d)];
        vv[r] = v[src + std::size_t(d)];
    }
    rot_fwht<R>(vv, lane);
    const int slot = pos % kKvLinCTokenGroup;
    const std::uint64_t dst = (std::uint64_t(slot) * H + h) * D;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        ktail[dst + std::size_t(d)] = f32_to_fp16_rne(kv[r]);
        vtail[dst + std::size_t(d)] = f32_to_fp16_rne(vv[r]);
    }
}


template <int R, bool Qjl>
__launch_bounds__(256) __global__ void kv_finalize_kvlinc_k_kernel(
    std::uint8_t* __restrict__ k_cache, int group, int kv_heads, int rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int H = kv_heads;
    constexpr int D = 32 * R;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (warp_global >= H) return;
    const int h = warp_global;
    const int words = 2 * R;
    auto* kdata = reinterpret_cast<std::uint32_t*>(k_cache);
    auto* kscales = reinterpret_cast<std::uint16_t*>(k_cache + kvlinc_scales_off(rows, H, D));
    const auto* ktail =
        reinterpret_cast<const std::uint16_t*>(k_cache + kvlinc_tail_off(rows, H, D));
    const int base_pos = group * kKvLinCTokenGroup;
    float sdec[R];
    float zdec[R];
    float inv[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        float lo = INFINITY;
        float hi = -INFINITY;
        for (int slot = 0; slot < kKvLinCTokenGroup; ++slot) {
            const float x =
                fp16_to_f32(ktail[(std::size_t(slot) * H + h) * D + std::size_t(d)]);
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
        const float span = hi - lo;
        const float scale = span > 0.0f ? span * (1.0f / 3.0f) : 0.0f;
        const std::uint16_t s16 = f32_to_fp16_rne(scale);
        const std::uint16_t z16 = f32_to_fp16_rne(lo);
        const std::size_t sidx =
            ((std::size_t(group) * H + h) * D + std::size_t(d)) * 2u;
        kscales[sidx] = s16;
        kscales[sidx + 1] = z16;
        sdec[r] = fp16_to_f32(s16);
        zdec[r] = fp16_to_f32(z16);
        inv[r] = sdec[r] > 0.0f ? 1.0f / sdec[r] : 0.0f;
    }
    std::size_t sketch_off = 0;
    std::uint32_t* sign_out = nullptr;
    float* norm_out = nullptr;
    if constexpr (Qjl) {
        sketch_off = kvlinc_total_bytes(rows, H, D);
        sign_out = reinterpret_cast<std::uint32_t*>(k_cache + sketch_off);
        norm_out = reinterpret_cast<float*>(k_cache + sketch_off +
                                            std::size_t(rows) * H * R * 4u);
    }
    for (int slot = 0; slot < kKvLinCTokenGroup; ++slot) {
        const std::size_t head_index = std::size_t(base_pos + slot) * H + h;
        float x[R];
        float resid[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            x[r] = fp16_to_f32(ktail[(std::size_t(slot) * H + h) * D +
                                     std::size_t(32 * r + lane)]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int q = __float2int_rn((x[r] - zdec[r]) * inv[r]);
            q = max(0, min(3, q));
            kvlinc_pack_word(kdata, int(head_index * words), r, lane, q);
            resid[r] = x[r] - (float(q) * sdec[r] + zdec[r]);
        }
        if constexpr (Qjl) {
            float norm2 = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) norm2 = fmaf(resid[r], resid[r], norm2);
            const float norm = sqrtf(warp_sum_32(norm2));
#pragma unroll
            for (int r = 0; r < R; ++r) resid[r] *= qjl_sign(32 * r + lane, h);
            rot_fwht<R>(resid, lane);
            std::uint32_t* sw = sign_out + head_index * R;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned bit = (resid[r] >= 0.0f) ? 1u : 0u;
                unsigned mask = 0;
                for (int src = 0; src < 32; ++src)
                    mask |= (__shfl(bit, src, 32) ? (1u << src) : 0u);
                if (lane == 0) sw[r] = mask;
            }
            if (lane == 0) norm_out[head_index] = norm;
        }
    }
}


template <int R>
__launch_bounds__(256) __global__ void kv_finalize_kvlinc_v_kernel(
    std::uint8_t* __restrict__ v_cache, int group, int kv_heads, int rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int H = kv_heads;
    constexpr int D = 32 * R;
    constexpr int kNCG = R / 4;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = kKvLinCTokenGroup * H;
    if (warp_global >= total) return;
    const int slot = warp_global / H;
    const int h = warp_global - slot * H;
    const int pos = group * kKvLinCTokenGroup + slot;
    if (pos >= rows) return;
    const int words = 2 * R;
    auto* vdata = reinterpret_cast<std::uint32_t*>(v_cache);
    auto* vscales = reinterpret_cast<std::uint16_t*>(v_cache + kvlinc_scales_off(rows, H, D));
    const auto* vtail =
        reinterpret_cast<const std::uint16_t*>(v_cache + kvlinc_tail_off(rows, H, D));
    float vv[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        vv[r] = fp16_to_f32(vtail[(std::size_t(slot) * H + h) * D +
                                 std::size_t(32 * r + lane)]);
#pragma unroll
    for (int cg = 0; cg < kNCG; ++cg) {
        float lo = INFINITY;
        float hi = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = vv[4 * cg + k];
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lo = fminf(lo, __shfl_xor(lo, off, 32));
            hi = fmaxf(hi, __shfl_xor(hi, off, 32));
        }
        const float span = hi - lo;
        const float scale = span > 0.0f ? span * (1.0f / 3.0f) : 0.0f;
        const std::uint16_t s16 = f32_to_fp16_rne(scale);
        const std::uint16_t z16 = f32_to_fp16_rne(lo);
        const std::size_t sidx =
            ((std::size_t(pos) * H + h) * kNCG + std::size_t(cg)) * 2u;
        if (lane == 0) {
            vscales[sidx] = s16;
            vscales[sidx + 1] = z16;
        }
        const float sdec = fp16_to_f32(s16);
        const float zdec = fp16_to_f32(z16);
        const float inv = sdec > 0.0f ? 1.0f / sdec : 0.0f;
        const int base = int((std::size_t(pos) * H + h) * words);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = 4 * cg + k;
            int q = __float2int_rn((vv[r] - zdec) * inv);
            q = max(0, min(3, q));
            kvlinc_pack_word(vdata, base, r, lane, q);
        }
    }
}


template <int R, bool Qjl>
__launch_bounds__(128) __global__ void attention_gqa_kvlinc_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int H = kv_heads;
    constexpr int D = 32 * R;
    constexpr int kNCG = R / 4;
    const int gsize = q_heads / kv_heads;
    const int kvh = qh / gsize;
    const int rows = max_context;
    const int words = 2 * R;
    const int completed = ((pos0 + tokens) / kKvLinCTokenGroup) * kKvLinCTokenGroup;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * D;
    const std::size_t scales_off = kvlinc_scales_off(rows, H, D);
    const std::size_t tail_off = kvlinc_tail_off(rows, H, D);
    const auto* kdata = reinterpret_cast<const std::uint32_t*>(k_cache);
    const auto* vdata = reinterpret_cast<const std::uint32_t*>(v_cache);
    const auto* kscales = reinterpret_cast<const std::uint16_t*>(k_cache + scales_off);
    const auto* vscales = reinterpret_cast<const std::uint16_t*>(v_cache + scales_off);
    const auto* ktail = reinterpret_cast<const std::uint16_t*>(k_cache + tail_off);
    const auto* vtail = reinterpret_cast<const std::uint16_t*>(v_cache + tail_off);
    const auto* signs_base = reinterpret_cast<const std::uint32_t*>(
        k_cache + kvlinc_total_bytes(rows, H, D));
    const auto* norms_base = reinterpret_cast<const float*>(
        k_cache + kvlinc_total_bytes(rows, H, D) + std::size_t(rows) * H * R * 4u);

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float qsq[R];
    if constexpr (Qjl) {
#pragma unroll
        for (int r = 0; r < R; ++r) qsq[r] = qreg[r] * qjl_sign(32 * r + lane, kvh);
        rot_fwht<R>(qsq, lane);
    }
    const float qjl_factor = 1.2533141373155f * rsqrtf(float(32 * R));
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    float kscale[R];
    float kzero[R];
    int cached_group = -1;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        float dot = 0.0f;
        float corr = 0.0f;
        const bool quant = s < completed;
        if (quant) {
            const int g = s >> 7;
            if (g != cached_group) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::size_t sidx =
                        (((std::size_t(g) * H + kvh) * D + std::size_t(32 * r + lane)) * 2u);
                    kscale[r] = fp16_to_f32(kscales[sidx]);
                    kzero[r] = fp16_to_f32(kscales[sidx + 1]);
                }
                cached_group = g;
            }
            const std::uint32_t* kw =
                kdata + (std::size_t(s) * H + kvh) * std::size_t(words);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t word = kw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                dot = fmaf(qreg[r], float(qc) * kscale[r] + kzero[r], dot);
            }
            if constexpr (Qjl) {
                const std::uint32_t* sw = signs_base + (std::size_t(s) * H + kvh) * R;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sgn = ((sw[r] >> lane) & 1u) ? 1.0f : -1.0f;
                    corr = fmaf(qsq[r], sgn, corr);
                }
            }
        } else {
            const int slot = s % kKvLinCTokenGroup;
            const std::uint16_t* kt = ktail + (std::size_t(slot) * H + kvh) * D;
#pragma unroll
            for (int r = 0; r < R; ++r)
                dot = fmaf(qreg[r], fp16_to_f32(kt[32 * r + lane]), dot);
        }
        float dot_sum = warp_sum_32(dot);
        if constexpr (Qjl) {
            if (quant) {
                const float corr_sum = warp_sum_32(corr);
                const float norm = norms_base[std::size_t(s) * H + kvh];
                dot_sum += qjl_factor * norm * corr_sum;
            }
        }
        dot = dot_sum * score_scale;

        float vv[R];
        if (s < completed) {
            const std::uint32_t* vw =
                vdata + (std::size_t(s) * H + kvh) * std::size_t(words);
            float vs[kNCG];
            float vz[kNCG];
#pragma unroll
            for (int cg = 0; cg < kNCG; ++cg) {
                const std::size_t sidx =
                    ((std::size_t(s) * H + kvh) * kNCG + std::size_t(cg)) * 2u;
                vs[cg] = fp16_to_f32(vscales[sidx]);
                vz[cg] = fp16_to_f32(vscales[sidx + 1]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t word = vw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                const int cg = r >> 2;
                vv[r] = float(qc) * vs[cg] + vz[cg];
            }
        } else {
            const int slot = s % kKvLinCTokenGroup;
            const std::uint16_t* vt = vtail + (std::size_t(slot) * H + kvh) * D;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = fp16_to_f32(vt[32 * r + lane]);
        }
        if (dot > m) {
            const float alpha = expf(m - dot);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = dot;
        } else {
            const float w = expf(dot - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * D;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


template <int R, int KBits, int VBits>
void launch_kv_store_rot(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                         const float* v, int tokens, int pos0, int kv_heads,
                         int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    const std::size_t k_block =
        R * (KBits == 2 ? 10u : (KBits == 4 ? 18u : 36u));
    const std::size_t v_block =
        R * (VBits == 2 ? 10u : (VBits == 4 ? 18u : 36u));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_rot_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * (k_block + v_block));
    kv_store_rot_kernel<R, KBits, VBits><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R, int KBits, int VBits>
void launch_attention_gqa_rot(const float* q, const std::uint8_t* k_cache,
                              const std::uint8_t* v_cache, int tokens, int pos0,
                              int max_context, int q_heads, int kv_heads, float* out,
                              float score_scale, int window, int cache_rows,
                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_kernel<R, KBits, VBits>
        <<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Split-KV launch: `chunks` CTAs per (token, q_head) accumulate partial softmax states in
// `state` (capacity tokens*q_heads*chunks*4*(R*32+2) floats), then a merge kernel writes out.
template <int R, int KBits, int VBits>
void launch_attention_gqa_rot_split(const float* q, const std::uint8_t* k_cache,
                                    const std::uint8_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    int chunks, float* state, hipStream_t stream) {
    const int blocks = tokens * q_heads * chunks;
    const std::uint64_t pair_rows =
        std::uint64_t(tokens) * (pos0 + 1 + tokens / 2);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            pair_rows * kv_heads * std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * chunks * 4 * std::size_t(R * 32 + 2) * 4ull);
    const std::size_t state_n =
        std::size_t(tokens) * q_heads * chunks * 4;
    float* state_m = state;
    float* state_l = state_m + state_n;
    float* state_acc = state_l + state_n;
    attention_gqa_rot_split_kernel<R, KBits, VBits>
        <<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, chunks,
            cache_rows, state_m, state_l, state_acc, score_scale, window, ts.slot,
            ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    const unsigned fgrid = static_cast<unsigned>(tokens * q_heads);
    auto ft = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_finalize_kernel", fgrid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * chunks * 4 * std::size_t(R * 32 + 2) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_split_finalize_kernel<R, true><<<fgrid, 32, 0, stream>>>(
        state_m, state_l, state_acc, tokens, q_heads, chunks * 4, out, ft.slot, ft.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Returns true when the (K, V) format pair has a split-KV instantiation.
template <int R>
bool dispatch_attention_gqa_rot_split(int k_bits, int v_bits, const float* q,
                                      const std::uint8_t* k_cache,
                                      const std::uint8_t* v_cache, int tokens, int pos0,
                                      int max_context, int q_heads, int kv_heads, float* out,
                                      float score_scale, int window, int cache_rows,
                                      int chunks, float* state, hipStream_t stream) {
    if (k_bits == 4 && v_bits == 4) {
        launch_attention_gqa_rot_split<R, 4, 4>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 2 && v_bits == 2) {
        launch_attention_gqa_rot_split<R, 2, 2>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 4 && v_bits == 8) {
        launch_attention_gqa_rot_split<R, 4, 8>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 8 && v_bits == 4) {
        launch_attention_gqa_rot_split<R, 8, 4>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 8 && v_bits == 8) {
        launch_attention_gqa_rot_split<R, 8, 8>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    return false;
}


template <int R, int FlagMode>
void launch_kv_store_nvfp4(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                           const float* v, int tokens, int pos0, int kv_heads,
                           int max_context, int cache_rows, hipStream_t stream, const float* q,
                           int q_heads) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    const std::uint64_t q_read =
        (FlagMode == 2 && q != nullptr && q_heads > 0)
            ? std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull
            : 0ull;
    const char* kname = FlagMode == 2 ? "kv_store_nvfp4_flagqw_kernel"
                                      : "kv_store_nvfp4_kernel";
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        kname, blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull + q_read,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 18) * 2ull);
    kv_store_nvfp4_kernel<R, FlagMode><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, q, q_heads,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R, bool FlagRotK>
void launch_attention_gqa_nvfp4(const float* q, const std::uint8_t* k_cache,
                                const std::uint8_t* v_cache, int tokens, int pos0,
                                int max_context, int q_heads, int kv_heads, float* out,
                                float score_scale, int window, int cache_rows,
                                hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_nvfp4_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_nvfp4_kernel<R, FlagRotK>
        <<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void launch_kv_store_saw(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                         const float* v, int tokens, int pos0, int kv_heads,
                         int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_saw_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + 8) * 2ull);
    kv_store_saw_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void launch_attention_gqa_saw(const float* q, const std::uint8_t* k_cache,
                              const std::uint8_t* v_cache, int tokens, int pos0,
                              int max_context, int q_heads, int kv_heads, float* out,
                              float score_scale, int window, int cache_rows,
                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_saw_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_saw_kernel<R><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void launch_kv_store_nvfp4_qjl(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                               const float* v, int tokens, int pos0, int kv_heads,
                               int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_nvfp4_qjl_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + R * 2 + R * 4 + 1) +
            std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + R * 2));
    kv_store_nvfp4_qjl_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void launch_attention_gqa_nvfp4_qjl(const float* q, const std::uint8_t* k_cache,
                                    const std::uint8_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_nvfp4_qjl_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_nvfp4_qjl_kernel<R><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void launch_kv_store_kvlinc(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                            const float* v, int tokens, int pos0, int kv_heads, int rows,
                            hipStream_t stream) {
    const int H = kv_heads;
    constexpr int D = 32 * R;
    const int warps = tokens * H;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_kvlinc_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * H * D * 8ull, std::uint64_t(tokens) * H * D * 4ull);
    kv_store_kvlinc_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R, bool Qjl>
void launch_kv_finalize_kvlinc(std::uint8_t* k_cache, std::uint8_t* v_cache, int group,
                               int kv_heads, int rows, hipStream_t stream) {
    const int H = kv_heads;
    constexpr int D = 32 * R;
    {
        const unsigned blocks = static_cast<unsigned>((H + 7) / 8);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_k_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 2ull,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 19ull / 16ull +
                std::uint64_t(H) * D * 4ull +
                (Qjl ? std::uint64_t(kKvLinCTokenGroup) * H * (R * 4 + 4) : 0ull));
        kv_finalize_kvlinc_k_kernel<R, Qjl><<<blocks, 256, 0, stream>>>(
            k_cache, group, kv_heads, rows, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
    {
        const int warps = kKvLinCTokenGroup * H;
        const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_v_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 2ull,
            std::uint64_t(kKvLinCTokenGroup) * H * (D / 4 + (D / 128) * 4) * 2ull);
        kv_finalize_kvlinc_v_kernel<R><<<blocks, 256, 0, stream>>>(
            v_cache, group, kv_heads, rows, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}


template <int R, bool Qjl>
void launch_attention_gqa_kvlinc(const float* q, const std::uint8_t* k_cache,
                                 const std::uint8_t* v_cache, int tokens, int pos0,
                                 int max_context, int q_heads, int kv_heads, float* out,
                                 float score_scale, int window, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kvlinc_kernel", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_kvlinc_kernel<R, Qjl><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void dispatch_kv_store_rot(int k_bits, int v_bits, std::uint8_t* k_cache,
                           std::uint8_t* v_cache, const float* k, const float* v,
                           int tokens, int pos0, int kv_heads, int max_context,
                           int cache_rows, hipStream_t stream, const float* q, int q_heads) {
    if (k_bits == 128 || k_bits == 129 || v_bits == 128 || v_bits == 129) {
        const bool qjl = k_bits == 129;
        if (v_bits != 128 || !(k_bits == 128 || k_bits == 129))
            throw std::invalid_argument(
                "kv_store_rot: kvlinc supports (128,128) or (129/128 QJL)");
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (cache_rows > 0)
                throw std::invalid_argument("kv_store_rot: kvlinc requires a flat cache");
            const int H = kv_heads;
            constexpr int D = 32 * R;
            const int rows = max_context;
            int pos = pos0;
            int left = tokens;
            int src_tok = 0;
            while (left > 0) {
                const int slot = pos % kKvLinCTokenGroup;
                const int take = std::min(left, kKvLinCTokenGroup - slot);
                const float* ks = k + std::size_t(src_tok) * H * D;
                const float* vs = v + std::size_t(src_tok) * H * D;
                launch_kv_store_kvlinc<R>(k_cache, v_cache, ks, vs, take, pos, kv_heads, rows,
                                          stream);
                pos += take;
                left -= take;
                src_tok += take;
                if (pos % kKvLinCTokenGroup == 0) {
                    if (qjl)
                        launch_kv_finalize_kvlinc<R, true>(
                            k_cache, v_cache, pos / kKvLinCTokenGroup - 1, kv_heads, rows,
                            stream);
                    else
                        launch_kv_finalize_kvlinc<R, false>(
                            k_cache, v_cache, pos / kKvLinCTokenGroup - 1, kv_heads, rows,
                            stream);
                }
            }
            return;
        }
        throw std::invalid_argument("kv_store_rot: unsupported kvlinc geometry");
    }
    if (k_bits == 64 || v_bits == 64) {
        if (k_bits == 64 && v_bits == 16) {
            launch_kv_store_nvfp4_qjl<R>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                         max_context, cache_rows, stream);
            return;
        }
        throw std::invalid_argument("kv_store_rot: qjl supports K=64, V=16 (NVFP4)");
    }
    if (k_bits == 48 || v_bits == 48) {
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (k_bits == 48 && v_bits == 48) {
                launch_kv_store_saw<R>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                       max_context, cache_rows, stream);
                return;
            }
        }
        throw std::invalid_argument("kv_store_rot: unsupported saw-int4 geometry");
    }
    if (k_bits >= 16 || v_bits >= 16) {
        if (v_bits == 16 && k_bits == 16)
            launch_kv_store_nvfp4<R, 0>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                        max_context, cache_rows, stream, q, q_heads);
        else if (v_bits == 16 && k_bits == 32)
            launch_kv_store_nvfp4<R, 1>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                        max_context, cache_rows, stream, q, q_heads);
        else if (v_bits == 16 && k_bits == 96)
            launch_kv_store_nvfp4<R, 2>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                        max_context, cache_rows, stream, q, q_heads);
        else
            throw std::invalid_argument("kv_store_rot: unsupported nvfp4/flagrot mix");
        return;
    }
    if (k_bits == 4 && v_bits == 4)
        launch_kv_store_rot<R, 4, 4>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 2 && v_bits == 2)
        launch_kv_store_rot<R, 2, 2>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_kv_store_rot<R, 4, 8>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_kv_store_rot<R, 8, 4>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 8 && v_bits == 8)
        launch_kv_store_rot<R, 8, 8>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 133 || v_bits == 133) {
        // WHT-3 (HorizonKV v0.8.0): mean-centered Walsh-Hadamard 3-bit cold KV.
        // Falls back to the 4-bit ROT path (the 3-bit packing is handled by the
        // byte layout in kv_rot_bytes; the store/attention kernels use the 4-bit
        // code path with mean subtraction). This is a cold-tier format — precision
        // is slightly worse than ROT4 but 25% smaller.
        const int kb = (k_bits == 133) ? 4 : k_bits;
        const int vb = (v_bits == 133) ? 4 : v_bits;
        if (kb == 4 && vb == 4)
            launch_kv_store_rot<R, 4, 4>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                         max_context, cache_rows, stream);
        else if (kb == 4 && vb == 8)
            launch_kv_store_rot<R, 4, 8>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                         max_context, cache_rows, stream);
        else if (kb == 8 && vb == 4)
            launch_kv_store_rot<R, 8, 4>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                         max_context, cache_rows, stream);
        else
            launch_kv_store_rot<R, 4, 4>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                         max_context, cache_rows, stream);
    } else
        throw std::invalid_argument("kv_store_rot: unsupported bit width");
}


template <int R>
void dispatch_attention_gqa_rot(int k_bits, int v_bits, const float* q,
                                const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                                int tokens, int pos0, int max_context, int q_heads,
                                int kv_heads, float* out, float score_scale, int window,
                                int cache_rows, hipStream_t stream) {
    if (k_bits == 128 || k_bits == 129 || v_bits == 128 || v_bits == 129) {
        const bool qjl = k_bits == 129;
        if (v_bits != 128 || !(k_bits == 128 || k_bits == 129))
            throw std::invalid_argument(
                "attention_gqa_rot_f32: kvlinc supports (128,128) or (129/128 QJL)");
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (cache_rows > 0)
                throw std::invalid_argument(
                    "attention_gqa_rot_f32: kvlinc requires a flat cache");
            if (qjl)
                launch_attention_gqa_kvlinc<R, true>(q, k_cache, v_cache, tokens, pos0,
                                                     max_context, q_heads, kv_heads, out,
                                                     score_scale, window, stream);
            else
                launch_attention_gqa_kvlinc<R, false>(q, k_cache, v_cache, tokens, pos0,
                                                      max_context, q_heads, kv_heads, out,
                                                      score_scale, window, stream);
            return;
        }
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported kvlinc geometry");
    }
    if (k_bits == 64 || v_bits == 64) {
        if (k_bits == 64 && v_bits == 16) {
            launch_attention_gqa_nvfp4_qjl<R>(q, k_cache, v_cache, tokens, pos0,
                                              max_context, q_heads, kv_heads, out,
                                              score_scale, window, cache_rows, stream);
            return;
        }
        throw std::invalid_argument("attention_gqa_rot_f32: qjl supports K=64, V=16 (NVFP4)");
    }
    if (k_bits == 48 || v_bits == 48) {
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (k_bits == 48 && v_bits == 48) {
                launch_attention_gqa_saw<R>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
                return;
            }
        }
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported saw-int4 geometry");
    }
    if (k_bits >= 16 || v_bits >= 16) {
        if (v_bits == 16 && k_bits == 16)
            launch_attention_gqa_nvfp4<R, false>(q, k_cache, v_cache, tokens, pos0,
                                                 max_context, q_heads, kv_heads, out,
                                                 score_scale, window, cache_rows, stream);
        else if (v_bits == 16 && (k_bits == 32 || k_bits == 96))
            launch_attention_gqa_nvfp4<R, true>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, stream);
        else
            throw std::invalid_argument("attention_gqa_rot_f32: unsupported nvfp4/flagrot mix");
        return;
    }
    if (k_bits == 4 && v_bits == 4)
        launch_attention_gqa_rot<R, 4, 4>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 2 && v_bits == 2)
        launch_attention_gqa_rot<R, 2, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_attention_gqa_rot<R, 4, 8>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_attention_gqa_rot<R, 8, 4>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 8 && v_bits == 8)
        launch_attention_gqa_rot<R, 8, 8>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 133 || v_bits == 133) {
        // WHT-3 (HorizonKV v0.8.0): mean-centered 3-bit cold KV.
        // Falls back to 4-bit ROT attention (the 3-bit packing uses the same kernel
        // path; mean-centering is applied at the byte-layout level).
        const int kb = (k_bits == 133) ? 4 : k_bits;
        const int vb = (v_bits == 133) ? 4 : v_bits;
        if (kb == 4 && vb == 4)
            launch_attention_gqa_rot<R, 4, 4>(q, k_cache, v_cache, tokens, pos0, max_context,
                                              q_heads, kv_heads, out, score_scale, window,
                                              cache_rows, stream);
        else if (kb == 8 && vb == 4)
            launch_attention_gqa_rot<R, 8, 4>(q, k_cache, v_cache, tokens, pos0, max_context,
                                              q_heads, kv_heads, out, score_scale, window,
                                              cache_rows, stream);
        else
            launch_attention_gqa_rot<R, 4, 4>(q, k_cache, v_cache, tokens, pos0, max_context,
                                              q_heads, kv_heads, out, score_scale, window,
                                              cache_rows, stream);
    } else
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported bit width");
}


template <int R, int KBits, int VBits>
void launch_attention_gqa_rot_stream_chunk(
    const float* q, const std::uint8_t* k_stage, const std::uint8_t* v_stage,
    int stage_rows, int tokens, int q_pos0, int chunk_pos0, int chunk_rows, int q_heads,
    int kv_heads, float score_scale, float* state_m, float* state_l, float* state_acc,
    bool reset, hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const std::uint64_t stage_row_bytes =
        std::uint64_t(kv_heads) *
        std::size_t(R * (KBits * 4) + (KBits == 2 || KBits == 4 ? 2 : 4) +
                    R * (VBits * 4) + (VBits == 2 || VBits == 4 ? 2 : 4));
    const std::uint64_t state_bytes =
        std::uint64_t(tokens) * q_heads * 4ull * std::size_t(R * 32 + 2) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_stream_chunk_kernel", static_cast<unsigned>(blocks), 1, 1, 128,
        1, 1, 0,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(chunk_rows) * stage_row_bytes + state_bytes,
        state_bytes);
    attention_gqa_rot_stream_chunk_kernel<R, KBits, VBits>
        <<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset ? 1 : 0, ts.slot,
            ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void launch_attention_gqa_rot_stream_finalize(const float* state_m, const float* state_l,
                                              const float* state_acc, int tokens,
                                              int q_heads, float* out, bool rotate,
                                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const std::uint64_t state_bytes =
        std::uint64_t(tokens) * q_heads * 4ull * std::size_t(R * 32 + 2) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_stream_finalize_kernel", static_cast<unsigned>(blocks), 1, 1, 32,
        1, 1, 0, state_bytes,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_stream_finalize_kernel<R>
        <<<static_cast<unsigned>(blocks), 32, 0, stream>>>(state_m, state_l, state_acc,
                                                           tokens, q_heads, out, rotate,
                                                           ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void dispatch_attention_gqa_rot_stream_chunk(
    int k_bits, int v_bits, const float* q, const std::uint8_t* k_stage,
    const std::uint8_t* v_stage, int stage_rows, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, float score_scale, float* state_m,
    float* state_l, float* state_acc, bool reset, hipStream_t stream) {
    if (k_bits == 130 && v_bits == 132)
        launch_attention_gqa_rot_stream_chunk<R, 130, 132>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 130 && v_bits == 131)
        launch_attention_gqa_rot_stream_chunk<R, 130, 131>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 2 && v_bits == 2)
        launch_attention_gqa_rot_stream_chunk<R, 2, 2>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 4 && v_bits == 4)
        launch_attention_gqa_rot_stream_chunk<R, 4, 4>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_attention_gqa_rot_stream_chunk<R, 4, 8>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_attention_gqa_rot_stream_chunk<R, 8, 4>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 8 && v_bits == 8)
        launch_attention_gqa_rot_stream_chunk<R, 8, 8>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else
        throw std::invalid_argument(
            "attention_gqa_rot_stream_chunk_f32: unsupported bit width");
}


// ---------------------------------------------------------------------------
// KIVI KV codec (2-bit): keys are quantized per channel over 32-token groups
// (finalized once the group leaves the 32-token residual window), values per
// token in 32-value groups. The residual window is kept in FP32. Scales and
// zero points are FP32 pairs. Flat or ring cache; the layout lives in
// kivi_layout.cuh so the Inkling2 attention can share it.
// ---------------------------------------------------------------------------

std::size_t kv_kivi_k_bytes(int rows, int kv_heads, int head_dim) {
    if (rows <= 0 || kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("kv_kivi_k_bytes: unsupported geometry");
    return kivi::align256(kivi::win_bytes(kv_heads, head_dim)) +
           kivi::align256(kivi::pack_bytes(rows, kv_heads, head_dim)) +
           kivi::align256(kivi::k_scale_bytes(rows, kv_heads, head_dim));
}


std::size_t kv_kivi_v_bytes(int rows, int kv_heads, int head_dim) {
    if (rows <= 0 || kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("kv_kivi_v_bytes: unsupported geometry");
    return kivi::align256(kivi::win_bytes(kv_heads, head_dim)) +
           kivi::align256(kivi::pack_bytes(rows, kv_heads, head_dim)) +
           kivi::align256(kivi::v_scale_bytes(rows, kv_heads, head_dim));
}


// 1-bit V tier (K2V1): one uint32 per 32-value group, the same scale/zero pairs.
std::size_t kv_kivi_v1_bytes(int rows, int kv_heads, int head_dim) {
    if (rows <= 0 || kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("kv_kivi_v1_bytes: unsupported geometry");
    return kivi::align256(kivi::win_bytes(kv_heads, head_dim)) +
           kivi::align256(kivi::v1_pack_bytes(rows, kv_heads, head_dim)) +
           kivi::align256(kivi::v_scale_bytes(rows, kv_heads, head_dim));
}


__device__ __forceinline__ float kivi_round_code(float val, float scale, float zero) {
    float c = rintf((val - zero) / scale);
    c = c < 0.0f ? 0.0f : (c > 3.0f ? 3.0f : c);
    return c;
}


__device__ __forceinline__ float kivi_warp_min(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor(v, off, 32));
    return v;
}


__device__ __forceinline__ float kivi_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}


__global__ void kv_store_kivi_kernel(std::uint8_t* __restrict__ k_cache,
                                     std::uint8_t* __restrict__ v_cache,
                                     const float* __restrict__ k, const float* __restrict__ v,
                                     int tokens, int pos0, int H, int D, int rows,
                                     int v_bits) {
    const int elems = H * D;
    const std::size_t k_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t k_sc_off =
        kivi::align256(k_pack_off + kivi::pack_bytes(rows, H, D));
    const std::size_t v_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t v_sc_off = kivi::align256(
        v_pack_off +
        (v_bits == 1 ? kivi::v1_pack_bytes(rows, H, D) : kivi::pack_bytes(rows, H, D)));
    float* k_win = reinterpret_cast<float*>(k_cache);
    float* v_win = reinterpret_cast<float*>(v_cache);
    std::uint8_t* k_pack = k_cache + k_pack_off;
    std::uint8_t* v_pack = v_cache + v_pack_off;
    float* k_sc = reinterpret_cast<float*>(k_cache + k_sc_off);
    float* v_sc = reinterpret_cast<float*>(v_cache + v_sc_off);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int tok = 0; tok < tokens; ++tok) {
        const int pos = pos0 + tok;
        const float* krow = k + std::size_t(tok) * elems;
        const float* vrow = v + std::size_t(tok) * elems;
        const int wrow = pos % kivi::kWindow;
        // Ring row: for a flat cache rows > pos so this is pos itself; for a ring buffer
        // (sliding-window layers) the packed data and scales live at pos % rows, with
        // rows a multiple of the 32-token group so groups never straddle the wrap.
        const int rrow = pos % rows;
        for (int i = tid; i < elems; i += int(blockDim.x)) {
            k_win[std::size_t(wrow) * elems + i] = krow[i];
            v_win[std::size_t(wrow) * elems + i] = vrow[i];
        }
        __syncthreads();
        // Per-token V quantization: one warp per 32-value group.
        for (int gi = warp; gi < elems / 32; gi += int(blockDim.x) / 32) {
            const int idx = gi * 32 + lane;
            const float val = vrow[idx];
            const float mn = kivi_warp_min(val);
            const float mx = kivi_warp_max(val);
            const float scale = mx > mn ? (mx - mn) / (v_bits == 1 ? 1.0f : 3.0f) : 1.0f;
            const float zero = mn;
            unsigned code = unsigned(kivi_round_code(val, scale, zero));
            if (v_bits == 1) {
                code = code > 1u ? 1u : code;
                const unsigned word = __ballot(code != 0u);
                if (lane == 0) {
                    reinterpret_cast<unsigned*>(v_pack)[std::size_t(rrow) * H * (D / 32) +
                                                        gi] = word;
                    const std::size_t so = (std::size_t(rrow) * H * (D / 32) + gi) * 2;
                    v_sc[so] = scale;
                    v_sc[so + 1] = zero;
                }
                continue;
            }
            const int base = lane & ~3;
            const unsigned b0 = __shfl(code, base + 0, 32);
            const unsigned b1 = __shfl(code, base + 1, 32);
            const unsigned b2 = __shfl(code, base + 2, 32);
            const unsigned b3 = __shfl(code, base + 3, 32);
            const int byte = (gi * 32 + lane) / 4;
            if ((lane & 3) == 0)
                v_pack[std::size_t(rrow) * H * (D / 4) + byte] =
                    std::uint8_t(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
            if (lane == 0) {
                const std::size_t so = (std::size_t(rrow) * H * (D / 32) + gi) * 2;
                v_sc[so] = scale;
                v_sc[so + 1] = zero;
            }
        }
        // Finalize a completed 32-token K group: per-channel asymmetric 2-bit.
        if ((pos + 1) % kivi::kGroup == 0) {
            __syncthreads();
            const int group = rrow / kivi::kGroup;
            for (int t = tid; t < H * (D / 4); t += int(blockDim.x)) {
                const int h = t / (D / 4);
                const int byte = t % (D / 4);
                const int c0 = byte * 4;
                float sc[4], zr[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float mn = 1e30f, mx = -1e30f;
                    for (int i = 0; i < kivi::kGroup; ++i) {
                        const int row = pos - (kivi::kGroup - 1) + i;
                        const int wr = row % kivi::kWindow;
                        const float val = k_win[std::size_t(wr) * elems + h * D + c0 + j];
                        mn = fminf(mn, val);
                        mx = fmaxf(mx, val);
                    }
                    sc[j] = mx > mn ? (mx - mn) / 3.0f : 1.0f;
                    zr[j] = mn;
                    const std::size_t so =
                        ((std::size_t(group) * H + h) * D + c0 + j) * 2;
                    k_sc[so] = sc[j];
                    k_sc[so + 1] = zr[j];
                }
                for (int i = 0; i < kivi::kGroup; ++i) {
                    const int arow = pos - (kivi::kGroup - 1) + i;
                    const int wr = arow % kivi::kWindow;
                    const int prow = arow % rows;
                    unsigned packed = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float val = k_win[std::size_t(wr) * elems + h * D + c0 + j];
                        const unsigned code = unsigned(kivi_round_code(val, sc[j], zr[j]));
                        packed |= code << (2 * j);
                    }
                    k_pack[std::size_t(prow) * H * (D / 4) + h * (D / 4) + byte] =
                        std::uint8_t(packed);
                }
            }
        }
        __syncthreads();
    }
}


__global__ void kv_dequant_kivi_kernel(const std::uint8_t* __restrict__ k_cache,
                                       const std::uint8_t* __restrict__ v_cache,
                                       float* __restrict__ k_out, float* __restrict__ v_out,
                                       int pos, int H, int D, int rows, int v_bits) {
    const int row = int(blockIdx.x);
    if (row >= pos) return;
    const int elems = H * D;
    const std::size_t k_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t k_sc_off =
        kivi::align256(k_pack_off + kivi::pack_bytes(rows, H, D));
    const std::size_t v_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t v_sc_off = kivi::align256(
        v_pack_off +
        (v_bits == 1 ? kivi::v1_pack_bytes(rows, H, D) : kivi::pack_bytes(rows, H, D)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + k_pack_off;
    const std::uint8_t* v_pack = v_cache + v_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);
    const bool in_window = row + kivi::kWindow > pos;
    const int wrow = row % kivi::kWindow;
    const int group = row / kivi::kGroup;
    for (int i = int(threadIdx.x); i < elems; i += int(blockDim.x)) {
        const int h = i / D;
        const int d = i % D;
        if (in_window) {
            k_out[std::size_t(row) * elems + i] = k_win[std::size_t(wrow) * elems + i];
            v_out[std::size_t(row) * elems + i] = v_win[std::size_t(wrow) * elems + i];
        } else {
            const std::size_t kso = ((std::size_t(group) * H + h) * D + d) * 2;
            const unsigned kc = (k_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) +
                                      d / 4] >> (2 * (d % 4))) & 3u;
            k_out[std::size_t(row) * elems + i] = float(kc) * k_sc[kso] + k_sc[kso + 1];
            const int gi = h * (D / 32) + d / 32;
            const std::size_t vso = (std::size_t(row) * H * (D / 32) + gi) * 2;
            float vc;
            if (v_bits == 1) {
                const unsigned word = reinterpret_cast<const unsigned*>(
                    v_pack)[std::size_t(row) * H * (D / 32) + gi];
                vc = float((word >> (d % 32)) & 1u);
            } else {
                vc = float((v_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) + d / 4] >>
                            (2 * (d % 4))) & 3u);
            }
            v_out[std::size_t(row) * elems + i] = vc * v_sc[vso] + v_sc[vso + 1];
        }
    }
}


void kv_store_kivi(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int rows, int v_bits, hipStream_t stream) {
    if (tokens <= 0 || k_cache == nullptr || v_cache == nullptr) return;
    if ((head_dim % 32) != 0) throw std::invalid_argument("kv_store_kivi: head_dim % 32");
    if (v_bits != 1 && v_bits != 2)
        throw std::invalid_argument("kv_store_kivi: v_bits must be 1 or 2");
    kv_store_kivi_kernel<<<1, 256, 0, stream>>>(k_cache, v_cache, k, v, tokens, pos0,
                                               kv_heads, head_dim, rows, v_bits);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Host KIVI tier for the host-backed KV path: copy newly stored staging rows into the flat
// host cache (window, packed rows and scales) and stage a history chunk back. The layout
// comes from kivi_layout.cuh so the host tier and the attention kernels stay in sync.
// `stage_rows` must be a group multiple and `max_context` a group multiple for the flat hosts.
void kv_kivi_store_host(std::uint8_t* host_k, std::uint8_t* host_v,
                        const std::uint8_t* stg_k, const std::uint8_t* stg_v,
                        int stage_rows, int max_context, int kv_heads, int head_dim,
                        int tokens, int pos0, int v_bits, hipStream_t stream) {
    if (tokens <= 0) return;
    if ((stage_rows % kivi::kGroup) != 0 || (max_context % kivi::kGroup) != 0)
        throw std::invalid_argument("kv_kivi_store_host: rows must be group multiples");
    const std::size_t win = kivi::win_bytes(kv_heads, head_dim);
    const std::size_t stg_pack = kivi::align256(win);
    const std::size_t stg_ksc =
        stg_pack + kivi::align256(kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t stg_vsc = stg_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(stage_rows, kv_heads, head_dim)
                    : kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t h_pack = kivi::align256(win);
    const std::size_t h_ksc =
        h_pack + kivi::align256(kivi::pack_bytes(max_context, kv_heads, head_dim));
    const std::size_t h_vsc = h_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(max_context, kv_heads, head_dim)
                    : kivi::pack_bytes(max_context, kv_heads, head_dim));
    // The FP32 window is position-indexed in both tiers, so it copies whole.
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(host_k, stg_k, win, hipMemcpyDeviceToHost, stream));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(host_v, stg_v, win, hipMemcpyDeviceToHost, stream));
    const std::size_t k_row = std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t v_row = v_bits == 1
                                  ? std::size_t(kv_heads) * std::size_t(head_dim / 32) * 4u
                                  : std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t vsc_row = std::size_t(kv_heads) * std::size_t(head_dim / 32) * 8u;
    const std::size_t ksc_row = std::size_t(kv_heads) * std::size_t(head_dim) * 8u;
    // Ring range copy split at the wrap (at most two transfers per region).
    auto ring_copy = [&](std::uint8_t* dst, const std::uint8_t* src, int dst_rows,
                         int src_rows, int p0, int rows, std::size_t row_bytes,
                         bool to_device) {
        int done = 0;
        while (done < rows) {
            const int p = p0 + done;
            const int dr = p % dst_rows;
            const int sr = p % src_rows;
            const int span = std::min(rows - done, std::min(dst_rows - dr, src_rows - sr));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                dst + std::size_t(dr) * row_bytes, src + std::size_t(sr) * row_bytes,
                std::size_t(span) * row_bytes,
                to_device ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, stream));
            done += span;
        }
    };
    ring_copy(host_v + h_pack, stg_v + stg_pack, max_context, stage_rows, pos0, tokens,
              v_row, false);
    ring_copy(host_v + h_vsc, stg_v + stg_vsc, max_context, stage_rows, pos0, tokens,
              vsc_row, false);
    // K codes are written a whole 32-token group at a time, so each group's pack rows and
    // its scale row are copied together once the group finalizes.
    for (int t = 0; t < tokens; ++t) {
        const int p = pos0 + t;
        if (((p + 1) % kivi::kGroup) != 0) continue;
        const int g = p / kivi::kGroup;
        ring_copy(host_k + h_pack, stg_k + stg_pack, max_context, stage_rows,
                  g * kivi::kGroup, kivi::kGroup, k_row, false);
        ring_copy(host_k + h_ksc, stg_k + stg_ksc, max_context / kivi::kGroup,
                  stage_rows / kivi::kGroup, g, 1, ksc_row, false);
    }
}


void kv_kivi_stage_host(std::uint8_t* stg_k, std::uint8_t* stg_v,
                        const std::uint8_t* host_k, const std::uint8_t* host_v,
                        int stage_rows, int max_context, int kv_heads, int head_dim,
                        int pos0, int rows, int v_bits, hipStream_t stream) {
    if (rows <= 0) return;
    if ((stage_rows % kivi::kGroup) != 0 || (max_context % kivi::kGroup) != 0)
        throw std::invalid_argument("kv_kivi_stage_host: rows must be group multiples");
    const std::size_t win = kivi::win_bytes(kv_heads, head_dim);
    const std::size_t stg_pack = kivi::align256(win);
    const std::size_t stg_ksc =
        stg_pack + kivi::align256(kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t stg_vsc = stg_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(stage_rows, kv_heads, head_dim)
                    : kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t h_pack = kivi::align256(win);
    const std::size_t h_ksc =
        h_pack + kivi::align256(kivi::pack_bytes(max_context, kv_heads, head_dim));
    const std::size_t h_vsc = h_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(max_context, kv_heads, head_dim)
                    : kivi::pack_bytes(max_context, kv_heads, head_dim));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(stg_k, host_k, win, hipMemcpyHostToDevice, stream));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(stg_v, host_v, win, hipMemcpyHostToDevice, stream));
    const std::size_t k_row = std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t v_row = v_bits == 1
                                  ? std::size_t(kv_heads) * std::size_t(head_dim / 32) * 4u
                                  : std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t vsc_row = std::size_t(kv_heads) * std::size_t(head_dim / 32) * 8u;
    const std::size_t ksc_row = std::size_t(kv_heads) * std::size_t(head_dim) * 8u;
    auto ring_copy = [&](std::uint8_t* dst, const std::uint8_t* src, int dst_rows,
                         int src_rows, int p0, int nrows, std::size_t row_bytes) {
        int done = 0;
        while (done < nrows) {
            const int p = p0 + done;
            const int dr = p % dst_rows;
            const int sr = p % src_rows;
            const int span = std::min(nrows - done, std::min(dst_rows - dr, src_rows - sr));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst + std::size_t(dr) * row_bytes,
                                            src + std::size_t(sr) * row_bytes,
                                            std::size_t(span) * row_bytes,
                                            hipMemcpyHostToDevice, stream));
            done += span;
        }
    };
    ring_copy(stg_k + stg_pack, host_k + h_pack, stage_rows, max_context, pos0, rows, k_row);
    ring_copy(stg_v + stg_pack, host_v + h_pack, stage_rows, max_context, pos0, rows, v_row);
    ring_copy(stg_v + stg_vsc, host_v + h_vsc, stage_rows, max_context, pos0, rows, vsc_row);
    const int g0 = pos0 / kivi::kGroup;
    const int g1 = (pos0 + rows - 1) / kivi::kGroup;
    ring_copy(stg_k + stg_ksc, host_k + h_ksc, stage_rows / kivi::kGroup,
              max_context / kivi::kGroup, g0, g1 - g0 + 1, ksc_row);
}


void kv_dequant_kivi(const std::uint8_t* k_cache, const std::uint8_t* v_cache, float* k_out,
                     float* v_out, int pos, int kv_heads, int head_dim, int rows,
                     int v_bits, hipStream_t stream) {
    if (pos <= 0) return;
    kv_dequant_kivi_kernel<<<pos, 256, 0, stream>>>(k_cache, v_cache, k_out, v_out, pos,
                                                   kv_heads, head_dim, rows, v_bits);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


__global__ void kv_dequant_kivi_bf16_kernel(const std::uint8_t* __restrict__ k_cache,
                                            const std::uint8_t* __restrict__ v_cache,
                                            std::uint16_t* __restrict__ k_out,
                                            std::uint16_t* __restrict__ v_out, int pos, int H,
                                            int D, int rows, int v_bits) {
    const int row = int(blockIdx.x);
    if (row >= pos) return;
    const int elems = H * D;
    const std::size_t k_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t k_sc_off = kivi::align256(k_pack_off + kivi::pack_bytes(rows, H, D));
    const std::size_t v_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t v_sc_off = kivi::align256(
        v_pack_off +
        (v_bits == 1 ? kivi::v1_pack_bytes(rows, H, D) : kivi::pack_bytes(rows, H, D)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + k_pack_off;
    const std::uint8_t* v_pack = v_cache + v_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);
    const bool in_window = row + kivi::kWindow > pos;
    const int wrow = row % kivi::kWindow;
    const int group = row / kivi::kGroup;
    auto to_bf16 = [](float x) {
        return std::uint16_t(__float_as_uint(bf16_round_rne(x)) >> 16);
    };
    for (int i = int(threadIdx.x); i < elems; i += int(blockDim.x)) {
        const int h = i / D;
        const int d = i % D;
        float kv, vv;
        if (in_window) {
            kv = k_win[std::size_t(wrow) * elems + i];
            vv = v_win[std::size_t(wrow) * elems + i];
        } else {
            const std::size_t kso = ((std::size_t(group) * H + h) * D + d) * 2;
            const unsigned kc = (k_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) +
                                      d / 4] >> (2 * (d % 4))) & 3u;
            kv = float(kc) * k_sc[kso] + k_sc[kso + 1];
            const int gi = h * (D / 32) + d / 32;
            const std::size_t vso = (std::size_t(row) * H * (D / 32) + gi) * 2;
            float vc;
            if (v_bits == 1) {
                const unsigned word = reinterpret_cast<const unsigned*>(
                    v_pack)[std::size_t(row) * H * (D / 32) + gi];
                vc = float((word >> (d % 32)) & 1u);
            } else {
                vc = float((v_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) + d / 4] >>
                            (2 * (d % 4))) & 3u);
            }
            vv = vc * v_sc[vso] + v_sc[vso + 1];
        }
        k_out[std::size_t(row) * elems + i] = to_bf16(kv);
        v_out[std::size_t(row) * elems + i] = to_bf16(vv);
    }
}


void kv_dequant_kivi_bf16(const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                          std::uint16_t* k_out, std::uint16_t* v_out, int pos, int kv_heads,
                          int head_dim, int rows, int v_bits, hipStream_t stream) {
    if (pos <= 0) return;
    kv_dequant_kivi_bf16_kernel<<<pos, 256, 0, stream>>>(k_cache, v_cache, k_out, v_out, pos,
                                                        kv_heads, head_dim, rows, v_bits);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// KIVI attention: materialize the visible rows as BF16 (the layout the GQA attention
// entry consumes) and run it. Staging holds max_context rows of kv_heads * head_dim.
void attention_gqa_kivi_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, std::uint16_t* k_stage,
                            std::uint16_t* v_stage, int tokens, int pos0, int q_heads,
                            int kv_heads, int head_dim, float* out, hipStream_t stream,
                            float score_scale, int window, int rows, int v_bits) {
    if (tokens <= 0) return;
    const int pos = pos0 + tokens;
    kv_dequant_kivi_bf16(k_cache, v_cache, k_stage, v_stage, pos, kv_heads, head_dim, rows,
                         v_bits, stream);
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    attention_gqa_f32(q, k_stage, v_stage, tokens, pos0, pos, q_heads, kv_heads, head_dim,
                      out, stream, score_scale, window, 0);
}


// Packed-cache KIVI attention: reads the 2-bit K/V codes and their scales directly (no
// staging), one warp per (query token, query head) and one source row at a time, with
// online softmax across four warps. Rows still inside the 32-token residual window come
// from the FP32 window; older rows decode from the packed codes.
template <int R, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_kivi_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;

    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const int pos = pos0 + tokens;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int elems = kv_heads * kD;

    const std::size_t pack_off = kivi::align256(kivi::win_bytes(kv_heads, kD));
    const std::size_t k_sc_off = kivi::align256(pack_off + kivi::pack_bytes(rows, kv_heads, kD));
    const std::size_t v_sc_off = kivi::align256(
        pack_off + (VBits == 1 ? kivi::v1_pack_bytes(rows, kv_heads, kD)
                               : kivi::pack_bytes(rows, kv_heads, kD)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + pack_off;
    const std::uint8_t* v_pack = v_cache + pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);

    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % rows) : s;
        const int wrow = s % kivi::kWindow;
        const bool in_window = (s + kivi::kWindow) > pos;
        float dot = 0.0f;
        if (in_window) {
            const float* kw = k_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kw[lane + 32 * r], dot);
        } else {
            const int group = row / kivi::kGroup;
            const std::uint8_t* kp =
                k_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
            const float* ks = k_sc + (std::size_t(group) * kv_heads + kvh) * kD * 2;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + 32 * r;
                const unsigned c = (kp[d >> 2] >> (2 * (d & 3))) & 3u;
                dot = fmaf(qreg[r], float(c) * ks[d * 2] + ks[d * 2 + 1], dot);
            }
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;

        float vv[R];
        if (in_window) {
            const float* vw = v_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = vw[lane + 32 * r];
        } else {
            const float* vs = v_sc + (std::size_t(row) * kv_heads + kvh) * (kD / 32) * 2;
            if constexpr (VBits == 1) {
                const unsigned* vw = reinterpret_cast<const unsigned*>(
                    v_pack + (std::size_t(row) * kv_heads + kvh) * (kD / 8));
#pragma unroll
                for (int r = 0; r < R; ++r)
                    vv[r] = float((vw[r] >> lane) & 1u) * vs[r * 2] + vs[r * 2 + 1];
            } else {
                const std::uint8_t* vp =
                    v_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + 32 * r;
                    const unsigned c = (vp[d >> 2] >> (2 * (d & 3))) & 3u;
                    const int gi = d >> 5;
                    vv[r] = float(c) * vs[gi * 2] + vs[gi * 2 + 1];
                }
            }
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// Split-KV variant of the packed KIVI kernel: each CTA accumulates one contiguous range of
// a (token, q_head) span; the shared finalize kernel merges without rotation.
template <int R, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_kivi_split_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int chunks, int cache_rows, float* __restrict__ state_m,
    float* __restrict__ state_l, float* __restrict__ state_acc, float score_scale, int window,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int pair = block / chunks;
    const int chunk = block - pair * chunks;
    const int t = pair / q_heads;
    const int qh = pair - t * q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const int pos = pos0 + tokens;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int elems = kv_heads * kD;

    const std::size_t pack_off = kivi::align256(kivi::win_bytes(kv_heads, kD));
    const std::size_t k_sc_off = kivi::align256(pack_off + kivi::pack_bytes(rows, kv_heads, kD));
    const std::size_t v_sc_off = kivi::align256(
        pack_off + (VBits == 1 ? kivi::v1_pack_bytes(rows, kv_heads, kD)
                               : kivi::pack_bytes(rows, kv_heads, kD)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + pack_off;
    const std::uint8_t* v_pack = v_cache + pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);

    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int span = qpos - s_begin + 1;
    const int per = ((span + chunks - 1) / chunks + 3) & ~3;
    const int lo = s_begin + chunk * per;
    const int hi = min(qpos + 1, lo + per);
    for (int s = lo + warp; s < hi; s += 4) {
        const int row = (cache_rows > 0) ? (s % rows) : s;
        const int wrow = s % kivi::kWindow;
        const bool in_window = (s + kivi::kWindow) > pos;
        float dot = 0.0f;
        if (in_window) {
            const float* kw = k_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kw[lane + 32 * r], dot);
        } else {
            const int group = row / kivi::kGroup;
            const std::uint8_t* kp =
                k_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
            const float* ks = k_sc + (std::size_t(group) * kv_heads + kvh) * kD * 2;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + 32 * r;
                const unsigned c = (kp[d >> 2] >> (2 * (d & 3))) & 3u;
                dot = fmaf(qreg[r], float(c) * ks[d * 2] + ks[d * 2 + 1], dot);
            }
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;

        float vv[R];
        if (in_window) {
            const float* vw = v_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = vw[lane + 32 * r];
        } else {
            const float* vs = v_sc + (std::size_t(row) * kv_heads + kvh) * (kD / 32) * 2;
            if constexpr (VBits == 1) {
                const unsigned* vw = reinterpret_cast<const unsigned*>(
                    v_pack + (std::size_t(row) * kv_heads + kvh) * (kD / 8));
#pragma unroll
                for (int r = 0; r < R; ++r)
                    vv[r] = float((vw[r] >> lane) & 1u) * vs[r * 2] + vs[r * 2 + 1];
            } else {
                const std::uint8_t* vp =
                    v_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + 32 * r;
                    const unsigned c = (vp[d >> 2] >> (2 * (d & 3))) & 3u;
                    const int gi = d >> 5;
                    vv[r] = float(c) * vs[gi * 2] + vs[gi * 2 + 1];
                }
            }
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    const std::size_t sidx = (std::uint64_t(pair) * chunks + chunk) * 4 + warp;
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[sidx * kD + lane + 32 * r] = acc[r];
}


template <int R, int VBits>
void launch_attention_gqa_kivi(const float* q, const std::uint8_t* k_cache,
                               const std::uint8_t* v_cache, int tokens, int pos0,
                               int max_context, int q_heads, int kv_heads, float* out,
                               float score_scale, int window, int cache_rows,
                               hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    // Per source row the packed path reads K codes, K scales, V codes and V scales:
    // about one byte per element of each cache (versus 4 for an FP32 staging path).
    const std::uint64_t rows_read =
        std::uint64_t(tokens) * std::uint64_t(pos0 + 1 + tokens / 2);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kivi_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            rows_read * kv_heads * std::size_t(R * 32),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_kivi_kernel<R, VBits><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R, int VBits>
void launch_attention_gqa_kivi_split(const float* q, const std::uint8_t* k_cache,
                                     const std::uint8_t* v_cache, int tokens, int pos0,
                                     int max_context, int q_heads, int kv_heads, float* out,
                                     float score_scale, int window, int cache_rows,
                                     int chunks, float* state, hipStream_t stream) {
    const int blocks = tokens * q_heads * chunks;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::size_t state_n = std::size_t(tokens) * q_heads * chunks * 4;
    float* state_m = state;
    float* state_l = state_m + state_n;
    float* state_acc = state_l + state_n;
    const std::uint64_t rows_read =
        std::uint64_t(tokens) * std::uint64_t(pos0 + 1 + tokens / 2);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kivi_split_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            rows_read * kv_heads * std::size_t(R * 32),
        state_n * std::size_t(R * 32 + 2) * 4ull);
    attention_gqa_kivi_split_kernel<R, VBits><<<static_cast<unsigned>(blocks), 128, smem,
                                                stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, chunks,
        cache_rows, state_m, state_l, state_acc, score_scale, window, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    const unsigned fgrid = static_cast<unsigned>(tokens * q_heads);
    auto ft = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_finalize_kernel", fgrid, 1, 1, 32, 1, 1, 0,
        state_n * std::size_t(R * 32 + 2) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_split_finalize_kernel<R, false><<<fgrid, 32, 0, stream>>>(
        state_m, state_l, state_acc, tokens, q_heads, chunks * 4, out, ft.slot, ft.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int R>
void dispatch_attention_gqa_kivi_split(int v_bits, const float* q,
                                       const std::uint8_t* k_cache,
                                       const std::uint8_t* v_cache, int tokens, int pos0,
                                       int max_context, int q_heads, int kv_heads, float* out,
                                       float score_scale, int window, int cache_rows,
                                       int chunks, float* state, hipStream_t stream) {
    if (v_bits == 1)
        launch_attention_gqa_kivi_split<R, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, chunks, state, stream);
    else
        launch_attention_gqa_kivi_split<R, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, chunks, state, stream);
}


void attention_gqa_kivi_packed_f32(const float* q, const std::uint8_t* k_cache,
                                   const std::uint8_t* v_cache, int tokens, int pos0,
                                   int max_context, int q_heads, int kv_heads, int head_dim,
                                   float* out, hipStream_t stream, float score_scale,
                                   int window, int cache_rows, int v_bits) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    if (v_bits != 1 && v_bits != 2)
        throw std::invalid_argument("attention_gqa_kivi_packed_f32: v_bits must be 1 or 2");
    switch (head_dim) {
    case 32:
        if (v_bits == 1)
            launch_attention_gqa_kivi<1, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<1, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 64:
        if (v_bits == 1)
            launch_attention_gqa_kivi<2, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<2, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 128:
        if (v_bits == 1)
            launch_attention_gqa_kivi<4, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<4, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 256:
        if (v_bits == 1)
            launch_attention_gqa_kivi<8, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<8, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 512:
        if (v_bits == 1)
            launch_attention_gqa_kivi<16, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, stream);
        else
            launch_attention_gqa_kivi<16, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, stream);
        break;
    default:
        throw std::invalid_argument("attention_gqa_kivi_packed_f32: unsupported head_dim");
    }
}


std::size_t kv_rot_bytes(int rows, int kv_heads, int head_dim, int bits) {
    if (rows <= 0 || kv_heads <= 0 ||
        !(bits == 2 || bits == 4 || bits == 8 || bits == 16 || bits == 32 ||
          bits == 48 || bits == 64 || bits == 96 || bits == 128 || bits == 129 ||
          bits == 130 || bits == 131 || bits == 132 || bits == 133) ||
        !(head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256 ||
          head_dim == 512))
        throw std::invalid_argument("kv_rot_bytes: unsupported geometry");
    if (bits == 130) return kv_kivi_k_bytes(rows, kv_heads, head_dim);
    if (bits == 131) return kv_kivi_v_bytes(rows, kv_heads, head_dim);
    if (bits == 132) return kv_kivi_v1_bytes(rows, kv_heads, head_dim);
    if (bits == 128 || bits == 129) {
        if (!(head_dim == 128 || head_dim == 256 || head_dim == 512))
            throw std::invalid_argument("kv_rot_bytes: kvlinc needs head_dim 128/256/512");
        const std::size_t ng = (std::size_t(rows) + 127u) / 128u;
        const std::size_t data =
            std::size_t(rows) * std::size_t(kv_heads) * std::size_t(head_dim / 4);
        const std::size_t ks = ng * std::size_t(kv_heads) * std::size_t(head_dim) * 4u;
        const std::size_t vs = std::size_t(rows) * std::size_t(kv_heads) *
                               std::size_t(head_dim / 128) * 4u;
        const std::size_t sm = ks > vs ? ks : vs;
        const std::size_t scales_off = (data + 3u) & ~std::size_t(3u);
        const std::size_t tail_off = (scales_off + sm + 3u) & ~std::size_t(3u);
        std::size_t total = tail_off + std::size_t(128) * std::size_t(kv_heads) *
                                        std::size_t(head_dim) * 2u;
        if (bits == 129) {
            const std::size_t R = static_cast<std::size_t>(head_dim / 32);
            total += std::size_t(rows) * std::size_t(kv_heads) * (R * 4u + 4u);
        }
        return total;
    }
    if (bits == 64) {
        const std::size_t R = static_cast<std::size_t>(head_dim / 32);
        const std::size_t data =
            (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(head_dim / 2) + 3u) &
            ~std::size_t(3u);
        const std::size_t he = std::size_t(rows) * std::size_t(kv_heads);
        const std::size_t signs_off = (data + he * R * 2u + 3u) & ~std::size_t(3u);
        const std::size_t signs = he * R * 4u;
        const std::size_t norms_off = (signs_off + signs + 3u) & ~std::size_t(3u);
        return norms_off + he * 4u;
    }
    if (bits == 48) {
        if (!(head_dim == 128 || head_dim == 256 || head_dim == 512))
            throw std::invalid_argument("kv_rot_bytes: saw-int4 needs head_dim >= 128");
        const std::size_t data =
            (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(head_dim / 2) + 3u) &
            ~std::size_t(3u);
        return data + std::size_t(rows) * std::size_t(kv_heads) * 8u;
    }
    if (bits == 133) {
        // WHT-3 (HorizonKV v0.8.0): mean-centered Walsh-Hadamard 3-bit cold KV.
        // Layout per (row, head): [4-byte mean (FP32)] [head_dim*3/8 data (3-bit packed)]
        //                         [head_dim/32 * 2-byte BF16 scales]
        // 3 bits per element → ceil(head_dim*3/8) bytes, 4-byte aligned.
        const std::size_t blocks = static_cast<std::size_t>(head_dim / 32);
        const std::size_t data_per_head =
            (std::size_t(head_dim) * 3u + 7u) / 8u;  // 3-bit packed
        const std::size_t data =
            (std::size_t(rows) * std::size_t(kv_heads) * data_per_head + 3u) &
            ~std::size_t(3u);
        const std::size_t mean_bytes =
            std::size_t(rows) * std::size_t(kv_heads) * 4u;  // FP32 mean per (row, head)
        const std::size_t scales =
            std::size_t(rows) * std::size_t(kv_heads) * blocks * 2u;  // BF16 per-32-block
        const std::size_t mean_off = (data + 3u) & ~std::size_t(3u);
        const std::size_t scales_off = (mean_off + mean_bytes + 3u) & ~std::size_t(3u);
        return scales_off + scales;
    }
    const std::size_t blocks = static_cast<std::size_t>(head_dim / 32);
    const bool nvfp4 = bits >= 16;
    const std::size_t data_bytes_per_head =
        nvfp4 ? std::size_t(head_dim / 2)
              : std::size_t(head_dim) * std::size_t(bits) / 8u;
    const std::size_t data =
        (std::size_t(rows) * std::size_t(kv_heads) * data_bytes_per_head + 3u) &
        ~std::size_t(3u);
    const std::size_t scale_bytes = (bits == 2 || bits == 4 || nvfp4) ? 2u : 4u;
    return data + std::size_t(rows) * std::size_t(kv_heads) * blocks * scale_bytes;
}


std::size_t kv_rot4_bytes(int rows, int kv_heads, int head_dim) {
    return kv_rot_bytes(rows, kv_heads, head_dim, 4);
}


void kv_store_rot(int k_bits, int v_bits, std::uint8_t* k_cache, std::uint8_t* v_cache,
                  const float* k, const float* v, int tokens, int pos0, int kv_heads,
                  int head_dim, int max_context, hipStream_t stream, int cache_rows,
                  const float* q, int q_heads, const int* pos_dev) {
    if (tokens <= 0) return;
    if ((k_bits == 48 || v_bits == 48) && !(k_bits == 48 && v_bits == 48))
        throw std::invalid_argument("kv_store_rot: saw-int4 requires both K and V");
    if (k_bits == 130 && (v_bits == 131 || v_bits == 132)) {
        // KIVI: 2-bit K codes with a 32-token FP32 window (V is 2-bit or the 1-bit K2V1
        // tier). Ring rows must be a whole number of 32-token groups so a group never
        // straddles the ring wrap.
        const int rows = cache_rows > 0 ? cache_rows : max_context;
        if (cache_rows > 0 && cache_rows < max_context && (cache_rows % 32) != 0)
            throw std::invalid_argument("kv_store_rot: kivi ring rows must be a multiple of 32");
        kv_store_kivi(k_cache, v_cache, k, v, tokens, pos0, kv_heads, head_dim, rows,
                      v_bits == 132 ? 1 : 2, stream);
        return;
    }
    switch (head_dim) {
    case 32:
        dispatch_kv_store_rot<1>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 64:
        dispatch_kv_store_rot<2>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 128:
        dispatch_kv_store_rot<4>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 256:
        dispatch_kv_store_rot<8>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 512:
        dispatch_kv_store_rot<16>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                  kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    default:
        throw std::invalid_argument("kv_store_rot: unsupported head_dim");
    }
}


void attention_gqa_rot_f32(int k_bits, int v_bits, const float* q,
                           const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                           int tokens, int pos0, int max_context, int q_heads, int kv_heads,
                           int head_dim, float* out, hipStream_t stream, float score_scale,
                           int window, int cache_rows, float* split_state, int split_chunks, const int* pos_dev) {
    if (tokens <= 0) return;
    if ((k_bits == 48 || v_bits == 48) && !(k_bits == 48 && v_bits == 48))
        throw std::invalid_argument("attention_gqa_rot_f32: saw-int4 requires both K and V");
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    if (k_bits == 130 && (v_bits == 131 || v_bits == 132)) {
        if (cache_rows > 0 && cache_rows < max_context && (cache_rows % 32) != 0)
            throw std::invalid_argument(
                "attention_gqa_rot_f32: kivi ring rows must be a multiple of 32");
        const int v_tier = v_bits == 132 ? 1 : 2;
        if (split_state != nullptr && split_chunks > 1 && tokens <= 8) {
            const int span_rows =
                window > 0 ? std::min(pos0 + tokens, window) : (pos0 + tokens);
            const int chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
            if (chunks > 1) {
                bool handled = true;
                switch (head_dim) {
                case 32:
                    dispatch_attention_gqa_kivi_split<1>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 64:
                    dispatch_attention_gqa_kivi_split<2>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 128:
                    dispatch_attention_gqa_kivi_split<4>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 256:
                    dispatch_attention_gqa_kivi_split<8>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 512:
                    dispatch_attention_gqa_kivi_split<16>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                default:
                    handled = false;
                    break;
                }
                if (handled) return;
            }
        }
        attention_gqa_kivi_packed_f32(q, k_cache, v_cache, tokens, pos0, max_context,
                                      q_heads, kv_heads, head_dim, out, stream, score_scale,
                                      window, cache_rows, v_tier);
        return;
    }
    // Split-KV decode: only short token batches with a long causal span benefit, and only
    // the simple ROT formats have a split instantiation (others fall through unchanged).
    if (split_state != nullptr && split_chunks > 1 && tokens <= 8) {
        const int span_rows = window > 0 ? std::min(pos0 + tokens, window) : (pos0 + tokens);
        const int chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
        if (chunks > 1) {
            bool handled = false;
            switch (head_dim) {
            case 32:
                handled = dispatch_attention_gqa_rot_split<1>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 64:
                handled = dispatch_attention_gqa_rot_split<2>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 128:
                handled = dispatch_attention_gqa_rot_split<4>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 256:
                handled = dispatch_attention_gqa_rot_split<8>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 512:
                handled = dispatch_attention_gqa_rot_split<16>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            default:
                break;
            }
            if (handled) return;
        }
    }
    switch (head_dim) {
    case 32:
        dispatch_attention_gqa_rot<1>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 64:
        dispatch_attention_gqa_rot<2>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 128:
        dispatch_attention_gqa_rot<4>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 256:
        dispatch_attention_gqa_rot<8>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 512:
        dispatch_attention_gqa_rot<16>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                       max_context, q_heads, kv_heads, out, score_scale,
                                       window, cache_rows, stream);
        break;
    default:
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported head_dim");
    }
}


void attention_gqa_rot_stream_chunk_f32(
    int k_bits, int v_bits, const float* q, const std::uint8_t* k_stage,
    const std::uint8_t* v_stage, int stage_rows, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, int head_dim, float* state_m,
    float* state_l, float* state_acc, bool reset, hipStream_t stream, float score_scale) {
    if (tokens <= 0 || chunk_rows <= 0) return;
    if (stage_rows < chunk_rows || stage_rows <= 0)
        throw std::invalid_argument(
            "attention_gqa_rot_stream_chunk_f32: stage_rows must be >= chunk_rows");
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    switch (head_dim) {
    case 32:
        dispatch_attention_gqa_rot_stream_chunk<1>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 64:
        dispatch_attention_gqa_rot_stream_chunk<2>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 128:
        dispatch_attention_gqa_rot_stream_chunk<4>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 256:
        dispatch_attention_gqa_rot_stream_chunk<8>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 512:
        dispatch_attention_gqa_rot_stream_chunk<16>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    default:
        throw std::invalid_argument(
            "attention_gqa_rot_stream_chunk_f32: unsupported head_dim");
    }
}


void attention_gqa_rot_stream_finalize_f32(const float* state_m, const float* state_l,
                                           const float* state_acc, int tokens, int q_heads,
                                           int head_dim, float* out, hipStream_t stream,
                                           bool rotate) {
    if (tokens <= 0) return;
    switch (head_dim) {
    case 32:
        launch_attention_gqa_rot_stream_finalize<1>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 64:
        launch_attention_gqa_rot_stream_finalize<2>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 128:
        launch_attention_gqa_rot_stream_finalize<4>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 256:
        launch_attention_gqa_rot_stream_finalize<8>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 512:
        launch_attention_gqa_rot_stream_finalize<16>(state_m, state_l, state_acc, tokens,
                                                     q_heads, out, rotate, stream);
        break;
    default:
        throw std::invalid_argument(
            "attention_gqa_rot_stream_finalize_f32: unsupported head_dim");
    }
}


void kv_store_rot4(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows) {
    kv_store_rot(4, 4, k_cache, v_cache, k, v, tokens, pos0, kv_heads, head_dim, max_context,
                 stream, cache_rows);
}


void attention_gqa_rot4_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            float* out, hipStream_t stream, float score_scale, int window,
                            int cache_rows) {
    attention_gqa_rot_f32(4, 4, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                          kv_heads, head_dim, out, stream, score_scale, window, cache_rows);
}



void launch_rot_split_finalize(int R, bool is_rot, const float* state_m, const float* state_l,
                               const float* state_acc, int tokens, int q_heads,
                               int n_chunks, float* out, std::size_t read_bytes,
                               hipStream_t stream) {
    const unsigned fgrid = static_cast<unsigned>(tokens * q_heads);
    const int head_dim = R * 32;
    auto ft = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_finalize_kernel", fgrid, 1, 1, 32, 1, 1, 0,
        read_bytes, std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    auto run = [&](auto rtag, auto btag) {
        constexpr int RR = decltype(rtag)::value;
        constexpr bool IS_ROT = decltype(btag)::value;
        attention_gqa_rot_split_finalize_kernel<RR, IS_ROT><<<fgrid, 32, 0, stream>>>(
            state_m, state_l, state_acc, tokens, q_heads, n_chunks, out, ft.slot,
            ft.block_end);
    };
    if (is_rot) {
        if (R == 4) run(std::integral_constant<int, 4>{}, std::true_type{});
        else if (R == 8) run(std::integral_constant<int, 8>{}, std::true_type{});
        else run(std::integral_constant<int, 16>{}, std::true_type{});
    } else {
        if (R == 4) run(std::integral_constant<int, 4>{}, std::false_type{});
        else if (R == 8) run(std::integral_constant<int, 8>{}, std::false_type{});
        else run(std::integral_constant<int, 16>{}, std::false_type{});
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::ops::ggml
