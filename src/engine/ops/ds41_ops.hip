// DeepSeek-V4.1-Flash native RDNA2 kernels.
#include "engine/ops/ds41_kernels.h"
#include "engine/ops/device_math.cuh"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"
#include "engine/core/trace_slot.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rocminfer::engine::ops::ds41 {
namespace {

using namespace dev;

// ---------------------------------------------------------------------------
// Reference roundings and codecs (DeepSeek-V4.1 release semantics).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16r(float x) { return bf16_to_f32(f32_to_bf16_rne(x)); }

__device__ __forceinline__ float4 ld4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ void st4(float* p, float4 v) {
    *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ float4 bf16r4(float4 v) {
    return make_float4(bf16r(v.x), bf16r(v.y), bf16r(v.z), bf16r(v.w));
}
__device__ __forceinline__ float amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}
template <int Lanes>
__device__ __forceinline__ float group_max(float v) {
#pragma unroll
    for (int o = 1; o < Lanes; o <<= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
__device__ __forceinline__ float pow2_ceil(float x) {
    const unsigned b = __float_as_uint(x);
    const int e = int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0 ? 1 : 0);
    return __uint_as_float(unsigned(e + 127) << 23);
}

__device__ __forceinline__ float round_e4m3(float x) {
    const float a = fabsf(x);
    if (a == 0.0f) return x;
    int e = 0;
    frexpf(a, &e);
    int exponent = e - 1;
    if (exponent < -6) exponent = -6;
    const float step = ldexpf(1.0f, exponent - 3);
    return copysignf(rintf(a / step) * step, x);
}
__device__ __forceinline__ float round_e2m1(float x) {
    const float a = fabsf(x);
    if (a == 0.0f) return x;
    int e = 0;
    frexpf(a, &e);
    int exponent = e - 1;
    if (exponent < 0) exponent = 0;
    const float step = ldexpf(1.0f, exponent - 1);
    return copysignf(fminf(rintf(a / step) * step, 6.0f), x);
}
__device__ __forceinline__ unsigned e4m3_code(float r) {
    const unsigned bits = __float_as_uint(r);
    const unsigned sign = (bits >> 24) & 0x80u;
    const float a = fabsf(r);
    if (a < 0.015625f) return sign | unsigned(a * 512.0f);
    const unsigned e = ((bits >> 23) & 0xFFu) - 127u + 7u;
    return sign | (e << 3) | ((bits >> 20) & 7u);
}
__device__ __forceinline__ float e4m3_value(unsigned c) {
    const unsigned e = (c >> 3) & 15u, m = c & 7u;
    const float a = e == 0 ? float(m) * 0.001953125f
                           : __uint_as_float(((e - 7u + 127u) << 23) | (m << 20));
    return (c & 0x80u) != 0 ? -a : a;
}
__device__ __forceinline__ unsigned e2m1_code(float r) {
    const unsigned bits = __float_as_uint(r);
    const unsigned sign = (bits >> 28) & 8u;
    const float a = fabsf(r);
    if (a < 1.0f) return sign | (a == 0.5f ? 1u : 0u);
    const unsigned e = ((bits >> 23) & 0xFFu) - 127u + 1u;
    return sign | (e << 1) | ((bits >> 22) & 1u);
}
__device__ __forceinline__ float e2m1_value(unsigned n) {
    const unsigned e = (n >> 1) & 3u, m = n & 1u;
    const float a =
        e == 0 ? (m != 0 ? 0.5f : 0.0f) : __uint_as_float(((e - 1u + 127u) << 23) | (m << 22));
    return (n & 8u) != 0 ? -a : a;
}
__device__ __forceinline__ unsigned e8m0_code(float s) { return __float_as_uint(s) >> 23; }
__device__ __forceinline__ float e8m0_value(unsigned c) { return __uint_as_float(c << 23); }
__device__ __forceinline__ unsigned e4m3_codes4(float4 r) {
    return e4m3_code(r.x) | (e4m3_code(r.y) << 8) | (e4m3_code(r.z) << 16) |
           (e4m3_code(r.w) << 24);
}
__device__ __forceinline__ unsigned e2m1_codes4(float4 r) {
    return e2m1_code(r.x) | (e2m1_code(r.y) << 4) | (e2m1_code(r.z) << 8) |
           (e2m1_code(r.w) << 12);
}

// fp8 (E4M3, E8M0 scale) of a 32-value group held by 8 aligned lanes.
__device__ __forceinline__ float4 fp8_group(float4 v, float4& r, float& s) {
    const float amax = group_max<8>(amax4(v));
    s = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float d = s;
    r = make_float4(round_e4m3(fminf(fmaxf(v.x / d, -448.0f), 448.0f)),
                    round_e4m3(fminf(fmaxf(v.y / d, -448.0f), 448.0f)),
                    round_e4m3(fminf(fmaxf(v.z / d, -448.0f), 448.0f)),
                    round_e4m3(fminf(fmaxf(v.w / d, -448.0f), 448.0f)));
    return make_float4(r.x * s, r.y * s, r.z * s, r.w * s);
}
__device__ __forceinline__ float4 fp8_group(float4 v) {
    float4 r;
    float s;
    return fp8_group(v, r, s);
}
// fp4 (E2M1, E8M0 scale) of a 32-value group held by 8 aligned lanes.
__device__ __forceinline__ float4 fp4_e8m0_group(float4 v, float4& r, float& s) {
    const float amax = group_max<8>(amax4(v));
    s = pow2_ceil(fmaxf(amax, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f));
    const float d = s;
    r = make_float4(round_e2m1(fminf(fmaxf(v.x / d, -6.0f), 6.0f)),
                    round_e2m1(fminf(fmaxf(v.y / d, -6.0f), 6.0f)),
                    round_e2m1(fminf(fmaxf(v.z / d, -6.0f), 6.0f)),
                    round_e2m1(fminf(fmaxf(v.w / d, -6.0f), 6.0f)));
    return make_float4(r.x * s, r.y * s, r.z * s, r.w * s);
}
__device__ __forceinline__ float4 fp4_e8m0_group(float4 v) {
    float4 r;
    float s;
    return fp4_e8m0_group(v, r, s);
}
// fp4 (E2M1, E4M3 scale) of a 16-value group held by 4 aligned lanes.
__device__ __forceinline__ float4 fp4_e4m3_group(float4 v, float4& r, float& s) {
    const float amax = group_max<4>(amax4(v));
    s = round_e4m3(fminf(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f, 448.0f));
    const float d = s;
    r = make_float4(round_e2m1(fminf(fmaxf(v.x / d, -6.0f), 6.0f)),
                    round_e2m1(fminf(fmaxf(v.y / d, -6.0f), 6.0f)),
                    round_e2m1(fminf(fmaxf(v.z / d, -6.0f), 6.0f)),
                    round_e2m1(fminf(fmaxf(v.w / d, -6.0f), 6.0f)));
    return make_float4(r.x * s, r.y * s, r.z * s, r.w * s);
}
__device__ __forceinline__ float4 fp4_e4m3_group(float4 v) {
    float4 r;
    float s;
    return fp4_e4m3_group(v, r, s);
}

__device__ __forceinline__ float4 rope4(float4 v, int at, int dim, float position,
                                        const float* __restrict__ freq, bool inverse) {
    const int tail = at - (dim - kRope);
    if (tail < 0) return v;
    const int pair = tail >> 1;
    const float a0 = position * freq[pair];
    const float a1 = position * freq[pair + 1];
    const float c0 = cosf(a0), s0v = sinf(a0);
    const float c1 = cosf(a1), s1v = sinf(a1);
    const float s0 = inverse ? -s0v : s0v;
    const float s1 = inverse ? -s1v : s1v;
    return make_float4(v.x * c0 - v.y * s0, v.x * s0 + v.y * c0, v.z * c1 - v.w * s1,
                       v.z * s1 + v.w * c1);
}

__device__ __forceinline__ float block_sum_n(float v, float* red, int nwarps) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum_32(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) total += red[w];
    __syncthreads();
    return total;
}

// ---------------------------------------------------------------------------
// Embedding stream expansion and hyper-connections
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void expand_streams_copy_kernel(const float* __restrict__ src,
                                                                  float* __restrict__ h,
                                                                  int tokens, int streams,
                                                                  int hidden,
                                                                  TraceSlot* __restrict__ trace_slot,
                                                                  unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const float* st = src + std::int64_t(t) * hidden;
    float* ht = h + std::int64_t(t) * streams * hidden;
    for (int i = int(threadIdx.x); i < hidden; i += 256) {
        const float v = st[i];
        for (int s = 0; s < streams; ++s) ht[std::int64_t(s) * hidden + i] = v;
    }
}

__launch_bounds__(256) __global__ void hc_split_kernel(const float* __restrict__ h,
                                                       const float* __restrict__ mixes, int tokens,
                                                       int streams, int hidden,
                                                       const float* __restrict__ scale,
                                                       const float* __restrict__ base,
                                                       float norm_eps, float hc_eps, int iterations,
                                                       float* __restrict__ pre,
                                                       float* __restrict__ post,
                                                       float* __restrict__ comb,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int width = streams * hidden;
    const float* ht = h + std::int64_t(t) * width;
    float ss = 0.0f;
    for (int i = int(threadIdx.x); i < width; i += 256) {
        const float v = ht[i];
        ss += v * v;
    }
    const float total = block_sum_n(ss, red, 8);
    if (threadIdx.x != 0) return;
    const float r = rsqrtf(total / float(width) + norm_eps);
    const int M = (2 + streams) * streams;
    const float* m = mixes + std::int64_t(t) * M;
    for (int s = 0; s < streams; ++s) {
        pre[t * streams + s] =
            sigmoid_f32(m[s] * r * scale[0] + base[s]) + hc_eps;
        post[t * streams + s] =
            2.0f * sigmoid_f32(m[streams + s] * r * scale[1] + base[streams + s]);
    }
    float c[4][4];
    for (int j = 0; j < streams; ++j) {
        float vals[4];
        float mx = -INFINITY;
        for (int k = 0; k < streams; ++k) {
            const int idx = 2 * streams + j * streams + k;
            vals[k] = m[idx] * r * scale[2] + base[idx];
            mx = fmaxf(mx, vals[k]);
        }
        float sum = 0.0f;
        for (int k = 0; k < streams; ++k) sum += expf(vals[k] - mx);
        for (int k = 0; k < streams; ++k) c[j][k] = expf(vals[k] - mx) / sum + hc_eps;
    }
    for (int k = 0; k < streams; ++k) {
        float column = 0.0f;
        for (int j = 0; j < streams; ++j) column += c[j][k];
        for (int j = 0; j < streams; ++j) c[j][k] = c[j][k] / (column + hc_eps);
    }
    for (int it = 1; it < iterations; ++it) {
        for (int j = 0; j < streams; ++j) {
            float row = 0.0f;
            for (int k = 0; k < streams; ++k) row += c[j][k];
            for (int k = 0; k < streams; ++k) c[j][k] = c[j][k] / (row + hc_eps);
        }
        for (int k = 0; k < streams; ++k) {
            float column = 0.0f;
            for (int j = 0; j < streams; ++j) column += c[j][k];
            for (int j = 0; j < streams; ++j) c[j][k] = c[j][k] / (column + hc_eps);
        }
    }
    for (int j = 0; j < streams; ++j)
        for (int k = 0; k < streams; ++k) comb[(t * streams + j) * streams + k] = c[j][k];
}

__launch_bounds__(256) __global__ void hc_pre_norm_kernel(
    const float* __restrict__ h, const float* __restrict__ mix, const float* __restrict__ weight,
    int tokens, int streams, int hidden, float eps, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int quads = hidden >> 2;
    constexpr int kMaxSteps = 8;
    float4 y[kMaxSteps];
    float ss = 0.0f;
#pragma unroll
    for (int s = 0; s < kMaxSteps; ++s) {
        const int i = int(threadIdx.x) + s * 256;
        if (i < quads) {
            if (mix == nullptr) {
                const float* src = h + (std::int64_t(t) * streams) * hidden + 4 * i;
                y[s] = bf16r4(ld4(src));
            } else {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int st = 0; st < streams; ++st) {
                    const float m = mix[t * streams + st];
                    const float4 v =
                        ld4(h + (std::int64_t(t) * streams + st) * hidden + 4 * i);
                    acc.x += m * v.x;
                    acc.y += m * v.y;
                    acc.z += m * v.z;
                    acc.w += m * v.w;
                }
                y[s] = bf16r4(acc);
            }
            ss += y[s].x * y[s].x + y[s].y * y[s].y + y[s].z * y[s].z + y[s].w * y[s].w;
        }
    }
    ss = block_sum_n(ss, red, 8);
    const float inv = rsqrtf(ss / float(hidden) + eps);
#pragma unroll
    for (int s = 0; s < kMaxSteps; ++s) {
        const int i = int(threadIdx.x) + s * 256;
        if (i >= quads) continue;
        const float4 wv = ld4(weight + 4 * i);
        const float4 o = bf16r4(make_float4(y[s].x * inv * wv.x, y[s].y * inv * wv.y,
                                            y[s].z * inv * wv.z, y[s].w * inv * wv.w));
        st4(out + std::int64_t(t) * hidden + 4 * i, o);
    }
}

__launch_bounds__(256) __global__ void hc_post_kernel(float* __restrict__ h,
                                                      const float* __restrict__ y,
                                                      const float* __restrict__ post,
                                                      const float* __restrict__ comb, int tokens,
                                                      int streams, int hidden,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.y);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (t >= tokens || i >= (hidden >> 2)) return;
    float* ht = h + std::int64_t(t) * streams * hidden;
    const float4 yv = ld4(y + std::int64_t(t) * hidden + 4 * i);
    float4 old[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < streams) old[s] = ld4(ht + std::int64_t(s) * hidden + 4 * i);
    }
    const float* ct = comb + std::int64_t(t) * streams * streams;
    for (int k = 0; k < streams; ++k) {
        const float p = post[t * streams + k];
        float4 o = make_float4(p * yv.x, p * yv.y, p * yv.z, p * yv.w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= streams) break;
            const float c = ct[j * streams + k];
            o.x += c * old[j].x;
            o.y += c * old[j].y;
            o.z += c * old[j].z;
            o.w += c * old[j].w;
        }
        st4(ht + std::int64_t(k) * hidden + 4 * i, o);
    }
}

// ---------------------------------------------------------------------------
// RMS rows and packed latent caches
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void rms_rows_kernel(const float* __restrict__ x, int x_stride,
                                                       int n, int tokens,
                                                       const float* __restrict__ w, float eps,
                                                       float* __restrict__ out,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const float* xt = x + std::int64_t(t) * x_stride;
    const int quads = n >> 2;
    float ss = 0.0f;
    for (int i = int(threadIdx.x); i < quads; i += 256) {
        const float4 v = bf16r4(ld4(xt + 4 * i));
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum_n(ss, red, 8);
    const float inv = rsqrtf(ss / float(n) + eps);
    for (int i = int(threadIdx.x); i < quads; i += 256) {
        const float4 v = bf16r4(ld4(xt + 4 * i));
        const float4 wv = ld4(w + 4 * i);
        const float4 o = bf16r4(make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z,
                                            v.w * inv * wv.w));
        st4(out + std::int64_t(t) * n + 4 * i, o);
    }
}

__launch_bounds__(128) __global__ void kv_post_kernel(const float* __restrict__ kv, int kv_stride,
                                                      int tokens, const float* __restrict__ norm,
                                                      float eps, int pos0,
                                                      const float* __restrict__ freq,
                                                      std::uint8_t* __restrict__ cache, int ring,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[4];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const int at = 4 * tid;
    const int pos = pos0 + t;
    float4 v = bf16r4(ld4(kv + std::int64_t(t) * kv_stride + at));
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    const float total = block_sum_n(ss, red, 4);
    const float inv = rsqrtf(total / float(kLatent) + eps);
    const float4 wv = ld4(norm + at);
    v = bf16r4(make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w));
    v = bf16r4(rope4(v, at, kLatent, float(pos), freq, false));
    float4 r;
    float s;
    (void)fp8_group(v, r, s);
    std::uint8_t* row = cache + std::int64_t(pos % ring) * kWindowRowBytes;
    *reinterpret_cast<unsigned*>(row + at) = e4m3_codes4(r);
    if ((at & 31) == 0) row[kLatent + at / 32] = std::uint8_t(e8m0_code(s));
}

__launch_bounds__(128) __global__ void rotate_heads_kernel(const float* __restrict__ x, int tokens,
                                                           int heads, int dim, int pos0,
                                                           const float* __restrict__ freq,
                                                           bool fp4, float* __restrict__ out,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    const int head = int(blockIdx.y);
    if (t >= tokens || head >= heads) return;
    const int at = 4 * int(threadIdx.x);
    const int pos = pos0 + t;
    const std::int64_t row = (std::int64_t(t) * heads + head) * dim;
    float4 v = bf16r4(ld4(x + row + at));
    v = bf16r4(rope4(v, at, dim, float(pos), freq, false));
    if (fp4) v = bf16r4(fp4_e8m0_group(v));
    st4(out + row + at, v);
}

__device__ __forceinline__ float4 latent_norm4(float4 v, const float* __restrict__ w, float eps,
                                               float* red) {
    v = bf16r4(v);
    const float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    const float total = block_sum_n(ss, red, 4);
    const float inv = rsqrtf(total / float(kLatent) + eps);
    const int at = 4 * int(threadIdx.x);
    const float4 wv = ld4(w + at);
    return bf16r4(make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w));
}

__launch_bounds__(128) __global__ void compress_kernel(
    const float* __restrict__ kv, const float* __restrict__ score, int tokens, int ratio, int pos0,
    float* __restrict__ tail_kv, float* __restrict__ tail_score, int slots, const float* __restrict__ norm,
    float eps, float* __restrict__ latent, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[4];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const int at = 4 * tid;
    const int p = pos0 + t;
    if (ratio == 1) {
        const float4 v = latent_norm4(ld4(kv + std::int64_t(t) * kLatent + at), norm, eps, red);
        st4(latent + std::int64_t(t) * kLatent + at, v);
        return;
    }
    if ((p + 1) % ratio != 0) {
        st4(latent + std::int64_t(t) * kLatent + at, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }
    float4 k0, s0;
    if (t > 0) {
        k0 = ld4(kv + std::int64_t(t - 1) * kLatent + at);
        s0 = ld4(score + std::int64_t(t - 1) * kLatent + at);
    } else {
        const int slot = (p - 1) % slots;
        k0 = ld4(tail_kv + std::int64_t(slot) * kLatent + at);
        s0 = ld4(tail_score + std::int64_t(slot) * kLatent + at);
    }
    const float4 k1 = ld4(kv + std::int64_t(t) * kLatent + at);
    const float4 s1 = ld4(score + std::int64_t(t) * kLatent + at);
    auto pool = [](float ka, float sa, float kb, float sb) {
        const float m = fmaxf(sa, sb);
        const float ea = expf(sa - m), eb = expf(sb - m);
        const float sum = ea + eb;
        return ka * (ea / sum) + kb * (eb / sum);
    };
    float4 v = make_float4(pool(k0.x, s0.x, k1.x, s1.x), pool(k0.y, s0.y, k1.y, s1.y),
                           pool(k0.z, s0.z, k1.z, s1.z), pool(k0.w, s0.w, k1.w, s1.w));
    v = latent_norm4(v, norm, eps, red);
    st4(latent + std::int64_t(t) * kLatent + at, v);
}

__launch_bounds__(128) __global__ void compress_tail_kernel(const float* __restrict__ kv,
                                                            const float* __restrict__ score,
                                                            int tokens, int pos0, int tail_from,
                                                            float* __restrict__ tail_kv,
                                                            float* __restrict__ tail_score,
                                                            int slots,
                                                            TraceSlot* __restrict__ trace_slot,
                                                            unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = tail_from + int(blockIdx.x);
    if (t >= tokens) return;
    const int slot = (pos0 + t) % slots;
    const int at = 4 * int(threadIdx.x);
    st4(tail_kv + std::int64_t(slot) * kLatent + at, ld4(kv + std::int64_t(t) * kLatent + at));
    st4(tail_score + std::int64_t(slot) * kLatent + at,
        ld4(score + std::int64_t(t) * kLatent + at));
}

__launch_bounds__(128) __global__ void latent_post_kernel(
    const float* __restrict__ latent, const float* __restrict__ key, int tokens, int ratio, int pos0,
    const float* __restrict__ key_norm, float eps, const float* __restrict__ freq,
    std::uint8_t* __restrict__ index_cache, std::uint8_t* __restrict__ index_scales,
    std::uint8_t* __restrict__ kv_cache, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int p = pos0 + t;
    if ((p + 1) % ratio != 0) return;
    const int j = (p + 1) / ratio - 1;
    const int g = j * ratio;
    const int tid = int(threadIdx.x);
    const int at = 4 * tid;
    if (tid < 32) {
        float4 k = bf16r4(ld4(key + std::int64_t(t) * kIndexDim + at));
        float ss = k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
        ss = warp_sum_32(ss);
        const float inv = rsqrtf(ss / float(kIndexDim) + eps);
        const float4 wv = ld4(key_norm + at);
        k = bf16r4(make_float4(k.x * inv * wv.x, k.y * inv * wv.y, k.z * inv * wv.z, k.w * inv * wv.w));
        k = bf16r4(rope4(k, at, kIndexDim, float(g), freq, false));
        float4 r;
        float s;
        (void)fp4_e8m0_group(k, r, s);
        *reinterpret_cast<std::uint16_t*>(index_cache + std::int64_t(j) * kKeyRowBytes + at / 2) =
            std::uint16_t(e2m1_codes4(r));
        if ((at & 31) == 0)
            index_scales[std::int64_t(j) * kKeyScaleBytes + at / 32] = std::uint8_t(e8m0_code(s));
    }
    float4 v = bf16r4(ld4(latent + std::int64_t(t) * kLatent + at));
    v = bf16r4(rope4(v, at, kLatent, float(g), freq, false));
    float4 r;
    float s;
    (void)fp4_e4m3_group(v, r, s);
    std::uint8_t* row = kv_cache + std::int64_t(j) * kLatentRowBytes;
    *reinterpret_cast<std::uint16_t*>(row + at / 2) = std::uint16_t(e2m1_codes4(r));
    if ((at & 15) == 0) row[kLatent / 2 + at / 16] = std::uint8_t(e4m3_code(s));
}

// ---------------------------------------------------------------------------
// Indexer scores (one warp per (row, key)).
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void index_scores_kernel(
    const float* __restrict__ q, const float* __restrict__ weights, int tokens, int heads, int ratio,
    int pos0, const std::uint8_t* __restrict__ keys, const std::uint8_t* __restrict__ key_scales,
    const std::uint32_t* __restrict__ candidate_mask, int candidate_words, int block_size,
    int width, float weight_scale, float* __restrict__ scores,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int t = int(blockIdx.y);
    const int j = int(blockIdx.x) * 8 + warp;
    if (t >= tokens || j >= width) return;
    const int visible = (pos0 + t + 1) / ratio;
    bool allowed = j < visible;
    if (allowed && candidate_mask != nullptr) {
        const int b = j / block_size;
        const std::uint32_t word = candidate_mask[std::int64_t(t) * candidate_words + b / 32];
        allowed = ((word >> (b % 32)) & 1U) != 0U;
    }
    if (!allowed) {
        if (lane == 0) scores[std::int64_t(t) * width + j] = -INFINITY;
        return;
    }
    const float ks = e8m0_value(key_scales[std::int64_t(j) * kKeyScaleBytes + lane / 8]);
    const std::uint8_t* kb = keys + std::int64_t(j) * kKeyRowBytes + 2 * lane;
    const unsigned b0 = kb[0], b1 = kb[1];
    const float4 kv = make_float4(e2m1_value(b0 & 15) * ks, e2m1_value(b0 >> 4) * ks,
                                  e2m1_value(b1 & 15) * ks, e2m1_value(b1 >> 4) * ks);
    float sum = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float4 qv =
            *reinterpret_cast<const float4*>(q + (std::int64_t(t) * heads + h) * kIndexDim + 4 * lane);
        float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        dot = warp_sum_32(dot);
        sum += fmaxf(dot, 0.0f) * (weights[t * heads + h] * weight_scale);
    }
    if (lane == 0) scores[std::int64_t(t) * width + j] = sum;
}

// ---------------------------------------------------------------------------
// Sparse attention: one warp per (token, head); lane owns 16 dims.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void attn_update(float (&acc)[16], float (&qv)[16], const float (&kv)[16],
                                            float& m, float& l, float scale) {
    float dot = 0.0f;
#pragma unroll
    for (int r = 0; r < 16; ++r) dot += qv[r] * kv[r];
    dot = warp_sum_32(dot) * scale;
    if (dot > m) {
        const float alpha = expf(m - dot);
        l = l * alpha + 1.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = acc[r] * alpha + kv[r];
        m = dot;
    } else {
        const float w = expf(dot - m);
        l += w;
#pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] += w * kv[r];
    }
}

__launch_bounds__(256) __global__ void sparse_attention_kernel(
    const float* __restrict__ q, int tokens, int heads, int pos0,
    const std::uint8_t* __restrict__ window, int ring, int window_size,
    const std::uint8_t* __restrict__ compressed, const std::int32_t* __restrict__ topk, int k,
    const float* __restrict__ sinks, float scale, float* __restrict__ out, int win_start,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int wid = int(blockIdx.x) * 8 + warp;
    const int total = tokens * heads;
    if (wid >= total) return;
    const int t = wid / heads;
    const int head = wid % heads;
    const int p = pos0 + t;
    const float* qrow = q + (std::int64_t(t) * heads + head) * kLatent;
    float qv[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) qv[r] = qrow[16 * lane + r];
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    float kv[16];
    const int lo = max(win_start, max(0, p - window_size + 1));
    for (int s = lo; s <= p; ++s) {
        const std::uint8_t* row = window + std::int64_t(s % ring) * kWindowRowBytes;
        const float sc = e8m0_value(row[kLatent + lane / 2]);
        const std::uint8_t* codes = row + 16 * lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) kv[r] = e4m3_value(codes[r]) * sc;
        attn_update(acc, qv, kv, m, l, scale);
    }
    if (compressed != nullptr) {
        const std::int32_t* rowk = topk + std::int64_t(t) * k;
        for (int i = 0; i < k; ++i) {
            const int j = rowk[i];
            if (j < 0) continue;
            const std::uint8_t* row = compressed + std::int64_t(j) * kLatentRowBytes;
            const float sc = e4m3_value(row[kLatent / 2 + lane]);
            const std::uint8_t* codes = row + 8 * lane;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const unsigned b = codes[r];
                kv[2 * r] = e2m1_value(b & 15) * sc;
                kv[2 * r + 1] = e2m1_value(b >> 4) * sc;
            }
            attn_update(acc, qv, kv, m, l, scale);
        }
    }
    const float sink = sinks[head];
    const float mf = fmaxf(m, sink);
    const float w = expf(m - mf);
    const float denom = l * w + expf(sink - mf);
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    float* orow = out + (std::int64_t(t) * heads + head) * kLatent;
#pragma unroll
    for (int r = 0; r < 16; ++r) orow[16 * lane + r] = bf16r(acc[r] * w * inv);
}

__launch_bounds__(128) __global__ void attention_output_kernel(const float* __restrict__ o,
                                                               int tokens, int heads, int groups,
                                                               int pos0,
                                                               const float* __restrict__ freq,
                                                               float* __restrict__ grouped,
                                                               TraceSlot* __restrict__ trace_slot,
                                                               unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    const int head = int(blockIdx.y);
    if (t >= tokens || head >= heads) return;
    const int at = 4 * int(threadIdx.x);
    const int pos = pos0 + t;
    float4 v = bf16r4(ld4(o + (std::int64_t(t) * heads + head) * kLatent + at));
    v = bf16r4(rope4(v, at, kLatent, float(pos), freq, true));
    v = bf16r4(fp8_group(v));
    const int per = heads / groups;
    const int g = head / per;
    const int in_group = head % per;
    float* dst = grouped + ((std::int64_t(g) * tokens + t) * per + in_group) * kLatent + at;
    st4(dst, v);
}

__launch_bounds__(256) __global__ void clamped_swiglu_kernel(const float* __restrict__ gate,
                                                             const float* __restrict__ up,
                                                             int rows, int width, float limit,
                                                             float* __restrict__ out,
                                                             TraceSlot* __restrict__ trace_slot,
                                                             unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t n = std::int64_t(rows) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * 256) {
        const float g = bf16r(gate[i]);
        const float u = bf16r(up[i]);
        const float y = bf16r(silu_f32(fminf(g, limit)) * fminf(fmaxf(u, -limit), limit));
        out[i] = y;
    }
}

__launch_bounds__(256) __global__ void route_kernel(const float* __restrict__ logits,
                                                    const float* __restrict__ bias, int tokens,
                                                    int experts, int top_k, float scale,
                                                    std::int32_t* __restrict__ ids,
                                                    float* __restrict__ weights,
                                                    TraceSlot* __restrict__ trace_slot,
                                                    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float s_val[512];
    __shared__ float score[512];
    __shared__ unsigned char used[512];
    __shared__ int chosen_e[8];
    __shared__ float chosen_s[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    for (int e = tid; e < experts; e += 256) {
        const float x = logits[std::int64_t(t) * experts + e];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float s = sqrtf(sp);
        s_val[e] = s;
        score[e] = s + bias[e];
    }
    __syncthreads();
    if (tid != 0) return;
    for (int e = 0; e < experts; ++e) used[e] = 0;
    for (int k = 0; k < top_k; ++k) {
        float best = -INFINITY;
        int best_e = 0;
        for (int e = 0; e < experts; ++e) {
            if (!used[e] && score[e] > best) {
                best = score[e];
                best_e = e;
            }
        }
        used[best_e] = 1;
        chosen_e[k] = best_e;
        chosen_s[k] = s_val[best_e];
    }
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += chosen_s[k];
    const float inv = 1.0f / (sum + 1e-20f);
    for (int k = 0; k < top_k; ++k) {
        ids[std::int64_t(t) * top_k + k] = chosen_e[k];
        weights[std::int64_t(t) * top_k + k] = chosen_s[k] * inv * scale;
    }
}

__launch_bounds__(256) __global__ void bf16_round_kernel(float* __restrict__ x, std::int64_t n,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * 256) {
        x[i] = bf16r(x[i]);
    }
}

__launch_bounds__(256) __global__ void engram_gate_kernel(float* __restrict__ h,
                                                          const float* __restrict__ kv,
                                                          const float* __restrict__ w, int tokens,
                                                          int streams, int hidden, float eps,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.y);
    const int s = int(blockIdx.x);
    if (t >= tokens || s >= streams) return;
    float* hs = h + (std::int64_t(t) * streams + s) * hidden;
    const float* kt = kv + std::int64_t(t) * (streams + 1) * hidden;
    const float* key = kt + std::int64_t(s) * hidden;
    const float* value = kt + std::int64_t(streams) * hidden;
    const float* ws = w + std::int64_t(s) * hidden;
    float dot = 0.0f, hh = 0.0f, kk = 0.0f;
    for (int i = int(threadIdx.x); i < hidden; i += 256) {
        const float hv = hs[i];
        const float kv_ = bf16r(key[i]);
        dot += hv * ws[i] * kv_;
        hh += hv * hv;
        kk += kv_ * kv_;
    }
    dot = block_sum_n(dot, red, 8);
    hh = block_sum_n(hh, red, 8);
    kk = block_sum_n(kk, red, 8);
    const float d = dot * rsqrtf(hh / float(hidden) + eps) * rsqrtf(kk / float(hidden) + eps) *
                    rsqrtf(float(hidden));
    const float gate = sigmoid_f32(copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d));
    for (int i = int(threadIdx.x); i < hidden; i += 256) hs[i] += gate * bf16r(value[i]);
}

} // namespace

// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------
void expand_streams_copy(float* h, const float* src, int tokens, int streams, int hidden,
                         hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_expand_streams_copy", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * hidden * 4ull,
        std::uint64_t(tokens) * streams * hidden * 4ull);
    expand_streams_copy_kernel<<<grid, 256, 0, stream>>>(src, h, tokens, streams, hidden, ts.slot,
                                                         ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void hc_split(const float* h, const float* mixes, int tokens, int streams, int hidden,
              const float* scale, const float* base, float norm_eps, float hc_eps, int iterations,
              float* pre, float* post, float* comb, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_hc_split", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(streams) * hidden * 4ull + 128ull),
        std::uint64_t(tokens) * (2ull * streams + std::uint64_t(streams) * streams) * 4ull);
    hc_split_kernel<<<grid, 256, 0, stream>>>(h, mixes, tokens, streams, hidden, scale, base,
                                              norm_eps, hc_eps, iterations, pre, post, comb, ts.slot,
                                              ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void hc_pre_norm(const float* h, const float* mix, const float* weight, int tokens, int streams,
                 int hidden, float eps, float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_hc_pre_norm", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) *
            (std::uint64_t(streams) * hidden * 4ull + hidden * 4ull + streams * 4ull),
        std::uint64_t(tokens) * hidden * 4ull);
    hc_pre_norm_kernel<<<grid, 256, 0, stream>>>(h, mix, weight, tokens, streams, hidden, eps, out,
                                                 ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void hc_post(float* h, const float* y, const float* post, const float* comb, int tokens,
             int streams, int hidden, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned gx = static_cast<unsigned>(((hidden >> 2) + 255) / 256);
    dim3 grid(gx, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_hc_post", gx, static_cast<unsigned>(tokens), 1, 256, 1, 1, 0,
        std::uint64_t(tokens) *
            (std::uint64_t(streams) * hidden * 4ull + hidden * 4ull + (2 * streams + streams * streams) * 4ull),
        std::uint64_t(tokens) * streams * hidden * 4ull);
    hc_post_kernel<<<grid, 256, 0, stream>>>(h, y, post, comb, tokens, streams, hidden, ts.slot,
                                             ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void rms_rows(const float* x, int x_stride, int n, int tokens, const float* w, float eps,
              float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_rms_rows", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(x_stride) * 4ull + n * 4ull),
        std::uint64_t(tokens) * n * 4ull);
    rms_rows_kernel<<<grid, 256, 0, stream>>>(x, x_stride, n, tokens, w, eps, out, ts.slot,
                                              ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void kv_post(const float* kv, int kv_stride, int tokens, const float* norm, float eps, int pos0,
             const float* freq, std::uint8_t* cache, int ring, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_kv_post", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(kv_stride) * 4ull + 512ull * 4ull),
        std::uint64_t(tokens) * kWindowRowBytes);
    kv_post_kernel<<<grid, 128, 0, stream>>>(kv, kv_stride, tokens, norm, eps, pos0, freq, cache,
                                             ring, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void rotate_heads(const float* x, int tokens, int heads, int dim, int pos0, const float* freq,
                  bool fp4, float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads), 1);
    const unsigned block = static_cast<unsigned>(dim / 4);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_rotate_heads", grid.x, grid.y, 1, block, 1, 1, 0,
        std::uint64_t(tokens) * heads * dim * 4ull,
        std::uint64_t(tokens) * heads * dim * 4ull);
    rotate_heads_kernel<<<grid, block, 0, stream>>>(x, tokens, heads, dim, pos0, freq, fp4, out,
                                                    ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void compress(const float* kv, const float* score, int tokens, int ratio, int pos0,
              float* tail_kv, float* tail_score, int slots, int tail_from, const float* norm,
              float eps, float* latent, hipStream_t stream) {
    (void)tail_from;
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_compress", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * (ratio > 1 ? 2ull : 1ull) * 512ull * 4ull + 512ull * 4ull,
        std::uint64_t(tokens) * 512ull * 4ull);
    compress_kernel<<<grid, 128, 0, stream>>>(kv, score, tokens, ratio, pos0, tail_kv, tail_score,
                                              slots, norm, eps, latent, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void compress_tail(const float* kv, const float* score, int tokens, int pos0, int tail_from,
                   float* tail_kv, float* tail_score, int slots, hipStream_t stream) {
    const int rows = tokens - tail_from;
    if (rows <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_compress_tail", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(rows) * 2ull * 512ull * 4ull, std::uint64_t(rows) * 2ull * 512ull * 4ull);
    compress_tail_kernel<<<grid, 128, 0, stream>>>(kv, score, tokens, pos0, tail_from, tail_kv,
                                                   tail_score, slots, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void latent_post(const float* latent, const float* key, int tokens, int ratio, int pos0,
                 const float* key_norm, float eps, const float* freq, std::uint8_t* index_cache,
                 std::uint8_t* index_scales, std::uint8_t* kv_cache, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_latent_post", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * (512ull + 128ull) * 4ull,
        std::uint64_t(tokens) * (kLatentRowBytes + kKeyRowBytes + kKeyScaleBytes));
    latent_post_kernel<<<grid, 128, 0, stream>>>(latent, key, tokens, ratio, pos0, key_norm, eps,
                                                 freq, index_cache, index_scales, kv_cache, ts.slot,
                                                 ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void index_scores(const float* q, const float* weights, int tokens, int heads, int ratio, int pos0,
                  const std::uint8_t* keys, const std::uint8_t* key_scales,
                  const std::uint32_t* candidate_mask, int candidate_words, int block_size,
                  int width, float weight_scale, float* scores, hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return;
    dim3 grid(static_cast<unsigned>((width + 7) / 8), static_cast<unsigned>(tokens), 1);
    const std::uint64_t cache_entries =
        std::uint64_t(tokens) * std::uint64_t((pos0 + tokens) / std::max(1, ratio));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_index_scores", grid.x, grid.y, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * heads * 128ull * 4ull +
            cache_entries * (kKeyRowBytes + kKeyScaleBytes) +
            std::uint64_t(tokens) * std::uint64_t(candidate_words) * 4ull,
        std::uint64_t(tokens) * width * 4ull);
    index_scores_kernel<<<grid, 256, 0, stream>>>(
        q, weights, tokens, heads, ratio, pos0, keys, key_scales, candidate_mask, candidate_words,
        block_size, width, weight_scale, scores, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void sparse_attention(const float* q, int tokens, int heads, int pos0, const std::uint8_t* window,
                      int ring, int window_size, const std::uint8_t* compressed,
                      const std::int32_t* topk, int k, const float* sinks, float scale, float* out,
                      hipStream_t stream, int win_start) {
    if (tokens <= 0) return;
    const unsigned blocks = static_cast<unsigned>((tokens * heads + 7) / 8);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_sparse_attention", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * heads * 512ull * 4ull +
            std::uint64_t(tokens) * heads * std::uint64_t(window_size) * kWindowRowBytes +
            (compressed != nullptr
                 ? std::uint64_t(tokens) * heads * std::uint64_t(k) * kLatentRowBytes
                 : 0ull),
        std::uint64_t(tokens) * heads * 512ull * 4ull);
    sparse_attention_kernel<<<blocks, 256, 0, stream>>>(
        q, tokens, heads, pos0, window, ring, window_size, compressed, topk, k, sinks, scale, out,
        win_start, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void attention_output(const float* o, int tokens, int heads, int groups, int pos0,
                      const float* freq, float* grouped, hipStream_t stream) {
    if (tokens <= 0) return;
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_attention_output", grid.x, grid.y, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * heads * 512ull * 4ull,
        std::uint64_t(tokens) * heads * 512ull * 4ull);
    attention_output_kernel<<<grid, 128, 0, stream>>>(o, tokens, heads, groups, pos0, freq,
                                                      grouped, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void clamped_swiglu(const float* gate, const float* up, int rows, int width, float limit,
                    float* out, hipStream_t stream) {
    if (rows <= 0 || width <= 0) return;
    const std::int64_t n = std::int64_t(rows) * width;
    const unsigned blocks = static_cast<unsigned>(std::min<std::int64_t>((n + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_clamped_swiglu", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    clamped_swiglu_kernel<<<blocks, 256, 0, stream>>>(gate, up, rows, width, limit, out, ts.slot,
                                                      ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void route(const float* logits, const float* bias, int tokens, int experts, int top_k, float scale,
           std::int32_t* ids, float* weights, hipStream_t stream) {
    if (tokens <= 0) return;
    if (experts > 512) throw std::invalid_argument("ds41::route: >512 experts");
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_route", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(experts) + experts) * 4ull,
        std::uint64_t(tokens) * top_k * 8ull);
    route_kernel<<<grid, 256, 0, stream>>>(logits, bias, tokens, experts, top_k, scale, ids,
                                           weights, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void bf16_round_inplace(float* x, std::int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>(std::min<std::int64_t>((n + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_bf16_round", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 4ull,
        std::uint64_t(n) * 4ull);
    bf16_round_kernel<<<blocks, 256, 0, stream>>>(x, n, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}
void engram_gate(float* h, const float* kv, const float* w, int tokens, int streams, int hidden,
                 float eps, hipStream_t stream) {
    if (tokens <= 0) return;
    dim3 grid(static_cast<unsigned>(streams), static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds41_engram_gate", grid.x, grid.y, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) *
            ((std::uint64_t(streams) + 1) * hidden * 4ull + hidden * 4ull),
        std::uint64_t(tokens) * streams * hidden * 4ull);
    engram_gate_kernel<<<grid, 256, 0, stream>>>(h, kv, w, tokens, streams, hidden, eps, ts.slot,
                                                 ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// DeepSeek-V4 (deepseek4) helpers
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ void ds4_fetch_state(const float* state, const float* cur,
                                                int tokens, int pos0, int pos, int state_size,
                                                int width, int col, int64_t row, float& out) {
    if (pos < 0) {
        out = 0.0f;
        return;
    }
    if (pos >= pos0 && pos - pos0 < tokens) {
        out = cur[(std::int64_t(pos - pos0) * row) + col];
    } else {
        const int slot = pos % state_size;
        out = state[(std::int64_t(slot) * row) + col];
    }
}

__device__ __forceinline__ float ds4_fetch_score(const float* state, const float* cur,
                                                 int tokens, int pos0, int pos,
                                                 int state_size, int width, int col,
                                                 int64_t row) {
    if (pos < 0) return -INFINITY;
    if (pos >= pos0 && pos - pos0 < tokens)
        return cur[(std::int64_t(pos - pos0) * row) + col];
    const int slot = pos % state_size;
    return state[(std::int64_t(slot) * row) + col];
}

__launch_bounds__(128) __global__ void overlap_pool_kernel(
    const float* __restrict__ state_kv, const float* __restrict__ state_score,
    const float* __restrict__ new_kv, const float* __restrict__ new_score,
    float* __restrict__ out, int tokens, int pos0, int width_out, int state_size,
    int b_first, int n_blocks, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int lb = int(blockIdx.x);
    if (lb >= n_blocks) return;
    const int b = b_first + lb;
    const int source_start = b * 4;
    const int64_t row = 2 * width_out;
    for (int d = int(threadIdx.x); d < width_out; d += 128) {
        float vals[8];
        float sc[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = source_start - 4 + j;
            const float s = ds4_fetch_score(state_score, new_score, tokens, pos0, pos,
                                            state_size, width_out, d, row);
            float k = 0.0f;
            if (pos >= 0)
                ds4_fetch_state(state_kv, new_kv, tokens, pos0, pos, state_size, width_out,
                                d, row, k);
            vals[j] = k;
            sc[j] = s;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = source_start + j;
            const int col = width_out + d;
            const float s = ds4_fetch_score(state_score, new_score, tokens, pos0, pos,
                                            state_size, width_out, col, row);
            float k = 0.0f;
            if (pos >= 0)
                ds4_fetch_state(state_kv, new_kv, tokens, pos0, pos, state_size, width_out,
                                col, row, k);
            vals[4 + j] = k;
            sc[4 + j] = s;
        }
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, sc[j]);
        float sum = 0.0f;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float e = expf(sc[j] - mx);
            sum += e;
            acc += e * vals[j];
        }
        out[std::int64_t(lb) * width_out + d] = sum > 0.0f ? acc / sum : 0.0f;
    }
}

__launch_bounds__(128) __global__ void hca_pool_kernel(
    const float* __restrict__ state_kv, const float* __restrict__ state_score,
    const float* __restrict__ new_kv, const float* __restrict__ new_score,
    float* __restrict__ out, int tokens, int pos0, int width, int state_size,
    int b_first, int n_blocks, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int lb = int(blockIdx.x);
    if (lb >= n_blocks) return;
    const int b = b_first + lb;
    const int source_start = b * 128;
    const int64_t row = width;
    const int tid = int(threadIdx.x);
    if (width == 512) {
        const int d0 = 4 * tid;
        float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
        for (int j = 0; j < 128; ++j) {
            const int pos = source_start + j;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sc0 = -INFINITY, sc1 = -INFINITY, sc2 = -INFINITY, sc3 = -INFINITY;
            if (pos >= pos0 && pos - pos0 < tokens) {
                const float* sp = new_score + std::int64_t(pos - pos0) * row + d0;
                sc0 = sp[0]; sc1 = sp[1]; sc2 = sp[2]; sc3 = sp[3];
            } else if (pos >= 0) {
                const int slot = pos % state_size;
                const float* sp = state_score + std::int64_t(slot) * row + d0;
                sc0 = sp[0]; sc1 = sp[1]; sc2 = sp[2]; sc3 = sp[3];
            }
            mx0 = fmaxf(mx0, sc0);
            mx1 = fmaxf(mx1, sc1);
            mx2 = fmaxf(mx2, sc2);
            mx3 = fmaxf(mx3, sc3);
        }
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int j = 0; j < 128; ++j) {
            const int pos = source_start + j;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sc0 = -INFINITY, sc1 = -INFINITY, sc2 = -INFINITY, sc3 = -INFINITY;
            if (pos >= pos0 && pos - pos0 < tokens) {
                kv = ld4(new_kv + std::int64_t(pos - pos0) * row + d0);
                const float* sp = new_score + std::int64_t(pos - pos0) * row + d0;
                sc0 = sp[0]; sc1 = sp[1]; sc2 = sp[2]; sc3 = sp[3];
            } else if (pos >= 0) {
                const int slot = pos % state_size;
                kv = ld4(state_kv + std::int64_t(slot) * row + d0);
                const float* sp = state_score + std::int64_t(slot) * row + d0;
                sc0 = sp[0]; sc1 = sp[1]; sc2 = sp[2]; sc3 = sp[3];
            }
            const float e0 = expf(sc0 - mx0), e1 = expf(sc1 - mx1);
            const float e2 = expf(sc2 - mx2), e3 = expf(sc3 - mx3);
            s0 += e0; s1 += e1; s2 += e2; s3 += e3;
            a0 += e0 * kv.x; a1 += e1 * kv.y; a2 += e2 * kv.z; a3 += e3 * kv.w;
        }
        out[std::int64_t(lb) * width + d0 + 0] = s0 > 0.0f ? a0 / s0 : 0.0f;
        out[std::int64_t(lb) * width + d0 + 1] = s1 > 0.0f ? a1 / s1 : 0.0f;
        out[std::int64_t(lb) * width + d0 + 2] = s2 > 0.0f ? a2 / s2 : 0.0f;
        out[std::int64_t(lb) * width + d0 + 3] = s3 > 0.0f ? a3 / s3 : 0.0f;
    } else {
        for (int d = tid; d < width; d += 128) {
            float mx = -INFINITY;
            for (int j = 0; j < 128; ++j) {
                const int pos = source_start + j;
                const float sc = ds4_fetch_score(state_score, new_score, tokens, pos0, pos,
                                                 state_size, width, d, row);
                mx = fmaxf(mx, sc);
            }
            float sum = 0.0f, acc = 0.0f;
            for (int j = 0; j < 128; ++j) {
                const int pos = source_start + j;
                const float sc = ds4_fetch_score(state_score, new_score, tokens, pos0, pos,
                                                 state_size, width, d, row);
                float k = 0.0f;
                if (pos >= 0)
                    ds4_fetch_state(state_kv, new_kv, tokens, pos0, pos, state_size, width, d,
                                    row, k);
                const float e = expf(sc - mx);
                sum += e;
                acc += e * k;
            }
            out[std::int64_t(lb) * width + d] = sum > 0.0f ? acc / sum : 0.0f;
        }
    }
}

__launch_bounds__(128) __global__ void compress_post_pack_kernel(
    const float* __restrict__ lat, int n_blocks, int width, int ratio, int b_base,
    const float* __restrict__ norm_w, float eps, const float* __restrict__ freq, bool is_key,
    std::uint8_t* __restrict__ kv_cache, std::uint8_t* __restrict__ key_cache,
    std::uint8_t* __restrict__ key_scales, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[4];
    const int lb = int(blockIdx.x);
    if (lb >= n_blocks) return;
    const int tid = int(threadIdx.x);
    const int at = 4 * tid;
    const int b = b_base + lb;
    const int pos = b * ratio;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (at < width) {
        v = bf16r4(ld4(lat + std::int64_t(lb) * width + at));
        ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float total = block_sum_n(ss, red, 4);
    if (at >= width) return;
    const float inv = rsqrtf(total / float(width) + eps);
    const float4 wv = ld4(norm_w + at);
    v = bf16r4(make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z,
                           v.w * inv * wv.w));
    v = bf16r4(rope4(v, at, width, float(pos), freq, false));
    float4 r;
    float sc;
    if (!is_key) {
        (void)fp4_e4m3_group(v, r, sc);
        std::uint8_t* row = kv_cache + std::int64_t(b) * kLatentRowBytes;
        *reinterpret_cast<std::uint16_t*>(row + at / 2) =
            std::uint16_t(e2m1_codes4(r));
        if ((at & 15) == 0) row[kLatent / 2 + at / 16] = std::uint8_t(e4m3_code(sc));
    } else {
        (void)fp4_e8m0_group(v, r, sc);
        *reinterpret_cast<std::uint16_t*>(key_cache + std::int64_t(b) * kKeyRowBytes +
                                          at / 2) = std::uint16_t(e2m1_codes4(r));
        if ((at & 31) == 0)
            key_scales[std::int64_t(b) * kKeyScaleBytes + at / 32] =
                std::uint8_t(e8m0_code(sc));
    }
}

__launch_bounds__(256) __global__ void state_update_kernel(
    float* __restrict__ state_kv, float* __restrict__ state_score,
    const float* __restrict__ new_kv, const float* __restrict__ new_score, int tokens,
    int width, int pos0, int state_size, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int t = int(i / width);
        const int d = int(i - std::int64_t(t) * width);
        const int slot = (pos0 + t) % state_size;
        const std::int64_t src = std::int64_t(t) * width + d;
        const std::int64_t dst = std::int64_t(slot) * width + d;
        state_kv[dst] = new_kv[src];
        state_score[dst] = new_score[src];
    }
}

__launch_bounds__(256) __global__ void route_sqrtsoftplus_given_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ ids, int tokens,
    int experts, int top_k, float scale, float clamp_min, float* __restrict__ weights,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (t >= tokens) return;
    float s[16];
    float sum = 0.0f;
    for (int k = 0; k < top_k && k < 16; ++k) {
        const int e = ids[std::int64_t(t) * top_k + k];
        float v = 0.0f;
        if (e >= 0 && e < experts) {
            const float x = logits[std::int64_t(t) * experts + e];
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            v = sqrtf(sp);
        }
        s[k] = v;
        sum += v;
    }
    const float inv = scale / fmaxf(sum, clamp_min);
    for (int k = 0; k < top_k && k < 16; ++k)
        weights[std::int64_t(t) * top_k + k] = s[k] * inv;
}

__launch_bounds__(256) __global__ void sparse_attention_v4_kernel(
    const float* __restrict__ q, int tokens, int heads, int pos0,
    const std::uint8_t* __restrict__ window, int ring, int window_size,
    const std::uint8_t* __restrict__ compressed, const std::int32_t* __restrict__ topk,
    int k, int comp_ratio, bool all_visible, const float* __restrict__ sinks, float scale,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int wid = int(blockIdx.x) * 8 + warp;
    const int total = tokens * heads;
    if (wid >= total) return;
    const int t = wid / heads;
    const int head = wid % heads;
    const int p = pos0 + t;
    const float* qrow = q + (std::int64_t(t) * heads + head) * kLatent;
    float qv[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) qv[r] = qrow[16 * lane + r];
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    float kv[16];
    const int lo = max(0, p - window_size + 1);
    for (int s = lo; s <= p; ++s) {
        const std::uint8_t* row = window + std::int64_t(s % ring) * kWindowRowBytes;
        const float sc = e8m0_value(row[kLatent + lane / 2]);
        const std::uint8_t* codes = row + 16 * lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) kv[r] = e4m3_value(codes[r]) * sc;
        attn_update(acc, qv, kv, m, l, scale);
    }
    if (compressed != nullptr) {
        if (all_visible) {
            const int visible = (p + 1) / comp_ratio;
            for (int j = 0; j < visible; ++j) {
                const std::uint8_t* row = compressed + std::int64_t(j) * kLatentRowBytes;
                const float sc = e4m3_value(row[kLatent / 2 + lane]);
                const std::uint8_t* codes = row + 8 * lane;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const unsigned b = codes[r];
                    kv[2 * r] = e2m1_value(b & 15) * sc;
                    kv[2 * r + 1] = e2m1_value(b >> 4) * sc;
                }
                attn_update(acc, qv, kv, m, l, scale);
            }
        } else {
            const std::int32_t* rowk = topk + std::int64_t(t) * k;
            for (int i = 0; i < k; ++i) {
                const int j = rowk[i];
                if (j < 0) continue;
                const std::uint8_t* row = compressed + std::int64_t(j) * kLatentRowBytes;
                const float sc = e4m3_value(row[kLatent / 2 + lane]);
                const std::uint8_t* codes = row + 8 * lane;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const unsigned b = codes[r];
                    kv[2 * r] = e2m1_value(b & 15) * sc;
                    kv[2 * r + 1] = e2m1_value(b >> 4) * sc;
                }
                attn_update(acc, qv, kv, m, l, scale);
            }
        }
    }
    const float sink = sinks[head];
    const float mf = fmaxf(m, sink);
    const float w = expf(m - mf);
    const float denom = l * w + expf(sink - mf);
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    float* orow = out + (std::int64_t(t) * heads + head) * kLatent;
#pragma unroll
    for (int r = 0; r < 16; ++r) orow[16 * lane + r] = bf16r(acc[r] * w * inv);
}

__launch_bounds__(32) __global__ void head_rmsnorm_kernel(float* __restrict__ x, int tokens,
                                                           int heads, int head_dim, float eps,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    if (row >= tokens * heads) return;
    const int lane = int(threadIdx.x);
    float* base = x + std::int64_t(row) * head_dim;
    float sum = 0.0f;
    const int per = (head_dim + 31) / 32;
    float vals[16];
    const int steps = per > 16 ? 16 : per;
    for (int i = 0; i < steps; ++i) {
        const int d = lane + 32 * i;
        const float v = d < head_dim ? base[d] : 0.0f;
        vals[i] = v;
        sum += v * v;
    }
    sum = warp_sum_32(sum);
    const float inv = rsqrtf(sum / float(head_dim) + eps);
    for (int i = 0; i < steps; ++i) {
        const int d = lane + 32 * i;
        if (d < head_dim) base[d] = vals[i] * inv;
    }
}

__launch_bounds__(256) __global__ void hc_head_pre_norm_kernel(
    const float* __restrict__ h, const float* __restrict__ mixes,
    const float* __restrict__ scale, const float* __restrict__ base, int tokens,
    int streams, int hidden, float norm_eps, float hc_eps,
    const float* __restrict__ out_weight, float eps, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int width = streams * hidden;
    const float* ht = h + std::int64_t(t) * width;
    float ss = 0.0f;
    for (int i = int(threadIdx.x); i < width; i += 256) {
        const float v = ht[i];
        ss += v * v;
    }
    const float total = block_sum_n(ss, red, 8);
    const float r = rsqrtf(total / float(width) + norm_eps);
    const float sc = scale[0];
    float pre[4];
    for (int s = 0; s < streams && s < 4; ++s)
        pre[s] = sigmoid_f32(mixes[t * streams + s] * r * sc + base[s]) + hc_eps;
    const int quads = hidden >> 2;
    const float4* wptr = nullptr;
    (void)wptr;
    float4 y[8];
    float sy = 0.0f;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
        const int i = int(threadIdx.x) + st * 256;
        if (i < quads) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < streams; ++s) {
                const float4 v = ld4(ht + std::int64_t(s) * hidden + 4 * i);
                const float pw = s < 4 ? pre[s] : 0.0f;
                acc.x += pw * v.x;
                acc.y += pw * v.y;
                acc.z += pw * v.z;
                acc.w += pw * v.w;
            }
            y[st] = bf16r4(acc);
            sy += y[st].x * y[st].x + y[st].y * y[st].y + y[st].z * y[st].z +
                  y[st].w * y[st].w;
        }
    }
    const float total_y = block_sum_n(sy, red, 8);
    const float inv = rsqrtf(total_y / float(hidden) + eps);
#pragma unroll
    for (int st = 0; st < 8; ++st) {
        const int i = int(threadIdx.x) + st * 256;
        if (i >= quads) continue;
        const float4 wv = ld4(out_weight + 4 * i);
        const float4 o = bf16r4(make_float4(y[st].x * inv * wv.x, y[st].y * inv * wv.y,
                                            y[st].z * inv * wv.z, y[st].w * inv * wv.w));
        st4(out + std::int64_t(t) * hidden + 4 * i, o);
    }
}

} // namespace

void overlap_pool_f32(const float* state_kv, const float* state_score,
                      const float* new_kv, const float* new_score, float* out, int tokens,
                      int pos0, int width_out, int state_size, int b_first, int n_blocks,
                      hipStream_t stream) {
    if (n_blocks <= 0) return;
    const unsigned grid = static_cast<unsigned>(n_blocks);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_overlap_pool", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(n_blocks) * width_out * 16ull,
        std::uint64_t(n_blocks) * width_out * 4ull);
    overlap_pool_kernel<<<grid, 128, 0, stream>>>(state_kv, state_score, new_kv, new_score,
                                                  out, tokens, pos0, width_out, state_size,
                                                  b_first, n_blocks, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void hca_pool_f32(const float* state_kv, const float* state_score, const float* new_kv,
                  const float* new_score, float* out, int tokens, int pos0, int width,
                  int state_size, int b_first, int n_blocks, hipStream_t stream) {
    if (n_blocks <= 0) return;
    const unsigned grid = static_cast<unsigned>(n_blocks);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_hca_pool", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(n_blocks) * 128ull * width * 8ull,
        std::uint64_t(n_blocks) * width * 4ull);
    hca_pool_kernel<<<grid, 128, 0, stream>>>(state_kv, state_score, new_kv, new_score, out,
                                              tokens, pos0, width, state_size, b_first,
                                              n_blocks, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void compress_post_pack_f32(const float* lat, int n_blocks, int width, int ratio, int b_base,
                            const float* norm_w, float eps, const float* freq, bool is_key,
                            std::uint8_t* kv_cache, std::uint8_t* key_cache,
                            std::uint8_t* key_scales, hipStream_t stream) {
    if (n_blocks <= 0) return;
    const unsigned grid = static_cast<unsigned>(n_blocks);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_comp_post_pack", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(n_blocks) * width * 4ull,
        std::uint64_t(n_blocks) * (is_key ? 68ull : 288ull));
    compress_post_pack_kernel<<<grid, 128, 0, stream>>>(
        lat, n_blocks, width, ratio, b_base, norm_w, eps, freq, is_key, kv_cache, key_cache,
        key_scales, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void state_update_f32(float* state_kv, float* state_score, const float* new_kv,
                      const float* new_score, int tokens, int width, int pos0, int state_size,
                      hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_state_update", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 8ull);
    state_update_kernel<<<blocks, 256, 0, stream>>>(state_kv, state_score, new_kv, new_score,
                                                    tokens, width, pos0, state_size,
                                                    ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void route_sqrtsoftplus_given_f32(const float* logits, const int* ids, int tokens, int experts,
                                  int top_k, float scale, float clamp_min, float* weights,
                                  hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned blocks = static_cast<unsigned>((tokens + 255) / 256);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_route_given", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (experts * 4ull + top_k * 4ull),
        std::uint64_t(tokens) * top_k * 4ull);
    route_sqrtsoftplus_given_kernel<<<blocks, 256, 0, stream>>>(
        logits, ids, tokens, experts, top_k, scale, clamp_min, weights, ts.slot,
        ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void sparse_attention_v4(const float* q, int tokens, int heads, int pos0,
                         const std::uint8_t* window, int ring, int window_size,
                         const std::uint8_t* compressed, const std::int32_t* topk, int k,
                         int comp_ratio, bool all_visible, const float* sinks, float scale,
                         float* out, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    const int warps = tokens * heads;
    const unsigned grid = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_sparse_attention", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * heads * kLatent * 4ull,
        std::uint64_t(tokens) * heads * kLatent * 4ull);
    sparse_attention_v4_kernel<<<grid, 256, 0, stream>>>(
        q, tokens, heads, pos0, window, ring, window_size, compressed, topk, k, comp_ratio,
        all_visible, sinks, scale, out, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void head_rmsnorm_f32(float* x, int tokens, int heads, int head_dim, float eps,
                      hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_head_rmsnorm", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * head_dim * 8ull,
        std::uint64_t(tokens) * heads * head_dim * 4ull);
    head_rmsnorm_kernel<<<grid, 32, 0, stream>>>(x, tokens, heads, head_dim, eps, ts.slot,
                                                 ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void hc_head_pre_norm_f32(const float* h, const float* mixes, const float* scale,
                          const float* base, int tokens, int streams, int hidden,
                          float norm_eps, float hc_eps, const float* out_weight, float eps,
                          float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_hc_head_pre_norm", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * streams * hidden * 4ull,
        std::uint64_t(tokens) * hidden * 4ull);
    hc_head_pre_norm_kernel<<<grid, 256, 0, stream>>>(
        h, mixes, scale, base, tokens, streams, hidden, norm_eps, hc_eps, out_weight, eps, out,
        ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::engine::ops::ds41
