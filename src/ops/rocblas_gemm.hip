#include "ops/ggml_kernels.h"
#include "ops/ggml_quant.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#ifdef ROCMINFER_HAS_ROCBLAS
#include <rocblas/rocblas.h>
#endif

namespace rocminfer::ops::ggml {

#ifdef ROCMINFER_HAS_ROCBLAS
namespace {

__global__ void f32_to_f16_vec_kernel(const float* __restrict__ src,
                                      __half* __restrict__ dst, std::size_t n) {
    const std::size_t idx = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        *reinterpret_cast<__half2*>(dst + idx) = h0;
        *reinterpret_cast<__half2*>(dst + idx + 2) = h1;
    } else {
        for (std::size_t i = idx; i < n; ++i) dst[i] = __float2half_rn(src[i]);
    }
}

__global__ void f16_to_f32_strided_kernel(const __half* __restrict__ src,
                                          int strip_rows, int tokens,
                                          float* __restrict__ dst, int out_stride) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int total = strip_rows * tokens;
    if (idx >= total) return;
    const int t = idx / strip_rows;
    const int r = idx - t * strip_rows;
    dst[std::size_t(t) * std::size_t(out_stride) + std::size_t(r)] =
        __half2float(src[idx]);
}

__global__ void f16_to_f32_strided_vec2_kernel(const __half2* __restrict__ src,
                                               int strip_rows2, int tokens,
                                               float2* __restrict__ dst,
                                               int out_stride2) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int total = strip_rows2 * tokens;
    if (idx >= total) return;
    const int t = idx / strip_rows2;
    const int r = idx - t * strip_rows2;
    dst[std::size_t(t) * std::size_t(out_stride2) + std::size_t(r)] =
        __half22float2(src[idx]);
}

__global__ void dequant_q8_0_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                           int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 5;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 3;   // 32 blocks per 256-thread WG
    const int sub = tid & 7;        // 4 elements per thread
    const int b = int(blockIdx.x) * 32 + b_local;
    if (b >= total_blocks) return;
    const std::uint8_t* blk = src + std::uint64_t(b) * 34ull;
    const float d = detail::half_at(blk);
    const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(blk + 2 + sub * 4);
    __half* out = dst + std::uint64_t(b) * 32ull + sub * 4;
    out[0] = __float2half_rn(d * float(qs[0]));
    out[1] = __float2half_rn(d * float(qs[1]));
    out[2] = __float2half_rn(d * float(qs[2]));
    out[3] = __float2half_rn(d * float(qs[3]));
}

__global__ void dequant_q4_0_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                           int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 5;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 4;   // 16 blocks per 256-thread WG
    const int j = tid & 15;
    const int b = int(blockIdx.x) * 16 + b_local;
    if (b >= total_blocks) return;
    const std::uint8_t* blk = src + std::uint64_t(b) * 18ull;
    const float d = detail::half_at(blk);
    const unsigned q = blk[2 + j];
    __half* out = dst + std::uint64_t(b) * 32ull;
    out[j] = __float2half_rn(d * float(int(q & 15u) - 8));
    out[j + 16] = __float2half_rn(d * float(int(q >> 4) - 8));
}

__global__ void dequant_mxfp4_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                            int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 5;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 4;   // 16 blocks per 256-thread WG
    const int j = tid & 15;
    const int b = int(blockIdx.x) * 16 + b_local;
    if (b >= total_blocks) return;
    const std::uint8_t* blk = src + std::uint64_t(b) * 17ull;
    const float d = mxfp4_e8m0(blk[0]);
    const unsigned q = blk[1 + j];
    __half* out = dst + std::uint64_t(b) * 32ull;
    out[j] = __float2half_rn(nvfp4_e2m1(int(q & 15u)) * d);
    out[j + 16] = __float2half_rn(nvfp4_e2m1(int(q >> 4)) * d);
}

__global__ void dequant_q4_k_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                           int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 8;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 5;   // 8 superblocks per 256-thread WG
    const int lane = tid & 31;
    const int b = int(blockIdx.x) * 8 + b_local;
    if (b >= total_blocks) return;
    const int il = lane >> 3;       // 0..3
    const int ir = lane & 7;        // 0..7
    const std::uint8_t* blk = src + std::uint64_t(b) * 144ull;
    const uint4 head = *reinterpret_cast<const uint4*>(blk);
    const float dall = dev::fp16_to_f32(static_cast<std::uint16_t>(head.x));
    const float dmin = dev::fp16_to_f32(static_cast<std::uint16_t>(head.x >> 16));
    int sc0, mn0, sc1, mn1;
    detail::k_scale_min6(head.y, head.z, head.w, il, sc0, mn0, sc1, mn1);
    const float d1 = dall * float(sc0), m1 = dmin * float(mn0);
    const float d2 = dall * float(sc1), m2 = dmin * float(mn1);
    const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(blk + 16 + 32 * il + 4 * ir);
    __half* out = dst + std::uint64_t(b) * 256ull + 64 * il + 4 * ir;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned byte = (q4 >> (8 * j)) & 0xFFu;
        out[j] = __float2half_rn(d1 * float(byte & 15u) - m1);
        out[j + 32] = __float2half_rn(d2 * float(byte >> 4) - m2);
    }
}

__global__ void dequant_q5_k_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                           int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 8;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 5;   // 8 superblocks per 256-thread WG
    const int lane = tid & 31;
    const int b = int(blockIdx.x) * 8 + b_local;
    if (b >= total_blocks) return;
    const int il = lane >> 3;
    const int ir = lane & 7;
    const std::uint8_t* blk = src + std::uint64_t(b) * 176ull;
    const uint4 head = *reinterpret_cast<const uint4*>(blk);
    const float dall = dev::fp16_to_f32(static_cast<std::uint16_t>(head.x));
    const float dmin = dev::fp16_to_f32(static_cast<std::uint16_t>(head.x >> 16));
    int sc0, mn0, sc1, mn1;
    detail::k_scale_min6(head.y, head.z, head.w, il, sc0, mn0, sc1, mn1);
    const float d1 = dall * float(sc0), m1 = dmin * float(mn0);
    const float d2 = dall * float(sc1), m2 = dmin * float(mn1);
    const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
    const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
    const int bit0 = 2 * il, bit1 = 2 * il + 1;
    __half* out = dst + std::uint64_t(b) * 256ull + 64 * il + 4 * ir;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned byte = (q4 >> (8 * j)) & 0xFFu;
        const unsigned hb = (qh >> (8 * j)) & 0xFFu;
        const int v0 = int(byte & 15u) | (int((hb >> bit0) & 1u) << 4);
        const int v1 = int(byte >> 4) | (int((hb >> bit1) & 1u) << 4);
        out[j] = __float2half_rn(d1 * float(v0) - m1);
        out[j + 32] = __float2half_rn(d2 * float(v1) - m2);
    }
}

__global__ void dequant_q6_k_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                           int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 8;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 5;   // 8 superblocks per 256-thread WG
    const int lane = tid & 31;
    const int b = int(blockIdx.x) * 8 + b_local;
    if (b >= total_blocks) return;
    const std::uint8_t* blk = src + std::uint64_t(b) * 210ull;
    const float d0 = detail::half_at(blk + 208);
    const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
    __half* out = dst + std::uint64_t(b) * 256ull;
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
        const std::uint32_t qlb = detail::load_bytes<std::uint32_t>(blk + ql_off);
        const std::uint32_t qhb = detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
        const float ds = d0 * float(sc[g]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned qlj = (qlb >> (8 * j)) & 0xFFu;
            const unsigned nib = (h >= 4) ? (qlj >> 4) : (qlj & 15u);
            const unsigned hb = (((qhb >> (8 * j)) & 0xFFu) >> shift) & 3u;
            const int v = int(nib | (hb << 4)) - 32;
            out[c * 4 + j] = __float2half_rn(ds * float(v));
        }
    }
}

__global__ void dequant_pq2_0_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                            int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 7;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 5;   // 8 blocks of 128 elems per 256-thread WG
    const int lane = tid & 31;
    const int b = int(blockIdx.x) * 8 + b_local;
    if (b >= total_blocks) return;
    const std::uint8_t* blk = src + std::uint64_t(b) * 34ull;
    const float d = detail::half_at(blk);
    const unsigned q = blk[2 + lane];
    __half* out = dst + std::uint64_t(b) * 128ull + lane * 4;
    out[0] = __float2half_rn(d * float(int(q & 3u) - 1));
    out[1] = __float2half_rn(d * float(int((q >> 2) & 3u) - 1));
    out[2] = __float2half_rn(d * float(int((q >> 4) & 3u) - 1));
    out[3] = __float2half_rn(d * float(int((q >> 6) & 3u) - 1));
}

__global__ void dequant_ptq1_0_to_f16_kernel(const std::uint8_t* __restrict__ src,
                                             int rows, int k, __half* __restrict__ dst) {
    const int blocks_per_row = k >> 7;
    const int total_blocks = rows * blocks_per_row;
    const int tid = int(threadIdx.x);
    const int b_local = tid >> 5;   // 8 blocks of 128 elems per 256-thread WG
    const int lane = tid & 31;
    const int b = int(blockIdx.x) * 8 + b_local;
    if (b >= total_blocks) return;
    const std::uint8_t* blk = src + std::uint64_t(b) * 28ull;
    const float d = detail::half_at(blk + 26);
    __half* out = dst + std::uint64_t(b) * 128ull;
    static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int j = lane + pass * 32;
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
        out[j] = __float2half_rn(d * float(digit - 1));
    }
}

struct RocblasState {
    rocblas_handle handle = nullptr;
    bool failed = false;
    __half* w_f16 = nullptr;
    std::size_t w_cap = 0;
    __half* x_f16 = nullptr;
    std::size_t x_cap = 0;
    __half* c_f16 = nullptr;
    std::size_t c_cap = 0;
    float* tmp_f32 = nullptr;
    std::size_t tmp_cap = 0;

    ~RocblasState() {
        if (w_f16) (void)hipFree(w_f16);
        if (x_f16) (void)hipFree(x_f16);
        if (c_f16) (void)hipFree(c_f16);
        if (tmp_f32) (void)hipFree(tmp_f32);
        if (handle) (void)rocblas_destroy_handle(handle);
    }

    bool ensure_handle() {
        if (handle) return true;
        if (failed) return false;
        const rocblas_status st = rocblas_create_handle(&handle);
        if (st != rocblas_status_success) {
            std::fprintf(stderr, "[rocblas] rocblas_create_handle failed: %d\n", int(st));
            failed = true;
            return false;
        }
        return true;
    }

    template <class T>
    bool ensure_buf(T*& ptr, std::size_t& cap, std::size_t need) {
        if (need <= cap) return true;
        if (ptr) {
            (void)hipDeviceSynchronize();
            (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if (hipMalloc(reinterpret_cast<void**>(&ptr), need * sizeof(T)) != hipSuccess) {
            return false;
        }
        cap = need;
        return true;
    }
};

RocblasState& state() {
    static RocblasState s;
    return s;
}

std::size_t quant_row_bytes(std::uint32_t type, int k) {
    switch (type) {
    case kQ8_0: return std::size_t(k >> 5) * 34ull;
    case kQ4_0: return std::size_t(k >> 5) * 18ull;
    case kMXFP4: return std::size_t(k >> 5) * 17ull;
    case kQ4_K: return std::size_t(k >> 8) * 144ull;
    case kQ5_K: return std::size_t(k >> 8) * 176ull;
    case kQ6_K: return std::size_t(k >> 8) * 210ull;
    case kQ4_1: return std::size_t(k >> 5) * 20ull;
    case kQ5_0: return std::size_t(k >> 5) * 22ull;
    case kQ5_1: return std::size_t(k >> 5) * 24ull;
    case kIQ4_NL: return std::size_t(k >> 5) * 18ull;
    case kQ2_K: return std::size_t(k >> 8) * 84ull;
    case kQ3_K: return std::size_t(k >> 8) * 110ull;
    case kPQ2_0: return std::size_t(k >> 7) * 34ull;
    case kPTQ1_0: return std::size_t(k >> 7) * 28ull;
    case kTQ1_0: return std::size_t(k >> 8) * 54ull;
    case kTQ2_0: return std::size_t(k >> 8) * 66ull;
    case kF16:
    case kBF16: return std::size_t(k) * 2ull;
    case kF32: return std::size_t(k) * 4ull;
    default: return 0;
    }
}

bool dequant_strip_to_f16(std::uint32_t type, const std::uint8_t* w_strip, int strip_rows,
                          int k, __half* dst_f16, RocblasState& s, hipStream_t stream) {
    const std::size_t elems = std::size_t(strip_rows) * std::size_t(k);
    switch (type) {
    case kQ8_0: {
        const int blocks = strip_rows * (k >> 5);
        dequant_q8_0_to_f16_kernel<<<(blocks + 31) / 32, 256, 0, stream>>>(
            w_strip, strip_rows, k, dst_f16);
        return hipGetLastError() == hipSuccess;
    }
    case kQ4_0: {
        const int blocks = strip_rows * (k >> 5);
        dequant_q4_0_to_f16_kernel<<<(blocks + 15) / 16, 256, 0, stream>>>(
            w_strip, strip_rows, k, dst_f16);
        return hipGetLastError() == hipSuccess;
    }
    case kMXFP4: {
        const int blocks = strip_rows * (k >> 5);
        dequant_mxfp4_to_f16_kernel<<<(blocks + 15) / 16, 256, 0, stream>>>(
            w_strip, strip_rows, k, dst_f16);
        return hipGetLastError() == hipSuccess;
    }
    case kQ4_K:
        if ((k & 255) != 0) return false;
        {
            const int blocks = strip_rows * (k >> 8);
            dequant_q4_k_to_f16_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(
                w_strip, strip_rows, k, dst_f16);
            return hipGetLastError() == hipSuccess;
        }
    case kQ5_K:
        if ((k & 255) != 0) return false;
        {
            const int blocks = strip_rows * (k >> 8);
            dequant_q5_k_to_f16_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(
                w_strip, strip_rows, k, dst_f16);
            return hipGetLastError() == hipSuccess;
        }
    case kQ6_K:
        if ((k & 255) != 0) return false;
        {
            const int blocks = strip_rows * (k >> 8);
            dequant_q6_k_to_f16_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(
                w_strip, strip_rows, k, dst_f16);
            return hipGetLastError() == hipSuccess;
        }
    case kPQ2_0:
        if ((k & 127) != 0) return false;
        {
            const int blocks = strip_rows * (k >> 7);
            dequant_pq2_0_to_f16_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(
                w_strip, strip_rows, k, dst_f16);
            return hipGetLastError() == hipSuccess;
        }
    case kPTQ1_0:
        if ((k & 127) != 0) return false;
        {
            const int blocks = strip_rows * (k >> 7);
            dequant_ptq1_0_to_f16_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(
                w_strip, strip_rows, k, dst_f16);
            return hipGetLastError() == hipSuccess;
        }
    case kF16:
        return hipMemcpyAsync(dst_f16, w_strip, elems * 2ull, hipMemcpyDeviceToDevice,
                              stream) == hipSuccess;
    default: {
        if (!s.ensure_buf(s.tmp_f32, s.tmp_cap, elems)) return false;
        dequant_rows_f32(type, w_strip, strip_rows, k, s.tmp_f32, stream);
        const std::size_t grid = (elems + 1023) / 1024;
        f32_to_f16_vec_kernel<<<static_cast<unsigned>(grid), 256, 0, stream>>>(
            s.tmp_f32, dst_f16, elems);
        return hipGetLastError() == hipSuccess;
    }
    }
}

} // namespace
#endif // ROCMINFER_HAS_ROCBLAS

bool rocblas_matmul_quant_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                              const float* x_dev, int tokens, int out_stride,
                              float* out_dev, hipStream_t stream) {
#ifndef ROCMINFER_HAS_ROCBLAS
    (void)type; (void)w_dev; (void)rows; (void)k; (void)x_dev;
    (void)tokens; (void)out_stride; (void)out_dev; (void)stream;
    return false;
#else
    if (!w_dev || !x_dev || !out_dev || rows <= 0 || k <= 0 || tokens <= 0 ||
        (k & 31) != 0)
        return false;
    const std::size_t row_bytes = quant_row_bytes(type, k);
    if (row_bytes == 0) return false;
    if ((type == kQ4_K || type == kQ5_K || type == kQ6_K || type == kQ2_K ||
         type == kQ3_K || type == kTQ1_0 || type == kTQ2_0) &&
        (k & 255) != 0)
        return false;
    if ((type == kPQ2_0 || type == kPTQ1_0) && (k & 127) != 0)
        return false;

    RocblasState& s = state();
    if (!s.ensure_handle()) return false;

    const std::size_t x_elems = std::size_t(tokens) * std::size_t(k);
    const int strip_max = std::min(rows, 4096);
    const std::size_t w_elems = std::size_t(strip_max) * std::size_t(k);
    const std::size_t c_elems = std::size_t(strip_max) * std::size_t(tokens);
    if (!s.ensure_buf(s.x_f16, s.x_cap, x_elems)) return false;
    if (!s.ensure_buf(s.w_f16, s.w_cap, w_elems)) return false;
    if (!s.ensure_buf(s.c_f16, s.c_cap, c_elems)) return false;

    const unsigned x_grid = static_cast<unsigned>((x_elems + 1023) / 1024);
    f32_to_f16_vec_kernel<<<x_grid, 256, 0, stream>>>(x_dev, s.x_f16, x_elems);
    if (hipGetLastError() != hipSuccess) return false;

    if (rocblas_set_stream(s.handle, stream) != rocblas_status_success) return false;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const auto* w_base = static_cast<const std::uint8_t*>(w_dev);
    for (int row0 = 0; row0 < rows; row0 += strip_max) {
        const int strip_rows = std::min(strip_max, rows - row0);
        const std::uint8_t* w_strip = w_base + std::size_t(row0) * row_bytes;
        if (!dequant_strip_to_f16(type, w_strip, strip_rows, k, s.w_f16, s, stream))
            return false;
        // Row-major out[tokens, rows] = X[tokens, k] * W[rows, k]^T
        // == Col-major out^T[rows, tokens] = W^T[rows, k] * X[k, tokens].
        // Use HH_HPA (f16 in/out, f32 compute) to hit the tuned gfx1031.co Tensile
        // assembly; HS_HPA only ships the slow fallback HSACO on gfx1031.
        const rocblas_status st = rocblas_gemm_ex(
            s.handle, rocblas_operation_transpose, rocblas_operation_none,
            strip_rows, tokens, k, &alpha,
            s.w_f16, rocblas_datatype_f16_r, k,
            s.x_f16, rocblas_datatype_f16_r, k,
            &beta,
            s.c_f16, rocblas_datatype_f16_r, strip_rows,
            s.c_f16, rocblas_datatype_f16_r, strip_rows,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (st != rocblas_status_success) {
            std::fprintf(stderr, "[rocblas] rocblas_gemm_ex failed: %d (m=%d n=%d k=%d)\n",
                         int(st), strip_rows, tokens, k);
            return false;
        }
        float* dst = out_dev + row0;
        const bool vec2_ok =
            ((strip_rows & 1) == 0) && ((out_stride & 1) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u);
        if (vec2_ok) {
            const int sr2 = strip_rows >> 1;
            const int total2 = sr2 * tokens;
            f16_to_f32_strided_vec2_kernel<<<(total2 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const __half2*>(s.c_f16), sr2, tokens,
                reinterpret_cast<float2*>(dst), out_stride >> 1);
        } else {
            const int total = strip_rows * tokens;
            f16_to_f32_strided_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                s.c_f16, strip_rows, tokens, dst, out_stride);
        }
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
#endif
}

} // namespace rocminfer::ops::ggml
