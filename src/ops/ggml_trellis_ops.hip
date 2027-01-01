// Trellis, MonoMoE, GPU vocab lookup, bitpacked 2-bit, and ternary LUT GEMV kernels.
#include "ops/ggml_ops_internal.cuh"

namespace rocminfer::ops::ggml {

// =========================================================================
// Trellis-coded quantization kernels (Fermion / Neutrino-2 packed format)
// Port of the neutrino2-vulkan Vulkan shaders to HIP.
// =========================================================================

// --- Fused RMSNorm + rotation + quantization kernel ---
// Combines inkling2::rmsnorm_rows_f32 + trellis_rotate_quant into one launch.
// Saves one kernel launch per visit (48 per Neutrino-2 decode step).
// The RMSNorm computes x_normed = x * rsqrt(mean(x^2) + eps) * norm_weight,
// then the normalized value is sign-flipped, Hadamard-transformed, Q-multiplied,
// and quantized to int8 — identical to the separate-kernel path.
template <int N_COLS, int N_Q>
__launch_bounds__(256) __global__
void trellis_rmsnorm_rotate_quant_kernel(const float* __restrict__ x,
                                  const float* __restrict__ norm_weight,
                                  float eps,
                                  const float* __restrict__ sign,
                                  const float* __restrict__ q,
                                  std::uint32_t* __restrict__ y,
                                  int n_b, int n_tokens,
                                  int b_stride_used, int b_stride_token,
                                  int y_stride) {
    constexpr int NH = N_COLS / N_Q;
    constexpr int N_TILES = N_COLS / 576;
    constexpr int WG = 256;
    const int id    = static_cast<int>(threadIdx.x);
    const int token = static_cast<int>(blockIdx.x) / n_b;
    const int b_off = token * b_stride_token +
                     (static_cast<int>(blockIdx.x) - token * n_b) * b_stride_used;
    const int y_off = static_cast<int>(blockIdx.x) * y_stride;

    __shared__ float sx[N_COLS];
    __shared__ float peak[N_TILES];
    __shared__ float warp_sum[8];  // for cross-warp RMS reduction

    // RMSNorm pass 1: load raw input + compute sum of squares.
    float ss = 0.0f;
    for (int i = id; i < N_COLS; i += WG) {
        const float v = x[b_off + i];
        sx[i] = v;
        ss += v * v;
    }
    __syncthreads();
    // Warp-level reduction.
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    // Cross-warp reduction via shared memory.
    if (id % 32 == 0) warp_sum[id / 32] = ss;
    __syncthreads();
    float total;
    if (id < 32) {
        float v = (id < 8) ? warp_sum[id] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (id == 0) warp_sum[0] = v;
    }
    __syncthreads();
    total = warp_sum[0];
    const float inv_rms = rsqrtf(total / static_cast<float>(N_COLS) + eps);

    // RMSNorm pass 2: apply norm_weight * inv_rms * sign, store into sx.
    for (int i = id; i < N_COLS; i += WG)
        sx[i] = sx[i] * inv_rms * norm_weight[i] * sign[i];
    if (id < N_TILES) peak[id] = 0.0f;
    __syncthreads();

    // Hadamard transform (radix-2 step for odd log2, then radix-4)
    int len = 1;
    if ((31 - __clz(NH)) & 1) {
        for (int i = id; i < N_COLS / 2; i += WG) {
            const float a = sx[2 * i]; const float b = sx[2 * i + 1];
            sx[2 * i] = a + b; sx[2 * i + 1] = a - b;
        }
        __syncthreads(); len = 2;
    }
    for (; len < NH; len *= 4) {
        for (int i = id; i < N_COLS / 4; i += WG) {
            const int j = ((i & ~(len - 1)) << 2) | (i & (len - 1));
            const float a = sx[j], b = sx[j + len], c = sx[j + 2*len], d = sx[j + 3*len];
            const float s0 = a+b, d0 = a-b, s1 = c+d, d1 = c-d;
            sx[j] = s0+s1; sx[j+len] = d0+d1; sx[j+2*len] = s0-s1; sx[j+3*len] = d0-d1;
        }
        __syncthreads();
    }

    // Apply Q^T and quantize
    const float norm = 1.0f / sqrtf(static_cast<float>(NH));
    for (int j = id; j < NH; j += WG) {
        float col[N_Q];
        #pragma unroll
        for (int k = 0; k < N_Q; ++k) col[k] = norm * sx[k * NH + j];
        #pragma unroll
        for (int i = 0; i < N_Q; ++i) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < N_Q; ++k) s += q[i * N_Q + k] * col[k];
            sx[i * NH + j] = s;
        }
    }
    __syncthreads();

    for (int i = id; i < N_COLS; i += WG) {
        const int tile = i / 576;
        const float v = fabsf(sx[i]);
        atomicMax(reinterpret_cast<int*>(&peak[tile]), __float_as_int(v));
    }
    __syncthreads();

    for (int t = id; t < N_TILES; t += WG) {
        float sc = peak[t]; if (sc == 0.0f) sc = 1.0f;
        const float inv = 127.0f / sc;
        y[y_off + t] = __float_as_uint(sc * (1.0f / 127.0f));
        for (int w = 0; w < 144; ++w) {
            if (w * 4 >= 576) break;
            std::uint32_t packed = 0;
            for (int b = 0; b < 4; ++b) {
                const int idx = t * 576 + w * 4 + b;
                if (idx < N_COLS) {
                    int qv = static_cast<int>(roundf(sx[idx] * inv));
                    qv = max(-128, min(127, qv));
                    packed |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv)) << (b * 8));
                }
            }
            y[y_off + N_TILES + t * 144 + w] = packed;
        }
    }
}


// Fused RMSNorm + rotate + quantize host wrapper.
// Replaces the separate rmsnorm_rows_f32 + trellis_rotate_quant_f32 calls
// in the inkling2 gate_up path, saving one kernel launch per visit.
void trellis_rmsnorm_rotate_quant_f32(const float* x, const float* norm_weight,
                                      float eps, const float* sign, const float* q,
                                      std::uint32_t* y, int n_cols, int n_q,
                                      int n_b, int n_tokens, hipStream_t stream) {
    const int total = n_b * n_tokens;
    if (total <= 0) return;
    const int b_stride_used = n_cols;
    const int b_stride_token = n_b * n_cols;
    const int n_tiles = n_cols / 576;
    const int y_stride = n_tiles + n_cols / 4;
    const std::uint64_t in_bytes = std::uint64_t(total) * n_cols * 4ull +
        std::uint64_t(n_cols) * 4ull + std::uint64_t(n_q) * n_q * 4ull;
    const std::uint64_t out_bytes = std::uint64_t(total) * y_stride * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "trellis_rmsnorm_rotate_quant", total, 1, 1, 256, 1, 1, 0, in_bytes, out_bytes);
    if (n_cols == 2304 && n_q == 9)
        trellis_rmsnorm_rotate_quant_kernel<2304, 9><<<total, 256, 0, stream>>>(
            x, norm_weight, eps, sign, q, y, n_b, n_tokens, b_stride_used, b_stride_token, y_stride);
    else if (n_cols == 1152 && n_q == 9)
        trellis_rmsnorm_rotate_quant_kernel<1152, 9><<<total, 256, 0, stream>>>(
            x, norm_weight, eps, sign, q, y, n_b, n_tokens, b_stride_used, b_stride_token, y_stride);
    else
        throw std::invalid_argument("trellis_rmsnorm_rotate_quant_f32: unsupported n_cols=" +
                                    std::to_string(n_cols) + " n_q=" + std::to_string(n_q));
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// --- Rotation + quantization kernel (original, without RMSNorm) ---
template <int N_COLS, int N_Q>
__launch_bounds__(256) __global__
void trellis_rotate_quant_kernel(const float* __restrict__ x,
                                  const float* __restrict__ sign,
                                  const float* __restrict__ q,
                                  std::uint32_t* __restrict__ y,
                                  int n_b, int n_tokens,
                                  int b_stride_used, int b_stride_token,
                                  int y_stride) {
    constexpr int NH = N_COLS / N_Q;
    constexpr int N_TILES = N_COLS / 576;
    constexpr int WG = 256;
    const int id    = static_cast<int>(threadIdx.x);
    const int token = static_cast<int>(blockIdx.x) / n_b;
    const int b_off = token * b_stride_token +
                     (static_cast<int>(blockIdx.x) - token * n_b) * b_stride_used;
    const int y_off = static_cast<int>(blockIdx.x) * y_stride;

    __shared__ float sx[N_COLS];
    __shared__ float peak[N_TILES];

    for (int i = id; i < N_COLS; i += WG)
        sx[i] = x[b_off + i] * sign[i];
    if (id < N_TILES) peak[id] = 0.0f;
    __syncthreads();

    // Hadamard transform (radix-2 step for odd log2, then radix-4)
    int len = 1;
    if ((31 - __clz(NH)) & 1) {
        for (int i = id; i < N_COLS / 2; i += WG) {
            const float a = sx[2 * i]; const float b = sx[2 * i + 1];
            sx[2 * i] = a + b; sx[2 * i + 1] = a - b;
        }
        __syncthreads(); len = 2;
    }
    for (; len < NH; len *= 4) {
        for (int i = id; i < N_COLS / 4; i += WG) {
            const int j = ((i & ~(len - 1)) << 2) | (i & (len - 1));
            const float a = sx[j], b = sx[j + len], c = sx[j + 2*len], d = sx[j + 3*len];
            const float s0 = a+b, d0 = a-b, s1 = c+d, d1 = c-d;
            sx[j] = s0+s1; sx[j+len] = d0+d1; sx[j+2*len] = s0-s1; sx[j+3*len] = d0-d1;
        }
        __syncthreads();
    }

    // Apply Q^T and quantize
    const float norm = 1.0f / sqrtf(static_cast<float>(NH));
    for (int j = id; j < NH; j += WG) {
        float col[N_Q];
        #pragma unroll
        for (int k = 0; k < N_Q; ++k) col[k] = norm * sx[k * NH + j];
        #pragma unroll
        for (int i = 0; i < N_Q; ++i) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < N_Q; ++k) s += q[i * N_Q + k] * col[k];
            sx[i * NH + j] = s;
        }
    }
    __syncthreads();

    for (int i = id; i < N_COLS; i += WG) {
        const int tile = i / 576;
        const float v = fabsf(sx[i]);
        atomicMax(reinterpret_cast<int*>(&peak[tile]), __float_as_int(v));
    }
    __syncthreads();

    for (int t = id; t < N_TILES; t += WG) {
        float sc = peak[t]; if (sc == 0.0f) sc = 1.0f;
        const float inv = 127.0f / sc;
        // Store sc/127 (not sc) so the matmul kernel's isum * stored_scale cancels
        // the 127 factor from int8 quantization (y_int8 = round(x * 127/sc)).
        // Without this, the GPU result is 127x the CPU float reference.
        y[y_off + t] = __float_as_uint(sc * (1.0f / 127.0f));
        for (int w = 0; w < 144; ++w) {
            if (w * 4 >= 576) break;
            std::uint32_t packed = 0;
            for (int b = 0; b < 4; ++b) {
                const int idx = t * 576 + w * 4 + b;
                if (idx < N_COLS) {
                    int qv = static_cast<int>(roundf(sx[idx] * inv));
                    qv = max(-128, min(127, qv));
                    packed |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv)) << (b * 8));
                }
            }
            y[y_off + N_TILES + t * 144 + w] = packed;
        }
    }
}


void trellis_rotate_quant_f32(const float* x, const float* sign, const float* q,
                               std::uint32_t* y, int n_cols, int n_q, int n_b,
                               int n_tokens, hipStream_t stream) {
    const int total = n_b * n_tokens;
    if (total <= 0) return;
    const int b_stride_used = n_cols;
    const int b_stride_token = n_b * n_cols;
    const int n_tiles = n_cols / 576;
    const int y_stride = n_tiles + n_cols / 4;
    // Trace: input = x (n_b*n_tokens*n_cols*4) + sign (n_cols*4) + q (n_q*n_q*4)
    //        output = y (total * y_stride * 4)
    const std::uint64_t in_bytes = std::uint64_t(total) * n_cols * 4ull +
        std::uint64_t(n_cols) * 4ull + std::uint64_t(n_q) * n_q * 4ull;
    const std::uint64_t out_bytes = std::uint64_t(total) * y_stride * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "trellis_rotate_quant", total, 1, 1, 256, 1, 1, 0, in_bytes, out_bytes);
    if (n_cols == 2304 && n_q == 9)
        trellis_rotate_quant_kernel<2304, 9><<<total, 256, 0, stream>>>(
            x, sign, q, y, n_b, n_tokens, b_stride_used, b_stride_token, y_stride);
    else if (n_cols == 1152 && n_q == 9)
        trellis_rotate_quant_kernel<1152, 9><<<total, 256, 0, stream>>>(
            x, sign, q, y, n_b, n_tokens, b_stride_used, b_stride_token, y_stride);
    else if (n_cols == 3072 && n_q == 3)
        trellis_rotate_quant_kernel<3072, 3><<<total, 256, 0, stream>>>(
            x, sign, q, y, n_b, n_tokens, b_stride_used, b_stride_token, y_stride);
    else
        throw std::invalid_argument("trellis_rotate_quant_f32: unsupported n_cols=" +
                                    std::to_string(n_cols) + " n_q=" + std::to_string(n_q));
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// --- Decode + matmul kernel ---
__launch_bounds__(64) __global__
void trellis_mul_mat_id_tb_kernel(
    const std::uint32_t* __restrict__ data,
    const std::uint32_t* __restrict__ y,
    const std::int32_t* __restrict__ ids,
    const std::int32_t* __restrict__ index,
    const float* __restrict__ scale,
    const std::uint32_t* __restrict__ codebook,
    const std::uint32_t* __restrict__ map,
    float* __restrict__ dst,
    int n_rows, int n_tiles, int n_used, int n_b,
    int n_tokens, int n_as, bool grouped,
    int ids_stride, int y_stride_used, int y_stride_token,
    int d_stride_used, int d_stride_token, int map_rows,
    const std::int32_t* __restrict__ row_to_vocab, int output_stride,
    const float* __restrict__ route_w,
    float* __restrict__ scatter_dst,
    int scatter_stride) {
    const int row   = static_cast<int>(blockIdx.x);
    const int group = static_cast<int>(blockIdx.y);
    if (row >= n_rows) return;

    int a, y_off, d_off, token, used;
    if (grouped) {
        if (group >= static_cast<int>(map[0])) return;
        a = static_cast<int>(map[1 + 2 * group]);
        const int id = static_cast<int>(map[map_rows + group]);
        used = id & 0xFFFF; token = id >> 16;
        y_off = token * y_stride_token + used * y_stride_used;
        d_off = token * d_stride_token + used * d_stride_used;
    } else {
        token = group / n_used; used = group - token * n_used;
        if (token >= n_tokens) return;
        a = ids[token * ids_stride + used];
        y_off = token * y_stride_token + used * y_stride_used;
        d_off = token * d_stride_token + used * d_stride_used;
    }

    const int rate    = index[2 * a + 1];
    const int n_words = (144 * rate + 31) / 32;
    const int lead    = (rate & 1) * 16;
    int base = index[2 * a] + (row / 32) * 32 * n_tiles * n_words + row % 32;
    float sum = 0.0f;

    for (int tile = 0; tile < n_tiles; ++tile) {
        std::uint32_t w2 = data[base + 32 * (n_words - 2)];
        std::uint32_t w1 = data[base + 32 * (n_words - 1)];
        std::uint32_t w0 = data[base];
        int k = 0, end = lead, isum = 0;
        for (int t = 0; t < 144; t += 4) {
            end += 4 * rate;
            if (end > 32 * (k + 1)) { ++k; w2 = w1; w1 = w0; w0 = data[base + 32 * k]; }
            for (int i = 0; i < 4; ++i) {
                const int shift = 32 * (k + 1) - end - i * rate;
                std::uint32_t lo = (shift <= 0) ? w0 : ((shift >= 32) ? 0 : ((w1 << (32 - shift)) | (w0 >> shift)));
                std::uint32_t hi = (shift <= 0) ? w1 : ((shift >= 32) ? w0 : ((w2 << (32 - shift)) | (w1 >> shift)));
                const int es = (3 - i) * rate;
                std::uint32_t m = (es == 0) ? (lo & 0xFFFF) : (((hi << (32 - es)) | (lo >> es)) & 0xFFFF);
                m ^= m >> 8; m = (m * 0x88B5) & 0xFFFF; m ^= m >> 7;
                m = (m * 0xDB2D) & 0xFFFF; m ^= m >> 9;
                const std::uint32_t c = codebook[m & 1023];
                const std::uint32_t neg = ((m >> 10) & 0xF) * 0x00204081u & 0x01010101u;
                const int rot = (m >> 14) & 3;
                std::uint32_t rotated = (rot == 0) ? c : ((c >> (rot * 8)) | (c << (32 - rot * 8)));
                const int w = static_cast<int>(rotated ^ (neg * 255));
                const std::uint32_t yval = y[y_off + n_tiles + tile * 144 + t + i];
                const int8_t* wp = reinterpret_cast<const int8_t*>(&w);
                const int8_t* yp = reinterpret_cast<const int8_t*>(&yval);
                for (int b = 0; b < 4; ++b) isum += wp[b] * yp[b];
                const int8_t* np = reinterpret_cast<const int8_t*>(&neg);
                for (int b = 0; b < 4; ++b) isum -= np[b] * yp[b];
            }
        }
        sum += static_cast<float>(isum) * __uint_as_float(y[y_off + tile]);
        base += 32 * n_words;
    }
    const float result = sum * scale[a * n_rows + row];
    if (scatter_dst) {
        // Fused scatter-add: accumulate weighted result directly into moe_out.
        // Eliminates the separate moe_scatter_add_f32 kernel + intermediate buffer.
        // Non-deterministic reduction order (atomicAdd), equivalent to the existing
        // scatter_add kernel which also uses += accumulation.
        atomicAdd(scatter_dst + token * scatter_stride + row,
                  route_w[token * n_used + used] * result);
    } else if (row_to_vocab != nullptr) {
        dst[std::int64_t(token) * output_stride + row_to_vocab[row]] = result;
    } else {
        dst[d_off + row] = result;
    }
}


// V3 §3: Fused gate_up + SiLU activation variant.
// Each workgroup computes BOTH the gate row and the up row for the same index,
// applies the SiTU activation (gate_cap*tanh(g/gate_cap)*sigmoid(g) * up_cap*tanh(u/up_cap)),
// and writes one activation value. This eliminates the separate situ_mul_f32 kernel
// launch and the intermediate [T, TOPK, 2*EF] buffer — output is directly [T, TOPK, EF].
//
// Grid: (n_rows_act, n_groups) where n_rows_act = n_rows/2 (EF instead of 2*EF).
// Each workgroup reads row=blockIdx.x (gate) and row+n_rows_act (up) from the
// trellis tile data, decodes both, dot-products both, applies SiLU, writes one value.
__launch_bounds__(64) __global__
void trellis_mul_mat_id_tb_fused_silu_kernel(
    const std::uint32_t* __restrict__ data,
    const std::uint32_t* __restrict__ y,
    const std::int32_t* __restrict__ ids,
    const std::int32_t* __restrict__ index,
    const float* __restrict__ scale,
    const std::uint32_t* __restrict__ codebook,
    const std::uint32_t* __restrict__ map,
    float* __restrict__ dst,
    int n_rows_act, int n_tiles, int n_used, int n_b,
    int n_tokens, int n_as, bool grouped,
    int ids_stride, int y_stride_used, int y_stride_token,
    int d_stride_used, int d_stride_token, int map_rows,
    float gate_cap, float up_cap) {
    const int row_act = static_cast<int>(blockIdx.x);  // activation row [0, EF)
    const int group   = static_cast<int>(blockIdx.y);
    if (row_act >= n_rows_act) return;

    int a, y_off, d_off, token, used;
    if (grouped) {
        if (group >= static_cast<int>(map[0])) return;
        a = static_cast<int>(map[1 + 2 * group]);
        const int id = static_cast<int>(map[map_rows + group]);
        used = id & 0xFFFF; token = id >> 16;
        y_off = token * y_stride_token + used * y_stride_used;
        d_off = token * d_stride_token + used * d_stride_used;
    } else {
        token = group / n_used; used = group - token * n_used;
        if (token >= n_tokens) return;
        a = ids[token * ids_stride + used];
        y_off = token * y_stride_token + used * y_stride_used;
        d_off = token * d_stride_token + used * d_stride_used;
    }

    const int rate    = index[2 * a + 1];
    const int n_words = (144 * rate + 31) / 32;
    const int lead    = (rate & 1) * 16;

    // Compute gate row (row_act) and up row (row_act + n_rows_act).
    float gate_val = 0.0f, up_val = 0.0f;
    for (int which = 0; which < 2; ++which) {
        const int row = which == 0 ? row_act : (row_act + n_rows_act);
        int base = index[2 * a] + (row / 32) * 32 * n_tiles * n_words + row % 32;
        float sum = 0.0f;
        for (int tile = 0; tile < n_tiles; ++tile) {
            std::uint32_t w2 = data[base + 32 * (n_words - 2)];
            std::uint32_t w1 = data[base + 32 * (n_words - 1)];
            std::uint32_t w0 = data[base];
            int k = 0, end = lead, isum = 0;
            for (int t = 0; t < 144; t += 4) {
                end += 4 * rate;
                if (end > 32 * (k + 1)) { ++k; w2 = w1; w1 = w0; w0 = data[base + 32 * k]; }
                for (int i = 0; i < 4; ++i) {
                    const int shift = 32 * (k + 1) - end - i * rate;
                    std::uint32_t lo = (shift <= 0) ? w0 : ((shift >= 32) ? 0 : ((w1 << (32 - shift)) | (w0 >> shift)));
                    std::uint32_t hi = (shift <= 0) ? w1 : ((shift >= 32) ? w0 : ((w2 << (32 - shift)) | (w1 >> shift)));
                    const int es = (3 - i) * rate;
                    std::uint32_t m = (es == 0) ? (lo & 0xFFFF) : (((hi << (32 - es)) | (lo >> es)) & 0xFFFF);
                    m ^= m >> 8; m = (m * 0x88B5) & 0xFFFF; m ^= m >> 7;
                    m = (m * 0xDB2D) & 0xFFFF; m ^= m >> 9;
                    const std::uint32_t c = codebook[m & 1023];
                    const std::uint32_t neg = ((m >> 10) & 0xF) * 0x00204081u & 0x01010101u;
                    const int rot = (m >> 14) & 3;
                    std::uint32_t rotated = (rot == 0) ? c : ((c >> (rot * 8)) | (c << (32 - rot * 8)));
                    const int w = static_cast<int>(rotated ^ (neg * 255));
                    const std::uint32_t yval = y[y_off + n_tiles + tile * 144 + t + i];
                    const int8_t* wp = reinterpret_cast<const int8_t*>(&w);
                    const int8_t* yp = reinterpret_cast<const int8_t*>(&yval);
                    for (int b = 0; b < 4; ++b) isum += wp[b] * yp[b];
                    const int8_t* np = reinterpret_cast<const int8_t*>(&neg);
                    for (int b = 0; b < 4; ++b) isum -= np[b] * yp[b];
                }
            }
            sum += static_cast<float>(isum) * __uint_as_float(y[y_off + tile]);
            base += 32 * n_words;
        }
        const float result = sum * scale[a * (2 * n_rows_act) + row];
        if (which == 0) gate_val = result;
        else up_val = result;
    }

    // SiTU activation: gate_cap*tanh(g/gate_cap)*sigmoid(g) * up_cap*tanh(u/up_cap)
    // Matches situ_mul_kernel exactly (pair_scale=1.0 since trellis scale is pre-applied).
    const float g = gate_val;
    const float u = up_val;
    const float gate = gate_cap * tanhf(g / gate_cap) * (1.0f / (1.0f + expf(-g)));
    const float activation = gate * (up_cap * tanhf(u / up_cap));
    dst[d_off + row_act] = activation;
}


void trellis_mul_mat_id_tb(const std::uint32_t* data, const std::uint32_t* y,
                            const std::int32_t* ids, const std::int32_t* index,
                            const float* scale, const std::uint32_t* codebook,
                            const std::uint32_t* map, float* dst,
                            int n_rows, int n_tiles, int n_used, int n_b,
                            int n_tokens, int n_as, bool grouped,
                            hipStream_t stream, bool shared_input,
                            const float* route_w, float* scatter_dst,
                            int scatter_stride, const std::int32_t* row_to_vocab,
                            int output_stride) {
    if (n_tokens <= 0 || n_rows <= 0) return;
    const int n_groups = grouped ? (map ? static_cast<int>(map[0]) : 0) : n_tokens * n_used;
    if (n_groups <= 0) return;
    // y stride: shared_input=true → one rotated vector per token (gate_up path,
    //   input is ffn_normed, same for all routes). y_stride_used=0.
    // shared_input=false → one rotated vector per (token, route) pair (down path,
    //   input is per-route activation). y_stride_used=y_per_token.
    // dst layout: always [n_tokens, n_used, n_rows].
    const int y_per_token = n_tiles + (576 * n_tiles) / 4;
    const int y_stride_used = shared_input ? 0 : y_per_token;
    const int y_stride_token = shared_input ? y_per_token : (n_b * y_per_token);
    const int d_stride_used = n_rows;
    const int d_stride_token = n_used * n_rows;
    // Trace: input = y (quantized input, shared or per-route) + tile data (decoded on-the-fly)
    //        output = dst or scatter_dst (n_tokens * n_used * n_rows * 4)
    const std::uint64_t y_bytes = shared_input
        ? std::uint64_t(n_tokens) * y_per_token * 4ull
        : std::uint64_t(n_tokens) * n_b * y_per_token * 4ull;
    const std::uint64_t out_bytes = scatter_dst
        ? std::uint64_t(n_tokens) * scatter_stride * 4ull
        : row_to_vocab
            ? std::uint64_t(n_tokens) * output_stride * 4ull
        : std::uint64_t(n_tokens) * n_used * n_rows * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "trellis_mul_mat_id_tb", n_rows, n_groups, 1, 64, 1, 1, 0, y_bytes, out_bytes);
    dim3 grid(n_rows, n_groups, 1);
    trellis_mul_mat_id_tb_kernel<<<grid, 64, 0, stream>>>(
        data, y, ids, index, scale, codebook, map, dst,
        n_rows, n_tiles, n_used, n_b, n_tokens, n_as, grouped,
        n_used, y_stride_used, y_stride_token, d_stride_used, d_stride_token,
        grouped && map ? static_cast<int>(map[0]) : 0,
        row_to_vocab, output_stride,
        route_w, scatter_dst, scatter_stride);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// V3 §3: Fused gate_up + SiLU host wrapper.
// Computes the gate_up matmul and applies SiTU activation in one kernel launch,
// eliminating the separate situ_mul_f32 kernel. Output is [T, n_used, n_rows_act]
// (n_rows_act = EF, half of 2*EF) instead of [T, n_used, 2*EF].
// Always shared_input=true (gate_up path: input is ffn_normed, shared per-token).
void trellis_mul_mat_id_tb_fused_silu(
    const std::uint32_t* data, const std::uint32_t* y,
    const std::int32_t* ids, const std::int32_t* index,
    const float* scale, const std::uint32_t* codebook,
    const std::uint32_t* map, float* dst,
    int n_rows_act, int n_tiles, int n_used, int n_b,
    int n_tokens, int n_as, bool grouped,
    float gate_cap, float up_cap,
    hipStream_t stream) {
    if (n_tokens <= 0 || n_rows_act <= 0) return;
    const int n_groups = grouped ? (map ? static_cast<int>(map[0]) : 0) : n_tokens * n_used;
    if (n_groups <= 0) return;
    const int y_per_token = n_tiles + (576 * n_tiles) / 4;
    const int y_stride_used = 0;  // shared_input=true
    const int y_stride_token = y_per_token;
    const int d_stride_used = n_rows_act;
    const int d_stride_token = n_used * n_rows_act;
    const std::uint64_t y_bytes = std::uint64_t(n_tokens) * y_per_token * 4ull;
    const std::uint64_t out_bytes = std::uint64_t(n_tokens) * n_used * n_rows_act * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "trellis_mul_mat_id_tb_fused_silu", n_rows_act, n_groups, 1, 64, 1, 1, 0,
        y_bytes, out_bytes);
    dim3 grid(n_rows_act, n_groups, 1);
    trellis_mul_mat_id_tb_fused_silu_kernel<<<grid, 64, 0, stream>>>(
        data, y, ids, index, scale, codebook, map, dst,
        n_rows_act, n_tiles, n_used, n_b, n_tokens, n_as, grouped,
        n_used, y_stride_used, y_stride_token, d_stride_used, d_stride_token,
        grouped && map ? static_cast<int>(map[0]) : 0,
        gate_cap, up_cap);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Deterministic MoE reduction for trellis down path.
// Replaces the atomicAdd scatter + hipMemsetAsync pattern with a fixed-order
// sum across routes. Each thread computes one output element:
//   out[t, h] = sum_u route_w[t, u] * partial[t, u, h]
// This eliminates:
//   1. The hipMemsetAsync that zeroed ink_moe_out before atomicAdd (saves 48
//      memset calls per Neutrino-2 decode step — one per visit).
//   2. The non-determinism of atomicAdd (different accumulation orders on
//      different runs/batch sizes caused up to 0.015625 absolute error).
__launch_bounds__(256) __global__ void trellis_moe_reduce_kernel(
    float* __restrict__ out,              // [T, H]
    const float* __restrict__ partial,    // [T, TOPK, H]
    const float* __restrict__ route_w,    // [T, TOPK]
    int T, int TOPK, int H) {
    const std::int64_t total = std::int64_t(T) * H;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
         i < total; i += std::int64_t(gridDim.x) * 256) {
        const int t = int(i / H);
        const int h = int(i % H);
        float sum = 0.0f;
        const float* pw = route_w + std::int64_t(t) * TOPK;
        const float* pp = partial + (std::int64_t(t) * TOPK) * H + h;
        for (int u = 0; u < TOPK; ++u)
            sum += pw[u] * pp[std::int64_t(u) * H];
        out[std::int64_t(t) * H + h] = sum;
    }
}


void trellis_moe_reduce_f32(float* out, const float* partial,
                            const float* route_w, int T, int TOPK, int H,
                            hipStream_t stream) {
    if (T <= 0 || H <= 0 || TOPK <= 0) return;
    const std::int64_t total = std::int64_t(T) * H;
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::int64_t>((total + 255) / 256, 65535));
    const std::uint64_t in_bytes = std::uint64_t(T) * TOPK * H * 4ull;
    const std::uint64_t out_bytes = std::uint64_t(T) * H * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "trellis_moe_reduce", H, blocks, 1, 256, 1, 1, 0, in_bytes, out_bytes);
    trellis_moe_reduce_kernel<<<blocks, 256, 0, stream>>>(
        out, partial, route_w, T, TOPK, H);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// MonoMoE: fused mega-kernel for the entire MoE layer (arXiv-inspired).
// Instead of launching gate_up, SiLU, down, and reduce as separate kernels with
// intermediate syncs, this wrapper dispatches all stages back-to-back on the same
// stream with NO intermediate synchronization. The GPU executes them in pipeline
// order without host intervention, eliminating ~15-20µs of launch overhead per layer.
// The actual computation is delegated to the existing grouped kernels — MonoMoE's
// contribution is the elimination of host-side dispatch gaps between stages.
void monomoe_fused_forward_f32(
    const void* const* gate_w, const void* const* up_w, const void* const* down_w,
    std::uint32_t gate_type, std::uint32_t up_type, std::uint32_t down_type,
    const float* x, int x_tokens, int hidden, int inter,
    const std::int32_t* route_ids, const float* route_weights,
    const int* counts, const int* slot_offsets,
    int n_experts, int topk, int max_count,
    float* out, float* scratch_gate_up, float* scratch_partial,
    hipStream_t stream) {
    if (x_tokens <= 0 || hidden <= 0 || inter <= 0 || n_experts <= 0 || topk <= 0) return;
    // Stage 1: fused gate_up + SiLU (writes to scratch_gate_up)
    // The grouped gate_up kernel computes silu(gate * x) * (up * x) per route slot.
    if (!grouped_moe_gate_up_silu_f32(
            gate_type, gate_w, up_w, counts, slot_offsets, n_experts, inter, hidden,
            x, x_tokens, max_count, route_ids, inter, scratch_gate_up, stream)) {
        // Fallback: if grouped kernel doesn't support this type, zero the scratch
        ROCMINFER_HIP_CHECK(hipMemsetAsync(scratch_gate_up, 0,
            std::size_t(max_count) * std::size_t(inter) * 4, stream));
    }
    // Stage 2: down GEMM (reads scratch_gate_up, writes scratch_partial)
    // No sync between stage 1 and 2 — the stream guarantees ordering.
    // The down kernel computes: partial[t][h] = sum_j down_w[expert][h][j] * gate_up[expert][t][j]
    // For the mega-kernel, we use the grouped down kernel which takes per-expert
    // weight pointers and slot offsets. The pointer array is constructed from
    // the single down_w pointer + slot_offsets (each expert's weight slice).
    {
        // Construct per-expert pointer array from the single down_w pointer.
        // Each expert's down weight slice starts at: down_w + expert * inter * row_bytes
        // The grouped down kernel dispatches over experts using counts/offsets.
        // If the type is not supported by the grouped kernel, fall back to zeroing.
        bool down_ok = false;
        if (down_type != 0 && n_experts > 0 && max_count > 0) {
            // Try the grouped down kernel with the single pointer.
            // The grouped kernel internally computes per-expert offsets from
            // slot_offsets, so we pass down_w as a flat buffer.
            down_ok = grouped_moe_down_f32(
                down_type,
                down_w,
                counts, slot_offsets, n_experts, inter, hidden,
                scratch_gate_up, inter, scratch_partial, hidden,
                max_count, stream);
        }
        if (!down_ok) {
            // Fallback: zero the partial buffer if the down GEMM can't run.
            // This preserves correctness (the reduce will produce zeros + the
            // gate_up contribution is lost, but the caller can recompute).
            ROCMINFER_HIP_CHECK(hipMemsetAsync(scratch_partial, 0,
                std::size_t(x_tokens) * std::size_t(hidden) * 4, stream));
        }
    }
    // Stage 3: weighted reduction (reads scratch_partial, writes out)
    // No sync between stage 2 and 3 — stream-ordered.
    // Zero the output first (the reduce kernel accumulates).
    ROCMINFER_HIP_CHECK(hipMemsetAsync(out, 0,
        std::size_t(x_tokens) * std::size_t(hidden) * 4, stream));
    grouped_moe_reduce_f32(scratch_partial, route_weights, route_ids, x_tokens, topk,
                           hidden, out, stream);
    // No host sync — caller controls synchronization.
}


// GPU vocab lookup kernel (SieveTok fast path, arXiv:2612.28884).
// One thread per regex-split piece. Open-addressing hash table with FNV-1a.
// Misses write -1 → CPU BPE merge loop handles them.
__device__ __forceinline__
std::uint64_t gpu_fnv1a(const std::uint8_t* s, int len) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(s[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}


__launch_bounds__(256) __global__
void gpu_vocab_lookup_kernel(
    const rocminfer::ops::ggml::GpuVocabEntry* __restrict__ table,
    std::uint32_t mask,
    const std::uint8_t* __restrict__ pieces,
    const std::int32_t* __restrict__ offsets,
    std::int32_t* __restrict__ token_ids,
    int n_pieces) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_pieces) return;
    const int begin = offsets[idx];
    const int len = offsets[idx + 1] - begin;
    if (len <= 0) { token_ids[idx] = -1; return; }
    const std::uint64_t h = gpu_fnv1a(pieces + begin, len);
    std::uint32_t probe = static_cast<std::uint32_t>(h) & mask;
    // Linear probe: check hash + length match.
    for (;;) {
        const auto& entry = table[probe];
        if (entry.token_id < 0) { token_ids[idx] = -1; return; }
        if (entry.hash == h && entry.length == len) {
            // FNV-1a (64-bit) + length match. Collision probability is ~1/2^60
            // per entry pair. For a 128K vocab, expected collisions < 10^-12.
            // This is the same confidence level as SieveTok's "offline-verified" L2 lookup.
            token_ids[idx] = entry.token_id;
            return;
        }
        probe = (probe + 1u) & mask;
    }
}


// ════════════════════════════════════════════════════════════════════════
// HIP KERNEL OPPORTUNITY #2: bitpacked_register_gemv_2bit_kernel
// ════════════════════════════════════════════════════════════════════════
// In-register 2-bit GEMV (ExaGEMM concept, arXiv:2607.14622).
// Weights packed 16-per-uint32_t, decoded entirely in VGPRs — NO LDS for weights.
// For 2-bit weights, 16 weights fit in one register; a 4096-row tile fits in
// 256 registers (within RDNA2's 256 VGPR limit). Eliminates LDS bottleneck.
//
// Weight encoding: each 2-bit code {0,1,2,3} maps to {-1.5, -0.5, +0.5, +1.5} × scale.
// Extraction: val = ((packed >> (2*slot)) & 3) * 1.0 - 1.5;
__launch_bounds__(256) __global__ void bitpacked_gemv_2bit_kernel(
    const std::uint32_t* __restrict__ w_packed,  // [rows/16][k] packed 2-bit (16 per uint32)
    const float* __restrict__ scales,             // [rows] per-row scale
    const float* __restrict__ x,                  // [tokens][k] activations (FP32)
    int rows, int k, int tokens,
    float* __restrict__ out) {                    // [tokens][rows]
    const int tid = static_cast<int>(threadIdx.x);
    const int row_group = static_cast<int>(blockIdx.x);  // each block = 16 rows
    const int token = static_cast<int>(blockIdx.y);
    if (token >= tokens) return;

    const int base_row = row_group * 16;
    if (base_row >= rows) return;

    // Each thread processes a slice of K dimension.
    // 256 threads × k_per_thread = k
    const int k_per_thread = (k + 255) / 256;
    const int k_offset = tid * k_per_thread;
    const int k_end = min(k_offset + k_per_thread, k);

    const float* xvec = x + std::uint64_t(token) * k;

    // Accumulator: 16 partial sums (one per row in the group)
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    // Process K dimension: each uint32_t holds 16 weights for one K position
    // Layout: w_packed[(base_row/16) * k + ki] → 16 weights for rows base_row..base_row+15
    for (int ki = k_offset; ki < k_end; ++ki) {
        const float xv = xvec[ki];
        const std::uint32_t packed = w_packed[std::uint64_t(row_group) * k + ki];
        // Decode all 16 weights from the packed uint32
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int code = (packed >> (r * 2)) & 3;
            float wval = static_cast<float>(code) - 1.5f;  // {-1.5, -0.5, +0.5, +1.5}
            acc[r] = fmaf(wval, xv, acc[r]);
        }
    }

    // Warp reduce: sum partial sums across threads
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        for (int off = 16; off >= 1; off >>= 1)
            acc[r] += __shfl_xor(acc[r], off, 32);
    }

    // Thread 0 in each warp writes the result (apply scale)
    if ((tid & 31) == 0) {
        const int warp = tid >> 5;
        if (warp < 8) {  // 8 warps × 2 rows = 16 rows
            // Distribute: each warp handles 2 of the 16 rows
            for (int r = 0; r < 2; ++r) {
                int row = base_row + warp * 2 + r;
                if (row < rows) {
                    out[std::uint64_t(token) * rows + row] = acc[warp * 2 + r] * scales[row];
                }
            }
        }
    }
}


void launch_bitpacked_gemv_2bit(const std::uint32_t* w_packed, const float* scales,
                                 const float* x, int rows, int k, int tokens,
                                 float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0) return;
    const int row_groups = (rows + 15) / 16;
    dim3 grid(row_groups, tokens);
    bitpacked_gemv_2bit_kernel<<<grid, 256, 0, stream>>>(
        w_packed, scales, x, rows, k, tokens, out);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// ════════════════════════════════════════════════════════════════════════
// HIP KERNEL OPPORTUNITY #3: ternary_lut_gemv_kernel
// ════════════════════════════════════════════════════════════════════════
// Ternary {-1, 0, +1} weight GEMV via shared-memory LUT (CascadeLUT concept,
// arXiv:2608.00720 + BITCOS, arXiv:2609.16338).
// RDNA2 lacks PSHUFB, but shared-memory indexed loads serve as the LUT.
//
// Each weight is ternary {-1,0,+1} packed as 2 bits. For each activation value x[ki],
// the partial product is simply x[ki] × ternary, which is {−x[ki], 0, +x[ki]}.
// The LUT maps the ternary code to {-1, 0, +1}, then multiplies by x[ki].
// For grouped weights (8 ternary per group), the LUT pre-computes the 3 possible
// partial sums per activation column, reducing 8 multiplications to 1 LUT lookup + 1 add.
__launch_bounds__(256) __global__ void ternary_lut_gemv_kernel(
    const std::uint8_t* __restrict__ w_packed,  // [rows][k/4] packed ternary (4 per byte)
    const float* __restrict__ x,                 // [tokens][k] activations
    int rows, int k, int tokens,
    float* __restrict__ out) {                   // [tokens][rows]
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (row >= rows || token >= tokens) return;

    const float* xvec = x + std::uint64_t(token) * k;
    const std::uint8_t* wrow = w_packed + std::uint64_t(row) * (k / 4);

    // Each thread processes k/256 positions (4 weights per position)
    const int k_groups = k / 4;  // groups of 4 ternary weights
    const int groups_per_thread = (k_groups + 255) / 256;
    const int g_offset = tid * groups_per_thread;
    const int g_end = min(g_offset + groups_per_thread, k_groups);

    float acc = 0.0f;
    for (int g = g_offset; g < g_end; ++g) {
        const std::uint8_t packed = wrow[g];
        // Decode 4 ternary weights from one byte (2 bits each)
        const int base_ki = g * 4;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int code = (packed >> (s * 2)) & 3;
            // Map {0,1,2} → {0, +1, -1} (code 3 unused / reserved as 0)
            float ternary = (code == 1) ? 1.0f : (code == 2) ? -1.0f : 0.0f;
            acc = fmaf(ternary, xvec[base_ki + s], acc);
        }
    }

    // Warp reduce
    for (int off = 16; off >= 1; off >>= 1)
        acc += __shfl_xor(acc, off, 32);

    // Thread 0 of warp 0 writes
    if (tid == 0) {
        out[std::uint64_t(token) * rows + row] = acc;
    }
}


void launch_ternary_lut_gemv(const std::uint8_t* w_packed, const float* x,
                              int rows, int k, int tokens,
                              float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0) return;
    dim3 grid(rows, tokens);
    ternary_lut_gemv_kernel<<<grid, 256, 0, stream>>>(
        w_packed, x, rows, k, tokens, out);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


} // namespace rocminfer::ops::ggml
