// GQA/BF16/INT8/paged/MLA/dot2/split-KV attention, RoPE, and KV store kernels.
#include "ops/ggml_ops_internal.cuh"

namespace rocminfer::ops::ggml {

void launch_attention_gqa_async_doublebuf(const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache, int tokens, int pos0, int max_context, int q_heads, int kv_heads, float* out, float score_scale, int window, int cache_rows, int tile_k, hipStream_t stream);

template <int D>
__launch_bounds__(128) __global__ void attention_gqa_kernel_fixed(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end,
    const int* __restrict__ pos_dev = nullptr, bool non_causal = false,
    bool use_sparse = false) {
    (void)max_context;
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (pos_dev) pos0 = *(const volatile int*)pos_dev;
    constexpr int R = D / 32;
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
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * D;

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    for (int s = s_begin + warp; s <= attend_end; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
        float kv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) kv[r] = bf16_to_f32(krow[lane + 32 * r]);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kv[r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
            float vv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = bf16_to_f32(vrow[lane + 32 * r]);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
            float vv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = bf16_to_f32(vrow[lane + 32 * r]);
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
    const int valid_warps = min(kMaxWarps, attend_end - s_begin + 1);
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
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * D;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// Multi-CTA split-KV decode for the BF16 cache: same span partition and state merge as the
// ROT split, finalized without the Hadamard un-rotation.
template <int D>
__launch_bounds__(128) __global__ void attention_gqa_bf16_split_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int chunks, int cache_rows, float* __restrict__ state_m,
    float* __restrict__ state_l, float* __restrict__ state_acc, float score_scale, int window,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end,
    bool non_causal = false) {
    (void)max_context;
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = D / 32;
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
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * D;

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    const int span = attend_end - s_begin + 1;
    const int per = ((span + chunks - 1) / chunks + 3) & ~3;
    const int lo = s_begin + chunk * per;
    const int hi = min(attend_end + 1, lo + per);
    for (int s = lo + warp; s < hi; s += 4) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint16_t* krow = k_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
        float kv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) kv[r] = bf16_to_f32(krow[lane + 32 * r]);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kv[r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint16_t* vrow = v_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = bf16_to_f32(vrow[lane + 32 * r]);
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
    for (int r = 0; r < R; ++r) state_acc[sidx * D + lane + 32 * r] = acc[r];
}


template <int D>
void launch_attention_gqa_bf16_split(const float* q, const std::uint16_t* k_cache,
                                    const std::uint16_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    int chunks, float* state, hipStream_t stream,
                                    bool non_causal = false) {
    const int blocks = tokens * q_heads * chunks;
    const std::size_t state_n = std::size_t(tokens) * q_heads * chunks * 4;
    float* state_m = state;
    float* state_l = state_m + state_n;
    float* state_acc = state_l + state_n;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_bf16_split_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * D * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * D * 4ull,
        state_n * std::size_t(D + 2) * 4ull);
    attention_gqa_bf16_split_kernel<D><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, chunks,
        cache_rows, state_m, state_l, state_acc, score_scale, window, ts.slot, ts.block_end,
        non_causal);
    ::rocminfer::detail::trace_end_kernel();
    launch_rot_split_finalize(D / 32, false, state_m, state_l, state_acc, tokens, q_heads,
                              chunks * 4, out, state_n * std::size_t(D + 2) * 4ull, stream);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


__launch_bounds__(256) __global__ void rope_qk_kernel(
    float* __restrict__ q, float* __restrict__ k, int q_heads, int kv_heads, int tokens,
    int pos0, int head_dim, const float* __restrict__ inv_freq, float rope_scale,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = head_dim >> 1;
    if (tid < half) {
        const float angle = float(pos0 + token) * inv_freq[tid];
        s_cos[tid] = cosf(angle) * rope_scale;
        s_sin[tid] = sinf(angle) * rope_scale;
    }
    __syncthreads();
    const int total_heads = q_heads + kv_heads;
    for (int h = warp; h < total_heads; h += 8) {
        float* base = (h < q_heads)
                          ? q + (std::uint64_t(token) * q_heads + h) * head_dim
                          : k + (std::uint64_t(token) * kv_heads + (h - q_heads)) * head_dim;
        for (int p = lane; p < half; p += 32) {
            const float c = s_cos[p];
            const float sn = s_sin[p];
            const float x0 = base[p];
            const float x1 = base[p + half];
            base[p] = x0 * c - x1 * sn;
            base[p + half] = x0 * sn + x1 * c;
        }
    }
}


__launch_bounds__(32) __global__ void rope_kernel(float* __restrict__ x,
                                                  const int* __restrict__ positions, int pos0,
                                                  int tokens, int heads, int head_dim,
                                                  int rope_start, int rope_dim,
                                                  const float* __restrict__ inv_freq,
                                                  bool interleaved, int token_stride,
                                                  int head_stride, float rope_scale,
                                                  TraceSlot* __restrict__ trace_slot,
                                                  unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    const int half = rope_dim >> 1;
    const int pos = positions ? positions[token] : (pos0 + token);
    float* base = x + std::uint64_t(token) * token_stride +
                  std::uint64_t(head) * head_stride + rope_start;
    for (int p = lane; p < half; p += 32) {
        const float angle = float(pos) * inv_freq[p];
        const float c = cosf(angle) * rope_scale;
        const float s = sinf(angle) * rope_scale;
        const int i0 = interleaved ? 2 * p : p;
        const int i1 = interleaved ? 2 * p + 1 : p + half;
        const float x0 = base[i0];
        const float x1 = base[i1];
        base[i0] = x0 * c - x1 * s;
        base[i1] = x0 * s + x1 * c;
    }
}


__launch_bounds__(32) __global__ void rope_pos_dev_kernel(float* __restrict__ x,
                                                          const int* __restrict__ pos_dev,
                                                          int tokens, int heads, int head_dim,
                                                          int rope_start, int rope_dim,
                                                          const float* __restrict__ inv_freq,
                                                          bool interleaved, int token_stride,
                                                          int head_stride, float rope_scale,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int pos0 = pos_dev ? *(const volatile int*)pos_dev : 0;
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    const int half = rope_dim >> 1;
    const int pos = pos0 + token;
    float* base = x + std::uint64_t(token) * token_stride +
                  std::uint64_t(head) * head_stride + rope_start;
    for (int p = lane; p < half; p += 32) {
        const float angle = float(pos) * inv_freq[p];
        const float c = cosf(angle) * rope_scale;
        const float s = sinf(angle) * rope_scale;
        const int i0 = interleaved ? 2 * p : p;
        const int i1 = interleaved ? 2 * p + 1 : p + half;
        const float x0 = base[i0];
        const float x1 = base[i1];
        base[i0] = x0 * c - x1 * s;
        base[i1] = x0 * s + x1 * c;
    }
}


__launch_bounds__(32) __global__ void rope_rows_kernel(
    float* __restrict__ x, IntRows64 positions, int tokens, int heads, int head_dim,
    int rope_start, int rope_dim, const float* __restrict__ inv_freq, bool interleaved,
    int token_stride, int head_stride, float rope_scale, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    const int half = rope_dim >> 1;
    const int pos = positions.p[token];
    float* base = x + std::uint64_t(token) * token_stride +
                  std::uint64_t(head) * head_stride + rope_start;
    for (int p = lane; p < half; p += 32) {
        const float angle = float(pos) * inv_freq[p];
        const float c = cosf(angle) * rope_scale;
        const float s = sinf(angle) * rope_scale;
        const int i0 = interleaved ? 2 * p : p;
        const int i1 = interleaved ? 2 * p + 1 : p + half;
        const float x0 = base[i0];
        const float x1 = base[i1];
        base[i0] = x0 * c - x1 * s;
        base[i1] = x0 * s + x1 * c;
    }
}


// ---------------------------------------------------------------------------
// KV cache store + GQA causal attention
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void kv_store_kernel(std::uint16_t* __restrict__ k_cache,
                                                       std::uint16_t* __restrict__ v_cache,
                                                       const float* __restrict__ k,
                                                       const float* __restrict__ v, int tokens,
                                                       int pos0, int kv_heads, int head_dim,
                                                       int max_context, int cache_rows,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end,
                                                       const int* __restrict__ pos_dev = nullptr) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (pos_dev) pos0 = *(const volatile int*)pos_dev;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::uint64_t src = std::uint64_t(t) * kv_heads * head_dim +
                              std::uint64_t(h) * head_dim + d;
    const std::uint64_t dst = (std::uint64_t(row) * kv_heads + h) * head_dim + d;
    k_cache[dst] = f32_to_bf16_rne(k[src]);
    v_cache[dst] = f32_to_bf16_rne(v[src]);
}


// One block (128 threads = 4 warps) per (token, query head). Warps split the key range and
// merge online-softmax partials in shared memory.
__launch_bounds__(32) __global__ void attention_gqa_sink_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int q_heads,
    int kv_heads, int head_dim, const float* __restrict__ sinks, float* __restrict__ out,
    float score_scale, int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int group = q_heads / kv_heads;
    const int kvh = qh / group;
    const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    const int dr = (head_dim + 31) / 32;
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin; s <= qpos; ++s) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        const std::uint16_t* vrow =
            v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) dot = fmaf(qrow[d], bf16_to_f32(krow[d]), dot);
        }
        dot = warp_sum_32(dot);
        const float sc = dot * score_scale;
        if (m == -INFINITY) {
            m = sc;
            l = 1.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                acc[r] = d < head_dim ? bf16_to_f32(vrow[d]) : 0.0f;
            }
        } else if (sc > m) {
            const float alpha = expf(m - sc);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                acc[r] = acc[r] * alpha + (d < head_dim ? bf16_to_f32(vrow[d]) : 0.0f);
            }
            m = sc;
        } else {
            const float w = expf(sc - m);
            l += w;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vrow[d]), acc[r]);
            }
        }
    }
    const float sink = sinks ? sinks[qh] : -INFINITY;
    if (m == -INFINITY) {
        l = 1.0f;
    } else if (sink > m) {
        const float alpha = expf(m - sink);
        l = l * alpha + 1.0f;
        for (int r = 0; r < dr; ++r) acc[r] *= alpha;
    } else {
        l += expf(sink - m);
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) orow[d] = acc[r] * inv;
    }
}


__launch_bounds__(128) __global__ void attention_gqa_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end,
    const int* __restrict__ pos_dev = nullptr, bool non_causal = false,
    bool use_sparse = false) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (pos_dev) pos0 = *(const volatile int*)pos_dev;
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem; // [kMaxWarps][kMaxD]
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;

    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;

    float qreg[kMaxD / 32];
    const int dr = (head_dim + 31) / 32;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (d < head_dim) ? qvec[d] : 0.0f;
    }

    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    // ── WIRED: sparse attention mask (LongCat/HiSparse/DART) ────────────
    // When ROCMINFER_RDNA2_SPARSE_ATTN is set, the sparse mask filters which
    // positions to attend to, skipping computation for masked positions.
    const int sparse_window = use_sparse ? 1024 : 0;
    const int sparse_global = use_sparse ? 64 : 0;
    const int sparse_block = use_sparse ? 64 : 0;
    for (int s = s_begin + warp; s <= attend_end; s += kMaxWarps) {
        // Sparse mask: skip positions that don't match the pattern
        if (use_sparse && !sparse_attn_should_attend(qpos, s, max_context,
                                                      sparse_window, sparse_global, sparse_block))
            continue;
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) dot = fmaf(qreg[r], bf16_to_f32(krow[d]), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = acc[r] * alpha + bf16_to_f32(vrow[d]);
            }
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vrow[d]), acc[r]);
            }
        }
    }
    // Store partials: lanes cover dims lane + 32*r.
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) part_out[warp * kMaxD + d] = acc[r];
    }
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, attend_end - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) gout[r] += scale * part_out[w * kMaxD + d];
        }
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) ovec[d] = gout[r] * inv;
    }
}


// ════════════════════════════════════════════════════════════════════════
// HIP KERNEL OPPORTUNITY #1: attention_gqa_bf16_dot2_kernel
// ════════════════════════════════════════════════════════════════════════
// Uses V_DOT2_F32_F16 (__builtin_amdgcn_fdot2) for the QK dot product instead of
// FP32 FMA after bf16_to_f32 conversion. RDNA2 executes V_DOT2 at 2.06× the FP32
// FMA rate, so this halves the instruction count for the QK phase of attention.
//
// The existing attention_gqa_kernel does:
//   dot = fmaf(qreg[r], bf16_to_f32(krow[d]), dot);   // 1 FMA per element
//
// This kernel does:
//   acc = __builtin_amdgcn_fdot2(qpair, kpair, acc, false);  // 2 elements per instr
//
// Q is packed into FP16 pairs on the fly. K stays as raw BF16 (reinterpreted as FP16
// pair — numerically identical for the dot product since both are 2×FP16).
__launch_bounds__(128) __global__ void attention_gqa_bf16_dot2_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end,
    const int* __restrict__ pos_dev = nullptr, bool non_causal = false,
    bool use_sparse = false) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (pos_dev) pos0 = *(const volatile int*)pos_dev;
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;

    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;

    // Pack Q into FP16 pairs for V_DOT2. Each lane holds head_dim/32 elements,
    // packed into pairs → dr pairs (dr = head_dim/32, each pair covers 2 dims).
    const int dr = (head_dim + 31) / 32;
    // qpair: FP16 pairs, 2 dims per pair → ceil(dr/2) pairs per lane
    const int nqpairs = (dr + 1) / 2;  // pairs per lane
    __half2 qpair[kMaxD / 64 + 1];  // max pairs
    for (int p = 0; p < nqpairs; ++p) {
        int d0 = lane + 32 * (2 * p);
        int d1 = lane + 32 * (2 * p + 1);
        float v0 = (d0 < head_dim) ? qvec[d0] : 0.0f;
        float v1 = (d1 < head_dim) ? qvec[d1] : 0.0f;
        qpair[p] = __floats2half2_rn(v0, v1);
    }

    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;

    for (int s = s_begin + warp; s <= attend_end; s += kMaxWarps) {
        if (use_sparse && !sparse_attn_should_attend(qpos, s, max_context, 1024, 64, 64))
            continue;
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;

        // V_DOT2 QK dot: accumulate pairs of BF16 values in one instruction.
        float dot = 0.0f;
        for (int p = 0; p < nqpairs; ++p) {
            int d0 = lane + 32 * (2 * p);
            int d1 = lane + 32 * (2 * p + 1);
            // Convert BF16 cache values explicitly; fdot2 consumes IEEE FP16 pairs.
            const float k0 = (d0 < head_dim) ? bf16_to_f32(krow[d0]) : 0.0f;
            const float k1 = (d1 < head_dim) ? bf16_to_f32(krow[d1]) : 0.0f;
            const __half2 kpair = __floats2half2_rn(k0, k1);
            // V_DOT2_F32_F16: 2 multiplies + accumulate in one instruction
            dot = __builtin_amdgcn_fdot2(kpair, qpair[p], dot, false);
        }
        dot = warp_sum_32(dot);

        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = acc[r] * alpha + bf16_to_f32(vrow[d]);
            }
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vrow[d]), acc[r]);
            }
        }
    }

    // Store partials (same merge as attention_gqa_kernel)
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) part_out[warp * kMaxD + d] = acc[r];
    }
    __syncthreads();

    // Final merge across warps (warp 0)
    if (warp == 0) {
        float mm = -INFINITY;
        for (int w = 0; w < kMaxWarps; ++w)
            if (part_l[w] > 0.0f) mm = fmaxf(mm, part_m[w]);
        float ll = 0.0f;
        float wscale[kMaxWarps];
        for (int w = 0; w < kMaxWarps; ++w) {
            wscale[w] = (part_l[w] > 0.0f) ? expf(part_m[w] - mm) : 0.0f;
            ll += part_l[w] * wscale[w];
        }
        float inv_l = (ll > 0.0f) ? (1.0f / ll) : 0.0f;
        const int d = lane;
        for (int r = 0; r < dr; ++r) {
            const int dd = d + 32 * r;
            if (dd < head_dim) {
                float val = 0.0f;
                for (int w = 0; w < kMaxWarps; ++w)
                    val += wscale[w] * part_out[w * kMaxD + dd];
                out[(std::uint64_t(t) * q_heads + qh) * head_dim + dd] = val * inv_l;
            }
        }
    }
}


// Host launcher for the BF16 dot2 attention kernel.
template <int D>
void launch_attention_gqa_bf16_dot2(const float* q, const std::uint16_t* k_cache,
                                    const std::uint16_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    hipStream_t stream, bool non_causal = false) {
    const int blocks = tokens * q_heads;
    // 4 warps × D floats + 4 m + 4 l
    const std::size_t smem_bytes = std::size_t(4) * D * sizeof(float) +
                                   std::size_t(4) * sizeof(float) * 2;
    attention_gqa_bf16_dot2_kernel<<<static_cast<unsigned>(blocks), 128, smem_bytes, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context,
        q_heads, kv_heads, D, out, score_scale, window, cache_rows,
        nullptr, nullptr, nullptr, non_causal,
        ops_dispatch_env().sparse_attn);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Head-grouped dense GQA attention: one block per (token, kv_head), one warp per query head
// in that KV group, staging a batch of K/V positions in shared memory once for all heads.
// Cuts KV cache reads by q_heads/kv_heads (8-12x on Qwen4/Qwen3.8) for prefill.
__launch_bounds__(1024) __global__ void attention_gqa_grouped_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end, bool non_causal) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxC = 2;
    constexpr int kBatch = 16;
    extern __shared__ __align__(16) float smem[];
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= tokens || head_dim > 256) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_per_kv = q_heads / kv_heads;
    if (warp >= q_per_kv) return;
    const int qh = kvh * q_per_kv + warp;
    const int qpos = pos0 + t;
    const int chunks = (head_dim + 127) / 128;
    float4 qreg[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) qreg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim) qreg[c] = *reinterpret_cast<const float4*>(qrow + d);
    }
    float4 acc[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    const int elems = 2 * head_dim;
    for (int s0 = s_begin; s0 <= attend_end; s0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, attend_end - s0 + 1);
        for (int pp = 0; pp < nb; ++pp) {
            const int s = s0 + pp;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const bool ok = s >= 0 && s < max_context && row >= 0 && row < max_context;
            const std::uint64_t rowoff =
                ok ? (std::uint64_t(row) * kv_heads + kvh) * head_dim : 0;
            for (int e = tid; e < elems; e += int(blockDim.x)) {
                const int side = (e >= head_dim) ? 1 : 0;
                const int d = e - side * head_dim;
                float val = 0.0f;
                if (ok) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    val = bf16_to_f32(cache[rowoff + d]);
                }
                smem[(pp * 2 + side) * head_dim + d] = val;
            }
        }
        __syncthreads();
        for (int pp = 0; pp < nb; ++pp) {
            const float* kp = smem + (pp * 2) * head_dim;
            const float* vp = smem + (pp * 2 + 1) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kMaxC; ++c) {
                const int d = c * 128 + lane * 4;
                if (c < chunks && d + 3 < head_dim) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + d);
                    dot = fmaf(qreg[c].x, kv.x, dot);
                    dot = fmaf(qreg[c].y, kv.y, dot);
                    dot = fmaf(qreg[c].z, kv.z, dot);
                    dot = fmaf(qreg[c].w, kv.w, dot);
                }
            }
            dot = warp_sum_32(dot);
            const float scaled = dot * score_scale;
            if (scaled > m) {
                const float alpha = expf(m - scaled);
                l = l * alpha + 1.0f;
#pragma unroll
                for (int c = 0; c < kMaxC; ++c) {
                    const int d = c * 128 + lane * 4;
                    if (c < chunks && d + 3 < head_dim) {
                        const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                        acc[c].x = fmaf(acc[c].x, alpha, vv.x);
                        acc[c].y = fmaf(acc[c].y, alpha, vv.y);
                        acc[c].z = fmaf(acc[c].z, alpha, vv.z);
                        acc[c].w = fmaf(acc[c].w, alpha, vv.w);
                    }
                }
                m = scaled;
            } else {
                const float w = expf(scaled - m);
                l += w;
#pragma unroll
                for (int c = 0; c < kMaxC; ++c) {
                    const int d = c * 128 + lane * 4;
                    if (c < chunks && d + 3 < head_dim) {
                        const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                        acc[c].x = fmaf(w, vv.x, acc[c].x);
                        acc[c].y = fmaf(w, vv.y, acc[c].y);
                        acc[c].z = fmaf(w, vv.z, acc[c].z);
                        acc[c].w = fmaf(w, vv.w, acc[c].w);
                    }
                }
            }
        }
    }
    const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim) {
            float4 o;
            o.x = acc[c].x * inv;
            o.y = acc[c].y * inv;
            o.z = acc[c].z * inv;
            o.w = acc[c].w * inv;
            *reinterpret_cast<float4*>(orow + d) = o;
        }
    }
}


// Tile-queries GQA attention: one workgroup serves a tile of up to 8 query
// (token, query-head) pairs of one KV head and stages each K/V batch in shared memory once,
// cutting cache traffic by the tile size and keeping all warps active for small q_per_kv
// (Gemma 4: q_per_kv 2 on sliding layers, 8 on full layers with head_dim 512).
__launch_bounds__(256) __global__ void attention_gqa_tile_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end, bool non_causal = false) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxC = 4;
    const int q_per_kv = q_heads / kv_heads;
    const int bq = 1;
    const int tile = int(blockIdx.x) / kv_heads;
    const int kvh = int(blockIdx.x) - tile * kv_heads;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_tok = warp / q_per_kv;
    const int qh_local = warp - warp_tok * q_per_kv;
    const int t = tile * bq + warp_tok;
    const bool t_active =
        warp < bq * q_per_kv && warp_tok < bq && t < tokens;
    const int qh = kvh * q_per_kv + qh_local;
    const int qpos = pos0 + t;
    const int chunks = (head_dim + 127) / 128;
    extern __shared__ __align__(16) float smem[];
    const int kBatch = 8;
    float4 qreg[kMaxC];
    float4 acc[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        qreg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (t_active) {
        const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
        for (int c = 0; c < kMaxC; ++c) {
            const int d = c * 128 + lane * 4;
            if (c < chunks && d + 3 < head_dim)
                qreg[c] = *reinterpret_cast<const float4*>(qrow + d);
        }
    }
    float m = -INFINITY;
    float l = 0.0f;
    const int t_first = tile * bq;
    const int t_last = min(tokens, t_first + bq) - 1;
    if (t_last < t_first) return;
    const int qpos_max = pos0 + t_last;
    const int qpos_min = pos0 + t_first;
    const int min_begin =
        (window > 0 && qpos_min - window + 1 > 0) ? (qpos_min - window + 1) : 0;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos_max;
    const int elems = 2 * head_dim;
    for (int s0 = min_begin; s0 <= attend_end; s0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, attend_end - s0 + 1);
        for (int pp = 0; pp < nb; ++pp) {
            const int s = s0 + pp;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const bool ok = s >= 0 && s < max_context && row >= 0 && row < max_context;
            const std::uint64_t rowoff =
                ok ? (std::uint64_t(row) * kv_heads + kvh) * head_dim : 0;
            for (int e = tid; e < elems; e += int(blockDim.x)) {
                const int side = (e >= head_dim) ? 1 : 0;
                const int d = e - side * head_dim;
                float val = 0.0f;
                if (ok) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    val = bf16_to_f32(cache[rowoff + d]);
                }
                smem[(pp * 2 + side) * head_dim + d] = val;
            }
        }
        __syncthreads();
        if (t_active) {
            for (int pp = 0; pp < nb; ++pp) {
                const int s = s0 + pp;
                if (s < s_begin || s > attend_end) continue;
                const float* kp = smem + (pp * 2) * head_dim;
                const float* vp = smem + (pp * 2 + 1) * head_dim;
                float dot = 0.0f;
#pragma unroll
                for (int c = 0; c < kMaxC; ++c) {
                    const int d = c * 128 + lane * 4;
                    if (c < chunks && d + 3 < head_dim) {
                        const float4 kv = *reinterpret_cast<const float4*>(kp + d);
                        dot = fmaf(qreg[c].x, kv.x, dot);
                        dot = fmaf(qreg[c].y, kv.y, dot);
                        dot = fmaf(qreg[c].z, kv.z, dot);
                        dot = fmaf(qreg[c].w, kv.w, dot);
                    }
                }
                dot = warp_sum_32(dot);
                const float scaled = dot * score_scale;
                if (scaled > m) {
                    const float alpha = expf(m - scaled);
                    l = l * alpha + 1.0f;
#pragma unroll
                    for (int c = 0; c < kMaxC; ++c) {
                        const int d = c * 128 + lane * 4;
                        if (c < chunks && d + 3 < head_dim) {
                            const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                            acc[c].x = fmaf(acc[c].x, alpha, vv.x);
                            acc[c].y = fmaf(acc[c].y, alpha, vv.y);
                            acc[c].z = fmaf(acc[c].z, alpha, vv.z);
                            acc[c].w = fmaf(acc[c].w, alpha, vv.w);
                        }
                    }
                    m = scaled;
                } else {
                    const float w = expf(scaled - m);
                    l += w;
#pragma unroll
                    for (int c = 0; c < kMaxC; ++c) {
                        const int d = c * 128 + lane * 4;
                        if (c < chunks && d + 3 < head_dim) {
                            const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                            acc[c].x = fmaf(w, vv.x, acc[c].x);
                            acc[c].y = fmaf(w, vv.y, acc[c].y);
                            acc[c].z = fmaf(w, vv.z, acc[c].z);
                            acc[c].w = fmaf(w, vv.w, acc[c].w);
                        }
                    }
                }
            }
        }
    }
    if (!t_active) return;
    const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim) {
            float4 o;
            o.x = acc[c].x * inv;
            o.y = acc[c].y * inv;
            o.z = acc[c].z * inv;
            o.w = acc[c].w * inv;
            *reinterpret_cast<float4*>(orow + d) = o;
        }
    }
}


// Flash-style query-tiled GQA prefill: one workgroup serves bq = (8 * NQ) / q_per_kv query
// tokens x q_per_kv heads of one KV head, with 8 warps each holding NQ query vectors
// in registers and streaming K/V blocks staged once in shared memory (BF16) for all warps.
// Cuts K/V traffic by bq versus per-token attention and keeps all 8 warps active for
// q_per_kv = 1 .. 8 * NQ (up to 32 for D <= 256, 16 for D = 512), covering Qwen4's
// 24Q/2KV = 12 (bq = 2) as well as Gemma 4, Flint and Qwen3-MoE. When q_per_kv does not
// divide 8 * NQ, trailing warps have tloc >= bq and are masked by qv_ok.
template <int D>
__device__ __forceinline__ void prefill_load_bf16_vec(const std::uint16_t* __restrict__ ptr,
                                                      float* __restrict__ dst) {
    constexpr int kChunk = D / 32;
    if constexpr (kChunk == 2) {
        const std::uint32_t v = *reinterpret_cast<const std::uint32_t*>(ptr);
        dst[0] = __uint_as_float(v << 16);
        dst[1] = __uint_as_float(v & 0xFFFF0000u);
    } else if constexpr (kChunk == 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(ptr);
        dst[0] = __uint_as_float(v.x << 16);
        dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(v.y << 16);
        dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
    } else if constexpr (kChunk == 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(ptr);
        dst[0] = __uint_as_float(v.x << 16);
        dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(v.y << 16);
        dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
        dst[4] = __uint_as_float(v.z << 16);
        dst[5] = __uint_as_float(v.z & 0xFFFF0000u);
        dst[6] = __uint_as_float(v.w << 16);
        dst[7] = __uint_as_float(v.w & 0xFFFF0000u);
    } else {
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        dst[0] = __uint_as_float(v0.x << 16);
        dst[1] = __uint_as_float(v0.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(v0.y << 16);
        dst[3] = __uint_as_float(v0.y & 0xFFFF0000u);
        dst[4] = __uint_as_float(v0.z << 16);
        dst[5] = __uint_as_float(v0.z & 0xFFFF0000u);
        dst[6] = __uint_as_float(v0.w << 16);
        dst[7] = __uint_as_float(v0.w & 0xFFFF0000u);
        dst[8] = __uint_as_float(v1.x << 16);
        dst[9] = __uint_as_float(v1.x & 0xFFFF0000u);
        dst[10] = __uint_as_float(v1.y << 16);
        dst[11] = __uint_as_float(v1.y & 0xFFFF0000u);
        dst[12] = __uint_as_float(v1.z << 16);
        dst[13] = __uint_as_float(v1.z & 0xFFFF0000u);
        dst[14] = __uint_as_float(v1.w << 16);
        dst[15] = __uint_as_float(v1.w & 0xFFFF0000u);
    }
}


template <int D, int NQ = 2>
__launch_bounds__(256) __global__ void attention_gqa_prefill_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end, bool non_causal) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kChunk = D / 32;
    constexpr int BK = 4096 / D; // K + V = 2 * BK * D * 2 bytes = 16 KiB
    constexpr int kVecsPerRow = D / 8;
    constexpr int kChunksPerSide = BK * kVecsPerRow;
    extern __shared__ __align__(16) std::uint16_t skv[];
    const int q_per_kv = q_heads / kv_heads;
    const int bq = (8 * NQ) / q_per_kv;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvh = int(blockIdx.y);
    const int t0 = int(blockIdx.x) * bq;
    if (t0 >= tokens) return;
    const int t_end = min(tokens, t0 + bq);
    const int qpos_tile_max = pos0 + t_end - 1;
    const int qpos_tile_min = pos0 + t0;
    // Non-causal attention must see the whole prompt, not just the last query
    // in this query tile: a query tile before the final one has qpos_tile_max
    // smaller than pos0 + tokens - 1.
    const int attend_max = non_causal ? (pos0 + tokens - 1) : qpos_tile_max;
    const int min_begin =
        (window > 0 && qpos_tile_min - window + 1 > 0) ? (qpos_tile_min - window + 1) : 0;

    bool qv_ok[NQ];
    int qv_t[NQ];
    int qv_h[NQ];
    int qv_pos[NQ];
    int qv_sbegin[NQ];
    float qreg[NQ][kChunk];
    float acc[NQ][kChunk];
    float m[NQ];
    float l[NQ];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        const int widx = warp * NQ + i;
        const int tloc = widx / q_per_kv;
        const int qhl = widx - tloc * q_per_kv;
        const int t = t0 + tloc;
        qv_t[i] = t;
        qv_h[i] = kvh * q_per_kv + qhl;
        qv_pos[i] = pos0 + t;
        // When q_per_kv does not divide 8 * NQ, trailing warps would map past this tile's
        // bq query rows; mask them so they neither read nor write another tile's rows.
        qv_ok[i] = tloc < bq && t < tokens;
        qv_sbegin[i] =
            (window > 0 && qv_pos[i] - window + 1 > 0) ? (qv_pos[i] - window + 1) : 0;
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < kChunk; ++r) {
            qreg[i][r] = 0.0f;
            acc[i][r] = 0.0f;
        }
        if (qv_ok[i]) {
            const float* qrow =
                q + (std::uint64_t(t) * q_heads + qv_h[i]) * D + lane * kChunk;
            if constexpr (kChunk == 2) {
                const float2 v = *reinterpret_cast<const float2*>(qrow);
                qreg[i][0] = v.x;
                qreg[i][1] = v.y;
            } else {
#pragma unroll
                for (int r4 = 0; r4 < kChunk; r4 += 4) {
                    const float4 v = *reinterpret_cast<const float4*>(qrow + r4);
                    qreg[i][r4 + 0] = v.x;
                    qreg[i][r4 + 1] = v.y;
                    qreg[i][r4 + 2] = v.z;
                    qreg[i][r4 + 3] = v.w;
                }
            }
        }
    }

    for (int s0 = min_begin; s0 <= attend_max; s0 += BK) {
        __syncthreads();
        const int nb = min(BK, attend_max - s0 + 1);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int side = idx / kChunksPerSide;
            const int rem = idx - side * kChunksPerSide;
            const int p = rem / kVecsPerRow;
            const int col = (rem - p * kVecsPerRow) * 8;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            const int s = s0 + p;
            if (p < nb && s >= 0 && s < max_context) {
                const int row = (cache_rows > 0) ? (s % cache_rows) : s;
                if (row >= 0 && row < max_context) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    const std::uint16_t* src =
                        cache + (std::uint64_t(row) * kv_heads + kvh) * D + col;
                    val = *reinterpret_cast<const uint4*>(src);
                }
            }
            *reinterpret_cast<uint4*>(skv + (side * BK + p) * D + col) = val;
        }
        __syncthreads();
        for (int p = 0; p < nb; ++p) {
            const int s = s0 + p;
            const std::uint16_t* kp = skv + p * D + lane * kChunk;
            const std::uint16_t* vp = skv + (BK + p) * D + lane * kChunk;
            bool act[NQ];
            bool any = false;
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const int attend_hi = non_causal ? attend_max : qv_pos[i];
                act[i] = qv_ok[i] && s <= attend_hi && s >= qv_sbegin[i];
                any = any || act[i];
            }
            if (!any) continue;
            float kf[kChunk];
            float vf[kChunk];
            prefill_load_bf16_vec<D>(kp, kf);
            prefill_load_bf16_vec<D>(vp, vf);
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                if (!act[i]) continue;
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < kChunk; ++r) dot = fmaf(qreg[i][r], kf[r], dot);
                dot = warp_sum_32(dot);
                const float scaled = dot * score_scale;
                if (scaled > m[i]) {
                    const float alpha = prefill_fast_exp(m[i] - scaled);
                    l[i] = l[i] * alpha + 1.0f;
#pragma unroll
                    for (int r = 0; r < kChunk; ++r) acc[i][r] = fmaf(acc[i][r], alpha, vf[r]);
                    m[i] = scaled;
                } else {
                    const float w = prefill_fast_exp(scaled - m[i]);
                    l[i] += w;
#pragma unroll
                    for (int r = 0; r < kChunk; ++r) acc[i][r] = fmaf(w, vf[r], acc[i][r]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        if (!qv_ok[i]) continue;
        const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
        float* orow = out + (std::uint64_t(qv_t[i]) * q_heads + qv_h[i]) * D + lane * kChunk;
        if constexpr (kChunk == 2) {
            const float2 v = make_float2(acc[i][0] * inv, acc[i][1] * inv);
            *reinterpret_cast<float2*>(orow) = v;
        } else {
#pragma unroll
            for (int r4 = 0; r4 < kChunk; r4 += 4) {
                float4 v;
                v.x = acc[i][r4 + 0] * inv;
                v.y = acc[i][r4 + 1] * inv;
                v.z = acc[i][r4 + 2] * inv;
                v.w = acc[i][r4 + 3] * inv;
                *reinterpret_cast<float4*>(orow + r4) = v;
            }
        }
    }
}


// Opt-in quantized KV cache: symmetric per-(token, kv_head) int8 K/V plus one FP32 scale
// each. Data lives in the first cache_rows*kv_heads*head_dim bytes of the existing cache
// buffers and scales in the aligned tail; the BF16 cache allocation is larger than this.
__launch_bounds__(256) __global__ void kv_store_int8_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int head_dim, int max_context, int cache_rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::uint64_t src_base =
        (std::uint64_t(t) * kv_heads + h) * std::uint64_t(head_dim);
    const std::uint64_t dst_base =
        (std::uint64_t(row) * kv_heads + h) * std::uint64_t(head_dim);
    const std::uint64_t data_bytes =
        (std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
             std::uint64_t(kv_heads) * std::uint64_t(head_dim) + 3ull) &
        ~3ull;
    auto* ks = reinterpret_cast<float*>(k_cache + data_bytes);
    auto* vs = reinterpret_cast<float*>(v_cache + data_bytes);
    auto quant = [&](const float* src, std::uint8_t* dst, float* scales) {
        float amax = 0.0f;
        for (int d = lane; d < head_dim; d += 32)
            amax = fmaxf(amax, fabsf(src[src_base + d]));
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            int qi = __float2int_rn(src[src_base + d] * inv);
            qi = max(-127, min(127, qi));
            dst[dst_base + d] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qi));
        }
        if (lane == 0) scales[std::uint64_t(row) * kv_heads + h] = amax * (1.0f / 127.0f);
    };
    quant(k, k_cache, ks);
    quant(v, v_cache, vs);
}


__launch_bounds__(128) __global__ void attention_gqa_int8_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    const std::uint64_t data_bytes =
        (std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
             std::uint64_t(kv_heads) * std::uint64_t(head_dim) + 3ull) &
        ~3ull;
    const float* ks = reinterpret_cast<const float*>(k_cache + data_bytes);
    const float* vs = reinterpret_cast<const float*>(v_cache + data_bytes);
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint64_t kvrow = (std::uint64_t(row) * kv_heads + kvh);
        const std::int8_t* krow =
            reinterpret_cast<const std::int8_t*>(k_cache) + kvrow * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], float(krow[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale * ks[kvrow];
        const std::int8_t* vrow =
            reinterpret_cast<const std::int8_t*>(v_cache) + kvrow * head_dim;
        const float vscale = vs[kvrow];
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + float(vrow[lane + 32 * r]) * vscale;
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w * vscale, float(vrow[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


/**
 * @brief Grouped GQA attention for INT8 KV caches.
 *
 * One workgroup per (token, KV head); each warp owns one query head of that KV group.
 * K/V rows and their per-(row, kv_head) scales are staged once into shared memory in
 * batches of kBatch and reused by every warp, cutting K/V global traffic by q_per_kv.
 * head_dim = 32 * R, R in {1, 2, 4, 8, 16}. Requires q_per_kv in [1, 32].
 */
template <int R>
__launch_bounds__(1024) __global__ void attention_gqa_int8_grouped_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kD = R * 32;
    constexpr int kBatch = 16;
    __shared__ std::int8_t sk[kBatch * kD];
    __shared__ std::int8_t sv[kBatch * kD];
    __shared__ float sks[kBatch];
    __shared__ float svs[kBatch];
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_per_kv = q_heads / kv_heads;
    const bool active = warp < q_per_kv;
    const int qh = kvh * q_per_kv + warp;
    const int qpos = pos0 + t;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::uint64_t data_bytes =
        (std::uint64_t(rows) * std::uint64_t(kv_heads) * std::uint64_t(kD) + 3ull) & ~3ull;
    const float* ks = reinterpret_cast<const float*>(k_cache + data_bytes);
    const float* vs = reinterpret_cast<const float*>(v_cache + data_bytes);
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = 0.0f;
    if (active) {
        const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s0 = s_begin; s0 <= qpos; s0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, qpos - s0 + 1);
        const int elems = nb * kD;
        for (int idx = tid; idx < elems; idx += int(blockDim.x)) {
            const int p = idx / kD;
            const int d = idx - p * kD;
            const int s = s0 + p;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const std::size_t kvrow =
                std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
            sk[idx] = reinterpret_cast<const std::int8_t*>(k_cache)[kvrow * kD + d];
            sv[idx] = reinterpret_cast<const std::int8_t*>(v_cache)[kvrow * kD + d];
        }
        if (tid < nb) {
            const int s = s0 + tid;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const std::size_t kvrow =
                std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
            sks[tid] = ks[kvrow];
            svs[tid] = vs[kvrow];
        }
        __syncthreads();
        if (active) {
            for (int p = 0; p < nb; ++p) {
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r)
                    dot = fmaf(qreg[r], float(sk[p * kD + lane + 32 * r]), dot);
                dot = warp_sum_32(dot);
                const float scaled = dot * score_scale * sks[p];
                const float vscale = svs[p];
                if (scaled > m) {
                    const float alpha = expf(m - scaled);
                    l = l * alpha + 1.0f;
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r] = acc[r] * alpha +
                                 float(sv[p * kD + lane + 32 * r]) * vscale;
                    m = scaled;
                } else {
                    const float w = expf(scaled - m);
                    l += w;
                    const float wv = w * vscale;
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r] = fmaf(wv, float(sv[p * kD + lane + 32 * r]), acc[r]);
                }
            }
        }
    }
    if (active) {
        const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
        float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = acc[r] * inv;
    }
}


template <int R>
void launch_attention_gqa_int8_grouped(const float* q, const std::uint8_t* k_cache,
                                       const std::uint8_t* v_cache, int tokens, int pos0,
                                       int max_context, int q_heads, int kv_heads,
                                       float* out, float score_scale, int window,
                                       int cache_rows, hipStream_t stream) {
    const int q_per_kv = q_heads / kv_heads;
    const unsigned blocks = static_cast<unsigned>(tokens * kv_heads);
    const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
    const int smem = 2 * 16 * (R * 32) + 2 * 16 * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_int8_grouped_kernel", blocks, 1, 1, threads, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * (R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                (R * 32ull + 8ull),
        std::uint64_t(tokens) * q_heads * (R * 32) * 4ull);
    attention_gqa_int8_grouped_kernel<R><<<blocks, threads, 0, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// BF16 host-staged GQA attention: identical per-warp online-softmax accumulation to
// attention_gqa_kernel over a chunk of BF16 K/V rows staged in a device buffer, so a
// host-backed BF16 cache reproduces the flat cache output in bounded VRAM.
template <int R>
__launch_bounds__(128) __global__ void attention_gqa_bf16_stream_chunk_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_stage,
    const std::uint16_t* __restrict__ v_stage, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, float score_scale,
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
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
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
        const std::size_t row = (std::size_t(r) * std::size_t(kv_heads) + std::size_t(kvh)) *
                                std::size_t(kD);
        const std::uint16_t* krow = k_stage + row;
        const std::uint16_t* vrow = v_stage + row;
        float dot = 0.0f;
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
            dot = fmaf(qreg[rr], bf16_to_f32(krow[lane + 32 * rr]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                acc[rr] = acc[rr] * alpha + bf16_to_f32(vrow[lane + 32 * rr]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                acc[rr] = fmaf(w, bf16_to_f32(vrow[lane + 32 * rr]), acc[rr]);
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
__launch_bounds__(32) __global__ void attention_gqa_bf16_stream_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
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
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// 4 KiB paged BF16 KV cache (shared page pool): each page holds `tpp` tokens, each token
// occupying [K row (kv_heads*head_dim bf16)][V row] contiguously.
__launch_bounds__(256) __global__ void kv_store_paged_kernel(
    const std::uint64_t* __restrict__ page_table, const float* __restrict__ k,
    const float* __restrict__ v, int tokens, int pos0, int kv_heads, int head_dim, int tpp,
    int max_context, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int page = pos / tpp;
    const int slot = pos - page * tpp;
    // Segment table: one pointer per 16-page (64 KiB) slab; page offset inside the slab.
    const std::uint64_t seg = page_table[page >> 4];
    if (seg == 0) return;
    const std::uint64_t base = seg + std::uint64_t(page & 15) * 4096ull;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
    auto* kdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off);
    auto* vdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off + row_bytes);
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * head_dim + d;
    const std::uint64_t dst = std::uint64_t(h) * head_dim + d;
    kdst[dst] = f32_to_bf16_rne(k[src]);
    vdst[dst] = f32_to_bf16_rne(v[src]);
}


__launch_bounds__(128) __global__ void attention_gqa_paged_kernel(
    const float* __restrict__ q, const std::uint64_t* __restrict__ page_table, int tokens,
    int pos0, int q_heads, int kv_heads, int head_dim, int tpp, float* __restrict__ out,
    float score_scale, int window, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int page = s / tpp;
        const int slot = s - page * tpp;
        const std::uint64_t seg = page_table[page >> 4];
        const std::uint64_t base = seg + std::uint64_t(page & 15) * 4096ull;
        const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
        const auto* kbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off) +
            std::size_t(kvh) * head_dim;
        const auto* vbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off + row_bytes) +
            std::size_t(kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(kbase[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(vbase[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w, bf16_to_f32(vbase[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


// Per-page 4 KiB paged BF16 KV for the host-backed LRU pool: page_table[logical_page] holds
// the device address of a 4 KiB page directly (0 when nonresident; callers ensure residency).
__launch_bounds__(256) __global__ void kv_store_paged_page_kernel(
    const std::uint64_t* __restrict__ page_table, const float* __restrict__ k,
    const float* __restrict__ v, int tokens, int pos0, int kv_heads, int head_dim, int tpp,
    int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const int page = row / tpp;
    const int slot = row - page * tpp;
    const std::uint64_t base = page_table[page];
    if (base == 0) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
    auto* kdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off);
    auto* vdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off + row_bytes);
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * head_dim + d;
    const std::uint64_t dst = std::uint64_t(h) * head_dim + d;
    kdst[dst] = f32_to_bf16_rne(k[src]);
    vdst[dst] = f32_to_bf16_rne(v[src]);
}


__launch_bounds__(128) __global__ void attention_gqa_paged_page_kernel(
    const float* __restrict__ q, const std::uint64_t* __restrict__ page_table, int tokens,
    int pos0, int q_heads, int kv_heads, int head_dim, int tpp, float* __restrict__ out,
    float score_scale, int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const int page = row / tpp;
        const int slot = row - page * tpp;
        const std::uint64_t base = page_table[page];
        if (base == 0) continue;
        const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
        const auto* kbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off) + std::size_t(kvh) * head_dim;
        const auto* vbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off + row_bytes) + std::size_t(kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(kbase[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(vbase[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w, bf16_to_f32(vbase[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


__launch_bounds__(256) __global__ void kv_store_paged_rows_kernel(
    PageTableRows32 tables, IntRows32 positions, const float* __restrict__ k,
    const float* __restrict__ v, int rows, int kv_heads, int head_dim, int tpp,
    int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(rows) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = positions.p[t];
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const int page = row / tpp;
    const int slot = row - page * tpp;
    const std::uint64_t base = tables.p[t][page];
    if (base == 0) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
    auto* kdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off);
    auto* vdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off + row_bytes);
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * head_dim + d;
    const std::uint64_t dst = std::uint64_t(h) * head_dim + d;
    kdst[dst] = f32_to_bf16_rne(k[src]);
    vdst[dst] = f32_to_bf16_rne(v[src]);
}


__launch_bounds__(128) __global__ void attention_gqa_paged_rows_kernel(
    const float* __restrict__ q, PageTableRows32 tables, IntRows32 positions, int rows,
    int q_heads, int kv_heads, int head_dim, int tpp, float* __restrict__ out,
    float score_scale, int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= rows || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = positions.p[t];
    const std::uint64_t* page_table = tables.p[t];
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const int page = row / tpp;
        const int slot = row - page * tpp;
        const std::uint64_t base = page_table[page];
        if (base == 0) continue;
        const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
        const auto* kbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off) + std::size_t(kvh) * head_dim;
        const auto* vbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off + row_bytes) + std::size_t(kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(kbase[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(vbase[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w, bf16_to_f32(vbase[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}


/**
 * @brief Batched MLA K absorption: q_cat[t, h, 0..kv_rank) = W_k(h) * q_nope[t, h].
 *
 * `attn_kv_b` is Q4_K with 512 input columns (288 bytes/row) and 256 rows per head (first 128
 * rows are k_nope, next 128 v). `q_proj` is laid out as [T, q_row_stride] with each head's
 * q_nope at `h * head_dim_q` and q_pe at `h * head_dim_q + nope_dim`; the rotary tail is
 * copied into q_cat[t, h, kv_rank..kv_rank+rope_dim).
 *
 * The original kernel launched one block per (token, head) and re-decoded the same
 * `nope_dim x 288` weight block for every token. This version processes up to `NT`
 * consecutive tokens per block: each decoded weight value is multiplied by `NT` query rows,
 * so weight reads/decodes drop by up to `NT`x. One block has 8 warps; warp `w` accumulates
 * the partial dot over output rows `i = w, w + 8, ...` for every token, then the per-token
 * partials are reduced across the 8 warps.
 *
 * @tparam NT Maximum tokens per block (1, 4 or 8).
 */
template <int NT>
__launch_bounds__(256) __global__ void mla_absorb_q4k_kernel(
    const std::uint8_t* __restrict__ kv_b, int tokens, int heads, int nope_dim, int kv_rank,
    int rope_dim, const float* __restrict__ q_proj, int q_row_stride, int head_dim_q,
    float* __restrict__ q_cat, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ float smem[];
    // smem layout: [8 warps][512] partials, then [NT][256] staged q_nope.
    constexpr int kWarps = 8;
    constexpr int kMaxKv = 512;
    constexpr int kMaxNope = 256;
    float* partial = smem;
    float* qn = smem + kWarps * kMaxKv;
    const int t0 = int(blockIdx.x) * NT;
    const int h = int(blockIdx.y);
    if (t0 >= tokens || h >= heads) return;
    const int nt = min(NT, tokens - t0);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qk_width = kv_rank + rope_dim;
    const int row_base = h * 256;
    for (int j = tid; j < nt * nope_dim; j += 256) {
        const int ti = j / nope_dim;
        const int d = j - ti * nope_dim;
        qn[ti * kMaxNope + d] =
            q_proj[std::uint64_t(t0 + ti) * q_row_stride +
                    std::uint64_t(h) * head_dim_q + d];
    }
    if (tid < nt * rope_dim) {
        const int ti = tid / rope_dim;
        const int d = tid - ti * rope_dim;
        float* qrow = q_cat + (std::uint64_t(t0 + ti) * heads + h) * qk_width;
        qrow[kv_rank + d] =
            q_proj[std::uint64_t(t0 + ti) * q_row_stride +
                    std::uint64_t(h) * head_dim_q + nope_dim + d];
    }
    __syncthreads();
    constexpr int kRowBytes = 288; // 512 values as two Q4_K blocks
    float acc0[NT][8];
    float acc1[NT][8];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc0[ti][j] = 0.0f;
            acc1[ti][j] = 0.0f;
        }
    }
    int idx0[8], idx1[8];
    for (int i = warp; i < nope_dim; i += kWarps) {
        const std::uint8_t* row = kv_b + std::uint64_t(row_base + i) * kRowBytes;
        float v0[8], v1[8];
        decode256<kQ4_K>(row, lane, v0, idx0);
        decode256<kQ4_K>(row + 144, lane, v1, idx1);
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            if (ti >= nt) break;
            const float qv = qn[ti * kMaxNope + i];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc0[ti][j] = fmaf(qv, v0[j], acc0[ti][j]);
                acc1[ti][j] = fmaf(qv, v1[j], acc1[ti][j]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        if (ti >= nt) break;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            partial[warp * kMaxKv + idx0[j]] = acc0[ti][j];
            partial[warp * kMaxKv + 256 + idx1[j]] = acc1[ti][j];
        }
        __syncthreads();
        float* qrow = q_cat + (std::uint64_t(t0 + ti) * heads + h) * qk_width;
        for (int j = tid; j < kv_rank; j += 256) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) sum += partial[w * kMaxKv + j];
            qrow[j] = sum;
        }
    }
}


// Split MLA K absorption for block-32 weights laid out [nope_dim, kv_rank, heads]:
// q_cat[t,h,0..kv_rank) = W_k[h] * q_nope[t,h], plus the rotated q_pe tail copy.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void mla_absorb_block32_kernel(
    const std::uint8_t* __restrict__ wk_b, int tokens, int heads, int nope_dim, int kv_rank,
    int rope_dim, const float* __restrict__ q_proj, int q_row_stride, int head_dim_q,
    float* __restrict__ q_cat, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ float qn[];
    const int t = int(blockIdx.x);
    const int h = int(blockIdx.y);
    if (t >= tokens || h >= heads) return;
    const int tid = int(threadIdx.x);
    const int qk_width = kv_rank + rope_dim;
    const float* qbase =
        q_proj + std::uint64_t(t) * q_row_stride + std::uint64_t(h) * head_dim_q;
    for (int i = tid; i < nope_dim; i += 256) qn[i] = qbase[i];
    float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_width;
    if (tid < rope_dim) qrow[kv_rank + tid] = qbase[nope_dim + tid];
    __syncthreads();
    constexpr int kBB = BlockBytes<Type>::value;
    const int blocks = nope_dim >> 5;
    const std::uint64_t row_bytes = std::uint64_t(blocks) * kBB;
    const std::uint8_t* wh =
        wk_b + std::uint64_t(h) * std::uint64_t(kv_rank) * row_bytes;
    for (int o = tid; o < kv_rank; o += 256) {
        const std::uint8_t* row = wh + std::uint64_t(o) * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            float v[32];
            decode32<Type>(row + b * kBB, v);
#pragma unroll
            for (int j = 0; j < 32; ++j) acc = fmaf(v[j], qn[b * 32 + j], acc);
        }
        qrow[o] = acc;
    }
}


// DeepSeek-V2 MLA attention: q_cat [T, heads, qk_dim], BF16 cache [max_context, qk_dim] with
// the first v_dim values serving as the shared value latent. Output latent [heads, T, v_dim].
__launch_bounds__(128) __global__ void mla_attention_kernel(
    const float* __restrict__ q_cat, const std::uint16_t* __restrict__ k_cache, int tokens,
    int pos0, int max_context, int heads, int qk_dim, int v_dim, float score_scale,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 576;
    constexpr int kMaxV = 512;
    constexpr int kWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem; // [4][512]
    float* part_m = smem + kWarps * kMaxV;
    float* part_l = part_m + kWarps;
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_dim;
    const int qk_per_lane = qk_dim / 32;
    const int v_per_lane = v_dim / 32;
    float qreg[kMaxQK / 32];
    for (int r = 0; r < qk_per_lane; ++r) qreg[r] = qrow[lane + 32 * r];
    float acc[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int s = warp; s <= qpos; s += kWarps) {
        const std::uint16_t* krow = k_cache + std::uint64_t(s) * qk_dim;
        float dot = 0.0f;
        for (int r = 0; r < qk_per_lane; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(krow[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(krow[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = fmaf(w, bf16_to_f32(krow[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < v_per_lane; ++r) part_out[warp * kMaxV + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kWarps, qpos + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < v_per_lane; ++r)
            gout[r] += scale * part_out[w * kMaxV + lane + 32 * r];
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = gout[r] * inv;
}


/**
 * @brief Head-shared MLA attention: one workgroup covers `HPB` query heads for one token.
 *
 * The standard MLA latent KV row is [kv_rank + rope_dim] and is shared by every query head,
 * but the original kernel launched one block per (token, head), so every head re-read the same
 * BF16 KV rows from global memory. Here warp `w` owns query head `h0 + w`, while the whole
 * workgroup cooperatively stages each KV row once into a double-buffered shared-memory row.
 * One `__syncthreads()` per position is sufficient with double buffering: iteration `s` stages
 * parity `s & 1` while the previous parity may still be read, and the barrier guarantees all
 * warps finished the older parity before it is reused two iterations later.
 *
 * `HPB` warps = `HPB` heads per block; inactive warps when `heads` is not a multiple of `HPB`
 * still participate in staging/barriers and only skip the math and output write.
 */
template <int HPB>
__launch_bounds__(32 * HPB) __global__ void mla_attention_shared_kernel(
    const float* __restrict__ q_cat, const std::uint16_t* __restrict__ k_cache, int tokens,
    int pos0, int max_context, int heads, int qk_dim, int v_dim, float score_scale,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 576;
    constexpr int kMaxV = 512;
    extern __shared__ float smem[]; // [2][kMaxQK] double-buffered KV row
    const int block = int(blockIdx.x);
    const int groups = (heads + HPB - 1) / HPB;
    const int t = block / groups;
    const int h0 = (block % groups) * HPB;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = h0 + warp;
    const bool active = h < heads;
    const int qpos = pos0 + t;
    const int nthreads = 32 * HPB;
    const int qk_per_lane = qk_dim / 32;
    const int v_per_lane = v_dim / 32;
    float qreg[kMaxQK / 32];
    if (active) {
        const float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_dim;
        for (int r = 0; r < qk_per_lane; ++r) qreg[r] = qrow[lane + 32 * r];
    }
    float acc[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int s = 0; s <= qpos; ++s) {
        float* srow = smem + (s & 1) * kMaxQK;
        const std::uint16_t* krow = k_cache + std::uint64_t(s) * qk_dim;
        for (int i = tid; i < qk_dim; i += nthreads)
            srow[i] = bf16_to_f32(krow[i]);
        __syncthreads();
        if (!active) continue;
        float dot = 0.0f;
        for (int r = 0; r < qk_per_lane; ++r)
            dot = fmaf(qreg[r], srow[lane + 32 * r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = acc[r] * alpha + srow[lane + 32 * r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = fmaf(w, srow[lane + 32 * r], acc[r]);
        }
    }
    if (!active) return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = acc[r] * inv;
}


/**
 * @brief Head-shared MLA decode attention with position-split warps and optional KV split.
 *
 * The prefill head-shared kernel gives every warp all positions and relies on prompt
 * length for parallelism. Decode has one token, so dropping from `heads * 4` warps to
 * `heads` warps would starve the GPU. This kernel keeps the original four position streams
 * per head: warp `h_local * 4 + pg` owns head `h0 + h_local` and positions
 * `pg, pg + 4, ...`. In each iteration the whole workgroup stages the four positions
 * `4*it + 0..3` once into a double-buffered shared tile, so `HPB` heads share every KV load.
 * The per-warp online-softmax order and the four-way merge match `mla_attention_kernel`
 * exactly, so the output is bit-identical for the non-split case.
 *
 * With `chunks > 1`, `blockIdx.x` enumerates `(token, head group, chunk)` and each block
 * processes a contiguous slice of the 4-position iterations. The per-head partial state
 * `(max, sum, unnormalized accumulator)` is written to `state` and combined by
 * `mla_attention_decode_merge_kernel`. This is the split-KV pattern that raises the decode
 * grid from `tokens * groups` blocks (4 for DeepSeek-V2-Lite) to `tokens * groups * chunks`.
 *
 * @param chunks Number of KV position chunks per (token, head group); 1 writes `out` directly.
 * @param state  Partial-state buffer `[tokens][groups][chunks][HPB][2 + v_dim]`, only read
 *               when `chunks > 1`.
 */
template <int HPB>
__launch_bounds__(32 * HPB * 4) __global__ void mla_attention_decode_shared_kernel(
    const float* __restrict__ q_cat, const std::uint16_t* __restrict__ k_cache, int tokens,
    int pos0, int max_context, int heads, int qk_dim, int v_dim, float score_scale,
    int chunks, float* __restrict__ state, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 576;
    constexpr int kMaxV = 512;
    constexpr int kPosWarps = 4;
    constexpr int kWarps = HPB * kPosWarps;
    extern __shared__ float smem[]; // [2][4][kMaxQK] staging, then partials
    float* stage = smem;
    float* part_m = stage + 2 * kPosWarps * kMaxQK;
    float* part_l = part_m + HPB * kPosWarps;
    float* part_out = part_l + HPB * kPosWarps;
    const int block = int(blockIdx.x);
    const int chunk = block % chunks;
    const int tg = block / chunks;
    const int groups = (heads + HPB - 1) / HPB;
    const int t = tg / groups;
    const int h0 = (tg % groups) * HPB;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h_local = warp >> 2;
    const int pg = warp & 3;
    const int h = h0 + h_local;
    const bool active = h < heads;
    const int qpos = pos0 + t;
    const int nthreads = 32 * kWarps;
    const int qk_per_lane = qk_dim / 32;
    const int v_per_lane = v_dim / 32;
    float qreg[kMaxQK / 32];
    if (active) {
        const float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_dim;
        for (int r = 0; r < qk_per_lane; ++r) qreg[r] = qrow[lane + 32 * r];
    }
    float acc[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int iters = (qpos + kPosWarps) / kPosWarps;
    const int it_begin = (iters * chunk) / chunks;
    const int it_end = (iters * (chunk + 1)) / chunks;
    for (int it = it_begin; it < it_end; ++it) {
        const int base = it * kPosWarps;
        float* sbuf = stage + (it & 1) * kPosWarps * kMaxQK;
#pragma unroll
        for (int pp = 0; pp < kPosWarps; ++pp) {
            const int s = base + pp;
            if (s > qpos) break;
            const std::uint16_t* krow = k_cache + std::uint64_t(s) * qk_dim;
            float* dst = sbuf + pp * kMaxQK;
            for (int i = tid; i < qk_dim; i += nthreads)
                dst[i] = bf16_to_f32(krow[i]);
        }
        __syncthreads();
        if (!active) continue;
        const int s = base + pg;
        if (s > qpos) continue;
        const float* srow = sbuf + pg * kMaxQK;
        float dot = 0.0f;
        for (int r = 0; r < qk_per_lane; ++r)
            dot = fmaf(qreg[r], srow[lane + 32 * r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = acc[r] * alpha + srow[lane + 32 * r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = fmaf(w, srow[lane + 32 * r], acc[r]);
        }
    }
    if (active) {
        const int slot = h_local * kPosWarps + pg;
        if (lane == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        float* dst = part_out + slot * kMaxV;
        for (int r = 0; r < v_per_lane; ++r) dst[lane + 32 * r] = acc[r];
    }
    __syncthreads();
    if (!active || pg != 0) return;
    const int slot0 = h_local * kPosWarps;
    const int valid = kPosWarps;
    float gm = -INFINITY;
    for (int w = 0; w < valid; ++w) gm = fmaxf(gm, part_m[slot0 + w]);
    float gl = 0.0f;
    float gout[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid; ++w) {
        const float scale =
            (part_m[slot0 + w] == -INFINITY) ? 0.0f : expf(part_m[slot0 + w] - gm);
        gl += part_l[slot0 + w] * scale;
        const float* src = part_out + (slot0 + w) * kMaxV;
        for (int r = 0; r < v_per_lane; ++r) gout[r] += scale * src[lane + 32 * r];
    }
    if (chunks > 1) {
        const int group = h0 / HPB;
        const std::size_t base =
            std::size_t(((t * groups + group) * chunks + chunk) * HPB + h_local) *
            std::size_t(2 + v_dim);
        if (lane == 0) {
            state[base] = gm;
            state[base + 1] = gl;
        }
        for (int r = 0; r < v_per_lane; ++r)
            state[base + 2 + lane + 32 * r] = gout[r];
        return;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = gout[r] * inv;
}


/**
 * @brief Deterministic merge for split-KV head-shared MLA decode attention.
 *
 * Combines the partial states written by `mla_attention_decode_shared_kernel` in chunk order
 * `0..chunks-1` using the same online-softmax recurrence, then normalizes and writes the
 * latent output. One warp per `(token, head)`; each lane owns `v_dim / 32` latent channels.
 *
 * @param state Partial-state buffer `[tokens][groups][chunks][hpb][2 + v_dim]`.
 */
__launch_bounds__(32) __global__ void mla_attention_decode_merge_kernel(
    const float* __restrict__ state, int tokens, int groups, int chunks, int heads, int hpb,
    int v_dim, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxV = 512;
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens || h >= heads) return;
    const int lane = int(threadIdx.x) & 31;
    const int v_per_lane = v_dim / 32;
    const int group = h / hpb;
    const int h_local = h % hpb;
    const std::size_t stride = std::size_t(2 + v_dim);
    float gm = -INFINITY;
    float gl = 0.0f;
    float gout[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) gout[r] = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const std::size_t base =
            std::size_t(((t * groups + group) * chunks + c) * hpb + h_local) * stride;
        const float cm = state[base];
        const float cl = state[base + 1];
        if (!(cl > 0.0f)) continue;
        if (cm > gm) {
            const float alpha = (gm == -INFINITY) ? 0.0f : expf(gm - cm);
            gl *= alpha;
            for (int r = 0; r < v_per_lane; ++r) gout[r] *= alpha;
            gm = cm;
        }
        const float w = expf(cm - gm);
        gl += cl * w;
        for (int r = 0; r < v_per_lane; ++r)
            gout[r] += w * state[base + 2 + lane + 32 * r];
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = gout[r] * inv;
}


void rope_qk_f32(float* q, float* k, int q_heads, int kv_heads, int tokens, int pos0,
                 int head_dim, const float* inv_freq, hipStream_t stream, float rope_scale) {
    if (tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || head_dim > 512 ||
        (head_dim & 1) != 0)
        throw std::invalid_argument("rope_qk_f32: unsupported geometry");
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_qk_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * std::uint64_t(q_heads + kv_heads) * head_dim * 8ull +
            std::uint64_t(tokens) * head_dim * 4ull,
        std::uint64_t(tokens) * std::uint64_t(q_heads + kv_heads) * head_dim * 8ull);
    rope_qk_kernel<<<tokens, 256, 0, stream>>>(q, k, q_heads, kv_heads, tokens, pos0,
                                               head_dim, inv_freq, rope_scale, ts.slot,
                                               ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rope_f32(float* x, const int* positions, int tokens, int heads, int head_dim,
              int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
              hipStream_t stream, int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull +
            std::uint64_t(tokens) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_kernel<<<grid, 32, 0, stream>>>(x, positions, 0, tokens, heads, head_dim, rope_start,
                                         rope_dim, inv_freq, interleaved, token_stride,
                                         head_stride, rope_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rope_pos_f32(float* x, int pos0, int tokens, int heads, int head_dim, int rope_start,
                  int rope_dim, const float* inv_freq, bool interleaved, hipStream_t stream,
                  int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_kernel<<<grid, 32, 0, stream>>>(x, nullptr, pos0, tokens, heads, head_dim, rope_start,
                                         rope_dim, inv_freq, interleaved, token_stride,
                                         head_stride, rope_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rope_pos_dev_f32(float* x, const int* pos_dev, int tokens, int heads, int head_dim,
                    int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
                    hipStream_t stream, int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_pos_dev_kernel<<<grid, 32, 0, stream>>>(x, pos_dev, tokens, heads, head_dim, rope_start,
                                                 rope_dim, inv_freq, interleaved, token_stride,
                                                 head_stride, rope_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rope_rows_f32(float* x, const int* positions, int rows, int heads, int head_dim,
                   int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
                   hipStream_t stream, int token_stride, int head_stride, float rope_scale) {
    if (rows <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    for (int r0 = 0; r0 < rows; r0 += 64) {
        const int chunk = std::min(64, rows - r0);
        IntRows64 rp{};
        for (int i = 0; i < chunk; ++i) rp.p[i] = positions[r0 + i];
        const unsigned grid = static_cast<unsigned>(chunk * heads);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "rope_rows_kernel", grid, 1, 1, 32, 1, 1, 0,
            std::uint64_t(chunk) * heads * std::uint64_t(rope_dim) * 4ull +
                std::uint64_t(chunk) * 4ull,
            std::uint64_t(chunk) * heads * std::uint64_t(rope_dim) * 4ull);
        rope_rows_kernel<<<grid, 32, 0, stream>>>(
            x + std::uint64_t(r0) * std::uint64_t(token_stride), rp, chunk, heads, head_dim,
            rope_start, rope_dim, inv_freq, interleaved, token_stride, head_stride, rope_scale,
            ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}


void kv_store_bf16(std::uint16_t* k_cache, std::uint16_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows,
                    const int* pos_dev) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    kv_store_kernel<<<blocks, 256, 0, stream>>>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                                head_dim, max_context, cache_rows, ts.slot,
                                                ts.block_end, pos_dev);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attention_gqa_sink_f32(const float* q, const std::uint16_t* k_cache,
                            const std::uint16_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            const float* sinks, float* out, hipStream_t stream,
                            float score_scale, int window, int cache_rows) {
    (void)max_context;
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    const std::uint64_t qbytes = std::uint64_t(tokens) * q_heads * head_dim * 4ull;
    const std::uint64_t kvbytes =
        std::uint64_t(tokens) * kv_heads * head_dim * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_sink_kernel", grid, 1, 1, 32, 1, 1, 0,
        qbytes + kvbytes * std::uint64_t(std::max(1, window)),
        qbytes);
    attention_gqa_sink_kernel<<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, tokens, pos0, q_heads, kv_heads, head_dim, sinks, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attention_gqa_f32(const float* q, const std::uint16_t* k_cache,
                       const std::uint16_t* v_cache, int tokens, int pos0, int max_context,
                       int q_heads, int kv_heads, int head_dim, float* out,
                       hipStream_t stream, float score_scale, int window, int cache_rows,
                       float* split_state, int split_chunks, const int* pos_dev,
                       bool non_causal) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    // Adaptive Phase 0 / deep-review Phase 5: dispatch observability for attention.
    // ROCMINFER_RDNA2_DISPATCH_LOG=1.
    const auto& denv = ops_dispatch_env();
    if (denv.dispatch_log)
        std::fprintf(stderr,
                     "[dispatch] attn tokens=%d pos0=%d q_heads=%d kv_heads=%d hd=%d non_causal=%d split=%d\n",
                     tokens, pos0, q_heads, kv_heads, head_dim, int(non_causal),
                     split_state ? split_chunks : 0);
    if (pos_dev == nullptr && split_state != nullptr && split_chunks > 1 && tokens <= 8) {
        const int span_rows = window > 0 ? std::min(pos0 + tokens, window) : (pos0 + tokens);
        const int chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
        if (chunks > 1) {
            switch (head_dim) {
            case 128:
                launch_attention_gqa_bf16_split<128>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, chunks, split_state, stream, non_causal);
                return;
            case 256:
                launch_attention_gqa_bf16_split<256>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, chunks, split_state, stream, non_causal);
                return;
            case 512:
                launch_attention_gqa_bf16_split<512>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, chunks, split_state, stream, non_causal);
                return;
            default:
                break;
            }
        }
    }
    // The grouped kernel is a decode-oriented fallback.  It used to run before the
    // prefill kernel for q_per_kv == 8, which is exactly qwen3moe's 32Q/4KV geometry.
    // That made a long prefill reread the KV cache once per query head and bypassed the
    // tiled prefill kernel below.  Keep grouped for the higher-reuse decode shapes, but
    // let q_per_kv <= 8 reach the prefill dispatch (which tiles K/V in LDS).
    if (pos_dev == nullptr && tokens < 8 && head_dim <= 256 && (head_dim & 3) == 0 && kv_heads > 0 &&
        q_heads % kv_heads == 0) {
        const int q_per_kv = q_heads / kv_heads;
        if (q_per_kv >= 8 && q_per_kv <= 32) {
            const unsigned grid = static_cast<unsigned>(tokens * kv_heads);
            const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
            const int gsmem = 16 * 2 * head_dim * int(sizeof(float));
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "attention_gqa_grouped_kernel", grid, 1, 1, threads, 1, 1,
                static_cast<unsigned>(gsmem),
                std::uint64_t(tokens) * q_heads * head_dim * 4ull +
                    std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim *
                        4ull,
                std::uint64_t(tokens) * q_heads * head_dim * 4ull);
            attention_gqa_grouped_kernel<<<grid, threads, gsmem, stream>>>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim,
                out, score_scale, window, cache_rows, ts.slot, ts.block_end, non_causal);
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if (tokens >= 8 && (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512) &&
        kv_heads > 0 && q_heads % kv_heads == 0 &&
        !denv.no_tile_attn &&
        !denv.no_flash_attn) {
        const int q_per_kv = q_heads / kv_heads;
        // The kernel has 8 warps x NQ query vectors (NQ = 4 for D <= 256, 2 for D = 512),
        // so it can serve any q_per_kv that leaves bq = (8 * NQ) / q_per_kv >= 1.
        const int max_q_per_kv = (head_dim <= 256) ? 32 : 16;
        if (q_per_kv >= 1 && q_per_kv <= max_q_per_kv) {
            const int fsmem = 2 * (4096 / head_dim) * head_dim * 2;
            const std::uint64_t qbytes =
                std::uint64_t(tokens) * q_heads * head_dim * 4ull;
            const std::uint64_t kvbytes =
                std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull;
            auto launch = [&](auto tag) {
                constexpr int D = decltype(tag)::value;
                constexpr int NQ = D <= 256 ? 4 : 2;
                const int bq = (8 * NQ) / q_per_kv;
                const unsigned gx = static_cast<unsigned>((tokens + bq - 1) / bq);
                const unsigned gy = static_cast<unsigned>(kv_heads);
                auto ts = ::rocminfer::detail::trace_begin_kernel(
                    "attention_gqa_prefill_kernel", gx, gy, 1, 256, 1, 1,
                    static_cast<unsigned>(fsmem), qbytes + kvbytes, qbytes);
                attention_gqa_prefill_kernel<D, NQ><<<dim3(gx, gy, 1), 256, fsmem, stream>>>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, ts.slot, ts.block_end, non_causal);
                ::rocminfer::detail::trace_end_kernel();
                ROCMINFER_HIP_CHECK(hipGetLastError());
            };
            if (head_dim == 64) launch(std::integral_constant<int, 64>{});
            else if (head_dim == 128) launch(std::integral_constant<int, 128>{});
            else if (head_dim == 256) launch(std::integral_constant<int, 256>{});
            else launch(std::integral_constant<int, 512>{});
            return;
        }
    }
    if (tokens >= 8 && head_dim <= 512 && (head_dim & 3) == 0 && kv_heads > 0 &&
        q_heads % kv_heads == 0 && !denv.no_tile_attn) {
        const int q_per_kv = q_heads / kv_heads;
        const char tm = denv.tile_attn_mode;
        const bool mode_ok = tm == 0 ||
                             (tm == 's' && head_dim <= 256) ||
                             (tm == 'f' && head_dim > 256);
        if (q_per_kv >= 1 && q_per_kv <= 8 && mode_ok) {
            const int bq = 1;
            const int warps = bq * q_per_kv;
            const int threads = 256;
            const unsigned grid =
                static_cast<unsigned>(kv_heads * ((tokens + bq - 1) / bq));
            const int kb = 8;
            const int tile_smem = 2 * kb * head_dim * int(sizeof(float));
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "attention_gqa_tile_kernel", grid, 1, 1, static_cast<unsigned>(threads), 1, 1,
                static_cast<unsigned>(tile_smem),
                std::uint64_t(tokens) * q_heads * head_dim * 4ull +
                    std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim *
                        4ull,
                std::uint64_t(tokens) * q_heads * head_dim * 4ull);
            attention_gqa_tile_kernel<<<grid, static_cast<unsigned>(threads),
                                        static_cast<std::size_t>(tile_smem), stream>>>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim,
                out, score_scale, window, cache_rows, ts.slot, ts.block_end, non_causal);
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    // ── WIRED: ROCMINFER_RDNA2_ATTN_DOT2=1 ──────────────────────────────
    // V_DOT2_F32_F16 (__builtin_amdgcn_fdot2) attention path. 2× QK throughput
    // vs FP32 FMA. Routes to attention_gqa_bf16_dot2_kernel before the default.
    if (pos_dev == nullptr && denv.attn_dot2 &&
        (head_dim == 128 || head_dim == 256 || head_dim == 512) &&
        tokens <= 8) {
        if (head_dim == 128)
            launch_attention_gqa_bf16_dot2<128>(q, k_cache, v_cache, tokens, pos0,
                max_context, q_heads, kv_heads, out, score_scale, window,
                cache_rows, stream, non_causal);
        else if (head_dim == 256)
            launch_attention_gqa_bf16_dot2<256>(q, k_cache, v_cache, tokens, pos0,
                max_context, q_heads, kv_heads, out, score_scale, window,
                cache_rows, stream, non_causal);
        else
            launch_attention_gqa_bf16_dot2<512>(q, k_cache, v_cache, tokens, pos0,
                max_context, q_heads, kv_heads, out, score_scale, window,
                cache_rows, stream, non_causal);
        return;
    }
    // ── WIRED: ROCMINFER_RDNA2_ATTN_DOUBLEBUF=1 ────────────────────────
    // Async double-buffered attention: compute chunk N while loading chunk N+1.
    // Hides global memory latency for long contexts.
    if (pos_dev == nullptr && denv.attn_doublebuf &&
        head_dim == 128 && tokens <= 8 && pos0 > 1024) {
        launch_attention_gqa_async_doublebuf(q, k_cache, v_cache, tokens, pos0,
            max_context, q_heads, kv_heads, out, score_scale, window,
            cache_rows, 64, stream);
        return;
    }
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kernel", grid, 1, 1, 128, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    if (head_dim == 256) {
        attention_gqa_kernel_fixed<256><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, pos_dev, non_causal);
    } else if (head_dim == 512) {
        attention_gqa_kernel_fixed<512><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, pos_dev, non_causal);
    } else if (head_dim == 128) {
        attention_gqa_kernel_fixed<128><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, pos_dev, non_causal);
    } else {
        attention_gqa_kernel<<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, pos_dev, non_causal,
            denv.sparse_attn);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void kv_store_int8(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows) {
    if (tokens <= 0) return;
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    const std::uint64_t data_bytes =
        (std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
             std::uint64_t(kv_heads) * std::uint64_t(head_dim) + 3ull) &
        ~3ull;
    const std::uint64_t bytes = data_bytes +
                                std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
                                    std::uint64_t(kv_heads) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_int8_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * head_dim * 8ull, bytes);
    kv_store_int8_kernel<<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, head_dim, max_context, cache_rows,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attention_gqa_int8_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            float* out, hipStream_t stream, float score_scale, int window,
                            int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int q_per_kv = (kv_heads > 0) ? (q_heads / kv_heads) : 0;
    if (tokens >= 8 && kv_heads > 0 && q_heads % kv_heads == 0 && q_per_kv >= 4 &&
        q_per_kv <= 32) {
        switch (head_dim) {
        case 32:
            launch_attention_gqa_int8_grouped<1>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 64:
            launch_attention_gqa_int8_grouped<2>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 128:
            launch_attention_gqa_int8_grouped<4>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 256:
            launch_attention_gqa_int8_grouped<8>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 512:
            launch_attention_gqa_int8_grouped<16>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        default:
            break;
        }
    }
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_int8_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                (head_dim + 8ull),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_int8_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attention_gqa_bf16_stream_chunk_f32(
    const float* q, const std::uint16_t* k_stage, const std::uint16_t* v_stage, int tokens,
    int q_pos0, int chunk_pos0, int chunk_rows, int q_heads, int kv_heads, int head_dim,
    float* state_m, float* state_l, float* state_acc, bool reset, hipStream_t stream,
    float score_scale) {
    if (tokens <= 0 || chunk_rows <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    auto launch = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const std::uint64_t read_bytes =
            std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(chunk_rows) * kv_heads * head_dim * 4ull;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "attention_gqa_bf16_stream_chunk_kernel", grid, 1, 1, 128, 1, 1, 0, read_bytes,
            std::uint64_t(tokens) * q_heads * head_dim * 4ull);
        attention_gqa_bf16_stream_chunk_kernel<R><<<grid, 128, 0, stream>>>(
            q, k_stage, v_stage, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads, kv_heads,
            score_scale, state_m, state_l, state_acc, reset ? 1 : 0, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    };
    switch (head_dim) {
    case 32: launch(std::integral_constant<int, 1>{}); break;
    case 64: launch(std::integral_constant<int, 2>{}); break;
    case 128: launch(std::integral_constant<int, 4>{}); break;
    case 256: launch(std::integral_constant<int, 8>{}); break;
    case 512: launch(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument(
            "attention_gqa_bf16_stream_chunk_f32: unsupported head_dim");
    }
}


void attention_gqa_bf16_stream_finalize_f32(
    const float* state_m, const float* state_l, const float* state_acc, int tokens, int q_heads,
    int head_dim, float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    auto launch = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "attention_gqa_bf16_stream_finalize_kernel", grid, 1, 1, 32, 1, 1, 0,
            std::uint64_t(tokens) * q_heads * head_dim * 20ull,
            std::uint64_t(tokens) * q_heads * head_dim * 4ull);
        attention_gqa_bf16_stream_finalize_kernel<R><<<grid, 32, 0, stream>>>(
            state_m, state_l, state_acc, tokens, q_heads, out, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    };
    switch (head_dim) {
    case 32: launch(std::integral_constant<int, 1>{}); break;
    case 64: launch(std::integral_constant<int, 2>{}); break;
    case 128: launch(std::integral_constant<int, 4>{}); break;
    case 256: launch(std::integral_constant<int, 8>{}); break;
    case 512: launch(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument(
            "attention_gqa_bf16_stream_finalize_f32: unsupported head_dim");
    }
}


void kv_store_paged_bf16(const std::uint64_t* page_table, const float* k, const float* v,
                         int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                         int max_context, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_paged_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    kv_store_paged_kernel<<<blocks, 256, 0, stream>>>(
        page_table, k, v, tokens, pos0, kv_heads, head_dim, tpp, max_context, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attention_gqa_paged_f32(const float* q, const std::uint64_t* page_table, int tokens,
                             int pos0, int q_heads, int kv_heads, int head_dim, int tpp,
                             float* out, hipStream_t stream, float score_scale, int window) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_paged_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_paged_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, page_table, tokens, pos0, q_heads, kv_heads, head_dim, tpp, out, score_scale,
        window, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void kv_store_paged_page_bf16(const std::uint64_t* page_table, const float* k, const float* v,
                              int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                              int max_context, int cache_rows, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_paged_page_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    kv_store_paged_page_kernel<<<blocks, 256, 0, stream>>>(
        page_table, k, v, tokens, pos0, kv_heads, head_dim, tpp, max_context, cache_rows,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attention_gqa_paged_page_f32(const float* q, const std::uint64_t* page_table,
                                  int tokens, int pos0, int q_heads, int kv_heads,
                                  int head_dim, int tpp, float* out, hipStream_t stream,
                                  float score_scale, int window, int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_paged_page_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_paged_page_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, page_table, tokens, pos0, q_heads, kv_heads, head_dim, tpp, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void kv_store_paged_rows_bf16(const std::uint64_t* const* page_tables, const int* positions,
                              int rows, const float* k, const float* v, int kv_heads,
                              int head_dim, int tpp, int max_context, int cache_rows,
                              hipStream_t stream) {
    if (rows <= 0) return;
    const std::size_t row_elems =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim);
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int chunk = std::min(32, rows - r0);
        PageTableRows32 tp{};
        IntRows32 rp{};
        for (int i = 0; i < chunk; ++i) {
            tp.p[i] = page_tables[r0 + i];
            rp.p[i] = positions[r0 + i];
        }
        const std::int64_t total = std::int64_t(chunk) * kv_heads * head_dim;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "kv_store_paged_rows_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
        kv_store_paged_rows_kernel<<<blocks, 256, 0, stream>>>(
            tp, rp, k + std::size_t(r0) * row_elems, v + std::size_t(r0) * row_elems, chunk,
            kv_heads, head_dim, tpp, max_context, cache_rows, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}


void attention_gqa_paged_rows_f32(const float* q, const std::uint64_t* const* page_tables,
                                  int rows, const int* positions, int q_heads, int kv_heads,
                                  int head_dim, int tpp, float* out, hipStream_t stream,
                                  float score_scale, int window, int cache_rows) {
    if (rows <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::size_t row_elems =
        static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(head_dim);
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int chunk = std::min(32, rows - r0);
        PageTableRows32 tp{};
        IntRows32 rp{};
        std::uint64_t max_pos = 0;
        for (int i = 0; i < chunk; ++i) {
            tp.p[i] = page_tables[r0 + i];
            rp.p[i] = positions[r0 + i];
            if (rp.p[i] > 0) max_pos = std::max(max_pos, static_cast<std::uint64_t>(rp.p[i]));
        }
        const unsigned blocks = static_cast<unsigned>(chunk * q_heads);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "attention_gqa_paged_rows_kernel", blocks, 1, 1, 128, 1, 1,
            static_cast<unsigned>(smem),
            std::uint64_t(chunk) * q_heads * head_dim * 4ull +
                std::uint64_t(chunk) * (max_pos + 1) * kv_heads * head_dim * 4ull,
            std::uint64_t(chunk) * q_heads * head_dim * 4ull);
        attention_gqa_paged_rows_kernel<<<blocks, 128, smem, stream>>>(
            q + std::size_t(r0) * row_elems, tp, rp, chunk, q_heads, kv_heads, head_dim, tpp,
            out + std::size_t(r0) * row_elems, score_scale, window, cache_rows, ts.slot,
            ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}


void mla_absorb_q4k(const void* kv_b_dev, int tokens, int heads, int nope_dim, int kv_rank,
                    int rope_dim, const float* q_proj, int q_row_stride, int head_dim_q,
                    float* q_cat, hipStream_t stream) {
    if (tokens <= 0) return;
    const auto& denv = ops_dispatch_env();
    int nt = denv.mla_absorb_nt_set ? denv.mla_absorb_nt : 4;
    if (nt != 1 && nt != 4 && nt != 8) nt = 4;
    if (nt == 8 && tokens < 8) nt = tokens >= 4 ? 4 : 1;
    if (nt == 4 && tokens < 4) nt = 1;
    dim3 grid(static_cast<unsigned>((tokens + nt - 1) / nt), static_cast<unsigned>(heads), 1);
    const int smem = (8 * 512 + nt * 256) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "mla_absorb_q4k_kernel", grid.x, grid.y, 1, 256, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * heads * std::uint64_t(nope_dim) * 288ull,
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank + rope_dim) * 4ull);
    if (nt == 8) {
        mla_absorb_q4k_kernel<8><<<grid, 256, smem, stream>>>(
            static_cast<const std::uint8_t*>(kv_b_dev), tokens, heads, nope_dim, kv_rank,
            rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, ts.slot, ts.block_end);
    } else if (nt == 4) {
        mla_absorb_q4k_kernel<4><<<grid, 256, smem, stream>>>(
            static_cast<const std::uint8_t*>(kv_b_dev), tokens, heads, nope_dim, kv_rank,
            rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, ts.slot, ts.block_end);
    } else {
        mla_absorb_q4k_kernel<1><<<grid, 256, smem, stream>>>(
            static_cast<const std::uint8_t*>(kv_b_dev), tokens, heads, nope_dim, kv_rank,
            rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, ts.slot, ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <std::uint32_t Type>
void launch_mla_absorb_block32(const std::uint8_t* wk_b, int tokens, int heads, int nope_dim,
                               int kv_rank, int rope_dim, const float* q_proj, int q_row_stride,
                               int head_dim_q, float* q_cat, hipStream_t stream) {
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads), 1);
    const int smem = nope_dim * int(sizeof(float));
    constexpr int kBB = BlockBytes<Type>::value;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "mla_absorb_block32", grid.x, grid.y, 1, 256, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank) * (nope_dim / 32) * kBB,
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank + rope_dim) * 4ull);
    mla_absorb_block32_kernel<Type><<<grid, 256, smem, stream>>>(
        wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q,
        q_cat, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void mla_absorb_wk_f32(std::uint32_t type, const void* wk_b_dev, int tokens, int heads,
                       int nope_dim, int kv_rank, int rope_dim, const float* q_proj,
                       int q_row_stride, int head_dim_q, float* q_cat, hipStream_t stream) {
    if (tokens <= 0) return;
    if ((nope_dim & 31) != 0)
        throw std::invalid_argument("mla_absorb_wk_f32: nope_dim must be a multiple of 32");
    const auto* wk_b = static_cast<const std::uint8_t*>(wk_b_dev);
    switch (type) {
    case kQ4_0: launch_mla_absorb_block32<kQ4_0>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_1: launch_mla_absorb_block32<kQ4_1>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ5_0: launch_mla_absorb_block32<kQ5_0>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ5_1: launch_mla_absorb_block32<kQ5_1>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ8_0: launch_mla_absorb_block32<kQ8_0>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_0_ROCMFP4: launch_mla_absorb_block32<kQ4_0_ROCMFP4>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_0_ROCMFP4_FAST: launch_mla_absorb_block32<kQ4_0_ROCMFP4_FAST>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ6_0_ROCMFPX: launch_mla_absorb_block32<kQ6_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ8_0_ROCMFPX: launch_mla_absorb_block32<kQ8_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ3_0_ROCMFPX: launch_mla_absorb_block32<kQ3_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ2_0_ROCMFPX: launch_mla_absorb_block32<kQ2_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_0_ROCMI4: launch_mla_absorb_block32<kQ4_0_ROCMI4>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kIQ4_NL: launch_mla_absorb_block32<kIQ4_NL>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kMXFP4: launch_mla_absorb_block32<kMXFP4>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    default:
        throw std::invalid_argument("mla_absorb_wk_f32: unsupported weight type " +
                                    std::to_string(type));
    }
}


void mla_attention_f32(const float* q_cat, const std::uint16_t* k_cache, int tokens, int pos0,
                       int max_context, int heads, int qk_dim, int v_dim, float score_scale,
                       float* out, hipStream_t stream, float* split_state, int split_chunks) {
    (void)max_context;
    if (tokens <= 0) return;
    // Head-shared MLA removes the per-head re-read of the same latent KV rows. It is enabled
    // for prefill by default; decode keeps the 4-warp position-split kernel for parallelism
    // unless ROCMINFER_RDNA2_MLA_SHARE=1 forces the shared variant.
    const auto& denv = ops_dispatch_env();
    const bool force_off = denv.mla_share_set && denv.mla_share_off;
    const bool force_decode_shared = denv.mla_share_set && denv.mla_share_decode;
    const bool use_shared =
        !force_off && !force_decode_shared && (denv.mla_share_set || tokens >= 8);
    if (use_shared && heads > 0 && qk_dim > 0 && v_dim > 0 && qk_dim <= 576 &&
        v_dim <= 512) {
        const int want_heads = denv.mla_heads_set ? denv.mla_heads : 8;
        const int hpb = want_heads <= 4 ? 4 : 8;
        const int groups = (heads + hpb - 1) / hpb;
        const int blocks = tokens * groups;
        const int smem = 2 * 576 * int(sizeof(float));
        const std::uint64_t wbytes =
            std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(qk_dim) * 4ull +
            std::uint64_t(groups) *
                (std::uint64_t(tokens) * std::uint64_t(pos0 + 1) +
                 std::uint64_t(tokens) * std::uint64_t(tokens - 1) / 2) *
                std::uint64_t(qk_dim) * 2ull;
        if (hpb == 4) {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "mla_attention_shared_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
                static_cast<unsigned>(smem), wbytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_shared_kernel<4><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
                q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim, score_scale,
                out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "mla_attention_shared_kernel", static_cast<unsigned>(blocks), 1, 1, 256, 1, 1,
                static_cast<unsigned>(smem), wbytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_shared_kernel<8><<<static_cast<unsigned>(blocks), 256, smem, stream>>>(
                q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim, score_scale,
                out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return;
    }
    const bool decode_shared_allowed =
        !force_off && (denv.mla_decode_share_set ? denv.mla_decode_share_on : true);
    if (!use_shared &&
        (force_decode_shared || (tokens < 8 && decode_shared_allowed)) && heads > 0 &&
        qk_dim > 0 && v_dim > 0 && qk_dim <= 576 && v_dim <= 512) {
        const int want_dh = denv.mla_decode_heads_set ? denv.mla_decode_heads : 4;
        const int hpb = want_dh <= 2 ? 2 : 4;
        const int groups = (heads + hpb - 1) / hpb;
        // Split-KV: decode has only tokens * groups blocks (4 for DeepSeek-V2-Lite), far
        // below the 40-CU grid. Split the 4-position iterations across `chunks` blocks and
        // merge deterministically. Keep at least two iterations per block so the extra
        // launches do not cost more than the parallelism they add.
        int chunks = 1;
        if (split_state != nullptr && split_chunks > 1) {
            const int env_want = denv.mla_decode_split_set ? denv.mla_decode_split : split_chunks;
            const int want = std::min(env_want, split_chunks);
            const int max_iters = ((pos0 + tokens - 1) + 4) / 4;
            if (want > 1 && max_iters >= 4)
                chunks = std::min(want, std::max(1, max_iters / 2));
        }
        const int blocks = tokens * groups * chunks;
        const int smem =
            (2 * 4 * 576 + 2 * hpb * 4 + hpb * 4 * 512) * int(sizeof(float));
        const std::uint64_t wbytes =
            std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(qk_dim) * 4ull +
            std::uint64_t(groups) *
                (std::uint64_t(tokens) * std::uint64_t(pos0 + 1) +
                 std::uint64_t(tokens) * std::uint64_t(tokens - 1) / 2) *
                std::uint64_t(qk_dim) * 2ull;
        const std::uint64_t state_bytes = chunks > 1
            ? std::uint64_t(tokens) * std::uint64_t(groups) *
                  std::uint64_t(chunks) * std::uint64_t(hpb) *
                  std::uint64_t(2 + v_dim) * 4ull
            : 0ull;
        const char* kname = chunks > 1 ? "mla_attention_decode_split_kernel"
                                        : "mla_attention_decode_shared_kernel";
        if (hpb == 2) {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                kname, static_cast<unsigned>(blocks), 1, 1, 256, 1, 1,
                static_cast<unsigned>(smem), wbytes + state_bytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_decode_shared_kernel<2>
                <<<static_cast<unsigned>(blocks), 256, smem, stream>>>(
                    q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim,
                    score_scale, chunks, split_state, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                kname, static_cast<unsigned>(blocks), 1, 1, 512, 1, 1,
                static_cast<unsigned>(smem), wbytes + state_bytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_decode_shared_kernel<4>
                <<<static_cast<unsigned>(blocks), 512, smem, stream>>>(
                    q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim,
                    score_scale, chunks, split_state, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        if (chunks > 1) {
            const unsigned mblocks = static_cast<unsigned>(tokens * heads);
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "mla_attention_decode_merge_kernel", mblocks, 1, 1, 32, 1, 1, 0, state_bytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_decode_merge_kernel<<<mblocks, 32, 0, stream>>>(
                split_state, tokens, groups, chunks, heads, hpb, v_dim, out, ts.slot,
                ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return;
    }
    const int blocks = tokens * heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "mla_attention_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * (heads * qk_dim + std::uint64_t(pos0 + 1 + tokens / 2) * qk_dim) * 4ull,
        std::uint64_t(tokens) * heads * v_dim * 4ull);
    mla_attention_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim, score_scale, out, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// ════════════════════════════════════════════════════════════════════════
// HIP KERNEL OPPORTUNITY #5: async_double_buffer_attention
// ════════════════════════════════════════════════════════════════════════
// Double-buffered attention: while computing attention for KV chunk N,
// prefetch K/V for chunk N+1 into a second LDS buffer.
// Hides global memory latency for long contexts where KV doesn't fit in L2.
//
// The "chunks of data in different extensions" idea: chunk N is being computed
// while chunk N+1 is being loaded — two pipeline stages running simultaneously
// within one workgroup.
//
// Uses shared memory double-buffering (RDNA2's async copy would use
// __builtin_amdgcn_ds_copy_* but standard shared memory loads with explicit
// prefetch also work as a portable fallback).
__launch_bounds__(128) __global__ void attention_gqa_async_doublebuf_kernel(
    const float* __restrict__ q,
    const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache,
    int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim,
    float* __restrict__ out, float score_scale,
    int window, int cache_rows,
    int chunk_size) {  // positions per double-buffer chunk
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    // Double buffer: buf[0] and buf[1], each holds chunk_size × head_dim BF16 K+V
    // Layout: [buf][K_or_V][chunk_pos][dim]
    __shared__ std::uint16_t kv_buf[2][2][64][128];  // [buf][K/V][pos][dim] — sized for chunk ≤ 64, dim ≤ 128
    float* part_out = reinterpret_cast<float*>(smem);
    float* part_m = part_out + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;

    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;

    float qreg[kMaxD / 32];
    const int dr = (head_dim + 31) / 32;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (d < head_dim) ? qvec[d] : 0.0f;
    }

    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = qpos;

    // Double-buffer loop: load chunk 0, then iterate load(N+1) + compute(N)
    int current_buf = 0;
    int chunk_start = s_begin;

    // Prefetch chunk 0
    {
        int chunk_end = min(chunk_start + chunk_size, attend_end + 1);
        int n_pos = chunk_end - chunk_start;
        for (int p = static_cast<int>(threadIdx.x); p < n_pos * head_dim; p += 128) {
            int pos_in_chunk = p / head_dim;
            int dim = p % head_dim;
            int s = chunk_start + pos_in_chunk;
            int row = (cache_rows > 0) ? (s % cache_rows) : s;
            kv_buf[current_buf][0][pos_in_chunk][dim] =
                k_cache[(std::uint64_t(row) * kv_heads + kvh) * head_dim + dim];
            kv_buf[current_buf][1][pos_in_chunk][dim] =
                v_cache[(std::uint64_t(row) * kv_heads + kvh) * head_dim + dim];
        }
        __syncthreads();
        chunk_start = chunk_end;
    }

    // Main loop: compute current buffer while prefetching next
    for (int cs = s_begin; cs <= attend_end; cs += chunk_size) {
        int chunk_end = min(cs + chunk_size, attend_end + 1);
        int n_pos = chunk_end - cs;

        // Prefetch next chunk into the other buffer (if there is one)
        int next_buf = 1 - current_buf;
        int next_chunk_end = min(chunk_start + chunk_size, attend_end + 1);
        if (chunk_start < next_chunk_end) {
            int n_next = next_chunk_end - chunk_start;
            for (int p = static_cast<int>(threadIdx.x); p < n_next * head_dim; p += 128) {
                int pos_in_chunk = p / head_dim;
                int dim = p % head_dim;
                int s = chunk_start + pos_in_chunk;
                int row = (cache_rows > 0) ? (s % cache_rows) : s;
                kv_buf[next_buf][0][pos_in_chunk][dim] =
                    k_cache[(std::uint64_t(row) * kv_heads + kvh) * head_dim + dim];
                kv_buf[next_buf][1][pos_in_chunk][dim] =
                    v_cache[(std::uint64_t(row) * kv_heads + kvh) * head_dim + dim];
            }
        }

        // Compute attention for the current chunk
        for (int p = 0; p < n_pos; ++p) {
            int s = cs + p;
            if (s > attend_end) break;
            const std::uint16_t* krow = kv_buf[current_buf][0][p];
            const std::uint16_t* vrow = kv_buf[current_buf][1][p];

            float dot = 0.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) dot = fmaf(qreg[r], bf16_to_f32(krow[d]), dot);
            }
            dot = warp_sum_32(dot);
            const float scaled = dot * score_scale;

            if (scaled > m) {
                const float alpha = expf(m - scaled);
                l = l * alpha + 1.0f;
                for (int r = 0; r < dr; ++r) {
                    const int d = lane + 32 * r;
                    if (d < head_dim) acc[r] = acc[r] * alpha + bf16_to_f32(vrow[d]);
                }
                m = scaled;
            } else {
                const float w = expf(scaled - m);
                l += w;
                for (int r = 0; r < dr; ++r) {
                    const int d = lane + 32 * r;
                    if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vrow[d]), acc[r]);
                }
            }
        }

        __syncthreads();  // ensure prefetch complete before swapping
        current_buf = next_buf;
        chunk_start = next_chunk_end;
    }

    // Store partials and merge (same as attention_gqa_kernel)
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) part_out[warp * kMaxD + d] = acc[r];
    }
    __syncthreads();

    if (warp == 0) {
        float mm = -INFINITY;
        for (int w = 0; w < kMaxWarps; ++w)
            if (part_l[w] > 0.0f) mm = fmaxf(mm, part_m[w]);
        float ll = 0.0f;
        float wscale[kMaxWarps];
        for (int w = 0; w < kMaxWarps; ++w) {
            wscale[w] = (part_l[w] > 0.0f) ? expf(part_m[w] - mm) : 0.0f;
            ll += part_l[w] * wscale[w];
        }
        float inv_l = (ll > 0.0f) ? (1.0f / ll) : 0.0f;
        const int d = lane;
        for (int r = 0; r < dr; ++r) {
            const int dd = d + 32 * r;
            if (dd < head_dim) {
                float val = 0.0f;
                for (int w = 0; w < kMaxWarps; ++w)
                    val += wscale[w] * part_out[w * kMaxD + dd];
                out[(std::uint64_t(t) * q_heads + qh) * head_dim + dd] = val * inv_l;
            }
        }
    }
}


void launch_attention_gqa_async_doublebuf(const float* q, const std::uint16_t* k_cache,
                                           const std::uint16_t* v_cache, int tokens, int pos0,
                                           int max_context, int q_heads, int kv_heads,
                                           float* out, float score_scale, int window,
                                           int cache_rows, int chunk_size,
                                           hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const std::size_t smem_bytes = std::size_t(4) * 512 * sizeof(float) +
                                   std::size_t(4) * sizeof(float) * 2;
    attention_gqa_async_doublebuf_kernel<<<static_cast<unsigned>(blocks), 128, smem_bytes, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context,
        q_heads, kv_heads, 128, out, score_scale, window, cache_rows, chunk_size);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


} // namespace rocminfer::ops::ggml
