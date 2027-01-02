// Dense matmul, dequant, norm, elementwise ops, and dispatch env state.
#include "ops/ggml_ops_internal.cuh"
#include <unordered_map>

namespace rocminfer::ops::ggml {

int g_device_compute_units = 40;

OpsDispatchEnv load_ops_dispatch_env() {
    OpsDispatchEnv e;
    if (const char* v = std::getenv("ROCMINFER_RDNA2_F16_TOKS")) e.f16_toks = std::atoi(v);
    if (const char* v = std::getenv("ROCMINFER_RDNA2_F16_TPT")) e.f16_tpt = std::atoi(v);
    if (const char* v = std::getenv("ROCMINFER_RDNA2_F16_RG")) e.f16_rg = std::atoi(v);
    e.exagemm = std::getenv("ROCMINFER_RDNA2_EXAGEMM") != nullptr;
    e.cascade_lut = std::getenv("ROCMINFER_RDNA2_CASCADE_LUT") != nullptr;
    e.no_multirow_nt = std::getenv("ROCMINFER_RDNA2_NO_MULTIROW_NT") != nullptr;
    if (const char* v = std::getenv("ROCMINFER_RDNA2_PREFILL_TILE")) {
        if (std::strcmp(v, "decode") == 0) e.prefill_tile = PrefillTileMode::Decode;
        else if (std::strcmp(v, "tile4s") == 0) e.prefill_tile = PrefillTileMode::Tile4s;
        else if (std::strcmp(v, "64x128") == 0) e.prefill_tile = PrefillTileMode::Tile64x128;
        else if (std::strcmp(v, "mxfp4") == 0) e.prefill_tile = PrefillTileMode::Mxfp4;
        else if (std::strcmp(v, "tile2") == 0) e.prefill_tile = PrefillTileMode::Tile2;
        else if (std::strcmp(v, "8_128") == 0) e.prefill_tile = PrefillTileMode::Tile8_128;
        else if (std::strcmp(v, "32x128") == 0) e.prefill_tile = PrefillTileMode::Tile32x128;
        else e.prefill_tile = PrefillTileMode::Other;
    }
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MXFP4_PREFILL")) {
        if (std::strcmp(v, "0") == 0) e.mxfp4_prefill = 0;
        else if (std::strcmp(v, "1") == 0) e.mxfp4_prefill = 1;
    }
    e.no_f16_dot2 = std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") != nullptr;
    e.muse_gemm_128x64 = std::getenv("ROCMINFER_RDNA2_MUSE_GEMM_128X64") != nullptr;
    e.no_tile2_prefill = std::getenv("ROCMINFER_RDNA2_NO_TILE2_PREFILL") != nullptr;
    e.sparse_attn = std::getenv("ROCMINFER_RDNA2_SPARSE_ATTN") != nullptr;
    e.dispatch_log = std::getenv("ROCMINFER_RDNA2_DISPATCH_LOG") != nullptr;
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MOE_NT")) {
        e.moe_nt_set = true;
        e.moe_nt = std::atoi(v);
    }
    e.moe_split_gate_up = std::getenv("ROCMINFER_RDNA2_MOE_SPLIT_GATE_UP") != nullptr;
    if (const char* v = std::getenv("ROCMINFER_RDNA2_Q8_MMQ"))
        e.q8_mmq = std::strcmp(v, "1") == 0;
    if (const char* v = std::getenv("ROCMINFER_RDNA2_Q8_TILED"))
        e.q8_tiled_off = std::strcmp(v, "0") == 0;
    e.no_tile64 = std::getenv("ROCMINFER_RDNA2_NO_TILE64") != nullptr;
    e.no_sidecar = std::getenv("ROCMINFER_RDNA2_NO_SIDECAR") != nullptr;
    e.tile32 = std::getenv("ROCMINFER_RDNA2_TILE32") != nullptr;
    e.no_tiled_moe = std::getenv("ROCMINFER_RDNA2_NO_TILED_MOE") != nullptr;
    e.no_tile_attn = std::getenv("ROCMINFER_RDNA2_NO_TILE_ATTN") != nullptr;
    e.no_flash_attn = std::getenv("ROCMINFER_RDNA2_NO_FLASH_ATTN") != nullptr;
    if (const char* v = std::getenv("ROCMINFER_RDNA2_TILE_ATTN_MODE"))
        e.tile_attn_mode = v[0];
    e.attn_dot2 = std::getenv("ROCMINFER_RDNA2_ATTN_DOT2") != nullptr;
    e.attn_doublebuf = std::getenv("ROCMINFER_RDNA2_ATTN_DOUBLEBUF") != nullptr;
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MLA_ABSORB_NT")) {
        e.mla_absorb_nt_set = true;
        e.mla_absorb_nt = std::atoi(v);
    }
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MLA_SHARE")) {
        e.mla_share_set = true;
        e.mla_share_off = std::strcmp(v, "0") == 0;
        e.mla_share_decode = std::strcmp(v, "decode") == 0;
    }
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MLA_HEADS")) {
        e.mla_heads_set = true;
        e.mla_heads = std::atoi(v);
    }
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MLA_DECODE_SHARE")) {
        e.mla_decode_share_set = true;
        e.mla_decode_share_on = std::strcmp(v, "0") != 0;
    }
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MLA_DECODE_HEADS")) {
        e.mla_decode_heads_set = true;
        e.mla_decode_heads = std::atoi(v);
    }
    if (const char* v = std::getenv("ROCMINFER_RDNA2_MLA_DECODE_SPLIT")) {
        e.mla_decode_split_set = true;
        e.mla_decode_split = std::atoi(v);
    }
    return e;
}


OpsDispatchEnv& mutable_ops_dispatch_env() {
    static OpsDispatchEnv env = load_ops_dispatch_env();
    return env;
}


const OpsDispatchEnv& ops_dispatch_env() {
    return mutable_ops_dispatch_env();
}



// ---------------------------------------------------------------------------
// PTQ1_0 sidecar decode: convert each 28-byte PTQ1_0 block into 32 bytes of
// packed 2-bit trit indices (4 trits per byte). Used by the tiled prefill path
// to eliminate per-value trit extraction from the hot loop.
// ---------------------------------------------------------------------------
__global__ void ptq1_sidecar_decode_kernel(const std::uint8_t* __restrict__ src,
                                           std::uint8_t* __restrict__ dst,
                                           int num_blocks) {
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= num_blocks) return;
    const std::uint8_t* blk = src + bid * 28;
    std::uint8_t* out = dst + bid * 32;
    const float d = 0.0f; // scale not needed for index
    static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
    for (int byte_idx = 0; byte_idx < 32; ++byte_idx) {
        std::uint8_t packed = 0;
        for (int t = 0; t < 4; ++t) {
            const int jj = byte_idx * 4 + t;
            unsigned q = 0;
            int ti = 0;
            if (jj < 80) {
                ti = jj >> 4;
                q = blk[jj - (ti << 4)];
            } else if (jj < 120) {
                const int jj2 = jj - 80;
                ti = jj2 >> 3;
                q = blk[16 + jj2 - (ti << 3)];
            } else {
                const int jj2 = jj - 120;
                ti = jj2 >> 1;
                q = blk[24 + (jj2 - (ti << 1))];
            }
            const unsigned rem = (q * unsigned(kPow3[ti])) & 0xFFu;
            const int digit = int((rem * 3u) >> 8); // 0,1,2
            packed |= static_cast<std::uint8_t>(digit) << (t * 2);
        }
        out[byte_idx] = packed;
    }
}

void launch_ptq1_sidecar_decode(const std::uint8_t* src, std::uint8_t* dst, int num_blocks,
                               hipStream_t stream) {
    if (num_blocks <= 0) return;
    const int threads = 256;
    const int blocks = (num_blocks + threads - 1) / threads;
    ptq1_sidecar_decode_kernel<<<blocks, threads, 0, stream>>>(src, dst, num_blocks);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

namespace {
// PTQ1_0 pre-decoded trit sidecar cache. Keyed by (weight pointer, rows, k). A
// caller that reuses the same device address for new weight content (the oracle,
// or a weight-cache slot) must call reset_ptq1_sidecar_cache() or the cached
// sidecar will describe the previous matrix. Tests and the runtime call
// reset_ptq1_sidecar_cache() after loading weights.
struct Ptq1SidecarKey {
    const void* w;
    int rows;
    int k;
    bool operator==(const Ptq1SidecarKey& o) const {
        return w == o.w && rows == o.rows && k == o.k;
    }
};
struct Ptq1SidecarEntry {
    std::uint8_t* ptr = nullptr;
    std::size_t bytes = 0;
};
struct Ptq1SidecarKeyHash {
    std::size_t operator()(const Ptq1SidecarKey& key) const {
        std::size_t h = std::hash<const void*>{}(key.w);
        h ^= std::size_t(key.rows) * 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h ^= std::size_t(key.k) * 0xBF58476D1CE4E5B9ull + (h << 6) + (h >> 2);
        return h;
    }
};
std::unordered_map<Ptq1SidecarKey, Ptq1SidecarEntry, Ptq1SidecarKeyHash>& ptq1_sidecar_cache() {
    static std::unordered_map<Ptq1SidecarKey, Ptq1SidecarEntry, Ptq1SidecarKeyHash> cache;
    return cache;
}
}  // namespace

std::uint64_t g_ptq1_sidecar_budget = ~std::uint64_t(0);
std::uint64_t g_ptq1_sidecar_used = 0;
bool g_ptq1_sidecar_checked = false;

void set_ptq1_sidecar_budget(std::uint64_t bytes) {
    g_ptq1_sidecar_budget = bytes;
    g_ptq1_sidecar_used = 0;
    g_ptq1_sidecar_checked = false;
}

void reset_ptq1_sidecar_cache() {
    for (auto& kv : ptq1_sidecar_cache()) {
        if (kv.second.ptr) (void)hipFree(kv.second.ptr);
    }
    ptq1_sidecar_cache().clear();
    g_ptq1_sidecar_used = 0;
    g_ptq1_sidecar_checked = false;
}

void invalidate_ptq1_sidecar(const void* wb) {
    auto& cache = ptq1_sidecar_cache();
    for (auto it = cache.begin(); it != cache.end();) {
        if (it->first.w == wb) {
            if (it->second.ptr) {
                (void)hipFree(it->second.ptr);
                g_ptq1_sidecar_used = g_ptq1_sidecar_used >= it->second.bytes
                                           ? g_ptq1_sidecar_used - it->second.bytes
                                           : 0;
            }
            it = cache.erase(it);
        } else {
            ++it;
        }
    }
}

std::uint8_t* get_or_build_ptq1_sidecar(const void* wb, int rows, int k, hipStream_t stream) {
    auto& cache = ptq1_sidecar_cache();
    const Ptq1SidecarKey key{wb, rows, k};
    auto it = cache.find(key);
    if (it != cache.end()) return it->second.ptr;
    const std::size_t need = std::size_t(rows) * std::size_t(k) / 128u * 32u;
    // Only build the sidecar when VRAM has room for it plus a safety reserve.
    // The sidecar is 32/28 of the PTQ1_0 weight bytes, so a 5.9 GB model needs
    // 6.7 GB of sidecar and cannot hold it alongside its pinned weights on a
    // 12 GB card. When a model-level budget was set by the loader
    // (set_ptq1_sidecar_budget), decide once for the whole model: allocate the
    // entire sidecar or none, never a partial sidecar that eats the free VRAM.
    std::size_t free_b = 0, total_b = 0;
    const bool have_info = hipMemGetInfo(&free_b, &total_b) == hipSuccess;
    constexpr std::size_t kReserve = 512ull << 20;
    if (!g_ptq1_sidecar_checked) {
        g_ptq1_sidecar_checked = true;
        if (have_info && g_ptq1_sidecar_budget != ~std::uint64_t(0) &&
            g_ptq1_sidecar_budget + kReserve > free_b) {
            g_ptq1_sidecar_budget = 0;
        }
        if (ops_dispatch_env().dispatch_log) {
            std::fprintf(stderr,
                         "[sidecar] model budget=%llu free=%llu need=%llu -> %s\n",
                         (unsigned long long)g_ptq1_sidecar_budget,
                         (unsigned long long)free_b, (unsigned long long)need,
                         g_ptq1_sidecar_budget == 0 ? "disabled" : "enabled");
        }
    }
    if (g_ptq1_sidecar_used + need > g_ptq1_sidecar_budget) return nullptr;
    if (have_info && need + kReserve > free_b) return nullptr;
    std::uint8_t* buf = nullptr;
    if (hipMalloc(&buf, need) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    const int num_blocks = int(std::size_t(rows) * std::size_t(k) / 128u);
    launch_ptq1_sidecar_decode(static_cast<const std::uint8_t*>(wb), buf, num_blocks, stream);
    cache[key] = Ptq1SidecarEntry{buf, need};
    g_ptq1_sidecar_used += need;
    return buf;
}

// ---------------------------------------------------------------------------
// Quantized/dense matmul, split into two native RDNA2 schedules:
//   * decode matmul (<= 8 tokens): one warp (or four warps split-K for short row counts) per
//     output row; block-32 formats decode one value per lane with coalesced loads, block-256
//     formats decode one superblock per warp.
//   * prefill tile matmul (> 8 tokens): each block stages a 256x32 activation tile in LDS and
//     each warp computes one output row for up to 32 tokens. Every weight value is decoded once
//     and broadcast across token lanes, so a weight row is read once for the whole token tile.
// ---------------------------------------------------------------------------
template <std::uint32_t Type, int NT, int SK>
__launch_bounds__(SK == 1 ? 256 : 128) __global__ void matmul_decode_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int token0, int out_stride, float* __restrict__ out,
    const int* __restrict__ x_row_ids, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr bool kStageX = SK == 1 && IsBlock32<Type>::value;
    __shared__ int s_src[NT];
    __shared__ float s_part[SK > 1 ? SK : 1][NT];
    // Mirror the IQ lookup tables used by this Type into shared memory: divergent
    // __constant__ reads serialize on AMD GPUs.
    constexpr int kTabWords = iq_table_words<Type>();
    __shared__ std::uint32_t s_iq_grid[kTabWords > 0 ? kTabWords : 1];
    __shared__ std::uint8_t s_iq_signs[128];
    __shared__ std::int8_t s_iq4nl[16];
    // With one warp per row (SK=1), eight warps in a block share the same activation rows.
    // Staging a 256-value activation strip in LDS once per block removes the 8x duplicate
    // global/L1 reads of x: 2 x 256 swizzled floats for block-32 formats.
    __shared__ float s_x[kStageX ? 2 * NT * 256 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    IqTables iq_tab = iq_tables_global();
    if constexpr (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, int(blockDim.x));
    }
    __syncthreads();
    int row = 0;
    int split_id = 0;
    bool row_active = true;
    if constexpr (SK == 1) {
        row = int(blockIdx.x) * 8 + warp;
        row_active = row < rows;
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
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if constexpr (IsRocmBlock32<Type>::value) {
        if (row_active) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 5;
            const std::uint8_t* wrow =
                w + std::uint64_t(row) * std::uint64_t(blocks) * kBlockBytes;
            for (int b = split_id; b < blocks; b += SK) {
                const float wv = decode32_lane<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane);
                const int kk = b * 32 + lane;
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        }
    } else if constexpr (IsBlock32<Type>::value) {
        // Process eight 32-value blocks together: four lanes cover each block (one warp spans
        // 272 contiguous weight bytes), and each lane handles eight weights. This keeps every
        // weight load in one contiguous sector range and loads activations as aligned float4s.
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        const int ngroups = (blocks + 7) >> 3;
        if constexpr (SK == 1) {
            const std::uint8_t* wrow =
                row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
            // Swizzle the staged activation strip so each lane's two float4 reads are
            // bank-conflict-free across the warp: first half at [lane*4], second at
            // [128 + lane*4]. `tid` maps k_local = g*256 + tid -> (part, lane, j).
            const int bl_t = tid >> 5;
            const int pos_t = tid & 31;
            int swz = 0;
            if constexpr (Type == kQ8_0) {
                const int sub_t = pos_t >> 3;
                const int j_t = pos_t & 7;
                const int lm = bl_t * 4 + sub_t;
                swz = ((j_t >= 4) ? 128 : 0) + lm * 4 + (j_t & 3);
            } else {
                const int part = pos_t >= 16 ? 1 : 0;
                const int within = part ? (pos_t - 16) : pos_t;
                const int sub_t = within >> 2;
                const int j_t = within & 3;
                const int lm = bl_t * 4 + sub_t;
                swz = part * 128 + lm * 4 + j_t;
            }
            for (int g = 0; g < ngroups; ++g) {
                const int kbase_g = g * 256;
                // The single-token, non-Q8_0 path consumes the swizzled activation tile from
                // s_x, so stage it for NT == 1 as well. Previously only NT > 1 staged it,
                // leaving s_x uninitialized for Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/MXFP4 when
                // tokens == 1 and rows >= 1024 (matmul_decode_kernel SK=1). Q8_0 reads xp
                // directly when NT == 1, so it skips the staging.
                if constexpr (NT > 1 || Type != kQ8_0) {
                    const int chunk = min(256, k - kbase_g);
                    const int curbuf = (g & 1) * NT * 256;
                    __syncthreads();
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr)
                            s_x[curbuf + t * 256 + swz] = (tid < chunk) ? xp[t][kbase_g + tid] : 0.0f;
                    }
                    __syncthreads();
                }
                if (!row_active) continue;
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                const std::uint8_t* blk = wrow + std::uint64_t(b) * kBlockBytes;
                if constexpr (Type == kQ8_0) {
                    const float d = detail::half_at(blk);
                    const std::uint8_t* q = blk + 2 + sub * 8;
                    const std::uint32_t qlo = detail::load_bytes<std::uint32_t>(q);
                    const std::uint32_t qhi = detail::load_bytes<std::uint32_t>(q + 4);
                    float w[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w[j] = d * float(int(std::int8_t((qlo >> (8 * j)) & 0xFFu)));
                        w[j + 4] = d * float(int(std::int8_t((qhi >> (8 * j)) & 0xFFu)));
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float* xs;
                        if constexpr (NT > 1) {
                            xs = s_x + ((g & 1) * NT * 256) + t * 256 + lane * 4;
                        } else {
                            xs = xp[t] + b * 32 + sub * 8;
                        }
                        const float4 xa = *reinterpret_cast<const float4*>(xs);
                        const float4 xb = *reinterpret_cast<const float4*>(xs + (NT > 1 ? 128 : 4));
                        const float t0 = fmaf(w[0], xa.x, w[1] * xa.y);
                        const float t1 = fmaf(w[2], xa.z, w[3] * xa.w);
                        const float t2 = fmaf(w[4], xb.x, w[5] * xb.y);
                        const float t3 = fmaf(w[6], xb.z, w[7] * xb.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                } else {
                    const float d = (Type == kMXFP4) ? mxfp4_e8m0(blk[0])
                                                     : detail::half_at(blk);
                    constexpr int kQOff = (Type == kQ5_0)   ? 6
                                          : (Type == kQ5_1) ? 8
                                          : (Type == kQ4_1) ? 4
                                          : (Type == kMXFP4) ? 1
                                                             : 2;
                    const std::uint8_t* qp = blk + kQOff + sub * 4;
                    const std::uint32_t qw = detail::load_bytes<std::uint32_t>(qp);
                    float wlo[4], whi[4];
                    if constexpr (Type == kQ4_0) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * (float(q & 15) - 8.0f);
                            whi[j] = d * (float(q >> 4) - 8.0f);
                        }
                    } else if constexpr (Type == kQ4_1) {
                        const float m = detail::half_at(blk + 2);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = float(q & 15) * d + m;
                            whi[j] = float(q >> 4) * d + m;
                        }
                    } else if constexpr (Type == kQ5_0) {
                        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
                        const int jbase = sub * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                            wlo[j] = d * (float(lo) - 16.0f);
                            whi[j] = d * (float(hi) - 16.0f);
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
                            wlo[j] = float(lo) * d + m;
                            whi[j] = float(hi) * d + m;
                        }
                    } else if constexpr (Type == kIQ4_NL) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * float(kValuesIq4nl[q & 15]);
                            whi[j] = d * float(kValuesIq4nl[q >> 4]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = nvfp4_e2m1(q & 15) * d;
                            whi[j] = nvfp4_e2m1(q >> 4) * d;
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float* xs =
                            s_x + ((g & 1) * NT * 256) + t * 256 + lane * 4;
                        const float4 xl = *reinterpret_cast<const float4*>(xs);
                        const float4 xh = *reinterpret_cast<const float4*>(xs + 128);
                        const float t0 = fmaf(wlo[0], xl.x, whi[0] * xh.x);
                        const float t1 = fmaf(wlo[1], xl.y, whi[1] * xh.y);
                        const float t2 = fmaf(wlo[2], xl.z, whi[2] * xh.z);
                        const float t3 = fmaf(wlo[3], xl.w, whi[3] * xh.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                }
            }
        } else {
            const std::uint8_t* wrow =
                w + std::uint64_t(row) * blocks * kBlockBytes;
            for (int g = split_id; g < ngroups; g += SK) {
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                const std::uint8_t* blk = wrow + std::uint64_t(b) * kBlockBytes;
                if constexpr (Type == kQ8_0) {
                    const float d = detail::half_at(blk);
                    const std::uint8_t* q = blk + 2 + sub * 8;
                    const std::uint32_t qlo = detail::load_bytes<std::uint32_t>(q);
                    const std::uint32_t qhi = detail::load_bytes<std::uint32_t>(q + 4);
                    float w[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w[j] = d * float(int(std::int8_t((qlo >> (8 * j)) & 0xFFu)));
                        w[j + 4] = d * float(int(std::int8_t((qhi >> (8 * j)) & 0xFFu)));
                    }
                    const int kbase = b * 32 + sub * 8;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                        const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                        const float t0 = fmaf(w[0], xa.x, w[1] * xa.y);
                        const float t1 = fmaf(w[2], xa.z, w[3] * xa.w);
                        const float t2 = fmaf(w[4], xb.x, w[5] * xb.y);
                        const float t3 = fmaf(w[6], xb.z, w[7] * xb.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                } else {
                    const float d = (Type == kMXFP4) ? mxfp4_e8m0(blk[0])
                                                     : detail::half_at(blk);
                    constexpr int kQOff = (Type == kQ5_0)   ? 6
                                          : (Type == kQ5_1) ? 8
                                          : (Type == kQ4_1) ? 4
                                          : (Type == kMXFP4) ? 1
                                                             : 2;
                    const std::uint8_t* qp = blk + kQOff + sub * 4;
                    const std::uint32_t qw = detail::load_bytes<std::uint32_t>(qp);
                    float wlo[4], whi[4];
                    if constexpr (Type == kQ4_0) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * (float(q & 15) - 8.0f);
                            whi[j] = d * (float(q >> 4) - 8.0f);
                        }
                    } else if constexpr (Type == kQ4_1) {
                        const float m = detail::half_at(blk + 2);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = float(q & 15) * d + m;
                            whi[j] = float(q >> 4) * d + m;
                        }
                    } else if constexpr (Type == kQ5_0) {
                        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
                        const int jbase = sub * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                            wlo[j] = d * (float(lo) - 16.0f);
                            whi[j] = d * (float(hi) - 16.0f);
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
                            wlo[j] = float(lo) * d + m;
                            whi[j] = float(hi) * d + m;
                        }
                    } else if constexpr (Type == kIQ4_NL) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * float(kValuesIq4nl[q & 15]);
                            whi[j] = d * float(kValuesIq4nl[q >> 4]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = nvfp4_e2m1(q & 15) * d;
                            whi[j] = nvfp4_e2m1(q >> 4) * d;
                        }
                    }
                    const int kbase = b * 32 + sub * 4;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                        const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                        const float t0 = fmaf(wlo[0], xl.x, whi[0] * xh.x);
                        const float t1 = fmaf(wlo[1], xl.y, whi[1] * xh.y);
                        const float t2 = fmaf(wlo[2], xl.z, whi[2] * xh.z);
                        const float t3 = fmaf(wlo[3], xl.w, whi[3] * xh.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        if constexpr (SK == 1) {
            const std::uint8_t* wrow =
                row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
            const auto dot_block = [&](const float (&v)[8], const float* xp, int b,
                                       int t) {
                if (xp == nullptr) return;
                float xv[8];
                load_x8<Type>(xp + b * 256, lane, xv);
                const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                acc[t] += (s0 + s1) + (s2 + s3);
            };
            if constexpr (NT == 1) {
                if (row_active && rows <= 8192 && k <= 4096) {
                    int b = 0;
                    for (; b + 1 < blocks; b += 2) {
                        const std::uint8_t* p0 = wrow + std::uint64_t(b) * kBlockBytes;
                        const std::uint8_t* p1 = p0 + kBlockBytes;
                        float v0[8], v1[8];
                        int i0[8], i1[8];
                        decode256<Type>(p0, lane, v0, i0, iq_tab);
                        decode256<Type>(p1, lane, v1, i1, iq_tab);
                        dot_block(v0, xp[0], b, 0);
                        dot_block(v1, xp[0], b + 1, 0);
                    }
                    if (b < blocks) {
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx,
                                         iq_tab);
                        dot_block(v, xp[0], b, 0);
                    }
                } else {
                    for (int b = 0; b < blocks; ++b) {
                        if (!row_active) continue;
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v,
                                         idx, iq_tab);
                        dot_block(v, xp[0], b, 0);
                    }
                }
            } else {
                // Two-block unroll for multi-token batches (speculative verification and
                // dense-chain steps): decode two weight superblocks before the activation
                // dots so the second block's loads overlap the first block's FMAs, while
                // keeping each token's per-block accumulation order bit-identical.
                // Large-K projections are intentionally kept on the one-block path: carrying
                // two decoded superblocks and two activation strips through every lane causes
                // a severe VGPR/occupancy cliff on gfx1031. The two-block form is only useful
                // for the small shapes where the original guard permitted it.
                if (row_active && rows <= 8192 && k <= 4096) {
                    int b = 0;
                    for (; b + 1 < blocks; b += 2) {
                        const std::uint8_t* p0 = wrow + std::uint64_t(b) * kBlockBytes;
                        const std::uint8_t* p1 = p0 + kBlockBytes;
                        float v0[8], v1[8];
                        int i0[8], i1[8];
                        decode256<Type>(p0, lane, v0, i0, iq_tab);
                        decode256<Type>(p1, lane, v1, i1, iq_tab);
                        const int kbase = b * 256;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            float xv0[8], xv1[8];
                            load_x8<Type>(xp[t] + kbase, lane, xv0);
                            load_x8<Type>(xp[t] + kbase + 256, lane, xv1);
                            const float s0 = fmaf(v0[0], xv0[0], v0[1] * xv0[1]);
                            const float s1 = fmaf(v0[2], xv0[2], v0[3] * xv0[3]);
                            const float s2 = fmaf(v0[4], xv0[4], v0[5] * xv0[5]);
                            const float s3 = fmaf(v0[6], xv0[6], v0[7] * xv0[7]);
                            acc[t] += (s0 + s1) + (s2 + s3);
                            const float u0 = fmaf(v1[0], xv1[0], v1[1] * xv1[1]);
                            const float u1 = fmaf(v1[2], xv1[2], v1[3] * xv1[3]);
                            const float u2 = fmaf(v1[4], xv1[4], v1[5] * xv1[5]);
                            const float u3 = fmaf(v1[6], xv1[6], v1[7] * xv1[7]);
                            acc[t] += (u0 + u1) + (u2 + u3);
                        }
                    }
                    if (b < blocks) {
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx,
                                         iq_tab);
                        const int kbase = b * 256;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] != nullptr) {
                                float xv[8];
                                load_x8<Type>(xp[t] + kbase, lane, xv);
                                const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                                const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                                const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                                const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                                acc[t] += (s0 + s1) + (s2 + s3);
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < blocks; ++b) {
                        if (!row_active) continue;
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx,
                                         iq_tab);
                        const int kbase = b * 256;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] != nullptr) {
                                float xv[8];
                                load_x8<Type>(xp[t] + kbase, lane, xv);
                                const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                                const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                                const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                                const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                                acc[t] += (s0 + s1) + (s2 + s3);
                            }
                        }
                    }
                }
            }
        } else {
            const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * kBlockBytes;
            for (int b = split_id; b < blocks; b += SK) {
                float v[8];
                int idx[8];
                decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx, iq_tab);
                const int kbase = b * 256;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] != nullptr) {
                        float xv[8];
                        load_x8<Type>(xp[t] + kbase, lane, xv);
                        const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                        const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                        const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                        const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                        acc[t] += (s0 + s1) + (s2 + s3);
                    }
                }
            }
        }
    } else if constexpr (Type == kQ2_0 || Type == kPQ2_0 || Type == kPTQ1_0 ||
                         Type == kIQ2_XXS_128 || Type == kIQ2_XS_128) {
        constexpr int kBlockElems = Type == kQ2_0 ? 64 : 128;
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        if (row_active) {
            const int blocks = k / kBlockElems;
            const std::uint8_t* wrow =
                w + std::uint64_t(row) * std::uint64_t(blocks) * kBlockBytes;
            for (int b = split_id; b < blocks; b += SK) {
                const std::uint8_t* blk = wrow + std::uint64_t(b) * kBlockBytes;
#pragma unroll
                for (int j = lane; j < kBlockElems; j += 32) {
                    const float wv = decode_value_small<Type>(blk, j);
                    const int kk = b * kBlockElems + j;
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        if (row_active) {
            const int blocks = k >> 6;
            const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * 36;
            for (int b = split_id; b < blocks; b += SK) {
                const std::uint8_t* blk = wrow + std::uint64_t(b) * 36;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int pos = half * 32 + lane;
                    const int sub = pos >> 4;
                    const int j = pos & 15;
                    const float d = nvfp4_ue4m3(blk[sub]);
                    const std::uint8_t q = blk[4 + sub * 8 + (j & 7)];
                    const int code = (j < 8) ? (q & 15) : (q >> 4);
                    const float wv = nvfp4_e2m1(code) * d;
                    const int kk = b * 64 + pos;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                    }
                }
            }
        }
    } else {
        if (row_active) {
            const std::uint8_t* wrow = w;
            if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(wrow + std::uint64_t(row) * k * 4);
                for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                    const float wv = wr[kk];
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            } else if constexpr (Type == kF16) {
                wrow += std::uint64_t(row) * k * 2;
                for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                    const std::uint16_t bits = detail::load_bytes<std::uint16_t>(wrow + 2 * kk);
                    const float wv = fp16_to_f32(bits);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            } else {
                wrow += std::uint64_t(row) * k * 2;
                for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                    const std::uint16_t bits = detail::load_bytes<std::uint16_t>(wrow + 2 * kk);
                    const float wv = bf16_to_f32(bits);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            }
        }
    }

    if constexpr (SK == 1) {
        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sum = warp_sum_32(acc[t]);
                if (lane == 0) out[std::uint64_t(token0 + t) * out_stride + row] = sum;
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sum = warp_sum_32(acc[t]);
            if (lane == 0) s_part[warp][t] = sum;
        }
        __syncthreads();
        if (tid < NT && s_src[tid] >= 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SK; ++w) sum += s_part[w][tid];
            out[std::uint64_t(token0 + tid) * out_stride + row] = sum;
        }
    }
}


// Multi-row (RW output rows per warp) K-quant single-token decode: each activation
// superblock is loaded once and reused across the RW weight rows, keeping the per-row
// decode, FMA and reduction order of matmul_decode_kernel bit-identical.
template <std::uint32_t Type, int RW>
__launch_bounds__(256) __global__ void matmul_decode_multirow_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(Type == kQ5_K || Type == kQ6_K, "matmul_decode_multirow_kernel type");
    constexpr int kBlockBytes = BlockBytes<Type>::value;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks = k >> 8;
    const int row_base = (int(blockIdx.x) * 8 + warp) * RW;
    if (row_base >= rows) return;
    const std::uint8_t* wrows[RW];
    bool row_ok[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        row_ok[r] = row_base + r < rows;
        const int rr = row_ok[r] ? row_base + r : row_base;
        wrows[r] = w + std::uint64_t(rr) * blocks * kBlockBytes;
    }
    float acc[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        float xv[8];
        load_x8<Type>(x + b * 256, lane, xv);
        float v[RW][8];
        int idx[RW][8];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row_ok[r])
                decode256<Type>(wrows[r] + std::uint64_t(b) * kBlockBytes, lane, v[r],
                                idx[r]);
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (!row_ok[r]) continue;
            const float s0 = fmaf(v[r][0], xv[0], v[r][1] * xv[1]);
            const float s1 = fmaf(v[r][2], xv[2], v[r][3] * xv[3]);
            const float s2 = fmaf(v[r][4], xv[4], v[r][5] * xv[5]);
            const float s3 = fmaf(v[r][6], xv[6], v[r][7] * xv[7]);
            acc[r] += (s0 + s1) + (s2 + s3);
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const float sum = warp_sum_32(acc[r]);
        if (row_ok[r] && lane == 0) out[row_base + r] = sum;
    }
}


/**
 * @brief Multi-row, multi-token block-256 decode kernel.
 *
 * Each warp computes `RW` consecutive output rows for up to `NT` tokens. Every weight
 * superblock is decoded once and reused across the whole token batch (unlike running one
 * token at a time) and each staged activation strip is loaded once and shared across the
 * `RW` rows. Per-row/per-block accumulation order is identical to `matmul_decode_kernel`,
 * so the output is bit-identical to the per-row decode with the same token width.
 *
 * The IQ lookup tables used by `Type` are mirrored into shared memory once per block
 * (same layout as `matmul_decode_kernel`).
 *
 * @param w        Weight rows, contiguous block-256 layout.
 * @param rows     Number of output rows (rows may not be a multiple of 8*RW).
 * @param k        Inner dimension, a multiple of 256.
 * @param x        Activation rows [tokens][k] F32.
 * @param tokens   Total activation rows.
 * @param token0   First token index covered by this launch.
 * @param out_stride Output row stride.
 * @param out      Output [tokens][out_stride] F32.
 * @param x_row_ids Optional token remap table (nullptr = identity).
 */
template <std::uint32_t Type, int RW, int NT>
__launch_bounds__(256) __global__ void matmul_decode_multirow_nt_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int token0, int out_stride, float* __restrict__ out,
    const int* __restrict__ x_row_ids, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(IsBlock256<Type>::value, "matmul_decode_multirow_nt_kernel block256");
    constexpr int kBlockBytes = BlockBytes<Type>::value;
    constexpr int kTabWords = iq_table_words<Type>();
    __shared__ int s_src[NT];
    __shared__ std::uint32_t s_iq_grid[kTabWords > 0 ? kTabWords : 1];
    __shared__ std::uint8_t s_iq_signs[128];
    __shared__ std::int8_t s_iq4nl[16];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    IqTables iq_tab = iq_tables_global();
    if constexpr (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, 256);
    }
    __syncthreads();
    const int blocks = k >> 8;
    const int row_base = (int(blockIdx.x) * 8 + warp) * RW;
    if (row_base >= rows) return;
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int sr = s_src[t];
        xp[t] = sr >= 0 ? x + std::uint64_t(sr) * k : nullptr;
    }
    const std::uint8_t* wrows[RW];
    bool row_ok[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        row_ok[r] = row_base + r < rows;
        const int rr = row_ok[r] ? row_base + r : row_base;
        wrows[r] = w + std::uint64_t(rr) * blocks * kBlockBytes;
    }
    float acc[RW][NT];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    int b = 0;
    for (; b + 1 < blocks; b += 2) {
        float v0[RW][8], v1[RW][8];
        int idx[RW][8];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (!row_ok[r]) continue;
            decode256<Type>(wrows[r] + std::uint64_t(b) * kBlockBytes, lane, v0[r], idx[r],
                             iq_tab);
            decode256<Type>(wrows[r] + std::uint64_t(b + 1) * kBlockBytes, lane, v1[r], idx[r],
                             iq_tab);
        }
        const int kbase = b * 256;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (xp[t] == nullptr) continue;
            float xv0[8], xv1[8];
            load_x8<Type>(xp[t] + kbase, lane, xv0);
            load_x8<Type>(xp[t] + kbase + 256, lane, xv1);
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (!row_ok[r]) continue;
                const float s0 = fmaf(v0[r][0], xv0[0], v0[r][1] * xv0[1]);
                const float s1 = fmaf(v0[r][2], xv0[2], v0[r][3] * xv0[3]);
                const float s2 = fmaf(v0[r][4], xv0[4], v0[r][5] * xv0[5]);
                const float s3 = fmaf(v0[r][6], xv0[6], v0[r][7] * xv0[7]);
                acc[r][t] += (s0 + s1) + (s2 + s3);
                const float u0 = fmaf(v1[r][0], xv1[0], v1[r][1] * xv1[1]);
                const float u1 = fmaf(v1[r][2], xv1[2], v1[r][3] * xv1[3]);
                const float u2 = fmaf(v1[r][4], xv1[4], v1[r][5] * xv1[5]);
                const float u3 = fmaf(v1[r][6], xv1[6], v1[r][7] * xv1[7]);
                acc[r][t] += (u0 + u1) + (u2 + u3);
            }
        }
    }
    if (b < blocks) {
        float v[RW][8];
        int idx[RW][8];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (!row_ok[r]) continue;
            decode256<Type>(wrows[r] + std::uint64_t(b) * kBlockBytes, lane, v[r], idx[r],
                             iq_tab);
        }
        const int kbase = b * 256;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (xp[t] == nullptr) continue;
            float xv[8];
            load_x8<Type>(xp[t] + kbase, lane, xv);
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (!row_ok[r]) continue;
                const float s0 = fmaf(v[r][0], xv[0], v[r][1] * xv[1]);
                const float s1 = fmaf(v[r][2], xv[2], v[r][3] * xv[3]);
                const float s2 = fmaf(v[r][4], xv[4], v[r][5] * xv[5]);
                const float s3 = fmaf(v[r][6], xv[6], v[r][7] * xv[7]);
                acc[r][t] += (s0 + s1) + (s2 + s3);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (s_src[t] < 0) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (row_ok[r] && lane == 0)
                out[std::uint64_t(token0 + t) * out_stride + row_base + r] = sum;
        }
    }
}


// One block computes 8 rows x 32 tokens. The 32-token activation tile for a K strip is loaded
// into LDS once and shared by all eight row warps. Four independent accumulators per token lane
// break the FP32 FMA dependency chain.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int KS = IsNvfp4<Type>::value ? 256 : 128;
    __shared__ float sx[KS * 33];
    __shared__ float sw[IsBlock256<Type>::value ? 8 * 128 : 1];
    __shared__ int s_src[32];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token0 = int(blockIdx.y) * 32;
    if (tid < 32) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    __syncthreads();
    const int row = int(blockIdx.x) * 8 + warp;
    const bool row_active = row < rows;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto load_x = [&](int k0, int chunk) {
        // Each warp loads four of the 32 token rows with coalesced 32-lane global loads and
        // writes the transposed tile to LDS with a 33-float row stride (conflict free).
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ti = warp * 4 + i;
            const int sr = s_src[ti];
            if (sr >= 0) {
                const float* xrow = x + std::uint64_t(sr) * k + k0;
                for (int off = lane; off < chunk; off += 32)
                    sx[off * 33 + ti] = xrow[off];
            }
        }
    };

    if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const std::uint8_t* wrow =
            row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int k0 = 0; k0 < k; k0 += KS) {
            const int chunk = std::min(KS, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (!row_active) continue;
            const int nsub = (chunk + 31) >> 5;
            const int b0 = k0 >> 5;
            for (int sb = 0; sb < nsub; ++sb) {
                const float wv =
                    decode32_lane<Type>(wrow + std::uint64_t(b0 + sb) * kBlockBytes, lane);
                const int base = sb * 32;
#pragma unroll
                for (int j = 0; j < 32; j += 4) {
                    const float w0 = __shfl(wv, j + 0);
                    const float w1 = __shfl(wv, j + 1);
                    const float w2 = __shfl(wv, j + 2);
                    const float w3 = __shfl(wv, j + 3);
                    a0 = fmaf(w0, sx[(base + j + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(base + j + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(base + j + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(base + j + 3) * 33 + lane], a3);
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const std::uint8_t* wrow =
            row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int k0 = 0; k0 < k; k0 += 128) {
            const int chunk = std::min(128, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (row_active) {
                const int b = k0 >> 8;
                const int half = (k0 >> 7) & 1;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(b) * kBlockBytes, half, lane, v, idx);
                float* swr = sw + warp * 128;
#pragma unroll
                for (int j = 0; j < 4; ++j) swr[idx[j]] = v[j];
            }
            __syncthreads();
            if (!row_active) continue;
            const float* swr = sw + warp * 128;
#pragma unroll 4
            for (int kk = 0; kk < chunk; kk += 4) {
                const float w0 = swr[kk + 0], w1 = swr[kk + 1];
                const float w2 = swr[kk + 2], w3 = swr[kk + 3];
                a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        const int blocks = k >> 6;
        const std::uint8_t* wrow = row_active ? w + std::uint64_t(row) * blocks * 36 : nullptr;
        for (int k0 = 0; k0 < k; k0 += KS) {
            const int chunk = std::min(KS, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (!row_active) continue;
            const int b0 = k0 >> 6;
            const int nblk = chunk >> 6;
            for (int sb = 0; sb < nblk; ++sb) {
                const std::uint8_t* blk = wrow + std::uint64_t(b0 + sb) * 36;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int pos = half * 32 + lane;
                    const int sub = pos >> 4;
                    const int jj = pos & 15;
                    const float d = nvfp4_ue4m3(blk[sub]);
                    const std::uint8_t q = blk[4 + sub * 8 + (jj & 7)];
                    const int code = (jj < 8) ? (q & 15) : (q >> 4);
                    const float wv = nvfp4_e2m1(code) * d;
                    const int base = sb * 64 + half * 32;
#pragma unroll
                    for (int j = 0; j < 32; j += 4) {
                        const float w0 = __shfl(wv, j + 0);
                        const float w1 = __shfl(wv, j + 1);
                        const float w2 = __shfl(wv, j + 2);
                        const float w3 = __shfl(wv, j + 3);
                        a0 = fmaf(w0, sx[(base + j + 0) * 33 + lane], a0);
                        a1 = fmaf(w1, sx[(base + j + 1) * 33 + lane], a1);
                        a2 = fmaf(w2, sx[(base + j + 2) * 33 + lane], a2);
                        a3 = fmaf(w3, sx[(base + j + 3) * 33 + lane], a3);
                    }
                }
            }
        }
    } else {
        const std::uint8_t* wrow = nullptr;
        if (row_active) {
            if constexpr (Type == kF32)
                wrow = w + std::uint64_t(row) * k * 4;
            else
                wrow = w + std::uint64_t(row) * k * 2;
        }
        for (int k0 = 0; k0 < k; k0 += KS) {
            const int chunk = std::min(KS, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (!row_active) continue;
            if constexpr (Type == kF32) {
                const float* wr = reinterpret_cast<const float*>(wrow) + k0;
                for (int kk = 0; kk < chunk; kk += 4) {
                    const float w0 = wr[kk + 0], w1 = wr[kk + 1];
                    const float w2 = wr[kk + 2], w3 = wr[kk + 3];
                    a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
                }
            } else if constexpr (Type == kF16) {
                for (int kk = 0; kk < chunk; kk += 4) {
                    const float w0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 0)));
                    const float w1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 1)));
                    const float w2 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 2)));
                    const float w3 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 3)));
                    a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
                }
            } else {
                for (int kk = 0; kk < chunk; kk += 4) {
                    const float w0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 0)));
                    const float w1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 1)));
                    const float w2 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 2)));
                    const float w3 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 3)));
                    a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
                }
            }
        }
    }
    const float acc = (a0 + a1) + (a2 + a3);
    if (row_active && s_src[lane] >= 0)
        out[std::uint64_t(token0 + lane) * out_stride + row] = acc;
}


// ---------------------------------------------------------------------------
// Multi-token prefill GEMM: one block computes a 32-row x 32-token output tile.
// Each k strip decodes the weight tile once into LDS (32 x 128 floats, reused by
// all 32 tokens) and stages the activation tile (32 x 128 floats), then threads
// (16 row groups x 16 token groups) accumulate 2 rows x 2 tokens from float4 LDS
// loads. This removes the per-4-token (dense) and per-8-token (Block32) weight
// re-reads from the legacy decode/tile paths and keeps arithmetic in the same
// A16 FP32 dequantized-weight product family.
// ---------------------------------------------------------------------------
template <std::uint32_t Type> struct Tile2Supported {
    static constexpr bool value =
        IsBlock32<Type>::value || IsBlock256<Type>::value || IsDense<Type>::value;
};


constexpr int kT2BM = 64;


constexpr int kT2BN = 32;


template <std::uint32_t Type>
constexpr int tile2_bk() {
    return IsBlock32<Type>::value ? 64 : 128;
}


template <std::uint32_t Type, int TOKS>
__launch_bounds__(256) __global__ void matmul_tile2_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(TOKS == 16 || TOKS == 32, "matmul_tile2_kernel supports 16 or 32 tokens");
    constexpr int kBK = tile2_bk<Type>();
    constexpr int kStride = kBK + 4; // float4-aligned rows, bank-spread
    extern __shared__ __align__(16) unsigned char t2_smem[];
    float* sw = reinterpret_cast<float*>(t2_smem);
    float* sx = sw + kT2BM * kStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kT2BM;
    const int token_base = int(blockIdx.y) * TOKS;
    const int tr = tid >> 4; // 0..15 -> rows 4*tr .. 4*tr+3
    const int tt = tid & 15; // 0..15 -> tokens tt (and tt+16 when TOKS == 32)
    const int rbase = tr * 4;
    const int t0 = tt;
    const int t1 = tt + 16;

    float acc[4][2];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        acc[ri][0] = 0.0f;
        acc[ri][1] = 0.0f;
    }

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();

        // Decode this warp's 8 weight rows (BM=64, 8 warps) into sw.
#pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            const int rr = warp * 8 + ri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = 0.0f;
                continue;
            }
            if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
#pragma unroll
                for (int b = 0; b < kBK / 32; ++b)
                    dst[b * 32 + lane] =
                        decode32_lane<Type>(wrow + std::uint64_t(b0 + b) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j) dst[lane + 32 * j] = wr[lane + 32 * j];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            }
        }

        // Stage activation rows [token_base, token_base+TOKS) x [k0, k0+kBK) into sx.
        {
            constexpr int kVecPerTok = kBK / 4;
            constexpr int kXVec = TOKS * kVecPerTok;
            constexpr int kXIters = (kXVec + 255) / 256;
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kXVec) {
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp =
                            x + std::uint64_t(src) * k + k0 + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kStride + ld_j * 4) = val;
                }
            }
        }
        __syncthreads();

#pragma unroll 2
        for (int kk = 0; kk < kBK; kk += 4) {
            float4 wv[4];
            float4 x0 = *reinterpret_cast<const float4*>(sx + t0 * kStride + kk);
            float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (TOKS == 32)
                x1 = *reinterpret_cast<const float4*>(sx + t1 * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                wv[ri] = *reinterpret_cast<const float4*>(sw + (rbase + ri) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].x, x0.x, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].x, x1.x, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].y, x0.y, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].y, x1.y, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].z, x0.z, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].z, x1.z, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].w, x0.w, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].w, x1.w, acc[ri][1]);
            }
        }
    }

    const int gt0 = token_base + t0;
    const int gt1 = token_base + t1;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int gr = row_base + rbase + ri;
        if (gr < rows) {
            if (gt0 < tokens) out[std::uint64_t(gt0) * out_stride + gr] = acc[ri][0];
            if constexpr (TOKS == 32)
                if (gt1 < tokens) out[std::uint64_t(gt1) * out_stride + gr] = acc[ri][1];
        }
    }
}


// 64-row x 64-token register-tiled GEMM (4x4 output tile per thread, 256 threads).
// LDS traffic per FMA is 1.33x lower than the 2x2 tile and the 64-token width
// amortizes weight decode over twice as many tokens. Block32 and dense only;
// BK=64 keeps the shared-memory tile at 34.8 KiB so multiple blocks fit per WGP.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile4_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 64, kBK = 64, kStride = kBK + 4;
    extern __shared__ __align__(16) unsigned char t4_smem[];
    float* sw = reinterpret_cast<float*>(t4_smem);
    float* sx = sw + kBM * kStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int tr = tid >> 4;  // 0..15 -> rows 4*tr .. 4*tr+3
    const int tt = tid & 15;  // 0..15 -> tokens tt + {0,16,32,48}
    const int rbase = tr * 4;

    float acc[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ri][ti] = 0.0f;

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
        // Each of the 8 warps decodes 8 weight rows into sw.
#pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            const int rr = warp * 8 + ri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = 0.0f;
                continue;
            }
            if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    dst[b * 32 + lane] =
                        decode32_lane<Type>(wrow + std::uint64_t(b0 + b) * kBlockBytes, lane);
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
#pragma unroll
                for (int j = 0; j < 2; ++j) dst[lane + 32 * j] = wr[lane + 32 * j];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    dst[lane + 32 * j] =
                        fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    dst[lane + 32 * j] =
                        bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            }
        }
        // Stage activation rows [token_base, token_base+64) x [k0, k0+64) into sx.
        {
            constexpr int kVecPerTok = kBK / 4; // 16
            constexpr int kXVec = kBN * kVecPerTok; // 1024 float4
            constexpr int kXIters = kXVec / 256;    // 4
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 256;
                const int ld_tok = idx / kVecPerTok;
                const int ld_j = idx - ld_tok * kVecPerTok;
                const int gt = token_base + ld_tok;
                int src = -1;
                if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src >= 0) {
                    const float* xp = x + std::uint64_t(src) * k + k0 + ld_j * 4;
                    val = *reinterpret_cast<const float4*>(xp);
                }
                *reinterpret_cast<float4*>(sx + ld_tok * kStride + ld_j * 4) = val;
            }
        }
        __syncthreads();

#pragma unroll 2
        for (int kk = 0; kk < kBK; kk += 4) {
            float4 wv[4], xv[4];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti)
                xv[ti] = *reinterpret_cast<const float4*>(sx + (tt + ti * 16) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                wv[ri] = *reinterpret_cast<const float4*>(sw + (rbase + ri) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
        }
    }

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tt + ti * 16;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + rbase + ri;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}


// 64-row x 64-token 8x8 register-tiled GEMM (64 threads, 18.4 KiB LDS for Block32/dense,
// 51.2 KiB for Block256). Each thread owns 8 rows x 8 tokens, so 256 FMAs are issued per
// 16 float4 LDS loads (1.0 B/FMA); Block256 decodes a 128-k superblock half once into the
// weight strip and consumes it in two 64-k activation sub-strips.
template <std::uint32_t Type>
__launch_bounds__(64) __global__ void matmul_tile8_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 64;
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr int kBK = kBlk256 ? 128 : 32;
    constexpr int kSubK = kBlk256 ? 64 : 32;
    constexpr int kSwStride = kBlk256 ? 132 : 36;
    constexpr int kSxStride = kBlk256 ? 68 : 36;
    extern __shared__ __align__(16) unsigned char t8_smem[];
    float* sw = reinterpret_cast<float*>(t8_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = tid >> 3;  // 0..7 -> rows rg + 8*ri
    const int tg = tid & 7;   // 0..7 -> tokens tg + 8*ti

    float acc[8][8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri)
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ri][ti] = 0.0f;

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
        // Two warps decode 64 rows into sw (all 32 lanes cooperate on each row).
#pragma unroll 1
        for (int rri = 0; rri < 32; ++rri) {
            const int rr = warp * 32 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < (kBlk256 ? 4 : 1); ++j)
                    dst[lane + (kBlk256 ? 32 * j : 0)] = 0.0f;
            } else if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                dst[lane] = decode32_lane<Type>(wrow + std::uint64_t(k0 >> 5) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
                dst[lane] = wr[lane];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            }
        }

        constexpr int kSubCount = kBlk256 ? 2 : 1;
#pragma unroll
        for (int sub = 0; sub < kSubCount; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * kSubK;
            // Stage 64 tokens x kSubK into sx.
            {
                constexpr int kVecPerTok = kSubK / 4;
                constexpr int kXIters = (kBN * kVecPerTok) / 64;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 64;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 64;
#pragma unroll 1
            for (int kk = 0; kk < kSubK; kk += 4) {
                float4 wv[8], xv[8];
#pragma unroll
                for (int ti = 0; ti < 8; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tg + ti * 8) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (rg + ri * 8) * kSwStride + sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }

#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        const int gt = token_base + tg + ti * 8;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int gr = row_base + rg + ri * 8;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}


template <std::uint32_t Type>
void launch_matmul_tile8(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                         int out_stride, float* out, hipStream_t stream,
                         const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 63) / 64);
    constexpr std::size_t t8_smem = IsBlock256<Type>::value
        ? std::size_t(64 * 132 + 64 * 68) * sizeof(float)
        : std::size_t(64 * 36 + 64 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile8_kernel", gx, gy, 1, 64, 1, 1, static_cast<unsigned>(t8_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile8_kernel<Type><<<dim3(gx, gy, 1), 64, t8_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


// 64-row x 64-token 4x8 register-tiled GEMM (128 threads: 16 row groups x 8 token groups).
// Same 64x64 output tile and LDS budget as tile8, but twice the warps per block, which
// roughly doubles prefill throughput on gfx1031 while keeping LDS loads bank-conflict free.
template <std::uint32_t Type>
__launch_bounds__(128) __global__ void matmul_tile8_128_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 64;
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr int kBK = kBlk256 ? 128 : 32;
    constexpr int kSubK = kBlk256 ? 64 : 32;
    constexpr int kSwStride = kBlk256 ? 132 : 36;
    constexpr int kSxStride = kBlk256 ? 68 : 36;
    extern __shared__ __align__(16) unsigned char t8n_smem[];
    float* sw = reinterpret_cast<float*>(t8n_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int tr = tid >> 3; // 0..15 -> rows tr + 16*ri
    const int tt = tid & 7;  // 0..7  -> tokens tt + 8*ti
    float acc[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
#pragma unroll
        for (int rri = 0; rri < 16; ++rri) {
            const int rr = warp * 16 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < (kBlk256 ? 4 : 1); ++j)
                    dst[lane + (kBlk256 ? 32 * j : 0)] = 0.0f;
            } else if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                dst[lane] = decode32_lane<Type>(wrow + std::uint64_t(k0 >> 5) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
                dst[lane] = wr[lane];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            }
        }
        constexpr int kSubCount = kBlk256 ? 2 : 1;
#pragma unroll
        for (int sub = 0; sub < kSubCount; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * kSubK;
            {
                constexpr int kVecPerTok = kSubK / 4;
                constexpr int kXIters = (kBN * kVecPerTok) / 128;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 128;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 64;
#pragma unroll 1
            for (int kk = 0; kk < kSubK; kk += 4) {
                float4 wv[4], xv[8];
#pragma unroll
                for (int ti = 0; ti < 8; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tt + ti * 8) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (tr + ri * 16) * kSwStride +
                                                              sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        const int gt = token_base + tt + ti * 8;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + tr + ri * 16;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}


template <std::uint32_t Type>
void launch_matmul_tile8_128(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                             int out_stride, float* out, hipStream_t stream,
                             const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 63) / 64);
    constexpr std::size_t smem = IsBlock256<Type>::value
        ? std::size_t(64 * 132 + 64 * 68) * sizeof(float)
        : std::size_t(64 * 36 + 64 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile8_128_kernel", gx, gy, 1, 128, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile8_128_kernel<Type><<<dim3(gx, gy, 1), 128, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


// 32-row x 128-token 4x4 register-tiled GEMM (256 threads: 8 row groups x 32 token groups).
// Wider token tile halves repeated weight decode for large prefill chunks; block-256 LDS is
// 50.5 KiB, block-32/dense LDS is 22.5 KiB.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile32x128_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 32, kBN = 128;
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr int kBK = kBlk256 ? 128 : 32;
    constexpr int kSubK = kBlk256 ? 64 : 32;
    constexpr int kSwStride = kBlk256 ? 132 : 36;
    constexpr int kSxStride = kBlk256 ? 68 : 36;
    extern __shared__ __align__(16) unsigned char t32x128_smem[];
    float* sw = reinterpret_cast<float*>(t32x128_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = (warp & 1) * 4 + (lane >> 3); // 0..7 -> rows rg + 8*ri
    const int tg = (warp >> 1) * 8 + (lane & 7); // 0..31 -> tokens tg + 32*ti
    float acc[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
#pragma unroll
        for (int rri = 0; rri < 4; ++rri) {
            const int rr = warp * 4 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < (kBlk256 ? 4 : 1); ++j)
                    dst[lane + (kBlk256 ? 32 * j : 0)] = 0.0f;
            } else if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                dst[lane] = decode32_lane<Type>(wrow + std::uint64_t(k0 >> 5) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
                dst[lane] = wr[lane];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            }
        }
        constexpr int kSubCount = kBlk256 ? 2 : 1;
#pragma unroll
        for (int sub = 0; sub < kSubCount; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * kSubK;
            {
                constexpr int kVecPerTok = kSubK / 4;
                constexpr int kXIters = (kBN * kVecPerTok) / 256;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 256;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 64;
#pragma unroll 1
            for (int kk = 0; kk < kSubK; kk += 4) {
                float4 wv[4], xv[4];
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tg + ti * 32) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (rg + ri * 8) * kSwStride +
                                                              sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tg + ti * 32;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + rg + ri * 8;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}


template <std::uint32_t Type>
void launch_matmul_tile32x128(const std::uint8_t* wb, int rows, int k, const float* x,
                              int tokens, int out_stride, float* out, hipStream_t stream,
                              const int* x_row_ids, std::uint64_t wbytes,
                              std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 31) / 32);
    const unsigned gy = static_cast<unsigned>((tokens + 127) / 128);
    constexpr std::size_t smem = IsBlock256<Type>::value
        ? std::size_t(32 * 132 + 128 * 68) * sizeof(float)
        : std::size_t(32 * 36 + 128 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile32x128_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile32x128_kernel<Type><<<dim3(gx, gy, 1), 256, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


// 64-row x 128-token 4x8 register-tiled GEMM for block-256 formats (256 threads, 51 KiB LDS).
// The 128-token weight reuse and 4x8 register tile reduce LDS traffic per FMA while the
// 32-k activation strips keep shared memory inside the 64 KiB block limit.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile64x128_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 128, kBK = 128;
    constexpr int kSwStride = 132, kSxStride = 36;
    extern __shared__ __align__(16) unsigned char t64x128_smem[];
    float* sw = reinterpret_cast<float*>(t64x128_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = (warp >> 1) * 4 + (lane >> 3); // 0..15 -> rows rg + 16*ri
    const int tg = (warp & 1) * 8 + (lane & 7);   // 0..15 -> tokens tg + 16*ti
    float acc[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
#pragma unroll
        for (int rri = 0; rri < 8; ++rri) {
            const int rr = warp * 8 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = 0.0f;
            } else {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            }
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * 32;
            {
                constexpr int kVecPerTok = 8;
                constexpr int kXIters = (kBN * kVecPerTok) / 256;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 256;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 32;
#pragma unroll 1
            for (int kk = 0; kk < 32; kk += 4) {
                float4 wv[4], xv[8];
#pragma unroll
                for (int ti = 0; ti < 8; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tg + ti * 16) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (rg + ri * 16) * kSwStride +
                                                              sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        const int gt = token_base + tg + ti * 16;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + rg + ri * 16;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}


template <std::uint32_t Type>
void launch_matmul_tile64x128(const std::uint8_t* wb, int rows, int k, const float* x,
                              int tokens, int out_stride, float* out, hipStream_t stream,
                              const int* x_row_ids, std::uint64_t wbytes,
                              std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 127) / 128);
    constexpr std::size_t smem = std::size_t(64 * 132 + 128 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile64x128_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile64x128_kernel<Type><<<dim3(gx, gy, 1), 256, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


/**
 * @brief FP16-operand / FP32-accumulate variant of the 64-row prefill GEMM.
 *
 * RDNA2 executes `V_DOT2_F32_F16` (`__builtin_amdgcn_fdot2`) at 2.06x the FP32 FMA rate while
 * still accumulating in FP32. Decoded weights and staged activations are stored in shared
 * memory as FP16, which also halves LDS traffic and cuts the shared-memory footprint from
 * 52 KiB to 26 KiB per block. Each thread owns a 4-row x 8-token register tile and issues one
 * dot2 per (row, token) pair.
 *
 * `TOKS` is the token tile width (16, 32, 64 or 128), `TPT` is the number of tokens per
 * thread (1, 2, 4 or 8) and `RG` is the number of row groups per block (16 or 32). The block
 * has `RG * (TOKS / TPT)` threads covering `RG` row groups x `TOKS/TPT` token groups; each
 * thread owns `64 / RG` rows x `TPT` tokens. Larger `RG` trades per-thread accumulator reuse
 * for more warps per block (more parallel weight decode and latency hiding), which matters for
 * short prompts and small verification batches where there are few row blocks.
 * Only the operand precision changes (weights were already low-bit quantized; activations are
 * rounded to FP16), the accumulation stays FP32.
 */
template <std::uint32_t Type, int TOKS, int TPT, int RG = 16, int BM = 64>
__launch_bounds__(RG * (TOKS / TPT)) __global__ void matmul_tile64x128_f16_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(TOKS == 16 || TOKS == 32 || TOKS == 64 || TOKS == 128, "TOKS");
    static_assert(TPT == 1 || TPT == 2 || TPT == 4 || TPT == 8, "TPT");
    static_assert(RG == 16 || RG == 32, "RG");
    static_assert(BM == 16 || BM == 64 || BM == 128, "BM");
    static_assert(BM % RG == 0, "BM/RG");
    constexpr int kBM = BM;
    constexpr int kBN = TOKS;
    constexpr int kBK = 128;
    constexpr int kSwStride = RG == 32 ? 134 : 132, kSxStride = 36;
    constexpr int kThreads = RG * (TOKS / TPT);
    constexpr int kWarps = kThreads / 32;
    constexpr int kTG = TOKS / TPT; // token groups
    constexpr int kRI = kBM / RG;   // rows per thread
    constexpr int kRShift = RG == 32 ? 5 : 4;
    constexpr int kTabWords = iq_table_words<Type>();
    __shared__ std::uint32_t s_iq_grid[kTabWords > 0 ? kTabWords : 1];
    __shared__ std::uint8_t s_iq_signs[128];
    __shared__ std::int8_t s_iq4nl[16];
    extern __shared__ __align__(16) unsigned char t64x128_smem[];
    __half* sw = reinterpret_cast<__half*>(t64x128_smem);
    __half* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = tid & (RG - 1); // 0..RG-1 -> rows rg + RG*ri
    const int tg = tid >> kRShift;  // 0..kTG-1 -> tokens tg + kTG*ti
    IqTables iq_tab = iq_tables_global();
    if constexpr (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, kThreads);
    }
    float acc[kRI][TPT];
#pragma unroll
    for (int ri = 0; ri < kRI; ++ri)
#pragma unroll
        for (int ti = 0; ti < TPT; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        __syncthreads();
        for (int rr = warp; rr < kBM; rr += kWarps) {
            const int grow = row_base + rr;
            __half* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = __float2half_rn(0.0f);
            } else if constexpr (IsDense<Type>::value) {
                // Dense F32/F16/BF16 weights: k must be a multiple of 128; k0 is the element
                // offset of this 128-wide strip and each lane converts 4 consecutive values.
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(k) * BlockBytes<Type>::value;
                const int base = k0 + 4 * lane;
                if constexpr (Type == kF32) {
                    const float4 q =
                        *reinterpret_cast<const float4*>(wrow + std::uint64_t(base) * 4);
                    dst[4 * lane + 0] = __float2half_rn(q.x);
                    dst[4 * lane + 1] = __float2half_rn(q.y);
                    dst[4 * lane + 2] = __float2half_rn(q.z);
                    dst[4 * lane + 3] = __float2half_rn(q.w);
                } else if constexpr (Type == kF16) {
                    const __half* q = reinterpret_cast<const __half*>(wrow) + base;
                    dst[4 * lane + 0] = q[0];
                    dst[4 * lane + 1] = q[1];
                    dst[4 * lane + 2] = q[2];
                    dst[4 * lane + 3] = q[3];
                } else {
                    const std::uint16_t* q =
                        reinterpret_cast<const std::uint16_t*>(wrow) + base;
                    dst[4 * lane + 0] = __float2half_rn(bf16_to_f32(q[0]));
                    dst[4 * lane + 1] = __float2half_rn(bf16_to_f32(q[1]));
                    dst[4 * lane + 2] = __float2half_rn(bf16_to_f32(q[2]));
                    dst[4 * lane + 3] = __float2half_rn(bf16_to_f32(q[3]));
                }
            } else if constexpr (IsBlock32<Type>::value) {
                // Block-32 formats use 17 B/32-value blocks (MXFP4) and are staged 128
                // K-elements at a time here: four 32-value blocks per lane.
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
                if constexpr (Type == kMXFP4) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dst[j * 32 + lane] =
                            decode32_lane_mxfp4_half(wrow + std::uint64_t(b0 + j) * kBlockBytes,
                                                       lane);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dst[j * 32 + lane] = __float2half_rn(
                            decode32_lane<Type>(wrow + std::uint64_t(b0 + j) * kBlockBytes,
                                                  lane));
                }
            } else {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                 lane, v, idx, iq_tab);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = __float2half_rn(v[j]);
            }
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * 32;
            {
                constexpr int kVecPerTok = 8;
                constexpr int kXVec = kBN * kVecPerTok;
                constexpr int kXIters = (kXVec + kThreads - 1) / kThreads;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * kThreads;
                    if (idx >= kXVec) break;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    __half* d = sx + ld_tok * kSxStride + ld_j * 4;
                    d[0] = __float2half_rn(val.x);
                    d[1] = __float2half_rn(val.y);
                    d[2] = __float2half_rn(val.z);
                    d[3] = __float2half_rn(val.w);
                }
            }
            __syncthreads();
            const int sw_base = sub * 32;
#pragma unroll 1
            for (int kk = 0; kk < 32; kk += 2) {
                __half2 wv[kRI], xv[TPT];
#pragma unroll
                for (int ti = 0; ti < TPT; ++ti)
                    xv[ti] = *reinterpret_cast<const __half2*>(
                        sx + (tg + ti * kTG) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < kRI; ++ri)
                    wv[ri] = *reinterpret_cast<const __half2*>(
                        sw + (rg + ri * RG) * kSwStride + sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < kRI; ++ri)
#pragma unroll
                    for (int ti = 0; ti < TPT; ++ti)
                        acc[ri][ti] =
                            __builtin_amdgcn_fdot2(wv[ri], xv[ti], acc[ri][ti], false);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < TPT; ++ti) {
        const int gt = token_base + tg + ti * kTG;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < kRI; ++ri) {
            const int gr = row_base + rg + ri * RG;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}


template <std::uint32_t Type>
void launch_matmul_tile64x128_f16(const std::uint8_t* wb, int rows, int k, const float* x,
                                   int tokens, int out_stride, float* out, hipStream_t stream,
                                   const int* x_row_ids, std::uint64_t wbytes,
                                   std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + (IsBlock32<Type>::value ? 15 : 63)) /
                                               (IsBlock32<Type>::value ? 16 : 64));
    auto go = [&](auto toks_tag, auto tpt_tag, auto rg_tag) {
        constexpr int TOKS = decltype(toks_tag)::value;
        constexpr int TPT = decltype(tpt_tag)::value;
        constexpr int RG = IsBlock32<Type>::value ?
            16 : decltype(rg_tag)::value;
        // Block-32 types use a 16-row tile: for a 512-row projection the 64-row
        // tile only created 8 workgroups on a 40-CU gfx1031 (20% occupancy), while
        // the 16-row tile keeps the same 256-thread mapping with 32 workgroups and
        // lower register pressure. Larger types keep the 64-row tile.
        constexpr int BM = IsBlock32<Type>::value ? 16 : 64;
        constexpr int kThreads = RG * (TOKS / TPT);
        const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
        constexpr int kSwStride = RG == 32 ? 134 : 132;
        constexpr std::size_t smem =
            std::size_t(BM * kSwStride + TOKS * 36) * sizeof(__half);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            Type == kMXFP4 ? "matmul_mxfp4_prefill_kernel"
                            : (RG == 32 ? "matmul_tile64x128_f16_kernel_rg32"
                                         : "matmul_tile64x128_f16_kernel"),
            gx, gy, 1, kThreads, 1, 1,
            static_cast<unsigned>(smem), wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
        matmul_tile64x128_f16_kernel<Type, TOKS, TPT, RG, BM><<<dim3(gx, gy, 1), kThreads,
                                                                 smem, stream>>>(
            wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
    };
    const auto& denv = ops_dispatch_env();
    const int want_toks = denv.f16_toks;
    const int want_tpt = denv.f16_tpt;
    const int want_rg = denv.f16_rg;
    // RG32 was tested as a Muse/IQ latency-hiding hypothesis, but the controlled gfx1031
    // A/B regressed Muse short prefill (34.7 -> 41.4 tok/s when forced back to RG16) without
    // improving decode. Keep the lower-register RG16 mapping as the production default and
    // retain RG32 only as an explicit diagnostic override. Both preserve GGUF bytes and the
    // FP32 accumulation contract.
    const bool wide_rows = want_rg == 32;
    auto rg16 = std::integral_constant<int, 16>{};
    auto rg32 = std::integral_constant<int, 32>{};
    auto dispatch = [&](auto rg_tag) {
        int ntoks = want_toks;
        if (ntoks != 16 && ntoks != 32 && ntoks != 64 && ntoks != 128)
            ntoks = tokens <= 16 ? 16 : tokens <= 32 ? 32 : tokens <= 64 ? 64 : 128;
        int ntpt = want_tpt;
        if (ntpt <= 0) ntpt = ntoks <= 16 ? 1 : (ntoks <= 32 ? 2 : (ntoks <= 64 ? 4 : 8));
        if (ntoks == 16) {
            if (ntpt == 8) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{}, rg_tag);
            else if (ntpt == 4) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, rg_tag);
            else if (ntpt == 2) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}, rg_tag);
            else go(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, rg_tag);
        } else if (ntoks == 32) {
            if (ntpt == 8) go(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{}, rg_tag);
            else if (ntpt == 4) go(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{}, rg_tag);
            else go(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{}, rg_tag);
        } else if (ntoks == 64) {
            if (ntpt == 4) go(std::integral_constant<int, 64>{}, std::integral_constant<int, 4>{}, rg_tag);
            else go(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{}, rg_tag);
        } else {
            go(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{}, rg_tag);
        }
    };
    if (wide_rows) dispatch(rg32);
    else dispatch(rg16);
}


/**
 * @brief Betelgeuse-style 128-row x 64-token IQ GEMM.
 *
 * Muse's 256-value IQ superblocks make row reconstruction a material part of
 * prefill cost. This route gives one workgroup 128 output rows and 64 tokens,
 * so each decoded half-superblock is consumed by a larger output tile. It
 * retains the same FP16 operand / FP32 accumulation contract as the existing
 * tile and is restricted to the explicit Muse dispatch below.
 */
template <std::uint32_t Type>
void launch_matmul_muse_128x64(const std::uint8_t* wb, int rows, int k, const float* x,
                               int tokens, int out_stride, float* out, hipStream_t stream,
                               const int* x_row_ids, std::uint64_t wbytes,
                               std::uint64_t out_bytes) {
    constexpr int TOKS = 64, TPT = 8, RG = 32, BM = 128;
    constexpr int kThreads = RG * (TOKS / TPT);
    const unsigned gx = static_cast<unsigned>((rows + BM - 1) / BM);
    const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
    constexpr int kSwStride = 134;
    constexpr std::size_t smem = std::size_t(BM * kSwStride + TOKS * 36) * sizeof(__half);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_muse_128x64_f16_kernel", gx, gy, 1, kThreads, 1, 1,
        static_cast<unsigned>(smem), wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile64x128_f16_kernel<Type, TOKS, TPT, RG, BM><<<dim3(gx, gy, 1), kThreads, smem,
                                                               stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


// Small-row projection (rows <= 8, dense F32/F16/BF16): two warps per block, each warp
// holds four tokens and shares each weight load across the four token accumulators.
template <std::uint32_t Type>
__launch_bounds__(64) __global__ void matmul_smallrow_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tbase = int(blockIdx.x) * 8 + warp * 4;
    const float* xp[4];
    bool active[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int gt = tbase + t;
        bool ok = gt < tokens;
        int src = gt;
        if (ok && x_row_ids) src = x_row_ids[gt];
        ok = ok && src >= 0 && src < tokens;
        active[t] = ok;
        xp[t] = ok ? x + std::uint64_t(src) * k : nullptr;
    }
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;
    if constexpr (Type == kF32) {
        const float* wf = reinterpret_cast<const float*>(w);
        const int kvec = k & ~3;
        for (int base = lane * 4; base < kvec; base += 128) {
            float4 xv[4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
                xv[t] = active[t] ? *reinterpret_cast<const float4*>(xp[t] + base)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) continue;
                const float4 wv = *reinterpret_cast<const float4*>(
                    wf + std::uint64_t(r) * k + base);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    acc[r][t] = fmaf(wv.x, xv[t].x, acc[r][t]);
                    acc[r][t] = fmaf(wv.y, xv[t].y, acc[r][t]);
                    acc[r][t] = fmaf(wv.z, xv[t].z, acc[r][t]);
                    acc[r][t] = fmaf(wv.w, xv[t].w, acc[r][t]);
                }
            }
        }
        for (int kk = kvec + lane; kk < k; kk += 32) {
            float xv[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) xv[t] = active[t] ? xp[t][kk] : 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) continue;
                const float wv = wf[std::uint64_t(r) * k + kk];
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = fmaf(wv, xv[t], acc[r][t]);
            }
        }
    } else {
        for (int kk = lane; kk < k; kk += 32) {
            float xv[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) xv[t] = active[t] ? xp[t][kk] : 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) continue;
                float wv;
                if constexpr (Type == kF16) {
                    const std::uint8_t* wr = w + (std::uint64_t(r) * k + kk) * 2;
                    wv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr));
                } else {
                    const std::uint8_t* wr = w + (std::uint64_t(r) * k + kk) * 2;
                    wv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr));
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = fmaf(wv, xv[t], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) continue;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (!active[t]) continue;
            const float s = warp_sum_32(acc[r][t]);
            if (lane == 0) out[std::uint64_t(tbase + t) * out_stride + r] = s;
        }
    }
}


template <std::uint32_t Type>
void launch_matmul_smallrow(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                            int out_stride, float* out, hipStream_t stream,
                            const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_smallrow_kernel", gx, 1, 1, 64, 1, 1, 0,
        wbytes * std::uint64_t((tokens + 3) / 4) + std::uint64_t(tokens) * k * 4ull, out_bytes);
    matmul_smallrow_kernel<Type><<<dim3(gx, 1, 1), 64, 0, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


// Vectorized F32 decode GEMV for small output-row counts (rows <= 512, one token). One block
// per row with float4 weight/activation loads; replaces the scalar split-K decode kernel whose
// tiny grids (4 blocks for the 4x10240 hyper-connection down projections) were latency-bound.
__global__ __launch_bounds__(256) void matmul_f32_rowblock_kernel(
    const float* __restrict__ w, int rows, int k, const float* __restrict__ x,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* wr = w + std::uint64_t(row) * k;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((k & 3) == 0) {
        const int kvec = k >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < kvec; i += int(blockDim.x)) {
            const float4 wv = w4[i];
            const float4 xv = x4[i];
            a0 = fmaf(wv.x, xv.x, a0);
            a1 = fmaf(wv.y, xv.y, a1);
            a2 = fmaf(wv.z, xv.z, a2);
            a3 = fmaf(wv.w, xv.w, a3);
        }
    } else {
        for (int i = tid; i < k; i += int(blockDim.x)) {
            const float wv = wr[i];
            const float xv = x[i];
            a0 = fmaf(wv, xv, a0);
        }
    }
    float s = warp_sum_32((a0 + a1) + (a2 + a3));
    __shared__ float sh[32];
    if ((tid & 31) == 0) sh[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        const int nw = int(blockDim.x) >> 5;
        for (int i = 0; i < nw; ++i) t += sh[i];
        out[row] = t;
    }
}


// Direct block-32 Q5_1 decode GEMV for short K (<= 512, one token): one warp per row, full
// eight-block groups decode four lanes per block, and the remaining blocks are paired so two
// blocks share a warp with sixteen lanes each instead of leaving most lanes idle.
__global__ __launch_bounds__(256) void matmul_q51_short_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x) * 8 + warp;
    if (row >= rows) return;
    const int blocks = k >> 5;
    const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * 24ull;
    float acc = 0.0f;
    const int full_groups = blocks >> 3;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    for (int g = 0; g < full_groups; ++g) {
        const int b = g * 8 + block_local;
        const std::uint8_t* blk = wrow + std::uint64_t(b) * 24ull;
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
        const std::uint32_t qw = detail::load_bytes<std::uint32_t>(blk + 8 + sub * 4);
        const int jbase = sub * 4;
        float wlo[4], whi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = int((qw >> (8 * j)) & 0xFFu);
            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
            wlo[j] = float(lo) * d + m;
            whi[j] = float(hi) * d + m;
        }
        const int base = b * 32 + sub * 4;
        const float4 xl = *reinterpret_cast<const float4*>(x + base);
        const float4 xh = *reinterpret_cast<const float4*>(x + base + 16);
        const float t0 = fmaf(wlo[0], xl.x, whi[0] * xh.x);
        const float t1 = fmaf(wlo[1], xl.y, whi[1] * xh.y);
        const float t2 = fmaf(wlo[2], xl.z, whi[2] * xh.z);
        const float t3 = fmaf(wlo[3], xl.w, whi[3] * xh.w);
        acc += (t0 + t1) + (t2 + t3);
    }
    const int rem = blocks - full_groups * 8;
    for (int pair = 0; pair * 2 < rem; ++pair) {
        const int half = lane >> 4;
        const int L = lane & 15;
        const int blk_in_rem = pair * 2 + half;
        if (blk_in_rem >= rem) continue;
        const int b = full_groups * 8 + blk_in_rem;
        const std::uint8_t* blk = wrow + std::uint64_t(b) * 24ull;
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
        const std::uint8_t qsb = blk[8 + L];
        const int lo = int(qsb & 15) | (int((qh >> L) & 1u) << 4);
        const int hi = int(qsb >> 4) | (int((qh >> (L + 16)) & 1u) << 4);
        const int base = b * 32 + L;
        acc += fmaf(float(lo) * d + m, x[base], (float(hi) * d + m) * x[base + 16]);
    }
    acc = warp_sum_32(acc);
    if (lane == 0) out[row] = acc;
}


void launch_matmul_f32_rowblock(const std::uint8_t* wb, int rows, int k, const float* x,
                                float* out, hipStream_t stream, std::uint64_t wbytes,
                                std::uint64_t out_bytes, unsigned block) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_f32_rowblock_kernel", static_cast<unsigned>(rows), 1, 1, block, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_f32_rowblock_kernel<<<dim3(static_cast<unsigned>(rows), 1, 1), block, 0, stream>>>(
        reinterpret_cast<const float*>(wb), rows, k, x, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


void launch_matmul_q51_short(const std::uint8_t* wb, int rows, int k, const float* x,
                             float* out, hipStream_t stream, std::uint64_t wbytes,
                             std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q51_short_kernel", gx, 1, 1, 256, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_q51_short_kernel<<<dim3(gx, 1, 1), 256, 0, stream>>>(
        wb, rows, k, x, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


// 64-row x 32-token 4x4 register-tiled GEMM (128 threads: 16 row groups x 8 token groups).
// Lower thread count and footprint than tile8 give much better WGP occupancy on small row
// counts (expert matrices, hyper-connection projections); rows are strided by 16 and tokens
// by 8 to keep the float4 LDS bank groups conflict-free inside each warp.
template <std::uint32_t Type>
__launch_bounds__(128) __global__ void matmul_tile4s_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end,
    int split_ksteps, float* __restrict__ partials,
    const std::uint8_t* __restrict__ sidecar) {
    // sidecar is passed through; used in PTQ1_0 branch below
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr bool kBlk128 = IsBlock128<Type>::value;
    constexpr int kBM = 64, kBN = 32;
    // Block-128 formats (PTQ1_0, PQ2_0, IQ2_XXS_128, IQ2_XS_128, ...) get one
    // 128-value block per K-tile, matching block-256's half-block granularity.
    constexpr int kBK = (kBlk256 || kBlk128) ? 128 : 64;
    constexpr int kStride = kBK + 4;
    // PTQ1_0 trit lookup table: built once per block before the K loop (the table
    // is 5 x 256 bytes and is shared by every row). Declared for all types but
    // sized 1 unless PTQ1_0 to avoid LDS cost elsewhere.
    __shared__ std::int8_t s_trit[(Type == kPTQ1_0) ? 5 * 256 : 1];
    if constexpr (Type == kPTQ1_0) {
        static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
        for (int idx = int(threadIdx.x); idx < 5 * 256; idx += 128) {
            const int ti = idx >> 8;
            const int q = idx & 255;
            const unsigned rem = (unsigned(q) * unsigned(kPow3[ti])) & 0xFFu;
            s_trit[idx] = static_cast<std::int8_t>(int((rem * 3u) >> 8) - 1);
        }
        __syncthreads();
    }
    extern __shared__ __align__(16) unsigned char t4s_smem[];
    float* sw = reinterpret_cast<float*>(t4s_smem);
    float* sx = sw + kBM * kStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int tr = tid >> 3;  // 0..15 -> rows tr + 16*ri
    const int tt = tid & 7;   // 0..7  -> tokens tt + 8*ti

    float acc[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ri][ti] = 0.0f;

    // Split-K: block z owns one contiguous K slice; split_ksteps == 0 keeps the whole row.
    const int k_begin = split_ksteps > 0 ? int(blockIdx.z) * split_ksteps * kBK : 0;
    const int k_slice_end = k_begin + split_ksteps * kBK;
    const int k_end = split_ksteps > 0 ? (k_slice_end < k ? k_slice_end : k) : k;

#pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += kBK) {
        if (k0 > k_begin) __syncthreads();
        // Four warps decode 16 rows each into sw.
        if constexpr (Type == kF32) {
            float4 wt[8];
            const int chunk = lane & 15;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rr = warp * 16 + (j >> 1) * 2 + ((j & 1)) * 0;
                const int row2 = warp * 16 + j * 2 + (lane >> 4);
                const int grow = row_base + row2;
                if (grow < rows) {
                    const float* p = reinterpret_cast<const float*>(w) +
                                     std::uint64_t(grow) * k + k0 + chunk * 4;
                    wt[j] = *reinterpret_cast<const float4*>(p);
                } else {
                    wt[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                (void)rr;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row2 = warp * 16 + j * 2 + (lane >> 4);
                *reinterpret_cast<float4*>(sw + row2 * kStride + chunk * 4) = wt[j];
            }
        } else {
#pragma unroll 1
        for (int ri = 0; ri < 16; ++ri) {
            const int rr = warp * 16 + ri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = 0.0f;
                continue;
            }
            if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
#pragma unroll
                for (int b = 0; b < kBK / 32; ++b)
                    dst[b * 32 + lane] =
                        decode32_lane<Type>(wrow + std::uint64_t(b0 + b) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kPTQ1_0) {
                constexpr int kBlockBytes = 28;
                const int blocks = k >> 7;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 7) * kBlockBytes;
                const float d = detail::half_at(blk + 26);
                if (sidecar != nullptr) {
                    // Sidecar path: read packed 2-bit trits, 4 per byte.
                    const std::uint8_t* sc =
                        sidecar + (std::uint64_t(grow) * std::uint64_t(blocks) +
                                    std::uint64_t(k0 >> 7)) * 32;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int jj = lane * 4 + j;
                        if (jj >= kBK) break;
                        const std::uint8_t packed = sc[jj >> 2];
                        const int trit = (packed >> ((jj & 3) * 2)) & 3;
                        dst[jj] = float(trit - 1) * d;
                    }
                } else {
                    // Fallback: shared-memory trit lookup (s_trit built once above).
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int jj = lane * 4 + j;
                        if (jj >= kBK) break;
                        unsigned q = 0;
                        int ti = 0;
                        if (jj < 80) {
                            ti = jj >> 4;
                            q = blk[jj - (ti << 4)];
                        } else if (jj < 120) {
                            const int jj2 = jj - 80;
                            ti = jj2 >> 3;
                            q = blk[16 + jj2 - (ti << 3)];
                        } else {
                            const int jj2 = jj - 120;
                            ti = jj2 >> 1;
                            q = blk[24 + (jj2 - (ti << 1))];
                        }
                        dst[jj] = float(s_trit[(ti << 8) + q]) * d;
                    }
                }
            } else if constexpr (IsBlock64<Type>::value) {
                // Block-64 formats (Q2_0): kBK=64 so each of the 32 lanes decodes
                // two values from the one 64-value block at k0>>6.
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 6;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 6) * kBlockBytes;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int jj = lane * 2 + j;
                    dst[jj] = decode_value_small<Type>(blk, jj);
                }
            } else if constexpr (IsBlock128<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 7;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 7) * kBlockBytes;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = lane * 4 + j;
                    if (jj < kBK) dst[jj] = decode_value_small<Type>(blk, jj);
                }
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j) dst[lane + 32 * j] = wr[lane + 32 * j];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            }
        }
        }
        // Stage 32 tokens x kBK into sx.
        {
            constexpr int kVecPerTok = kBK / 4;
            constexpr int kXVec = kBN * kVecPerTok;
            constexpr int kXIters = kXVec / 128;
            float4 xt[kXIters];
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 128;
                const int ld_tok = idx / kVecPerTok;
                const int ld_j = idx - ld_tok * kVecPerTok;
                const int gt = token_base + ld_tok;
                int src = -1;
                if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                xt[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src >= 0) {
                    const float* xp = x + std::uint64_t(src) * k + k0 + ld_j * 4;
                    xt[it] = *reinterpret_cast<const float4*>(xp);
                }
            }
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 128;
                const int ld_tok = idx / kVecPerTok;
                const int ld_j = idx - ld_tok * kVecPerTok;
                *reinterpret_cast<float4*>(sx + ld_tok * kStride + ld_j * 4) = xt[it];
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int kk = 0; kk < kBK; kk += 4) {
            float4 wv[4], xv[4];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti)
                xv[ti] = *reinterpret_cast<const float4*>(sx + (tt + 8 * ti) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                wv[ri] = *reinterpret_cast<const float4*>(sw + (tr + 16 * ri) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
        }
    }

    if (partials != nullptr) {
        float* pb = partials + ((std::uint64_t(blockIdx.z) * gridDim.y + blockIdx.y) *
                                    gridDim.x +
                                blockIdx.x) *
                                    2048ull;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti)
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                pb[(tt + 8 * ti) * 64 + (tr + 16 * ri)] = acc[ri][ti];
        return;
    }
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tt + 8 * ti;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + tr + 16 * ri;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}


// Deterministic split-K reduction for matmul_tile4s: partials[z][y][x][tok 32][row 64]
// summed in ascending z order into out, so the result never depends on block scheduling.
__launch_bounds__(128) __global__ void matmul_splitk_reduce_kernel(
    const float* __restrict__ partials, int splits, int rows, int tokens, int out_stride,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int tr = tid >> 3;
    const int tt = tid & 7;
    const int row_base = int(blockIdx.x) * 64;
    const int token_base = int(blockIdx.y) * 32;
    const float* pbase = partials +
                        (std::uint64_t(blockIdx.y) * gridDim.x + blockIdx.x) * 2048ull;
    const std::uint64_t zstride = std::uint64_t(gridDim.x) * gridDim.y * 2048ull;
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tt + 8 * ti;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + tr + 16 * ri;
            if (gr >= rows) continue;
            float sum = 0.0f;
            for (int z = 0; z < splits; ++z)
                sum += pbase[std::uint64_t(z) * zstride + (tt + 8 * ti) * 64 + (tr + 16 * ri)];
            out[std::uint64_t(gt) * out_stride + gr] = sum;
        }
    }
}


template <std::uint32_t Type>
void launch_matmul_tile4s(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                          int out_stride, float* out, hipStream_t stream,
                          const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes,
                          float* splitk_scratch = nullptr,
                          std::uint64_t splitk_floats = 0,
                          const std::uint8_t* sidecar = nullptr) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 31) / 32);
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr bool kBlk128 = IsBlock128<Type>::value;
    constexpr std::size_t stride = ((kBlk256 || kBlk128) ? 128 : 64) + 4;
    constexpr std::size_t t4s_smem = std::size_t(64 + 32) * stride * sizeof(float);
    constexpr int kBK = (kBlk256 || kBlk128) ? 128 : 64;
    // Split-K fills the card when the row/token grid alone leaves most CUs idle
    // (skinny weight matrices at short token counts). The reduction order is fixed.
    unsigned split = 1;
    if (splitk_scratch != nullptr && k >= 1024) {
        const unsigned blocks = gx * gy;
        if (blocks < static_cast<unsigned>(g_device_compute_units)) {
            const unsigned cu = static_cast<unsigned>(g_device_compute_units);
            split = blocks * 8 <= cu ? 8 : blocks * 4 <= cu ? 4 : blocks * 2 <= cu ? 2 : 1;
            const int ksteps = (k + kBK - 1) / kBK;
            while (split > 1 && ksteps < int(split) * 2) split >>= 1;
            if (splitk_floats < std::uint64_t(split) * blocks * 2048ull) split = 1;
        }
    }
    const int ksteps = (k + kBK - 1) / kBK;
    const int split_ksteps =
        split > 1 ? (ksteps + int(split) - 1) / int(split) : 0;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile4s_kernel", gx, gy, split, 128, 1, 1, static_cast<unsigned>(t4s_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile4s_kernel<Type><<<dim3(gx, gy, split), 128, t4s_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end,
        split_ksteps, split > 1 ? splitk_scratch : nullptr, sidecar);
    ::rocminfer::detail::trace_end_kernel();
    if (split > 1) {
        auto ts2 = ::rocminfer::detail::trace_begin_kernel(
            "matmul_splitk_reduce_kernel", gx, gy, 1, 128, 1, 1, 0,
            std::uint64_t(split) * gx * gy * 2048ull * 4ull, out_bytes);
        matmul_splitk_reduce_kernel<<<dim3(gx, gy, 1), 128, 0, stream>>>(
            splitk_scratch, int(split), rows, tokens, out_stride, out, ts2.slot, ts2.block_end);
        ::rocminfer::detail::trace_end_kernel();
    }
}


template <std::uint32_t Type>
void launch_matmul_tile2(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                         int out_stride, float* out, hipStream_t stream,
                         const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    constexpr int kStride = tile2_bk<Type>() + 4;
    constexpr std::size_t t2_smem =
        std::size_t(kT2BM + kT2BN) * kStride * sizeof(float);
    if (tokens <= 16) {
        constexpr int TOKS = 16;
        const unsigned gx = static_cast<unsigned>((rows + kT2BM - 1) / kT2BM);
        const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "matmul_tile2_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(t2_smem),
            wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
        matmul_tile2_kernel<Type, TOKS><<<dim3(gx, gy, 1), 256, t2_smem, stream>>>(
            wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        return;
    }
    constexpr int TOKS = 32;
    const unsigned gx = static_cast<unsigned>((rows + kT2BM - 1) / kT2BM);
    const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile2_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(t2_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile2_kernel<Type, TOKS><<<dim3(gx, gy, 1), 256, t2_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


template <std::uint32_t Type, int RW>
void launch_matmul_decode_multirow(const std::uint8_t* wb, int rows, int k, const float* x,
                                   int out_stride, float* out, hipStream_t stream,
                                   std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = static_cast<unsigned>((rows + 8 * RW - 1) / (8 * RW));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_decode_multirow_kernel", grid, 1, 1, 256, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_decode_multirow_kernel<Type, RW><<<grid, 256, 0, stream>>>(
        wb, rows, k, x, out_stride, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <std::uint32_t Type, int NT, int SK>
void launch_matmul_decode(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                          int token0, int out_stride, float* out, hipStream_t stream,
                          const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 7) / 8)
                                   : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_decode_kernel", grid, 1, 1, block, 1, 1, 0, wbytes + std::uint64_t(k) * 4ull,
        out_bytes);
    matmul_decode_kernel<Type, NT, SK><<<grid, block, 0, stream>>>(
        wb, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


/**
 * @brief Quant types eligible for the multi-row/multi-token block-256 decode kernel.
 *
 * Restricted to the low-bit IQ/K types whose per-weight decode cost dominates their
 * effective bandwidth; Q4_K/Q5_K/Q6_K keep their tuned decode paths.
 */
template <std::uint32_t Type> struct MultirowNTType { static constexpr bool value = false; };


template <> struct MultirowNTType<kIQ2_XXS> { static constexpr bool value = true; };


template <> struct MultirowNTType<kIQ2_XS> { static constexpr bool value = true; };


template <> struct MultirowNTType<kIQ1_S> { static constexpr bool value = true; };


template <> struct MultirowNTType<kIQ2_S> { static constexpr bool value = true; };


template <> struct MultirowNTType<kIQ3_S> { static constexpr bool value = true; };


template <> struct MultirowNTType<kIQ3_XXS> { static constexpr bool value = true; };


template <> struct MultirowNTType<kIQ4_XS> { static constexpr bool value = true; };


template <> struct MultirowNTType<kQ2_K> { static constexpr bool value = true; };


template <> struct MultirowNTType<kQ3_K> { static constexpr bool value = true; };


/**
 * @brief Launch the multi-row/multi-token block-256 decode kernel.
 *
 * @param wb        Weight base pointer.
 * @param rows      Number of output rows.
 * @param k         Inner dimension.
 * @param x         Activation rows.
 * @param tokens    Total activation rows.
 * @param token0    First token index for this launch.
 * @param out_stride Output row stride.
 * @param out       Output buffer.
 * @param stream    HIP stream.
 * @param x_row_ids Optional token remap table.
 * @param wbytes    Weight bytes for tracing.
 * @param out_bytes Output bytes for tracing.
 */
template <std::uint32_t Type, int RW, int NT>
void launch_matmul_decode_multirow_nt(const std::uint8_t* wb, int rows, int k, const float* x,
                                        int tokens, int token0, int out_stride, float* out,
                                        hipStream_t stream, const int* x_row_ids,
                                        std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = static_cast<unsigned>((rows + 8 * RW - 1) / (8 * RW));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_decode_multirow_nt_kernel", grid, 1, 1, 256, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_decode_multirow_nt_kernel<Type, RW, NT><<<grid, 256, 0, stream>>>(
        wb, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <std::uint32_t Type>
void launch_matmul_tile(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                        int out_stride, float* out, hipStream_t stream, const int* x_row_ids,
                        std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    const unsigned gy = static_cast<unsigned>((tokens + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes * gy + std::uint64_t(k) * 4ull,
        out_bytes);
    matmul_tile_kernel<Type><<<dim3(gx, gy, 1), 256, 0, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}


template <std::uint32_t Type>
void launch_matmul_type(const void* w, int rows, int k, const float* x, int tokens,
                        int out_stride, float* out, hipStream_t stream,
                        const int* x_row_ids, float* splitk_scratch = nullptr,
                        std::uint64_t splitk_floats = 0,
                        const std::uint8_t* sidecar = nullptr) {
    const auto* wb = static_cast<const std::uint8_t*>(w);
    // ── WIRED: ExaGEMM bitpacked register GEMV (arXiv:2607.14622) ────────
    // When ROCMINFER_RDNA2_EXAGEMM=1 and the weight matrix fits in registers,
    // route to the in-register 2-bit GEMV kernel (no LDS for weights).
    // This requires weights in 2-bit packed format (16 weights per uint32).
    // The weight format is selected by the FORGE/DropByDrop/BITCOS policies.
    // Type code 200 = 2-bit packed (custom type for ExaGEMM).
    const auto& denv = ops_dispatch_env();
    if (denv.exagemm && tokens <= 8 &&
        rows >= 16 && (rows % 16) == 0 && (k % 16) == 0 && x_row_ids == nullptr &&
        Type == 200 /* kBitpacked2 */) {
        launch_bitpacked_gemv_2bit(reinterpret_cast<const std::uint32_t*>(wb),
            nullptr, x, rows, k, tokens, out, stream);
        return;
    }
    // ── WIRED: CascadeLUT ternary LUT GEMV (arXiv:2608.00720) ────────────
    // When ROCMINFER_RDNA2_CASCADE_LUT=1 and weights are ternary-packed,
    // route to the LUT-based GEMV kernel.
    // Type code 201 = ternary packed (custom type for CascadeLUT/BITCOS).
    if (denv.cascade_lut && tokens <= 8 &&
        (k % 4) == 0 && x_row_ids == nullptr &&
        Type == 201 /* kTernary */) {
        launch_ternary_lut_gemv(wb, x, rows, k, tokens, out, stream);
        return;
    }
    std::uint64_t row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        row_bytes = std::uint64_t(k / 256) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        row_bytes = std::uint64_t(k / 32) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        row_bytes = std::uint64_t(k / 64) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        row_bytes = std::uint64_t(k / 128) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        row_bytes = std::uint64_t(k / 64) * 36;
    else
        row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes;
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    if constexpr (IsBlock256<Type>::value && MultirowNTType<Type>::value) {
        if (tokens >= 1 && tokens <= 8 && x_row_ids == nullptr && (k & 255) == 0 &&
            rows >= 16 && !denv.no_multirow_nt) {
            int t0 = 0;
            while (t0 < tokens) {
                const int rem = tokens - t0;
                const int nt = rem <= 1 ? 1 : rem <= 2 ? 2 : rem <= 4 ? 4 : rem <= 6 ? 6 : 8;
                switch (nt) {
                case 8: launch_matmul_decode_multirow_nt<Type, 2, 8>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 6: launch_matmul_decode_multirow_nt<Type, 2, 6>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 4: launch_matmul_decode_multirow_nt<Type, 2, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 2: launch_matmul_decode_multirow_nt<Type, 2, 2>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                default: launch_matmul_decode_multirow_nt<Type, 2, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                }
                t0 += nt;
            }
            return;
        }
    }
    if constexpr (Type == kQ5_K || Type == kQ6_K) {
        if (tokens == 1 && x_row_ids == nullptr && (k & 255) == 0) {
            if constexpr (Type == kQ5_K) {
                if (k == 2816 && rows == 4096) {
                    launch_matmul_decode_multirow<Type, 2>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
                if (k == 2816 && rows >= 16384) {
                    launch_matmul_decode_multirow<Type, 3>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
            } else if constexpr (Type == kQ6_K) {
                if (k == 2816 && rows == 2048) {
                    launch_matmul_decode_multirow<Type, 2>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
                if (k == 8192 && rows == 2816) {
                    launch_matmul_decode_multirow<Type, 3>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
            }
        }
    }
    // NOTE (measured negative, 2026-12-26): extending matmul_decode_multirow_kernel to Q4_K
    // single-token decode made qwen35 dense slower (decode 48.8 -> 43.8 tok/s, prefill 142.3 ->
    // 142.2, identical output ids). Q4_K's decode bottleneck is not row reuse, so the multirow
    // path stays restricted to Q5_K/Q6_K.
    auto launch_decode_range = [&](int start, int end) {
        int t0 = start;
        while (t0 < end && t0 < tokens) {
            const int rem = std::min(tokens, end) - t0;
            // Round the chunk up to the next kernel width: inactive lanes are masked out
            // inside the kernel, so a 3/5/6/7-token batch still runs one weight pass instead
            // of splitting into multiple passes that each re-read the whole matrix.
            const int nt = rem <= 1 ? 1 : rem <= 2 ? 2 : rem <= 4 ? 4
                          : rem <= 6 ? 6 : 8;
            const bool split = rows < 1024;
            if (split) {
                switch (nt) {
                case 8: launch_matmul_decode<Type, 8, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 6: launch_matmul_decode<Type, 6, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 4: launch_matmul_decode<Type, 4, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 2: launch_matmul_decode<Type, 2, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                default: launch_matmul_decode<Type, 1, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                }
            } else {
                switch (nt) {
                case 8: launch_matmul_decode<Type, 8, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 6: launch_matmul_decode<Type, 6, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 4: launch_matmul_decode<Type, 4, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 2: launch_matmul_decode<Type, 2, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                default: launch_matmul_decode<Type, 1, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                }
            }
            t0 += nt;
        }
    };
    // Shape-aware small-M guard: on gfx1031 the tiled prefill kernels lose to the
    // multi-token decode range when the prompt is short or the row count is small,
    // because their workgroup grid under-fills the 40 CUs. Measured in
    // build/rocminfer_bench_matmul_dispatch.exe (rows 512/4096, k=2048):
    //   MXFP4 M=12 rows=512: decode 0.021 ms vs tile4s 0.168 ms
    //   MXFP4 M=12 rows=4096: decode 0.118 ms vs tile4s 0.238 ms
    //   Q8_0  M=12 rows=512: decode 0.019 ms vs tile4s 0.110 ms
    //   Q4_K  M=12 rows=512: decode 0.019 ms vs f16 tile 0.087 ms
    //   MXFP4 M=28 rows=512: decode 0.045 ms vs f16 tile 0.075 ms
    //   MXFP4 M=64 rows=4096: f16 tile 0.258 ms vs decode 0.563 ms
    // Decode wins for M <= 16 everywhere and for M <= 32 with rows <= 1024. Dense
    // types keep their own route. PREFILL_TILE and MXFP4_PREFILL=1 remain explicit
    // overrides for controlled experiments.
    if constexpr (Tile2Supported<Type>::value && !IsDense<Type>::value) {
        const bool has_shape_mode = denv.prefill_tile != PrefillTileMode::None;
        bool forced_f16 = false;
        if constexpr (Type == kMXFP4) {
            forced_f16 = denv.mxfp4_prefill == 1;
        }
        if (!has_shape_mode && !forced_f16 &&
            (tokens <= 16 || (tokens <= 32 && rows <= 1024) ||
             (tokens <= 64 && rows <= 512))) {
            launch_decode_range(0, tokens);
            return;
        }
    }
    if constexpr (Type == kF32) {
        if (tokens == 1 && x_row_ids == nullptr && rows <= 512) {
            const unsigned block = rows <= 128 ? 256u : 128u;
            launch_matmul_f32_rowblock(wb, rows, k, x, out, stream, wbytes, out_bytes, block);
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if constexpr (Type == kQ5_1) {
        if (tokens == 1 && x_row_ids == nullptr && (k & 31) == 0 && k <= 512) {
            launch_matmul_q51_short(wb, rows, k, x, out, stream, wbytes, out_bytes);
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if constexpr (IsDense<Type>::value) {
        if (rows <= 8 && tokens > 8) {
            launch_matmul_smallrow<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                         x_row_ids, wbytes, out_bytes);
            return;
        }
        // Dense F32/F16/BF16 prefill: use the 128-wide FP16-operand V_DOT2_F32_F16 tile
        // (same kernel as block-256 prefill). k must be a multiple of 128.
        if (tokens > 8 && (k & 127) == 0 && !denv.no_f16_dot2) {
            launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                stream, x_row_ids, wbytes, out_bytes);
            return;
        }
    }
    if constexpr (Tile2Supported<Type>::value) {
        if constexpr (IsBlock32<Type>::value) {
            // Block-32 dispatch is explicit here because Tile2Supported includes IsBlock32;
            // this is the only block-32 route. matmul_tile4s uses kBK=64 for block-32 types
            // and has no K tail, so K % 64 != 0 (e.g. k=96) must use the decode range.
            if (tokens <= 8 || x_row_ids != nullptr || (k & 63) != 0) {
                launch_decode_range(0, tokens);
            } else {
                const PrefillTileMode tile_mode = denv.prefill_tile;
                const bool force_decode = tile_mode == PrefillTileMode::Decode;
                const bool force_tile4s = tile_mode == PrefillTileMode::Tile4s;
                const bool force_f16_tile = tile_mode == PrefillTileMode::Tile64x128 ||
                                            tile_mode == PrefillTileMode::Mxfp4;
                if (force_decode) {
                    launch_decode_range(0, tokens);
                } else {
                    bool use_f16_tile = false;
                    if ((k & 127) == 0 && !denv.no_f16_dot2) {
                        if (force_f16_tile) {
                            use_f16_tile = true;
                        } else {
                            // Shape-aware default for every block-32 format: the tiled prefill
                            // tile wins once M >= 17 (small-M decode is handled by the shared
                            // guard above), and on small-N prompts at larger M. MXFP4_PREFILL=0
                            // disables this tile; PREFILL_TILE forces a specific route.
                            bool default_select = true;
                            if constexpr (Type == kMXFP4) {
                                if (denv.mxfp4_prefill == 0) {
                                    default_select = false;
                                } else if (denv.mxfp4_prefill == 1) {
                                    default_select = true;
                                }
                            }
                            use_f16_tile = !force_tile4s && default_select;
                        }
                    }
                    if (use_f16_tile) {
                        // MXFP4 multi-token prefill candidate: 64-row x TOKS-token
                        // FP16-operand / FP32-accumulate tile with native block-32 E8M0
                        // decoding into LDS, reusing decoded weights across all tokens.
                        launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride,
                                                            out, stream, nullptr, wbytes,
                                                            out_bytes);
                    } else {
                        launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                   stream, nullptr, wbytes, out_bytes,
                                                   splitk_scratch, splitk_floats);
                    }
                }
            }
        } else {
        // Prefill dispatch: block-256 formats with wide prompts use the 32x128 tile (halves
        // repeated weight decode), medium/wide prompts use the 128-thread 64x64 tile, and
        // narrow prompts / short tails use the 32-token tile or the lane=K decode kernel.
        constexpr int kAlign = IsBlock256<Type>::value ? 256 : 32;
        const unsigned blocks8 =
            static_cast<unsigned>((rows + 63) / 64) * static_cast<unsigned>((tokens + 63) / 64);
        if constexpr (IsBlock256<Type>::value) {
            // The Muse-specific 128x64 GEMM is opt-in while its resource profile is being
            // established. It is only useful once the token tile is substantially populated;
            // short prompts retain the tuned 16/32-token routes below.
            if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                          Type == kIQ1_S || Type == kIQ3_S || Type == kIQ2_S ||
                          Type == kIQ4_XS || Type == kIQ1_M) {
                if (tokens >= 64 && denv.muse_gemm_128x64) {
                    launch_matmul_muse_128x64<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                    stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
            }
            // Diagnostic/per-family tuning override for block-256 prefill kernel selection.
            // Only affects prefill batches (tokens >= 9); output must remain identical.
            const PrefillTileMode tile_mode = denv.prefill_tile;
            if (tile_mode != PrefillTileMode::None && tokens >= 9) {
                if (tile_mode == PrefillTileMode::Decode) {
                    launch_decode_range(0, tokens);
                    return;
                }
                if (tile_mode == PrefillTileMode::Tile32x128) {
                    launch_matmul_tile32x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                    stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (tile_mode == PrefillTileMode::Tile8_128) {
                    launch_matmul_tile8_128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                   stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (tile_mode == PrefillTileMode::Tile64x128) {
                    if (!denv.no_f16_dot2)
                        launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride,
                                                            out, stream, x_row_ids, wbytes,
                                                            out_bytes);
                    else
                        launch_matmul_tile64x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                        stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (tile_mode == PrefillTileMode::Tile2) {
                    launch_matmul_tile2<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                               x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (tile_mode == PrefillTileMode::Tile4s) {
                    launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                                x_row_ids, wbytes, out_bytes, splitk_scratch,
                                                splitk_floats);
                    return;
                }
            }
        }
        if (tokens <= 8 || (k & (kAlign - 1)) != 0) {
            launch_decode_range(0, tokens);
        } else if (IsBlock256<Type>::value && !denv.no_f16_dot2) {
            // FP16-operand V_DOT2_F32_F16 tile for every block-256 prefill shape; TOKS is
            // chosen from the prompt length (16/32/64/128 tokens).
            if constexpr (IsBlock256<Type>::value)
                launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                     stream, x_row_ids, wbytes, out_bytes);
        } else if (IsBlock256<Type>::value && tokens >= 128) {
            if constexpr (IsBlock256<Type>::value) {
                const unsigned blocks64 =
                    static_cast<unsigned>((rows + 63) / 64) *
                    static_cast<unsigned>((tokens + 127) / 128);
                if (blocks64 >= static_cast<unsigned>(g_device_compute_units)) {
                    if (!denv.no_f16_dot2)
                        launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride,
                                                            out, stream, x_row_ids, wbytes,
                                                            out_bytes);
                    else
                        launch_matmul_tile64x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                        stream, x_row_ids, wbytes, out_bytes);
                } else
                    launch_matmul_tile32x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                    stream, x_row_ids, wbytes, out_bytes);
            }
        } else if (IsBlock256<Type>::value && tokens >= 56 && rows < 2048) {
            if constexpr (IsBlock256<Type>::value)
                launch_matmul_tile32x128<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                               x_row_ids, wbytes, out_bytes);
        } else if (tokens >= 33 &&
                   (rows >= 2048 || (tokens >= 64 && blocks8 >= 24))) {
            launch_matmul_tile8_128<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                          x_row_ids, wbytes, out_bytes);
        } else if (IsBlock256<Type>::value && tokens >= 9 && tokens <= 32 &&
                   !denv.no_tile2_prefill) {
            // Short-prompt (9..32 token) block-256 prefill: tile2 passed the CPU oracle for
            // Q4_K/Q5_K/Q6_K (tests/ops/test_matmul_oracles.cpp) and measured 116.4 ->
            // 141.2 tok/s on Qwen3.5-9B p28 with identical greedy IDs.
            // Set ROCMINFER_RDNA2_NO_TILE2_PREFILL=1 to force the previous tile4s route.
            launch_matmul_tile2<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                      x_row_ids, wbytes, out_bytes);
        } else {
            // matmul_tile4s uses kBK=64 for dense/block-32 types and has no K tail.
            if ((k & 63) != 0) {
                launch_decode_range(0, tokens);
            } else {
                const int full = tokens / 32;
                const int rem = tokens - full * 32;
                if (rem >= 25) {
                    launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                               x_row_ids, wbytes, out_bytes, splitk_scratch,
                                               splitk_floats);
                } else {
                    if (full > 0) {
                        const int tn = full * 32;
                        launch_matmul_tile4s<Type>(wb, rows, k, x, tn, out_stride, out, stream,
                                                   x_row_ids, wbytes, out_bytes, splitk_scratch,
                                                   splitk_floats);
                    }
                    if (rem > 0) launch_decode_range(full * 32, tokens);
                }
            }
        }
        }  // !IsBlock32 (block-256 / dense chain)
    } else if constexpr (IsBlock64<Type>::value || IsBlock128<Type>::value) {
        if (tokens >= 9 && x_row_ids == nullptr && (k & 127) == 0) {
            if constexpr (Type == kPTQ1_0) {
                if (sidecar == nullptr && !ops_dispatch_env().no_sidecar) {
                    sidecar = get_or_build_ptq1_sidecar(wb, rows, k, stream);
                }
            }
            launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                       x_row_ids, wbytes, out_bytes, splitk_scratch,
                                       splitk_floats, sidecar);
        } else {
            launch_decode_range(0, tokens);
        }
    } else if (tokens <= 8) {
        launch_decode_range(0, tokens);
    } else if (x_row_ids == nullptr) {
        // Tile kernel always evaluates a 32-lane token group. Use it for full 32-token groups;
        // tails use the lane=K decode kernels (one padded pass per <=8-token chunk).
        int t0 = 0;
        while (tokens - t0 >= 32) {
            launch_matmul_tile<Type>(wb, rows, k, x + std::uint64_t(t0) * k, 32, out_stride,
                                     out + std::uint64_t(t0) * out_stride, stream, nullptr,
                                     wbytes, std::uint64_t(32) * rows * 4ull);
            t0 += 32;
        }
        const int rem = tokens - t0;
        if (rem > 0 && rem <= 24) {
            const int saved_tokens = tokens;
            int t = t0;
            while (t < saved_tokens) {
                const int left = saved_tokens - t;
                const int nt = left <= 1 ? 1 : left <= 2 ? 2 : left <= 4 ? 4
                               : left <= 6 ? 6 : 8;
                const bool split = rows < 1024;
                if (split) {
                    switch (nt) {
                    case 8: launch_matmul_decode<Type, 8, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 6: launch_matmul_decode<Type, 6, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 4: launch_matmul_decode<Type, 4, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 2: launch_matmul_decode<Type, 2, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    default: launch_matmul_decode<Type, 1, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    }
                } else {
                    switch (nt) {
                    case 8: launch_matmul_decode<Type, 8, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 6: launch_matmul_decode<Type, 6, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 4: launch_matmul_decode<Type, 4, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 2: launch_matmul_decode<Type, 2, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    default: launch_matmul_decode<Type, 1, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    }
                }
                t += nt;
            }
        } else if (rem > 0) {
            launch_matmul_tile<Type>(wb, rows, k, x + std::uint64_t(t0) * k, rem, out_stride,
                                     out + std::uint64_t(t0) * out_stride, stream, nullptr,
                                     wbytes, std::uint64_t(rem) * rows * 4ull);
        }
    } else {
        launch_matmul_tile<Type>(wb, rows, k, x, tokens, out_stride, out, stream, x_row_ids,
                                 wbytes, out_bytes);
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int NT>
__launch_bounds__(128) __global__ void mla_v_q4k_batched_kernel(
    const std::uint8_t* __restrict__ kv_b, int heads, int vdim, int kv_rank, int tokens,
    int token0, const float* __restrict__ latent, float* __restrict__ out, int out_stride,
    int head_rows, int row_offset, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float s_part[4][NT];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x);
    const int head = int(blockIdx.y);
    if (row >= vdim || head >= heads) return;
    const int blocks = kv_rank >> 8;
    const std::uint8_t* wrow =
        kv_b + std::uint64_t(head * head_rows + row_offset + row) *
                   (std::uint64_t(blocks) * 144ull);
    const float* xbase = latent + (std::uint64_t(head) * tokens + token0) * kv_rank;
    bool active[NT];
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        active[t] = token0 + t < tokens;
        acc[t] = 0.0f;
    }
    for (int b = warp; b < blocks; b += 4) {
        float v[8];
        int idx[8];
        decode256<kQ4_K>(wrow + std::uint64_t(b) * 144ull, lane, v, idx);
        const int kbase = b * 256;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!active[t]) continue;
            float xv[8];
            load_x8<kQ4_K>(xbase + std::uint64_t(t) * kv_rank + kbase, lane, xv);
            const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
            const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
            const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
            const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
            acc[t] += (s0 + s1) + (s2 + s3);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float sum = warp_sum_32(acc[t]);
        if (lane == 0) s_part[warp][t] = sum;
    }
    __syncthreads();
    if (tid < NT && active[tid]) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) sum += s_part[w][tid];
        out[std::uint64_t(token0 + tid) * out_stride + head * vdim + row] = sum;
    }
}


// ---------------------------------------------------------------------------
// Row dequantization (embeddings / PLE / small tensors)
// ---------------------------------------------------------------------------
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void dequant_rows_kernel(const std::uint8_t* __restrict__ src,
                                                           int rows, int row_elems,
                                                           float* __restrict__ out,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 8;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int b = warp; b < blocks; b += 8) {
            float v[8];
            int idx[8];
            decode256<Type>(srow + b * kBlockBytes, lane, v, idx);
#pragma unroll
            for (int j = 0; j < 8; ++j) orow[b * 256 + idx[j]] = v[j];
        }
    } else if constexpr (IsBlock64<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 6;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 64; ++j)
                orow[b * 64 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock128<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 7;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 128; ++j)
                orow[b * 128 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int base = warp * 32; base < blocks; base += 8 * 32) {
            const int bi = base + lane;
            if (bi < blocks) {
                float v[32];
                decode32<Type>(srow + bi * kBlockBytes, v);
#pragma unroll
                for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        const int halves = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * (row_elems >> 6) * 36;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int bi = tid; bi < halves; bi += 256) {
            float v[32];
            decode_nvfp4_half(srow + std::uint64_t(bi >> 1) * 36, bi & 1, v);
#pragma unroll
            for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
        }
    } else {
        const std::uint8_t* srow = src + std::uint64_t(row) * row_elems * BlockBytes<Type>::value;
        float* orow = out + std::uint64_t(row) * row_elems;
        if constexpr (Type == kF32) {
            const float* f = reinterpret_cast<const float*>(srow);
            for (int i = tid; i < row_elems; i += 256) orow[i] = f[i];
        } else if constexpr (Type == kF16) {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = fp16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        } else {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = bf16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        }
    }
}


// Copy one row of a device tensor selected by a device-resident row id (used by the
// device-chained Gemma 4 decode path so the next token stays on the device between syncs).
__launch_bounds__(256) __global__ void copy_row_by_id_kernel(
    const std::uint8_t* __restrict__ src, const int* __restrict__ row_id_dev, int rows_total,
    std::uint64_t row_bytes, std::uint8_t* __restrict__ dst,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    int row = *row_id_dev;
    if (row < 0 || row >= rows_total) row = 0;
    const std::uint8_t* s = src + std::uint64_t(row) * row_bytes;
    const int tid = int(threadIdx.x);
    for (std::uint64_t i = tid; i < row_bytes; i += 256) dst[i] = s[i];
}


template <std::uint32_t Type>
__launch_bounds__(256) __global__ void gather_dequant_rows_kernel(
    const std::uint8_t* __restrict__ src, const int* __restrict__ row_ids,
    int rows_total, int count, int row_elems,
    float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int out_row = int(blockIdx.x);
    if (out_row >= count) return;
    int row = row_ids[out_row];
    if (row < 0 || row >= rows_total) row = 0;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 8;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int b = warp; b < blocks; b += 8) {
            float v[8]; int idx[8];
            decode256<Type>(srow + b * kBlockBytes, lane, v, idx);
#pragma unroll
            for (int j = 0; j < 8; ++j) orow[b * 256 + idx[j]] = v[j];
        }
    } else if constexpr (IsBlock64<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 6;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 64; ++j) orow[b * 64 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock128<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 7;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 128; ++j) orow[b * 128 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int base = warp * 32; base < blocks; base += 8 * 32) {
            const int bi = base + lane;
            if (bi < blocks) {
                float v[32]; decode32<Type>(srow + bi * kBlockBytes, v);
#pragma unroll
                for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        const int halves = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * (row_elems >> 6) * 36;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int bi = tid; bi < halves; bi += 256) {
            float v[32]; decode_nvfp4_half(srow + std::uint64_t(bi >> 1) * 36, bi & 1, v);
#pragma unroll
            for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
        }
    } else {
        const std::uint8_t* srow = src + std::uint64_t(row) * row_elems * BlockBytes<Type>::value;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        if constexpr (Type == kF32) {
            const float* f = reinterpret_cast<const float*>(srow);
            for (int i = tid; i < row_elems; i += 256) orow[i] = f[i];
        } else if constexpr (Type == kF16) {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = fp16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        } else {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = bf16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        }
    }
}


template <std::uint32_t Type>
inline std::uint64_t traced_stored_row_bytes(int elems) {
    if constexpr (IsBlock256<Type>::value)
        return std::uint64_t(elems >> 8) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        return std::uint64_t(elems >> 5) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        return std::uint64_t(elems >> 6) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        return std::uint64_t(elems >> 7) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        return std::uint64_t(elems >> 6) * 36ull;
    else
        return std::uint64_t(elems) * BlockBytes<Type>::value;
}


template <std::uint32_t Type>
void launch_gather_dequant_rows(const void* src, const int* row_ids_dev, int rows_total, int count, int row_elems, float* out,
                         hipStream_t stream) {
    if (count <= 0) return;
    const unsigned grid = static_cast<unsigned>(count);
    const std::uint64_t wrow = traced_stored_row_bytes<Type>(row_elems);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gather_dequant_rows_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(count) * wrow,
        std::uint64_t(count) * std::uint64_t(row_elems) * 4ull);
    gather_dequant_rows_kernel<Type><<<grid, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), row_ids_dev, rows_total, count, row_elems, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <std::uint32_t Type>
void launch_dequant_rows(const void* src, int rows, int row_elems, float* out,
                         hipStream_t stream) {
    if (rows <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    const std::uint64_t wrow = traced_stored_row_bytes<Type>(row_elems);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "dequant_rows_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * wrow,
        std::uint64_t(rows) * std::uint64_t(row_elems) * 4ull);
    dequant_rows_kernel<Type><<<grid, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), rows, row_elems, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void rmsnorm_kernel(const float* __restrict__ x,
                                                      const float* __restrict__ weight,
                                                      float eps, int tokens, int width,
                                                      float* __restrict__ out, int row_stride,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256) out[base + i] = x[base + i] * inv * weight[i];
}


template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight, float eps, int tokens,
    int width, float* __restrict__ out, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = vals[j] * inv * weight[i];
    }
}


template <int R>
__launch_bounds__(32) __global__ void rmsnorm_heads_kernel_fixed(
    float* __restrict__ x, const float* __restrict__ weight, float eps, int tokens,
    int heads, int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    float* ptr = x + (std::uint64_t(token) * heads + head) * head_dim;
    float vals[R];
#pragma unroll
    for (int r = 0; r < R; ++r) vals[r] = ptr[lane + 32 * r];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) sum = fmaf(vals[r], vals[r], sum);
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum / float(head_dim) + eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        ptr[d] = vals[r] * inv * weight[d];
    }
}


template <int R>
__launch_bounds__(32) __global__ void rmsnorm_qkv_heads_kernel_fixed(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight, float eps,
    int tokens, int q_heads, int kv_heads, int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int total_heads = q_heads + 2 * kv_heads;
    const int token = block / total_heads;
    const int hh = block - token * total_heads;
    if (token >= tokens) return;
    float* ptr = nullptr;
    const float* weight = nullptr;
    if (hh < q_heads) {
        ptr = q + (std::uint64_t(token) * q_heads + hh) * head_dim;
        weight = q_weight;
    } else if (hh < q_heads + kv_heads) {
        const int h = hh - q_heads;
        ptr = k + (std::uint64_t(token) * kv_heads + h) * head_dim;
        weight = k_weight;
    } else {
        const int h = hh - q_heads - kv_heads;
        ptr = v + (std::uint64_t(token) * kv_heads + h) * head_dim;
    }
    const int lane = int(threadIdx.x);
    float vals[R];
#pragma unroll
    for (int r = 0; r < R; ++r) vals[r] = ptr[lane + 32 * r];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) sum = fmaf(vals[r], vals[r], sum);
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum / float(head_dim) + eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        ptr[d] = weight != nullptr ? vals[r] * inv * weight[d] : vals[r] * inv;
    }
}


template <int ITERS>
__launch_bounds__(256) __global__ void gemma4_post_norms_kernel_fixed(
    const float* __restrict__ x0, const float* __restrict__ w0,
    const float* __restrict__ x1, const float* __restrict__ w1,
    const float* __restrict__ wpost, float eps, float layer_scale, int tokens, int width,
    float* __restrict__ residual, const float* __restrict__ next_weight,
    float* __restrict__ next_norm, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * width;
    float v0[ITERS];
    float v1[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) v0[j] = x0[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(v0[j], v0[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv0 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        v0[j] = v0[j] * inv0 * w0[i];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITERS; ++j) v1[j] = x1[base + tid + 256 * j];
    sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(v1[j], v1[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv1 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        v1[j] = v1[j] * inv1 * w1[i];
        v0[j] = v0[j] + v1[j];
        sum = fmaf(v0[j], v0[j], sum);
    }
    sum = warp_sum_32(sum);
    __syncthreads();
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv2 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    const bool do_next = next_weight != nullptr && next_norm != nullptr;
    float sum2 = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        const float proj = v0[j] * inv2 * wpost[i];
        const float yv = (residual[base + i] + proj) * layer_scale;
        residual[base + i] = yv;
        if (do_next) {
            v0[j] = yv;
            sum2 = fmaf(yv, yv, sum2);
        }
    }
    if (do_next) {
        sum2 = warp_sum_32(sum2);
        __syncthreads();
        if (lane == 0) warp_sums[warp] = sum2;
        __syncthreads();
        if (warp == 0) {
            const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
            const float total = warp_sum_32(sv);
            if (lane == 0) warp_sums[0] = total;
        }
        __syncthreads();
        const float inv3 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const int i = tid + 256 * j;
            next_norm[base + i] = v0[j] * inv3 * next_weight[i];
        }
    }
}


// Fused MoE pre-norm (RMSNorm over 256*ITERS) + int8 per-32 quantization of the normed
// row. Each warp owns one 32-value quantization block per ITERS iteration (lane l holds
// element warp*32 + l), so the max/sum warp reductions give the same codes and scales as
// rmsnorm_quantize_kernel_fixed + quantize_x_i8_kernel.
template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_quantize_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight, float eps, int tokens,
    int width, float* __restrict__ norm_out, std::int8_t* __restrict__ xq,
    float* __restrict__ sx, std::int32_t* __restrict__ sumq,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * width;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    // Quantize in the same 8-lane / 4-value-per-lane grouping as quantize_x_i8_kernel:
    // each group owns one 32-value block, so its 5-step shuffle reductions are efficient
    // and produce identical codes, scales and sums.
    const int blocks_per_row = width >> 5;
    const int block_local = tid >> 3; // 0..31 blocks per pass
    const int lane8 = tid & 7;        // four consecutive values per lane
    for (int b = block_local; b < blocks_per_row; b += 32) {
        const int i0 = b * 32 + lane8 * 4;
        const int idx = int(base) + i0;
        const float v0 = x[idx + 0] * inv * weight[i0 + 0];
        const float v1 = x[idx + 1] * inv * weight[i0 + 1];
        const float v2 = x[idx + 2] * inv * weight[i0 + 2];
        const float v3 = x[idx + 3] * inv * weight[i0 + 3];
        norm_out[idx + 0] = v0;
        norm_out[idx + 1] = v1;
        norm_out[idx + 2] = v2;
        norm_out[idx + 3] = v3;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float invq = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q0 = __float2int_rn(v0 * invq);
        int q1 = __float2int_rn(v1 * invq);
        int q2 = __float2int_rn(v2 * invq);
        int q3 = __float2int_rn(v3 * invq);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        xq[idx + 0] = static_cast<std::int8_t>(q0);
        xq[idx + 1] = static_cast<std::int8_t>(q1);
        xq[idx + 2] = static_cast<std::int8_t>(q2);
        xq[idx + 3] = static_cast<std::int8_t>(q3);
        int qsum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
        if (lane8 == 0) {
            const std::uint64_t meta = std::uint64_t(token) * blocks_per_row + b;
            sx[meta] = amax * (1.0f / 127.0f);
            sumq[meta] = qsum;
        }
    }
}


// Fused attention residual + FFN pre-norm: x += rmsnorm(proj, post_w), then
// norm_out = rmsnorm(x, ffn_w) with the same per-element FP32 order as the two ops.
template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_add_then_norm_kernel_fixed(
    const float* __restrict__ proj, const float* __restrict__ post_w, float eps,
    float* __restrict__ x, const float* __restrict__ ffn_w,
    float* __restrict__ norm_out, int tokens, int width,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * width;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = proj[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv1 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        const float y = x[base + i] + vals[j] * inv1 * post_w[i];
        vals[j] = y;
        x[base + i] = y;
        sum = fmaf(y, y, sum);
    }
    sum = warp_sum_32(sum);
    __syncthreads();
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv2 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        norm_out[base + i] = vals[j] * inv2 * ffn_w[i];
    }
}


template <int D>
__launch_bounds__(256) __global__ void gemma4_qkv_norm_rope_kernel(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight,
    const float* __restrict__ inv_freq, float eps, int tokens, int pos0, int q_heads,
    int kv_heads, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = D / 32;
    constexpr int kHalf = D / 2;
    constexpr int kPairs = R / 2;
    __shared__ float s_cos[kHalf];
    __shared__ float s_sin[kHalf];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    if (tid < kHalf) {
        const float angle = float(pos0 + token) * inv_freq[tid];
        s_cos[tid] = cosf(angle);
        s_sin[tid] = sinf(angle);
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_heads = q_heads + kv_heads + kv_heads;
    for (int h = warp; h < total_heads; h += 8) {
        float* ptr = nullptr;
        const float* weight = nullptr;
        bool rotate = false;
        if (h < q_heads) {
            ptr = q + (std::uint64_t(token) * q_heads + h) * D;
            weight = q_weight;
            rotate = true;
        } else if (h < q_heads + kv_heads) {
            const int kh = h - q_heads;
            ptr = k + (std::uint64_t(token) * kv_heads + kh) * D;
            weight = k_weight;
            rotate = true;
        } else {
            const int vh = h - q_heads - kv_heads;
            ptr = v + (std::uint64_t(token) * kv_heads + vh) * D;
        }
        float vals[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vals[r] = ptr[lane + 32 * r];
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) sum = fmaf(vals[r], vals[r], sum);
        sum = warp_sum_32(sum);
        const float inv = 1.0f / sqrtf(sum / float(D) + eps);
        if (weight != nullptr) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + 32 * r;
                vals[r] = vals[r] * inv * weight[d];
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) vals[r] = vals[r] * inv;
        }
        if (rotate) {
#pragma unroll
            for (int r = 0; r < kPairs; ++r) {
                const int p = lane + 32 * r;
                const float c = s_cos[p];
                const float sn = s_sin[p];
                const float x0 = vals[r];
                const float x1 = vals[r + kPairs];
                vals[r] = x0 * c - x1 * sn;
                vals[r + kPairs] = x0 * sn + x1 * c;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) ptr[lane + 32 * r] = vals[r];
    }
}


template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_scale_cols_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ col_scale, float scalar, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = ((vals[j] * inv * weight[i]) * col_scale[i]) * scalar;
    }
}


__launch_bounds__(256) __global__ void rmsnorm_scale_cols_kernel_generic(
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ col_scale, float scalar, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        out[base + i] = ((x[base + i] * inv * weight[i]) * col_scale[i]) * scalar;
}


template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_add_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight, float eps,
    float* __restrict__ residual, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        residual[base + i] += vals[j] * inv * weight[i];
    }
}


__launch_bounds__(256) __global__ void rmsnorm_add_kernel_generic(
    const float* __restrict__ x, const float* __restrict__ weight, float eps,
    float* __restrict__ residual, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        residual[base + i] += x[base + i] * inv * weight[i];
}


template <int ITERS>
__launch_bounds__(256) __global__ void add_rmsnorm_kernel_fixed(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ weight, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = base + tid + 256 * j;
        vals[j] = a[i] + b[i];
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = vals[j] * inv * weight[i];
    }
}


__launch_bounds__(256) __global__ void add_rmsnorm_kernel_generic(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ weight, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = a[base + i] + b[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        out[base + i] = (a[base + i] + b[base + i]) * inv * weight[i];
}


template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_pair_kernel_fixed(
    const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ out0,
    const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ out1,
    float eps, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const bool second = blockIdx.y != 0;
    const float* x = second ? x1 : x0;
    const float* weight = second ? w1 : w0;
    float* out = second ? out1 : out0;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = vals[j] * inv * weight[i];
    }
}


__launch_bounds__(256) __global__ void rmsnorm_pair_kernel_generic(
    const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ out0,
    const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ out1,
    float eps, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const bool second = blockIdx.y != 0;
    const float* x = second ? x1 : x0;
    const float* weight = second ? w1 : w0;
    float* out = second ? out1 : out0;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256) out[base + i] = x[base + i] * inv * weight[i];
}


__launch_bounds__(256) __global__ void add_scale_inplace_kernel(
    float* __restrict__ x, const float* __restrict__ src, std::int64_t n, float s,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) x[i] = (x[i] + src[i]) * s;
}


// DFlash encoder feature preparation: aux-major captured target hidden states -> sanitized
// per-aux RMSNorm (no weight inside norm) * aux_norm, written token-major [tokens][aux*width].
__launch_bounds__(256) __global__ void rmsnorm_aux_pack_kernel(
    const float* __restrict__ features, const float* __restrict__ aux_weights, float eps,
    int tokens, int row_stride_rows, int aux_count, int width, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int block = int(blockIdx.x);
    const int token = block / aux_count;
    const int aux = block % aux_count;
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* src = features + (std::uint64_t(aux) * row_stride_rows + token) * width;
    const float* weight = aux_weights + std::uint64_t(aux) * width;
    float* dst = out + (std::uint64_t(token) * aux_count + aux) * width;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = dflash_sanitize(src[i]);
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        dst[i] = dflash_sanitize(src[i]) * inv * weight[i];
}


__launch_bounds__(256) __global__ void copy_f32_kernel(const float* __restrict__ src,
                                                       float* __restrict__ dst, int n,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < n) dst[i] = src[i];
}


__launch_bounds__(32) __global__ void rmsnorm_heads_kernel(float* __restrict__ x,
                                                           const float* __restrict__ weight,
                                                           float eps, int tokens, int heads,
                                                           int head_dim,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    float* ptr = x + (std::uint64_t(token) * heads + head) * head_dim;
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = ptr[d];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum / float(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32)
        ptr[d] = weight != nullptr ? ptr[d] * inv * weight[d] : ptr[d] * inv;
}


// ---------------------------------------------------------------------------
// Elementwise ops
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void add_inplace_kernel(float* __restrict__ dst,
                                                          const float* __restrict__ src,
                                                          std::int64_t n,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}


__launch_bounds__(256) __global__ void silu_mul_kernel(const float* __restrict__ gate,
                                                       const float* __restrict__ up,
                                                       std::int64_t n,
                                                       float* __restrict__ out,
                                                       float gate_clamp, float up_clamp,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (gate_clamp > 0.0f) g = fminf(g, gate_clamp);
    if (up_clamp > 0.0f) u = fmaxf(-up_clamp, fminf(up_clamp, u));
    out[i] = silu_f32(g) * u;
}


// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void gelu_tanh_mul_kernel(const float* __restrict__ gate,
                                                            const float* __restrict__ up,
                                                            std::int64_t n,
                                                            float* __restrict__ out,
                                                            TraceSlot* __restrict__ trace_slot,
                                                            unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float u = up[i];
    const float g3 = g * g * g;
    const float inner = 0.7978845608028654f * (g + 0.044715f * g3);
    out[i] = 0.5f * g * (1.0f + tanhf(inner)) * u;
}


__launch_bounds__(256) __global__ void scale_inplace_kernel(float* __restrict__ x,
                                                            std::int64_t n, float s,
                                                            TraceSlot* __restrict__ trace_slot,
                                                            unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) x[i] *= s;
}


// Inner-loop regularization (arXiv:2602.14759): x = alpha * x + beta * src.
// Used to blend the looped hidden state with the saved baseline h(0) after
// each loop iteration, keeping the trajectory close to the non-looped path.
__launch_bounds__(256) __global__ void lerp_inplace_kernel(
    float* __restrict__ x, const float* __restrict__ src, std::int64_t n,
    float alpha, float beta,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) x[i] = alpha * x[i] + beta * src[i];
}


// InfiLoop-inspired convergence check (arXiv:2610.11570): computes the relative
// L1 change ||x - prev||_1 / ||prev||_1 between two hidden-state buffers and
// writes the result to *out. Used for loop early-exit: if the state barely
// changes between loops, further looping is "latent overthinking" and should
// stop. Two-pass: pass 0 computes partial sums into a scratch buffer (one
// partial per block), pass 1 reduces them. The host wrapper handles the
// two-launch orchestration.
__launch_bounds__(256) __global__ void rel_l1_change_pass0_kernel(
    const float* __restrict__ x, const float* __restrict__ prev, std::int64_t n,
    float* __restrict__ partial) {
    __shared__ float smem_num[256];
    __shared__ float smem_den[256];
    float num = 0.0f, den = 0.0f;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * 256) {
        const float d = x[i] - prev[i];
        num += fabsf(d);
        den += fabsf(prev[i]);
    }
    smem_num[threadIdx.x] = num;
    smem_den[threadIdx.x] = den;
    __syncthreads();
    if (threadIdx.x == 0) {
        float rn = 0.0f, rd = 0.0f;
        for (int k = 0; k < 256; ++k) { rn += smem_num[k]; rd += smem_den[k]; }
        partial[blockIdx.x * 2]     = rn;
        partial[blockIdx.x * 2 + 1] = rd;
    }
}


__launch_bounds__(256) __global__ void rel_l1_change_pass1_kernel(
    const float* __restrict__ partial, int n_blocks, float* __restrict__ out) {
    __shared__ float smem_num[256];
    __shared__ float smem_den[256];
    float num = 0.0f, den = 0.0f;
    for (int i = threadIdx.x; i < n_blocks; i += 256) {
        num += partial[i * 2];
        den += partial[i * 2 + 1];
    }
    smem_num[threadIdx.x] = num;
    smem_den[threadIdx.x] = den;
    __syncthreads();
    if (threadIdx.x == 0) {
        float rn = 0.0f, rd = 0.0f;
        for (int k = 0; k < 256; ++k) { rn += smem_num[k]; rd += smem_den[k]; }
        *out = (rd > 0.0f) ? (rn / rd) : 0.0f;
    }
}


__launch_bounds__(256) __global__ void scale_cols_kernel(float* __restrict__ x,
                                                         const float* __restrict__ scale,
                                                         int rows, int width,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    const std::int64_t total = std::int64_t(rows) * width;
    if (i < total) x[i] *= scale[i % width];
}


__launch_bounds__(256) __global__ void softcap_kernel(float* __restrict__ x, std::int64_t n,
                                                      float cap,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}


__launch_bounds__(256) __global__ void relu2_mul_kernel(const float* __restrict__ gate,
                                                         const float* __restrict__ up, int n,
                                                         float* __restrict__ out,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    const float g = fmaxf(gate[i], 0.0f);
    out[i] = g * g * up[i];
}


__launch_bounds__(256) __global__ void add_bias_rows_kernel(float* __restrict__ x,
                                                            const float* __restrict__ bias,
                                                            int tokens, int width,
                                                            TraceSlot* __restrict__ trace_slot,
                                                            unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int col = int(i % width);
    x[i] += bias[col];
}


__launch_bounds__(128) __global__ void attn_gate_softplus_mul_kernel(
    float* __restrict__ out, const float* __restrict__ gate, int tokens, int heads,
    int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens) return;
    const float g = gate[std::uint64_t(t) * heads + h];
    const float sp = g > 20.0f ? g : log1pf(expf(g));
    float* p = out + (std::uint64_t(t) * heads + h) * head_dim;
    for (int d = int(threadIdx.x); d < head_dim; d += 128) p[d] *= sp;
}


__launch_bounds__(128) __global__ void attn_gate_sigmoid_head_mul_kernel(
    float* __restrict__ out, const float* __restrict__ gate, int tokens, int heads,
    int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens) return;
    const float g = gate[std::uint64_t(t) * heads + h];
    const float sg = 1.0f / (1.0f + expf(-g));
    float* p = out + (std::uint64_t(t) * heads + h) * head_dim;
    for (int d = int(threadIdx.x); d < head_dim; d += 128) p[d] *= sg;
}


__launch_bounds__(256) __global__ void attn_gate_sigmoid_mul_kernel(
    float* __restrict__ out, const float* __restrict__ gate, int n,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}


__launch_bounds__(256) __global__ void gather_rows_kernel(const float* __restrict__ src,
                                                          const std::int32_t* __restrict__ ids,
                                                          int count, int width,
                                                          float* __restrict__ dst,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(count) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int row = int(i / width);
        const int col = int(i % width);
        dst[i] = src[std::uint64_t(ids[row]) * width + col];
    }
}


__launch_bounds__(256) __global__ void row_store_bf16_kernel(std::uint16_t* __restrict__ dst,
                                                              const float* __restrict__ src,
                                                              int tokens, int pos0, int width,
                                                              int max_context,
                                                              TraceSlot* __restrict__ trace_slot,
                                                              unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int col = int(i % width);
    const int t = int(i / width);
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    dst[std::uint64_t(pos) * width + col] = f32_to_bf16_rne(src[i]);
}


// One 1024-thread block per row with vectorized float4 scanning; warp reduction then a
// 32-entry shared reduction. Ties keep the lowest column index, matching the host
// left-to-right strict-greater scan. The 1024 threads and 4x unrolled loads keep a
// 248K-entry single-row argmax latency-bound far less than the old 256-thread scalar scan.
__launch_bounds__(1024) __global__ void argmax_rows_kernel(const float* __restrict__ logits,
                                                           int rows, int vocab, int valid,
                                                           std::int32_t* __restrict__ out,
                                                           float* __restrict__ prob_out,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    if (row >= rows || valid <= 0) return;
    const float* p = logits + std::uint64_t(row) * vocab;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nthreads = int(blockDim.x);
    float bv = -INFINITY;
    int bi = 0;
    if ((vocab & 3) == 0) {
        const float4* p4 = reinterpret_cast<const float4*>(p);
        const int lim = valid & ~3;
        for (int v = tid * 4; v < lim; v += nthreads * 4) {
            const float4 x = p4[v >> 2];
            if (x.x > bv || (x.x == bv && v < bi)) { bv = x.x; bi = v; }
            if (x.y > bv || (x.y == bv && v + 1 < bi)) { bv = x.y; bi = v + 1; }
            if (x.z > bv || (x.z == bv && v + 2 < bi)) { bv = x.z; bi = v + 2; }
            if (x.w > bv || (x.w == bv && v + 3 < bi)) { bv = x.w; bi = v + 3; }
        }
        for (int v = lim + tid; v < valid; v += nthreads) {
            const float x = p[v];
            if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
        }
    } else {
        for (int v = tid; v < valid; v += nthreads) {
            const float x = p[v];
            if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float top_v;
    __shared__ float sw[32];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float fv = sv[lane];
        int fi = si[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(fv, off, 32);
            const int oi = __shfl_xor(fi, off, 32);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            out[row] = fi;
            top_v = fv;
        }
    }
    if (prob_out == nullptr) return;
    __syncthreads();
    const float tv = top_v;
    float sum = 0.0f;
    for (int v = tid; v < valid; v += nthreads) sum += expf(p[v] - tv);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float fs = sw[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) fs += __shfl_xor(fs, off, 32);
        if (lane == 0) prob_out[row] = fs > 0.0f ? 1.0f / fs : 0.0f;
    }
}


// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------
void set_device_compute_units(int compute_units) {
    if (compute_units > 0) g_device_compute_units = compute_units;
}


int device_compute_units() { return g_device_compute_units; }


void refresh_dispatch_env() {
    mutable_ops_dispatch_env() = load_ops_dispatch_env();
}


void matmul_f32(std::uint32_t type, const void* w_dev, int rows, int k, const float* x,
                int tokens, int out_stride, float* out, hipStream_t stream,
                const int* x_row_ids, float* splitk_scratch, std::uint64_t splitk_floats,
                const std::uint8_t* sidecar) {
    if (rows <= 0 || tokens <= 0) return;
    // Adaptive Phase 0 / deep-review Phase 5: dispatch observability. Env-gated,
    // off by default, stderr-only. Records the quant type, dimensions and gather
    // mode so the selected kernel path (visible in the trace) can be attributed
    // to a specific (type, M, K, N) workload. ROCMINFER_RDNA2_DISPATCH_LOG=1.
    if (ops_dispatch_env().dispatch_log)
        std::fprintf(stderr, "[dispatch] matmul type=%u rows=%d k=%d tokens=%d gather=%d\n",
                     type, rows, k, tokens, x_row_ids ? 1 : 0);
    // ── WIRED: ExaGEMM bitpacked 2-bit GEMV (type 200) ──────────────────
    // When weights are in 2-bit packed format, route to the register GEMV kernel.
    if (type == 200 /* kBitpacked2 */ && tokens <= 8 && x_row_ids == nullptr &&
        (rows % 16) == 0 && (k % 16) == 0) {
        const auto* packed = static_cast<const std::uint8_t*>(w_dev);
        const float* scales = reinterpret_cast<const float*>(packed);
        const std::uint32_t* weights =
            reinterpret_cast<const std::uint32_t*>(packed + static_cast<std::size_t>(rows) * sizeof(float));
        launch_bitpacked_gemv_2bit(weights, scales, x, rows, k, tokens, out, stream);
        return;
    }
    // ── WIRED: CascadeLUT ternary GEMV (type 201) ───────────────────────
    if (type == 201 /* kTernary */ && tokens <= 8 && x_row_ids == nullptr &&
        (k % 4) == 0) {
        launch_ternary_lut_gemv(static_cast<const std::uint8_t*>(w_dev), x, rows, k, tokens, out, stream);
        return;
    }
    // Fast GPU GEMV / small-batch path for PTQ1_0 (143), PQ2_0 (142), TQ1_0 (34), TQ2_0 (35).
    if (x_row_ids == nullptr && tokens >= 1 && tokens <= 8 &&
        (type == kPTQ1_0 || type == kPQ2_0 || type == kTQ1_0 || type == kTQ2_0)) {
        if (ternary_matmul_small_m_f32(type, w_dev, rows, k, x, tokens, out_stride, out, stream))
            return;
    }
    switch (type) {
    case kF32: launch_matmul_type<kF32>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kF16: launch_matmul_type<kF16>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kBF16: launch_matmul_type<kBF16>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0: launch_matmul_type<kQ4_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_1: launch_matmul_type<kQ4_1>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ5_0: launch_matmul_type<kQ5_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ5_1: launch_matmul_type<kQ5_1>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ8_0: launch_matmul_type<kQ8_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ4_NL: launch_matmul_type<kIQ4_NL>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ2_K: launch_matmul_type<kQ2_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ3_K: launch_matmul_type<kQ3_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_K: launch_matmul_type<kQ4_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_K_NATIVE: launch_matmul_type<kQ4_K_NATIVE>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ5_K: launch_matmul_type<kQ5_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ6_K: launch_matmul_type<kQ6_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_XXS: launch_matmul_type<kIQ2_XXS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_XS: launch_matmul_type<kIQ2_XS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ3_XXS: launch_matmul_type<kIQ3_XXS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ1_S: launch_matmul_type<kIQ1_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ3_S: launch_matmul_type<kIQ3_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_S: launch_matmul_type<kIQ2_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ4_XS: launch_matmul_type<kIQ4_XS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ1_M: launch_matmul_type<kIQ1_M>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kTQ1_0: launch_matmul_type<kTQ1_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kTQ2_0: launch_matmul_type<kTQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ2_0: launch_matmul_type<kQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kPQ2_0: launch_matmul_type<kPQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kPTQ1_0: launch_matmul_type<kPTQ1_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats, sidecar); break;
    case kIQ2_XXS_128: launch_matmul_type<kIQ2_XXS_128>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_XS_128: launch_matmul_type<kIQ2_XS_128>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0_ROCMFP4: launch_matmul_type<kQ4_0_ROCMFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0_ROCMFP4_FAST: launch_matmul_type<kQ4_0_ROCMFP4_FAST>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ6_0_ROCMFPX: launch_matmul_type<kQ6_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ8_0_ROCMFPX: launch_matmul_type<kQ8_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ3_0_ROCMFPX: launch_matmul_type<kQ3_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ2_0_ROCMFPX: launch_matmul_type<kQ2_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0_ROCMI4: launch_matmul_type<kQ4_0_ROCMI4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kMXFP4: launch_matmul_type<kMXFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kNVFP4: launch_matmul_type<kNVFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    default:
        throw std::invalid_argument("ggml::matmul_f32: unsupported tensor type " +
                                    std::to_string(type));
    }
}


__launch_bounds__(256) __global__ void quantize_x_i8_kernel(
    const float* __restrict__ x, int rows, int k, std::int8_t* __restrict__ xq,
    float* __restrict__ sx, std::int32_t* __restrict__ sumq,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 3;       // 0..31 blocks per 256-thread block
    const int lane8 = tid & 7;      // 4 floats per lane -> 32-value block
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    const int block_idx = int(blockIdx.x) * 32 + sub;
    if (block_idx >= total) return;
    const int row = block_idx / blocks_per_row;
    const int blk = block_idx - row * blocks_per_row;
    const float* xp = x + std::uint64_t(row) * k + blk * 32 + lane8 * 4;
    const float4 v = *reinterpret_cast<const float4*>(xp);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    const std::uint32_t packed =
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q0)))) |
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q1))) << 8) |
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q2))) << 16) |
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q3))) << 24);
    *reinterpret_cast<std::uint32_t*>(
        xq + std::uint64_t(row) * k + blk * 32 + lane8 * 4) = packed;
    int sum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane8 == 0) {
        sx[block_idx] = amax * (1.0f / 127.0f);
        sumq[block_idx] = sum;
    }
}


void quantize_x_i8_f32(const float* x, int rows, int k, std::int8_t* xq, float* sx,
                       std::int32_t* sumq, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    const unsigned grid = static_cast<unsigned>((total + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "quantize_x_i8_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * 4ull,
        std::uint64_t(rows) * k + std::uint64_t(total) * 8ull);
    quantize_x_i8_kernel<<<grid, 256, 0, stream>>>(x, rows, k, xq, sx, sumq, ts.slot,
                                                    ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Convert stored Q4_K superblocks into the native layout: d/dmin halves, the eight
// 6-bit scales and mins pre-unpacked to u8, and the 128 code bytes unchanged.
void q4k_native_convert(const std::uint8_t* src, std::uint64_t blocks, std::uint8_t* dst) {
    for (std::uint64_t b = 0; b < blocks; ++b) {
        const std::uint8_t* s = src + b * 144;
        std::uint8_t* o = dst + b * 148;
        o[0] = s[0];
        o[1] = s[1];
        o[2] = s[2];
        o[3] = s[3];
        for (int j = 0; j < 8; ++j) {
            int sc, mn;
            if (j < 4) {
                sc = s[4 + j] & 63;
                mn = s[8 + j] & 63;
            } else {
                sc = (s[8 + j] & 0xF) | ((s[j] >> 6) << 4);
                mn = (s[8 + j] >> 4) | ((s[4 + j] >> 6) << 4);
            }
            o[4 + j] = static_cast<std::uint8_t>(sc);
            o[12 + j] = static_cast<std::uint8_t>(mn);
        }
        std::memcpy(o + 20, s + 16, 128);
    }
}


template <int NT, int NROW>
__launch_bounds__(256) __global__ void matmul_q8_0_i8_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx, int tokens,
    int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // blockIdx.x is the token group so all token groups of one row block are scheduled as
    // consecutive blocks and reuse the same weight tile through L1/L2 instead of re-reading
    // the matrix from DRAM once per group.
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (row0 >= rows || token0 >= tokens) return;
    const int blocks = k >> 5;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    float acc[NROW][NT];
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) row_ok[r] = row0 + r < rows;
    for (int b0 = 0; b0 < blocks; b0 += 8) {
        const int b = b0 + block_local;
        if (b >= blocks) continue;
        std::uint64_t qw[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) {
                qw[r] = 0;
                dw[r] = 0.0f;
                continue;
            }
            const std::uint8_t* blk =
                w + (std::uint64_t(row0 + r) * blocks + b) * 34;
            dw[r] = detail::half_at(blk);
            qw[r] = detail::load_bytes<std::uint64_t>(blk + 2 + sub * 8);
        }
        const int kpos = b * 32 + sub * 8;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const auto* xp = reinterpret_cast<const std::uint8_t*>(xq) +
                             std::uint64_t(tok) * k + kpos;
            const std::uint64_t xw = detail::load_bytes<std::uint64_t>(xp);
            const std::uint32_t x0 = static_cast<std::uint32_t>(xw);
            const std::uint32_t x1 = static_cast<std::uint32_t>(xw >> 32);
            const float xscale = sx[std::uint64_t(tok) * blocks + b];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                if (!row_ok[r]) continue;
                const std::uint32_t q0 = static_cast<std::uint32_t>(qw[r]);
                const std::uint32_t q1 = static_cast<std::uint32_t>(qw[r] >> 32);
                int dp = i8_sdot4(q0, x0, 0);
                dp = i8_sdot4(q1, x1, dp);
                acc[r][t] = fmaf(dw[r] * xscale, float(dp), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0) out[std::uint64_t(tok) * out_stride + row0 + r] = sum;
        }
    }
}


// Fused T=1 Q8_0 A8 GEMV: quantize the activation vector once per workgroup into LDS using
// the same per-32-block rounding as quantize_x_i8_f32, then reuse it across the four weight
// rows each warp owns. Removes a separate quantize launch per linear for single-token decode.
__launch_bounds__(256) __global__ void matmul_q8_0_i8_fused_t1_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ std::uint8_t sh[];
    const int blocks = k >> 5;
    std::int8_t* sxq = reinterpret_cast<std::int8_t*>(sh);
    float* ssx = reinterpret_cast<float*>(sh + ((k + 7) & ~7));
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int b = warp; b < blocks; b += 8) {
        const float v = x[b * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv);
        qi = max(-127, min(127, qi));
        sxq[b * 32 + lane] = static_cast<std::int8_t>(qi);
        if (lane == 0) ssx[b] = amax * (1.0f / 127.0f);
    }
    __syncthreads();
    constexpr int NROW = 4;
    const int row0 = (int(blockIdx.x) * 8 + warp) * NROW;
    if (row0 >= rows) return;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    float acc[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) acc[r] = 0.0f;
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) row_ok[r] = row0 + r < rows;
    for (int b0 = 0; b0 < blocks; b0 += 8) {
        const int b = b0 + block_local;
        if (b >= blocks) continue;
        std::uint64_t qw[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) {
                qw[r] = 0;
                dw[r] = 0.0f;
                continue;
            }
            const std::uint8_t* blk =
                w + (std::uint64_t(row0 + r) * blocks + b) * 34;
            dw[r] = detail::half_at(blk);
            qw[r] = detail::load_bytes<std::uint64_t>(blk + 2 + sub * 8);
        }
        const std::uint64_t xw =
            *reinterpret_cast<const std::uint64_t*>(sxq + b * 32 + sub * 8);
        const std::uint32_t x0 = static_cast<std::uint32_t>(xw);
        const std::uint32_t x1 = static_cast<std::uint32_t>(xw >> 32);
        const float xscale = ssx[b];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) continue;
            const std::uint32_t q0 = static_cast<std::uint32_t>(qw[r]);
            const std::uint32_t q1 = static_cast<std::uint32_t>(qw[r] >> 32);
            int dp = i8_sdot4(q0, x0, 0);
            dp = i8_sdot4(q1, x1, dp);
            acc[r] = fmaf(dw[r] * xscale, float(dp), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
        const float sum = warp_sum_32(acc[r]);
        if (lane == 0) out[row0 + r] = sum;
    }
}


// Two-term int8 activation decomposition: x ~= s0*q0 + s1*q1 per 32-value block (q1
// captures the residual of the first rounding), giving near-int16 activation precision while
// keeping V_DOT4_I32_I8 weight reads unchanged.
__launch_bounds__(256) __global__ void quantize_x_i8_x2_kernel(
    const float* __restrict__ x, int rows, int k, std::int8_t* __restrict__ xq0,
    std::int8_t* __restrict__ xq1, float* __restrict__ sx0, float* __restrict__ sx1,
    std::int32_t* __restrict__ sumq0, std::int32_t* __restrict__ sumq1,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int lane = int(threadIdx.x) & 31;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    if (warp_global >= total) return;
    const int row = warp_global / blocks_per_row;
    const int blk = warp_global - row * blocks_per_row;
    const float* xp = x + std::uint64_t(row) * k + blk * 32;
    const float v = xp[lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float s0 = amax * (1.0f / 127.0f);
    const float inv0 = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q0 = __float2int_rn(v * inv0);
    q0 = max(-127, min(127, q0));
    const float r = v - float(q0) * s0;
    float amax1 = fabsf(r);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        amax1 = fmaxf(amax1, __shfl_xor(amax1, off, 32));
    const float s1 = amax1 * (1.0f / 127.0f);
    const float inv1 = amax1 > 0.0f ? (127.0f / amax1) : 0.0f;
    int q1 = __float2int_rn(r * inv1);
    q1 = max(-127, min(127, q1));
    const std::uint64_t idx = std::uint64_t(row) * k + blk * 32 + lane;
    xq0[idx] = static_cast<std::int8_t>(q0);
    xq1[idx] = static_cast<std::int8_t>(q1);
    int sum0 = q0, sum1 = q1;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sum0 += __shfl_xor(sum0, off, 32);
        sum1 += __shfl_xor(sum1, off, 32);
    }
    if (lane == 0) {
        sx0[warp_global] = s0;
        sx1[warp_global] = s1;
        sumq0[warp_global] = sum0;
        sumq1[warp_global] = sum1;
    }
}


void quantize_x_i8_x2_f32(const float* x, int rows, int k, std::int8_t* xq0,
                          std::int8_t* xq1, float* sx0, float* sx1, std::int32_t* sumq0,
                          std::int32_t* sumq1, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    const unsigned grid = static_cast<unsigned>((total + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "quantize_x_i8_x2_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * 4ull,
        std::uint64_t(rows) * k * 2ull + std::uint64_t(total) * 16ull);
    quantize_x_i8_x2_kernel<<<grid, 256, 0, stream>>>(
        x, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int NT, int NROW>
__launch_bounds__(256) __global__ void matmul_q8_0_i8_x2_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq0,
    const std::int8_t* __restrict__ xq1, const float* __restrict__ sx0,
    const float* __restrict__ sx1, int tokens, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (row0 >= rows || token0 >= tokens) return;
    const int blocks = k >> 5;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    float acc[NROW][NT];
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) row_ok[r] = row0 + r < rows;
    for (int b0 = 0; b0 < blocks; b0 += 8) {
        const int b = b0 + block_local;
        if (b >= blocks) continue;
        std::uint64_t qw[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) {
                qw[r] = 0;
                dw[r] = 0.0f;
                continue;
            }
            const std::uint8_t* blk = w + (std::uint64_t(row0 + r) * blocks + b) * 34;
            dw[r] = detail::half_at(blk);
            qw[r] = detail::load_bytes<std::uint64_t>(blk + 2 + sub * 8);
        }
        const int kpos = b * 32 + sub * 8;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const std::uint64_t off = std::uint64_t(tok) * k + kpos;
            const std::uint64_t w0 = detail::load_bytes<std::uint64_t>(
                reinterpret_cast<const std::uint8_t*>(xq0) + off);
            const std::uint64_t w1 = detail::load_bytes<std::uint64_t>(
                reinterpret_cast<const std::uint8_t*>(xq1) + off);
            const std::uint32_t x00 = static_cast<std::uint32_t>(w0);
            const std::uint32_t x01 = static_cast<std::uint32_t>(w0 >> 32);
            const std::uint32_t x10 = static_cast<std::uint32_t>(w1);
            const std::uint32_t x11 = static_cast<std::uint32_t>(w1 >> 32);
            const float xs0 = sx0[std::uint64_t(tok) * blocks + b];
            const float xs1 = sx1[std::uint64_t(tok) * blocks + b];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                if (!row_ok[r]) continue;
                const std::uint32_t q0 = static_cast<std::uint32_t>(qw[r]);
                const std::uint32_t q1 = static_cast<std::uint32_t>(qw[r] >> 32);
                int dp0 = i8_sdot4(q0, x00, 0);
                dp0 = i8_sdot4(q1, x01, dp0);
                int dp1 = i8_sdot4(q0, x10, 0);
                dp1 = i8_sdot4(q1, x11, dp1);
                const float c = fmaf(dw[r] * xs1, float(dp1), dw[r] * xs0 * float(dp0));
                acc[r][t] += c;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0) out[std::uint64_t(tok) * out_stride + row0 + r] = sum;
        }
    }
}


void matmul_q8_0_i8_x2_f32(const void* w_dev, int rows, int k, const std::int8_t* xq0,
                           const std::int8_t* xq1, const float* sx0, const float* sx1,
                           int tokens, int out_stride, float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    const int nt = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4
                  : tokens <= 8 ? 8 : 16;
    const unsigned token_blocks = static_cast<unsigned>((tokens + nt - 1) / nt);
    const int nrow = nt <= 4 ? 4 : 2;
    const unsigned row_blocks = static_cast<unsigned>((rows + 8 * nrow - 1) / (8 * nrow));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_x2_kernel", token_blocks, row_blocks, 1, 256, 1, 1, 0,
        wbytes * std::uint64_t(token_blocks),
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    const dim3 grid(token_blocks, row_blocks, 1);
    switch (nt) {
    case 16:
        matmul_q8_0_i8_x2_kernel<16, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 8:
        matmul_q8_0_i8_x2_kernel<8, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 4:
        matmul_q8_0_i8_x2_kernel<4, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 2:
        matmul_q8_0_i8_x2_kernel<2, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    default:
        matmul_q8_0_i8_x2_kernel<1, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void matmul_q8_0_i8_fused_t1_f32(const void* w_dev, int rows, int k, const float* x,
                                 float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || (k & 31) != 0) return;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const int blocks = k >> 5;
    const unsigned row_blocks = static_cast<unsigned>((rows + 31) / 32);
    const std::size_t smem = static_cast<std::size_t>((k + 7) & ~7) +
                             static_cast<std::size_t>(blocks) * 4;
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(blocks) * 34ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_fused_t1_kernel", row_blocks, 1, 1, 256, 1, 1,
        static_cast<unsigned>(smem), wbytes + std::uint64_t(k) * 4ull,
        std::uint64_t(rows) * 4ull);
    matmul_q8_0_i8_fused_t1_kernel<<<row_blocks, 256, smem, stream>>>(
        w, rows, k, x, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// RDNA2 MMQ: 32 tokens x 32 rows per block. lane=token, warp=4 rows.
// Activations staged in LDS with coalesced global loads (8 threads/token contiguous).
// Weight bytes reused across 32 token lanes. Q8_0 only.
__launch_bounds__(256) __global__ void matmul_q8_0_i8_mmq_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    int tokens, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ uint32_t s_xq[8][33];   // [dword][token] padded
    __shared__ float    s_sx[32];       // [token]

    const int tid  = threadIdx.x;
    const int lane = tid & 31;          // token
    const int warp = tid >> 5;          // 0..7
    const int row0 = (int(blockIdx.y) * 8 + warp) * 4;
    const int tok_base = int(blockIdx.x) * 32;
    const int tok  = tok_base + lane;
    const bool tok_ok = tok < tokens;
    const int blocks = k >> 5;

    // load mapping: 8 threads per token, contiguous 4-byte chunks
    const int load_tok = tid >> 3;      // 0..31
    const int load_dw  = tid & 7;       // 0..7
    const int gtok = tok_base + load_tok;
    const bool gtok_ok = gtok < tokens;

    float acc0=0.f, acc1=0.f, acc2=0.f, acc3=0.f;

    for (int b = 0; b < blocks; ++b) {
        // Coalesced load: 8 contiguous dwords per token.
        uint32_t xv = 0;
        if (gtok_ok) {
            const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xq) + (size_t)gtok * k + b * 32 + load_dw * 4;
            xv = *reinterpret_cast<const uint32_t*>(xp);
        }
        s_xq[load_dw][load_tok] = xv;
        if (tid < 32) {
            s_sx[tid] = (tok_base + tid < tokens) ? sx[(size_t)(tok_base + tid) * blocks + b] : 0.0f;
        }
        __syncthreads();

        const uint32_t xw0 = s_xq[0][lane];
        const uint32_t xw1 = s_xq[1][lane];
        const uint32_t xw2 = s_xq[2][lane];
        const uint32_t xw3 = s_xq[3][lane];
        const uint32_t xw4 = s_xq[4][lane];
        const uint32_t xw5 = s_xq[5][lane];
        const uint32_t xw6 = s_xq[6][lane];
        const uint32_t xw7 = s_xq[7][lane];
        const float xsc = s_sx[lane];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = row0 + rr;
            if (row >= rows) continue;
            const std::uint8_t* blk = w + ((size_t)row * blocks + b) * 34;
            const float d = detail::half_at(blk);
            const std::uint8_t* qs = blk + 2;
            int dp = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 0),  (int)xw0, 0);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 4),  (int)xw1, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 8),  (int)xw2, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 12), (int)xw3, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 16), (int)xw4, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 20), (int)xw5, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 24), (int)xw6, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 28), (int)xw7, dp);
            float &acc = (rr==0?acc0: rr==1?acc1: rr==2?acc2:acc3);
            acc = fmaf(d * xsc, (float)dp, acc);
        }
        __syncthreads();
    }

    if (!tok_ok) return;
    const int out_base = tok * out_stride;
    if (row0 + 0 < rows) out[out_base + row0 + 0] = acc0;
    if (row0 + 1 < rows) out[out_base + row0 + 1] = acc1;
    if (row0 + 2 < rows) out[out_base + row0 + 2] = acc2;
    if (row0 + 3 < rows) out[out_base + row0 + 3] = acc3;
}


int q8_0_prepack_qs_stride(int k) { return (k >> 5) * 32 + 32; }


int q8_0_prepack_d_stride(int k) { return (k >> 5) + 1; }


void prepack_q8_0_cpu(const void* src, int rows, int k,
                      std::uint8_t* dst_qs, float* dst_d) {
    const int blocks = k >> 5;
    const int qs_stride = blocks * 32 + 32;
    const int d_stride = blocks + 1;
    const auto* w = static_cast<const std::uint8_t*>(src);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* blk = w + (std::uint64_t(r) * blocks + b) * 34;
            std::uint16_t dval;
            std::memcpy(&dval, blk, sizeof(dval));
            const std::uint32_t sign = (std::uint32_t)(dval & 0x8000u) << 16;
            const std::uint32_t exp = (dval >> 10) & 0x1Fu;
            const std::uint32_t man = dval & 0x3FFu;
            std::uint32_t bits;
            if (exp == 0) {
                if (man == 0) bits = sign;
                else {
                    int e = -14; std::uint32_t m = man;
                    while ((m & 0x400u) == 0) { m <<= 1; --e; }
                    m &= 0x3FFu;
                    bits = sign | ((std::uint32_t)(e + 127) << 23) | (m << 13);
                }
            } else if (exp == 31) {
                bits = sign | 0x7F800000u | (man << 13);
            } else {
                bits = sign | ((exp + 112u) << 23) | (man << 13);
            }
            union { std::uint32_t u; float f; } dconv; dconv.u = bits;
            dst_d[std::uint64_t(r) * d_stride + b] = dconv.f;
            std::memcpy(dst_qs + std::uint64_t(r) * qs_stride + std::uint64_t(b) * 32, blk + 2, 32);
        }
    }
}


__launch_bounds__(256) __global__ void prepack_q8_0_kernel(
    const std::uint8_t* __restrict__ src, int rows, int k,
    std::uint8_t* __restrict__ dst_qs, float* __restrict__ dst_d) {
    const int blocks = k >> 5;
    const int qs_stride = blocks * 32 + 32;
    const int d_stride = blocks + 1;
    const std::uint64_t total = std::uint64_t(rows) * std::uint64_t(blocks);
    for (std::uint64_t idx = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += std::uint64_t(gridDim.x) * blockDim.x) {
        const std::uint64_t r = idx / static_cast<std::uint64_t>(blocks);
        const int b = static_cast<int>(idx - r * static_cast<std::uint64_t>(blocks));
        const std::uint8_t* blk = src + idx * 34ull;
        const std::uint16_t dval = *reinterpret_cast<const std::uint16_t*>(blk);
        const std::uint32_t sign = (std::uint32_t)(dval & 0x8000u) << 16;
        const std::uint32_t exp = (dval >> 10) & 0x1Fu;
        const std::uint32_t man = dval & 0x3FFu;
        std::uint32_t bits;
        if (exp == 0) {
            if (man == 0) bits = sign;
            else {
                int e = -14; std::uint32_t m = man;
                while ((m & 0x400u) == 0) { m <<= 1; --e; }
                m &= 0x3FFu;
                bits = sign | ((std::uint32_t)(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (man << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
        union { std::uint32_t u; float f; } dconv; dconv.u = bits;
        dst_d[r * static_cast<std::uint64_t>(d_stride) + b] = dconv.f;
        const std::uint32_t* qsrc = reinterpret_cast<const std::uint32_t*>(blk + 2);
        std::uint32_t* qdst = reinterpret_cast<std::uint32_t*>(
            dst_qs + r * static_cast<std::uint64_t>(qs_stride) + std::uint64_t(b) * 32);
        for (int i = 0; i < 8; ++i) qdst[i] = qsrc[i];
    }
}


void prepack_q8_0_gpu(const void* src_dev, int rows, int k, void* dst_qs_dev,
                      void* dst_d_dev, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || (k & 31) != 0) return;
    const std::uint64_t total = std::uint64_t(rows) * std::uint64_t(k >> 5);
    const unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((total + threads - 1) / threads);
    prepack_q8_0_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(src_dev), rows, k,
        static_cast<std::uint8_t*>(dst_qs_dev), static_cast<float*>(dst_d_dev));
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int NT, int NROW>
__launch_bounds__(256) __global__ void matmul_q8_0_i8_prepacked_dense_kernel(
    const std::uint8_t* __restrict__ qs, const float* __restrict__ d,
    int rows, int k, const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    int tokens, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (token0 >= tokens) return;
    const int blocks = k >> 5;
    const int ngroups = (blocks + 7) >> 3;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    const int qs_stride = blocks * 32 + 32;
    const int d_stride = blocks + 1;
    const std::uint8_t* wq[NROW];
    const float* wd[NROW];
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        row_ok[r] = row0 + r < rows;
        const int rr = row_ok[r] ? row0 + r : (rows - 1);
        wq[r] = qs + std::uint64_t(rr) * qs_stride;
        wd[r] = d + std::uint64_t(rr) * d_stride;
    }
    const std::int8_t* xt[NT];
    const float* xst[NT];
    bool tok_ok[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tok = token0 + t;
        tok_ok[t] = tok < tokens;
        xt[t] = tok_ok[t] ? (xq + std::uint64_t(tok) * k) : nullptr;
        xst[t] = tok_ok[t] ? (sx + std::uint64_t(tok) * blocks) : nullptr;
    }
    float acc[NROW][NT];
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    for (int g = 0; g < ngroups; ++g) {
        const int b = g * 8 + block_local;
        if (b >= blocks) continue;
        const std::uint64_t woff = std::uint64_t(g) * 256ull + std::uint64_t(lane) * 8ull;
        std::uint32_t wc0[NROW], wc1[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            const std::uint64_t w01 = detail::load_bytes<std::uint64_t>(wq[r] + woff);
            wc0[r] = static_cast<std::uint32_t>(w01);
            wc1[r] = static_cast<std::uint32_t>(w01 >> 32);
            dw[r] = wd[r][b];
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!tok_ok[t]) continue;
            const std::uint64_t x01 =
                detail::load_bytes<std::uint64_t>(reinterpret_cast<const std::uint8_t*>(xt[t]) + woff);
            const std::uint32_t x0 = static_cast<std::uint32_t>(x01);
            const std::uint32_t x1 = static_cast<std::uint32_t>(x01 >> 32);
            const float xs = xst[t][b];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                int dp = i8_sdot4(wc0[r], x0, 0);
                dp = i8_sdot4(wc1[r], x1, dp);
                acc[r][t] = fmaf(dw[r] * xs, float(dp), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!tok_ok[t]) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0)
                out[std::uint64_t(token0 + t) * out_stride + row0 + r] = sum;
        }
    }
}


void matmul_q8_0_i8_prepacked_dense_f32(const void* qs_dev, const void* d_dev, int rows, int k,
                                        const std::int8_t* xq, const float* sx, int tokens,
                                        int out_stride, float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return;
    const unsigned tx = static_cast<unsigned>((tokens + 3) / 4);
    const unsigned ry = static_cast<unsigned>((rows + 31) / 32);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_prepacked_dense_kernel", tx, ry, 1, 256, 1, 1, 0,
        wbytes * std::uint64_t(tx),
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    matmul_q8_0_i8_prepacked_dense_kernel<4, 4><<<dim3(tx, ry, 1), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(qs_dev), static_cast<const float*>(d_dev),
        rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void matmul_q8_0_i8_f32(const void* w_dev, int rows, int k, const std::int8_t* xq,
                        const float* sx, int tokens, int out_stride, float* out,
                        hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    // MMQ kernel (experimental, opt-in). Slower than simple kernel on measured prefill (21.7ms vs 13.2ms).
    // Kept for correctness/parity experiments; do NOT make default.
    if (ops_dispatch_env().q8_mmq) {
        const unsigned tx = static_cast<unsigned>((tokens + 31) / 32);
        const unsigned ry = static_cast<unsigned>((rows + 31) / 32);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "matmul_q8_0_i8_mmq_kernel", tx, ry, 1, 256, 1, 1, 0,
            wbytes * std::uint64_t(tx),
            std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
        matmul_q8_0_i8_mmq_kernel<<<dim3(tx, ry, 1), 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return;
    }

    // Prefill: prefer larger NT to read weights once. NT=32 keeps acc[2][32]=64 regs.
    const int nt = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4
                  : tokens <= 8 ? 8 : tokens <= 16 ? 16 : 32;
    const unsigned token_blocks = static_cast<unsigned>((tokens + nt - 1) / nt);
    const int nrow = nt >= 32 ? 2 : (nt <= 4 ? 4 : 2);
    const unsigned row_blocks = static_cast<unsigned>((rows + 8 * nrow - 1) / (8 * nrow));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_kernel", token_blocks, row_blocks, 1, 256, 1, 1, 0,
        wbytes * std::uint64_t(token_blocks),
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    const dim3 grid(token_blocks, row_blocks, 1);
    switch (nt) {
    case 32:
        matmul_q8_0_i8_kernel<32, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 16:
        matmul_q8_0_i8_kernel<16, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 8:
        matmul_q8_0_i8_kernel<8, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 4:
        matmul_q8_0_i8_kernel<4, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 2:
        matmul_q8_0_i8_kernel<2, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    default:
        matmul_q8_0_i8_kernel<1, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Dense prefill GEMM using int8 dot4 on stored quantized weight blocks (opt-in DOT4 A8).
// One warp computes NROW weight rows x NT token rows through dot4_rows_partial.
template <std::uint32_t Type, int NT, int NROW, bool X2>
__launch_bounds__(256) __global__ void matmul_dense_i8_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq0,
    const std::int8_t* __restrict__ xq1, const float* __restrict__ sx0,
    const float* __restrict__ sx1, const std::int32_t* __restrict__ sumq0,
    const std::int32_t* __restrict__ sumq1, int tokens, int out_stride,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (token0 >= tokens) return;
    constexpr int kBlockElems = IsBlock32<Type>::value ? 32 : 256;
    const std::uint64_t row_bytes =
        std::uint64_t(k / kBlockElems) * BlockBytes<Type>::value;
    const std::uint8_t* wrows[NROW];
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        row_ok[r] = row0 + r < rows;
        const int rr = row_ok[r] ? row0 + r : (rows - 1);
        wrows[r] = w + std::uint64_t(rr) * row_bytes;
    }
    const int sb_per_row = k >> 5;
    const std::int8_t* xqt[NT];
    const float* sxt[NT];
    const std::int32_t* sqt[NT];
    const std::int8_t* xqt2[NT];
    const float* sxt2[NT];
    const std::int32_t* sqt2[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tok = token0 + t;
        if (tok < tokens) {
            xqt[t] = xq0 + std::uint64_t(tok) * k;
            sxt[t] = sx0 + std::uint64_t(tok) * sb_per_row;
            sqt[t] = sumq0 + std::uint64_t(tok) * sb_per_row;
            xqt2[t] = X2 ? (xq1 + std::uint64_t(tok) * k) : nullptr;
            sxt2[t] = X2 ? (sx1 + std::uint64_t(tok) * sb_per_row) : nullptr;
            sqt2[t] = X2 ? (sumq1 + std::uint64_t(tok) * sb_per_row) : nullptr;
        } else {
            xqt[t] = nullptr;
            sxt[t] = nullptr;
            sqt[t] = nullptr;
            xqt2[t] = nullptr;
            sxt2[t] = nullptr;
            sqt2[t] = nullptr;
        }
    }
    constexpr int kGridN =
        Type == kIQ2_S ? 1024
                        : (Type == kIQ2_XS || Type == kIQ3_S
                               ? 512
                               : ((Type == kIQ2_XXS || Type == kIQ3_XXS) ? 256 : 1));
    constexpr int kSignN =
        (Type == kIQ2_XS || Type == kIQ2_XXS || Type == kIQ3_XXS) ? 128 : 1;
    __shared__ std::uint64_t s_iq2_grid[kGridN];
    __shared__ std::uint8_t s_iq2_signs[kSignN];
    __shared__ std::uint64_t s_iq2_masks[Type == kIQ2_XS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ2_S) {
        for (int i = tid; i < 1024; i += 256) s_iq2_grid[i] = kIq2sGrid[i];
    } else if constexpr (Type == kIQ3_S) {
        for (int i = tid; i < 512; i += 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[i] = kIq3sGrid[i];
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
    }
    if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                  Type == kIQ3_S || Type == kIQ2_S || Type == kIQ4_NL)
        __syncthreads();
    float acc[NROW][NT];
    dot4_rows_partial<Type, NT, NROW, X2>(wrows, k, lane, xqt, sxt, sqt, xqt2, sxt2, sqt2, acc,
                                          s_iq2_grid, s_iq2_signs, s_iq2_masks);
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (xqt[t] == nullptr) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0)
                out[std::uint64_t(token0 + t) * out_stride + row0 + r] = sum;
        }
    }
}


template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_i8_tiled_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, const std::int32_t* __restrict__ sumq, int tokens,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(Type == kQ4_K || Type == kQ5_K || Type == kQ6_K || Type == kQ8_0,
                  "matmul_i8_tiled_kernel type");
    constexpr int kRowStride = 272;
    constexpr int kTokStride = 272;
    __shared__ __align__(16) std::int8_t sw[64 * kRowStride];
    __shared__ __align__(16) std::int8_t sxp[32 * kTokStride];
    __shared__ float sws[64 * (Type == kQ6_K ? 16 : 8)];
    __shared__ float swm[Type == kQ5_K || Type == kQ4_K ? 64 * 8 : 1];
    __shared__ float sxs[32 * 8];
    __shared__ std::int32_t ssum[Type == kQ5_K || Type == kQ4_K ? 32 * 8 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = tid >> 4;
    const int tt = tid & 15;
    const int row_base = int(blockIdx.y) * 64;
    const int token_base = int(blockIdx.x) * 32;
    int rloc[4];
    int tloc[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) rloc[i] = tr + 16 * i;
#pragma unroll
    for (int i = 0; i < 2; ++i) tloc[i] = tt + 16 * i;
    const int blocks512 = k >> 5;
    const int blocks256 = k >> 8;
    const std::uint64_t w_row_bytes =
        Type == kQ8_0 ? std::uint64_t(k >> 5) * 34ull
                       : std::uint64_t(k >> 8) *
                             (Type == kQ6_K ? 210ull : (Type == kQ4_K ? 144ull : 176ull));
    float accf[4][2];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) accf[ri][ti] = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 256) {
        if (k0 > 0) __syncthreads();
        const int rem = min(256, k - k0);
        // Stage 64 weight rows for this 256-wide K block.
        for (int rr = warp; rr < 64; rr += 8) {
            const int grow = row_base + rr;
            std::int8_t* dst = sw + rr * kRowStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<std::uint32_t*>(dst + 32 * j) = 0u;
                }
                continue;
            }
            const std::uint8_t* wrow = w + std::uint64_t(grow) * w_row_bytes;
            if constexpr (Type == kQ4_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 144;
                const int il = lane >> 3;
                const int ir = lane & 7;
                const std::uint32_t q4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 32 * il + 4 * ir);
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = q4 & 0x0F0F0F0Fu;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) =
                    (q4 >> 4) & 0x0F0F0F0Fu;
                if (ir == 0) {
                    const float dall = detail::half_at(blk);
                    const float dmin = detail::half_at(blk + 2);
                    int sc0, mn0, sc1, mn1;
                    detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                    detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                    sws[rr * 8 + 2 * il] = dall * float(sc0);
                    swm[rr * 8 + 2 * il] = dmin * float(mn0);
                    sws[rr * 8 + 2 * il + 1] = dall * float(sc1);
                    swm[rr * 8 + 2 * il + 1] = dmin * float(mn1);
                }
            } else if constexpr (Type == kQ5_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 176;
                const int il = lane >> 3;
                const int ir = lane & 7;
                const std::uint32_t q4 =
                    detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                const std::uint32_t qh4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                const int bit0 = 2 * il;
                const int bit1 = 2 * il + 1;
                std::uint32_t hb0 = qh4 & (0x01010101u << bit0);
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4 & (0x01010101u << bit1);
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                const std::uint32_t lo = (q4 & 0x0F0F0F0Fu) | hb0;
                const std::uint32_t hi = ((q4 >> 4) & 0x0F0F0F0Fu) | hb1;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) = hi;
                if (ir == 0) {
                    const float dall = detail::half_at(blk);
                    const float dmin = detail::half_at(blk + 2);
                    int sc0, mn0, sc1, mn1;
                    detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                    detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                    sws[rr * 8 + 2 * il] = dall * float(sc0);
                    swm[rr * 8 + 2 * il] = dmin * float(mn0);
                    sws[rr * 8 + 2 * il + 1] = dall * float(sc1);
                    swm[rr * 8 + 2 * il + 1] = dmin * float(mn1);
                }
            } else if constexpr (Type == kQ6_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 210;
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
                    const std::uint32_t nib =
                        (h >= 4) ? ((qlb >> 4) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
                    const std::uint32_t qhb =
                        detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
                    const std::uint32_t hb = ((qhb >> shift) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c * 4) = sgn;
                    if (kk == 0) {
                        const std::int8_t* sc =
                            reinterpret_cast<const std::int8_t*>(blk + 192);
                        sws[rr * 16 + g] = detail::half_at(blk + 208) * float(sc[g]);
                    }
                }
            } else { // kQ8_0
                const int b = lane >> 2;
                const int sub = lane & 3;
                const std::size_t block_byte = std::size_t((k0 >> 5) + b) * 34u;
                if (b * 32 < rem) {
                    const std::uint8_t* src = wrow + block_byte;
                    if (sub == 0) sws[rr * 8 + b] = detail::half_at(src);
                    std::uint64_t val =
                        detail::load_bytes<std::uint64_t>(src + 2 + sub * 8);
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = val;
                } else {
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = 0ull;
                }
            }
        }
        // Stage 32 token rows of int8 activation + per-32-block scale/sum.
        for (int i = tid; i < 32 * 64; i += 256) {
            const int tok = i >> 6;
            const int wd = i & 63;
            const int gt = token_base + tok;
            std::uint32_t val = 0;
            if (gt < tokens && wd * 4 < rem) {
                val = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xq) +
                    std::uint64_t(gt) * std::size_t(k) + k0 + wd * 4);
            }
            *reinterpret_cast<std::uint32_t*>(sxp + tok * kTokStride + wd * 4) = val;
        }
        for (int i = tid; i < 32 * 8; i += 256) {
            const int tok = i >> 3;
            const int s = i & 7;
            const int gt = token_base + tok;
            const int gb = (k0 >> 5) + s;
            float sv = 0.0f;
            std::int32_t qv = 0;
            if (gt < tokens && gb < blocks512) {
                sv = sx[std::uint64_t(gt) * blocks512 + gb];
                if constexpr (Type == kQ5_K || Type == kQ4_K)
                    qv = sumq[std::uint64_t(gt) * blocks512 + gb];
            }
            sxs[tok * 8 + s] = sv;
            if constexpr (Type == kQ5_K || Type == kQ4_K) ssum[tok * 8 + s] = qv;
        }
        __syncthreads();
        if constexpr (Type == kQ5_K || Type == kQ4_K || Type == kQ8_0) {
            for (int s = 0; s < 8 && s * 32 < rem; ++s) {
                const int sbase = s * 32;
                int dot[4][2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[4][2];
                uint4 xv[2][2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const std::int8_t* p = sw + rloc[ri] * kRowStride + sbase;
                    wv[ri][0] = *reinterpret_cast<const uint4*>(p);
                    wv[ri][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const std::int8_t* p = sxp + tloc[ti] * kTokStride + sbase;
                    xv[ti][0] = *reinterpret_cast<const uint4*>(p);
                    xv[ti][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        int dp = dot[ri][ti];
                        dp = i8_sdot4(wv[ri][0].x, xv[ti][0].x, dp);
                        dp = i8_sdot4(wv[ri][0].y, xv[ti][0].y, dp);
                        dp = i8_sdot4(wv[ri][0].z, xv[ti][0].z, dp);
                        dp = i8_sdot4(wv[ri][0].w, xv[ti][0].w, dp);
                        dp = i8_sdot4(wv[ri][1].x, xv[ti][1].x, dp);
                        dp = i8_sdot4(wv[ri][1].y, xv[ti][1].y, dp);
                        dp = i8_sdot4(wv[ri][1].z, xv[ti][1].z, dp);
                        dp = i8_sdot4(wv[ri][1].w, xv[ti][1].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const float ws = sws[rloc[ri] * (Type == kQ6_K ? 16 : 8) + s];
                    const float wm =
                        (Type == kQ5_K || Type == kQ4_K) ? swm[rloc[ri] * 8 + s] : 0.0f;
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + s];
                        float c = ws * xs * float(dot[ri][ti]);
                        if constexpr (Type == kQ5_K || Type == kQ4_K)
                            c -= wm * xs * float(ssum[tloc[ti] * 8 + s]);
                        accf[ri][ti] += c;
                    }
                }
            }
        } else if constexpr (Type == kQ6_K) {
            for (int g16 = 0; g16 < 16; ++g16) {
                const int sbase = g16 * 16;
                int dot[4][2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[4];
                uint4 xv[2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const uint4*>(sw + rloc[ri] * kRowStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti)
                    xv[ti] = *reinterpret_cast<const uint4*>(sxp + tloc[ti] * kTokStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        int dp = 0;
                        dp = i8_sdot4(wv[ri].x, xv[ti].x, dp);
                        dp = i8_sdot4(wv[ri].y, xv[ti].y, dp);
                        dp = i8_sdot4(wv[ri].z, xv[ti].z, dp);
                        dp = i8_sdot4(wv[ri].w, xv[ti].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const float ws = sws[rloc[ri] * 16 + g16];
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + (g16 >> 1)];
                        accf[ri][ti] += ws * xs * float(dot[ri][ti]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int grow = row_base + rloc[ri];
        if (grow >= rows) continue;
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int gt = token_base + tloc[ti];
            if (gt >= tokens) continue;
            out[std::uint64_t(gt) * out_stride + grow] = accf[ri][ti];
        }
    }
}


// Dense prefill i8 GEMM with a 32-row x 32-token tile and four outputs per thread
// (2 rows x 2 tokens). Weight staging halves to 8 KiB (32 rows x 256 int8, no row
// padding needed because every winner is loaded broadcast or in 8-lane phases), total
// LDS ~20-21 KiB => three workgroups per CU (75% occupancy) versus two for the 64-row
// tile. Decoding/scaling semantics match matmul_i8_tiled_kernel.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_i8_tiled32_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, const std::int32_t* __restrict__ sumq, int tokens,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(Type == kQ5_K || Type == kQ6_K || Type == kQ8_0,
                  "matmul_i8_tiled32_kernel type");
    constexpr int kRowStride = 256;
    constexpr int kTokStride = 272;
    __shared__ __align__(16) std::int8_t sw[32 * kRowStride];
    __shared__ __align__(16) std::int8_t sxp[32 * kTokStride];
    __shared__ float sws[32 * (Type == kQ6_K ? 16 : 8)];
    __shared__ float swm[Type == kQ5_K ? 32 * 8 : 1];
    __shared__ float sxs[32 * 8];
    __shared__ std::int32_t ssum[Type == kQ5_K ? 32 * 8 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = tid >> 4;
    const int tt = tid & 15;
    const int row_base = int(blockIdx.y) * 32;
    const int token_base = int(blockIdx.x) * 32;
    const int rloc[2] = {tr, tr + 16};
    const int tloc[2] = {tt, tt + 16};
    const int blocks512 = k >> 5;
    const std::uint64_t w_row_bytes =
        Type == kQ8_0 ? std::uint64_t(k >> 5) * 34ull
                      : std::uint64_t(k >> 8) * (Type == kQ6_K ? 210ull : 176ull);
    float accf[2][2];
#pragma unroll
    for (int ri = 0; ri < 2; ++ri)
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) accf[ri][ti] = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 256) {
        if (k0 > 0) __syncthreads();
        const int rem = min(256, k - k0);
        for (int rr = warp; rr < 32; rr += 8) {
            const int grow = row_base + rr;
            std::int8_t* dst = sw + rr * kRowStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    *reinterpret_cast<std::uint32_t*>(dst + 32 * j) = 0u;
                continue;
            }
            const std::uint8_t* wrow = w + std::uint64_t(grow) * w_row_bytes;
            if constexpr (Type == kQ5_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 176;
                const int il = lane >> 3;
                const int ir = lane & 7;
                const std::uint32_t q4 =
                    detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                const std::uint32_t qh4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                const int bit0 = 2 * il;
                const int bit1 = 2 * il + 1;
                std::uint32_t hb0 = qh4 & (0x01010101u << bit0);
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4 & (0x01010101u << bit1);
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                const std::uint32_t lo = (q4 & 0x0F0F0F0Fu) | hb0;
                const std::uint32_t hi = ((q4 >> 4) & 0x0F0F0F0Fu) | hb1;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) = hi;
                if (ir == 0) {
                    const float dall = detail::half_at(blk);
                    const float dmin = detail::half_at(blk + 2);
                    const std::uint32_t w0 = detail::load_bytes<std::uint32_t>(blk + 4);
                    const std::uint32_t w1 = detail::load_bytes<std::uint32_t>(blk + 8);
                    const std::uint32_t w2 = detail::load_bytes<std::uint32_t>(blk + 12);
                    int sc0, mn0, sc1, mn1;
                    detail::k_scale_min6(w0, w1, w2, il, sc0, mn0, sc1, mn1);
                    sws[rr * 8 + 2 * il] = dall * float(sc0);
                    swm[rr * 8 + 2 * il] = dmin * float(mn0);
                    sws[rr * 8 + 2 * il + 1] = dall * float(sc1);
                    swm[rr * 8 + 2 * il + 1] = dmin * float(mn1);
                }
            } else if constexpr (Type == kQ6_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 210;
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
                    const std::uint32_t nib =
                        (h >= 4) ? ((qlb >> 4) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
                    const std::uint32_t qhb =
                        detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
                    const std::uint32_t hb = ((qhb >> shift) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c * 4) = sgn;
                    if (kk == 0) {
                        const std::int8_t* sc =
                            reinterpret_cast<const std::int8_t*>(blk + 192);
                        sws[rr * 16 + g] = detail::half_at(blk + 208) * float(sc[g]);
                    }
                }
            } else { // kQ8_0
                const int b = lane >> 2;
                const int sub = lane & 3;
                if (b * 32 < rem) {
                    const std::uint8_t* src =
                        wrow + std::size_t((k0 >> 5) + b) * 34u;
                    if (sub == 0) sws[rr * 8 + b] = detail::half_at(src);
                    const std::uint64_t val =
                        detail::load_bytes<std::uint64_t>(src + 2 + sub * 8);
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = val;
                } else {
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = 0ull;
                }
            }
        }
        for (int i = tid; i < 32 * 64; i += 256) {
            const int tok = i >> 6;
            const int wd = i & 63;
            const int gt = token_base + tok;
            std::uint32_t val = 0;
            if (gt < tokens && wd * 4 < rem) {
                val = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xq) +
                    std::uint64_t(gt) * std::size_t(k) + k0 + wd * 4);
            }
            *reinterpret_cast<std::uint32_t*>(sxp + tok * kTokStride + wd * 4) = val;
        }
        for (int i = tid; i < 32 * 8; i += 256) {
            const int tok = i >> 3;
            const int s = i & 7;
            const int gt = token_base + tok;
            const int gb = (k0 >> 5) + s;
            float sv = 0.0f;
            std::int32_t qv = 0;
            if (gt < tokens && gb < blocks512) {
                sv = sx[std::uint64_t(gt) * blocks512 + gb];
                if constexpr (Type == kQ5_K)
                    qv = sumq[std::uint64_t(gt) * blocks512 + gb];
            }
            sxs[tok * 8 + s] = sv;
            if constexpr (Type == kQ5_K) ssum[tok * 8 + s] = qv;
        }
        __syncthreads();
        if constexpr (Type == kQ5_K || Type == kQ8_0) {
            for (int s = 0; s < 8 && s * 32 < rem; ++s) {
                const int sbase = s * 32;
                int dot[2][2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[2][2];
                uint4 xv[2][2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const std::int8_t* p = sw + rloc[ri] * kRowStride + sbase;
                    wv[ri][0] = *reinterpret_cast<const uint4*>(p);
                    wv[ri][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const std::int8_t* p = sxp + tloc[ti] * kTokStride + sbase;
                    xv[ti][0] = *reinterpret_cast<const uint4*>(p);
                    xv[ti][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        int dp = dot[ri][ti];
                        dp = i8_sdot4(wv[ri][0].x, xv[ti][0].x, dp);
                        dp = i8_sdot4(wv[ri][0].y, xv[ti][0].y, dp);
                        dp = i8_sdot4(wv[ri][0].z, xv[ti][0].z, dp);
                        dp = i8_sdot4(wv[ri][0].w, xv[ti][0].w, dp);
                        dp = i8_sdot4(wv[ri][1].x, xv[ti][1].x, dp);
                        dp = i8_sdot4(wv[ri][1].y, xv[ti][1].y, dp);
                        dp = i8_sdot4(wv[ri][1].z, xv[ti][1].z, dp);
                        dp = i8_sdot4(wv[ri][1].w, xv[ti][1].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const float ws = sws[rloc[ri] * 8 + s];
                    const float wm = (Type == kQ5_K) ? swm[rloc[ri] * 8 + s] : 0.0f;
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + s];
                        float c = ws * xs * float(dot[ri][ti]);
                        if constexpr (Type == kQ5_K)
                            c -= wm * xs * float(ssum[tloc[ti] * 8 + s]);
                        accf[ri][ti] += c;
                    }
                }
            }
        } else if constexpr (Type == kQ6_K) {
            for (int g16 = 0; g16 < 16; ++g16) {
                const int sbase = g16 * 16;
                int dot[2][2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[2];
                uint4 xv[2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri)
                    wv[ri] = *reinterpret_cast<const uint4*>(sw + rloc[ri] * kRowStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti)
                    xv[ti] = *reinterpret_cast<const uint4*>(sxp + tloc[ti] * kTokStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        int dp = 0;
                        dp = i8_sdot4(wv[ri].x, xv[ti].x, dp);
                        dp = i8_sdot4(wv[ri].y, xv[ti].y, dp);
                        dp = i8_sdot4(wv[ri].z, xv[ti].z, dp);
                        dp = i8_sdot4(wv[ri].w, xv[ti].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const float ws = sws[rloc[ri] * 16 + g16];
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + (g16 >> 1)];
                        accf[ri][ti] += ws * xs * float(dot[ri][ti]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int grow = row_base + rloc[ri];
        if (grow >= rows) continue;
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int gt = token_base + tloc[ti];
            if (gt >= tokens) continue;
            out[std::uint64_t(gt) * out_stride + grow] = accf[ri][ti];
        }
    }
}


/**
 * @brief Type traits for the A8 64x128 tiled prefill kernel (`matmul_i8_tiled64_kernel`).
 *
 * `A8Tiled64Type`: GGUF types staged into int8 by the kernel.
 * `A8Group16`: 16 groups of 16 values per 256-value tile (per-16 scales); false = 8 groups
 *   of 32 values (per-32 scales).
 * `A8HasMin`: affine form `w = scale * code - min`; needs activation sums for the min term.
 * `A8HostSum`: the min term uses the host-computed per-32 activation sums `sumq`.
 */
/**
 * @brief Runtime-queryable form of the A8 tiled64 type set.
 *
 * Kept as one constexpr function so the support predicate for the dispatcher
 * (`ggml_i8_dense_type_supported`) and the kernel's `A8Tiled64Type` trait can never drift
 * apart.
 */
constexpr bool a8_tiled64_type_id(std::uint32_t type) {
    return type == kQ4_0 || type == kQ4_1 || type == kQ5_0 || type == kQ5_1 ||
           type == kQ8_0 || type == kIQ4_NL || type == kMXFP4 ||
           type == kQ2_K || type == kQ3_K || type == kQ4_K || type == kQ5_K ||
           type == kQ6_K ||
           type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS || type == kIQ3_S ||
           type == kIQ2_S || type == kIQ4_XS || type == kIQ1_S || type == kIQ1_M ||
           type == kTQ1_0 || type == kTQ2_0 || type == kQ2_0 || type == kPQ2_0 ||
           type == kPTQ1_0 || type == kNVFP4 || type == kIQ2_XXS_128 || type == kIQ2_XS_128 ||
           type == kQ4_0_ROCMFP4 || type == kQ4_0_ROCMFP4_FAST || type == kQ4_0_ROCMI4 ||
           type == kQ6_0_ROCMFPX || type == kQ8_0_ROCMFPX || type == kQ3_0_ROCMFPX ||
           type == kQ2_0_ROCMFPX;
}


template <std::uint32_t Type> struct A8Tiled64Type {
    static constexpr bool value = a8_tiled64_type_id(Type);
};


template <std::uint32_t Type> struct A8Group16 {
    static constexpr bool value =
        Type == kQ2_K || Type == kQ3_K || Type == kQ6_K ||
        Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS || Type == kIQ3_S ||
        Type == kIQ2_S || Type == kIQ4_XS || Type == kIQ1_M ||
        Type == kTQ1_0 || Type == kTQ2_0 || Type == kQ2_0 || Type == kPQ2_0 ||
        Type == kPTQ1_0 || Type == kNVFP4 || Type == kIQ2_XXS_128 || Type == kIQ2_XS_128 ||
        Type == kQ4_0_ROCMFP4 || Type == kQ6_0_ROCMFPX || Type == kQ3_0_ROCMFPX ||
        Type == kQ2_0_ROCMFPX;
};


template <std::uint32_t Type> struct A8HasMin {
    static constexpr bool value =
        Type == kQ4_K || Type == kQ5_K || Type == kQ2_K ||
        Type == kQ4_1 || Type == kQ5_1 || Type == kIQ1_S;
};


template <std::uint32_t Type> struct A8HostSum {
    static constexpr bool value =
        Type == kQ4_K || Type == kQ5_K ||
        Type == kQ4_1 || Type == kQ5_1 || Type == kIQ1_S;
};


/// @brief Pack one signed int8 code into byte `t` of a little-endian 64-bit code word.
__device__ __forceinline__ std::uint64_t a8_pack_code(std::uint64_t acc, int t, int code) {
    return acc | (std::uint64_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(code)))
                   << (8 * t));
}


/// @brief Map a 4-bit FP4 (E2M1) code to twice its value as a signed integer in [-12, 12].
__device__ __forceinline__ int a8_e2m1_code2(unsigned nib) {
    const unsigned e = (nib >> 1) & 3u;
    const unsigned m = nib & 1u;
    const int mag = (e == 0u ? 0 : (1 << e)) +
                     int(m) * (e == 0u ? 1 : int(1u << (e - 1u)));
    return (nib & 8u) ? -mag : mag;
}


/**
 * @brief Stage the int8 weight tile and scale/min tiles for one 256-wide K block.
 *
 * Covers every A8 tiled64 type except the original Q4_K/Q5_K/Q6_K/Q8_0 staging (which stays
 * inline in the kernel). Lane l owns the eight consecutive values [8*l, 8*l+8) (or the IQ2/IQ1
 * 32*ib + 8*il ordering) and writes them as signed int8 codes to the logical-K position in
 * `sw[rr*272]`. Scales are written to the kernel's permuted `[group][row]` layout
 * (`perm = ((rr & 15) << 2) | (rr >> 4)`). IQ grid/sign tables come from `tab`, which the
 * kernel mirrors into shared memory where the LDS budget allows.
 *
 * @param w           Base pointer of the weight matrix.
 * @param w_row_bytes Bytes per logical row for this type and k.
 * @param rows        Logical row count of the matrix.
 * @param row_base    First row of this 64-row block.
 * @param warp        Warp index within the block.
 * @param lane        Lane index within the warp.
 * @param kRowsPerWarp Rows staged per warp (4 for TOKS=128, 8 for TOKS=64).
 * @param k0          First K index of the current 256-wide block.
 * @param sw          Shared int8 tile (64 x 272).
 * @param sws         Shared scale tile ([8 or 16] x 64).
 * @param swm         Shared min tile ([8 or 16] x 64) or nullptr-equivalent when unused.
 * @param tab         IQ lookup tables (shared copies where mirrored).
 */
template <std::uint32_t Type, bool UseSidecar = false>
__device__ __forceinline__ void stage_i8_tiled64_extra(
    const std::uint8_t* __restrict__ w, std::uint64_t w_row_bytes, int rows, int row_base,
    int warp, int lane, int kRowsPerWarp, int k0, std::int8_t* sw, float* sws, float* swm,
    const IqTables& tab, const std::uint8_t* __restrict__ sidecar) {
    constexpr int kRows = 64;
    constexpr int kRowStride = 272;
    static_assert(A8Tiled64Type<Type>::value && Type != kQ4_K && Type != kQ5_K &&
                  Type != kQ6_K && Type != kQ8_0, "stage_i8_tiled64_extra type");
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int rr = warp * kRowsPerWarp + j;
        const int grow = row_base + rr;
        const int perm = ((rr & 15) << 2) | (rr >> 4);
        std::int8_t* dst = sw + rr * kRowStride;
        if (grow >= rows) {
#pragma unroll
            for (int t = 0; t < 16; ++t)
                *reinterpret_cast<uint4*>(dst + 16 * t) = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const std::uint8_t* wrow = w + std::uint64_t(grow) * w_row_bytes;
        const int s = lane >> 2;
        const int q = lane & 3;
        const int v0 = 8 * q;
        const int il = lane >> 3;
        const int ib = lane & 7;
        if constexpr (Type == kQ4_0 || Type == kQ4_1 || Type == kQ5_0 || Type == kQ5_1) {
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 5) + s) * BlockBytes<Type>::value;
            const bool hi = v0 >= 16;
            std::uint64_t codes = 0;
            if constexpr (Type == kQ4_0 || Type == kQ4_1) {
                const std::uint8_t* qs = blk + (Type == kQ4_0 ? 2 : 4);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int nib = hi ? (int(qs[(v0 & 15) + t]) >> 4)
                                        : (int(qs[v0 + t]) & 15);
                    const int code = (Type == kQ4_0) ? (nib - 8) : nib;
                    codes = a8_pack_code(codes, t, code);
                }
            } else {
                const std::uint32_t qh =
                    detail::load_bytes<std::uint32_t>(blk + (Type == kQ5_0 ? 2 : 4));
                const std::uint8_t* qs = blk + (Type == kQ5_0 ? 6 : 8);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int pos = v0 + t;
                    const int nib = hi ? (int(qs[(v0 & 15) + t]) >> 4)
                                        : (int(qs[v0 + t]) & 15);
                    const int qv = nib | (int((qh >> pos) & 1u) << 4);
                    const int code = (Type == kQ5_0) ? (qv - 16) : qv;
                    codes = a8_pack_code(codes, t, code);
                }
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                const float d = detail::half_at(blk);
                sws[s * kRows + perm] = d;
                if constexpr (Type == kQ4_1 || Type == kQ5_1) {
                    swm[s * kRows + perm] = -detail::half_at(blk + 2);
                }
            }
        } else if constexpr (Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST ||
                             Type == kQ4_0_ROCMI4) {
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 5) + s) * BlockBytes<Type>::value;
            const bool hi = v0 >= 16;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const unsigned byte = hi ? blk[(v0 & 15) + t] : blk[v0 + t];
                const unsigned nib = hi ? (byte >> 4) : (byte & 15u);
                const int code = (Type == kQ4_0_ROCMI4) ? rocmi4_nibble_signed(nib)
                                                         : rocmfp4_decode_code(nib);
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if constexpr (Type == kQ4_0_ROCMFP4) {
                if ((lane & 1) == 0)
                    sws[(lane >> 1) * kRows + perm] =
                        rocmfpx_scale_half_f32(blk[16 + ((lane >> 1) & 1)]);
            } else if (q == 0) {
                sws[s * kRows + perm] = rocmfpx_scale_half_f32(blk[16]);
            }
        } else if constexpr (Type == kQ8_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 33;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t)
                codes = a8_pack_code(codes, t, int(static_cast<std::int8_t>(blk[v0 + t])));
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0)
                sws[s * kRows + perm] = rocmfpx_scale_half_f32(blk[32]);
        } else if constexpr (Type == kQ2_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 10;
            const int half = q >> 1;
            const int j0 = 8 * (q & 1);
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j0 + t;
                const unsigned byte = blk[half * 4 + (jj >> 2)];
                const int code = rocmfpx_fp2_code((byte >> (2 * (jj & 3))) & 3u);
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] =
                    rocmfpx_scale_half_f32(blk[8 + half]);
        } else if constexpr (Type == kQ3_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 14;
            const std::uint8_t* g = blk + q * 3;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                unsigned c = 0;
                if (t == 0) c = g[0] & 7u;
                else if (t == 1) c = (g[0] >> 3) & 7u;
                else if (t == 2) c = ((g[0] >> 6) & 3u) | ((g[1] & 1u) << 2);
                else if (t == 3) c = (g[1] >> 1) & 7u;
                else if (t == 4) c = (g[1] >> 4) & 7u;
                else if (t == 5) c = ((g[1] >> 7) & 1u) | ((g[2] & 3u) << 1);
                else if (t == 6) c = (g[2] >> 2) & 7u;
                else c = (g[2] >> 5) & 7u;
                codes = a8_pack_code(codes, t, rocmfpx_fp3_code(c));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] =
                    rocmfpx_scale_half_f32(blk[12 + (q >> 1)]);
        } else if constexpr (Type == kQ6_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 26;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jv = 8 * q + t;
                const int grp = jv >> 2;
                const int ln = jv & 3;
                const std::uint8_t* g = blk + grp * 3;
                unsigned c = 0;
                if (ln == 0) c = g[0] & 63u;
                else if (ln == 1) c = ((g[0] >> 6) & 3u) | ((g[1] & 15u) << 2);
                else if (ln == 2) c = ((g[1] >> 4) & 15u) | ((g[2] & 3u) << 4);
                else c = (g[2] >> 2) & 63u;
                codes = a8_pack_code(codes, t, rocmfpx_fp6_code(c));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] =
                    rocmfpx_scale_half_f32(blk[24 + (q >> 1)]);
        } else if constexpr (Type == kIQ4_NL) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 18;
            const std::uint8_t* qs = blk + 2;
            const bool hi = v0 >= 16;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = hi ? (int(qs[(v0 & 15) + t]) >> 4)
                                    : (int(qs[v0 + t]) & 15);
                codes = a8_pack_code(codes, t, int(tab.iq4nl[nib]));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) sws[s * kRows + perm] = detail::half_at(blk);
        } else if constexpr (Type == kMXFP4) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 17;
            const std::uint8_t* qs = blk + 1;
            const int base = (q & 1) * 8;
            const std::uint32_t q0 = detail::load_bytes<std::uint32_t>(qs + base);
            const std::uint32_t q1 = detail::load_bytes<std::uint32_t>(qs + base + 4);
            const bool hi = q >= 2;
            const std::uint32_t c0 =
                mxfp4_code2_lookup4(hi ? ((q0 >> 4) & 0x0F0F0F0Fu)
                                         : (q0 & 0x0F0F0F0Fu));
            const std::uint32_t c1 =
                mxfp4_code2_lookup4(hi ? ((q1 >> 4) & 0x0F0F0F0Fu)
                                         : (q1 & 0x0F0F0F0Fu));
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) =
                std::uint64_t(c0) | (std::uint64_t(c1) << 32);
            if (q == 0)
                sws[s * kRows + perm] = mxfp4_e8m0(blk[0]) * 0.5f;
        } else if constexpr (Type == kIQ1_S) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 50;
            const std::uint16_t qh = detail::load_bytes<std::uint16_t>(blk + 34 + 2 * s);
            const std::uint32_t idx =
                std::uint32_t(blk[2 + 4 * s + q]) |
                (std::uint32_t((qh >> (3 * q)) & 7u) << 8);
            const std::uint32_t grid = tab.iq1s_grid[idx];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int code = (t < 4) ? int((grid >> (8 * t)) & 0x0Fu)
                                          : int((grid >> (8 * (t - 4) + 4)) & 0x0Fu);
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                const float factor =
                    detail::half_at(blk) * float(2 * ((qh >> 12) & 7u) + 1u);
                const float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
                sws[s * kRows + perm] = factor;
                swm[s * kRows + perm] = -factor * delta;
            }
        } else if constexpr (Type == kIQ4_XS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 136;
            const unsigned sh = detail::load_bytes<std::uint16_t>(blk + 2);
            const unsigned ls =
                ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
                (((sh >> (2 * s)) & 3u) << 4);
            const float d = detail::half_at(blk) * float(int(ls) - 32);
            const std::uint8_t* qp = blk + 8 + 16 * s + 8 * (q & 1);
            const bool hi = q >= 2;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = hi ? int(qp[t] >> 4) : int(qp[t] & 15u);
                codes = a8_pack_code(codes, t, int(tab.iq4nl[nib]));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                sws[(2 * s) * kRows + perm] = d;
                sws[(2 * s + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ3_XXS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 98;
            const std::uint32_t aux = detail::load_bytes<std::uint32_t>(blk + 66 + 4 * s);
            const std::uint32_t signs = tab.signs[(aux >> (7 * q)) & 127u];
            const float d = detail::half_at(blk) * (0.5f + float(aux >> 28)) * 0.5f;
            std::uint64_t codes = 0;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const std::uint32_t grid =
                    tab.iq3xxs_grid[blk[2 + 8 * s + 2 * q + g]];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int gv = int((grid >> (8 * jj)) & 0xFFu);
                    const bool neg = ((signs >> (4 * g + jj)) & 1u) != 0u;
                    codes = a8_pack_code(codes, 4 * g + jj, neg ? -gv : gv);
                }
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                sws[(2 * s) * kRows + perm] = d;
                sws[(2 * s + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ3_S) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 110;
            const int qh = blk[66 + s];
            const int g0 = 2 * q;
            const int n0 = blk[2 + 8 * s + g0] | (((qh >> g0) & 1) << 8);
            const int n1 = blk[2 + 8 * s + g0 + 1] | (((qh >> (g0 + 1)) & 1) << 8);
            const std::uint32_t grid0 = tab.iq3s_grid[n0];
            const std::uint32_t grid1 = tab.iq3s_grid[n1];
            const unsigned sign_byte = blk[74 + 4 * s + q];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gv0 = int((grid0 >> (8 * t)) & 0xFFu);
                const int gv1 = int((grid1 >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t,
                                      ((sign_byte >> t) & 1u) ? -gv0 : gv0);
                codes = a8_pack_code(codes, t + 4,
                                      ((sign_byte >> (t + 4)) & 1u) ? -gv1 : gv1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                const int sc = (int(blk[106 + (s >> 1)]) >> (4 * (s & 1))) & 15;
                const float d = detail::half_at(blk) * float(1 + 2 * sc);
                sws[(2 * s) * kRows + perm] = d;
                sws[(2 * s + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_S) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 82;
            const unsigned qh = blk[66 + s];
            const int gi = blk[2 + 4 * s + q] | ((qh << (8 - 2 * q)) & 0x300);
            const std::uint64_t grid = tab.iq2s_grid[gi];
            const unsigned sign_byte = blk[34 + 4 * s + q];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t,
                                      ((sign_byte >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((q & 1) == 0) {
                const unsigned sc = blk[74 + s];
                const float d =
                    detail::half_at(blk) *
                    (0.5f + float(q < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
                sws[(2 * s + (q >> 1)) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_XXS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 66;
            const std::uint8_t* q2 = blk + 2 + 8 * ib;
            const std::uint32_t aux32 = detail::load_bytes<std::uint32_t>(q2 + 4);
            const std::uint32_t signs = tab.signs[(aux32 >> (7 * il)) & 127u];
            const std::uint64_t grid = tab.iq2xxs_grid[q2[il]];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 32 * ib + 8 * il) = codes;
            if (il == 0) {
                const float d =
                    detail::half_at(blk) * (0.5f + float(aux32 >> 28)) * 0.25f;
                sws[(2 * ib) * kRows + perm] = d;
                sws[(2 * ib + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_XS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 74;
            const std::uint16_t q2 =
                detail::load_bytes<std::uint16_t>(blk + 2 + 8 * ib + 2 * il);
            const std::uint32_t signs = tab.signs[q2 >> 9];
            const std::uint64_t grid = tab.iq2xs_grid[q2 & 511u];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 32 * ib + 8 * il) = codes;
            if ((il & 1) == 0) {
                const std::uint8_t sc = blk[66 + ib];
                const float d =
                    detail::half_at(blk) *
                    (0.5f + float((sc >> (4 * (il >> 1))) & 0xF)) * 0.25f;
                sws[(2 * ib + (il >> 1)) * kRows + perm] = d;
            }
        } else if constexpr (Type == kQ3_K) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 110;
            const int h = s >> 2;
            const int jj = s & 3;
            const std::uint8_t* lop = blk + 32 + 32 * h + 8 * q;
            const std::uint8_t* hip = blk + 8 * q;
            const int sh = 4 * h + jj;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int low = (int(lop[t]) >> (2 * jj)) & 3;
                const int high = (int(hip[t]) >> sh) & 1;
                codes = a8_pack_code(codes, t, low + 4 * high - 4);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0) {
                const int kk = ((lane >> 1) & 7) | ((lane >> 4) << 3);
                const int sc =
                    int(((blk[96 + (kk & 7)] >> (4 * (kk >> 3))) & 15u) |
                        (((blk[104 + (kk & 3)] >> (2 * (kk >> 2))) & 3u) << 4)) - 32;
                sws[kk * kRows + perm] = detail::half_at(blk + 108) * float(sc);
            }
        } else if constexpr (Type == kQ2_K) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 84;
            const int h = s >> 2;
            const int jj = s & 3;
            const std::uint8_t* cp = blk + 16 + 32 * h + 8 * q;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int code = (int(cp[t]) >> (2 * jj)) & 3;
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0) {
                const int g = lane >> 1;
                const unsigned sc = blk[g];
                sws[g * kRows + perm] = detail::half_at(blk + 80) * float(sc & 15u);
                swm[g * kRows + perm] = detail::half_at(blk + 82) * float(sc >> 4);
            }
        } else if constexpr (Type == kIQ1_M) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 56;
            const std::uint8_t* qs = blk;
            const std::uint8_t* qh = blk + 32;
            const std::uint8_t* sbytes = blk + 48;
            const std::uint16_t sc0 = detail::load_bytes<std::uint16_t>(sbytes + 0);
            const std::uint16_t sc1 = detail::load_bytes<std::uint16_t>(sbytes + 2);
            const std::uint16_t sc2 = detail::load_bytes<std::uint16_t>(sbytes + 4);
            const std::uint16_t sc3 = detail::load_bytes<std::uint16_t>(sbytes + 6);
            const std::uint16_t sc[4] = {sc0, sc1, sc2, sc3};
            const std::uint16_t scale_bits =
                std::uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                               ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float scale_f16 = detail::half_at(
                reinterpret_cast<const std::uint8_t*>(&scale_bits));
            const int ib16 = 2 * ib + (il >> 1);
            const float d =
                scale_f16 * float(2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7) + 1);
            const std::uint8_t qhb = qh[2 * ib + (il >> 1)];
            const int shift = 4 * (il & 1);
            const int off = (qhb & (0x08u << shift)) ? -9 : -7;
            const std::uint32_t grid_index =
                std::uint32_t(qs[4 * ib + il]) | (std::uint32_t((qhb >> shift) & 7) << 8);
            const std::uint32_t grid = tab.iq1s_grid[grid_index];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int q0 = int((grid >> (8 * t)) & 0x0Fu);
                const int q1 = int((grid >> (8 * t + 4)) & 0x0Fu);
                codes = a8_pack_code(codes, t, 8 * q0 + off);
                codes = a8_pack_code(codes, t + 4, 8 * q1 + off);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 32 * ib + 8 * il) = codes;
            if ((il & 1) == 0)
                sws[(2 * ib + (il >> 1)) * kRows + perm] = d * 0.125f;
        } else if constexpr (Type == kTQ1_0) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 54;
            static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jv = 8 * lane + t;
                int n = 0, byte = 0;
                if (jv < 160) {
                    n = jv / 32;
                    byte = blk[jv - n * 32];
                } else if (jv < 240) {
                    const int jj = jv - 160;
                    n = jj / 16;
                    byte = blk[32 + jj - n * 16];
                } else {
                    const int jj = jv - 240;
                    n = jj / 4;
                    byte = blk[48 + (jj & 3)];
                }
                const std::uint8_t qv = static_cast<std::uint8_t>(byte * kPow3[n]);
                const int xi = (int(qv) * 3) >> 8;
                codes = a8_pack_code(codes, t, xi - 1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (lane < 16) sws[lane * kRows + perm] = detail::half_at(blk + 52);
        } else if constexpr (Type == kTQ2_0) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 66;
            const int chunk = (8 * lane) >> 7;
            const int sh = 2 * (((8 * lane) & 127) >> 5);
            const int m0 = (8 * lane) & 31;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int code = int((blk[chunk * 32 + m0 + t] >> sh) & 3u) - 1;
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (lane < 16) sws[lane * kRows + perm] = detail::half_at(blk + 64);
        } else if constexpr (Type == kQ2_0) {
            const int b = lane >> 3;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 6) + b) * 18;
            const std::uint8_t* qs = blk + 2;
            const int j0 = 8 * (lane & 7);
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j0 + t;
                const int code = (int(qs[jj >> 2]) >> (2 * (jj & 3))) & 3;
                codes = a8_pack_code(codes, t, code - 1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 7) == 0) {
                const float d = detail::half_at(blk);
                for (int g = 0; g < 4; ++g) sws[(4 * b + g) * kRows + perm] = d;
            }
        } else if constexpr (Type == kPQ2_0) {
            const int b = lane >> 4;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 34;
            const std::uint8_t* qs = blk + 2;
            const int j0 = 8 * (lane & 15);
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j0 + t;
                const int code = (int(qs[jj >> 2]) >> (2 * (jj & 3))) & 3;
                codes = a8_pack_code(codes, t, code - 1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 15) == 0) {
                const float d = detail::half_at(blk);
                for (int g = 0; g < 8; ++g) sws[(8 * b + g) * kRows + perm] = d;
            }
        } else if constexpr (Type == kPTQ1_0) {
            const int b = lane >> 4;
            const int lb = lane & 15;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 28;
            std::uint64_t codes = 0;
            if constexpr (UseSidecar && Type == kPTQ1_0) {
                // Pre-decoded trit sidecar: 32 bytes per 128-value block, 4 trits per
                // byte. This lane owns values [8*lb, 8*lb+8) = bytes [2*lb, 2*lb+2).
                const std::uint64_t blocks = std::uint64_t(w_row_bytes / 28u);
                const std::uint8_t* sc =
                    sidecar + (std::uint64_t(grow) * blocks +
                                std::uint64_t((k0 >> 7) + b)) * 32u + std::size_t(2 * lb);
                const std::uint16_t packed = detail::load_bytes<std::uint16_t>(sc);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int digit = int((packed >> (2 * t)) & 3u);
                    codes = a8_pack_code(codes, t, digit - 1);
                }
            } else {
                static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
                // Each lane owns the 8 consecutive values [8*lb, 8*lb+8) inside the 128-value
                // block (lb = lane & 15). The 5-trit byte layout (16/8/2 values per byte for
                // j<80 / j<120 / j>=120) makes both the byte source and the trit group
                // constant per lane: lb<10 reads blk[t] with group lb>>1, 10<=lb<15 reads
                // blk[16+t] with group lb-10, and lb==15 reads blk[24+(t&1)] with group t>>1.
                // Hoisting that selection out of the unrolled loop removes 8 divisions and
                // 8 three-way branches per row per K-block.
                const std::uint8_t* p = blk + (lb < 10 ? 8 * (lb & 1) : (lb < 15 ? 16 : 24));
                const unsigned pow_lane = lb < 10 ? unsigned(kPow3[lb >> 1])
                                                  : unsigned(kPow3[lb < 15 ? lb - 10 : 0]);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const unsigned qv = (lb == 15) ? p[t & 1] : p[t];
                    const unsigned pw = (lb == 15) ? unsigned(kPow3[t >> 1]) : pow_lane;
                    const unsigned rem = (qv * pw) & 0xFFu;
                    const int digit = int((rem * 3u) >> 8);
                    codes = a8_pack_code(codes, t, digit - 1);
                }
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 15) == 0) {
                const float d = detail::half_at(blk + 26);
                for (int g = 0; g < 8; ++g) sws[(8 * b + g) * kRows + perm] = d;
            }
        } else if constexpr (Type == kNVFP4) {
            const int b = lane >> 3;
            const int sub = (lane >> 1) & 3;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 6) + b) * 36;
            const int j16 = (lane & 1) * 8;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j16 + t;
                const unsigned byte = blk[4 + sub * 8 + (jj & 7)];
                const unsigned nib = (jj < 8) ? (byte & 15u) : (byte >> 4);
                codes = a8_pack_code(codes, t, a8_e2m1_code2(nib));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] = nvfp4_ue4m3(blk[sub]) * 0.5f;
        } else if constexpr (Type == kIQ2_XXS_128) {
            const int b = lane >> 4;
            const int lb = lane & 15;
            const int sub = lb >> 2;
            const int l = lb & 3;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 34;
            const std::uint8_t* q2 = blk + 2 + 8 * sub;
            const std::uint32_t q2_lo = detail::load_bytes<std::uint32_t>(q2);
            const std::uint32_t q2_hi = detail::load_bytes<std::uint32_t>(q2 + 4);
            const std::uint32_t signs = tab.signs[(q2_hi >> (7 * l)) & 127u];
            const std::uint64_t grid = tab.iq2xxs_grid[(q2_lo >> (8 * l)) & 0xFFu];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 128 * b + 32 * sub + 8 * l) = codes;
            if (l == 0) {
                const float d =
                    detail::half_at(blk) * 0.25f * (0.5f + float(q2_hi >> 28));
                sws[(8 * b + 2 * sub) * kRows + perm] = d;
                sws[(8 * b + 2 * sub + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_XS_128) {
            const int b = lane >> 4;
            const int lb = lane & 15;
            const int sub = lb >> 1;
            const int kbit = lb & 1;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 38;
            const std::uint16_t q2 =
                detail::load_bytes<std::uint16_t>(blk + 2 + 2 * (2 * sub + kbit));
            const std::uint32_t signs = tab.signs[q2 >> 9];
            const std::uint64_t grid = tab.iq2xs_grid[q2 & 511u];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 128 * b + 16 * sub + 8 * kbit) = codes;
            if (kbit == 0) {
                const int lsc =
                    (int(blk[34 + (sub >> 1)]) >> (4 * (sub & 1))) & 15;
                const float d = detail::half_at(blk) * 0.25f * (0.5f + float(lsc));
                sws[(8 * b + sub) * kRows + perm] = d;
            }
        } else {
            static_assert(Type == 0xFFFFFFFFu,
                          "stage_i8_tiled64_extra: unsupported type");
        }
    }
}


// Dense prefill i8 GEMM: 64 rows x 64 tokens per block (256 threads, 4 rows x 4 tokens
// per thread). Rows and tokens owned by a thread are strided by 16 so each LDS b128 access
// sees the minimum bank spread, while the per-32 (Q5_K) or per-16 (Q6_K) scales are stored
// in a matching permuted [s][64] layout and loaded as one float4 per row/token group.
// Weight blocks are preloaded for all 8 rows per warp before decode to hide global latency.
// Occupancy target for the A8 tiled64 kernel. Six waves/EU is achievable for every
// tiled64 type except Q2_K, IQ2_XXS and IQ2_XS at TOKS=64, whose LDS footprint (16
// scale/min groups plus the mirrored IQ tables) caps them at four waves/EU; asking
// for six there only makes the device linker warn.
template <std::uint32_t Type> struct A8Tiled64Waves {
    static constexpr int value =
        (Type == kQ2_K || Type == kIQ2_XXS || Type == kIQ2_XS) ? 4 : 6;
};


template <std::uint32_t Type, int TOKS, bool UseSidecar = false>
__launch_bounds__(16 * (TOKS / 4))
__attribute__((amdgpu_waves_per_eu(A8Tiled64Waves<Type>::value, 8)))
__global__ void matmul_i8_tiled64_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, const std::int32_t* __restrict__ sumq, int tokens,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end,
    const std::uint8_t* __restrict__ sidecar) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(A8Tiled64Type<Type>::value, "matmul_i8_tiled64_kernel type");
    constexpr int kRowStride = 272;
    constexpr int kRows = 64;
    constexpr int kToks = TOKS;
    constexpr int kThreads = 16 * (TOKS / 4);
    constexpr int kNT = TOKS / 4;
    constexpr int kRowsPerWarp = kRows / (kThreads / 32);
    constexpr int kGroups = A8Group16<Type>::value ? 16 : 8;
    constexpr int kTabWords = iq_table_words<Type>();
    // IQ2_S (8 KiB), IQ1_S and IQ1_M (8 KiB) tables plus the 128-token tile exceed the 64 KiB
    // workgroup LDS limit on gfx1031; those three types read the global constant tables.
    constexpr bool kMirrorIq =
        Type != kIQ2_S && Type != kIQ1_S && Type != kIQ1_M;
    constexpr int kTabGridWords = (kMirrorIq && kTabWords > 0) ? kTabWords : 1;
    __shared__ std::uint32_t s_iq_grid[kTabGridWords];
    __shared__ std::uint8_t s_iq_signs[kMirrorIq && kTabWords > 0 ? 128 : 1];
    __shared__ std::int8_t s_iq4nl[kMirrorIq && (Type == kIQ4_NL || Type == kIQ4_XS) ? 16 : 1];
    __shared__ __align__(16) std::int8_t sw[kRows * kRowStride];
    __shared__ __align__(16) std::int8_t sxp[kToks * kRowStride];
    __shared__ __align__(16) float sws[kGroups * kRows];
    __shared__ __align__(16) float swm[A8HasMin<Type>::value ? kGroups * kRows : 1];
    __shared__ __align__(16) float sxs[8 * kToks];
    __shared__ __align__(16) std::int32_t ssum[A8HostSum<Type>::value ? 8 * kToks : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int il = lane >> 3;
    const int ir = lane & 7;
    const int tr = (warp & 7) * 2 + (lane >> 4);
    const int tt = (warp >> 3) * 16 + (lane & 15);
    const int row_base = int(blockIdx.y) * kRows;
    const int token_base = int(blockIdx.x) * kToks;
    const int blocks512 = k >> 5;
    std::uint64_t w_row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        w_row_bytes = std::uint64_t(k >> 8) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        w_row_bytes = std::uint64_t(k >> 5) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        w_row_bytes = std::uint64_t(k >> 6) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        w_row_bytes = std::uint64_t(k >> 7) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        w_row_bytes = std::uint64_t(k >> 6) * 36;
    else
        w_row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    IqTables iq_tab = iq_tables_global();
    if constexpr (kMirrorIq &&
                  (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS)) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, kThreads);
        // The shared table copies must be visible before the first K-block staging reads
        // them; the k0 loop only synchronizes before compute, not before staging.
        __syncthreads();
    }
    const int bit0 = 2 * il, bit1 = 2 * il + 1;
    const std::uint32_t mask0 = 0x01010101u << bit0;
    const std::uint32_t mask1 = 0x01010101u << bit1;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += 256) {
        const int rem = min(256, k - k0);
        if (k0 > 0) __syncthreads();
        // Weight staging: warp owns rows warp*8 + 0..7.
        if constexpr (Type == kQ4_K) {
            uint4 head[kRowsPerWarp];
            std::uint32_t q4v[kRowsPerWarp];
            const bool full = row_base + kRows <= rows;
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int grow = row_base + warp * kRowsPerWarp + j;
                if (full || grow < rows) {
                    const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t(k0 >> 8) * 144;
                    head[j] = *reinterpret_cast<const uint4*>(blk);
                    q4v[j] = detail::load_bytes<std::uint32_t>(blk + 16 + 32 * il + 4 * ir);
                } else {
                    head[j] = make_uint4(0u, 0u, 0u, 0u);
                    q4v[j] = 0u;
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                std::int8_t* dst = sw + rr * kRowStride;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = q4v[j] & 0x0F0F0F0Fu;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) =
                    (q4v[j] >> 4) & 0x0F0F0F0Fu;
                if (ir == 0) {
                    const float dall = dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x));
                    const float dmin = dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x >> 16));
                    int sc0, mn0, sc1, mn1;
                    detail::k_scale_min6(head[j].y, head[j].z, head[j].w, il, sc0, mn0, sc1,
                                         mn1);
                    const int perm = ((rr & 15) << 2) | (rr >> 4);
                    sws[(2 * il) * kRows + perm] = dall * float(sc0);
                    swm[(2 * il) * kRows + perm] = dmin * float(mn0);
                    sws[(2 * il + 1) * kRows + perm] = dall * float(sc1);
                    swm[(2 * il + 1) * kRows + perm] = dmin * float(mn1);
                }
            }
        } else if constexpr (Type == kQ5_K) {
            uint4 head[kRowsPerWarp];
            std::uint32_t q4v[kRowsPerWarp], qh4v[kRowsPerWarp];
            if (row_base + kRows <= rows) {
#pragma unroll
                for (int j = 0; j < kRowsPerWarp; ++j) {
                    const int grow = row_base + warp * kRowsPerWarp + j;
                    const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t(k0 >> 8) * 176;
                    head[j] = *reinterpret_cast<const uint4*>(blk);
                    q4v[j] = detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                    qh4v[j] = detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kRowsPerWarp; ++j) {
                    const int grow = row_base + warp * kRowsPerWarp + j;
                    if (grow < rows) {
                        const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                                  std::uint64_t(k0 >> 8) * 176;
                        head[j] = *reinterpret_cast<const uint4*>(blk);
                        q4v[j] = detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                        qh4v[j] = detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                    } else {
                        head[j] = make_uint4(0u, 0u, 0u, 0u);
                        q4v[j] = 0u;
                        qh4v[j] = 0u;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                std::int8_t* dst = sw + rr * kRowStride;
                std::uint32_t hb0 = qh4v[j] & mask0;
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4v[j] & mask1;
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                const std::uint32_t lo = (q4v[j] & 0x0F0F0F0Fu) | hb0;
                const std::uint32_t hi = ((q4v[j] >> 4) & 0x0F0F0F0Fu) | hb1;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) = hi;
                if (ir == 0) {
                    const float dall =
                        dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x));
                    const float dmin =
                        dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x >> 16));
                    int sc0, mn0, sc1, mn1;
                    detail::k_scale_min6(head[j].y, head[j].z, head[j].w, il, sc0, mn0, sc1,
                                         mn1);
                    const int perm = ((rr & 15) << 2) | (rr >> 4);
                    sws[(2 * il) * kRows + perm] = dall * float(sc0);
                    swm[(2 * il) * kRows + perm] = dmin * float(mn0);
                    sws[(2 * il + 1) * kRows + perm] = dall * float(sc1);
                    swm[(2 * il + 1) * kRows + perm] = dmin * float(mn1);
                }
            }
        } else if constexpr (Type == kQ6_K) {
            const int c0 = lane;
            const int c1 = lane + 32;
            const int g0 = c0 >> 2, g1 = c1 >> 2;
            const int kk = lane & 3;
            const int ip0 = g0 >> 3, h0 = g0 & 7;
            const int ip1 = g1 >> 3, h1 = g1 & 7;
            const int ql0 = 64 * ip0 + ((h0 & 2) ? 32 : 0) + (h0 & 1) * 16 + 4 * kk;
            const int qh0 = 32 * ip0 + (h0 & 1) * 16 + 4 * kk;
            const int sh0 = (h0 >= 4 ? 4 : 0) + ((h0 & 2) ? 2 : 0);
            const int ql1 = 64 * ip1 + ((h1 & 2) ? 32 : 0) + (h1 & 1) * 16 + 4 * kk;
            const int qh1 = 32 * ip1 + (h1 & 1) * 16 + 4 * kk;
            const int sh1 = (h1 >= 4 ? 4 : 0) + ((h1 & 2) ? 2 : 0);
            std::uint32_t ql0v[kRowsPerWarp], qh0v[kRowsPerWarp], ql1v[kRowsPerWarp], qh1v[kRowsPerWarp];
            float d0v[kRowsPerWarp];
            std::int8_t sc0v[kRowsPerWarp], sc1v[kRowsPerWarp];
            const bool full = row_base + kRows <= rows;
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int grow = row_base + warp * kRowsPerWarp + j;
                ql0v[j] = qh0v[j] = ql1v[j] = qh1v[j] = 0u;
                d0v[j] = 0.0f;
                sc0v[j] = sc1v[j] = 0;
                if (full || grow < rows) {
                    const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t(k0 >> 8) * 210;
                    ql0v[j] = detail::load_bytes<std::uint32_t>(blk + ql0);
                    qh0v[j] = detail::load_bytes<std::uint32_t>(blk + 128 + qh0);
                    ql1v[j] = detail::load_bytes<std::uint32_t>(blk + ql1);
                    qh1v[j] = detail::load_bytes<std::uint32_t>(blk + 128 + qh1);
                    d0v[j] = detail::half_at(blk + 208);
                    sc0v[j] = static_cast<std::int8_t>(blk[192 + g0]);
                    sc1v[j] = static_cast<std::int8_t>(blk[192 + g1]);
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                std::int8_t* dst = sw + rr * kRowStride;
                {
                    const std::uint32_t nib = (h0 >= 4) ? ((ql0v[j] >> 4) & 0x0F0F0F0Fu)
                                                        : (ql0v[j] & 0x0F0F0F0Fu);
                    const std::uint32_t hb = ((qh0v[j] >> sh0) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c0 * 4) = sgn;
                }
                {
                    const std::uint32_t nib = (h1 >= 4) ? ((ql1v[j] >> 4) & 0x0F0F0F0Fu)
                                                        : (ql1v[j] & 0x0F0F0F0Fu);
                    const std::uint32_t hb = ((qh1v[j] >> sh1) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c1 * 4) = sgn;
                }
                if (kk == 0) {
                    const int perm = ((rr & 15) << 2) | (rr >> 4);
                    sws[g0 * kRows + perm] = d0v[j] * float(sc0v[j]);
                    sws[g1 * kRows + perm] = d0v[j] * float(sc1v[j]);
                }
            }
        } else if constexpr (Type == kQ8_0) {
            const int bslot = lane >> 2;
            const int sub = lane & 3;
            const bool b_ok = bslot * 32 < rem;
            std::uint64_t qv[kRowsPerWarp];
            float d0v[kRowsPerWarp];
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int grow = row_base + warp * kRowsPerWarp + j;
                qv[j] = 0ull;
                d0v[j] = 0.0f;
                if (b_ok && grow < rows) {
                    const std::uint8_t* src = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t((k0 >> 5) + bslot) * 34ull;
                    qv[j] = detail::load_bytes<std::uint64_t>(src + 2 + sub * 8);
                    if (sub == 0) d0v[j] = detail::half_at(src);
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                if (b_ok) {
                    *reinterpret_cast<std::uint64_t*>(sw + rr * kRowStride + bslot * 32 +
                                                      sub * 8) = qv[j];
                    if (sub == 0) {
                        const int perm = ((rr & 15) << 2) | (rr >> 4);
                        sws[bslot * kRows + perm] = d0v[j];
                    }
                }
            }
        } else {
            stage_i8_tiled64_extra<Type, UseSidecar>(w, w_row_bytes, rows, row_base, warp,
                                                      lane, kRowsPerWarp, k0, sw, sws, swm,
                                                      iq_tab, sidecar);
        }
        // Activation staging: 64 tokens x 16 chunks of 16 bytes, 4 chunks per thread.
        {
            uint4 xv[4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c = tid + it * kThreads;
                const int tok = c >> 4;
                const int chunk = c & 15;
                const int gt = token_base + tok;
                if (gt < tokens && chunk * 16 < rem) {
                    xv[it] = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const std::uint8_t*>(xq) +
                        std::uint64_t(gt) * std::size_t(k) + k0 + chunk * 16);
                } else {
                    xv[it] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c = tid + it * kThreads;
                const int tok = c >> 4;
                const int chunk = c & 15;
                *reinterpret_cast<uint4*>(sxp + tok * kRowStride + chunk * 16) = xv[it];
            }
            float sv[2];
            std::int32_t qv[2];
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * kThreads;
                const int tok = idx >> 3;
                const int s = idx & 7;
                const int gt = token_base + tok;
                const int gb = (k0 >> 5) + s;
                float sc = 0.0f;
                std::int32_t qsc = 0;
                if (gt < tokens && gb < blocks512) {
                    const std::size_t o = std::uint64_t(gt) * blocks512 + gb;
                    sc = sx[o];
                    if constexpr (A8HostSum<Type>::value) qsc = sumq[o];
                }
                sv[it] = sc;
                qv[it] = qsc;
            }
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * kThreads;
                const int tok = idx >> 3;
                const int s = idx & 7;
                const int tperm = ((tok & (kNT - 1)) << 2) | (tok / kNT);
                sxs[s * kToks + tperm] = sv[it];
                if constexpr (A8HostSum<Type>::value) ssum[s * kToks + tperm] = qv[it];
            }
        }
        __syncthreads();
        const int rbase = 4 * tr;
        const int tbase = 4 * tt;
        if constexpr (A8Group16<Type>::value) {
            for (int g16 = 0; g16 < 16; ++g16) {
                float wsv[4], xsv[4];
                *reinterpret_cast<float4*>(wsv) =
                    *reinterpret_cast<const float4*>(sws + g16 * kRows + rbase);
                *reinterpret_cast<float4*>(xsv) =
                    *reinterpret_cast<const float4*>(sxs + (g16 >> 1) * kToks + tbase);
                uint4 wv[4];
                uint4 xv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    wv[i] = *reinterpret_cast<const uint4*>(
                        sw + (tr + 16 * i) * kRowStride + g16 * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    xv[j] = *reinterpret_cast<const uint4*>(
                        sxp + (tt + kNT * j) * kRowStride + g16 * 16);
                int dot[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int dp = 0;
                        dp = i8_sdot4(wv[i].x, xv[j].x, dp);
                        dp = i8_sdot4(wv[i].y, xv[j].y, dp);
                        dp = i8_sdot4(wv[i].z, xv[j].z, dp);
                        dp = i8_sdot4(wv[i].w, xv[j].w, dp);
                        dot[i][j] = dp;
                    }
                }
                if constexpr (A8HasMin<Type>::value) {
                    float wmv[4];
                    *reinterpret_cast<float4*>(wmv) =
                        *reinterpret_cast<const float4*>(swm + g16 * kRows + rbase);
                    int sqv[4];
                    if constexpr (Type == kQ2_K) {
                        // Q2_K has one min per 16 values; sum the staged int8 activation
                        // group directly (the 16-byte group is already in xv[j]).
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int hs = 0;
                            hs = i8_sdot4(xv[j].x, 0x01010101u, hs);
                            hs = i8_sdot4(xv[j].y, 0x01010101u, hs);
                            hs = i8_sdot4(xv[j].z, 0x01010101u, hs);
                            hs = i8_sdot4(xv[j].w, 0x01010101u, hs);
                            sqv[j] = hs;
                        }
                    } else {
                        *reinterpret_cast<int4*>(sqv) =
                            *reinterpret_cast<const int4*>(ssum + g16 * kToks + tbase);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sqf = float(sqv[j]);
                        const float xj = xsv[j];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float t =
                                fmaf(wsv[i], float(dot[i][j]), -(wmv[i] * sqf));
                            acc[i][j] = fmaf(xj, t, acc[i][j]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc[i][j] =
                                fmaf(wsv[i] * xsv[j], float(dot[i][j]), acc[i][j]);
                        }
                    }
                }
            }
        } else {
            for (int s = 0; s < 8; ++s) {
                if constexpr (Type == kQ8_0) {
                    if (s * 32 >= rem) break;
                }
                float wsv[4], xsv[4];
                *reinterpret_cast<float4*>(wsv) =
                    *reinterpret_cast<const float4*>(sws + s * kRows + rbase);
                *reinterpret_cast<float4*>(xsv) =
                    *reinterpret_cast<const float4*>(sxs + s * kToks + tbase);
                uint4 wv[4][2];
                uint4 xv[4][2];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const std::int8_t* p = sw + (tr + 16 * i) * kRowStride + s * 32;
                    wv[i][0] = *reinterpret_cast<const uint4*>(p);
                    wv[i][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::int8_t* p = sxp + (tt + kNT * j) * kRowStride + s * 32;
                    xv[j][0] = *reinterpret_cast<const uint4*>(p);
                    xv[j][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
                int dot[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int dp = 0;
                        dp = i8_sdot4(wv[i][0].x, xv[j][0].x, dp);
                        dp = i8_sdot4(wv[i][0].y, xv[j][0].y, dp);
                        dp = i8_sdot4(wv[i][0].z, xv[j][0].z, dp);
                        dp = i8_sdot4(wv[i][0].w, xv[j][0].w, dp);
                        dp = i8_sdot4(wv[i][1].x, xv[j][1].x, dp);
                        dp = i8_sdot4(wv[i][1].y, xv[j][1].y, dp);
                        dp = i8_sdot4(wv[i][1].z, xv[j][1].z, dp);
                        dp = i8_sdot4(wv[i][1].w, xv[j][1].w, dp);
                        dot[i][j] = dp;
                    }
                }
                if constexpr (A8HasMin<Type>::value) {
                    float wmv[4];
                    int sqv[4];
                    *reinterpret_cast<float4*>(wmv) =
                        *reinterpret_cast<const float4*>(swm + s * kRows + rbase);
                    *reinterpret_cast<int4*>(sqv) =
                        *reinterpret_cast<const int4*>(ssum + s * kToks + tbase);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sqf = float(sqv[j]);
                        const float xj = xsv[j];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float t =
                                fmaf(wsv[i], float(dot[i][j]), -(wmv[i] * sqf));
                            acc[i][j] = fmaf(xj, t, acc[i][j]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc[i][j] =
                                fmaf(wsv[i] * xsv[j], float(dot[i][j]), acc[i][j]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int grow = row_base + tr + 16 * i;
        if (grow >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gt = token_base + tt + kNT * j;
            if (gt >= tokens) continue;
            out[std::uint64_t(gt) * out_stride + grow] = acc[i][j];
        }
    }
}


bool matmul_i8_tiled_dense_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                               const std::int8_t* xq, const float* sx,
                               const std::int32_t* sumq, int tokens, int out_stride,
                               float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || xq == nullptr) return false;
    if ((k & 31) != 0) return false;
    // Small token batches (decode / speculative verify) use the compact multi-row dot4
    // kernel instead of the 64/128-token tiled A8 kernel.
    if (tokens <= 8) return false;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const auto& denv = ops_dispatch_env();
    const bool prefer_tile32 = (type == kQ8_0 && tokens > 0 && tokens <= 32);
    // Every stored quant type supported by matmul_i8_tiled64_kernel uses the 128- or 64-token
    // A8 tile when K is a multiple of 256 (K-block staging is 256 wide). Q8_0 keeps its
    // original 32-aligned K handling and 32-token tiled32 preference.
    const bool tile64_type =
        (type == kQ8_0 && !prefer_tile32) ||
        ((k & 255) == 0 &&
         (type == kQ4_0 || type == kQ4_1 || type == kQ5_0 || type == kQ5_1 ||
          type == kIQ4_NL || type == kMXFP4 ||
          type == kQ2_K || type == kQ3_K || type == kQ4_K || type == kQ5_K ||
          type == kQ6_K ||
          type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS || type == kIQ3_S ||
          type == kIQ2_S || type == kIQ4_XS || type == kIQ1_S || type == kIQ1_M ||
          type == kTQ1_0 || type == kTQ2_0 || type == kQ2_0 || type == kPQ2_0 ||
          type == kPTQ1_0 || type == kNVFP4 || type == kIQ2_XXS_128 ||
          type == kIQ2_XS_128 ||
          type == kQ4_0_ROCMFP4 || type == kQ4_0_ROCMFP4_FAST ||
          type == kQ4_0_ROCMI4 || type == kQ6_0_ROCMFPX ||
          type == kQ8_0_ROCMFPX || type == kQ3_0_ROCMFPX ||
          type == kQ2_0_ROCMFPX));
    // Q8_0 tiled32/tiled64 are parity-verified against the NT4 dense-i8 route
    // (tests/ops/test_q8_tiled.cpp, tails and non-256 K included).
    // Set ROCMINFER_RDNA2_Q8_TILED=0 to force the dense-i8 fallback.
    if (type == kQ8_0 && denv.q8_tiled_off) {
        return false;
    }
    if (tile64_type && !denv.no_tile64) {
        auto launch64 = [&](auto type_tag) {
            constexpr std::uint32_t Type = decltype(type_tag)::value;
            const int g64 = (tokens + 63) / 64;
            // Every type handled by matmul_i8_tiled64_kernel (Q4_K/Q5_K/Q6_K/Q8_0) supports
            // the 128-token template; use it whenever token groups pair up evenly.
            const bool use128 = (g64 & 1) == 0;
            const unsigned gx = static_cast<unsigned>(use128 ? g64 / 2 : g64);
            const unsigned gy = static_cast<unsigned>((rows + 63) / 64);
            const std::uint64_t wbytes =
                std::uint64_t(rows) * grouped_row_bytes<Type>(k) * gx;
            const std::uint64_t out_bytes =
                std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
            const unsigned threads = use128 ? 512u : 256u;
            const std::uint8_t* sidecar = nullptr;
            if constexpr (Type == kPTQ1_0) {
                if (!denv.no_sidecar) sidecar = get_or_build_ptq1_sidecar(w, rows, k, stream);
            }
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled64_kernel", gx, gy, 1, threads, 1, 1, 0, wbytes, out_bytes);
            if constexpr (Type == kPTQ1_0) {
                if (sidecar != nullptr) {
                    if (use128)
                        matmul_i8_tiled64_kernel<Type, 128, true><<<dim3(gx, gy, 1), 512, 0, stream>>>(
                            w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot,
                            ts.block_end, sidecar);
                    else
                        matmul_i8_tiled64_kernel<Type, 64, true><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                            w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot,
                            ts.block_end, sidecar);
                } else if (use128) {
                    matmul_i8_tiled64_kernel<Type, 128><<<dim3(gx, gy, 1), 512, 0, stream>>>(
                        w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot,
                        ts.block_end, nullptr);
                } else {
                    matmul_i8_tiled64_kernel<Type, 64><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                        w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot,
                        ts.block_end, nullptr);
                }
            } else if (use128) {
                matmul_i8_tiled64_kernel<Type, 128><<<dim3(gx, gy, 1), 512, 0, stream>>>(
                    w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end,
                    nullptr);
            } else {
                matmul_i8_tiled64_kernel<Type, 64><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end,
                    nullptr);
            }
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return true;
        };
        if (type == kQ4_0) return launch64(std::integral_constant<std::uint32_t, kQ4_0>{});
        if (type == kQ4_1) return launch64(std::integral_constant<std::uint32_t, kQ4_1>{});
        if (type == kQ5_0) return launch64(std::integral_constant<std::uint32_t, kQ5_0>{});
        if (type == kQ5_1) return launch64(std::integral_constant<std::uint32_t, kQ5_1>{});
        if (type == kQ8_0) return launch64(std::integral_constant<std::uint32_t, kQ8_0>{});
        if (type == kIQ4_NL) return launch64(std::integral_constant<std::uint32_t, kIQ4_NL>{});
        if (type == kMXFP4) return launch64(std::integral_constant<std::uint32_t, kMXFP4>{});
        if (type == kQ2_K) return launch64(std::integral_constant<std::uint32_t, kQ2_K>{});
        if (type == kQ3_K) return launch64(std::integral_constant<std::uint32_t, kQ3_K>{});
        if (type == kQ4_K) return launch64(std::integral_constant<std::uint32_t, kQ4_K>{});
        if (type == kQ5_K) return launch64(std::integral_constant<std::uint32_t, kQ5_K>{});
        if (type == kQ6_K) return launch64(std::integral_constant<std::uint32_t, kQ6_K>{});
        if (type == kIQ2_XXS)
            return launch64(std::integral_constant<std::uint32_t, kIQ2_XXS>{});
        if (type == kIQ2_XS) return launch64(std::integral_constant<std::uint32_t, kIQ2_XS>{});
        if (type == kIQ3_XXS)
            return launch64(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
        if (type == kIQ3_S) return launch64(std::integral_constant<std::uint32_t, kIQ3_S>{});
        if (type == kIQ2_S) return launch64(std::integral_constant<std::uint32_t, kIQ2_S>{});
        if (type == kIQ4_XS) return launch64(std::integral_constant<std::uint32_t, kIQ4_XS>{});
        if (type == kIQ1_S) return launch64(std::integral_constant<std::uint32_t, kIQ1_S>{});
        if (type == kIQ1_M) return launch64(std::integral_constant<std::uint32_t, kIQ1_M>{});
        if (type == kTQ1_0) return launch64(std::integral_constant<std::uint32_t, kTQ1_0>{});
        if (type == kTQ2_0) return launch64(std::integral_constant<std::uint32_t, kTQ2_0>{});
        if (type == kQ2_0) return launch64(std::integral_constant<std::uint32_t, kQ2_0>{});
        if (type == kPQ2_0) return launch64(std::integral_constant<std::uint32_t, kPQ2_0>{});
        if (type == kPTQ1_0) return launch64(std::integral_constant<std::uint32_t, kPTQ1_0>{});
        if (type == kNVFP4) return launch64(std::integral_constant<std::uint32_t, kNVFP4>{});
        if (type == kIQ2_XXS_128)
            return launch64(std::integral_constant<std::uint32_t, kIQ2_XXS_128>{});
        if (type == kIQ2_XS_128)
            return launch64(std::integral_constant<std::uint32_t, kIQ2_XS_128>{});
        if (type == kQ4_0_ROCMFP4)
            return launch64(std::integral_constant<std::uint32_t, kQ4_0_ROCMFP4>{});
        if (type == kQ4_0_ROCMFP4_FAST)
            return launch64(std::integral_constant<std::uint32_t, kQ4_0_ROCMFP4_FAST>{});
        if (type == kQ4_0_ROCMI4)
            return launch64(std::integral_constant<std::uint32_t, kQ4_0_ROCMI4>{});
        if (type == kQ6_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ6_0_ROCMFPX>{});
        if (type == kQ8_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ8_0_ROCMFPX>{});
        if (type == kQ3_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ3_0_ROCMFPX>{});
        if (type == kQ2_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ2_0_ROCMFPX>{});
        return false;
    }
    const bool use_tile32 = prefer_tile32 || denv.tile32;
    const unsigned gx = static_cast<unsigned>((tokens + 31) / 32);
    const unsigned gy = static_cast<unsigned>((rows + (use_tile32 ? 31 : 63)) /
                                              (use_tile32 ? 32 : 64));
    auto launch = [&](auto type_tag) {
        constexpr std::uint32_t Type = decltype(type_tag)::value;
        if constexpr (Type != kQ8_0) {
            if ((k & 255) != 0) return false;
        }
        const std::uint64_t wbytes =
            std::uint64_t(rows) *
            (Type == kQ8_0 ? std::uint64_t(k >> 5) * 34ull
                           : std::uint64_t(k >> 8) *
                                 (Type == kQ6_K ? 210ull : (Type == kQ4_K ? 144ull : 176ull))) *
            gx;
        const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
        if constexpr (Type == kQ4_K) {
            // Q4_K uses the 64x32 tiled kernel (32x32 is not instantiated for it).
            const unsigned gy64 = static_cast<unsigned>((rows + 63) / 64);
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled_kernel", gx, gy64, 1, 256, 1, 1, 0, wbytes, out_bytes);
            matmul_i8_tiled_kernel<Type><<<dim3(gx, gy64, 1), 256, 0, stream>>>(
                w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else if (use_tile32) {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled32_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes, out_bytes);
            matmul_i8_tiled32_kernel<Type><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes, out_bytes);
            matmul_i8_tiled_kernel<Type><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return true;
    };
    switch (type) {
    case kQ4_K: return launch(std::integral_constant<std::uint32_t, kQ4_K>{});
    case kQ5_K: return launch(std::integral_constant<std::uint32_t, kQ5_K>{});
    case kQ6_K: return launch(std::integral_constant<std::uint32_t, kQ6_K>{});
    case kQ8_0: return launch(std::integral_constant<std::uint32_t, kQ8_0>{});
    default: return false;
    }
}


template <std::uint32_t Type, int NT, int NROW>
void launch_matmul_dense_i8_one(const std::uint8_t* w, int rows, int k,
                                const std::int8_t* xq0, const std::int8_t* xq1,
                                const float* sx0, const float* sx1,
                                const std::int32_t* sumq0, const std::int32_t* sumq1,
                                int tokens, int out_stride, float* out, hipStream_t stream) {
    const unsigned tx = static_cast<unsigned>((tokens + NT - 1) / NT);
    const unsigned ry = static_cast<unsigned>((rows + 8 * NROW - 1) / (8 * NROW));
    const std::uint64_t row_bytes =
        std::uint64_t(k / (IsBlock32<Type>::value ? 32 : 256)) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes * std::uint64_t(tx);
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_dense_i8_kernel", tx, ry, 1, 256, 1, 1, 0, wbytes, out_bytes);
    if (xq1) {
        matmul_dense_i8_kernel<Type, NT, NROW, true><<<dim3(tx, ry, 1), 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, tokens, out_stride, out, ts.slot,
            ts.block_end);
    } else {
        matmul_dense_i8_kernel<Type, NT, NROW, false><<<dim3(tx, ry, 1), 256, 0, stream>>>(
            w, rows, k, xq0, nullptr, sx0, nullptr, sumq0, nullptr, tokens, out_stride, out,
            ts.slot, ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


bool matmul_i8_dense_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                         const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0,
                         const float* sx1, const std::int32_t* sumq0,
                         const std::int32_t* sumq1, int tokens, int out_stride, float* out,
                         hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return false;

    // Explicit Q8_0 MMQ override: route to the MMQ kernel implementation.
    if (type == kQ8_0 && xq1 == nullptr && ops_dispatch_env().q8_mmq) {
        matmul_q8_0_i8_f32(w_dev, rows, k, xq0, sx0, tokens, out_stride, out, stream);
        return true;
    }

    if (xq1 == nullptr &&
        matmul_i8_tiled_dense_f32(type, w_dev, rows, k, xq0, sx0, sumq0, tokens, out_stride,
                                  out, stream))
        return true;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    auto run = [&](auto type_tag) {
        constexpr std::uint32_t Type = decltype(type_tag)::value;
        if constexpr (IsBlock256<Type>::value) {
            if ((k & 255) != 0) return false;
        }
        launch_matmul_dense_i8_one<Type, 4, 4>(w, rows, k, xq0, xq1, sx0, sx1, sumq0,
                                               sumq1, tokens, out_stride, out, stream);
        return true;
    };
    switch (type) {
    case kQ8_0: return run(std::integral_constant<std::uint32_t, kQ8_0>{});
    case kQ4_K: return run(std::integral_constant<std::uint32_t, kQ4_K>{});
    case kQ5_K: return run(std::integral_constant<std::uint32_t, kQ5_K>{});
    case kQ6_K: return run(std::integral_constant<std::uint32_t, kQ6_K>{});
    case kIQ2_XXS: return run(std::integral_constant<std::uint32_t, kIQ2_XXS>{});
    case kIQ2_XS: return run(std::integral_constant<std::uint32_t, kIQ2_XS>{});
    case kIQ3_XXS: return run(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
    case kIQ3_S: return run(std::integral_constant<std::uint32_t, kIQ3_S>{});
    case kIQ2_S: return run(std::integral_constant<std::uint32_t, kIQ2_S>{});
    case kIQ4_XS: return run(std::integral_constant<std::uint32_t, kIQ4_XS>{});
    case kIQ4_NL: return run(std::integral_constant<std::uint32_t, kIQ4_NL>{});
    default: return false;
    }
}


/**
 * @brief True when the dense A8 route (`matmul_i8_dense_f32`) actually handles this shape.
 *
 * The generic dense-i8 switch covers Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/
 * IQ2_S/IQ4_XS/IQ4_NL for every token count. `matmul_i8_tiled64_kernel` additionally covers
 * the full `a8_tiled64_type_id` set for prefill (tokens > 8) when K is a multiple of 256.
 * Types or shapes outside that set would have their activation quantized and then silently
 * fall back to A16, so callers must gate A8 on this predicate (FULL_DEEP_ANALYSIS O-24).
 *
 * @param type   GGML tensor type id.
 * @param tokens Number of activation rows.
 * @param k      Reduction width (must be a multiple of 32).
 */
bool ggml_i8_dense_type_supported(std::uint32_t type, int tokens, int k) {
    if (tokens <= 0 || k <= 0 || (k & 31) != 0) return false;
    if (type == kQ8_0 || type == kQ4_K || type == kQ5_K || type == kQ6_K ||
        type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS || type == kIQ3_S ||
        type == kIQ2_S || type == kIQ4_XS || type == kIQ4_NL)
        return true;
    return tokens > 8 && (k & 255) == 0 && a8_tiled64_type_id(type);
}


/**
 * @brief Legacy union predicate: type can reach an int8 dot4 kernel on some shape/path.
 *
 * Kept for classification/reporting. New call sites must use the shape-aware dense
 * predicate (`ggml_i8_dense_type_supported`) or the grouped predicate
 * (`ggml_i8_grouped_type_supported`).
 */
bool ggml_i8_type_supported(std::uint32_t type) {
    return ggml_i8_grouped_type_supported(type) ||
           ggml_i8_dense_type_supported(type, 64, 256);
}


void mla_v_batched_q4k_f32(const void* wv_b_dev, int head_rows, int row_offset, int heads,
                           int vdim, int kv_rank, int tokens, const float* latent, float* out,
                           int out_stride, hipStream_t stream) {
    if (heads <= 0 || vdim <= 0 || tokens <= 0 || tokens > 8) return;
    const auto* kv_b = static_cast<const std::uint8_t*>(wv_b_dev);
    const std::uint64_t wbytes =
        std::uint64_t(heads) * std::uint64_t(vdim) * std::uint64_t(kv_rank / 256) * 144ull;
    const std::uint64_t out_bytes =
        std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(vdim) * 4ull;
    int t0 = 0;
    while (t0 < tokens) {
        const int rem = tokens - t0;
        int nt = 1;
        if (rem >= 8) nt = 8;
        else if (rem >= 4) nt = 4;
        else if (rem >= 2) nt = 2;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "mla_v_q4k_batched", static_cast<unsigned>(vdim), static_cast<unsigned>(heads), 1,
            128, 1, 1, 0, wbytes, out_bytes);
        switch (nt) {
        case 8:
            mla_v_q4k_batched_kernel<8><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        case 4:
            mla_v_q4k_batched_kernel<4><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        case 2:
            mla_v_q4k_batched_kernel<2><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        default:
            mla_v_q4k_batched_kernel<1><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        }
        ::rocminfer::detail::trace_end_kernel();
        t0 += nt;
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void mla_v_q4k_batched_f32(const void* kv_b_dev, int heads, int vdim, int kv_rank, int tokens,
                           const float* latent, float* out, int out_stride, hipStream_t stream) {
    mla_v_batched_q4k_f32(kv_b_dev, 2 * vdim, vdim, heads, vdim, kv_rank, tokens, latent, out,
                          out_stride, stream);
}


void copy_row_by_id_u8(const std::uint8_t* src, const int* row_id_dev, int rows_total,
                       std::uint64_t row_bytes, std::uint8_t* dst, hipStream_t stream) {
    if (!src || !row_id_dev || !dst || rows_total <= 0 || row_bytes == 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "copy_row_by_id_kernel", 1, 1, 1, 256, 1, 1, 0, row_bytes, row_bytes);
    copy_row_by_id_kernel<<<1, 256, 0, stream>>>(src, row_id_dev, rows_total, row_bytes, dst,
                                                 ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void dequant_rows_f32(std::uint32_t type, const void* src_dev, int rows, int row_elems,
                      float* out, hipStream_t stream) {
    if (rows <= 0) return;
    switch (type) {
    case kF32: launch_dequant_rows<kF32>(src_dev, rows, row_elems, out, stream); break;
    case kF16: launch_dequant_rows<kF16>(src_dev, rows, row_elems, out, stream); break;
    case kBF16: launch_dequant_rows<kBF16>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0: launch_dequant_rows<kQ4_0>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_1: launch_dequant_rows<kQ4_1>(src_dev, rows, row_elems, out, stream); break;
    case kQ5_0: launch_dequant_rows<kQ5_0>(src_dev, rows, row_elems, out, stream); break;
    case kQ5_1: launch_dequant_rows<kQ5_1>(src_dev, rows, row_elems, out, stream); break;
    case kQ8_0: launch_dequant_rows<kQ8_0>(src_dev, rows, row_elems, out, stream); break;
    case kIQ4_NL: launch_dequant_rows<kIQ4_NL>(src_dev, rows, row_elems, out, stream); break;
    case kQ2_K: launch_dequant_rows<kQ2_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ3_K: launch_dequant_rows<kQ3_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_K: launch_dequant_rows<kQ4_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_K_NATIVE: launch_dequant_rows<kQ4_K_NATIVE>(src_dev, rows, row_elems, out, stream); break;
    case kQ5_K: launch_dequant_rows<kQ5_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ6_K: launch_dequant_rows<kQ6_K>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XXS: launch_dequant_rows<kIQ2_XXS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XS: launch_dequant_rows<kIQ2_XS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ3_XXS: launch_dequant_rows<kIQ3_XXS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ1_S: launch_dequant_rows<kIQ1_S>(src_dev, rows, row_elems, out, stream); break;
    case kIQ3_S: launch_dequant_rows<kIQ3_S>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_S: launch_dequant_rows<kIQ2_S>(src_dev, rows, row_elems, out, stream); break;
    case kIQ4_XS: launch_dequant_rows<kIQ4_XS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ1_M: launch_dequant_rows<kIQ1_M>(src_dev, rows, row_elems, out, stream); break;
    case kTQ1_0: launch_dequant_rows<kTQ1_0>(src_dev, rows, row_elems, out, stream); break;
    case kTQ2_0: launch_dequant_rows<kTQ2_0>(src_dev, rows, row_elems, out, stream); break;
    case kQ2_0: launch_dequant_rows<kQ2_0>(src_dev, rows, row_elems, out, stream); break;
    case kPQ2_0: launch_dequant_rows<kPQ2_0>(src_dev, rows, row_elems, out, stream); break;
    case kPTQ1_0: launch_dequant_rows<kPTQ1_0>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XXS_128: launch_dequant_rows<kIQ2_XXS_128>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XS_128: launch_dequant_rows<kIQ2_XS_128>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4: launch_dequant_rows<kQ4_0_ROCMFP4>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4_FAST: launch_dequant_rows<kQ4_0_ROCMFP4_FAST>(src_dev, rows, row_elems, out, stream); break;
    case kQ6_0_ROCMFPX: launch_dequant_rows<kQ6_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ8_0_ROCMFPX: launch_dequant_rows<kQ8_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ3_0_ROCMFPX: launch_dequant_rows<kQ3_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ2_0_ROCMFPX: launch_dequant_rows<kQ2_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0_ROCMI4: launch_dequant_rows<kQ4_0_ROCMI4>(src_dev, rows, row_elems, out, stream); break;
    case kMXFP4: launch_dequant_rows<kMXFP4>(src_dev, rows, row_elems, out, stream); break;
    case kNVFP4: launch_dequant_rows<kNVFP4>(src_dev, rows, row_elems, out, stream); break;
    default:
        throw std::invalid_argument("ggml::dequant_rows_f32: unsupported tensor type " +
                                    std::to_string(type));
    }
}


void rmsnorm_f32(const float* x, const float* weight, float eps, int tokens, int width,
                 float* out, hipStream_t stream, int row_stride) {
    if (tokens <= 0) return;
    if (row_stride <= 0) row_stride = width;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 4ull + 256ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    const int iters = (width & 255) == 0 ? width >> 8 : 0;
    switch (iters) {
    case 4: rmsnorm_kernel_fixed<4><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 5: rmsnorm_kernel_fixed<5><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 6: rmsnorm_kernel_fixed<6><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 8: rmsnorm_kernel_fixed<8><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 10: rmsnorm_kernel_fixed<10><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 11: rmsnorm_kernel_fixed<11><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 16: rmsnorm_kernel_fixed<16><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 20: rmsnorm_kernel_fixed<20><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 21: rmsnorm_kernel_fixed<21><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 24: rmsnorm_kernel_fixed<24><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    default: rmsnorm_kernel<<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride,
                                                 ts.slot, ts.block_end); break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rmsnorm_aux_pack_f32(const float* features, const float* aux_weights, float eps,
                          int tokens, int row_stride_rows, int aux_count, int width,
                          float* out, hipStream_t stream) {
    if (tokens <= 0 || aux_count <= 0 || width <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * aux_count);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_aux_pack_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * aux_count * std::uint64_t(width) * 8ull,
        std::uint64_t(tokens) * aux_count * std::uint64_t(width) * 4ull);
    rmsnorm_aux_pack_kernel<<<grid, 256, 0, stream>>>(features, aux_weights, eps, tokens,
                                                       row_stride_rows, aux_count, width, out,
                                                       ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void copy_f32(const float* src, float* dst, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "copy_f32_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    copy_f32_kernel<<<blocks, 256, 0, stream>>>(src, dst, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rmsnorm_heads_f32(float* x, const float* weight, float eps, int tokens, int heads,
                       int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_heads_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * head_dim * 8ull,
        std::uint64_t(tokens) * heads * head_dim * 4ull);
    switch (head_dim) {
    case 64: rmsnorm_heads_kernel_fixed<2><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    case 128: rmsnorm_heads_kernel_fixed<4><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    case 256: rmsnorm_heads_kernel_fixed<8><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    case 512: rmsnorm_heads_kernel_fixed<16><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    default:
        rmsnorm_heads_kernel<<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim,
                                                      ts.slot, ts.block_end);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rmsnorm_qkv_heads_f32(float* q, float* k, float* v, const float* q_weight,
                           const float* k_weight, float eps, int tokens, int q_heads,
                           int kv_heads, int head_dim, hipStream_t stream) {
    if (tokens <= 0 || q_heads <= 0 || kv_heads <= 0) return;
    const int total_heads = q_heads + 2 * kv_heads;
    const unsigned grid = static_cast<unsigned>(tokens * total_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_qkv_heads_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * total_heads * head_dim * 8ull,
        std::uint64_t(tokens) * total_heads * head_dim * 4ull);
    switch (head_dim) {
    case 64: rmsnorm_qkv_heads_kernel_fixed<2><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    case 128: rmsnorm_qkv_heads_kernel_fixed<4><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    case 256: rmsnorm_qkv_heads_kernel_fixed<8><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    case 512: rmsnorm_qkv_heads_kernel_fixed<16><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    default:
        rmsnorm_heads_f32(q, q_weight, eps, tokens, q_heads, head_dim, stream);
        rmsnorm_heads_f32(k, k_weight, eps, tokens, kv_heads, head_dim, stream);
        rmsnorm_heads_f32(v, nullptr, eps, tokens, kv_heads, head_dim, stream);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int ITERS>
void launch_gemma4_post_norms_fixed(const float* x0, const float* w0, const float* x1,
                                    const float* w1, const float* wpost, float eps,
                                    float layer_scale, int tokens, int width,
                                    float* residual, const float* next_weight,
                                    float* next_norm, hipStream_t stream) {
    const std::uint64_t next_bytes =
        next_weight != nullptr ? std::uint64_t(tokens) * std::uint64_t(width) * 8ull : 0ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gemma4_post_norms_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 16ull + 512ull) + next_bytes,
        std::uint64_t(tokens) * std::uint64_t(width) * 8ull + next_bytes);
    gemma4_post_norms_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x0, w0, x1, w1, wpost, eps, layer_scale, tokens, width, residual, next_weight,
        next_norm, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int ITERS>
void launch_rmsnorm_quantize_fixed(const float* x, const float* weight, float eps, int tokens,
                                   int width, float* norm_out, std::int8_t* xq, float* sx,
                                   std::int32_t* sumq, hipStream_t stream) {
    const std::uint64_t row = std::uint64_t(width);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_quantize_i8_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (row * 8ull + 256ull),
        std::uint64_t(tokens) * (row * 5ull + row / 8ull));
    rmsnorm_quantize_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x, weight, eps, tokens, width, norm_out, xq, sx, sumq, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int ITERS>
void launch_rmsnorm_add_then_norm_fixed(const float* proj, const float* post_w, float eps,
                                        float* x, const float* ffn_w, float* norm_out,
                                        int tokens, int width, hipStream_t stream) {
    const std::uint64_t row = std::uint64_t(width);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_add_then_norm_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (row * 16ull + 256ull),
        std::uint64_t(tokens) * row * 8ull);
    rmsnorm_add_then_norm_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        proj, post_w, eps, x, ffn_w, norm_out, tokens, width, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Gemma 4 per-layer input embedding preparation: for each (token, layer) slice:
//   out[l][t] = raw[t][l] * raw_scale
//             + norm(proj[t][l], eps=proj_eps) * norm_w * norm_scale
// raw and proj are [tokens][layers * per]; out is [layers][tokens][per].
__launch_bounds__(256) __global__ void gemma4_ple_prepare_kernel(
    const float* __restrict__ raw, const float* __restrict__ proj,
    const float* __restrict__ norm_w, float* __restrict__ out, int tokens, int layers,
    int per, float proj_eps, float raw_scale, float norm_scale,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int slice = int(blockIdx.x);
    if (slice >= tokens * layers) return;
    const int t = slice / layers;
    const int l = slice - t * layers;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t src = (std::uint64_t(t) * layers + l) * std::uint64_t(per);
    float sum = 0.0f;
    for (int i = tid; i < per; i += 256) {
        const float v = proj[src + std::size_t(i)];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(per) + proj_eps);
    const std::uint64_t dst =
        (std::uint64_t(l) * tokens + std::uint64_t(t)) * std::uint64_t(per);
    for (int i = tid; i < per; i += 256) {
        const float r = raw[src + std::size_t(i)] * raw_scale;
        const float q = proj[src + std::size_t(i)] * inv * norm_w[i] * norm_scale;
        out[dst + std::size_t(i)] = r + q;
    }
}


void gemma4_qkv_norm_rope_f32(float* q, float* k, float* v, const float* q_weight,
                              const float* k_weight, const float* inv_freq, float eps,
                              int tokens, int pos0, int q_heads, int kv_heads,
                              int head_dim, hipStream_t stream) {
    if (tokens <= 0 || q_heads <= 0 || kv_heads <= 0) return;
    const int total_heads = q_heads + 2 * kv_heads;
    auto launch = [&](auto tag) {
        constexpr int D = decltype(tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "gemma4_qkv_norm_rope_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
            std::uint64_t(tokens) * total_heads * D * 8ull,
            std::uint64_t(tokens) * total_heads * D * 4ull);
        gemma4_qkv_norm_rope_kernel<D><<<tokens, 256, 0, stream>>>(
            q, k, v, q_weight, k_weight, inv_freq, eps, tokens, pos0, q_heads, kv_heads,
            ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    };
    if (head_dim == 128) launch(std::integral_constant<int, 128>{});
    else if (head_dim == 256) launch(std::integral_constant<int, 256>{});
    else if (head_dim == 512) launch(std::integral_constant<int, 512>{});
    else {
        rmsnorm_qkv_heads_f32(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads,
                              head_dim, stream);
        rope_qk_f32(q, k, q_heads, kv_heads, tokens, pos0, head_dim, inv_freq, stream);
    }
}


void gemma4_ple_prepare_f32(const float* raw, const float* proj, const float* norm_w,
                            float* out, int tokens, int layers, int per, float proj_eps,
                            float raw_scale, float norm_scale, hipStream_t stream) {
    if (tokens <= 0 || layers <= 0 || per <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * layers);
    const std::uint64_t bytes =
        std::uint64_t(tokens) * std::uint64_t(layers) * std::uint64_t(per) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gemma4_ple_prepare_kernel", grid, 1, 1, 256, 1, 1, 0, 3 * bytes, bytes);
    gemma4_ple_prepare_kernel<<<grid, 256, 0, stream>>>(
        raw, proj, norm_w, out, tokens, layers, per, proj_eps, raw_scale, norm_scale,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


bool gemma4_post_norms_f32(const float* dense_out, const float* w1, const float* moe_out,
                           const float* w2, const float* post_norm, float eps,
                           float layer_scale, float* x, int tokens, int width,
                           hipStream_t stream, const float* next_weight, float* next_norm) {
    if (tokens <= 0 || width <= 0 || (width & 255) != 0) return false;
    switch (width >> 8) {
    case 4: launch_gemma4_post_norms_fixed<4>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 5: launch_gemma4_post_norms_fixed<5>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 6: launch_gemma4_post_norms_fixed<6>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 8: launch_gemma4_post_norms_fixed<8>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 10: launch_gemma4_post_norms_fixed<10>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 11: launch_gemma4_post_norms_fixed<11>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 16: launch_gemma4_post_norms_fixed<16>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 20: launch_gemma4_post_norms_fixed<20>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 21: launch_gemma4_post_norms_fixed<21>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 24: launch_gemma4_post_norms_fixed<24>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    default: return false;
    }
}


bool rmsnorm_quantize_i8_f32(const float* x, const float* weight, float eps, int tokens,
                             int width, float* norm_out, std::int8_t* xq, float* sx,
                             std::int32_t* sumq, hipStream_t stream) {
    if (tokens <= 0 || width <= 0 || (width & 255) != 0) return false;
    switch (width >> 8) {
    case 4: launch_rmsnorm_quantize_fixed<4>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 5: launch_rmsnorm_quantize_fixed<5>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 6: launch_rmsnorm_quantize_fixed<6>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 8: launch_rmsnorm_quantize_fixed<8>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 10: launch_rmsnorm_quantize_fixed<10>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 11: launch_rmsnorm_quantize_fixed<11>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 16: launch_rmsnorm_quantize_fixed<16>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 20: launch_rmsnorm_quantize_fixed<20>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 21: launch_rmsnorm_quantize_fixed<21>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 24: launch_rmsnorm_quantize_fixed<24>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    default: return false;
    }
}


bool rmsnorm_add_then_norm_f32(const float* proj, const float* post_weight, float eps,
                               float* x, const float* ffn_weight, float* norm_out,
                               int tokens, int width, hipStream_t stream) {
    if (tokens <= 0 || width <= 0 || (width & 255) != 0) return false;
    switch (width >> 8) {
    case 4: launch_rmsnorm_add_then_norm_fixed<4>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 5: launch_rmsnorm_add_then_norm_fixed<5>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 6: launch_rmsnorm_add_then_norm_fixed<6>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 8: launch_rmsnorm_add_then_norm_fixed<8>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 10: launch_rmsnorm_add_then_norm_fixed<10>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 11: launch_rmsnorm_add_then_norm_fixed<11>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 16: launch_rmsnorm_add_then_norm_fixed<16>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 20: launch_rmsnorm_add_then_norm_fixed<20>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 21: launch_rmsnorm_add_then_norm_fixed<21>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 24: launch_rmsnorm_add_then_norm_fixed<24>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    default: return false;
    }
}


void add_inplace_f32(float* dst, const float* src, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel("add_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0,
                                         std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    add_inplace_kernel<<<blocks, 256, 0, stream>>>(dst, src, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void add_bias_rows_f32(float* x, const float* bias, int tokens, int width,
                       hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_bias_rows_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    add_bias_rows_kernel<<<blocks, 256, 0, stream>>>(x, bias, tokens, width, ts.slot,
                                                     ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void relu2_mul_f32(const float* gate, const float* up, int n, float* out,
                   hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "relu2_mul_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    relu2_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void silu_mul_f32(const float* gate, const float* up, int n, float* out, hipStream_t stream,
                  float gate_clamp, float up_clamp) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel("silu_mul_kernel", blocks, 1, 1, 256, 1, 1, 0,
                                         std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, gate_clamp, up_clamp, ts.slot,
                                                ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void gelu_tanh_mul_f32(const float* gate, const float* up, int n, float* out,
                       hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gelu_tanh_mul_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    gelu_tanh_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void scale_inplace_f32(float* x, int n, float s, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "scale_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    scale_inplace_kernel<<<blocks, 256, 0, stream>>>(x, n, s, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void lerp_inplace_f32(float* x, const float* src, int n, float alpha, float beta,
                      hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "lerp_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 12ull,
        std::uint64_t(n) * 4ull);
    lerp_inplace_kernel<<<blocks, 256, 0, stream>>>(x, src, n, alpha, beta, ts.slot,
                                                      ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


// Computes ||x - prev||_1 / ||prev||_1 (relative L1 change) for the InfiLoop
// early-exit convergence check. `scratch` must hold at least 2*blocks floats
// where blocks = ceil(n/256). `out` is a single device float. The host copies
// `out` back and checks against the convergence threshold.
void rel_l1_change_f32(const float* x, const float* prev, std::int64_t n,
                       float* scratch, float* out, hipStream_t stream) {
    if (n <= 0) { ROCMINFER_HIP_CHECK(hipMemsetAsync(out, 0, 4, stream)); return; }
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    rel_l1_change_pass0_kernel<<<blocks, 256, 0, stream>>>(x, prev, n, scratch);
    // pass1: single block, up to 256 partials (handles n up to 256*256 = 65k elements
    // per block → n up to ~16M with 256 blocks; for larger, chain more passes).
    const int p1_blocks = std::min(blocks, 256u);
    rel_l1_change_pass1_kernel<<<1, 256, 0, stream>>>(scratch, p1_blocks, out);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void scale_cols_f32(float* x, const float* scale, int rows, int width, hipStream_t stream) {
    if (rows <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(rows) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "scale_cols_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    scale_cols_kernel<<<blocks, 256, 0, stream>>>(x, scale, rows, width, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void softcap_f32(float* x, int n, float cap, hipStream_t stream) {
    if (n <= 0 || cap <= 0.0f) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "softcap_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    softcap_kernel<<<blocks, 256, 0, stream>>>(x, n, cap, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int ITERS>
void launch_rmsnorm_scale_cols_fixed(const float* x, const float* weight,
                                     const float* col_scale, float scalar, float eps,
                                     int tokens, int width, float* out, int row_stride,
                                     hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_scale_cols_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_scale_cols_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int ITERS>
void launch_rmsnorm_add_fixed(const float* x, const float* weight, float eps,
                              float* residual, int tokens, int width, int row_stride,
                              hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_add_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 256ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_add_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x, weight, eps, residual, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int ITERS>
void launch_add_rmsnorm_fixed(const float* a, const float* b, const float* weight,
                              float eps, int tokens, int width, float* out, int row_stride,
                              hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_rmsnorm_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 12ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    add_rmsnorm_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        a, b, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


template <int ITERS>
void launch_rmsnorm_pair_fixed(const float* x0, const float* w0, float* out0,
                               const float* x1, const float* w1, float* out1, float eps,
                               int tokens, int width, int row_stride,
                               hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_pair_kernel", static_cast<unsigned>(tokens), 2, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 16ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 8ull);
    rmsnorm_pair_kernel_fixed<ITERS><<<dim3(tokens, 2, 1), 256, 0, stream>>>(
        x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rmsnorm_scale_cols_f32(const float* x, const float* weight, float eps,
                            const float* col_scale, float scalar, int tokens, int width,
                            float* out, hipStream_t stream, int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_rmsnorm_scale_cols_fixed<4>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 5: launch_rmsnorm_scale_cols_fixed<5>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 6: launch_rmsnorm_scale_cols_fixed<6>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 8: launch_rmsnorm_scale_cols_fixed<8>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 10: launch_rmsnorm_scale_cols_fixed<10>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 11: launch_rmsnorm_scale_cols_fixed<11>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 16: launch_rmsnorm_scale_cols_fixed<16>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 20: launch_rmsnorm_scale_cols_fixed<20>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 21: launch_rmsnorm_scale_cols_fixed<21>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 24: launch_rmsnorm_scale_cols_fixed<24>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_scale_cols_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_scale_cols_kernel_generic<<<tokens, 256, 0, stream>>>(
        x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rmsnorm_add_inplace_f32(const float* x, const float* weight, float eps,
                             float* residual, int tokens, int width, hipStream_t stream,
                             int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_rmsnorm_add_fixed<4>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 5: launch_rmsnorm_add_fixed<5>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 6: launch_rmsnorm_add_fixed<6>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 8: launch_rmsnorm_add_fixed<8>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 10: launch_rmsnorm_add_fixed<10>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 11: launch_rmsnorm_add_fixed<11>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 16: launch_rmsnorm_add_fixed<16>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 20: launch_rmsnorm_add_fixed<20>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 21: launch_rmsnorm_add_fixed<21>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 24: launch_rmsnorm_add_fixed<24>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_add_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 256ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_add_kernel_generic<<<tokens, 256, 0, stream>>>(
        x, weight, eps, residual, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void add_rmsnorm_f32(const float* a, const float* b, const float* weight, float eps,
                     int tokens, int width, float* out, hipStream_t stream, int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_add_rmsnorm_fixed<4>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 5: launch_add_rmsnorm_fixed<5>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 6: launch_add_rmsnorm_fixed<6>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 8: launch_add_rmsnorm_fixed<8>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 10: launch_add_rmsnorm_fixed<10>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 11: launch_add_rmsnorm_fixed<11>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 16: launch_add_rmsnorm_fixed<16>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 20: launch_add_rmsnorm_fixed<20>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 21: launch_add_rmsnorm_fixed<21>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 24: launch_add_rmsnorm_fixed<24>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_rmsnorm_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 12ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    add_rmsnorm_kernel_generic<<<tokens, 256, 0, stream>>>(
        a, b, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void rmsnorm_pair_f32(const float* x0, const float* w0, float* out0, const float* x1,
                      const float* w1, float* out1, float eps, int tokens, int width,
                      hipStream_t stream, int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_rmsnorm_pair_fixed<4>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 5: launch_rmsnorm_pair_fixed<5>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 6: launch_rmsnorm_pair_fixed<6>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 8: launch_rmsnorm_pair_fixed<8>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 10: launch_rmsnorm_pair_fixed<10>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 11: launch_rmsnorm_pair_fixed<11>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 16: launch_rmsnorm_pair_fixed<16>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 20: launch_rmsnorm_pair_fixed<20>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 21: launch_rmsnorm_pair_fixed<21>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 24: launch_rmsnorm_pair_fixed<24>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_pair_kernel", static_cast<unsigned>(tokens), 2, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 16ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 8ull);
    rmsnorm_pair_kernel_generic<<<dim3(tokens, 2, 1), 256, 0, stream>>>(
        x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void add_scale_inplace_f32(float* x, const float* src, int n, float s, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_scale_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 12ull,
        std::uint64_t(n) * 4ull);
    add_scale_inplace_kernel<<<blocks, 256, 0, stream>>>(x, src, n, s, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void argmax_rows_f32(const float* logits, int rows, int vocab, int valid, std::int32_t* out,
                     hipStream_t stream) {
    if (rows <= 0 || valid <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "argmax_rows_kernel", grid, 1, 1, 1024, 1, 1, 0, std::uint64_t(rows) * vocab * 4ull,
        std::uint64_t(rows) * 4ull);
    argmax_rows_kernel<<<grid, 1024, 0, stream>>>(logits, rows, vocab, valid, out, nullptr,
                                                  ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void argmax_rows_with_prob_f32(const float* logits, int rows, int vocab, int valid,
                               std::int32_t* out, float* out_prob, hipStream_t stream) {
    if (rows <= 0 || valid <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "argmax_rows_kernel", grid, 1, 1, 1024, 1, 1, 0, std::uint64_t(rows) * vocab * 4ull,
        std::uint64_t(rows) * 8ull);
    argmax_rows_kernel<<<grid, 1024, 0, stream>>>(logits, rows, vocab, valid, out, out_prob,
                                                  ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attn_gate_softplus_mul_f32(float* out, const float* gate, int tokens, int heads,
                                int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    const std::uint64_t bytes = std::uint64_t(tokens) * heads * head_dim * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attn_gate_softplus_mul_kernel", grid, 1, 1, 128, 1, 1, 0, bytes, bytes);
    attn_gate_softplus_mul_kernel<<<grid, 128, 0, stream>>>(out, gate, tokens, heads, head_dim,
                                                            ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attn_gate_sigmoid_mul_f32(float* out, const float* gate, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    const std::uint64_t bytes = std::uint64_t(n) * 8ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel("attn_gate_sigmoid_mul_kernel", grid, 1,
                                                       1, 256, 1, 1, 0, bytes, bytes);
    attn_gate_sigmoid_mul_kernel<<<grid, 256, 0, stream>>>(out, gate, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void attn_gate_sigmoid_head_mul_f32(float* out, const float* gate, int tokens, int heads,
                                     int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    const std::uint64_t bytes = std::uint64_t(tokens) * heads * head_dim * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel("attn_gate_sigmoid_head_mul_kernel",
                                                       grid, 1, 1, 128, 1, 1, 0, bytes, bytes);
    attn_gate_sigmoid_head_mul_kernel<<<grid, 128, 0, stream>>>(out, gate, tokens, heads,
                                                                 head_dim, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void gather_rows_f32(const float* src, const std::int32_t* row_ids, int count, int width,
                     float* dst, hipStream_t stream) {
    if (count <= 0) return;
    const std::int64_t total = std::int64_t(count) * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gather_rows_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    gather_rows_kernel<<<blocks, 256, 0, stream>>>(src, row_ids, count, width, dst, ts.slot,
                                                   ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void row_store_bf16(std::uint16_t* dst, const float* src, int tokens, int pos0, int width,
                    int max_context, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "row_store_bf16_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 4ull,
        std::uint64_t(total) * 2ull);
    row_store_bf16_kernel<<<blocks, 256, 0, stream>>>(dst, src, tokens, pos0, width, max_context,
                                                      ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void gather_dequant_rows_f32(std::uint32_t type, const void* src_dev, const int* row_ids_dev, int rows_total, int count, int row_elems,
                      float* out, hipStream_t stream) {
    if (count <= 0) return;
    switch (type) {
    case kF32: launch_gather_dequant_rows<kF32>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kF16: launch_gather_dequant_rows<kF16>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kBF16: launch_gather_dequant_rows<kBF16>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0: launch_gather_dequant_rows<kQ4_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_1: launch_gather_dequant_rows<kQ4_1>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ5_0: launch_gather_dequant_rows<kQ5_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ5_1: launch_gather_dequant_rows<kQ5_1>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ8_0: launch_gather_dequant_rows<kQ8_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ4_NL: launch_gather_dequant_rows<kIQ4_NL>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ2_K: launch_gather_dequant_rows<kQ2_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ3_K: launch_gather_dequant_rows<kQ3_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_K: launch_gather_dequant_rows<kQ4_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_K_NATIVE: launch_gather_dequant_rows<kQ4_K_NATIVE>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ5_K: launch_gather_dequant_rows<kQ5_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ6_K: launch_gather_dequant_rows<kQ6_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XXS: launch_gather_dequant_rows<kIQ2_XXS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XS: launch_gather_dequant_rows<kIQ2_XS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ3_XXS: launch_gather_dequant_rows<kIQ3_XXS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ1_S: launch_gather_dequant_rows<kIQ1_S>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ3_S: launch_gather_dequant_rows<kIQ3_S>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_S: launch_gather_dequant_rows<kIQ2_S>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ4_XS: launch_gather_dequant_rows<kIQ4_XS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ1_M: launch_gather_dequant_rows<kIQ1_M>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kTQ1_0: launch_gather_dequant_rows<kTQ1_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kTQ2_0: launch_gather_dequant_rows<kTQ2_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ2_0: launch_gather_dequant_rows<kQ2_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kPQ2_0: launch_gather_dequant_rows<kPQ2_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kPTQ1_0: launch_gather_dequant_rows<kPTQ1_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XXS_128: launch_gather_dequant_rows<kIQ2_XXS_128>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XS_128: launch_gather_dequant_rows<kIQ2_XS_128>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4: launch_gather_dequant_rows<kQ4_0_ROCMFP4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4_FAST: launch_gather_dequant_rows<kQ4_0_ROCMFP4_FAST>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ6_0_ROCMFPX: launch_gather_dequant_rows<kQ6_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ8_0_ROCMFPX: launch_gather_dequant_rows<kQ8_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ3_0_ROCMFPX: launch_gather_dequant_rows<kQ3_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ2_0_ROCMFPX: launch_gather_dequant_rows<kQ2_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0_ROCMI4: launch_gather_dequant_rows<kQ4_0_ROCMI4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kMXFP4: launch_gather_dequant_rows<kMXFP4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kNVFP4: launch_gather_dequant_rows<kNVFP4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    default:
        throw std::invalid_argument("ggml::gather_dequant_rows_f32: unsupported tensor type " +
                                    std::to_string(type));
    }
}


// ════════════════════════════════════════════════════════════════════════
// HIP KERNEL OPPORTUNITY #4: stream_k_matmul_kernel
// ════════════════════════════════════════════════════════════════════════
// Stream-K matmul: workgroups claim atomic work items from a global counter.
// Balances load when shapes are irregular (MoE experts with varying token counts).
// Instead of a fixed grid where some blocks finish early and starve, each block
// grabs the next available K-tile from an atomic counter until all tiles are done.
//
// This is the "chunks of data processed in different extensions" idea applied to
// load balancing: each workgroup is an "extension" that processes whatever chunk
// is available next, eliminating tail effects.
__launch_bounds__(256) __global__ void stream_k_matmul_kernel(
    const std::uint8_t* __restrict__ w,    // quantized weights
    int w_type,                             // quant type (dispatches dequant)
    int rows, int k,
    const float* __restrict__ x,            // [tokens][k]
    int tokens,
    float* __restrict__ out,                // [tokens][rows]
    int* __restrict__ work_counter,         // atomic global counter
    int k_tile_size,                        // K dimension per tile
    float* __restrict__ partial_out) {      // [n_tiles][tokens][rows] partial sums
    // Each block claims a K-tile via atomicAdd on work_counter
    __shared__ int s_tile_idx;
    if (threadIdx.x == 0) {
        s_tile_idx = atomicAdd(work_counter, 1);
    }
    __syncthreads();
    const int tile_idx = s_tile_idx;
    const int k_start = tile_idx * k_tile_size;
    const int k_end = min(k_start + k_tile_size, k);
    if (k_start >= k) return;

    const int n_tiles = (k + k_tile_size - 1) / k_tile_size;

    // Each block processes one K-tile for ALL tokens × rows.
    // This is a partial GEMM: out_partial[token][row] += sum_{ki=k_start}^{k_end} w[row][ki] * x[token][ki]
    // The final reduce adds all partial outputs.
    // Weight dequantization: Q8_0 block-32 format.
    // Each block-32 is 34 bytes: 1 fp16 scale + 32 int8 values.
    // Dequantized value = int8_value × scale.
    const int tid = static_cast<int>(threadIdx.x);
    const int row = tid;  // each thread = one row
    if (row >= rows) return;

    for (int t = 0; t < tokens; ++t) {
        const float* xvec = x + std::uint64_t(t) * k;
        float acc = 0.0f;
        // Q8_0 dequantization: iterate over K positions in block-32 chunks
        for (int ki = k_start; ki < k_end; ++ki) {
            // Q8_0 block layout: each block covers 32 consecutive K elements.
            // block_index = ki / 32, element_in_block = ki % 32
            const int block_idx = ki / 32;
            const int elem_in_block = ki % 32;
            // Each Q8_0 block is 34 bytes: [2-byte fp16 scale][32 × 1-byte int8]
            // Row offset: row × (k/32) × 34 bytes
            const std::size_t row_offset = std::uint64_t(row) * std::uint64_t(k / 32) * 34ull;
            const std::uint8_t* block_ptr = w + row_offset + std::uint64_t(block_idx) * 34ull;
            // Read the fp16 scale (first 2 bytes of the block)
            const std::uint16_t scale_raw = *reinterpret_cast<const std::uint16_t*>(block_ptr);
            const float scale = bf16_to_f32(scale_raw);
            // Read the int8 weight value
            const std::int8_t qval = static_cast<std::int8_t>(block_ptr[2 + elem_in_block]);
            const float wval = static_cast<float>(qval) * scale;
            acc = fmaf(wval, xvec[ki], acc);
        }
        // Write partial output for this tile
        partial_out[std::uint64_t(tile_idx) * tokens * rows +
                    std::uint64_t(t) * rows + row] = acc;
    }
}


// Stream-K reduce: sum all partial outputs into final output.
__launch_bounds__(256) __global__ void stream_k_reduce_kernel(
    const float* __restrict__ partial_out,  // [n_tiles][tokens][rows]
    int n_tiles, int tokens, int rows,
    float* __restrict__ out) {               // [tokens][rows]
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x) % rows;
    const int token = static_cast<int>(blockIdx.x) / rows;
    if (token >= tokens || row >= rows) return;

    float acc = 0.0f;
    for (int t = 0; t < n_tiles; ++t) {
        acc += partial_out[std::uint64_t(t) * tokens * rows +
                           std::uint64_t(token) * rows + row];
    }
    out[std::uint64_t(token) * rows + row] = acc;
}


} // namespace rocminfer::ops::ggml
