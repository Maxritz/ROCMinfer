// Grouped-MoE regression oracles for defects found in the deep review.
//
// C1/O-02: grouped_gate_up_r2_kernel's Inkling2 "situ" activation must index
// pair_scale by the expert (= blockIdx.y), not by the grouped route offset.
// The test gives two experts deliberately different scales (1.0 and 2.0) and
// non-trivial counts, then checks the exact capped-SwiGLU result for each route.
//
// C3/O-05: the IQ2_XS / IQ3_XXS tiled int8 gate/up kernel used LoopTiles=false,
// so with the runtime's max_count=48 launch bound any expert with >48 routes
// silently dropped routes after the first 48. The test fills the output with a
// sentinel and checks per-expert counts 47, 48, 49, 96 and 97 all write every row.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace rocminfer;

namespace {

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kIQ2_XS = 17;
constexpr std::uint32_t kIQ3_XXS = 18;
constexpr std::uint32_t kQ6_K = 14;
constexpr std::uint32_t kMXFP4 = 39;

float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t man = h & 0x3ffu;
    auto bits = [](std::uint32_t u) {
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    if (exp == 0) {
        if (man == 0) return bits(sign);
        const float v = std::ldexp(float(man), -24);
        return sign ? -v : v;
    }
    if (exp == 31) return bits(sign | 0x7f800000u | (man << 13));
    return bits(sign | ((exp + 112u) << 23) | (man << 13));
}

float f32_to_f16_to_f32(float value) {
    std::uint32_t u;
    std::memcpy(&u, &value, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xffu) - 127;
    std::uint32_t man = (u >> 13) & 0x3ffu;
    std::uint16_t h;
    if (exp < -14) {
        const std::uint64_t sig = (std::uint64_t(1) << 23) | std::uint64_t(u & 0x7fffffu);
        const int shift = -(exp + 1);
        if (shift >= 64) {
            h = static_cast<std::uint16_t>(sign);
        } else {
            std::uint64_t m = sig >> shift;
            const std::uint64_t rem = sig & ((std::uint64_t(1) << shift) - 1u);
            const std::uint64_t halfway = std::uint64_t(1) << (shift - 1);
            if (rem > halfway || (rem == halfway && (m & 1u))) ++m;
            if (m >= 0x400u) h = static_cast<std::uint16_t>(sign | 0x0400u);
            else h = static_cast<std::uint16_t>(sign | std::uint32_t(m));
        }
    } else if (exp > 15) {
        h = static_cast<std::uint16_t>(sign | 0x7c00u);
    } else {
        const std::uint32_t rest = u & 0x1fffu;
        std::uint32_t m = man;
        if (rest > 0x1000u || (rest == 0x1000u && (m & 1u))) ++m;
        int e = exp + 15;
        if (m >= 0x400u) {
            m = 0;
            ++e;
        }
        h = static_cast<std::uint16_t>(sign | (std::uint32_t(e) << 10) | m);
    }
    return f16_to_f32(h);
}

float e2m1(unsigned n) {
    static const float kVal[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kVal[n & 15u];
}

float e8m0(unsigned e) {
    return e == 0 ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, int(e) - 127);
}

void decode_block32(std::uint32_t type, const std::uint8_t* blk, float* out) {
    if (type == kMXFP4) {
        const float d = e8m0(blk[0]);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t q = blk[1 + j];
            out[j] = e2m1(q & 15u) * d;
            out[j + 16] = e2m1(q >> 4) * d;
        }
    } else {
        const float d = f16_to_f32(std::uint16_t(blk[0]) | (std::uint16_t(blk[1]) << 8));
        const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j) out[j] = d * float(int(qs[j]));
    }
}

std::vector<float> decode_row32(std::uint32_t type, const std::uint8_t* row, int k) {
    const int block_bytes = type == kMXFP4 ? 17 : 34;
    const int blocks = k / 32;
    std::vector<float> out(static_cast<std::size_t>(k));
    for (int b = 0; b < blocks; ++b)
        decode_block32(type, row + std::size_t(b) * block_bytes,
                        out.data() + std::size_t(b) * 32);
    return out;
}

// Validates the block-32 grouped gate/up + down FP16-dot2 kernels against a CPU reference.
bool run_block32_grouped_case(std::uint32_t type, const char* name) {
    const int n_experts = 2;
    const int rows = 4;
    const int k = 256;
    const int routes = 4;
    const int x_tokens = 2;
    const int counts_host[2] = {2, 2};
    const int offsets_host[2] = {0, 2};
    const int row_ids_host[4] = {0, 1, 0, 1};
    const int block_bytes = type == kMXFP4 ? 17 : 34;
    const std::size_t row_bytes = std::size_t(k / 32) * block_bytes;
    const std::size_t expert_bytes = std::size_t(rows) * row_bytes;

    std::mt19937 rng(0xB10Cu ^ (type * 2654435761u));
    auto make_weights = [&]() {
        std::vector<std::uint8_t> w(std::size_t(n_experts) * expert_bytes);
        for (auto& b : w) b = static_cast<std::uint8_t>(rng() & 0xFFu);
        for (int e = 0; e < n_experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                std::uint8_t* row = w.data() + (std::size_t(e) * rows + r) * row_bytes;
                for (int b = 0; b < k / 32; ++b) {
                    std::uint8_t* blk = row + std::size_t(b) * block_bytes;
                    if (type == kMXFP4) {
                        blk[0] = static_cast<std::uint8_t>(120 + ((e + r + b) % 5));
                    } else {
                        const std::uint16_t one = 0x3c00u; // fp16 1.0
                        std::memcpy(blk, &one, 2);
                    }
                }
            }
        }
        return w;
    };
    std::vector<std::uint8_t> gate_w = make_weights();
    std::vector<std::uint8_t> up_w = make_weights();
    std::vector<std::uint8_t> down_w = make_weights();

    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> x(std::size_t(x_tokens) * k);
    for (auto& v : x) v = dist(rng);
    std::vector<float> gx_in(std::size_t(routes) * k);
    for (auto& v : gx_in) v = dist(rng);

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer gwd = DeviceBuffer::allocate(gate_w.size(), "b32_g");
    DeviceBuffer uwd = DeviceBuffer::allocate(up_w.size(), "b32_u");
    DeviceBuffer dwd = DeviceBuffer::allocate(down_w.size(), "b32_d");
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "b32_x");
    DeviceBuffer gxd = DeviceBuffer::allocate(gx_in.size() * 4, "b32_gx");
    ROCMINFER_HIP_CHECK(hipMemcpy(gwd.data(), gate_w.data(), gate_w.size(),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uwd.data(), up_w.data(), up_w.size(),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(dwd.data(), down_w.data(), down_w.size(),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(xd.data(), x.data(), x.size() * 4,
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(gxd.data(), gx_in.data(), gx_in.size() * 4,
                                    hipMemcpyHostToDevice));

    const void* gate_ptrs_host[2] = {
        static_cast<const std::uint8_t*>(gwd.data()) + 0,
        static_cast<const std::uint8_t*>(gwd.data()) + expert_bytes};
    const void* up_ptrs_host[2] = {
        static_cast<const std::uint8_t*>(uwd.data()) + 0,
        static_cast<const std::uint8_t*>(uwd.data()) + expert_bytes};
    const void* down_ptrs_host[2] = {
        static_cast<const std::uint8_t*>(dwd.data()) + 0,
        static_cast<const std::uint8_t*>(dwd.data()) + expert_bytes};
    DeviceBuffer gptrs = DeviceBuffer::allocate(sizeof(gate_ptrs_host), "b32_gp");
    DeviceBuffer uptrs = DeviceBuffer::allocate(sizeof(up_ptrs_host), "b32_up");
    DeviceBuffer dptrs = DeviceBuffer::allocate(sizeof(down_ptrs_host), "b32_dp");
    DeviceBuffer counts = DeviceBuffer::allocate(sizeof(counts_host), "b32_cnt");
    DeviceBuffer offsets = DeviceBuffer::allocate(sizeof(offsets_host), "b32_off");
    DeviceBuffer row_ids = DeviceBuffer::allocate(sizeof(row_ids_host), "b32_rids");
    ROCMINFER_HIP_CHECK(hipMemcpy(gptrs.data(), gate_ptrs_host, sizeof(gate_ptrs_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uptrs.data(), up_ptrs_host, sizeof(up_ptrs_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(dptrs.data(), down_ptrs_host, sizeof(down_ptrs_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(counts.data(), counts_host, sizeof(counts_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(offsets.data(), offsets_host, sizeof(offsets_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(row_ids.data(), row_ids_host, sizeof(row_ids_host),
                                    hipMemcpyHostToDevice));

    // gate/up
    std::vector<float> gu_out(std::size_t(routes) * rows, 0.0f);
    DeviceBuffer gu = DeviceBuffer::allocate(gu_out.size() * 4, "b32_gu");
    const bool gu_ok = ops::ggml::grouped_moe_gate_up_silu_f32(
        type, reinterpret_cast<const void* const*>(gptrs.data()),
        reinterpret_cast<const void* const*>(uptrs.data()), counts.as<int>(),
        offsets.as<int>(), n_experts, rows, k, xd.as<float>(), x_tokens, 2,
        row_ids.as<int>(), rows, gu.as<float>(), stream->handle());
    stream->synchronize();
    ROCMINFER_HIP_CHECK(hipMemcpy(gu_out.data(), gu.data(), gu_out.size() * 4,
                                    hipMemcpyDeviceToHost));

    bool pass = gu_ok;
    double gu_max = 0.0, gu_peak = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        for (int rr = 0; rr < rows; ++rr) {
            const std::uint8_t* g_row = gate_w.data() +
                                          (std::size_t(e) * rows + rr) * row_bytes;
            const std::uint8_t* u_row = up_w.data() +
                                          (std::size_t(e) * rows + rr) * row_bytes;
            const std::vector<float> gw = decode_row32(type, g_row, k);
            const std::vector<float> uw = decode_row32(type, u_row, k);
            for (int r = offsets_host[e]; r < offsets_host[e] + counts_host[e]; ++r) {
                const int tok = row_ids_host[r];
                double gacc = 0.0, uacc = 0.0;
                for (int j = 0; j < k; ++j) {
                    const float wgv = f32_to_f16_to_f32(gw[std::size_t(j)]);
                    const float wuv = f32_to_f16_to_f32(uw[std::size_t(j)]);
                    const float xv = f32_to_f16_to_f32(x[std::size_t(tok) * k + j]);
                    gacc += double(wgv) * double(xv);
                    uacc += double(wuv) * double(xv);
                }
                const double ref = (double(gacc) / (1.0 + std::exp(-double(gacc)))) * double(uacc);
                const double got = double(gu_out[std::size_t(r) * rows + rr]);
                gu_peak = std::max(gu_peak, std::abs(ref));
                gu_max = std::max(gu_max, std::abs(ref - got));
            }
        }
    }
    pass = pass && std::isfinite(gu_max) && gu_max <= 1e-4 + 1e-4 * gu_peak;

    // down
    std::vector<float> down_out(std::size_t(routes) * rows, 0.0f);
    DeviceBuffer dn = DeviceBuffer::allocate(down_out.size() * 4, "b32_dn");
    const bool dn_ok = ops::ggml::grouped_moe_down_f32(
        type, reinterpret_cast<const void* const*>(dptrs.data()), counts.as<int>(),
        offsets.as<int>(), n_experts, rows, k, gxd.as<float>(), k, dn.as<float>(), rows, 2,
        stream->handle());
    stream->synchronize();
    ROCMINFER_HIP_CHECK(hipMemcpy(down_out.data(), dn.data(), down_out.size() * 4,
                                    hipMemcpyDeviceToHost));
    pass = pass && dn_ok;
    double dn_max = 0.0, dn_peak = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        for (int rr = 0; rr < rows; ++rr) {
            const std::uint8_t* row = down_w.data() +
                                       (std::size_t(e) * rows + rr) * row_bytes;
            const std::vector<float> wrow = decode_row32(type, row, k);
            for (int r = offsets_host[e]; r < offsets_host[e] + counts_host[e]; ++r) {
                double acc = 0.0;
                for (int j = 0; j < k; ++j) {
                    const float wv = f32_to_f16_to_f32(wrow[std::size_t(j)]);
                    const float xv =
                        f32_to_f16_to_f32(gx_in[std::size_t(r) * k + j]);
                    acc += double(wv) * double(xv);
                }
                const double got = double(down_out[std::size_t(r) * rows + rr]);
                dn_peak = std::max(dn_peak, std::abs(acc));
                dn_max = std::max(dn_max, std::abs(acc - got));
            }
        }
    }
    pass = pass && std::isfinite(dn_max) && dn_max <= 1e-4 + 1e-4 * dn_peak;
    std::printf("grouped %-6s gate/up max_abs=%.4g peak=%.4g down max_abs=%.4g peak=%.4g %s\n",
                name, gu_max, gu_peak, dn_max, dn_peak, pass ? "PASS" : "FAIL");
    return pass;
}

// Quantize one activation row into the runtime's per-32 int8 format (same formula as
// quantize_x_i8_kernel) and return the dequantized values for the reference dot product.
void quantize_host_i8(const std::vector<float>& x, int tokens, int k,
                        std::vector<std::int8_t>& xq, std::vector<float>& sx,
                        std::vector<std::int32_t>& sumq, std::vector<float>& xdeq) {
    const int blocks = k / 32;
    xq.assign(std::size_t(tokens) * k, 0);
    sx.assign(std::size_t(tokens) * blocks, 0.0f);
    sumq.assign(std::size_t(tokens) * blocks, 0);
    xdeq.assign(std::size_t(tokens) * k, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int b = 0; b < blocks; ++b) {
            const float* p = x.data() + std::size_t(t) * k + std::size_t(b) * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(p[j]));
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                int q = int(std::nearbyint(p[j] * inv));
                q = std::max(-127, std::min(127, q));
                xq[std::size_t(t) * k + std::size_t(b) * 32 + j] = static_cast<std::int8_t>(q);
                sum += q;
            }
            const float scale = amax * (1.0f / 127.0f);
            sx[std::size_t(t) * blocks + b] = scale;
            sumq[std::size_t(t) * blocks + b] = sum;
            for (int j = 0; j < 32; ++j) {
                const int q = xq[std::size_t(t) * k + std::size_t(b) * 32 + j];
                xdeq[std::size_t(t) * k + std::size_t(b) * 32 + j] = float(q) * scale;
            }
        }
    }
}

// Validates the int8/dot4 grouped-MoE route for MXFP4 (weights are exact twice-codes times
// E8M0*0.5; activations are per-32 int8 quantized) against a CPU reference.
bool run_mxfp4_grouped_a8_case(const char* label, int rows, int k,
                                 const std::vector<int>& counts_vec, int x_tokens,
                                 int max_count, bool loop_tiles) {
    const int n_experts = 2;
    const int routes = counts_vec[0] + counts_vec[1];
    const int counts_host[2] = {counts_vec[0], counts_vec[1]};
    const int offsets_host[2] = {0, counts_vec[0]};
    std::vector<int> row_ids_host(static_cast<std::size_t>(routes));
    for (int r = 0; r < routes; ++r) row_ids_host[std::size_t(r)] = r % x_tokens;
    const std::size_t row_bytes = std::size_t(k / 32) * 17u;
    const std::size_t expert_bytes = std::size_t(rows) * row_bytes;

    std::mt19937 rng(0xA8B10Cu ^ (kMXFP4 * 2654435761u) ^ std::uint32_t(rows * 31 + k));
    auto make_weights = [&]() {
        std::vector<std::uint8_t> w(std::size_t(n_experts) * expert_bytes);
        for (auto& b : w) b = static_cast<std::uint8_t>(rng() & 0xFFu);
        for (int e = 0; e < n_experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                std::uint8_t* row = w.data() + (std::size_t(e) * rows + r) * row_bytes;
                for (int b = 0; b < k / 32; ++b)
                    row[std::size_t(b) * 17] = static_cast<std::uint8_t>(120 + ((e + r + b) % 5));
            }
        }
        return w;
    };
    std::vector<std::uint8_t> gate_w = make_weights();
    std::vector<std::uint8_t> up_w = make_weights();
    std::vector<std::uint8_t> down_w = make_weights();

    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> x(std::size_t(x_tokens) * k);
    for (auto& v : x) v = dist(rng);
    std::vector<float> gx_in(std::size_t(routes) * k);
    for (auto& v : gx_in) v = dist(rng);
    std::vector<std::int8_t> xq, gxq;
    std::vector<float> sx, gsx, xdeq, gxdeq;
    std::vector<std::int32_t> sumq, gsumq;
    quantize_host_i8(x, x_tokens, k, xq, sx, sumq, xdeq);
    quantize_host_i8(gx_in, routes, k, gxq, gsx, gsumq, gxdeq);

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer gwd = DeviceBuffer::allocate(gate_w.size(), "a8_g");
    DeviceBuffer uwd = DeviceBuffer::allocate(up_w.size(), "a8_u");
    DeviceBuffer dwd = DeviceBuffer::allocate(down_w.size(), "a8_d");
    DeviceBuffer xqd = DeviceBuffer::allocate(xq.size(), "a8_xq");
    DeviceBuffer sxd = DeviceBuffer::allocate(sx.size() * 4, "a8_sx");
    DeviceBuffer sumd = DeviceBuffer::allocate(sumq.size() * 4, "a8_sum");
    DeviceBuffer gxqd = DeviceBuffer::allocate(gxq.size(), "a8_gxq");
    DeviceBuffer gsxd = DeviceBuffer::allocate(gsx.size() * 4, "a8_gsx");
    DeviceBuffer gsumd = DeviceBuffer::allocate(gsumq.size() * 4, "a8_gsum");
    ROCMINFER_HIP_CHECK(hipMemcpy(gwd.data(), gate_w.data(), gate_w.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uwd.data(), up_w.data(), up_w.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(dwd.data(), down_w.data(), down_w.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(xqd.data(), xq.data(), xq.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(sxd.data(), sx.data(), sx.size() * 4, hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(sumd.data(), sumq.data(), sumq.size() * 4, hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(gxqd.data(), gxq.data(), gxq.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(gsxd.data(), gsx.data(), gsx.size() * 4, hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(gsumd.data(), gsumq.data(), gsumq.size() * 4, hipMemcpyHostToDevice));

    const void* gate_ptrs_host[2] = {
        static_cast<const std::uint8_t*>(gwd.data()),
        static_cast<const std::uint8_t*>(gwd.data()) + expert_bytes};
    const void* up_ptrs_host[2] = {
        static_cast<const std::uint8_t*>(uwd.data()),
        static_cast<const std::uint8_t*>(uwd.data()) + expert_bytes};
    const void* down_ptrs_host[2] = {
        static_cast<const std::uint8_t*>(dwd.data()),
        static_cast<const std::uint8_t*>(dwd.data()) + expert_bytes};
    DeviceBuffer gptrs = DeviceBuffer::allocate(sizeof(gate_ptrs_host), "a8_gp");
    DeviceBuffer uptrs = DeviceBuffer::allocate(sizeof(up_ptrs_host), "a8_up");
    DeviceBuffer dptrs = DeviceBuffer::allocate(sizeof(down_ptrs_host), "a8_dp");
    DeviceBuffer counts = DeviceBuffer::allocate(sizeof(counts_host), "a8_cnt");
    DeviceBuffer offsets = DeviceBuffer::allocate(sizeof(offsets_host), "a8_off");
    DeviceBuffer row_ids = DeviceBuffer::allocate(row_ids_host.size() * 4, "a8_rids");
    ROCMINFER_HIP_CHECK(hipMemcpy(gptrs.data(), gate_ptrs_host, sizeof(gate_ptrs_host), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uptrs.data(), up_ptrs_host, sizeof(up_ptrs_host), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(dptrs.data(), down_ptrs_host, sizeof(down_ptrs_host), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(counts.data(), counts_host, sizeof(counts_host), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(offsets.data(), offsets_host, sizeof(offsets_host), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(row_ids.data(), row_ids_host.data(), row_ids_host.size() * 4, hipMemcpyHostToDevice));

    std::vector<float> gu_out(std::size_t(routes) * rows, 0.0f);
    DeviceBuffer gu = DeviceBuffer::allocate(gu_out.size() * 4, "a8_gu");
    const bool gu_ok = ops::ggml::grouped_moe_gate_up_silu_i8_f32(
        kMXFP4, reinterpret_cast<const void* const*>(gptrs.data()),
        reinterpret_cast<const void* const*>(uptrs.data()), counts.as<int>(), offsets.as<int>(),
        n_experts, rows, k, xqd.as<std::int8_t>(), sxd.as<float>(), sumd.as<std::int32_t>(),
        x_tokens, max_count, row_ids.as<int>(), rows, gu.as<float>(), stream->handle());
    stream->synchronize();
    ROCMINFER_HIP_CHECK(hipMemcpy(gu_out.data(), gu.data(), gu_out.size() * 4, hipMemcpyDeviceToHost));

    bool pass = gu_ok;
    double gu_max = 0.0, gu_peak = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        for (int rr = 0; rr < rows; ++rr) {
            const std::uint8_t* g_row = gate_w.data() + (std::size_t(e) * rows + rr) * row_bytes;
            const std::uint8_t* u_row = up_w.data() + (std::size_t(e) * rows + rr) * row_bytes;
            const std::vector<float> gw = decode_row32(kMXFP4, g_row, k);
            const std::vector<float> uw = decode_row32(kMXFP4, u_row, k);
            for (int r = offsets_host[e]; r < offsets_host[e] + counts_host[e]; ++r) {
                const int tok = row_ids_host[std::size_t(r)];
                double gacc = 0.0, uacc = 0.0;
                for (int j = 0; j < k; ++j) {
                    const double xv = double(xdeq[std::size_t(tok) * k + j]);
                    gacc += double(gw[std::size_t(j)]) * xv;
                    uacc += double(uw[std::size_t(j)]) * xv;
                }
                const double ref = (gacc / (1.0 + std::exp(-gacc))) * uacc;
                const double got = double(gu_out[std::size_t(r) * rows + rr]);
                gu_peak = std::max(gu_peak, std::abs(ref));
                gu_max = std::max(gu_max, std::abs(ref - got));
            }
        }
    }
    pass = pass && std::isfinite(gu_max) && gu_max <= 1e-4 + 1e-4 * gu_peak;

    const int down_rows = rows;
    std::vector<float> down_out(std::size_t(routes) * down_rows, 0.0f);
    DeviceBuffer dn = DeviceBuffer::allocate(down_out.size() * 4, "a8_dn");
    const bool dn_ok = ops::ggml::grouped_moe_down_i8_f32(
        kMXFP4, reinterpret_cast<const void* const*>(dptrs.data()), counts.as<int>(),
        offsets.as<int>(), n_experts, down_rows, k, gxqd.as<std::int8_t>(), gsxd.as<float>(),
        gsumd.as<std::int32_t>(), max_count, dn.as<float>(), down_rows, stream->handle(),
        loop_tiles);
    stream->synchronize();
    ROCMINFER_HIP_CHECK(hipMemcpy(down_out.data(), dn.data(), down_out.size() * 4, hipMemcpyDeviceToHost));
    pass = pass && dn_ok;
    double dn_max = 0.0, dn_peak = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        for (int rr = 0; rr < down_rows; ++rr) {
            const std::uint8_t* row = down_w.data() +
                                       (std::size_t(e) * down_rows + rr) * row_bytes;
            const std::vector<float> wrow = decode_row32(kMXFP4, row, k);
            for (int r = offsets_host[e]; r < offsets_host[e] + counts_host[e]; ++r) {
                double acc = 0.0;
                for (int j = 0; j < k; ++j) {
                    acc += double(wrow[std::size_t(j)]) *
                           double(gxdeq[std::size_t(r) * k + j]);
                }
                const double got = double(down_out[std::size_t(r) * down_rows + rr]);
                dn_peak = std::max(dn_peak, std::abs(acc));
                dn_max = std::max(dn_max, std::abs(acc - got));
            }
        }
    }
    pass = pass && std::isfinite(dn_max) && dn_max <= 1e-4 + 1e-4 * dn_peak;
    std::printf("grouped %s gate/up max_abs=%.4g peak=%.4g down max_abs=%.4g peak=%.4g %s\n",
                label, gu_max, gu_peak, dn_max, dn_peak, pass ? "PASS" : "FAIL");
    return pass;
}

// Decode one Q6_K block (256 values) using the same layout as the kernel's staging path.
void decode_block_q6k(const std::uint8_t* blk, float* out) {
    const float d = f16_to_f32(std::uint16_t(blk[208]) | (std::uint16_t(blk[209]) << 8));
    const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
    auto load32 = [](const std::uint8_t* p) {
        return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
               (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
    };
    for (int c = 0; c < 64; ++c) {
        const int g = c >> 2;
        const int kk = c & 3;
        const int ip = g >> 3;
        const int h = g & 7;
        const int ql_off = 64 * ip + ((h & 2) ? 32 : 0) + (h & 1) * 16 + 4 * kk;
        const int qh_off = 32 * ip + (h & 1) * 16 + 4 * kk;
        const int shift = (h >= 4 ? 4 : 0) + ((h & 2) ? 2 : 0);
        const std::uint32_t qlb = load32(blk + ql_off);
        const std::uint32_t nib = (h >= 4) ? ((qlb >> 4) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
        const std::uint32_t qhb = load32(blk + 128 + qh_off);
        const std::uint32_t hb = ((qhb >> shift) & 0x03030303u) << 4;
        const std::uint32_t qv = nib | hb;
        for (int t = 0; t < 4; ++t) {
            const int q = int((qv >> (8 * t)) & 0xFFu);
            out[c * 4 + t] = d * float(sc[g]) * float(q - 32);
        }
    }
}

// Validates the LDS-tiled int8 grouped-down route for Q6_K (per-16 weight scales) with
// skewed route counts that exceed max_count and require the LoopTiles second pass.
bool run_q6k_grouped_a8_tiled_case() {
    const int n_experts = 2;
    const int rows = 16;
    const int k = 512;
    const int counts_host[2] = {49, 15};
    const int offsets_host[2] = {0, 49};
    const int routes = counts_host[0] + counts_host[1];
    const int x_tokens = 8;
    const std::size_t row_bytes = std::size_t(k / 256) * 210u;
    const std::size_t expert_bytes = std::size_t(rows) * row_bytes;
    std::mt19937 rng(0x6B60u ^ 0x51ABu);
    std::vector<std::uint8_t> down_w(std::size_t(n_experts) * expert_bytes);
    for (auto& b : down_w) b = static_cast<std::uint8_t>(rng() & 0xFFu);
    for (int e = 0; e < n_experts; ++e) {
        for (int r = 0; r < rows; ++r) {
            std::uint8_t* row = down_w.data() + (std::size_t(e) * rows + r) * row_bytes;
            for (int b = 0; b < k / 256; ++b) {
                std::uint8_t* blk = row + std::size_t(b) * 210u;
                blk[208] = 0x00;
                blk[209] = 0x3c; // fp16 1.0
                for (int g = 0; g < 16; ++g)
                    blk[192 + g] = static_cast<std::uint8_t>(std::int8_t(-8 + ((e + r + g + b) % 17)));
            }
        }
    }
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> gx_in(std::size_t(routes) * k);
    for (auto& v : gx_in) v = dist(rng);
    std::vector<std::int8_t> gxq;
    std::vector<float> gsx, gxdeq;
    std::vector<std::int32_t> gsumq;
    quantize_host_i8(gx_in, routes, k, gxq, gsx, gsumq, gxdeq);
    std::vector<int> row_ids_host(static_cast<std::size_t>(routes));
    for (int r = 0; r < routes; ++r) row_ids_host[std::size_t(r)] = r % x_tokens;

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer dwd = DeviceBuffer::allocate(down_w.size(), "q6_d");
    DeviceBuffer gxqd = DeviceBuffer::allocate(gxq.size(), "q6_gxq");
    DeviceBuffer gsxd = DeviceBuffer::allocate(gsx.size() * 4, "q6_gsx");
    DeviceBuffer gsumd = DeviceBuffer::allocate(gsumq.size() * 4, "q6_gsum");
    ROCMINFER_HIP_CHECK(hipMemcpy(dwd.data(), down_w.data(), down_w.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(gxqd.data(), gxq.data(), gxq.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(gsxd.data(), gsx.data(), gsx.size() * 4, hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(gsumd.data(), gsumq.data(), gsumq.size() * 4, hipMemcpyHostToDevice));
    const void* down_ptrs_host[2] = {
        static_cast<const std::uint8_t*>(dwd.data()),
        static_cast<const std::uint8_t*>(dwd.data()) + expert_bytes};
    DeviceBuffer dptrs = DeviceBuffer::allocate(sizeof(down_ptrs_host), "q6_dp");
    DeviceBuffer counts = DeviceBuffer::allocate(sizeof(counts_host), "q6_cnt");
    DeviceBuffer offsets = DeviceBuffer::allocate(sizeof(offsets_host), "q6_off");
    ROCMINFER_HIP_CHECK(hipMemcpy(dptrs.data(), down_ptrs_host, sizeof(down_ptrs_host), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(counts.data(), counts_host, sizeof(counts_host), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(offsets.data(), offsets_host, sizeof(offsets_host), hipMemcpyHostToDevice));

    std::vector<float> out_host(std::size_t(routes) * rows, 0.0f);
    DeviceBuffer out = DeviceBuffer::allocate(out_host.size() * 4, "q6_out");
    const bool ok = ops::ggml::grouped_moe_down_i8_f32(
        kQ6_K, reinterpret_cast<const void* const*>(dptrs.data()), counts.as<int>(),
        offsets.as<int>(), n_experts, rows, k, gxqd.as<std::int8_t>(), gsxd.as<float>(),
        gsumd.as<std::int32_t>(), 48, out.as<float>(), rows, stream->handle(), true);
    stream->synchronize();
    ROCMINFER_HIP_CHECK(hipMemcpy(out_host.data(), out.data(), out_host.size() * 4, hipMemcpyDeviceToHost));

    bool pass = ok;
    double max_abs = 0.0, peak = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        for (int rr = 0; rr < rows; ++rr) {
            const std::uint8_t* row = down_w.data() + (std::size_t(e) * rows + rr) * row_bytes;
            std::vector<float> wrow(static_cast<std::size_t>(k));
            for (int b = 0; b < k / 256; ++b)
                decode_block_q6k(row + std::size_t(b) * 210u, wrow.data() + std::size_t(b) * 256);
            for (int r = offsets_host[e]; r < offsets_host[e] + counts_host[e]; ++r) {
                double acc = 0.0;
                for (int j = 0; j < k; ++j)
                    acc += double(wrow[std::size_t(j)]) * double(gxdeq[std::size_t(r) * k + j]);
                const double got = double(out_host[std::size_t(r) * rows + rr]);
                peak = std::max(peak, std::abs(acc));
                max_abs = std::max(max_abs, std::abs(acc - got));
            }
        }
    }
    pass = pass && std::isfinite(max_abs) && max_abs <= 1e-4 + 1e-4 * peak;
    std::printf("grouped Q6_K-A8-tiled down max_abs=%.4g peak=%.4g %s\n", max_abs, peak,
                pass ? "PASS" : "FAIL");
    return pass;
}

bool run_pair_scale_order_case() {
    const int n_experts = 2;
    const int rows = 1;
    const int k = 32;
    const int routes = 3;
    const int x_tokens = 2;
    const float gate_cap = 100.0f;
    const float up_cap = 100.0f;

    std::vector<float> gate_w(std::size_t(n_experts) * rows * k, 1.0f);
    std::vector<float> up_w(std::size_t(n_experts) * rows * k, 1.0f);
    std::vector<float> x(std::size_t(x_tokens) * k, 1.0f);
    DeviceBuffer gwd = DeviceBuffer::allocate(gate_w.size() * 4, "situ_g");
    DeviceBuffer uwd = DeviceBuffer::allocate(up_w.size() * 4, "situ_u");
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "situ_x");
    ROCMINFER_HIP_CHECK(hipMemcpy(gwd.data(), gate_w.data(), gate_w.size() * 4,
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uwd.data(), up_w.data(), up_w.size() * 4,
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(xd.data(), x.data(), x.size() * 4, hipMemcpyHostToDevice));

    const void* gate_ptrs_host[2] = {gwd.data(), gwd.data()};
    const void* up_ptrs_host[2] = {uwd.data(), uwd.data()};
    const int counts_host[2] = {2, 1};
    const int offsets_host[2] = {0, 2};
    const int row_ids_host[3] = {0, 0, 1};
    // Expert-indexed pair scales: expert 0 => 1.0, expert 1 => 2.0.
    const float pair_scale_host[2] = {1.0f, 2.0f};

    DeviceBuffer gptrs = DeviceBuffer::allocate(sizeof(gate_ptrs_host), "situ_gp");
    DeviceBuffer uptrs = DeviceBuffer::allocate(sizeof(up_ptrs_host), "situ_up");
    DeviceBuffer counts = DeviceBuffer::allocate(sizeof(counts_host), "situ_cnt");
    DeviceBuffer offsets = DeviceBuffer::allocate(sizeof(offsets_host), "situ_off");
    DeviceBuffer row_ids = DeviceBuffer::allocate(sizeof(row_ids_host), "situ_rids");
    DeviceBuffer ps = DeviceBuffer::allocate(sizeof(pair_scale_host), "situ_ps");
    DeviceBuffer out = DeviceBuffer::allocate(std::size_t(routes) * rows * 4, "situ_out");
    ROCMINFER_HIP_CHECK(hipMemcpy(gptrs.data(), gate_ptrs_host, sizeof(gate_ptrs_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uptrs.data(), up_ptrs_host, sizeof(up_ptrs_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(counts.data(), counts_host, sizeof(counts_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(offsets.data(), offsets_host, sizeof(offsets_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(row_ids.data(), row_ids_host, sizeof(row_ids_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(ps.data(), pair_scale_host, sizeof(pair_scale_host),
                                    hipMemcpyHostToDevice));
    const float sentinel = -999.0f;
    std::vector<float> out_host(routes, sentinel);
    ROCMINFER_HIP_CHECK(hipMemcpy(out.data(), out_host.data(), out_host.size() * 4,
                                    hipMemcpyHostToDevice));

    Device device;
    auto stream = device.create_stream();
    const bool ok = ops::ggml::grouped_moe_gate_up_situ_f32(
        kF32, reinterpret_cast<const void* const*>(gptrs.data()),
        reinterpret_cast<const void* const*>(uptrs.data()), counts.as<int>(), offsets.as<int>(),
        n_experts, rows, k, xd.as<float>(), x_tokens, 2, row_ids.as<int>(), rows,
        out.as<float>(), ps.as<float>(), gate_cap, up_cap, stream->handle());
    stream->synchronize();
    if (!ok) {
        std::fprintf(stderr, "FAIL: grouped_moe_gate_up_situ_f32 returned false\n");
        return false;
    }
    ROCMINFER_HIP_CHECK(hipMemcpy(out_host.data(), out.data(), out_host.size() * 4,
                                    hipMemcpyDeviceToHost));

    auto expected = [&](float scale) {
        const double g = double(k) * double(scale);
        const double u = g;
        const double gate = double(gate_cap) * std::tanh(g / double(gate_cap)) *
                              (1.0 / (1.0 + std::exp(-g)));
        return float(gate * (double(up_cap) * std::tanh(u / double(up_cap))));
    };
    const float e0 = expected(1.0f);
    const float e1 = expected(2.0f);
    bool pass = std::isfinite(out_host[0]) && std::isfinite(out_host[1]) &&
                std::isfinite(out_host[2]);
    pass = pass && std::abs(out_host[0] - e0) <= 2e-3f &&
           std::abs(out_host[1] - e0) <= 2e-3f &&
           std::abs(out_host[2] - e1) <= 5e-3f;
    std::printf("grouped situ pair-scale order: routes=[%.6f %.6f %.6f] "
                "expected=[%.6f %.6f %.6f] %s\n",
                out_host[0], out_host[1], out_host[2], e0, e0, e1, pass ? "PASS" : "FAIL");
    return pass;
}

bool run_route_tile_case(std::uint32_t type, const char* name, int count, bool geglu,
                          bool loop_tiles_geglu = true) {
    const int rows = 4;
    const int k = 256;
    const int x_tokens = count;
    const int max_count = 48; // the runtime's fixed grouped launch bound
    const int block_bytes = type == kIQ3_XXS ? 98 : 74;
    const std::size_t wbytes =
        std::size_t(rows) * std::size_t(k / 256) * std::size_t(block_bytes);
    std::vector<std::uint8_t> w(wbytes, 0);

    DeviceBuffer gwd = DeviceBuffer::allocate(wbytes, "rt_g");
    DeviceBuffer uwd = DeviceBuffer::allocate(wbytes, "rt_u");
    ROCMINFER_HIP_CHECK(hipMemcpy(gwd.data(), w.data(), wbytes, hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uwd.data(), w.data(), wbytes, hipMemcpyHostToDevice));
    const void* gate_ptrs_host[1] = {gwd.data()};
    const void* up_ptrs_host[1] = {uwd.data()};
    DeviceBuffer gptrs = DeviceBuffer::allocate(sizeof(gate_ptrs_host), "rt_gp");
    DeviceBuffer uptrs = DeviceBuffer::allocate(sizeof(up_ptrs_host), "rt_up");
    ROCMINFER_HIP_CHECK(hipMemcpy(gptrs.data(), gate_ptrs_host, sizeof(gate_ptrs_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(uptrs.data(), up_ptrs_host, sizeof(up_ptrs_host),
                                    hipMemcpyHostToDevice));

    const int counts_host[1] = {count};
    const int offsets_host[1] = {0};
    DeviceBuffer counts = DeviceBuffer::allocate(sizeof(counts_host), "rt_cnt");
    DeviceBuffer offsets = DeviceBuffer::allocate(sizeof(offsets_host), "rt_off");
    ROCMINFER_HIP_CHECK(hipMemcpy(counts.data(), counts_host, sizeof(counts_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(offsets.data(), offsets_host, sizeof(offsets_host),
                                    hipMemcpyHostToDevice));

    std::vector<std::int8_t> xq(std::size_t(x_tokens) * k, 0);
    std::vector<float> sx(std::size_t(x_tokens) * (k / 32), 0.0f);
    std::vector<std::int32_t> sumq(std::size_t(x_tokens) * (k / 32), 0);
    std::vector<int> row_ids_host(static_cast<std::size_t>(count), 0);
    for (int i = 0; i < count; ++i) row_ids_host[std::size_t(i)] = i;
    DeviceBuffer xqd = DeviceBuffer::allocate(xq.size(), "rt_xq");
    DeviceBuffer sxd = DeviceBuffer::allocate(sx.size() * 4, "rt_sx");
    DeviceBuffer sumd = DeviceBuffer::allocate(sumq.size() * 4, "rt_sum");
    DeviceBuffer rids = DeviceBuffer::allocate(row_ids_host.size() * 4, "rt_rids");
    ROCMINFER_HIP_CHECK(hipMemcpy(xqd.data(), xq.data(), xq.size(), hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(sxd.data(), sx.data(), sx.size() * 4,
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(sumd.data(), sumq.data(), sumq.size() * 4,
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(rids.data(), row_ids_host.data(), row_ids_host.size() * 4,
                                    hipMemcpyHostToDevice));

    const std::size_t out_elems = std::size_t(count) * rows;
    const float sentinel = -12345.0f;
    std::vector<float> out_host(out_elems, sentinel);
    DeviceBuffer out = DeviceBuffer::allocate(out_elems * 4, "rt_out");
    ROCMINFER_HIP_CHECK(hipMemcpy(out.data(), out_host.data(), out_elems * 4,
                                    hipMemcpyHostToDevice));

    Device device;
    auto stream = device.create_stream();
    bool ok = false;
    if (geglu) {
        ok = ops::ggml::grouped_moe_gate_up_geglu_i8_f32(
            type, reinterpret_cast<const void* const*>(gptrs.data()),
            reinterpret_cast<const void* const*>(uptrs.data()), counts.as<int>(),
            offsets.as<int>(), 1, rows, k, xqd.as<std::int8_t>(), sxd.as<float>(),
            sumd.as<std::int32_t>(), x_tokens, max_count, rids.as<int>(), rows,
            out.as<float>(), stream->handle(), loop_tiles_geglu);
    } else {
        ok = ops::ggml::grouped_moe_gate_up_silu_i8_f32(
            type, reinterpret_cast<const void* const*>(gptrs.data()),
            reinterpret_cast<const void* const*>(uptrs.data()), counts.as<int>(),
            offsets.as<int>(), 1, rows, k, xqd.as<std::int8_t>(), sxd.as<float>(),
            sumd.as<std::int32_t>(), x_tokens, max_count, rids.as<int>(), rows,
            out.as<float>(), stream->handle());
    }
    stream->synchronize();
    if (!ok) {
        std::fprintf(stderr, "FAIL: route-tile launch returned false (%s count=%d)\n", name,
                     count);
        return false;
    }
    ROCMINFER_HIP_CHECK(hipMemcpy(out_host.data(), out.data(), out_elems * 4,
                                    hipMemcpyDeviceToHost));
    int unwritten = 0;
    for (float v : out_host) {
        if (v == sentinel || !std::isfinite(v) || v != 0.0f) ++unwritten;
    }
    const bool pass = unwritten == 0;
    std::printf("grouped %-7s %-6s count=%3d rows=%d unwritten_or_bad=%d %s\n", name,
                geglu ? "geglu" : "silu", count, rows, unwritten, pass ? "PASS" : "FAIL");
    return pass;
}

// §8.6 device-routed compact job table: routes to non-resident experts must be skipped
// (counts = 0, token_routes = -1, null weight pointers) while active routes resolve
// `slot_table[route_ids[j]] + plane_offset` and scale the route weight. Passing a null
// active mask must reproduce the full job table.
bool run_window_jobs_case() {
    const int experts = 4;
    const int jobs = 6;
    const int topk = 2;
    const int route_ids_host[6] = {0, 1, 2, 1, 3, 1};
    const float route_w_host[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::uint8_t active_host[4] = {0, 1, 0, 1};
    // Arbitrary 1 MiB-spaced fake base addresses: the kernel only does address arithmetic,
    // the test never dereferences them.
    const std::uint64_t slot_table_host[4] = {0x100000ull, 0x200000ull, 0x300000ull,
                                               0x400000ull};
    const std::uint64_t off_gate = 0x10ull, off_up = 0x20ull, off_down = 0x30ull;
    const float weight_scale = 2.0f;

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer ids_d = DeviceBuffer::allocate(jobs * 4, "wj_ids");
    DeviceBuffer w_d = DeviceBuffer::allocate(jobs * 4, "wj_w");
    DeviceBuffer active_d = DeviceBuffer::allocate(experts, "wj_active");
    DeviceBuffer table_d = DeviceBuffer::allocate(experts * 8, "wj_table");
    DeviceBuffer wg_d = DeviceBuffer::allocate(jobs * 8, "wj_wg");
    DeviceBuffer wu_d = DeviceBuffer::allocate(jobs * 8, "wj_wu");
    DeviceBuffer wd_d = DeviceBuffer::allocate(jobs * 8, "wj_wd");
    DeviceBuffer ww_d = DeviceBuffer::allocate(jobs * 4, "wj_ww");
    DeviceBuffer counts_d = DeviceBuffer::allocate(jobs * 4, "wj_counts");
    DeviceBuffer offsets_d = DeviceBuffer::allocate(jobs * 4, "wj_offsets");
    DeviceBuffer tr_d = DeviceBuffer::allocate(jobs * 4, "wj_tr");
    DeviceBuffer rows_d = DeviceBuffer::allocate(jobs * 4, "wj_rows");

    ROCMINFER_HIP_CHECK(hipMemcpy(ids_d.data(), route_ids_host, sizeof(route_ids_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(w_d.data(), route_w_host, sizeof(route_w_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(active_d.data(), active_host, sizeof(active_host),
                                    hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(table_d.data(), slot_table_host, sizeof(slot_table_host),
                                    hipMemcpyHostToDevice));

    std::uint64_t wg[6] = {}, wu[6] = {}, wd[6] = {};
    float ww[6] = {};
    int counts[6] = {}, offsets[6] = {}, tr[6] = {}, rows[6] = {};

    auto readback = [&]() {
        stream->synchronize();
        ROCMINFER_HIP_CHECK(hipMemcpy(wg, wg_d.data(), sizeof(wg), hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(hipMemcpy(wu, wu_d.data(), sizeof(wu), hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(hipMemcpy(wd, wd_d.data(), sizeof(wd), hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(hipMemcpy(ww, ww_d.data(), sizeof(ww), hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(
            hipMemcpy(counts, counts_d.data(), sizeof(counts), hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(
            hipMemcpy(offsets, offsets_d.data(), sizeof(offsets), hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(hipMemcpy(tr, tr_d.data(), sizeof(tr), hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(hipMemcpy(rows, rows_d.data(), sizeof(rows), hipMemcpyDeviceToHost));
    };

    ops::ggml::moe_build_device_jobs_window_f32(
        ids_d.as<int>(), w_d.as<float>(), active_d.as<std::uint8_t>(), table_d.as<std::uint64_t>(),
        off_gate, off_up, off_down, weight_scale, nullptr, jobs, topk, wg_d.as<std::uint64_t>(),
        wu_d.as<std::uint64_t>(), wd_d.as<std::uint64_t>(), ww_d.as<float>(), counts_d.as<int>(),
        offsets_d.as<int>(), tr_d.as<int>(), rows_d.as<int>(), stream->handle());
    readback();

    bool pass = true;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL window jobs: %s\n", what);
            pass = false;
        }
    };
    for (int j = 0; j < jobs; ++j) {
        const int e = route_ids_host[j];
        const bool active = active_host[e] != 0;
        if (active) {
            const std::uint64_t base = slot_table_host[e];
            check(wg[j] == base + off_gate, "wg active");
            check(wu[j] == base + off_up, "wu active");
            check(wd[j] == base + off_down, "wd active");
            check(std::fabs(ww[j] - route_w_host[j] * weight_scale) < 1e-6f, "weight active");
            check(counts[j] == 1, "count active");
            check(offsets[j] == j, "offset active");
            check(tr[j] == j, "token_route active");
        } else {
            check(wg[j] == 0 && wu[j] == 0 && wd[j] == 0, "null ptr inactive");
            check(ww[j] == 0.0f, "zero weight inactive");
            check(counts[j] == 0, "zero count inactive");
            check(tr[j] == -1, "token_route -1 inactive");
        }
        check(rows[j] == j / topk, "row id");
    }

    // Null active mask: every route becomes a job.
    ops::ggml::moe_build_device_jobs_window_f32(
        ids_d.as<int>(), w_d.as<float>(), nullptr, table_d.as<std::uint64_t>(), off_gate,
        off_up, off_down, weight_scale, nullptr, jobs, topk, wg_d.as<std::uint64_t>(),
        wu_d.as<std::uint64_t>(), wd_d.as<std::uint64_t>(), ww_d.as<float>(), counts_d.as<int>(),
        offsets_d.as<int>(), tr_d.as<int>(), rows_d.as<int>(), stream->handle());
    readback();
    check(wg[0] == slot_table_host[0] + off_gate, "null mask resolves first route");
    check(wg[2] == slot_table_host[2] + off_gate, "null mask resolves third route");
    check(counts[0] == 1 && counts[2] == 1, "null mask counts");
    check(tr[0] == 0 && tr[2] == 2, "null mask token routes");
    check(std::fabs(ww[4] - route_w_host[4] * weight_scale) < 1e-6f,
          "null mask weight scaling");
    std::printf("window jobs %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    bool ok = true;
    ok = run_pair_scale_order_case() && ok;
    ok = run_block32_grouped_case(kMXFP4, "MXFP4") && ok;
    ok = run_block32_grouped_case(kQ8_0, "Q8_0") && ok;
    ok = run_mxfp4_grouped_a8_case("MXFP4-A8", 4, 256, {2, 2}, 2, 2, false) && ok;
    ok = run_mxfp4_grouped_a8_case("MXFP4-A8-tiled", 16, 512, {49, 15}, 8, 48, true) && ok;
    ok = run_q6k_grouped_a8_tiled_case() && ok;
    ok = run_window_jobs_case() && ok;
    const int counts[] = {47, 48, 49, 96, 97};
    for (int count : counts) {
        ok = run_route_tile_case(kIQ2_XS, "IQ2_XS", count, false) && ok;
        ok = run_route_tile_case(kIQ3_XXS, "IQ3_XXS", count, false) && ok;
    }
    ok = run_route_tile_case(kIQ2_XS, "IQ2_XS", 49, true, true) && ok;
    ok = run_route_tile_case(kIQ3_XXS, "IQ3_XXS", 97, true, true) && ok;

    std::printf("%s\n", ok ? "grouped moe oracles PASS" : "grouped moe oracles FAIL");
    return ok ? 0 : 1;
}
