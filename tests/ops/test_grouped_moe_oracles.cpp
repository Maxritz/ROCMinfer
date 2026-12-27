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

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace rocminfer;

namespace {

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kIQ2_XS = 17;
constexpr std::uint32_t kIQ3_XXS = 18;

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

} // namespace

int main() {
    bool ok = true;
    ok = run_pair_scale_order_case() && ok;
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
