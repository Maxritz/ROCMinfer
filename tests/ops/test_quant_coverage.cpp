// Production-dispatch quantisation coverage.
//
// The previous version of this test was a hand-maintained switch table that
// returned true for almost every registered type without calling any
// production code. It could not detect a missing kernel switch case.
//
// This version interrogates the real dispatchers for every registered GGUF
// type with zero-filled weights and activations. A zero weight tensor has a
// mathematically exact result of zero for every linear/MoE operation, so a
// sentinel-filled output verifies that the selected kernel actually runs and
// writes every output element, while any missing dispatch case either throws
// from matmul_f32 or returns false (and leaves the sentinel untouched).
// Numerical parity with an independent CPU decoder across all formats and
// shapes is covered by tests/ops/test_matmul_oracles.cpp.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"
#include "ops/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace rocminfer;
using rocminfer::ops::TypeInfo;
using rocminfer::ops::type_info;

namespace {

int g_failures = 0;

void expect(bool ok, const TypeInfo& info, const char* op) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s missing or failing %s dispatch\n", info.name.data(), op);
        ++g_failures;
    }
}

// Every output element must be the exact zero produced by zero weights.
bool all_zero(const std::vector<float>& v) {
    for (float f : v)
        if (f != 0.0f || !std::isfinite(f)) return false;
    return true;
}

} // namespace

int main() {
    Device device;
    auto stream = device.create_stream();
    const int rows = 16;
    const int k = 256;
    const int tiles = 12;

    int registered = 0;
    int grouped_types = 0;
    int fused_types = 0;
    int i8_types = 0;
    for (std::uint32_t id = 0; id < 256; ++id) {
        const TypeInfo* info = type_info(id);
        if (!info) continue;
        ++registered;
        const std::uint32_t type = id;
        const std::size_t row_bytes =
            std::size_t(k) / info->block_elems * info->block_bytes;
        const std::size_t wbytes = std::size_t(rows) * row_bytes;

        std::vector<std::uint8_t> zero_w(wbytes, 0);
        std::vector<float> zero_x(std::size_t(tiles) * k, 0.0f);
        const float sentinel = -12345.0f;

        DeviceBuffer wd = DeviceBuffer::allocate(wbytes, "cov_w");
        DeviceBuffer xd = DeviceBuffer::allocate(zero_x.size() * 4, "cov_x");
        DeviceBuffer od = DeviceBuffer::allocate(
            std::max<std::size_t>(1, std::size_t(tiles) * rows) * 4, "cov_o");
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(wd.data(), zero_w.data(), wbytes,
                                            hipMemcpyHostToDevice, stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), zero_x.data(), zero_x.size() * 4,
                                            hipMemcpyHostToDevice, stream->handle()));
        stream->synchronize();

        // 1. Dense matmul dispatch, decode (T=1) and prefill (T=12) shapes.
        for (int tokens : {1, tiles}) {
            const std::size_t out_elems = std::size_t(tokens) * rows;
            std::vector<float> host_out(out_elems, sentinel);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(od.data(), host_out.data(), out_elems * 4,
                                                hipMemcpyHostToDevice, stream->handle()));
            bool threw = false;
            try {
                ops::ggml::matmul_f32(type, wd.data(), rows, k, xd.as<float>(), tokens, rows,
                                       od.as<float>(), stream->handle());
            } catch (const std::exception& e) {
                threw = true;
                std::fprintf(stderr, "FAIL: %s matmul_f32(T=%d) threw: %s\n",
                             info->name.data(), tokens, e.what());
            }
            stream->synchronize();
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(host_out.data(), od.data(), out_elems * 4,
                                                hipMemcpyDeviceToHost, stream->handle()));
            stream->synchronize();
            expect(!threw && all_zero(host_out), *info, "matmul");
        }

        // 2. Row dequantisation and gather-dequantisation dispatch.
        {
            DeviceBuffer dd = DeviceBuffer::allocate(std::size_t(rows) * k * 4, "cov_d");
            const int ids_host[2] = {0, rows - 1};
            DeviceBuffer ids = DeviceBuffer::allocate(sizeof(ids_host), "cov_ids");
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(ids.data(), ids_host, sizeof(ids_host),
                                                hipMemcpyHostToDevice, stream->handle()));
            std::vector<float> host_out(std::size_t(rows) * k, sentinel);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(dd.data(), host_out.data(),
                                                host_out.size() * 4,
                                                hipMemcpyHostToDevice, stream->handle()));
            ops::ggml::dequant_rows_f32(type, wd.data(), rows, k, dd.as<float>(),
                                         stream->handle());
            stream->synchronize();
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(host_out.data(), dd.data(),
                                                host_out.size() * 4,
                                                hipMemcpyDeviceToHost, stream->handle()));
            stream->synchronize();
            expect(all_zero(host_out), *info, "dequant_rows");

            std::vector<float> gather_out(2u * k, sentinel);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(dd.data(), gather_out.data(),
                                                gather_out.size() * 4,
                                                hipMemcpyHostToDevice, stream->handle()));
            ops::ggml::gather_dequant_rows_f32(type, wd.data(), ids.as<int>(), rows, 2, k,
                                                dd.as<float>(), stream->handle());
            stream->synchronize();
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(gather_out.data(), dd.data(),
                                                gather_out.size() * 4,
                                                hipMemcpyDeviceToHost, stream->handle()));
            stream->synchronize();
            expect(all_zero(gather_out), *info, "gather_dequant_rows");
        }

        // 3. Fused MoE gate/up dispatch for the production support predicate.
        const bool fused = ops::ggml::fused_moe_supported(type);
        const bool grouped = ops::ggml::grouped_moe_supported(type);
        if (fused) ++fused_types;
        if (grouped) ++grouped_types;
        if (ops::ggml::ggml_i8_type_supported(type)) ++i8_types;

        const int moe_rows = 4;
        const int moe_k = 256;
        const int moe_tokens = 2;
        const std::size_t moe_wbytes =
            std::size_t(moe_rows) * std::size_t(moe_k) / info->block_elems *
            info->block_bytes;
        std::vector<std::uint8_t> zero_moe_w(moe_wbytes, 0);
        std::vector<float> moe_x(std::size_t(moe_tokens) * moe_k, 0.0f);
        std::vector<float> moe_out(std::size_t(moe_tokens) * moe_rows, sentinel);
        DeviceBuffer gwd = DeviceBuffer::allocate(moe_wbytes, "cov_gw");
        DeviceBuffer uwd = DeviceBuffer::allocate(moe_wbytes, "cov_uw");
        DeviceBuffer mxd = DeviceBuffer::allocate(moe_x.size() * 4, "cov_mx");
        DeviceBuffer mod = DeviceBuffer::allocate(moe_out.size() * 4, "cov_mo");
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(gwd.data(), zero_moe_w.data(), moe_wbytes,
                                            hipMemcpyHostToDevice, stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(uwd.data(), zero_moe_w.data(), moe_wbytes,
                                            hipMemcpyHostToDevice, stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(mxd.data(), moe_x.data(), moe_x.size() * 4,
                                            hipMemcpyHostToDevice, stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(mod.data(), moe_out.data(), moe_out.size() * 4,
                                            hipMemcpyHostToDevice, stream->handle()));
        stream->synchronize();

        const bool fused_ok = ops::ggml::fused_moe_gate_up_silu_f32(
            type, gwd.data(), uwd.data(), moe_rows, moe_k, mxd.as<float>(), moe_tokens,
            moe_rows, mod.as<float>(), nullptr, stream->handle());
        stream->synchronize();
        if (fused) {
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(moe_out.data(), mod.data(),
                                                moe_out.size() * 4,
                                                hipMemcpyDeviceToHost, stream->handle()));
            stream->synchronize();
            expect(fused_ok && all_zero(moe_out), *info, "fused_moe_gate_up_silu");
        } else {
            expect(!fused_ok, *info, "fused_moe_reject");
        }

        // 4. Grouped MoE gate/up dispatch for the production support predicate.
        const int n_experts = 2;
        const int routes = 4;
        const int counts_host[2] = {2, 2};
        const int offsets_host[2] = {0, 2};
        const int row_ids_host[4] = {0, 1, 0, 1};
        const void* gate_ptrs_host[2] = {gwd.data(), gwd.data()};
        const void* up_ptrs_host[2] = {uwd.data(), uwd.data()};
        DeviceBuffer gptrs = DeviceBuffer::allocate(sizeof(gate_ptrs_host), "cov_gp");
        DeviceBuffer uptrs = DeviceBuffer::allocate(sizeof(up_ptrs_host), "cov_up");
        DeviceBuffer counts_d = DeviceBuffer::allocate(sizeof(counts_host), "cov_cnt");
        DeviceBuffer offsets_d = DeviceBuffer::allocate(sizeof(offsets_host), "cov_off");
        DeviceBuffer rowids_d = DeviceBuffer::allocate(sizeof(row_ids_host), "cov_rids");
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(gptrs.data(), gate_ptrs_host,
                                            sizeof(gate_ptrs_host), hipMemcpyHostToDevice,
                                            stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(uptrs.data(), up_ptrs_host, sizeof(up_ptrs_host),
                                            hipMemcpyHostToDevice, stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(counts_d.data(), counts_host,
                                            sizeof(counts_host), hipMemcpyHostToDevice,
                                            stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(offsets_d.data(), offsets_host,
                                            sizeof(offsets_host), hipMemcpyHostToDevice,
                                            stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(rowids_d.data(), row_ids_host,
                                            sizeof(row_ids_host), hipMemcpyHostToDevice,
                                            stream->handle()));
        std::vector<float> grouped_out(std::size_t(routes) * moe_rows, sentinel);
        DeviceBuffer god = DeviceBuffer::allocate(grouped_out.size() * 4, "cov_go");
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(god.data(), grouped_out.data(),
                                            grouped_out.size() * 4, hipMemcpyHostToDevice,
                                            stream->handle()));
        stream->synchronize();
        const bool grouped_ok = ops::ggml::grouped_moe_gate_up_silu_f32(
            type, reinterpret_cast<const void* const*>(gptrs.data()),
            reinterpret_cast<const void* const*>(uptrs.data()), counts_d.as<int>(),
            offsets_d.as<int>(), n_experts, moe_rows, moe_k, mxd.as<float>(), moe_tokens, 2,
            rowids_d.as<int>(), moe_rows, god.as<float>(), stream->handle());
        stream->synchronize();
        if (grouped) {
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(grouped_out.data(), god.data(),
                                                grouped_out.size() * 4,
                                                hipMemcpyDeviceToHost, stream->handle()));
            stream->synchronize();
            expect(grouped_ok && all_zero(grouped_out), *info, "grouped_moe_gate_up_silu");
        } else {
            expect(!grouped_ok, *info, "grouped_moe_reject");
        }

        // Predicate invariants: a fused-capable type must also be grouped-capable.
        expect(!(fused && !grouped), *info, "grouped_superset_of_fused");
    }

    // 5. Unsupported ids must reject cleanly instead of silently falling back.
    {
        const bool fused_bad = ops::ggml::fused_moe_supported(250);
        const bool grouped_bad = ops::ggml::grouped_moe_supported(250);
        const bool i8_bad = ops::ggml::ggml_i8_type_supported(250);
        if (fused_bad || grouped_bad || i8_bad) {
            std::fprintf(stderr, "FAIL: unknown type 250 accepted by a support predicate\n");
            ++g_failures;
        }
        bool threw = false;
        try {
            ops::ggml::matmul_f32(250, nullptr, 1, 32, nullptr, 1, 1, nullptr,
                                   stream->handle());
        } catch (const std::invalid_argument&) {
            threw = true;
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            std::fprintf(stderr, "FAIL: matmul_f32 accepted unknown type 250\n");
            ++g_failures;
        }
    }

    std::printf("quant dispatch coverage: %d registered types "
                "(fused_moe=%d grouped_moe=%d i8=%d), failures=%d\n",
                registered, fused_types, grouped_types, i8_types, g_failures);
    if (registered == 0) {
        std::fprintf(stderr, "FAIL: no registered GGUF types\n");
        ++g_failures;
    }
    if (g_failures == 0) std::printf("quant coverage PASS\n");
    return g_failures == 0 ? 0 : 1;
}
