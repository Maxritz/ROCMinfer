// GPU batch-invariance regression for the Neutrino packed trellis operators.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"
#include "ops/trellis_reduce.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace rocminfer;

namespace {

bool run_case(int cols, int n_b, bool shared_input) {
    constexpr int tokens = 3;
    constexpr int n_used = 8;
    constexpr int rows = 32;
    constexpr int experts = 3;
    constexpr int rate = 4;
    const int tiles = cols / 576;
    const int n_words = (144 * rate + 31) / 32;
    const std::size_t words_per_expert =
        static_cast<std::size_t>(rows / 32) * tiles * 32 * n_words;
    std::mt19937 rng(static_cast<unsigned>(cols + n_b * 19 + shared_input));
    std::uniform_int_distribution<std::uint32_t> u32;
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);

    std::vector<std::uint32_t> weight_data(words_per_expert * experts);
    std::vector<std::uint32_t> codebook(1024);
    std::vector<std::int32_t> index(static_cast<std::size_t>(2 * experts));
    std::vector<float> scale(static_cast<std::size_t>(experts) * rows);
    for (auto& x : weight_data) x = u32(rng);
    for (auto& x : codebook) x = u32(rng);
    for (int e = 0; e < experts; ++e) {
        index[static_cast<std::size_t>(2 * e)] = static_cast<std::int32_t>(e * words_per_expert);
        index[static_cast<std::size_t>(2 * e + 1)] = rate;
        for (int r = 0; r < rows; ++r)
            scale[static_cast<std::size_t>(e * rows + r)] = 0.4f + 0.6f * (r + 1) / rows;
    }
    std::vector<float> sign(static_cast<std::size_t>(cols));
    std::vector<float> q(81, 0.0f);
    for (int i = 0; i < cols; ++i) sign[static_cast<std::size_t>(i)] = (i & 1) ? -1.0f : 1.0f;
    for (int i = 0; i < 9; ++i) q[static_cast<std::size_t>(i * 9 + i)] = 1.0f;

    const std::size_t input_elems = static_cast<std::size_t>(tokens) * n_b * cols;
    std::vector<float> input(input_elems);
    for (auto& x : input) x = uf(rng);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * n_used);
    std::vector<float> route_w(static_cast<std::size_t>(tokens) * n_used);
    for (int t = 0; t < tokens; ++t) {
        for (int u = 0; u < n_used; ++u) {
            ids[static_cast<std::size_t>(t * n_used + u)] = (t + u) % experts;
            route_w[static_cast<std::size_t>(t * n_used + u)] = 1.0f / n_used;
        }
    }

    Device dev;
    auto stream = dev.create_stream();
    DeviceBuffer wd = DeviceBuffer::allocate(weight_data.size() * sizeof(std::uint32_t), "tb_data");
    DeviceBuffer cbd = DeviceBuffer::allocate(codebook.size() * sizeof(std::uint32_t), "tb_codebook");
    DeviceBuffer idxd = DeviceBuffer::allocate(index.size() * sizeof(std::int32_t), "tb_index");
    DeviceBuffer sd = DeviceBuffer::allocate(scale.size() * sizeof(float), "tb_scale");
    DeviceBuffer sign_d = DeviceBuffer::allocate(sign.size() * sizeof(float), "tb_sign");
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * sizeof(float), "tb_q");
    DeviceBuffer xd = DeviceBuffer::allocate(input.size() * sizeof(float), "tb_x");
    DeviceBuffer idd = DeviceBuffer::allocate(ids.size() * sizeof(std::int32_t), "tb_ids");
    DeviceBuffer rwd = DeviceBuffer::allocate(route_w.size() * sizeof(float), "tb_route_w");
    const std::size_t y_stride = static_cast<std::size_t>(tiles + cols / 4);
    DeviceBuffer yd = DeviceBuffer::allocate(static_cast<std::size_t>(tokens) * n_b * y_stride * sizeof(std::uint32_t), "tb_y");
    DeviceBuffer outd = DeviceBuffer::allocate(static_cast<std::size_t>(tokens) * n_used * rows * sizeof(float), "tb_out");
    DeviceBuffer x1d = DeviceBuffer::allocate(static_cast<std::size_t>(n_b) * cols * sizeof(float), "tb_x1");
    DeviceBuffer y1d = DeviceBuffer::allocate(static_cast<std::size_t>(n_b) * y_stride * sizeof(std::uint32_t), "tb_y1");
    DeviceBuffer out1d = DeviceBuffer::allocate(static_cast<std::size_t>(n_used) * rows * sizeof(float), "tb_out1");
    DeviceBuffer scatterd = DeviceBuffer::allocate(static_cast<std::size_t>(tokens) * rows * sizeof(float), "tb_scatter");
    DeviceBuffer scatter1d = DeviceBuffer::allocate(static_cast<std::size_t>(rows) * sizeof(float), "tb_scatter1");
    DeviceBuffer reduced = DeviceBuffer::allocate(static_cast<std::size_t>(tokens) * rows * sizeof(float), "tb_reduced");

    auto copy_to_device = [&](DeviceBuffer& dst, const void* src, std::size_t bytes) {
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst.data(), src, bytes, hipMemcpyHostToDevice,
                                           stream->handle()));
    };
    copy_to_device(wd, weight_data.data(), weight_data.size() * sizeof(std::uint32_t));
    copy_to_device(cbd, codebook.data(), codebook.size() * sizeof(std::uint32_t));
    copy_to_device(idxd, index.data(), index.size() * sizeof(std::int32_t));
    copy_to_device(sd, scale.data(), scale.size() * sizeof(float));
    copy_to_device(sign_d, sign.data(), sign.size() * sizeof(float));
    copy_to_device(qd, q.data(), q.size() * sizeof(float));
    copy_to_device(xd, input.data(), input.size() * sizeof(float));
    copy_to_device(idd, ids.data(), ids.size() * sizeof(std::int32_t));
    copy_to_device(rwd, route_w.data(), route_w.size() * sizeof(float));
    stream->synchronize();

    ops::ggml::trellis_rotate_quant_f32(xd.as<float>(), sign_d.as<float>(), qd.as<float>(),
                                         yd.as<std::uint32_t>(), cols, 9, n_b, tokens,
                                         stream->handle());
    ops::ggml::trellis_mul_mat_id_tb(wd.as<std::uint32_t>(), yd.as<std::uint32_t>(),
                                      idd.as<std::int32_t>(), idxd.as<std::int32_t>(),
                                      sd.as<float>(), cbd.as<std::uint32_t>(), nullptr,
                                      outd.as<float>(), rows, tiles, n_used, n_b, tokens,
                                      experts, false, stream->handle(), shared_input);
    stream->synchronize();
    std::vector<float> batched(static_cast<std::size_t>(tokens) * n_used * rows);
    ROCMINFER_HIP_CHECK(hipMemcpy(batched.data(), outd.data(), batched.size() * sizeof(float),
                                  hipMemcpyDeviceToHost));
    ops::ggml::trellis_reduce_routes_f32(outd.as<float>(), rwd.as<float>(), tokens,
                                          n_used, rows, reduced.as<float>(), stream->handle());
    stream->synchronize();
    std::vector<float> reduced_batch(static_cast<std::size_t>(tokens) * rows);
    ROCMINFER_HIP_CHECK(hipMemcpy(reduced_batch.data(), reduced.data(),
                                  reduced_batch.size() * sizeof(float), hipMemcpyDeviceToHost));

    float max_diff = 0.0f;
    float scatter_max_diff = 0.0f;
    float reduce_max_diff = 0.0f;
    for (int t = 0; t < tokens; ++t) {
        const float* host_x = input.data() + static_cast<std::size_t>(t) * n_b * cols;
        copy_to_device(x1d, host_x, static_cast<std::size_t>(n_b) * cols * sizeof(float));
        const std::size_t y_token_off = static_cast<std::size_t>(t) * n_b * y_stride;
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(
            y1d.data(), static_cast<const std::uint32_t*>(yd.data()) + y_token_off,
            static_cast<std::size_t>(n_b) * y_stride * sizeof(std::uint32_t),
            hipMemcpyDeviceToDevice, stream->handle()));
        const auto* one_ids = ids.data() + static_cast<std::size_t>(t) * n_used;
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(idd.data(), one_ids,
                                           static_cast<std::size_t>(n_used) * sizeof(std::int32_t),
                                           hipMemcpyHostToDevice, stream->handle()));
        stream->synchronize();
        ops::ggml::trellis_mul_mat_id_tb(wd.as<std::uint32_t>(), y1d.as<std::uint32_t>(),
                                          idd.as<std::int32_t>(), idxd.as<std::int32_t>(),
                                          sd.as<float>(), cbd.as<std::uint32_t>(), nullptr,
                                          out1d.as<float>(), rows, tiles, n_used, n_b, 1,
                                          experts, false, stream->handle(), shared_input);
        stream->synchronize();
        std::vector<float> single(static_cast<std::size_t>(n_used) * rows);
        ROCMINFER_HIP_CHECK(hipMemcpy(single.data(), out1d.data(), single.size() * sizeof(float),
                                      hipMemcpyDeviceToHost));
        for (std::size_t i = 0; i < single.size(); ++i) {
            const float batched_value = batched[static_cast<std::size_t>(t) * single.size() + i];
            max_diff = std::max(max_diff, std::abs(single[i] - batched_value));
        }
        for (int r = 0; r < rows; ++r) {
            float ref = 0.0f;
            for (int u = 0; u < n_used; ++u)
                ref += route_w[static_cast<std::size_t>(t * n_used + u)] *
                       single[static_cast<std::size_t>(u * rows + r)];
            reduce_max_diff = std::max(
                reduce_max_diff,
                std::abs(ref - reduced_batch[static_cast<std::size_t>(t * rows + r)]));
        }

        // Exercise the production down-projection path: eight routed contributions
        // atomically scatter into one output row for each token.
        copy_to_device(idd, ids.data(), ids.size() * sizeof(std::int32_t));
        copy_to_device(rwd, route_w.data(), route_w.size() * sizeof(float));
        ROCMINFER_HIP_CHECK(hipMemsetAsync(scatterd.data(), 0,
                                           static_cast<std::size_t>(tokens) * rows * sizeof(float),
                                           stream->handle()));
        ops::ggml::trellis_mul_mat_id_tb(
            wd.as<std::uint32_t>(), yd.as<std::uint32_t>(),
            static_cast<const std::int32_t*>(idd.data()), idxd.as<std::int32_t>(),
            sd.as<float>(), cbd.as<std::uint32_t>(), nullptr, outd.as<float>(), rows,
            tiles, n_used, n_b, tokens, experts, false, stream->handle(), shared_input,
            rwd.as<float>(), scatterd.as<float>(), rows);
        stream->synchronize();
        std::vector<float> scatter_batch(static_cast<std::size_t>(tokens) * rows);
        ROCMINFER_HIP_CHECK(hipMemcpy(scatter_batch.data(), scatterd.data(),
                                      scatter_batch.size() * sizeof(float),
                                      hipMemcpyDeviceToHost));

        ROCMINFER_HIP_CHECK(hipMemsetAsync(scatter1d.data(), 0,
                                           static_cast<std::size_t>(rows) * sizeof(float),
                                           stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(
            idd.data(), ids.data() + static_cast<std::size_t>(t) * n_used,
            static_cast<std::size_t>(n_used) * sizeof(std::int32_t),
            hipMemcpyHostToDevice, stream->handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(
            rwd.data(), route_w.data() + static_cast<std::size_t>(t) * n_used,
            static_cast<std::size_t>(n_used) * sizeof(float), hipMemcpyHostToDevice,
            stream->handle()));
        stream->synchronize();
        ops::ggml::trellis_mul_mat_id_tb(
            wd.as<std::uint32_t>(), y1d.as<std::uint32_t>(),
            idd.as<std::int32_t>(), idxd.as<std::int32_t>(), sd.as<float>(),
            cbd.as<std::uint32_t>(), nullptr, out1d.as<float>(), rows, tiles, n_used,
            n_b, 1, experts, false, stream->handle(), shared_input,
            rwd.as<float>(), scatter1d.as<float>(), rows);
        stream->synchronize();
        std::vector<float> scatter_single(static_cast<std::size_t>(rows));
        ROCMINFER_HIP_CHECK(hipMemcpy(scatter_single.data(), scatter1d.data(),
                                      scatter_single.size() * sizeof(float),
                                      hipMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            const float diff = std::abs(scatter_single[static_cast<std::size_t>(r)] -
                scatter_batch[static_cast<std::size_t>(t * rows + r)]);
            scatter_max_diff = std::max(scatter_max_diff, diff);
        }
    }
    const bool ok = max_diff <= 1e-5f && reduce_max_diff <= 1e-5f;
    std::printf("trellis batch invariance cols=%d n_b=%d shared=%d direct=%.8g ordered_reduce=%.8g atomic_delta=%.8g %s\n",
                cols, n_b, int(shared_input), max_diff, reduce_max_diff,
                scatter_max_diff,
                ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    try {
        const bool gate_up = run_case(2304, 1, true);
        const bool down = run_case(1152, 8, false);
        return gate_up && down ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "trellis batch invariance failed: %s\n", e.what());
        return 1;
    }
}
