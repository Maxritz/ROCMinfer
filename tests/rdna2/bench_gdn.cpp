// GDN batched-recurrence scaling bench: how gdn_recurrent_norm_batch_f32 scales from
// one to sixteen independent sequences when every recurrent state lives in VRAM.
// Isolates the kernel from the rest of the model so a multi-sequence slowdown can be
// attributed to it (or ruled out) without a profiler.
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/ops/qwen4_kernels.h"

#include <cstdio>
#include <vector>

using namespace ninfer::rdna2;

int main() {
    try {
        Device device;
        auto stream = device.create_stream();
        const hipStream_t s = stream->handle();
        // Geometry the kernel is built for: 512 threads = 4 * head_dim, each thread
        // holding 32 state elements of one head. v_heads matches the measured model
        // (48 GDN heads) so the state working set per row is the real 3 MB slice.
        const int v_heads = 48;
        const int k_heads = 4;
        const int head_dim = 128;
        const int stride = 4 * v_heads * head_dim;
        const int max_rows = 16;
        DeviceBuffer qkvz =
            DeviceBuffer::allocate(std::size_t(max_rows) * stride * sizeof(float), "gdn_qkvz");
        DeviceBuffer ba =
            DeviceBuffer::allocate(std::size_t(max_rows) * 2 * v_heads * sizeof(float), "gdn_ba");
        DeviceBuffer out = DeviceBuffer::allocate(
            std::size_t(max_rows) * v_heads * head_dim * sizeof(float), "gdn_out");
        DeviceBuffer dt_bias = DeviceBuffer::allocate(v_heads * sizeof(float), "gdn_dt");
        DeviceBuffer ssm_a = DeviceBuffer::allocate(v_heads * sizeof(float), "gdn_a");
        DeviceBuffer norm_w = DeviceBuffer::allocate(head_dim * sizeof(float), "gdn_nw");
        std::vector<float> hq(std::size_t(max_rows) * stride, 0.01f);
        std::vector<float> hba(std::size_t(max_rows) * 2 * v_heads, 0.1f);
        std::vector<float> hdt(v_heads, 0.05f);
        std::vector<float> ha(v_heads, -0.5f);
        std::vector<float> hnw(head_dim, 1.0f);
        NINFER_HIP_CHECK(
            hipMemcpyAsync(qkvz.data(), hq.data(), hq.size() * sizeof(float),
                           hipMemcpyHostToDevice, s));
        NINFER_HIP_CHECK(
            hipMemcpyAsync(ba.data(), hba.data(), hba.size() * sizeof(float),
                           hipMemcpyHostToDevice, s));
        NINFER_HIP_CHECK(
            hipMemcpyAsync(dt_bias.data(), hdt.data(), hdt.size() * sizeof(float),
                           hipMemcpyHostToDevice, s));
        NINFER_HIP_CHECK(
            hipMemcpyAsync(ssm_a.data(), ha.data(), ha.size() * sizeof(float),
                           hipMemcpyHostToDevice, s));
        NINFER_HIP_CHECK(
            hipMemcpyAsync(norm_w.data(), hnw.data(), hnw.size() * sizeof(float),
                           hipMemcpyHostToDevice, s));
        std::vector<DeviceBuffer> states;
        for (int r = 0; r < max_rows; ++r)
            states.push_back(DeviceBuffer::allocate(
                std::size_t(v_heads) * head_dim * head_dim * sizeof(float), "gdn_state"));
        for (auto& st : states) st.zero(*stream);
        out.zero(*stream);
        stream->synchronize();

        std::printf("device=%s cu=%d v_heads=%d k_heads=%d head_dim=%d\n",
                    device.facts().name.c_str(), device.facts().compute_units, v_heads,
                    k_heads, head_dim);
        hipEvent_t e0{}, e1{};
        NINFER_HIP_CHECK(hipEventCreate(&e0));
        NINFER_HIP_CHECK(hipEventCreate(&e1));
        for (int rows : {1, 2, 4, 8, 16}) {
            std::vector<float*> sp;
            sp.resize(std::size_t(rows));
            for (int r = 0; r < rows; ++r) sp[std::size_t(r)] = states[std::size_t(r)].as<float>();
            auto launch = [&] {
                ops::qwen4::gdn_recurrent_norm_batch_f32(
                    qkvz.as<float>(), sp.data(), out.as<float>(), rows, v_heads, k_heads,
                    head_dim, 0, v_heads * head_dim, 2 * v_heads * head_dim,
                    3 * v_heads * head_dim, stride, ba.as<float>(), dt_bias.as<float>(),
                    ssm_a.as<float>(), norm_w.as<float>(), 1e-5f, s, true);
            };
            for (int i = 0; i < 3; ++i) launch();
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            const int reps = 200;
            NINFER_HIP_CHECK(hipEventRecord(e0, s));
            for (int i = 0; i < reps; ++i) launch();
            NINFER_HIP_CHECK(hipEventRecord(e1, s));
            NINFER_HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / reps;
            const double bytes = 2.0 * rows * v_heads * head_dim * head_dim * sizeof(float);
            std::printf("rows=%2d us=%9.2f us_per_row=%8.2f state_GB/s=%7.1f\n", rows, us,
                        us / rows, bytes / (us * 1e3));
            std::fflush(stdout);
        }
        NINFER_HIP_CHECK(hipEventDestroy(e0));
        NINFER_HIP_CHECK(hipEventDestroy(e1));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
