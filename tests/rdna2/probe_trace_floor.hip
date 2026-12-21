// Measures instrumentation floor for HIP event-based per-op/per-kernel tracing on this host.
#include "rdna2/core/hip_check.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

__global__ void empty_kernel(int* sink) {
    if (sink && threadIdx.x == 0 && blockIdx.x == 0) *sink = 1;
}

int main() {
    try {
        int dev = 0;
        NINFER_HIP_CHECK(hipSetDevice(dev));
        hipStream_t s{};
        NINFER_HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        int* sink = nullptr;
        NINFER_HIP_CHECK(hipMalloc(&sink, 4));
        constexpr int N = 512;
        std::vector<double> base_ms;
        for (int r = 0; r < 7; ++r) {
            hipEvent_t e0{}, e1{};
            NINFER_HIP_CHECK(hipEventCreate(&e0));
            NINFER_HIP_CHECK(hipEventCreate(&e1));
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            NINFER_HIP_CHECK(hipEventRecord(e0, s));
            for (int i = 0; i < N; ++i) empty_kernel<<<1, 32, 0, s>>>(sink);
            NINFER_HIP_CHECK(hipEventRecord(e1, s));
            NINFER_HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            if (r >= 2) base_ms.push_back(ms * 1000.0 / N);
            NINFER_HIP_CHECK(hipEventDestroy(e0));
            NINFER_HIP_CHECK(hipEventDestroy(e1));
        }
        std::sort(base_ms.begin(), base_ms.end());

        // Pooled event pairs, one pair around every launch (same layout as per-op trace).
        std::vector<hipEvent_t> ev(2 * N);
        for (int i = 0; i < 2 * N; ++i) NINFER_HIP_CHECK(hipEventCreate(&ev[i]));
        std::vector<double> wall_us, sum_us, pair_us;
        for (int r = 0; r < 7; ++r) {
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            const auto h0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N; ++i) {
                NINFER_HIP_CHECK(hipEventRecord(ev[2 * i], s));
                empty_kernel<<<1, 32, 0, s>>>(sink);
                NINFER_HIP_CHECK(hipEventRecord(ev[2 * i + 1], s));
            }
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            const auto h1 = std::chrono::steady_clock::now();
            double sum = 0.0;
            std::vector<double> vals;
            for (int i = 0; i < N; ++i) {
                float ms = 0.0f;
                NINFER_HIP_CHECK(hipEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]));
                sum += ms * 1000.0;
                vals.push_back(ms * 1000.0);
            }
            if (r >= 2) {
                wall_us.push_back(std::chrono::duration<double, std::micro>(h1 - h0).count() / N);
                sum_us.push_back(sum / N);
                std::sort(vals.begin(), vals.end());
                pair_us.push_back(vals[N / 2]);
            }
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::printf("empty_launch_pair_us=%.3f\n", base_ms[base_ms.size() / 2]);
        std::printf("pooled_wall_per_op_us=%.3f pooled_pair_median_us=%.3f "
                    "pooled_elapsed_sum_per_op_us=%.3f\n",
                    med(wall_us), med(pair_us), med(sum_us));

        // Single pair measuring N back-to-back empty kernels (blocked mode).
        std::vector<double> blocked;
        for (int r = 0; r < 7; ++r) {
            hipEvent_t e0{}, e1{};
            NINFER_HIP_CHECK(hipEventCreate(&e0));
            NINFER_HIP_CHECK(hipEventCreate(&e1));
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            NINFER_HIP_CHECK(hipEventRecord(e0, s));
            for (int i = 0; i < N; ++i) empty_kernel<<<1, 32, 0, s>>>(sink);
            NINFER_HIP_CHECK(hipEventRecord(e1, s));
            NINFER_HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            if (r >= 2) blocked.push_back(ms * 1000.0 / N);
            NINFER_HIP_CHECK(hipEventDestroy(e0));
            NINFER_HIP_CHECK(hipEventDestroy(e1));
        }
        std::printf("blocked_N_launches_per_kernel_us=%.3f\n", med(blocked));

        // Per-op events created and destroyed each time (old trace pattern).
        std::vector<double> old_wall;
        for (int r = 0; r < 5; ++r) {
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            const auto h0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N; ++i) {
                hipEvent_t a{}, b{};
                NINFER_HIP_CHECK(hipEventCreate(&a));
                NINFER_HIP_CHECK(hipEventCreate(&b));
                NINFER_HIP_CHECK(hipEventRecord(a, s));
                empty_kernel<<<1, 32, 0, s>>>(sink);
                NINFER_HIP_CHECK(hipEventRecord(b, s));
                NINFER_HIP_CHECK(hipEventDestroy(a));
                NINFER_HIP_CHECK(hipEventDestroy(b));
            }
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            const auto h1 = std::chrono::steady_clock::now();
            if (r >= 1) old_wall.push_back(std::chrono::duration<double, std::micro>(h1 - h0).count() / N);
        }
        std::printf("create_destroy_each_op_wall_us=%.3f\n", med(old_wall));

        // Stream-capture graph containing event-record nodes around each launch, then replay.
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        const char* cap_err = nullptr;
        hipError_t cap_status = hipStreamBeginCapture(s, hipStreamCaptureModeGlobal);
        if (cap_status == hipSuccess) {
            for (int i = 0; i < N; ++i) {
                hipError_t r0 = hipEventRecord(ev[2 * i], s);
                if (r0 != hipSuccess) { cap_err = hipGetErrorString(r0); break; }
                empty_kernel<<<1, 32, 0, s>>>(sink);
                hipError_t r1 = hipEventRecord(ev[2 * i + 1], s);
                if (r1 != hipSuccess) { cap_err = hipGetErrorString(r1); break; }
            }
            hipError_t ce = hipStreamEndCapture(s, &graph);
            if (ce != hipSuccess) { cap_err = hipGetErrorString(ce); graph = nullptr; }
            else {
                hipError_t ie = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                if (ie != hipSuccess) { cap_err = hipGetErrorString(ie); exec = nullptr; }
            }
        } else {
            cap_err = hipGetErrorString(cap_status);
        }
        if (exec) {
            std::vector<double> gw, gsum, gmed;
            for (int r = 0; r < 7; ++r) {
                NINFER_HIP_CHECK(hipStreamSynchronize(s));
                const auto h0 = std::chrono::steady_clock::now();
                NINFER_HIP_CHECK(hipGraphLaunch(exec, s));
                NINFER_HIP_CHECK(hipStreamSynchronize(s));
                const auto h1 = std::chrono::steady_clock::now();
                double sum = 0.0;
                std::vector<double> vals;
                for (int i = 0; i < N; ++i) {
                    float ms = 0.0f;
                    NINFER_HIP_CHECK(hipEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]));
                    sum += ms * 1000.0;
                    vals.push_back(ms * 1000.0);
                }
                if (r >= 2) {
                    gw.push_back(std::chrono::duration<double, std::micro>(h1 - h0).count() / N);
                    gsum.push_back(sum / N);
                    std::sort(vals.begin(), vals.end());
                    gmed.push_back(vals[N / 2]);
                }
            }
            std::printf("graph_event_nodes wall_us=%.3f median_pair_us=%.3f sum_us=%.3f\n",
                        med(gw), med(gmed), med(gsum));
            NINFER_HIP_CHECK(hipGraphExecDestroy(exec));
            NINFER_HIP_CHECK(hipGraphDestroy(graph));
        } else {
            std::printf("graph_event_nodes unsupported: %s\n", cap_err ? cap_err : "unknown");
            if (graph) hipGraphDestroy(graph);
            // End any dangling capture.
            hipGraph_t dummy = nullptr;
            (void)hipStreamEndCapture(s, &dummy);
            if (dummy) hipGraphDestroy(dummy);
        }
        for (auto e : ev) NINFER_HIP_CHECK(hipEventDestroy(e));
        NINFER_HIP_CHECK(hipFree(sink));
        NINFER_HIP_CHECK(hipStreamDestroy(s));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
