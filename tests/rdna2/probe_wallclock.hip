// Probe wall_clock64 rate, cross-block synchronization, and last-block kernel span.
#include "rdna2/core/hip_check.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

struct Slot {
    unsigned long long start;
    unsigned long long end;
    unsigned int done;
    unsigned int pad[3];
};

__global__ void wall_stamp_kernel(unsigned long long* out) {
    if (threadIdx.x == 0) out[blockIdx.x] = wall_clock64();
}

__global__ void burn_kernel(unsigned long long* out, unsigned long long* slot_raw, int iters) {
    Slot* slot = reinterpret_cast<Slot*>(slot_raw);
    if (threadIdx.x == 0 && blockIdx.x == 0) slot->start = wall_clock64();
    float x = threadIdx.x * 0.001f + blockIdx.x * 0.01f;
    for (int i = 0; i < iters; ++i) x = fmaf(x, 1.000001f, 1e-7f);
    if (threadIdx.x == 0) {
        const unsigned total = gridDim.x * gridDim.y * gridDim.z;
        const unsigned old = atomicAdd(&slot->done, 1u);
        if (old + 1 == total) {
            slot->end = wall_clock64();
            out[0] = (unsigned long long)x;
        }
    }
}

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    try {
        hipDevice_t dev = 0;
        NINFER_HIP_CHECK(hipSetDevice(0));
        hipStream_t s{};
        NINFER_HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));

        unsigned long long* stamps = nullptr;
        NINFER_HIP_CHECK(hipMalloc(&stamps, 256 * sizeof(unsigned long long)));
        unsigned long long* out = nullptr;
        NINFER_HIP_CHECK(hipMalloc(&out, 16));
        unsigned long long* slot = nullptr;
        NINFER_HIP_CHECK(hipMalloc(&slot, sizeof(Slot)));
        NINFER_HIP_CHECK(hipMemsetAsync(slot, 0, sizeof(Slot), s));

        // Same-kernel block arrival spread.
        wall_stamp_kernel<<<256, 32, 0, s>>>(stamps);
        NINFER_HIP_CHECK(hipStreamSynchronize(s));
        std::vector<unsigned long long> h(256);
        NINFER_HIP_CHECK(hipMemcpy(h.data(), stamps, 256 * 8, hipMemcpyDeviceToHost));
        unsigned long long mn = *std::min_element(h.begin(), h.end());
        unsigned long long mx = *std::max_element(h.begin(), h.end());
        std::printf("wallclock_blocks_spread_ticks=%llu (min=%llu max=%llu)\n", mx - mn, mn, mx);

        // Rate calibration against host wall clock over a long burn, and event elapsed.
        hipEvent_t e0{}, e1{};
        NINFER_HIP_CHECK(hipEventCreate(&e0));
        NINFER_HIP_CHECK(hipEventCreate(&e1));
        const int iters = 2000000;
        std::vector<double> tick_per_us, event_us, slot_us;
        for (int r = 0; r < 5; ++r) {
            NINFER_HIP_CHECK(hipMemsetAsync(slot, 0, sizeof(Slot), s));
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            NINFER_HIP_CHECK(hipEventRecord(e0, s));
            const auto h0 = std::chrono::steady_clock::now();
            burn_kernel<<<64, 256, 0, s>>>(out, slot, iters);
            NINFER_HIP_CHECK(hipEventRecord(e1, s));
            NINFER_HIP_CHECK(hipEventSynchronize(e1));
            const auto h1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            Slot hs{};
            NINFER_HIP_CHECK(hipMemcpy(&hs, slot, sizeof(Slot), hipMemcpyDeviceToHost));
            const double host_us = std::chrono::duration<double, std::micro>(h1 - h0).count();
            const double wall_ticks = double(hs.end - hs.start);
            tick_per_us.push_back(wall_ticks / host_us);
            event_us.push_back(ms * 1000.0);
            slot_us.push_back(wall_ticks);
            if (r == 0)
                std::printf("sample: host_us=%.1f event_us=%.1f slot_ticks=%.0f "
                            "ticks_per_us=%.3f\n",
                            host_us, ms * 1000.0, wall_ticks, wall_ticks / host_us);
        }
        std::printf("wallclock_ticks_per_us=%.3f event_us=%.1f slot_ticks=%.0f\n",
                    med(tick_per_us), med(event_us), med(slot_us));

        // Repeated short kernels: slot span vs event elapsed; also check reset pattern.
        unsigned long long* slots = nullptr;
        NINFER_HIP_CHECK(hipMalloc(&slots, 64 * sizeof(Slot)));
        NINFER_HIP_CHECK(hipMemsetAsync(slots, 0, 64 * sizeof(Slot), s));
        for (int i = 0; i < 32; ++i) burn_kernel<<<64, 256, 0, s>>>(out, slots + i * 8, 20000);
        NINFER_HIP_CHECK(hipStreamSynchronize(s));
        std::vector<Slot> hs(64);
        NINFER_HIP_CHECK(hipMemcpy(hs.data(), slots, 64 * sizeof(Slot), hipMemcpyDeviceToHost));
        double gap_sum = 0.0;
        for (int i = 0; i < 5; ++i) {
            std::printf("slot[%d] dur_ticks=%llu start=%llu gap_ticks=%lld\n", i,
                        hs[i].end - hs[i].start, hs[i].start,
                        i ? (long long)(hs[i].start - hs[i - 1].end) : 0LL);
            if (i) gap_sum += double(hs[i].start - hs[i - 1].end);
        }
        (void)gap_sum;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
