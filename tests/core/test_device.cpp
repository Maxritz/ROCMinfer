// Core smoke test: device discovery, stream, device/pinned buffers and the first
// kernel round-trip. Exits non-zero on any mismatch.
#include "core/device.h"
#include "core/fill.h"

#include <cstdio>
#include <vector>

int main() {
    try {
        rocminfer::Device device;
        const rocminfer::DeviceFacts& f = device.facts();
        std::printf("device=%s gfx=%s cu=%d vram_MB=%.0f\n", f.name.c_str(), f.gfx.c_str(),
                    f.compute_units, double(f.vram_bytes) / 1e6);
        auto stream = device.create_stream();
        constexpr int kN = 256;
        auto buf = rocminfer::DeviceBuffer::allocate(kN * sizeof(float), "test_fill");
        rocminfer::fill(stream, buf.as<float>(), kN, 2.5f);
        std::vector<float> host(kN, 0.0f);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(host.data(), buf.data(), host.size() * sizeof(float),
                                          hipMemcpyDeviceToHost, stream.handle()));
        stream.synchronize();
        for (int i = 0; i < kN; ++i) {
            if (host[static_cast<std::size_t>(i)] != 2.5f) {
                std::fprintf(stderr, "FAIL: element %d is %f\n", i,
                             double(host[static_cast<std::size_t>(i)]));
                return 1;
            }
        }
        auto pin = rocminfer::PinnedBuffer::allocate(4096);
        std::printf("fill PASS pinned=%zu bytes\n", pin.bytes());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
