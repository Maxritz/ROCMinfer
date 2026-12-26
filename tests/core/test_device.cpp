// Core smoke test: device discovery, stream, device/pinned buffers, the first
// kernel round-trip, and the trace output contract. Exits non-zero on mismatch.
#include "core/device.h"
#include "core/fill.h"
#include "core/trace.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

int main() {
    try {
        rocminfer::Device device;
        const rocminfer::DeviceFacts& f = device.facts();
        std::printf("device=%s gfx=%s cu=%d vram_MB=%.0f\n", f.name.c_str(), f.gfx.c_str(),
                    f.compute_units, double(f.vram_total) / 1e6);
        auto stream = device.create_stream();
        constexpr int kN = 256;
        auto buf = rocminfer::DeviceBuffer::allocate(kN * sizeof(float), "test_fill");
        rocminfer::fill(*stream, buf.as<float>(), kN, 2.5f);
        std::vector<float> host(kN, 0.0f);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(host.data(), buf.data(), host.size() * sizeof(float),
                                          hipMemcpyDeviceToHost, stream->handle()));
        stream->synchronize();
        for (int i = 0; i < kN; ++i) {
            if (host[static_cast<std::size_t>(i)] != 2.5f) {
                std::fprintf(stderr, "FAIL: element %d is %f\n", i,
                             double(host[static_cast<std::size_t>(i)]));
                return 1;
            }
        }
        auto pin = rocminfer::PinnedBuffer::allocate(4096);
        std::printf("fill PASS pinned=%zu bytes\n", pin.bytes());

        const char* trace_path = "rocminfer_test_device_trace.jsonl";
        std::remove(trace_path);
        {
            rocminfer::TraceOptions trace_options;
            trace_options.enabled = true;
            trace_options.path = trace_path;
            rocminfer::Trace trace(trace_options, device, stream->handle());
            trace.set_step("test", 0);
            rocminfer::fill(*stream, buf.as<float>(), kN, 1.0f, &trace);
            trace.note_transfer("H2D", 4096);
            trace.note_sync();
            trace.finish();
        }
        std::ifstream in(trace_path);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();
        const bool kernel_ok = text.find("\"kind\":\"kernel\"") != std::string::npos &&
                               text.find("\"op\":\"fill\"") != std::string::npos &&
                               text.find("\"block\":[256,1,1]") != std::string::npos &&
                               text.find("\"write_bytes\":1024") != std::string::npos;
        const bool transfer_ok = text.find("\"transfer\":\"H2D\"") != std::string::npos;
        const bool sync_ok = text.find("\"kind\":\"sync\"") != std::string::npos;
        if (!kernel_ok || !transfer_ok || !sync_ok) {
            std::fprintf(stderr, "FAIL: trace output incomplete\n%s\n", text.c_str());
            return 1;
        }
        std::printf("trace PASS (%zu bytes of JSONL)\n", text.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
