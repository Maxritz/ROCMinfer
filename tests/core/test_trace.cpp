// Trace schema and accounting regression test.
//
// Verifies that:
//  - declared op byte counts are preserved (kernel byte estimates no longer overwrite them);
//  - kernel byte estimates are reported separately;
//  - kernel grid/block/LDS fields are written;
//  - timed transfers carry a HIP-event measured duration and host spans are emitted;
//  - sync rows carry a measured wait duration;
//  - transfer and sync rows are counted in the summary.
#include "core/device.h"
#include "core/trace.h"
#include "core/trace_slot.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace rocminfer;

int main() {
    const std::string path =
        (std::filesystem::temp_directory_path() / "rocminfer_test_trace_schema.jsonl").string();
    std::remove(path.c_str());

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer h2d_dst = DeviceBuffer::allocate(4096, "trace_h2d");
    std::vector<std::uint8_t> h2d_src(4096, 0);
    TraceOptions topts;
    topts.enabled = true;
    topts.path = path;
    topts.format = TraceFormat::Jsonl;
    Trace trace(topts, device, stream->handle());
    trace.metadata("test", "trace-schema");
    trace.set_step("prefill", 7);
    {
        auto scope = trace.op(stream->handle(), "test.op", "rdna2", 4, 8, 16, 1, 100, 200, 300,
                               42.0);
        detail::trace_begin_kernel("test_kernel", 2, 3, 4, 64, 1, 1, 1024, 50, 60);
        detail::trace_end_kernel();
        const std::size_t tt = trace.begin_transfer("H2D", 4096, stream->handle());
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(h2d_dst.data(), h2d_src.data(), 4096,
                                            hipMemcpyHostToDevice, stream->handle()));
        trace.end_transfer(tt, stream->handle());
        trace.note_sync(25.0);
        trace.note_span("test.span", 12.5, 64);
    }
    {
        // Deferred-accounting op: launched with placeholders, metrics patched after the
        // route readback (the device-routed MoE path uses this).
        auto scope = trace.op(stream->handle(), "test.deferred", "rdna2", 2, 4, 8, 1, 0, 0, 0,
                               0.0);
        detail::trace_begin_kernel("test_kernel_deferred", 1, 1, 1, 32, 1, 1, 0, 10, 20);
        detail::trace_end_kernel();
    }
    const bool updated = trace.update_op_metrics(1, 111, 222, 333, 4.5);
    const bool updated_bad = trace.update_op_metrics(99, 1, 1, 1, 1.0);
    trace.finish();

    std::ifstream in(path);
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();
    std::remove(path.c_str());

    int failures = 0;
    auto require = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: trace missing or wrong %s\n", what);
            ++failures;
        }
    };
    require(text.find("\"kind\":\"op\"") != std::string::npos, "op row");
    require(text.find("\"op\":\"test.op\"") != std::string::npos, "op name");
    require(text.find("\"read_bytes\":200") != std::string::npos,
            "declared op read_bytes preserved");
    require(text.find("\"write_bytes\":300") != std::string::npos,
            "declared op write_bytes preserved");
    require(text.find("\"kernel_read_bytes\":50") != std::string::npos,
            "kernel read byte estimate");
    require(text.find("\"kernel_write_bytes\":60") != std::string::npos,
            "kernel write byte estimate");
    require(text.find("\"kernel\":\"test_kernel\"") != std::string::npos, "kernel name");
    require(text.find("\"grid\":[2,3,4]") != std::string::npos, "kernel grid");
    require(text.find("\"block\":[64,1,1]") != std::string::npos, "kernel block");
    require(text.find("\"shared_bytes\":1024") != std::string::npos, "kernel LDS bytes");
    require(text.find("\"kind\":\"transfer\"") != std::string::npos, "transfer row");
    require(text.find("\"transfer\":\"H2D\"") != std::string::npos, "transfer direction");
    require(text.find("\"bytes\":4096") != std::string::npos, "transfer bytes");
    require(text.find("\"duration_us\":-1") == std::string::npos,
            "timed transfer duration measured");
    require(text.find("\"kind\":\"sync\"") != std::string::npos, "sync row");
    require(text.find("\"wait_us\":25") != std::string::npos, "sync wait duration");
    require(text.find("\"kind\":\"span\"") != std::string::npos, "span row");
    require(text.find("\"name\":\"test.span\"") != std::string::npos, "span name");
    require(text.find("\"host_us\":12.5") != std::string::npos, "span duration");
    require(text.find("\"bytes\":64") != std::string::npos, "span bytes");
    require(text.find("\"h2d_bytes\":4096") != std::string::npos, "summary h2d bytes");
    require(text.find("\"host_syncs\":1") != std::string::npos, "summary sync count");
    require(text.find("\"timed_transfers\":1") != std::string::npos,
            "summary timed transfer count");
    require(text.find("\"host_spans\":1") != std::string::npos, "summary host span count");
    require(text.find("\"measured_sync_us\":25") != std::string::npos,
            "summary measured sync us");
    require(updated, "deferred op metrics update accepted");
    require(!updated_bad, "deferred op metrics update rejects out-of-range index");
    require(text.find("\"step\":7") != std::string::npos, "step id");
    require(text.find("\"op\":\"test.deferred\"") != std::string::npos, "deferred op row");
    require(text.find("\"launches\":1,\"weight_bytes\":111,\"read_bytes\":222,\"write_bytes\":333")
                != std::string::npos,
            "deferred op metrics patched");
    require(text.find("\"flops\":4.5") != std::string::npos, "deferred op flops patched");

    if (failures == 0) std::printf("trace schema PASS\n");
    return failures == 0 ? 0 : 1;
}
