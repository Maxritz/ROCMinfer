#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Host-side execution tracing: one record per kernel launch, transfer or sync,
// written as JSONL. Kernels report their launch geometry and byte traffic;
// spans and gaps come from host timestamps, which separate host time from idle
// time without a profiler. Disabled tracing costs one null check.
namespace rocminfer {

struct TraceEvent {
    std::string kind;    // "kernel" | "transfer" | "sync"
    std::string phase;   // "prefill" | "decode" | "draft" | "verify" | ...
    int step = 0;
    std::string op;      // logical op name
    std::string kernel;  // launched kernel name
    unsigned grid[3] = {0, 0, 0};
    unsigned block[3] = {0, 0, 0};
    unsigned shared_bytes = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t write_bytes = 0;
    double start_us = 0.0;
    double end_us = 0.0;
    double span_us = 0.0;
    double gap_us = 0.0;
};

class Trace {
public:
    Trace() = default;
    ~Trace();
    Trace(const Trace&) = delete;
    Trace& operator=(const Trace&) = delete;

    // Opens the JSONL output file. Without a path the trace stays disabled.
    void open(const std::string& path);
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    void set_step(const std::string& phase, int step);

    // Kernel span: call begin before the launch and end after it.
    void begin_kernel(const char* op, const char* kernel, unsigned gx, unsigned gy,
                      unsigned gz, unsigned bx, unsigned by, unsigned bz,
                      unsigned shared_bytes, std::uint64_t read_bytes,
                      std::uint64_t write_bytes);
    void end_kernel();

    void note_transfer(const char* direction, std::uint64_t bytes);
    void note_sync();

    // Writes every recorded event and clears the buffer.
    void write();
    [[nodiscard]] std::size_t event_count() const noexcept { return events_.size(); }

private:
    double now_us() const;
    bool enabled_ = false;
    std::string path_;
    std::vector<TraceEvent> events_;
    TraceEvent current_;
    bool in_kernel_ = false;
    double last_end_us_ = -1.0;
    std::string phase_ = "run";
    int step_ = 0;
};

}  // namespace rocminfer
