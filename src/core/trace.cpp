#include "core/trace.h"

#include <chrono>

namespace rocminfer {

double Trace::now_us() const {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

Trace::~Trace() {
    try {
        write();
    } catch (...) {
    }
}

void Trace::open(const std::string& path) {
    path_ = path;
    enabled_ = !path.empty();
}

void Trace::set_step(const std::string& phase, int step) {
    phase_ = phase;
    step_ = step;
}

void Trace::begin_kernel(const char* op, const char* kernel, unsigned gx, unsigned gy,
                         unsigned gz, unsigned bx, unsigned by, unsigned bz,
                         unsigned shared_bytes, std::uint64_t read_bytes,
                         std::uint64_t write_bytes) {
    if (!enabled_) return;
    current_ = TraceEvent{};
    current_.kind = "kernel";
    current_.phase = phase_;
    current_.step = step_;
    current_.op = op ? op : "";
    current_.kernel = kernel ? kernel : "";
    current_.grid[0] = gx;
    current_.grid[1] = gy;
    current_.grid[2] = gz;
    current_.block[0] = bx;
    current_.block[1] = by;
    current_.block[2] = bz;
    current_.shared_bytes = shared_bytes;
    current_.read_bytes = read_bytes;
    current_.write_bytes = write_bytes;
    current_.start_us = now_us();
    in_kernel_ = true;
}

void Trace::end_kernel() {
    if (!enabled_ || !in_kernel_) return;
    in_kernel_ = false;
    current_.end_us = now_us();
    current_.span_us = current_.end_us - current_.start_us;
    current_.gap_us = last_end_us_ < 0.0 ? 0.0 : current_.start_us - last_end_us_;
    last_end_us_ = current_.end_us;
    events_.push_back(current_);
}

void Trace::note_transfer(const char* direction, std::uint64_t bytes) {
    if (!enabled_) return;
    TraceEvent e;
    e.kind = "transfer";
    e.phase = phase_;
    e.step = step_;
    e.kernel = direction ? direction : "";
    e.read_bytes = bytes;
    e.start_us = now_us();
    e.end_us = e.start_us;
    events_.push_back(std::move(e));
}

void Trace::note_sync() {
    if (!enabled_) return;
    TraceEvent e;
    e.kind = "sync";
    e.phase = phase_;
    e.step = step_;
    e.start_us = now_us();
    e.end_us = e.start_us;
    events_.push_back(std::move(e));
}

void Trace::write() {
    if (!enabled_ || path_.empty()) return;
    std::FILE* f = std::fopen(path_.c_str(), "a");
    if (!f) return;
    for (const TraceEvent& e : events_) {
        if (e.kind == "kernel") {
            std::fprintf(f,
                         "{\"kind\":\"kernel\",\"phase\":\"%s\",\"step\":%d,\"op\":\"%s\","
                         "\"kernel\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
                         "\"shared_bytes\":%u,\"read_bytes\":%llu,\"write_bytes\":%llu,"
                         "\"span_us\":%.3f,\"gap_us\":%.3f}\n",
                         e.phase.c_str(), e.step, e.op.c_str(), e.kernel.c_str(), e.grid[0],
                         e.grid[1], e.grid[2], e.block[0], e.block[1], e.block[2],
                         e.shared_bytes, (unsigned long long)e.read_bytes,
                         (unsigned long long)e.write_bytes, e.span_us, e.gap_us);
        } else if (e.kind == "transfer") {
            std::fprintf(f,
                         "{\"kind\":\"transfer\",\"phase\":\"%s\",\"step\":%d,"
                         "\"transfer\":\"%s\",\"bytes\":%llu}\n",
                         e.phase.c_str(), e.step, e.kernel.c_str(),
                         (unsigned long long)e.read_bytes);
        } else {
            std::fprintf(f, "{\"kind\":\"sync\",\"phase\":\"%s\",\"step\":%d}\n",
                         e.phase.c_str(), e.step);
        }
    }
    std::fclose(f);
    events_.clear();
}

}  // namespace rocminfer
