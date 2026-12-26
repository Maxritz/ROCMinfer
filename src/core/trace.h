#pragma once
#include "types.h"
#include "core/device.h"
#include "core/trace_slot.h"
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rocminfer {

struct KernelRecord {
    const char* kernel = nullptr;
    unsigned grid[3] = {0, 0, 0};
    unsigned block[3] = {0, 0, 0};
    unsigned shared_bytes = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t write_bytes = 0;
    std::uint64_t slot = 0;
    std::size_t block_offset = 0;
    unsigned block_count = 0;
    unsigned long long start_tick = 0;
    unsigned long long end_tick = 0;
    double host_submit_ms = 0.0;
    double start_us = 0.0;
    double end_us = 0.0;
    double duration_us = 0.0;
    double gap_us = 0.0;
    bool valid = false;
    bool resolved = false;
};

struct OpRecord {
    const char* op = nullptr;
    const char* route = nullptr;
    const char* phase = "run";
    int step = 0;
    int tokens = 0;
    int n = 0;
    int k = 0;
    std::uint64_t launches = 0;
    std::uint64_t weight_bytes = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t write_bytes = 0;
    double flops = 0.0;
    double host_ms = 0.0;
    double device_ms = 0.0;
    double span_ms = 0.0;
    double idle_ms = 0.0;
    std::uint32_t kernel_first = 0;
    std::uint32_t kernel_count = 0;
};

struct TransferRecord {
    const char* phase = "run";
    int step = 0;
    const char* kind = "H2D";
    std::uint64_t bytes = 0;
    double host_us = 0.0;
};

struct SyncRecord {
    const char* phase = "run";
    int step = 0;
    double host_us = 0.0;
};

// Always-compiled instrumentation (CLI --trace). Device time comes from wall_clock64
// timestamps written inside each instrumented kernel into unique per-launch slots (10 ns
// ticks; 100 MHz global steady clock verified on this gfx1031). No HIP event-record call is
// made per op, so the WDDM event-record floor (~20 us host per record) cannot distort the
// timeline. Op device time is the sum of its kernel durations; idle is the span between the
// op's first kernel start and last kernel end minus device time. Kernel rows carry grid,
// block, dynamic LDS, bytes, start/end/duration/gap and host submit time.
class Trace {
public:
    Trace(const TraceOptions& options, const Device& device, hipStream_t stream = nullptr);
    ~Trace();
    Trace(const Trace&) = delete;
    Trace& operator=(const Trace&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return options_.enabled; }
    [[nodiscard]] const TraceOptions& options() const noexcept { return options_; }

    void metadata(const std::string& key, const std::string& value);
    void set_step(const char* phase, int step);
    void note_sync();
    void note_transfer(const char* kind, std::uint64_t bytes);
    void note_allocations();

    class OpScope {
    public:
        OpScope() = default;
        OpScope(Trace* trace, hipStream_t stream, const char* op, const char* route, int tokens,
                int n, int k, std::uint64_t launches, std::uint64_t weight_bytes,
                std::uint64_t read_bytes, std::uint64_t write_bytes, double flops);
        ~OpScope();
        OpScope(const OpScope&) = delete;
        OpScope& operator=(const OpScope&) = delete;
        OpScope(OpScope&& other) noexcept;
        OpScope& operator=(OpScope&& other) noexcept;

    private:
        void finish();
        Trace* trace_ = nullptr;
        Trace* prev_trace_ = nullptr;
        OpRecord* prev_op_ = nullptr;
        hipStream_t stream_ = nullptr;
        std::unique_ptr<OpRecord> record_;
        std::chrono::steady_clock::time_point host_start_{};
        bool active_ = false;
    };

    [[nodiscard]] OpScope op(hipStream_t stream, const char* op, const char* route, int tokens,
                             int n, int k, std::uint64_t launches, std::uint64_t weight_bytes,
                             std::uint64_t read_bytes, std::uint64_t write_bytes, double flops);

    // Keeps API compatibility; rows are resolved and written at finish() from the device slots.
    void flush();
    // Copies device timestamp slots, writes rows + traps + floor + summary, closes the file.
    void finish();

    [[nodiscard]] std::uint64_t launch_total() const noexcept { return launch_total_; }
    [[nodiscard]] std::uint64_t op_total() const noexcept { return op_total_; }
    [[nodiscard]] std::uint64_t host_syncs() const noexcept { return host_syncs_; }
    [[nodiscard]] const std::vector<OpRecord>& ops() const noexcept { return ops_; }

private:
    friend detail::TraceLaunchHandle detail::trace_begin_kernel(
        const char*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
        std::uint64_t, std::uint64_t);
    friend void detail::trace_end_kernel();

    void ensure_header();
    void resolve_pending();
    void write_trap_row(const char* name, const std::string& fields_json);
    static std::string json_escape(const std::string& value);

    TraceOptions options_;
    std::ofstream out_;
    bool header_written_ = false;
    bool finished_ = false;
    DeviceBuffer slots_dev_;
    DeviceBuffer block_ends_dev_;
    unsigned char* slots_base_ = nullptr;
    unsigned char* block_ends_base_ = nullptr;
    std::size_t slot_capacity_ = 0;
    std::size_t next_slot_ = 0;
    std::size_t block_capacity_ = 0;
    std::size_t next_block_end_ = 0;
    std::size_t resolved_kernel_count_ = 0;
    hipStream_t last_stream_ = nullptr;
    std::chrono::steady_clock::time_point trace_start_{};
    std::vector<std::pair<std::string, std::string>> metadata_;
    std::vector<OpRecord> ops_;
    std::vector<KernelRecord> kernels_;
    std::vector<TransferRecord> transfers_;
    std::vector<SyncRecord> syncs_;
    const char* current_phase_ = "run";
    int current_step_ = 0;
    bool overflow_ = false;
    std::uint64_t launch_total_ = 0;
    std::uint64_t op_total_ = 0;
    std::uint64_t host_syncs_ = 0;
    std::uint64_t h2d_bytes_ = 0, d2h_bytes_ = 0, d2d_bytes_ = 0;
    std::uint64_t h2d_ops_ = 0, d2h_ops_ = 0, d2d_ops_ = 0;
    // Allocation snapshot from note_allocations().
    bool have_alloc_snapshot_ = false;
    std::uint64_t alloc_start_calls_ = 0;
    std::uint64_t alloc_start_bytes_ = 0;
    std::uint64_t alloc_start_live_ = 0;
    std::uint64_t alloc_end_calls_ = 0;
    std::uint64_t alloc_end_bytes_ = 0;
    std::uint64_t alloc_end_live_ = 0;
};

} // namespace rocminfer
