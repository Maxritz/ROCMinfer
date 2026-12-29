#include "core/trace.h"
#include "core/device.h"
#include "core/hip_check.h"
#include "core/trace_slot.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace rocminfer {

namespace {
constexpr double kTicksPerUs = 100.0; // wall_clock64 = 100 MHz global steady clock on gfx1031
constexpr std::size_t kTraceSlotCapacity = 131072;       // 16 B/slot = 2 MiB, recycled per flush
constexpr std::size_t kTraceBlockEndCapacity = 16777216; // 64 MiB (u32), recycled per flush
constexpr int kFloorOps = 256;

thread_local Trace* g_active_trace = nullptr;
thread_local OpRecord* g_active_op = nullptr;
thread_local Trace* g_kernel_trace = nullptr;
thread_local std::size_t g_last_kernel_index = std::numeric_limits<std::size_t>::max();
thread_local std::chrono::steady_clock::time_point g_kernel_host_start{};

double median_of(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}
} // namespace

namespace detail {

TraceLaunchHandle trace_begin_kernel(const char* kernel_name, unsigned grid_x, unsigned grid_y,
                                     unsigned grid_z, unsigned block_x, unsigned block_y,
                                     unsigned block_z, unsigned shared_bytes, std::uint64_t read_bytes,
                                     std::uint64_t write_bytes) {
    TraceLaunchHandle handle{};
    if (!g_active_trace || !g_active_op || !g_active_trace->options_.enabled) return handle;
    Trace* tr = g_active_trace;
    KernelRecord rec;
    rec.kernel = kernel_name;
    rec.grid[0] = grid_x;
    rec.grid[1] = grid_y;
    rec.grid[2] = grid_z;
    rec.block[0] = block_x;
    rec.block[1] = block_y;
    rec.block[2] = block_z;
    rec.shared_bytes = shared_bytes;
    rec.read_bytes = read_bytes;
    rec.write_bytes = write_bytes;
    const unsigned long long blocks = static_cast<unsigned long long>(grid_x) * grid_y * grid_z;
    bool slot_ok = false;
    bool blocks_ok = false;
    if (tr->next_slot_ < tr->slot_capacity_) {
        rec.slot = tr->next_slot_++;
        slot_ok = true;
    }
    if (blocks > 0 && tr->next_block_end_ + blocks <= tr->block_capacity_) {
        rec.block_offset = tr->next_block_end_;
        rec.block_count = static_cast<unsigned>(blocks);
        tr->next_block_end_ += blocks;
        blocks_ok = true;
    }
    rec.valid = slot_ok && blocks_ok;
    if (!rec.valid) tr->overflow_ = true;
    if (g_active_op->kernel_count == 0)
        g_active_op->kernel_first = static_cast<std::uint32_t>(tr->kernels_.size());
    ++g_active_op->kernel_count;
    tr->kernels_.push_back(rec);
    g_last_kernel_index = tr->kernels_.size() - 1;
    g_kernel_trace = tr;
    g_kernel_host_start = std::chrono::steady_clock::now();
    if (rec.valid) {
        handle.slot =
            reinterpret_cast<TraceSlot*>(tr->slots_base_ + rec.slot * sizeof(TraceSlot));
        handle.block_end = reinterpret_cast<unsigned int*>(
            tr->block_ends_base_ + rec.block_offset * sizeof(unsigned int));
    }
    return handle;
}

void trace_end_kernel() {
    if (!g_kernel_trace || g_last_kernel_index == std::numeric_limits<std::size_t>::max()) return;
    if (g_last_kernel_index < g_kernel_trace->kernels_.size()) {
        g_kernel_trace->kernels_[g_last_kernel_index].host_submit_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                      g_kernel_host_start)
                .count();
    }
    g_last_kernel_index = std::numeric_limits<std::size_t>::max();
    g_kernel_trace = nullptr;
}

} // namespace detail

Trace::Trace(const TraceOptions& options, const Device& device, hipStream_t stream)
    : options_(options), last_stream_(stream), trace_start_(std::chrono::steady_clock::now()) {
    (void)device;
    if (!options_.enabled) return;
    if (options_.path.empty())
        throw std::invalid_argument("trace path is required when trace is enabled");
    out_.open(options_.path, std::ios::out | std::ios::trunc);
    if (!out_) throw std::runtime_error("cannot open trace output: " + options_.path);
    slot_capacity_ = kTraceSlotCapacity;
    block_capacity_ = kTraceBlockEndCapacity;
    slots_dev_ = DeviceBuffer::allocate(slot_capacity_ * sizeof(TraceSlot), "trace_slots");
    block_ends_dev_ = DeviceBuffer::allocate(
        block_capacity_ * sizeof(unsigned int), "trace_block_ends");
    slots_base_ = static_cast<unsigned char*>(slots_dev_.data());
    block_ends_base_ = static_cast<unsigned char*>(block_ends_dev_.data());
    if (!slots_base_ || !block_ends_base_)
        throw std::runtime_error("trace: failed to allocate timestamp buffers");
    if (cpu_backend_enabled() || vulkan_backend_enabled()) {
        // CPU/Vulkan backends: buffers are host memory and HIP is bypassed,
        // so zero them directly (identical all-zero initial state).
        std::memset(slots_base_, 0, slot_capacity_ * sizeof(TraceSlot));
        std::memset(block_ends_base_, 0, block_capacity_ * sizeof(unsigned int));
    } else if (last_stream_) {
        ROCMINFER_HIP_CHECK(hipMemsetAsync(slots_base_, 0, slot_capacity_ * sizeof(TraceSlot),
                                        last_stream_));
        ROCMINFER_HIP_CHECK(hipMemsetAsync(block_ends_base_, 0,
                                        block_capacity_ * sizeof(unsigned int), last_stream_));
    } else {
        ROCMINFER_HIP_CHECK(hipMemset(slots_base_, 0, slot_capacity_ * sizeof(TraceSlot)));
        ROCMINFER_HIP_CHECK(hipMemset(block_ends_base_, 0,
                                   block_capacity_ * sizeof(unsigned int)));
    }
}

Trace::~Trace() {
    try {
        finish();
    } catch (...) {
    }
}

void Trace::metadata(const std::string& key, const std::string& value) {
    metadata_.emplace_back(key, value);
}

void Trace::set_step(const char* phase, int step) {
    current_phase_ = phase ? phase : "run";
    current_step_ = step;
}

void Trace::note_allocations() {
    const DeviceAllocationStats s = device_allocation_stats();
    have_alloc_snapshot_ = true;
    alloc_start_calls_ = s.calls;
    alloc_start_bytes_ = s.bytes_allocated;
    alloc_start_live_ = s.live_bytes;
}

void Trace::note_sync(double wait_us) {
    ++host_syncs_;
    if (!options_.enabled) return;
    SyncRecord r;
    r.phase = current_phase_;
    r.step = current_step_;
    r.host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                          trace_start_)
                    .count();
    r.wait_us = wait_us;
    syncs_.push_back(r);
}

void Trace::note_transfer(const char* kind, std::uint64_t bytes, double duration_us) {
    const std::string k = kind ? kind : "";
    if (k == "H2D") {
        ++h2d_ops_;
        h2d_bytes_ += bytes;
    } else if (k == "D2H") {
        ++d2h_ops_;
        d2h_bytes_ += bytes;
    } else if (k == "D2D") {
        ++d2d_ops_;
        d2d_bytes_ += bytes;
    }
    if (!options_.enabled) return;
    TransferRecord r;
    r.phase = current_phase_;
    r.step = current_step_;
    r.kind = k == "H2D" ? "H2D" : (k == "D2H" ? "D2H" : (k == "D2D" ? "D2D" : "OTHER"));
    r.bytes = bytes;
    r.host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                          trace_start_)
                    .count();
    r.duration_us = duration_us;
    transfers_.push_back(r);
}

void Trace::note_span(const char* name, double host_us, std::uint64_t bytes) {
    if (!options_.enabled) return;
    SpanRecord r;
    r.phase = current_phase_;
    r.step = current_step_;
    r.name = name ? name : "";
    r.host_us = host_us;
    r.bytes = bytes;
    spans_.push_back(r);
}

std::size_t Trace::begin_transfer(const char* kind, std::uint64_t bytes, hipStream_t stream) {
    if (!options_.enabled) return kInvalidTransfer;
    note_transfer(kind, bytes, -1.0);
    TimedTransfer tt;
    tt.record = transfers_.size() - 1;
    if (cpu_backend_enabled() || vulkan_backend_enabled()) {
        // CPU/Vulkan backends: no device events (HIP bypassed / dispatch is
        // synchronous). The transfer is still timed — with the host clock, so
        // the trace contract (measured duration, no -1 placeholder) holds.
        tt.host_start = std::chrono::steady_clock::now();
        timed_transfers_.push_back(tt);
        return timed_transfers_.size() - 1;
    }
    ROCMINFER_HIP_CHECK(hipEventCreate(&tt.start));
    ROCMINFER_HIP_CHECK(hipEventCreate(&tt.stop));
    ROCMINFER_HIP_CHECK(hipEventRecord(tt.start, stream));
    timed_transfers_.push_back(tt);
    return timed_transfers_.size() - 1;
}

void Trace::end_transfer(std::size_t token, hipStream_t stream) {
    if (!options_.enabled || token >= timed_transfers_.size()) return;
    TimedTransfer& tt = timed_transfers_[token];
    if (cpu_backend_enabled() || vulkan_backend_enabled()) {
        if (tt.record < transfers_.size()) {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - tt.host_start).count();
            transfers_[tt.record].duration_us = static_cast<double>(us);
        }
        // Keep the entry pending with null events: resolve_transfer_timings()
        // skips entries without device events (already host-timed above).
        return;
    }
    if (tt.stop) ROCMINFER_HIP_CHECK(hipEventRecord(tt.stop, stream));
}

Trace::SpanScope::SpanScope(Trace* trace, const char* name, std::uint64_t bytes)
    : trace_(trace), name_(name ? name : ""), bytes_(bytes) {
    if (trace_ && trace_->enabled()) {
        start_ = std::chrono::steady_clock::now();
        active_ = true;
    }
}

Trace::SpanScope::~SpanScope() { finish(); }

Trace::SpanScope::SpanScope(SpanScope&& other) noexcept
    : trace_(other.trace_), name_(other.name_), bytes_(other.bytes_), start_(other.start_),
      active_(other.active_) {
    other.active_ = false;
    other.trace_ = nullptr;
}

Trace::SpanScope& Trace::SpanScope::operator=(SpanScope&& other) noexcept {
    if (this != &other) {
        finish();
        trace_ = other.trace_;
        name_ = other.name_;
        bytes_ = other.bytes_;
        start_ = other.start_;
        active_ = other.active_;
        other.active_ = false;
        other.trace_ = nullptr;
    }
    return *this;
}

void Trace::SpanScope::finish() {
    if (!active_ || !trace_) return;
    active_ = false;
    const double us = std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - start_)
                           .count();
    trace_->note_span(name_, us, bytes_);
    trace_ = nullptr;
}

Trace::SpanScope Trace::span(const char* name, std::uint64_t bytes) {
    return SpanScope(this, name, bytes);
}

Trace::OpScope::OpScope(Trace* trace, hipStream_t stream, const char* op, const char* route,
                        int tokens, int n, int k, std::uint64_t launches,
                        std::uint64_t weight_bytes, std::uint64_t read_bytes,
                        std::uint64_t write_bytes, double flops)
    : trace_(trace), stream_(stream), host_start_(std::chrono::steady_clock::now()),
      active_(trace != nullptr && trace->enabled()) {
    if (!active_) return;
    record_ = std::make_unique<OpRecord>();
    record_->op = op ? op : "";
    record_->route = route ? route : "";
    record_->phase = trace->current_phase_;
    record_->step = trace->current_step_;
    record_->tokens = tokens;
    record_->n = n;
    record_->k = k;
    record_->launches = launches;
    record_->weight_bytes = weight_bytes;
    record_->read_bytes = read_bytes;
    record_->write_bytes = write_bytes;
    record_->flops = flops;
    trace->last_stream_ = stream;
    prev_trace_ = g_active_trace;
    prev_op_ = g_active_op;
    g_active_trace = trace;
    g_active_op = record_.get();
}

Trace::OpScope::~OpScope() { finish(); }

Trace::OpScope::OpScope(OpScope&& other) noexcept
    : trace_(other.trace_), prev_trace_(other.prev_trace_), prev_op_(other.prev_op_),
      stream_(other.stream_), record_(std::move(other.record_)), host_start_(other.host_start_),
      active_(other.active_) {
    other.active_ = false;
    other.trace_ = nullptr;
    other.prev_trace_ = nullptr;
    other.prev_op_ = nullptr;
}

Trace::OpScope& Trace::OpScope::operator=(OpScope&& other) noexcept {
    if (this != &other) {
        finish();
        trace_ = other.trace_;
        prev_trace_ = other.prev_trace_;
        prev_op_ = other.prev_op_;
        stream_ = other.stream_;
        record_ = std::move(other.record_);
        host_start_ = other.host_start_;
        active_ = other.active_;
        other.active_ = false;
        other.trace_ = nullptr;
        other.prev_trace_ = nullptr;
        other.prev_op_ = nullptr;
    }
    return *this;
}

void Trace::OpScope::finish() {
    if (!active_ || !trace_) return;
    active_ = false;
    record_->host_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - host_start_)
                           .count();
    g_active_trace = prev_trace_;
    g_active_op = prev_op_;
    trace_->ops_.push_back(*record_);
    record_.reset();
    trace_ = nullptr;
}

void Trace::OpScope::set_metrics(std::uint64_t launches, std::uint64_t weight_bytes,
                                  std::uint64_t read_bytes, std::uint64_t write_bytes,
                                  double flops) {
    if (!record_) return;
    record_->launches = launches;
    record_->weight_bytes = weight_bytes;
    record_->read_bytes = read_bytes;
    record_->write_bytes = write_bytes;
    record_->flops = flops;
}

bool Trace::update_op_metrics(std::size_t op_index, std::uint64_t weight_bytes,
                               std::uint64_t read_bytes, std::uint64_t write_bytes,
                               double flops) {
    if (op_index >= ops_.size()) return false;
    OpRecord& r = ops_[op_index];
    r.weight_bytes = weight_bytes;
    r.read_bytes = read_bytes;
    r.write_bytes = write_bytes;
    r.flops = flops;
    return true;
}

Trace::OpScope Trace::op(hipStream_t stream, const char* op, const char* route, int tokens,
                         int n, int k, std::uint64_t launches, std::uint64_t weight_bytes,
                         std::uint64_t read_bytes, std::uint64_t write_bytes, double flops) {
    return OpScope(this, stream, op, route, tokens, n, k, launches, weight_bytes, read_bytes,
                   write_bytes, flops);
}

void Trace::resolve_pending() {
    if (!options_.enabled) return;
    if (resolved_kernel_count_ >= kernels_.size() && next_slot_ == 0 && next_block_end_ == 0)
        return;
    if (last_stream_) (void)hipStreamSynchronize(last_stream_);
    std::vector<TraceSlot> slots(next_slot_);
    if (next_slot_ > 0 && slots_base_) {
        const std::size_t bytes = next_slot_ * sizeof(TraceSlot);
        if (last_stream_) {
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(slots.data(), slots_base_, bytes,
                                            hipMemcpyDeviceToHost, last_stream_));
            ROCMINFER_HIP_CHECK(hipStreamSynchronize(last_stream_));
        } else {
            ROCMINFER_HIP_CHECK(hipMemcpy(slots.data(), slots_base_, bytes, hipMemcpyDeviceToHost));
        }
    }
    std::vector<unsigned int> bends(next_block_end_);
    if (next_block_end_ > 0 && block_ends_base_) {
        const std::size_t bytes = next_block_end_ * sizeof(unsigned int);
        if (last_stream_) {
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(bends.data(), block_ends_base_, bytes,
                                            hipMemcpyDeviceToHost, last_stream_));
            ROCMINFER_HIP_CHECK(hipStreamSynchronize(last_stream_));
        } else {
            ROCMINFER_HIP_CHECK(
                hipMemcpy(bends.data(), block_ends_base_, bytes, hipMemcpyDeviceToHost));
        }
    }
    for (std::size_t i = resolved_kernel_count_; i < kernels_.size(); ++i) {
        KernelRecord& k = kernels_[i];
        if (!k.valid || k.slot >= slots.size()) continue;
        const unsigned long long start = slots[k.slot].start;
        if (start == 0) continue;
        const unsigned int start_low = static_cast<unsigned int>(start);
        unsigned int max_delta = 0;
        bool any_block = false;
        if (k.block_offset <= bends.size() && k.block_count <= bends.size() - k.block_offset) {
            for (unsigned b = 0; b < k.block_count; ++b) {
                const unsigned int e = bends[k.block_offset + b];
                if (e == 0) continue; // inactive early-return block left its zero entry
                // The GPU scheduler does not guarantee block 0 runs first, so a block may
                // finish before block 0 wrote slot->start. Its 32-bit end tick is then
                // "before" start_low and unsigned subtraction would wrap to ~42.9 s;
                // treat that block as outside the measured interval instead.
                if (e < start_low) continue;
                const unsigned int delta = e - start_low; // wrap-safe 32-bit ticks (<42.9 s)
                if (!any_block || delta > max_delta) {
                    max_delta = delta;
                    any_block = true;
                }
            }
        }
        if (!any_block) continue;
        k.start_tick = start;
        k.end_tick = start + static_cast<unsigned long long>(max_delta);
        k.resolved = true;
    }
    resolved_kernel_count_ = kernels_.size();
    const std::size_t used_block_ends = next_block_end_;
    next_slot_ = 0;
    next_block_end_ = 0;
    // Zero only the used slice so reuse starts from the same all-zero inactive-block state.
    if (cpu_backend_enabled() || vulkan_backend_enabled()) {
        if (block_ends_base_ && used_block_ends > 0)
            std::memset(block_ends_base_, 0, used_block_ends * sizeof(unsigned int));
    } else if (last_stream_ && block_ends_base_ && used_block_ends > 0) {
        (void)hipMemsetAsync(block_ends_base_, 0, used_block_ends * sizeof(unsigned int),
                             last_stream_);
    }
}

void Trace::flush() { resolve_pending(); }

std::string Trace::json_escape(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (const unsigned char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out += buf;
            } else out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

void Trace::ensure_header() {
    if (!options_.enabled || header_written_) return;
    header_written_ = true;
    out_ << std::setprecision(9);
    if (options_.format == TraceFormat::Csv) {
        out_ << "kind,phase,step,op,route,tokens,n,k,launches,weight_bytes,read_bytes,write_bytes,"
                "flops,host_ms,device_ms,span_ms,idle_ms,kernel,grid,block,shared_bytes,start_us,"
                "end_us,duration_us,gap_us,host_submit_ms,key,value\n";
        for (const auto& [key, value] : metadata_) {
            out_ << "metadata,,,,,,,,,,,,,,,,,,,,,,,,\"" << json_escape(key) << "\",\""
                 << json_escape(value) << "\"\n";
        }
    } else {
        for (const auto& [key, value] : metadata_) {
            out_ << "{\"kind\":\"metadata\",\"key\":\"" << json_escape(key) << "\",\"value\":\""
                 << json_escape(value) << "\"}\n";
        }
    }
}

void Trace::write_trap_row(const char* name, const std::string& fields_json) {
    if (options_.format == TraceFormat::Csv) {
        out_ << "trap,,,,,,,,,,,,,,,,,,,,,,,,,,\"" << json_escape(name ? name : "") << "\",\""
             << json_escape(fields_json) << "\"\n";
    } else {
        out_ << "{\"kind\":\"trap\",\"trap\":\"" << json_escape(name ? name : "") << "\","
             << fields_json << "}\n";
    }
}

void Trace::resolve_transfer_timings() {
    for (auto& tt : timed_transfers_) {
        if (tt.start && tt.stop) {
            (void)hipEventSynchronize(tt.stop);
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, tt.start, tt.stop) == hipSuccess &&
                tt.record < transfers_.size())
                transfers_[tt.record].duration_us = double(ms) * 1000.0;
        }
        if (tt.start) (void)hipEventDestroy(tt.start);
        if (tt.stop) (void)hipEventDestroy(tt.stop);
    }
    timed_transfers_.clear();
}

void Trace::finish() {
    if (!options_.enabled || finished_) return;
    finished_ = true;
    resolve_pending();
    resolve_transfer_timings();

    // Resolve absolute ticks -> trace-relative timeline and gaps.
    unsigned long long t0 = std::numeric_limits<unsigned long long>::max();
    for (const auto& k : kernels_) {
        if (k.resolved) t0 = std::min(t0, k.start_tick);
    }
    if (t0 == std::numeric_limits<unsigned long long>::max()) t0 = 0;
    bool have_prev = false;
    unsigned long long prev_end = 0;
    double total_kernel_us = 0.0;
    double total_gap_us = 0.0;
    double max_gap_us = 0.0;
    double total_host_submit_ms = 0.0;
    int invalid_kernels = 0;
    unsigned long long timeline_first = 0, timeline_last = 0;
    for (auto& k : kernels_) {
        if (!k.resolved) {
            ++invalid_kernels;
            continue;
        }
        const unsigned long long start = k.start_tick;
        const unsigned long long end = k.end_tick;
        k.start_us = double(start - t0) / kTicksPerUs;
        k.end_us = double(end - t0) / kTicksPerUs;
        k.duration_us = double(end - start) / kTicksPerUs;
        k.gap_us = have_prev ? double(static_cast<long long>(start) -
                                      static_cast<long long>(prev_end)) /
                                   kTicksPerUs
                             : 0.0;
        if (have_prev && k.gap_us > 0.0) {
            total_gap_us += k.gap_us;
            max_gap_us = std::max(max_gap_us, k.gap_us);
        }
        total_kernel_us += k.duration_us;
        total_host_submit_ms += k.host_submit_ms;
        if (!have_prev || start < timeline_first) timeline_first = start;
        if (!have_prev || end > timeline_last) timeline_last = end;
        prev_end = end;
        have_prev = true;
    }
    const double timeline_us =
        have_prev ? double(timeline_last - timeline_first) / kTicksPerUs : 0.0;

    // Op aggregates.
    std::uint64_t total_weight = 0, total_read = 0, total_write = 0;
    double total_flops = 0.0;
    for (auto& op : ops_) {
        const std::uint32_t first = op.kernel_first;
        const std::uint32_t count = op.kernel_count;
        double sum_us = 0.0;
        bool any = false;
        unsigned long long first_start = 0, last_end = 0;
        if (first <= kernels_.size() && count <= kernels_.size() - first) {
            for (std::uint32_t i = 0; i < count; ++i) {
                const auto& k = kernels_[first + i];
                if (!k.resolved) continue;
                sum_us += k.duration_us;
                if (!any) {
                    first_start = k.start_tick;
                    last_end = k.end_tick;
                    any = true;
                } else {
                    first_start = std::min(first_start, k.start_tick);
                    last_end = std::max(last_end, k.end_tick);
                }
            }
        }
        op.launches = count;
        op.device_ms = sum_us / 1000.0;
        if (any) {
            op.span_ms = double(last_end - first_start) / kTicksPerUs / 1000.0;
            op.idle_ms = std::max(0.0, op.span_ms - op.device_ms);
        }
        std::uint64_t kernel_read = 0, kernel_write = 0;
        bool have_kernel_bytes = false;
        if (first <= kernels_.size() && count <= kernels_.size() - first) {
            for (std::uint32_t i = 0; i < count; ++i) {
                kernel_read += kernels_[first + i].read_bytes;
                kernel_write += kernels_[first + i].write_bytes;
                have_kernel_bytes = true;
            }
        }
        op.kernel_read_bytes = kernel_read;
        op.kernel_write_bytes = kernel_write;
        // Preserve the byte counts the op site declared. Kernel byte estimates only fill
        // in when the op did not report any; overwriting declared counts with kernel sums
        // silently changed the units/meaning reported for an op.
        if (have_kernel_bytes && op.read_bytes == 0 && op.write_bytes == 0) {
            op.read_bytes = kernel_read;
            op.write_bytes = kernel_write;
        }
        total_weight += op.weight_bytes;
        total_read += op.read_bytes;
        total_write += op.write_bytes;
        total_flops += op.flops;
    }
    op_total_ = ops_.size();
    launch_total_ = kernels_.size();

    // Instrumentation floor: 256 empty traced kernels through the same slot path + noop baseline.
    double floor_host_launch_us = 0.0, floor_host_noop_us = 0.0, floor_device_slot_us = 0.0;
    double floor_gap_us = 0.0;
    int floor_valid = 0;
    bool have_floor = false;
    if (last_stream_ && slots_base_ && block_ends_base_ && slot_capacity_ >= kFloorOps &&
        block_capacity_ >= kFloorOps) {
        std::vector<TraceSlot> floor_slots(kFloorOps);
        std::vector<unsigned int> floor_bends(kFloorOps, 0);
        (void)hipStreamSynchronize(last_stream_);
        std::vector<double> host_us;
        host_us.reserve(kFloorOps);
        for (int i = 0; i < kFloorOps; ++i) {
            TraceSlot* sp = reinterpret_cast<TraceSlot*>(slots_base_ + i * sizeof(TraceSlot));
            unsigned int* bp = reinterpret_cast<unsigned int*>(block_ends_base_) + i;
            const auto hs = std::chrono::steady_clock::now();
            detail::trace_floor_kernel_launch(sp, bp, last_stream_);
            const auto he = std::chrono::steady_clock::now();
            host_us.push_back(std::chrono::duration<double, std::micro>(he - hs).count());
        }
        (void)hipStreamSynchronize(last_stream_);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(floor_slots.data(), slots_base_,
                                        kFloorOps * sizeof(TraceSlot), hipMemcpyDeviceToHost,
                                        last_stream_));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(floor_bends.data(), block_ends_base_,
                                        kFloorOps * sizeof(unsigned int),
                                        hipMemcpyDeviceToHost, last_stream_));
        ROCMINFER_HIP_CHECK(hipStreamSynchronize(last_stream_));
        std::vector<double> dur_us, gap_us, noop_host_us;
        unsigned long long prev_start = 0, prev = 0;
        for (int i = 0; i < kFloorOps; ++i) {
            const auto& s = floor_slots[i];
            const unsigned int e_low = floor_bends[i];
            if (s.start == 0 || e_low == 0) continue;
            const unsigned long long e =
                s.start + static_cast<unsigned long long>(e_low - static_cast<unsigned int>(s.start));
            if (e < s.start) continue;
            dur_us.push_back(double(e - s.start) / kTicksPerUs);
            if (prev_start) {
                gap_us.push_back(double(static_cast<long long>(s.start) -
                                        static_cast<long long>(prev)) /
                                 kTicksPerUs);
            }
            prev = e;
            prev_start = s.start;
        }
        for (int i = 0; i < kFloorOps; ++i) {
            const auto hs = std::chrono::steady_clock::now();
            detail::trace_floor_noop_launch(last_stream_);
            const auto he = std::chrono::steady_clock::now();
            noop_host_us.push_back(std::chrono::duration<double, std::micro>(he - hs).count());
        }
        (void)hipStreamSynchronize(last_stream_);
        floor_host_launch_us = median_of(host_us);
        floor_host_noop_us = median_of(noop_host_us);
        floor_device_slot_us = median_of(dur_us);
        floor_gap_us = median_of(gap_us);
        floor_valid = static_cast<int>(dur_us.size());
        have_floor = !dur_us.empty();
    }

    const DeviceAllocationStats aend = device_allocation_stats();
    alloc_end_calls_ = aend.calls;
    alloc_end_bytes_ = aend.bytes_allocated;
    alloc_end_live_ = aend.live_bytes;
    if (!have_alloc_snapshot_) {
        alloc_start_calls_ = alloc_end_calls_;
        alloc_start_bytes_ = alloc_end_bytes_;
        alloc_start_live_ = alloc_end_live_;
    }
    const std::uint64_t alloc_calls_delta = alloc_end_calls_ - alloc_start_calls_;
    const std::uint64_t alloc_bytes_delta = alloc_end_bytes_ - alloc_start_bytes_;

    metadata_.emplace_back(
        "trace_timestamp_method",
        "wall_clock64 device timestamps in unique per-launch slots (start=block0 thread0, "
        "end=max over per-block thread0 32-bit low-tick entries, no atomics); 100 MHz (10 ns/tick)");
    metadata_.emplace_back("trace_slot_capacity", std::to_string(slot_capacity_));
    metadata_.emplace_back("trace_slot_used_peak_recycled", std::to_string(slot_capacity_));
    metadata_.emplace_back("trace_block_end_capacity_recycled", std::to_string(block_capacity_));
    metadata_.emplace_back("trace_overflow", overflow_ ? "1" : "0");
    metadata_.emplace_back("trace_kernel_count", std::to_string(kernels_.size()));
    metadata_.emplace_back("trace_device_span_ms", std::to_string(timeline_us / 1000.0));
    metadata_.emplace_back("trace_wall_clock_ticks_per_us", std::to_string(kTicksPerUs));
    metadata_.emplace_back("trace_resolution_mode", "per-chunk recycled slots, resolved at flush");

    ensure_header();
    out_ << std::setprecision(9);

    for (std::size_t i = 0; i < ops_.size(); ++i) {
        const auto& r = ops_[i];
        if (options_.format == TraceFormat::Csv) {
            out_ << "op," << r.phase << ',' << r.step << ",\"" << json_escape(r.op) << "\",\""
                 << json_escape(r.route) << "\"," << r.tokens << ',' << r.n << ',' << r.k << ','
                 << r.launches << ',' << r.weight_bytes << ',' << r.read_bytes << ','
                 << r.write_bytes << ',' << r.flops << ',' << r.host_ms << ',' << r.device_ms
                 << ',' << r.span_ms << ',' << r.idle_ms << ",,,,,,,,,\n";
        } else {
            out_ << "{\"kind\":\"op\",\"index\":" << i << ",\"phase\":\"" << json_escape(r.phase)
                 << "\",\"step\":" << r.step << ",\"op\":\"" << json_escape(r.op)
                 << "\",\"route\":\"" << json_escape(r.route) << "\",\"tokens\":" << r.tokens
                 << ",\"n\":" << r.n << ",\"k\":" << r.k << ",\"launches\":" << r.launches
                 << ",\"weight_bytes\":" << r.weight_bytes << ",\"read_bytes\":" << r.read_bytes
                 << ",\"write_bytes\":" << r.write_bytes << ",\"flops\":" << r.flops
                 << ",\"host_ms\":" << r.host_ms << ",\"device_ms\":" << r.device_ms
                 << ",\"span_ms\":" << r.span_ms << ",\"idle_ms\":" << r.idle_ms
                 << ",\"kernel_read_bytes\":" << r.kernel_read_bytes
                 << ",\"kernel_write_bytes\":" << r.kernel_write_bytes << "}\n";
        }
        const std::size_t first = r.kernel_first;
        const std::size_t count = r.kernel_count;
        if (first <= kernels_.size() && count <= kernels_.size() - first) {
            for (std::size_t k = 0; k < count; ++k) {
                const auto& kr = kernels_[first + k];
                if (options_.format == TraceFormat::Csv) {
                    out_ << "kernel," << r.phase << ',' << r.step << ",\"" << json_escape(r.op)
                         << "\",\"" << json_escape(r.route) << "\",,,,,,,,,,,,,\""
                         << json_escape(kr.kernel ? kr.kernel : "") << "\",\"" << kr.grid[0] << 'x'
                         << kr.grid[1] << 'x' << kr.grid[2] << "\",\"" << kr.block[0] << 'x'
                         << kr.block[1] << 'x' << kr.block[2] << "\"," << kr.shared_bytes << ','
                         << kr.read_bytes << ',' << kr.write_bytes << ',' << kr.start_us << ','
                         << kr.end_us << ',' << kr.duration_us << ',' << kr.gap_us << ','
                         << kr.host_submit_ms << ",,\n";
                } else {
                    out_ << "{\"kind\":\"kernel\",\"op_index\":" << i << ",\"phase\":\""
                         << json_escape(r.phase) << "\",\"step\":" << r.step << ",\"op\":\""
                         << json_escape(r.op) << "\",\"route\":\"" << json_escape(r.route)
                         << "\",\"kernel_index\":" << k << ",\"kernel\":\""
                         << json_escape(kr.kernel ? kr.kernel : "") << "\",\"grid\":["
                         << kr.grid[0] << ',' << kr.grid[1] << ',' << kr.grid[2]
                         << "],\"block\":[" << kr.block[0] << ',' << kr.block[1] << ','
                         << kr.block[2] << "],\"shared_bytes\":" << kr.shared_bytes
                         << ",\"read_bytes\":" << kr.read_bytes << ",\"write_bytes\":"
                         << kr.write_bytes << ",\"slot\":" << kr.slot
                         << ",\"valid\":" << (kr.resolved ? "true" : "false")
                         << ",\"start_us\":" << kr.start_us << ",\"end_us\":" << kr.end_us
                         << ",\"duration_us\":" << kr.duration_us << ",\"gap_us\":" << kr.gap_us
                         << ",\"host_submit_ms\":" << kr.host_submit_ms << "}\n";
                }
            }
        }
    }
    for (const auto& t : transfers_) {
        if (options_.format == TraceFormat::Csv) {
            out_ << "transfer," << t.phase << ',' << t.step
                 << ",,,,,,,,,,,,,,,,,,,,,,,,,\"" << t.kind << "\"," << t.bytes << "\n";
        } else {
            out_ << "{\"kind\":\"transfer\",\"phase\":\"" << json_escape(t.phase)
                 << "\",\"step\":" << t.step << ",\"transfer\":\"" << t.kind
                 << "\",\"bytes\":" << t.bytes << ",\"host_us\":" << t.host_us
                 << ",\"duration_us\":" << t.duration_us << "}\n";
        }
    }
    for (const auto& s : syncs_) {
        if (options_.format == TraceFormat::Csv) {
            out_ << "sync," << s.phase << ',' << s.step
                 << ",,,,,,,,,,,,,,,,,,,,,,,,,,\"" << s.host_us << "\"\n";
        } else {
            out_ << "{\"kind\":\"sync\",\"phase\":\"" << json_escape(s.phase)
                 << "\",\"step\":" << s.step << ",\"host_us\":" << s.host_us
                 << ",\"wait_us\":" << s.wait_us << "}\n";
        }
    }
    if (options_.format == TraceFormat::Jsonl) {
        for (const auto& s : spans_) {
            out_ << "{\"kind\":\"span\",\"phase\":\"" << json_escape(s.phase)
                 << "\",\"step\":" << s.step << ",\"name\":\"" << json_escape(s.name)
                 << "\",\"host_us\":" << s.host_us << ",\"bytes\":" << s.bytes << "}\n";
        }
    }

    const double achieved_gbps =
        timeline_us > 0.0 ? double(total_read + total_write) / (timeline_us * 1000.0) : 0.0;
    const double achieved_tflops =
        timeline_us > 0.0 ? total_flops / (timeline_us * 1e6) : 0.0;
    std::uint64_t timed_transfer_ops = 0;
    double timed_transfer_us = 0.0;
    for (const auto& t : transfers_) {
        if (t.duration_us >= 0.0) {
            ++timed_transfer_ops;
            timed_transfer_us += t.duration_us;
        }
    }
    double measured_sync_us = 0.0;
    std::uint64_t measured_syncs = 0;
    for (const auto& s : syncs_) {
        if (s.wait_us >= 0.0) {
            ++measured_syncs;
            measured_sync_us += s.wait_us;
        }
    }

    if (options_.format == TraceFormat::Jsonl) {
        {
            std::ostringstream f;
            f << "\"kernels\":" << kernels_.size() << ",\"ops\":" << ops_.size()
              << ",\"invalid_kernel_timestamps\":" << invalid_kernels
              << ",\"overflow\":" << (overflow_ ? "true" : "false")
              << ",\"host_submit_sum_ms\":" << total_host_submit_ms
              << ",\"max_gap_us\":" << max_gap_us << ",\"sum_positive_gap_us\":" << total_gap_us;
            write_trap_row("dispatch", f.str());
        }
        {
            std::ostringstream f;
            f << "\"weight_bytes\":" << total_weight << ",\"read_bytes\":" << total_read
              << ",\"write_bytes\":" << total_write << ",\"useful_flops\":" << total_flops
              << ",\"device_span_ms\":" << timeline_us / 1000.0
              << ",\"kernel_sum_ms\":" << total_kernel_us / 1000.0
              << ",\"achieved_gbps\":" << achieved_gbps
              << ",\"achieved_tflops\":" << achieved_tflops;
            write_trap_row("memory", f.str());
        }
        {
            std::ostringstream f;
            f << "\"host_syncs\":" << host_syncs_ << ",\"device_span_ms\":"
              << timeline_us / 1000.0 << ",\"kernel_sum_ms\":" << total_kernel_us / 1000.0
              << ",\"sum_positive_kernel_gap_us\":" << total_gap_us
              << ",\"max_kernel_gap_us\":" << max_gap_us;
            write_trap_row("synchronization", f.str());
        }
        {
            std::ostringstream f;
            f << "\"alloc_calls_during_trace\":" << alloc_calls_delta
              << ",\"alloc_bytes_during_trace\":" << alloc_bytes_delta
              << ",\"live_bytes_start\":" << alloc_start_live_
              << ",\"live_bytes_end\":" << alloc_end_live_
              << ",\"total_alloc_calls\":" << alloc_end_calls_
              << ",\"total_alloc_bytes\":" << alloc_end_bytes_;
            write_trap_row("allocation", f.str());
        }
        {
            std::ostringstream f;
            f << "\"h2d_ops\":" << h2d_ops_ << ",\"h2d_bytes\":" << h2d_bytes_
              << ",\"d2h_ops\":" << d2h_ops_ << ",\"d2h_bytes\":" << d2h_bytes_
              << ",\"d2d_ops\":" << d2d_ops_ << ",\"d2d_bytes\":" << d2d_bytes_
              << ",\"timed_transfers\":" << timed_transfer_ops
              << ",\"timed_transfer_us\":" << timed_transfer_us
              << ",\"untimed_transfers\":"
              << (h2d_ops_ + d2h_ops_ + d2d_ops_ - timed_transfer_ops)
              << ",\"transfer_device_time\":\"duration_us is HIP-event measured for timed transfers; "
                 "untimed transfers only have byte counts and their latency appears in adjacent "
                 "kernel gaps\"";
            write_trap_row("transfer", f.str());
        }
        {
            std::ostringstream f;
            f << "\"streams\":1,\"execution\":\"single-stream eager serial chain\""
              << ",\"timeline_us\":" << timeline_us << ",\"device_us\":" << total_kernel_us
              << ",\"idle_gap_us\":" << total_gap_us << ",\"max_gap_us\":" << max_gap_us;
            write_trap_row("dependency", f.str());
        }
        {
            std::ostringstream f;
            f << "\"host_spans\":" << spans_.size() << ",\"measured_syncs\":" << measured_syncs
              << ",\"measured_sync_us\":" << measured_sync_us;
            write_trap_row("host_spans", f.str());
        }
        write_trap_row("accuracy",
                       "\"status\":\"numeric correctness is checked by test_ops/test_e2e and saved "
                       "under profiles/rdna2/baselines; trace records routing and flags only\"");
        write_trap_row("regression",
                       "\"baseline_dir\":\"profiles/rdna2/baselines\",\"compare\":\"identical "
                       "workload, interleaved repeats; trace adds wall_clock64 begin/end and one "
                       "per-block thread0 timestamp store\"");
        if (have_floor) {
            out_ << "{\"kind\":\"floor\",\"ops\":" << kFloorOps
                 << ",\"valid_slots\":" << floor_valid
                 << ",\"timestamp\":\"wall_clock64-100MHz\""
                 << ",\"host_launch_us\":" << floor_host_launch_us
                 << ",\"host_noop_launch_us\":" << floor_host_noop_us
                 << ",\"instrumentation_host_delta_us\":"
                 << (floor_host_launch_us - floor_host_noop_us)
                 << ",\"device_slot_us\":" << floor_device_slot_us
                 << ",\"median_gap_us\":" << floor_gap_us << "}\n";
        }
        out_ << "{\"kind\":\"summary\",\"ops\":" << op_total_ << ",\"launches\":" << launch_total_
             << ",\"host_syncs\":" << host_syncs_ << ",\"h2d_ops\":" << h2d_ops_
             << ",\"h2d_bytes\":" << h2d_bytes_ << ",\"d2h_ops\":" << d2h_ops_
             << ",\"d2h_bytes\":" << d2h_bytes_ << ",\"d2d_ops\":" << d2d_ops_
             << ",\"d2d_bytes\":" << d2d_bytes_ << ",\"alloc_calls_during_trace\":"
             << alloc_calls_delta << ",\"alloc_bytes_during_trace\":" << alloc_bytes_delta
             << ",\"host_spans\":" << spans_.size() << ",\"timed_transfers\":"
             << timed_transfer_ops << ",\"timed_transfer_us\":" << timed_transfer_us
             << ",\"measured_sync_us\":" << measured_sync_us
             << ",\"trace_overflow\":" << (overflow_ ? "true" : "false") << "}\n";
    } else {
        out_ << "summary,,,,,,,,,,,,,,,,,,,,,,,,,,\"ops\"," << op_total_ << "\n";
        out_ << "summary,,,,,,,,,,,,,,,,,,,,,,,,,,\"launches\"," << launch_total_ << "\n";
        out_ << "summary,,,,,,,,,,,,,,,,,,,,,,,,,,\"host_syncs\"," << host_syncs_ << "\n";
    }
    out_.flush();
    out_.close();
}

} // namespace rocminfer
