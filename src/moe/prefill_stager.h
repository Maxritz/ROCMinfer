#pragma once

#include "core/device.h"
#include "moe/expert_store.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rocminfer::moe {

// Event-gated prefill expert stager. It owns a bounded ring of pinned host slots and VRAM
// staging slots. IO workers read whole experts from ExpertStore into host slots; the copy
// stream moves each ready host slot into VRAM; the compute stream waits on the slot's ready
// event, runs the caller's kernel callback, and records a consumed event. The copy stream
// waits on the consumed event before reusing that VRAM slot. There is no global stream sync
// inside the layer.
class PrefillStager {
public:
    struct Config {
        int ring_slots = 8;
        int io_threads = 4;
    };
    struct Stats {
        std::uint64_t experts_staged = 0;
        std::uint64_t bytes_staged = 0;
        std::uint64_t layers_run = 0;
    };
    using ReadyCallback = std::function<void(int expert, void* device_ptr)>;

    PrefillStager(const ExpertStore& store, const Device& device, Stream& compute_stream,
                  Config config);
    ~PrefillStager();
    PrefillStager(const PrefillStager&) = delete;
    PrefillStager& operator=(const PrefillStager&) = delete;

    // Stages experts[0..count) of `layer` in order. The callback is invoked after the slot's
    // H2D copy event has been ordered on the compute stream, so kernels it enqueues read the
    // staged blob. The callback must not retain device_ptr beyond the returned layer pass;
    // the VRAM slot is reused only after the compute stream reaches its consumed event.
    void run_layer_blocking(int layer, const int* experts, int count,
                            const ReadyCallback& callback);

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] int ring_slots() const noexcept { return static_cast<int>(slots_.size()); }
    [[nodiscard]] int io_threads() const noexcept { return config_.io_threads; }

private:
    struct Job {
        int index = -1;
        int layer = 0;
        int expert = -1;
        int slot = -1;
    };
    struct Slot {
        DeviceBuffer vram;
        PinnedBuffer host;
        std::unique_ptr<Event> ready;
        std::unique_ptr<Event> consumed;
        bool has_prior = false;
        bool host_ready = false;
        int job_index = -1;
        int expert = -1;
    };

    void ensure_workers();
    void stop_workers();
    void worker_loop();

    const ExpertStore& store_;
    const Device& device_;
    Stream& compute_stream_;
    Config config_;
    std::unique_ptr<Stream> copy_stream_;
    std::vector<Slot> slots_;

    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    bool failed_ = false;
    std::string failure_;
    std::vector<std::thread> workers_;
    std::atomic<bool> running_{false};
    Stats stats_{};
};

} // namespace rocminfer::moe
