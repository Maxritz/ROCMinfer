#include "moe/prefill_stager.h"

#include "core/hip_check.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace rocminfer::moe {

PrefillStager::PrefillStager(const ExpertStore& store, const Device& device,
                             Stream& compute_stream, Config config)
    : store_(store), device_(device), compute_stream_(compute_stream), config_(config) {
    if (config_.ring_slots <= 0) config_.ring_slots = 8;
    if (config_.io_threads <= 0) config_.io_threads = 4;
    config_.io_threads = std::min(config_.io_threads, config_.ring_slots);
    copy_stream_ = device_.create_stream();
    if (!copy_stream_) throw std::runtime_error("PrefillStager: copy stream allocation failed");

    const std::size_t slot_bytes = static_cast<std::size_t>(store_.max_slot_bytes());
    if (slot_bytes == 0) throw std::invalid_argument("PrefillStager: zero expert slot bytes");
    slots_.resize(static_cast<std::size_t>(config_.ring_slots));
    for (auto& s : slots_) {
        s.vram = DeviceBuffer::allocate(slot_bytes, "moe_prefill_stage_vram");
        s.host = PinnedBuffer::allocate(slot_bytes, 0);
        s.ready = std::make_unique<Event>(device_);
        s.consumed = std::make_unique<Event>(device_);
    }
}

PrefillStager::~PrefillStager() {
    stop_workers();
    try {
        if (copy_stream_) copy_stream_->synchronize();
        compute_stream_.synchronize();
    } catch (...) {
    }
}

void PrefillStager::ensure_workers() {
    if (!workers_.empty()) return;
    stop_ = false;
    failed_ = false;
    failure_.clear();
    const int n = std::max(1, config_.io_threads);
    workers_.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        workers_.emplace_back([this]() { worker_loop(); });
}

void PrefillStager::stop_workers() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        queue_.clear();
    }
    work_cv_.notify_all();
    for (auto& t : workers_)
        if (t.joinable()) t.join();
    workers_.clear();
    stop_ = false;
}

void PrefillStager::worker_loop() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
            if (stop_) return;
            job = queue_.front();
            queue_.pop_front();
        }
        Slot& slot = slots_[static_cast<std::size_t>(job.slot)];
        try {
            // Host buffer may still be the source of the previous H2D copy.
            if (slot.has_prior && slot.ready) slot.ready->synchronize();
            if (store_.slot_bytes(job.layer) > slot.host.bytes())
                throw std::runtime_error("PrefillStager: layer slot exceeds ring slot");
            store_.read_expert(job.layer, job.expert,
                               static_cast<std::uint8_t*>(slot.host.data()));
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(mu_);
            failed_ = true;
            failure_ = e.what();
            done_cv_.notify_all();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            slot.host_ready = true;
            slot.expert = job.expert;
            done_cv_.notify_all();
        }
    }
}

void PrefillStager::run_layer_blocking(int layer, const int* experts, int count,
                                       const ReadyCallback& callback) {
    if (!experts || count <= 0) return;
    if (running_.exchange(true)) throw std::runtime_error("PrefillStager: concurrent call");
    struct Guard {
        std::atomic<bool>& flag;
        ~Guard() { flag.store(false); }
    } guard{running_};

    const int ring = static_cast<int>(slots_.size());
    const std::uint64_t layer_bytes = store_.slot_bytes(layer);
    ensure_workers();

    {
        std::lock_guard<std::mutex> lk(mu_);
        failed_ = false;
        failure_.clear();
        queue_.clear();
        for (int s = 0; s < ring; ++s) {
            slots_[static_cast<std::size_t>(s)].host_ready = false;
            slots_[static_cast<std::size_t>(s)].job_index = -1;
        }
        const int initial = std::min(ring, count);
        for (int i = 0; i < initial; ++i) {
            slots_[static_cast<std::size_t>(i)].job_index = i;
            queue_.push_back(Job{i, layer, experts[i], i});
        }
    }
    work_cv_.notify_all();

    for (int i = 0; i < count; ++i) {
        const int slot = i % ring;
        Slot& s = slots_[static_cast<std::size_t>(slot)];
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this, &s, i]() {
                return failed_ || (s.job_index == i && s.host_ready);
            });
            if (failed_) throw std::runtime_error("PrefillStager: " + failure_);
        }

        if (s.has_prior) copy_stream_->wait_event(*s.consumed);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(s.vram.data(), s.host.data(),
                                           static_cast<std::size_t>(layer_bytes),
                                           hipMemcpyHostToDevice, copy_stream_->handle()));
        s.ready->record(*copy_stream_);
        compute_stream_.wait_event(*s.ready);
        const int expert = s.expert;
        callback(expert, s.vram.data());
        s.consumed->record(compute_stream_);
        s.has_prior = true;

        ++stats_.experts_staged;
        stats_.bytes_staged += layer_bytes;

        const int next = i + ring;
        if (next < count) {
            std::lock_guard<std::mutex> lk(mu_);
            s.host_ready = false;
            s.job_index = next;
            queue_.push_back(Job{next, layer, experts[next], slot});
            work_cv_.notify_one();
        }
    }
    ++stats_.layers_run;
}

} // namespace rocminfer::moe
