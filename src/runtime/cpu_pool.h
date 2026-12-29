#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace rocminfer {

// Persistent worker pool. The calling thread participates; tasks are statically
// partitioned per dispatch and worker indexes can select private scratch buffers.
class CpuPool {
public:
    explicit CpuPool(int workers) {
        workers_.reserve(static_cast<std::size_t>(std::max(0, workers)));
        for (int i = 0; i < workers; ++i) workers_.emplace_back([this, i] { worker_loop(i + 1); });
    }
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;
    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    [[nodiscard]] int threads() const { return static_cast<int>(workers_.size()) + 1; }

    // Runs fn(task, worker) for every task in [0, n); blocks until all tasks finish.
    template <typename Fn>
    void run(int n, Fn&& fn) {
        if (n <= 0) return;
        const int use = std::min(threads(), n);
        if (use <= 1) {
            for (int i = 0; i < n; ++i) fn(i, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = [&fn](int i, int w) { fn(i, w); };
            n_ = n;
            use_ = use;
            pending_ = use - 1;
            ++gen_;
        }
        cv_.notify_all();
        for (int i = 0; i < n; i += use) fn(i, 0);
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [this] { return pending_ == 0; });
    }

private:
    void worker_loop(int index) {
        std::uint64_t seen = 0;
        for (;;) {
            std::function<void(int, int)> job;
            int n = 0, use = 0;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                job = job_;
                n = n_;
                use = use_;
            }
            for (int i = index; i < n; i += use) job(i, index);
            if (index < use) {
                std::lock_guard<std::mutex> lk(m_);
                if (--pending_ == 0) done_cv_.notify_all();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    std::function<void(int, int)> job_;
    // Veltra APEX_POOLPAD lesson: the job generation counter, pending count, and stop flag
    // are written by different threads under the mutex. Padding them to separate cache lines
    // prevents false sharing on the mutex-protected critical path. 64 B = one cache line on
    // both x86 (Intel/AMD) and ARM.
    alignas(64) std::uint64_t gen_ = 0;
    alignas(64) int n_ = 0, use_ = 0;
    alignas(64) int pending_ = 0;
    alignas(64) bool stop_ = false;
    char pad_tail_[56] = {};
};

} // namespace rocminfer
