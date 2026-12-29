#include "runtime/cpu_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <vector>

int main() {
    bool ok = true;
    for (int total_threads : {1, 2, 6}) {
        rocminfer::CpuPool pool(total_threads - 1);
        if (pool.threads() != total_threads) {
            std::fprintf(stderr, "pool thread count mismatch: got %d expected %d\n",
                         pool.threads(), total_threads);
            ok = false;
        }
        for (int task_count : {0, 1, 3, 257}) {
            std::vector<int> visits(static_cast<std::size_t>(task_count), 0);
            std::vector<int> values(static_cast<std::size_t>(task_count), -1);
            std::array<std::atomic<bool>, 6> seen{};
            std::atomic<bool> bad_worker{false};
            pool.run(task_count, [&](int task, int worker) {
                if (worker < 0 || worker >= total_threads) {
                    bad_worker.store(true, std::memory_order_relaxed);
                    return;
                }
                ++visits[static_cast<std::size_t>(task)];
                values[static_cast<std::size_t>(task)] = task * 3 + 1;
                seen[static_cast<std::size_t>(worker)].store(true, std::memory_order_relaxed);
            });
            for (int task = 0; task < task_count; ++task) {
                if (visits[static_cast<std::size_t>(task)] != 1 ||
                    values[static_cast<std::size_t>(task)] != task * 3 + 1) {
                    std::fprintf(stderr, "task %d was lost, duplicated, or corrupted\n", task);
                    ok = false;
                    break;
                }
            }
            int active = 0;
            for (int worker = 0; worker < total_threads; ++worker)
                active += seen[static_cast<std::size_t>(worker)].load(std::memory_order_relaxed);
            const int expected_active = task_count == 0 ? 0 : std::min(task_count, total_threads);
            if (bad_worker.load(std::memory_order_relaxed) || active != expected_active) {
                std::fprintf(stderr, "worker participation mismatch: tasks=%d active=%d expected=%d\n",
                             task_count, active, expected_active);
                ok = false;
            }
        }
    }
    return ok ? 0 : 1;
}
