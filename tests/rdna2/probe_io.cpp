// Windows positioned-read queue-depth probe for GGUF expert extents.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(_WIN32)
static HANDLE open_file(const wchar_t* path, DWORD flags) {
    return CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       nullptr, OPEN_EXISTING, flags, nullptr);
}

static bool sync_read(HANDLE h, std::uint64_t off, void* dst, DWORD bytes, std::mutex* mu) {
    if (mu) mu->lock();
    LARGE_INTEGER pos{};
    pos.QuadPart = static_cast<LONGLONG>(off);
    bool ok = SetFilePointerEx(h, pos, nullptr, FILE_BEGIN) != 0;
    DWORD got = 0;
    if (ok) ok = ReadFile(h, dst, bytes, &got, nullptr) && got == bytes;
    if (mu) mu->unlock();
    return ok;
}

static bool overlapped_read(HANDLE h, std::uint64_t off, void* dst, DWORD bytes, HANDLE ev) {
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFu);
    ov.OffsetHigh = static_cast<DWORD>(off >> 32);
    ov.hEvent = ev;
    DWORD got = 0;
    BOOL ok = ReadFile(h, dst, bytes, &got, &ov);
    if (!ok) {
        const DWORD err = GetLastError();
        if (err != ERROR_IO_PENDING) return false;
        if (WaitForSingleObject(ev, INFINITE) != WAIT_OBJECT_0) return false;
        if (!GetOverlappedResult(h, &ov, &got, FALSE)) return false;
    }
    return got == bytes;
}
#endif

int main(int argc, char** argv) {
#if defined(_WIN32)
    if (argc < 2) {
        std::fprintf(stderr, "usage: probe_io <file> [extents=500] [threads=4]\n");
        return 2;
    }
    const int extents = argc > 2 ? std::atoi(argv[2]) : 500;
    const int threads = argc > 3 ? std::atoi(argv[3]) : 4;
    // Convert narrow command-line path through MultiByteToWideChar.
    const int need = MultiByteToWideChar(CP_UTF8, 0, argv[1], -1, nullptr, 0);
    std::wstring wpath(static_cast<std::size_t>(need), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, argv[1], -1, wpath.data(), need);
    const wchar_t* path = wpath.c_str();
    HANDLE sync_h = open_file(path, FILE_FLAG_RANDOM_ACCESS);
    HANDLE ov_h = open_file(path, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
    if (sync_h == INVALID_HANDLE_VALUE || ov_h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "open failed\n");
        return 2;
    }
    LARGE_INTEGER sz{};
    GetFileSizeEx(sync_h, &sz);
    const std::uint64_t file_size = static_cast<std::uint64_t>(sz.QuadPart);
    struct Ext {
        std::uint64_t off;
        std::size_t len;
    };
    std::uint64_t seed_base = 12345;
    if (const char* s = std::getenv("PROBE_IO_SEED")) seed_base = std::strtoull(s, nullptr, 10);
    std::vector<std::uint8_t> buf(768 * 1024);
    auto timed = [&](const char* name, std::uint64_t seed,
                     const std::function<bool(int, const std::vector<Ext>&, std::uint8_t*)>& read_one) {
        std::mt19937_64 rng(seed);
        std::vector<Ext> exts(static_cast<std::size_t>(extents));
        std::uint64_t total = 0;
        for (auto& e : exts) {
            e.len = 512 * 1024 + (rng() % (256 * 1024)); // 512-768 KiB expert tensor extents
            const std::uint64_t max_off = file_size > e.len ? file_size - e.len : 0;
            e.off = (rng() % (max_off / 4096)) * 4096;
            total += e.len;
        }
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        std::atomic<int> failures{0};
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&]() {
                std::vector<std::uint8_t> b(1024 * 1024);
                for (;;) {
                    const int i = next.fetch_add(1);
                    if (i >= extents) break;
                    if (!read_one(i, exts, b.data())) ++failures;
                }
            });
        }
        for (auto& th : pool) th.join();
        auto t1 = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t1 - t0).count();
        std::printf("%-24s threads=%d extents=%d bytes=%.1fMB time=%.3fs GB/s=%.2f failures=%d\n",
                    name, threads, extents, total / 1e6, s, total / 1e9 / s, failures.load());
        return seed;
    };
    std::mutex mu;
    const std::uint64_t sync_seed = timed(
        "sync_single_handle_cold", seed_base,
        [&](int i, const std::vector<Ext>& exts, std::uint8_t* b) {
            return sync_read(sync_h, exts[std::size_t(i)].off, b,
                             static_cast<DWORD>(exts[std::size_t(i)].len), &mu);
        });
    (void)sync_seed;
    timed("overlapped_shared_cold", seed_base + 1000003,
          [&](int i, const std::vector<Ext>& exts, std::uint8_t* b) {
              HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
              const bool ok = overlapped_read(ov_h, exts[std::size_t(i)].off, b,
                                              static_cast<DWORD>(exts[std::size_t(i)].len), ev);
              CloseHandle(ev);
              return ok;
          });
    timed("sync_single_handle_warm", seed_base,
          [&](int i, const std::vector<Ext>& exts, std::uint8_t* b) {
              return sync_read(sync_h, exts[std::size_t(i)].off, b,
                               static_cast<DWORD>(exts[std::size_t(i)].len), &mu);
          });
    CloseHandle(sync_h);
    CloseHandle(ov_h);
    (void)buf;
#else
    (void)argc;
    (void)argv;
#endif
    return 0;
}
