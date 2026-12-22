// DirectStorage batched file-read probe: serial QD1 overlapped ReadFile vs a
// DirectStorage queue on identical random extents of the same file. The engine's
// expert prefetch path issues one blocking read per extent, so this measures what
// deep batched submission is worth on the model shard's drive.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <dstorage.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
struct Extent {
    UINT64 off;
    UINT32 bytes;
};
int g_failures = 0;
void check_hr(HRESULT hr, const char* what, int line) {
    if (FAILED(hr)) {
        std::fprintf(stderr, "%s failed hr=0x%08lx line %d\n", what,
                     static_cast<unsigned long>(hr), line);
        std::exit(2);
    }
}
#define CHECK_HR(x) check_hr((x), #x, __LINE__)
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: probe_ds <file> [extents=2000] [batch=16] [order=0|1] [buffered=0|1]\n");
        return 1;
    }
    const int extents = argc > 2 ? std::atoi(argv[2]) : 2000;
    const int batch = argc > 3 ? std::max(1, std::atoi(argv[3])) : 16;
    const int order = argc > 4 ? std::atoi(argv[4]) : 0;
    const int buffered = argc > 5 ? std::atoi(argv[5]) : 0;
    if (buffered) {
        DSTORAGE_CONFIGURATION1 cfg{};
        cfg.ForceFileBuffering = TRUE;
        cfg.DisableBypassIO = TRUE;
        CHECK_HR(DStorageSetConfiguration1(&cfg));
    }

    const int need = MultiByteToWideChar(CP_UTF8, 0, argv[1], -1, nullptr, 0);
    std::wstring wpath(static_cast<std::size_t>(need), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, argv[1], -1, wpath.data(), need);
    wpath.resize(static_cast<std::size_t>(need - 1));

    HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "open failed %lu\n", GetLastError());
        return 1;
    }
    LARGE_INTEGER fsz{};
    GetFileSizeEx(fh, &fsz);

    std::mt19937_64 rng(1234);
    std::uniform_int_distribution<UINT64> offd(0, static_cast<UINT64>(fsz.QuadPart) - (1ull << 20));
    std::uniform_int_distribution<UINT32> szd(64u << 10, 1u << 20);
    std::vector<Extent> ext(static_cast<std::size_t>(extents));
    for (auto& e : ext) {
        e.off = offd(rng) & ~4095ull;
        e.bytes = szd(rng) & ~4095u;
        if (e.bytes == 0) e.bytes = 4096;
    }

    auto run_serial = [&](const char* label) {
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        std::vector<char> buf(1u << 20);
        const double t0 = now_s();
        std::uint64_t bytes = 0;
        for (const Extent& e : ext) {
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(e.off & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(e.off >> 32);
            ov.hEvent = ev;
            ResetEvent(ev);
            DWORD got = 0;
            const BOOL ok = ReadFile(fh, buf.data(), e.bytes, &got, &ov);
            if (!ok) {
                if (GetLastError() != ERROR_IO_PENDING ||
                    WaitForSingleObject(ev, INFINITE) != WAIT_OBJECT_0 ||
                    !GetOverlappedResult(fh, &ov, &got, FALSE)) {
                    std::fprintf(stderr, "serial read failed %lu\n", GetLastError());
                    std::exit(2);
                }
            }
            bytes += got;
        }
        const double dt = now_s() - t0;
        std::printf("%-24s bytes=%llu time=%.3fs GB/s=%.2f\n", label,
                    static_cast<unsigned long long>(bytes), dt,
                    static_cast<double>(bytes) / 1e9 / dt);
        CloseHandle(ev);
    };

    auto run_ds = [&](const char* label) {
        IDStorageFactory* factory = nullptr;
        CHECK_HR(DStorageGetFactory(__uuidof(IDStorageFactory),
                                    reinterpret_cast<void**>(&factory)));
        IDStorageFile* file = nullptr;
        CHECK_HR(factory->OpenFile(wpath.c_str(), __uuidof(IDStorageFile),
                                   reinterpret_cast<void**>(&file)));
        DSTORAGE_QUEUE_DESC desc{};
        desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        desc.Capacity = 128; // DSTORAGE_MIN_QUEUE_CAPACITY; power of two within [128, 0x2000]
        desc.Priority = DSTORAGE_PRIORITY_NORMAL;
        desc.Name = "probe_ds";
        desc.Device = nullptr;
        IDStorageQueue1* queue = nullptr;
        CHECK_HR(factory->CreateQueue(&desc, __uuidof(IDStorageQueue1),
                                      reinterpret_cast<void**>(&queue)));
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        std::vector<std::vector<char>> bufs(static_cast<std::size_t>(batch));
        for (auto& b : bufs) b.resize(1u << 20);
        const double t0 = now_s();
        std::uint64_t bytes = 0;
        for (std::size_t i = 0; i < ext.size(); i += static_cast<std::size_t>(batch)) {
            const int n = static_cast<int>(std::min<std::size_t>(
                static_cast<std::size_t>(batch), ext.size() - i));
            for (int j = 0; j < n; ++j) {
                const Extent& e = ext[i + static_cast<std::size_t>(j)];
                DSTORAGE_REQUEST req{};
                req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                req.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
                req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                req.Source.File.Source = file;
                req.Source.File.Offset = e.off;
                req.Source.File.Size = e.bytes;
                req.Destination.Memory.Buffer = bufs[static_cast<std::size_t>(j)].data();
                req.Destination.Memory.Size = e.bytes;
                req.UncompressedSize = e.bytes;
                queue->EnqueueRequest(&req);
                bytes += e.bytes;
            }
            queue->EnqueueSetEvent(ev);
            queue->Submit();
            if (WaitForSingleObject(ev, INFINITE) != WAIT_OBJECT_0) {
                std::fprintf(stderr, "ds wait failed\n");
                std::exit(2);
            }
        }
        const double dt = now_s() - t0;
        if (WaitForSingleObject(queue->GetErrorEvent(), 0) == WAIT_OBJECT_0) {
            DSTORAGE_ERROR_RECORD rec{};
            queue->RetrieveErrorRecord(&rec);
            std::fprintf(stderr, "ds errors: failures=%u hr=0x%08lx\n", rec.FailureCount,
                         static_cast<unsigned long>(rec.FirstFailure.HResult));
            ++g_failures;
        }
        std::printf("%-24s bytes=%llu time=%.3fs GB/s=%.2f\n", label,
                    static_cast<unsigned long long>(bytes), dt,
                    static_cast<double>(bytes) / 1e9 / dt);
        queue->Release();
        file->Release();
        factory->Release();
        CloseHandle(ev);
    };

    // Two passes per mode: the first pays the cold/staging costs, the second is warm.
    for (int pass = 0; pass < 2; ++pass) {
        if (order == 0) {
            run_ds(pass == 0 ? "dstorage_cold" : "dstorage_warm");
            run_serial(pass == 0 ? "serial_cold" : "serial_warm");
        } else {
            run_serial(pass == 0 ? "serial_cold" : "serial_warm");
            run_ds(pass == 0 ? "dstorage_cold" : "dstorage_warm");
        }
    }
    CloseHandle(fh);
    return g_failures == 0 ? 0 : 3;
}
