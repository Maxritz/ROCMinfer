#include "artifact/mapped_file.h"

#include "artifact/ds_io.h"

#include <algorithm>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rocminfer::artifact {
namespace {
std::runtime_error map_error(const std::filesystem::path& path, const char* what) {
    return std::runtime_error(std::string("MappedFile: ") + what + " failed for '" +
                              path.string() + "'");
}
} // namespace

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_), size_(other.size_), path_(std::move(other.path_)),
      read_mu_(std::move(other.read_mu_))
#if defined(_WIN32)
      , file_(other.file_), mapping_(other.mapping_), read_handle_(other.read_handle_)
#else
      , fd_(other.fd_), read_fd_(other.read_fd_)
#endif
      , ds_id_(other.ds_id_)
{
    other.data_ = nullptr;
    other.size_ = 0;
    other.ds_id_ = -1;
#if defined(_WIN32)
    other.file_ = nullptr;
    other.mapping_ = nullptr;
    other.read_handle_ = nullptr;
#else
    other.fd_ = -1;
    other.read_fd_ = -1;
#endif
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        path_ = std::move(other.path_);
        read_mu_ = std::move(other.read_mu_);
#if defined(_WIN32)
        file_ = other.file_;
        mapping_ = other.mapping_;
        read_handle_ = other.read_handle_;
        other.file_ = nullptr;
        other.mapping_ = nullptr;
        other.read_handle_ = nullptr;
#else
        fd_ = other.fd_;
        read_fd_ = other.read_fd_;
        other.fd_ = -1;
        other.read_fd_ = -1;
#endif
        ds_id_ = other.ds_id_;
        other.ds_id_ = -1;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

MappedFile MappedFile::open(const std::filesystem::path& path) {
    MappedFile out;
    out.path_ = path;
#if defined(_WIN32)
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw map_error(path, "CreateFile");
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 0) {
        CloseHandle(file);
        throw map_error(path, "GetFileSizeEx");
    }
    out.file_ = file;
    out.size_ = static_cast<std::uint64_t>(size.QuadPart);
    out.read_mu_ = std::make_shared<std::mutex>();
    // Positioned reads use an OVERLAPPED handle so worker threads can issue concurrent
    // expert-extent reads without sharing a file pointer or serializing on a mutex.
    HANDLE read_handle = CreateFileW(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (read_handle != INVALID_HANDLE_VALUE) out.read_handle_ = read_handle;
    // DirectStorage registration (no-op unless ROCMINFER_DS=1 and dstorage.dll
    // loads; failure leaves ds_id_ at -1 and everything takes the overlapped
    // path as before).
    out.ds_id_ = DsIo::instance().register_file(path);
    if (out.size_ == 0) {
        out.data_ = nullptr;
        return out;
    }
    if (out.size_ > static_cast<std::uint64_t>(SIZE_T(-1))) {
        CloseHandle(file);
        throw map_error(path, "file too large for a single mapping");
    }
    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        CloseHandle(file);
        out.file_ = nullptr;
        throw map_error(path, "CreateFileMapping");
    }
    out.mapping_ = mapping;
    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mapping);
        CloseHandle(file);
        out.mapping_ = nullptr;
        out.file_ = nullptr;
        throw map_error(path, "MapViewOfFile");
    }
    out.data_ = static_cast<const std::uint8_t*>(view);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw map_error(path, "open");
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        throw map_error(path, "fstat");
    }
    out.fd_ = fd;
    out.size_ = static_cast<std::uint64_t>(st.st_size);
    out.read_mu_ = std::make_shared<std::mutex>();
    out.read_fd_ = ::open(path.c_str(), O_RDONLY);
    if (out.size_ == 0) return out;
    void* view = ::mmap(nullptr, static_cast<std::size_t>(out.size_), PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        out.fd_ = -1;
        throw map_error(path, "mmap");
    }
    out.data_ = static_cast<const std::uint8_t*>(view);
#endif
    return out;
}

const std::uint8_t* MappedFile::at(std::uint64_t offset, std::uint64_t bytes) const {
    if (offset > size_ || bytes > size_ - offset) {
        throw std::runtime_error("MappedFile: range out of bounds in '" + path_.string() + "'");
    }
    return data_ + offset;
}

void MappedFile::prefetch(std::uint64_t offset, std::uint64_t bytes) const {
    if (!data_ || bytes == 0 || offset >= size_) return;
    bytes = std::min(bytes, size_ - offset);
#if defined(_WIN32)
    // PrefetchVirtualMemory is best-effort and unavailable on very old Windows; call it when
    // present. It faults ranges into the process working set without copying.
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const PrefetchFn fn = []() -> PrefetchFn {
        HMODULE mod = GetModuleHandleW(L"kernel32.dll");
        return mod ? reinterpret_cast<PrefetchFn>(
                         reinterpret_cast<void*>(GetProcAddress(mod, "PrefetchVirtualMemory")))
                   : nullptr;
    }();
    if (!fn) return;
    WIN32_MEMORY_RANGE_ENTRY entry{};
    entry.VirtualAddress = const_cast<std::uint8_t*>(data_ + offset);
    entry.NumberOfBytes = static_cast<SIZE_T>(bytes);
    (void)fn(GetCurrentProcess(), 1, &entry, 0);
#else
    (void)::madvise(const_cast<std::uint8_t*>(data_ + offset), static_cast<std::size_t>(bytes),
                    MADV_WILLNEED);
#endif
}

void MappedFile::prefetch_ranges(const std::uint64_t* offsets, const std::uint64_t* sizes,
                                 int count) const {
    if (!data_ || count <= 0) return;
#if defined(_WIN32)
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const PrefetchFn fn = []() -> PrefetchFn {
        HMODULE mod = GetModuleHandleW(L"kernel32.dll");
        return mod ? reinterpret_cast<PrefetchFn>(
                         reinterpret_cast<void*>(GetProcAddress(mod, "PrefetchVirtualMemory")))
                   : nullptr;
    }();
    if (!fn) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        std::uint64_t off = offsets[i];
        std::uint64_t len = sizes[i];
        if (off >= size_ || len == 0) continue;
        len = std::min(len, size_ - off);
        WIN32_MEMORY_RANGE_ENTRY entry{};
        entry.VirtualAddress = const_cast<std::uint8_t*>(data_ + off);
        entry.NumberOfBytes = static_cast<SIZE_T>(len);
        entries.push_back(entry);
    }
    if (!entries.empty())
        (void)fn(GetCurrentProcess(), static_cast<ULONG_PTR>(entries.size()), entries.data(), 0);
#else
    for (int i = 0; i < count; ++i) prefetch(offsets[i], sizes[i]);
#endif
}

#if defined(_WIN32)
namespace {
// Reusable per-thread overlapped events: read_at/read_batch must not pay
// CreateEventW/CloseHandle on every expert plane read.
struct ThreadReadEvents {
    std::vector<void*> events;
    ~ThreadReadEvents() {
        for (void* h : events)
            if (h) (void)CloseHandle(static_cast<HANDLE>(h));
    }
    HANDLE get(std::size_t index) {
        while (events.size() <= index) {
            HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!h) throw std::runtime_error("MappedFile: CreateEvent failed");
            events.push_back(h);
        }
        return static_cast<HANDLE>(events[index]);
    }
};
ThreadReadEvents& thread_read_events() {
    static thread_local ThreadReadEvents pool;
    return pool;
}
constexpr std::uint64_t kReadAtMaxChunk = 1ull << 30;
} // namespace
#endif

void MappedFile::read_at(std::uint64_t offset, void* dst, std::uint64_t bytes) const {
#if defined(_WIN32)
    ReadRequest req{offset, dst, bytes};
    read_batch(&req, 1);
#else
    if (offset > size_ || bytes > size_ - offset)
        throw std::runtime_error("MappedFile: read_at range out of bounds in '" + path_.string() + "'");
    if (bytes == 0) return;
    std::uint8_t* out = static_cast<std::uint8_t*>(dst);
    int h = read_fd_ >= 0 ? read_fd_ : fd_;
    if (h < 0) throw map_error(path_, "read_at without descriptor");
    std::uint64_t done = 0;
    while (done < bytes) {
        const ssize_t got = ::pread(h, out + done, static_cast<std::size_t>(bytes - done),
                                    static_cast<off_t>(offset + done));
        if (got <= 0) throw map_error(path_, "pread");
        done += static_cast<std::uint64_t>(got);
    }
#endif
}

void MappedFile::read_batch(const ReadRequest* requests, int count) const {
    if (count <= 0) return;
    if (!requests) throw std::invalid_argument("MappedFile: null read_batch request");
    for (int i = 0; i < count; ++i) {
        const ReadRequest& r = requests[i];
        if (r.offset > size_ || r.bytes > size_ - r.offset)
            throw std::runtime_error("MappedFile: read_at range out of bounds in '" +
                                     path_.string() + "'");
        if (r.bytes != 0 && !r.dst)
            throw std::invalid_argument("MappedFile: read_batch null destination");
    }
#if defined(_WIN32)
    // DirectStorage path (ROCMINFER_DS=1): the whole validated batch goes
    // through the DS queue; requests DS cannot serve take the overlapped
    // fallback inside DsIo. The lambda closes over `this` and re-enters the
    // overlapped implementation below via read_batch_impl.
    if (ds_id_ >= 0 && DsIo::instance().enabled()) {
        DsIo::instance().read_batch(
            ds_id_, reinterpret_cast<const DsReadRequest*>(requests), count,
            [this](const DsReadRequest& r) {
                ReadRequest req{r.offset, r.dst, r.bytes};
                read_batch_overlapped(&req, 1);
            });
        return;
    }
    read_batch_overlapped(requests, count);
#else
    for (int i = 0; i < count; ++i) {
        const ReadRequest& r = requests[i];
        read_at(r.offset, r.dst, r.bytes);
    }
#endif
}

#if defined(_WIN32)
// Windows overlapped implementation of read_batch; also the DirectStorage
// fallback target (each fallback request arrives alone).
void MappedFile::read_batch_overlapped(const ReadRequest* requests, int count) const {
    if (count <= 0) return;
    if (!file_) throw map_error(path_, "read_at without handle");
    if (!read_handle_) {
        // Non-overlapped fallback: serialized positioned reads under the file mutex.
        static std::mutex fallback_mu;
        std::lock_guard<std::mutex> lock(read_mu_ ? *read_mu_ : fallback_mu);
        HANDLE h = static_cast<HANDLE>(file_);
        for (int i = 0; i < count; ++i) {
            const ReadRequest& r = requests[i];
            std::uint8_t* out = static_cast<std::uint8_t*>(r.dst);
            std::uint64_t done = 0;
            while (done < r.bytes) {
                LARGE_INTEGER pos{};
                pos.QuadPart = static_cast<LONGLONG>(r.offset + done);
                if (!SetFilePointerEx(h, pos, nullptr, FILE_BEGIN))
                    throw map_error(path_, "SetFilePointerEx");
                const DWORD want =
                    static_cast<DWORD>(std::min<std::uint64_t>(r.bytes - done, kReadAtMaxChunk));
                DWORD got = 0;
                if (!ReadFile(h, out + done, want, &got, nullptr) || got == 0)
                    throw map_error(path_, "ReadFile");
                done += got;
            }
        }
        return;
    }
    struct Segment {
        std::uint64_t offset = 0;
        std::uint8_t* dst = nullptr;
        std::uint64_t remaining = 0;
    };
    std::vector<Segment> segments;
    segments.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const ReadRequest& r = requests[i];
        if (r.bytes == 0) continue;
        segments.push_back(
            Segment{r.offset, static_cast<std::uint8_t*>(r.dst), r.bytes});
    }
    if (segments.empty()) return;
    HANDLE h = static_cast<HANDLE>(read_handle_);
    ThreadReadEvents& events = thread_read_events();
    struct Task {
        OVERLAPPED ov{};
        HANDLE ev = nullptr;
        DWORD want = 0;
        bool pending = false;
    };
    std::vector<Task> tasks(segments.size());
    for (;;) {
        bool any = false;
        for (std::size_t i = 0; i < segments.size(); ++i) {
            if (segments[i].remaining == 0) continue;
            any = true;
            Task& task = tasks[i];
            task.ev = events.get(i);
            ResetEvent(task.ev);
            task.ov = OVERLAPPED{};
            const std::uint64_t pos64 = segments[i].offset;
            task.ov.Offset = static_cast<DWORD>(pos64 & 0xFFFFFFFFull);
            task.ov.OffsetHigh = static_cast<DWORD>(pos64 >> 32);
            task.ov.hEvent = task.ev;
            task.want = static_cast<DWORD>(
                std::min<std::uint64_t>(segments[i].remaining, kReadAtMaxChunk));
            DWORD got = 0;
            const BOOL ok = ReadFile(h, segments[i].dst, task.want, &got, &task.ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) throw map_error(path_, "ReadFile");
                task.pending = true;
            } else {
                if (got == 0 && task.want > 0) throw map_error(path_, "ReadFile");
                task.pending = false;
                segments[i].offset += got;
                segments[i].dst += got;
                segments[i].remaining -= got;
            }
        }
        if (!any) break;
        for (std::size_t i = 0; i < segments.size(); ++i) {
            Task& task = tasks[i];
            if (!task.pending) continue;
            if (WaitForSingleObject(task.ev, INFINITE) != WAIT_OBJECT_0)
                throw map_error(path_, "WaitForSingleObject");
            DWORD got = 0;
            if (!GetOverlappedResult(h, &task.ov, &got, FALSE) || got == 0)
                throw map_error(path_, "GetOverlappedResult");
            task.pending = false;
            segments[i].offset += got;
            segments[i].dst += got;
            segments[i].remaining -= got;
        }
    }
}
#endif // defined(_WIN32)

void MappedFile::close() noexcept {
#if defined(_WIN32)
    if (data_ && mapping_) {
        (void)UnmapViewOfFile(data_);
    }
    if (mapping_) (void)CloseHandle(static_cast<HANDLE>(mapping_));
    if (read_handle_) (void)CloseHandle(static_cast<HANDLE>(read_handle_));
    if (file_) (void)CloseHandle(static_cast<HANDLE>(file_));
    mapping_ = nullptr;
    read_handle_ = nullptr;
    file_ = nullptr;
#else
    if (data_ && size_) (void)::munmap(const_cast<std::uint8_t*>(data_), static_cast<std::size_t>(size_));
    if (read_fd_ >= 0) (void)::close(read_fd_);
    if (fd_ >= 0) (void)::close(fd_);
    read_fd_ = -1;
    fd_ = -1;
#endif
    data_ = nullptr;
    size_ = 0;
    if (ds_id_ >= 0) {
        DsIo::instance().unregister_file(ds_id_);
        ds_id_ = -1;
    }
}

MappedFiles::MappedFiles(std::vector<std::filesystem::path> paths) {
    files_.reserve(paths.size());
    for (const auto& p : paths) files_.push_back(MappedFile::open(p));
}

const MappedFile& MappedFiles::part(std::size_t index) const {
    if (index >= files_.size()) throw std::out_of_range("MappedFiles: part index out of range");
    return files_[index];
}

const std::uint8_t* MappedFiles::at(std::size_t part_index, std::uint64_t file_offset,
                                    std::uint64_t bytes) const {
    return part(part_index).at(file_offset, bytes);
}

void MappedFiles::prefetch(std::size_t part_index, std::uint64_t file_offset,
                           std::uint64_t bytes) const {
    part(part_index).prefetch(file_offset, bytes);
}

void MappedFiles::prefetch_ranges(std::size_t part_index, const std::uint64_t* offsets,
                                  const std::uint64_t* sizes, int count) const {
    part(part_index).prefetch_ranges(offsets, sizes, count);
}

void MappedFiles::read_at(std::size_t part_index, std::uint64_t file_offset, void* dst,
                          std::uint64_t bytes) const {
    part(part_index).read_at(file_offset, dst, bytes);
}

void MappedFiles::read_batch(const MultiReadRequest* requests, int count) const {
    if (count <= 0) return;
    if (!requests) throw std::invalid_argument("MappedFiles: null read_batch request");
    for (int i = 0; i < count; ++i) {
        if (requests[i].part >= files_.size())
            throw std::out_of_range("MappedFiles: part index out of range");
    }
    // Fast path: all requests target one shard, preserving one overlapped submission window.
    bool same_part = true;
    for (int i = 1; i < count; ++i)
        if (requests[i].part != requests[0].part) {
            same_part = false;
            break;
        }
    if (same_part) {
        std::vector<ReadRequest> local(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i)
            local[static_cast<std::size_t>(i)] = {
                requests[i].offset, requests[i].dst, requests[i].bytes};
        files_[requests[0].part].read_batch(local.data(), count);
        return;
    }
    std::vector<std::vector<ReadRequest>> by_part(files_.size());
    for (int i = 0; i < count; ++i) {
        const MultiReadRequest& r = requests[i];
        by_part[r.part].push_back({r.offset, r.dst, r.bytes});
    }
    for (std::size_t p = 0; p < files_.size(); ++p) {
        if (by_part[p].empty()) continue;
        files_[p].read_batch(by_part[p].data(), static_cast<int>(by_part[p].size()));
    }
}

} // namespace rocminfer::artifact
