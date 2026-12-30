#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace rocminfer::artifact {

// DirectStorage file id for this shard (ds_io.h). -1 = not registered (DS
// disabled or unavailable); all reads then take the overlapped path.
constexpr int kDsIdNone = -1;

// One positioned read for read_batch. `part` is only used by MappedFiles::read_batch.
struct ReadRequest {
    std::uint64_t offset = 0;
    void* dst = nullptr;
    std::uint64_t bytes = 0;
};
struct MultiReadRequest {
    std::size_t part = 0;
    std::uint64_t offset = 0;
    void* dst = nullptr;
    std::uint64_t bytes = 0;
};

// Read-only memory mapping of a GGUF shard. The mapping adds no committed private RAM: pages
// are faulted from the file cache on demand, so a 191 GB split model runs with bounded host
// memory and the OS reclaims cold pages. Windows uses CreateFileMapping/MapViewOfFile; other
// platforms fall back to POSIX mmap.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    static MappedFile open(const std::filesystem::path& path);

    [[nodiscard]] const std::uint8_t* data() const noexcept { return data_; }
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] const std::uint8_t* at(std::uint64_t offset, std::uint64_t bytes) const;

    // Hint the OS to fault a range into the page cache without copying it.
    void prefetch(std::uint64_t offset, std::uint64_t bytes) const;
    // Batch page-fault hint for scattered small row lookups (embedding/PLE/Engram tables).
    void prefetch_ranges(const std::uint64_t* offsets, const std::uint64_t* sizes,
                         int count) const;

    // Positioned file read into a caller buffer (does not fault the mapping into the process
    // working set). Used for bounded host/disk expert-tier reads. On Windows overlapped
    // handles reuse per-thread events instead of creating one per call.
    void read_at(std::uint64_t offset, void* dst, std::uint64_t bytes) const;
    // Issue several positioned reads with real Windows overlapped queue depth (all reads are
    // submitted before any is waited on) and one reusable event per in-flight read.
    void read_batch(const ReadRequest* requests, int count) const;

    void close() noexcept;

    // DirectStorage registration id (ds_io.h). kDsIdNone when DS is off.
    [[nodiscard]] int ds_id() const noexcept { return ds_id_; }

private:
    // Windows overlapped implementation of read_batch (the DS fallback target).
    void read_batch_overlapped(const ReadRequest* requests, int count) const;

    const std::uint8_t* data_ = nullptr;
    std::uint64_t size_ = 0;
    std::filesystem::path path_;
#if defined(_WIN32)
    void* file_ = nullptr;  // HANDLE
    void* mapping_ = nullptr; // HANDLE
    void* read_handle_ = nullptr; // sync positioned-read HANDLE
#else
    int fd_ = -1;
    int read_fd_ = -1;
#endif
    std::shared_ptr<std::mutex> read_mu_;
    int ds_id_ = -1;
};

// The mapped files of a GGUF model (one for a single-file GGUF, several for a split GGUF).
class MappedFiles {
public:
    MappedFiles() = default;
    explicit MappedFiles(std::vector<std::filesystem::path> paths);

    [[nodiscard]] const MappedFile& part(std::size_t index) const;
    [[nodiscard]] std::size_t count() const noexcept { return files_.size(); }
    [[nodiscard]] const std::uint8_t* at(std::size_t part, std::uint64_t file_offset,
                                         std::uint64_t bytes) const;
    void prefetch(std::size_t part, std::uint64_t file_offset, std::uint64_t bytes) const;
    void prefetch_ranges(std::size_t part, const std::uint64_t* offsets,
                         const std::uint64_t* sizes, int count) const;
    void read_at(std::size_t part, std::uint64_t file_offset, void* dst,
                 std::uint64_t bytes) const;
    // Batch positioned reads, grouped by shard part so same-shard extents stay in one
    // overlapped submission window.
    void read_batch(const MultiReadRequest* requests, int count) const;

private:
    std::vector<MappedFile> files_;
};

} // namespace rocminfer::artifact
