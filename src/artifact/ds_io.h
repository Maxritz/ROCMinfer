// DirectStorage expert-read shim (ROCMINFER_DS=1).
//
// Reads cold expert extents from the GGUF shards into host-tier slabs through a
// DirectStorage FILE -> MEMORY queue instead of per-thread ReadFile+OVERLAPPED.
// Rationale (gfx1031 evidence, 2026-12-31): the warm pass has zero host-tier
// evictions and ~zero disk traffic; the cold pass costs ~6.6k positioned reads
// of ~2 MB (12.7 GB) at 1.5-3.6 GB/s effective through 16 IO workers, and the
// per-read CPU submission cost is visible as host-side prefill time. A DS queue
// submits thousands of 2 MB requests in one Submit() call with kernel-mode IO
// and BypassIO where the NVMe supports it.
//
// Constraints honored here:
//  - Queue created with Device == nullptr: MEMORY destinations only, so no
//    D3D12 device is created and no Agility/D3D12Core.dll is needed. ROCm/HIP
//    and DirectStorage never share objects on this path.
//  - dstorage.dll is loaded with LoadLibraryW; machines without it fall back
//    to the overlapped path at open time, never at read time.
//  - Single request size <= 32 MiB (unpaged memory-destination limit); expert
//    planes are ~2 MB, well under. Larger requests take the fallback.
//  - Requests complete as one wave bracketed by a single status entry; a wave
//    failure falls back to the overlapped path for the whole wave (the
//    fallback rewrites every destination buffer in full).
//
// The COM interfaces are hand-declared in the exact method order of
// dstorage.h 1.4 (IUnknown first), so this module needs no d3d12.h, no
// dstorage.h include path and no import library. DSTORAGE_REQUEST_OPTIONS is
// left all-zero: source FILE (0) and destination MEMORY (0) are both zero and
// decompression is off, so no bitfield mirroring is required.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>

namespace rocminfer::artifact {

// One positioned read, same shape as MappedFile::ReadRequest to keep call sites
// uniform.
struct DsReadRequest {
    std::uint64_t offset = 0;
    void* dst = nullptr;
    std::uint64_t bytes = 0;
};

// Process-wide DirectStorage IO. Files register at MappedFile::open time and
// get an id used for all subsequent batched reads on that file.
class DsIo {
public:
    struct Stats {
        std::uint64_t requests = 0;      // DS-served positioned reads
        std::uint64_t bytes = 0;         // DS-served bytes
        std::uint64_t batches = 0;       // DS submissions (Submit calls)
        std::uint64_t fallbacks = 0;     // reads routed back to overlapped path
        std::uint64_t file_failures = 0; // OpenFile rejections
    };

    // Returns the process-wide instance; enabled() is false unless
    // ROCMINFER_DS=1 and dstorage.dll loads and initializes.
    static DsIo& instance();

    // Register one shard for DirectStorage access. Returns an id >= 0, or -1
    // when DS is disabled/unavailable or the file was refused (id -1 reads
    // always take the fallback). Never throws.
    int register_file(const std::filesystem::path& path) noexcept;
    void unregister_file(int id) noexcept;

    [[nodiscard]] bool enabled() const noexcept;

    // Batch positioned reads against a registered file. Blocking: returns when
    // every request has landed in its destination buffer or throws
    // std::runtime_error only for programmer errors (null args). IO failures
    // fall back to `fallback_fn` per wave, which rewrites each destination.
    void read_batch(int file_id, const DsReadRequest* requests, int count,
                    const std::function<void(const DsReadRequest&)>& fallback_fn);

    [[nodiscard]] Stats stats() const;

private:
    DsIo() = default;
    ~DsIo();
    DsIo(const DsIo&) = delete;
    DsIo& operator=(const DsIo&) = delete;

    struct Impl;
    friend struct Impl; // ds_bootstrap_impl touches Impl internals
    Impl* impl_ = nullptr;
};

} // namespace rocminfer::artifact
