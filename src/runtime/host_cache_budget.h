#pragma once

#include <algorithm>
#include <cstdint>

namespace rocminfer::runtime {

// Keep expert-cache pinning bounded even when the caller requests a larger
// --host-mib value. `available_bytes` is the OS-reported currently available
// physical memory, not total installed RAM.
inline std::uint64_t host_cache_budget_bytes(std::uint64_t requested_mib,
                                             std::uint64_t available_bytes,
                                             bool memory_query_succeeded) noexcept {
    constexpr std::uint64_t kMiB = 1ull << 20;
    constexpr std::uint64_t kGiB = 1ull << 30;
    constexpr std::uint64_t kReserveBytes = 8ull * kGiB;
    constexpr std::uint64_t kMaxBytes = 40ull * kGiB;
    constexpr std::uint64_t kFallbackBytes = 16ull * kGiB;

    if (requested_mib == 0) {
        if (!memory_query_succeeded || available_bytes <= kReserveBytes) return 0;
        return std::min<std::uint64_t>((available_bytes - kReserveBytes) / 4, 16ull * kGiB);
    }

    const std::uint64_t requested =
        std::min<std::uint64_t>(requested_mib, 40ull * 1024ull) * kMiB;
    if (!memory_query_succeeded) return std::min<std::uint64_t>(requested, kFallbackBytes);
    const std::uint64_t usable = available_bytes > kReserveBytes
                                     ? available_bytes - kReserveBytes
                                     : 0;
    return std::min<std::uint64_t>(requested, std::min<std::uint64_t>(usable, kMaxBytes));
}

} // namespace rocminfer::runtime
