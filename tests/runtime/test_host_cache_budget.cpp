#include "runtime/host_cache_budget.h"

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {
constexpr std::uint64_t MiB = 1ull << 20;
constexpr std::uint64_t GiB = 1ull << 30;

bool expect(const char* name, std::uint64_t actual, std::uint64_t expected) {
    if (actual == expected) return true;
    std::fprintf(stderr, "%s: got %llu, expected %llu\n", name,
                 static_cast<unsigned long long>(actual),
                 static_cast<unsigned long long>(expected));
    return false;
}
} // namespace

int main() {
    using rocminfer::runtime::host_cache_budget_bytes;
    bool ok = true;
    ok &= expect("auto 64 GiB available", host_cache_budget_bytes(0, 64 * GiB, true),
                 14 * GiB);
    ok &= expect("auto low memory", host_cache_budget_bytes(0, 10 * GiB, true),
                 512 * MiB);
    ok &= expect("auto query failure", host_cache_budget_bytes(0, 0, false), 0);
    ok &= expect("auto at exact reserve", host_cache_budget_bytes(0, 8 * GiB, true), 0);
    ok &= expect("explicit 30 GiB retained under safe available budget",
                 host_cache_budget_bytes(30 * 1024, 40 * GiB, true), 30 * GiB);
    ok &= expect("explicit respects available reserve",
                 host_cache_budget_bytes(30 * 1024, 20 * GiB, true), 12 * GiB);
    ok &= expect("explicit no-query fallback",
                 host_cache_budget_bytes(30 * 1024, 0, false), 16 * GiB);
    ok &= expect("explicit overflowing value clamps before multiplication",
                 host_cache_budget_bytes(std::numeric_limits<std::uint64_t>::max(),
                                         64 * GiB, true),
                 40 * GiB);
    ok &= expect("explicit small budget respects low memory",
                 host_cache_budget_bytes(8 * 1024, 10 * GiB, true), 2 * GiB);
    return ok ? 0 : 1;
}
