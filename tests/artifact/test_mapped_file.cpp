#include "artifact/mapped_file.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::uint8_t> make_bytes(std::size_t size, std::uint32_t seed) {
    std::vector<std::uint8_t> bytes(size);
    std::uint32_t x = seed;
    for (auto& byte : bytes) {
        x = x * 1664525u + 1013904223u;
        byte = static_cast<std::uint8_t>(x >> 24);
    }
    return bytes;
}

void write_file(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create mapped-file test fixture");
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write mapped-file test fixture");
}

bool matches(const std::uint8_t* got, const std::vector<std::uint8_t>& source,
             std::size_t offset, std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i)
        if (got[i] != source[offset + i]) return false;
    return true;
}

} // namespace

int main() {
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path() /
                      ("rocminfer_mapped_io_" + std::to_string(unique));
    const auto shard0 = root.string() + "_0.gguf";
    const auto shard1 = root.string() + "_1.gguf";
    bool ok = true;
    try {
        const auto data0 = make_bytes(1u << 20, 0x12345678u);
        const auto data1 = make_bytes(1u << 20, 0x87654321u);
        write_file(shard0, data0);
        write_file(shard1, data1);

        {
            auto file = rocminfer::artifact::MappedFile::open(shard0);
            std::array<std::uint8_t, 257> a{};
            std::array<std::uint8_t, 4096> b{};
            std::array<std::uint8_t, 1024> c{};
            const rocminfer::artifact::ReadRequest reqs[] = {
                {31, a.data(), a.size()},
                {131071, b.data(), b.size()},
                {(1u << 20) - c.size(), c.data(), c.size()},
            };
            file.read_batch(reqs, 3);
            ok &= matches(a.data(), data0, 31, a.size());
            ok &= matches(b.data(), data0, 131071, b.size());
            ok &= matches(c.data(), data0, (1u << 20) - c.size(), c.size());

            std::array<std::uint8_t, 513> positioned{};
            file.read_at(700003, positioned.data(), positioned.size());
            ok &= matches(positioned.data(), data0, 700003, positioned.size());

            bool rejected_bounds = false;
            try {
                file.read_at((1u << 20) - 2, positioned.data(), 3);
            } catch (const std::runtime_error&) {
                rejected_bounds = true;
            }
            ok &= rejected_bounds;
        }

        {
            rocminfer::artifact::MappedFiles files({shard0, shard1});
            std::array<std::uint8_t, 777> a{};
            std::array<std::uint8_t, 2048> b{};
            std::array<std::uint8_t, 1200> c{};
            const rocminfer::artifact::MultiReadRequest reqs[] = {
                {1, 17, a.data(), a.size()},
                {0, 900001, b.data(), b.size()},
                {1, 800123, c.data(), c.size()},
            };
            files.read_batch(reqs, 3);
            ok &= matches(a.data(), data1, 17, a.size());
            ok &= matches(b.data(), data0, 900001, b.size());
            ok &= matches(c.data(), data1, 800123, c.size());
        }
    } catch (const std::exception& e) {
        std::cerr << "mapped-file read test error: " << e.what() << '\n';
        ok = false;
    }

    std::error_code ignored;
    std::filesystem::remove(shard0, ignored);
    std::filesystem::remove(shard1, ignored);
    if (!ok) {
        std::cerr << "mapped-file positioned/batched read regression failed\n";
        return 1;
    }
    std::cout << "mapped-file positioned, overlapped batch, multi-shard, and bounds checks PASS\n";
    return 0;
}
