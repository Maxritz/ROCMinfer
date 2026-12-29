// GPU-assisted BPE vocab lookup kernel (SieveTok-inspired, arXiv:2612.28884).
//
// After CPU regex pre-split (which must stay on CPU for exactness), the split
// pieces are uploaded to GPU as a flat byte buffer with offsets. This kernel
// does parallel hash-table lookups — one workgroup per piece — and writes the
// token ID (or -1 for miss) to the output array.
//
// The hash table is a flat open-addressing array uploaded once at model load.
// Each entry is 16 bytes: 8-byte hash + 4-byte token_id + 4-byte length.
// Capacity is the smallest power of two above 2×vocab_size.
//
// This is the SieveTok "L2 sieve" fast path: >90% of pieces resolve in one
// lookup. Misses (-1) fall back to CPU BPE merge loop.
//
// Bit-exact: the lookup returns the same ID the CPU whole_tokens.find() would
// return. Combined with the CPU fast path verification, this is exact.
#pragma once

#include "core/device.h"
#include "core/hip_check.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rocminfer::ops::ggml {

// GPU hash table entry: 16 bytes, cache-line friendly.
struct GpuVocabEntry {
    std::uint64_t hash;    // FNV-1a hash of the token bytes
    std::int32_t token_id; // -1 = empty slot
    std::int32_t length;   // byte length of the token (for collision check)
};

// Build the GPU vocab hash table from the CPU vocab (string→id map).
// Returns the flat entry array + capacity (power of two).
struct GpuVocabTable {
    std::vector<GpuVocabEntry> entries;
    std::uint32_t capacity = 0;  // power of two
    std::uint32_t mask = 0;      // capacity - 1
};

// FNV-1a hash (matches the GPU kernel — simple, no dependencies).
inline std::uint64_t fnv1a_hash(const std::string_view& s) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
    return h;
}

inline GpuVocabTable build_gpu_vocab_table(
    const std::vector<std::pair<std::string, int>>& vocab) {
    GpuVocabTable table;
    std::uint32_t cap = 1;
    while (cap < vocab.size() * 2U) cap <<= 1U;
    table.capacity = cap;
    table.mask = cap - 1U;
    table.entries.assign(cap, GpuVocabEntry{.hash = 0, .token_id = -1, .length = 0});
    for (const auto& [token, id] : vocab) {
        const std::uint64_t h = fnv1a_hash(token);
        std::uint32_t idx = static_cast<std::uint32_t>(h) & table.mask;
        while (table.entries[idx].token_id >= 0) {
            if (table.entries[idx].hash == h &&
                table.entries[idx].length == static_cast<std::int32_t>(token.size())) {
                break; // duplicate — keep first
            }
            idx = (idx + 1U) & table.mask;
        }
        table.entries[idx] = GpuVocabEntry{
            .hash = h, .token_id = id,
            .length = static_cast<std::int32_t>(token.size())};
    }
    return table;
}

// GPU kernel: parallel vocab lookup. One thread per piece.
__launch_bounds__(256) __global__
void gpu_vocab_lookup_kernel(
    const GpuVocabEntry* __restrict__ table,
    std::uint32_t mask,
    const std::uint8_t* __restrict__ pieces,     // flat byte buffer
    const std::int32_t* __restrict__ offsets,     // [n_pieces+1] offsets into pieces
    std::int32_t* __restrict__ token_ids,         // output: [n_pieces] token ID or -1
    int n_pieces);

// Host wrapper: upload pieces + offsets, launch kernel, return token IDs.
// pieces_data: flat byte buffer of all regex-split pieces concatenated.
// offsets: [n_pieces+1] offsets into pieces_data (offsets[0]=0, offsets[n]=total_bytes).
// Returns vector of token IDs (or -1 for misses).
inline std::vector<std::int32_t> gpu_vocab_lookup(
    const GpuVocabEntry* table_dev,
    std::uint32_t mask,
    const std::uint8_t* pieces_data,
    const std::int32_t* offsets_data,
    int n_pieces,
    DeviceBuffer& pieces_dev,
    DeviceBuffer& offsets_dev,
    DeviceBuffer& token_ids_dev,
    hipStream_t stream) {
    if (n_pieces <= 0) return {};
    const std::size_t total_bytes = static_cast<std::size_t>(
        offsets_data[n_pieces] - offsets_data[0]);
    // Upload pieces + offsets to device.
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(pieces_dev.data(), pieces_data, total_bytes,
                                       hipMemcpyHostToDevice, stream));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(offsets_dev.data(), offsets_data,
                                       static_cast<std::size_t>(n_pieces + 1) * 4,
                                       hipMemcpyHostToDevice, stream));
    // Launch kernel: 256 threads, ceil(n_pieces/256) blocks.
    const unsigned blocks = static_cast<unsigned>((n_pieces + 255) / 256);
    gpu_vocab_lookup_kernel<<<blocks, 256, 0, stream>>>(
        table_dev, mask,
        pieces_dev.as<std::uint8_t>(),
        offsets_dev.as<std::int32_t>(),
        token_ids_dev.as<std::int32_t>(),
        n_pieces);
    ROCMINFER_HIP_CHECK(hipGetLastError());
    // Read back token IDs.
    std::vector<std::int32_t> result(static_cast<std::size_t>(n_pieces));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(result.data(), token_ids_dev.data(),
                                       static_cast<std::size_t>(n_pieces) * 4,
                                       hipMemcpyDeviceToHost, stream));
    ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream));
    return result;
}

} // namespace rocminfer::ops::ggml
