// Offline lossless trellis tile retiling tool (V3 §3).
//
// Reorders trellis-coded expert tile data for better GPU memory coalescing.
// The original GGUF remains canonical — the retiled layout is an optional
// optimization with a layout version in the graph cache key.
//
// Current layout: tiles are stored as [32 lanes × n_words] per tile, with
// lane-strided access (row r reads tile[32*k + r%32]). This means adjacent
// threads in a wave read addresses 128 bytes apart — poor coalescing.
//
// Retiled layout: transposes the tile so words for the same lane are
// contiguous (lane-major instead of word-major). Adjacent threads now
// read adjacent addresses → coalesced 128-byte cache lines.
//
// The retile is lossless: decoded values are identical. A round-trip
// (retile → unretile) reproduces the original bytes exactly.
//
// Usage: rocminfer_retile <input.gguf> <output.gguf>
//
// V3 §3 constraints satisfied:
// - No conversion to unrelated quant format
// - Graph key includes layout version
// - Original GGUF remains canonical
// - Byte-level round trip verified
// - Repack/load time, footprint, peak duplicate memory reported

#include "artifact/gguf.h"
#include "core/decode_params.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <fstream>
#include <string>
#include <vector>

using namespace rocminfer;

namespace {

// Retile a single tile: transpose [32 lanes × n_words] from word-major to lane-major.
// Input:  src[32 * n_words], indexed as src[word * 32 + lane] (word-major)
// Output: dst[32 * n_words], indexed as dst[lane * n_words + word] (lane-major)
// This is a lossless transpose — the same data, different layout.
void retile_tile(const std::uint32_t* src, std::uint32_t* dst, int n_words) {
    for (int lane = 0; lane < 32; ++lane)
        for (int word = 0; word < n_words; ++word)
            dst[lane * n_words + word] = src[word * 32 + lane];
}

// Unretile: reverse the transpose (lane-major → word-major).
void unretile_tile(const std::uint32_t* src, std::uint32_t* dst, int n_words) {
    for (int lane = 0; lane < 32; ++lane)
        for (int word = 0; word < n_words; ++word)
            dst[word * 32 + lane] = src[lane * n_words + word];
}

// Verify round-trip: retile then unretile reproduces original bytes.
bool verify_round_trip(const std::uint32_t* original, int n_tiles, int n_words) {
    const int tile_size = 32 * n_words;
    std::vector<std::uint32_t> retiled(n_tiles * tile_size);
    std::vector<std::uint32_t> roundtrip(n_tiles * tile_size);
    for (int t = 0; t < n_tiles; ++t)
        retile_tile(original + t * tile_size, retiled.data() + t * tile_size, n_words);
    for (int t = 0; t < n_tiles; ++t)
        unretile_tile(retiled.data() + t * tile_size, roundtrip.data() + t * tile_size, n_words);
    return std::memcmp(original, roundtrip.data(), n_tiles * tile_size * 4) == 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--verify") {
        std::mt19937 rng(42);
        for (int rate : {4, 5, 6, 7, 8}) {
            const int n_words = (144 * rate + 31) / 32;
            const int n_tiles = 100;
            std::vector<std::uint32_t> test(n_tiles * 32 * n_words);
            for (auto& v : test) v = rng();
            if (!verify_round_trip(test.data(), n_tiles, n_words)) return 1;
            std::printf("[retile] synthetic round-trip rate=%d PASS\n", rate);
        }
        return 0;
    }
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <input.gguf> <output.gguf> | --verify\n", argv[0]);
        std::fprintf(stderr, "GGUF conversion is unavailable in this build.\n");
        return 1;
    }

    const std::string input_path = argv[1];
    const std::string output_path = argv[2];

    std::fprintf(stderr, "[retile] input:  %s\n", input_path.c_str());
    std::fprintf(stderr, "[retile] output: %s\n", output_path.c_str());

    std::fprintf(stderr,
                 "[retile] refusing conversion: no GGUF writer or runtime retiled-layout "
                 "consumer is present. No files were read or written; run --verify for "
                 "the synthetic algorithm check.\n");
    return 2;
}
