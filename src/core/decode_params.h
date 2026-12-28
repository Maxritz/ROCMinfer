#pragma once

// V3 §1.1: Consolidated dynamic device parameter block.
//
// Carries all per-request dynamic parameters in one device buffer so that:
// 1. H2D transfers are consolidated (one memcpy instead of many scattered ones).
// 2. HIP graph capture replay sees fresh values through a stable memory address.
// 3. The parameter update is explicit and atomic — no partial state visible to kernels.
//
// Layout (32 bytes, 8 int32 slots, cache-line aligned):
//   [0] token_id         — current input token for decode
//   [1] position         — absolute position of current token
//   [2] seq_len          — valid sequence length (context filled so far)
//   [3] valid_vocab      — public token count for argmax clamping
//   [4] rng_counter      — sampling RNG counter (advances per sample)
//   [5] next_token_id    — argmax output (written by argmax kernel)
//   [6] chunk_size       — active chunk token count (1 for decode)
//   [7] reserved         — padding to 32 bytes

#include <cstdint>
#include <cstring>

namespace rocminfer {

struct DecodeParams {
    std::int32_t token_id = 0;
    std::int32_t position = 0;
    std::int32_t seq_len = 0;
    std::int32_t valid_vocab = 0;
    std::int32_t rng_counter = 0;
    std::int32_t next_token_id = 0;
    std::int32_t chunk_size = 1;
    std::int32_t reserved = 0;

    static constexpr std::size_t byte_size = 32;

    // Pack into a raw byte buffer for a single H2D memcpy.
    void pack(std::int32_t* dst) const {
        dst[0] = token_id;
        dst[1] = position;
        dst[2] = seq_len;
        dst[3] = valid_vocab;
        dst[4] = rng_counter;
        dst[5] = next_token_id;
        dst[6] = chunk_size;
        dst[7] = reserved;
    }
};

} // namespace rocminfer
