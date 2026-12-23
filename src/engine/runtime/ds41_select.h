#pragma once
// Host-side selections for DeepSeek-V4.1 sparse attention: candidate block masks and
// per-row top-k position lists. Shared by the runtime and unit tests.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace rocminfer::engine::ds41_select {

// Blocks of `block_size` positions in a row's visible range: the `keep` blocks with the highest
// max score (lower block first on ties), with the last visible block pinned (as the release's
// derived mask does), setting mask bits in mask_row (zeroed here).
inline void select_candidates(const float* row, int visible, int block_size, int keep,
                              std::uint32_t* mask_row, int words) {
    std::fill(mask_row, mask_row + words, 0u);
    const int blocks = (visible + block_size - 1) / block_size;
    if (blocks <= 0) return;
    std::vector<std::pair<float, int>> maxima;
    maxima.reserve(static_cast<std::size_t>(blocks));
    for (int b = 0; b < blocks; ++b) {
        float mx = -std::numeric_limits<float>::infinity();
        const int j0 = b * block_size;
        const int j1 = std::min(visible, j0 + block_size);
        for (int j = j0; j < j1; ++j) mx = std::max(mx, row[j]);
        if (b == blocks - 1) mx = std::numeric_limits<float>::infinity();
        maxima.emplace_back(mx, b);
    }
    if (static_cast<int>(maxima.size()) > keep) {
        std::partial_sort(maxima.begin(), maxima.begin() + keep, maxima.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        maxima.resize(static_cast<std::size_t>(keep));
    }
    for (const auto& m : maxima) {
        if (m.first != -std::numeric_limits<float>::infinity() && !std::isnan(m.first))
            mask_row[m.second >> 5] |= (1u << (m.second & 31));
    }
}

// The k highest selectable finite scores among visible positions allowed by mask_row (when
// non-null), ties lower position first; outputs positions in ascending order and -1 past the
// count; returns the count. Requires out capacity k.
inline int select_topk(const float* row, int visible, int k, const std::uint32_t* mask_row,
                       int block_size, std::int32_t* out) {
    std::vector<std::pair<float, int>> candidates;
    candidates.reserve(static_cast<std::size_t>(std::max(0, visible)));
    for (int j = 0; j < visible; ++j) {
        if (mask_row != nullptr) {
            const int b = j / block_size;
            if (((mask_row[b >> 5] >> (b & 31)) & 1u) == 0u) continue;
        }
        const float sc = row[j];
        if (std::isnan(sc) || sc == -std::numeric_limits<float>::infinity()) continue;
        candidates.emplace_back(sc, j);
    }
    if (static_cast<int>(candidates.size()) > k) {
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        candidates.resize(static_cast<std::size_t>(k));
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });
    const int count = static_cast<int>(candidates.size());
    for (int i = 0; i < k; ++i)
        out[i] = i < count ? candidates[static_cast<std::size_t>(i)].second : -1;
    return count;
}

} // namespace rocminfer::engine::ds41_select
