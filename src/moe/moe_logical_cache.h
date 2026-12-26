#pragma once

#include <cstdint>
#include <vector>

namespace rocminfer::moe {

// Deterministic logical expert cache L from the PSR / Expert Cache v0.1 design.
// The contents of L are a pure function of (layer, score vector, n_max):
//   - top-n by score descending,
//   - ties by lower expert id,
//   - stored in ascending expert-id order.
// No I/O state, hit/miss counter, thread count, wall clock or residency may enter
// advance(). This is the property that makes cached/paged and resident runs comparable.
//
// In this engine routing remains exact top-k (bias beta = 0). L is used only to order and
// limit host/prefill prefetch hints; it must never replace the router's selected experts.
class LogicalExpertCache {
public:
    LogicalExpertCache(int layers, int experts, int n_max);

    [[nodiscard]] int layers() const noexcept { return layers_; }
    [[nodiscard]] int experts() const noexcept { return experts_; }
    [[nodiscard]] int n_max() const noexcept { return n_max_; }

    void reset_token();

    // Fills L[layer] with the top-n_max entries of scores[0..count), tie lower id.
    // The stored ids are ascending; count must equal experts().
    void advance(int layer, const float* scores, int count);

    [[nodiscard]] bool contains(int layer, int expert) const;
    [[nodiscard]] const std::vector<std::uint16_t>& ids(int layer) const;
    [[nodiscard]] int count(int layer) const;

    // Optional model-config bias term from the PSR design. Keep beta = 0 for exact routing.
    [[nodiscard]] float router_bias(int layer, int expert, float beta) const;

    // Pure deterministic top-n selection; ties resolve to lower expert id.
    static void select_top_n(const float* scores, int count, int n, std::vector<int>& out);

private:
    int layers_ = 0;
    int experts_ = 0;
    int n_max_ = 0;
    std::vector<std::vector<std::uint16_t>> ids_;
    std::vector<std::uint16_t> count_;
};

} // namespace rocminfer::moe
