/**
 * @file llru_policy.h
 * @brief Layered Last Recently Used (LLRU) eviction policy.
 *
 * Implements the eviction rule proposed in "Cache Management for Mixture-of-Experts
 * LLMs" (Angelopoulos, Marchal, Obrecht, Simon; arXiv:2509.02408v1, Section 4).
 *
 * Standard LRU evicts the oldest page regardless of its layer. In a layered MoE model,
 * however, a page from the layer that will be visited soon should be kept over an equally
 * old page whose layer was visited long ago. For a cached page p at request time t, LLRU
 * defines:
 *
 *   R(p, t) = floor((t - tau(p, t)) / layers)      (last-round index)
 *   D(p, t) = (tau(p, t) - t) mod layers           (relative layer distance)
 *
 * where `tau(p, t)` is the last request time of p. On a miss, LLRU evicts the page with
 * the largest R, breaking ties by the largest D: pages not requested for the most rounds,
 * and whose layer is farthest ahead in the cyclic layer order, are evicted first.
 */
#pragma once

#include <cstdint>

namespace rocminfer::moe {

/// @brief A cached MoE page (one expert of one layer) and its last request time.
struct LlruPage {
    int layer = -1;              ///< Layer index in [0, layers).
    int expert = -1;             ///< Expert / page index inside the layer.
    std::uint64_t last_request = 0; ///< Request time tau at which it was last used.
};

/// @brief LLRU victim ordering over a shared, layer-mixed cache.
class LlruPolicy {
public:
    /// @param layers Number of layers (ell in the paper); must be >= 1.
    explicit LlruPolicy(int layers);

    /// @brief Number of layers used by this policy.
    [[nodiscard]] int layers() const noexcept { return layers_; }

    /// @brief Last-round index R(p, t) = floor((t - tau) / layers).
    /// @param t Current request time.
    /// @param tau Last request time of the page (t >= tau).
    /// @param layers Number of layers (>= 1).
    [[nodiscard]] static std::uint64_t last_round_index(std::uint64_t t, std::uint64_t tau,
                                                         int layers);

    /// @brief Relative layer distance D(p, t) = (tau - t) mod layers, in [0, layers).
    [[nodiscard]] static int relative_layer_distance(std::uint64_t t, std::uint64_t tau,
                                                      int layers);

    /// @brief Return true when page `a` should be evicted before page `b` at time `t`.
    ///
    /// Larger last-round index wins (is evicted first); ties go to larger relative layer
    /// distance. If both are equal, the older request loses, then the lower layer/expert
    /// id, so the ordering is deterministic.
    [[nodiscard]] bool evict_before(const LlruPage& a, const LlruPage& b,
                                     std::uint64_t t) const;

private:
    int layers_ = 1;
};

} // namespace rocminfer::moe
