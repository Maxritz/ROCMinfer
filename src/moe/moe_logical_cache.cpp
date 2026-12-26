#include "moe/moe_logical_cache.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rocminfer::moe {

LogicalExpertCache::LogicalExpertCache(int layers, int experts, int n_max)
    : layers_(layers), experts_(experts), n_max_(n_max) {
    if (layers_ <= 0 || experts_ <= 0 || n_max_ <= 0)
        throw std::invalid_argument("LogicalExpertCache: invalid geometry");
    if (n_max_ > experts_) n_max_ = experts_;
    ids_.assign(static_cast<std::size_t>(layers_), {});
    count_.assign(static_cast<std::size_t>(layers_), 0);
}

void LogicalExpertCache::reset_token() {
    for (auto& row : ids_) row.clear();
    std::fill(count_.begin(), count_.end(), 0);
}

void LogicalExpertCache::select_top_n(const float* scores, int count, int n,
                                      std::vector<int>& out) {
    out.clear();
    if (!scores || count <= 0 || n <= 0) return;
    n = std::min(n, count);
    struct Scored {
        float score;
        int expert;
    };
    std::vector<Scored> best;
    best.reserve(static_cast<std::size_t>(n));
    for (int e = 0; e < count; ++e) {
        const float score = scores[e];
        if (std::isnan(score)) continue;
        Scored candidate{score, e};
        auto pos = std::lower_bound(
            best.begin(), best.end(), candidate,
            [](const Scored& a, const Scored& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.expert < b.expert;
            });
        if (static_cast<int>(best.size()) < n) {
            best.insert(pos, candidate);
        } else if (pos != best.end()) {
            best.insert(pos, candidate);
            best.pop_back();
        }
    }
    out.reserve(best.size());
    for (const auto& item : best) out.push_back(item.expert);
}

void LogicalExpertCache::advance(int layer, const float* scores, int count) {
    if (layer < 0 || layer >= layers_)
        throw std::out_of_range("LogicalExpertCache: layer out of range");
    if (!scores || count != experts_)
        throw std::invalid_argument("LogicalExpertCache: score vector size mismatch");
    std::vector<int> picked;
    select_top_n(scores, count, n_max_, picked);
    std::sort(picked.begin(), picked.end());
    auto& row = ids_[static_cast<std::size_t>(layer)];
    row.clear();
    row.reserve(picked.size());
    for (int e : picked) row.push_back(static_cast<std::uint16_t>(e));
    count_[static_cast<std::size_t>(layer)] = static_cast<std::uint16_t>(row.size());
}

bool LogicalExpertCache::contains(int layer, int expert) const {
    if (layer < 0 || layer >= layers_ || expert < 0 || expert >= experts_) return false;
    const auto& row = ids_[static_cast<std::size_t>(layer)];
    const auto it = std::lower_bound(row.begin(), row.end(),
                                     static_cast<std::uint16_t>(expert));
    return it != row.end() && static_cast<int>(*it) == expert;
}

const std::vector<std::uint16_t>& LogicalExpertCache::ids(int layer) const {
    if (layer < 0 || layer >= layers_)
        throw std::out_of_range("LogicalExpertCache: layer out of range");
    return ids_[static_cast<std::size_t>(layer)];
}

int LogicalExpertCache::count(int layer) const {
    if (layer < 0 || layer >= layers_)
        throw std::out_of_range("LogicalExpertCache: layer out of range");
    return static_cast<int>(count_[static_cast<std::size_t>(layer)]);
}

float LogicalExpertCache::router_bias(int layer, int expert, float beta) const {
    return contains(layer, expert) ? beta : 0.0f;
}

} // namespace rocminfer::moe
