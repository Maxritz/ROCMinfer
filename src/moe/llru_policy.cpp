#include "moe/llru_policy.h"

#include <stdexcept>

namespace rocminfer::moe {

LlruPolicy::LlruPolicy(int layers) : layers_(layers) {
    if (layers_ < 1) throw std::invalid_argument("LlruPolicy: layers must be >= 1");
}

std::uint64_t LlruPolicy::last_round_index(std::uint64_t t, std::uint64_t tau, int layers) {
    if (layers <= 0) throw std::invalid_argument("LlruPolicy: layers must be >= 1");
    if (t < tau) return 0;
    return (t - tau) / static_cast<std::uint64_t>(layers);
}

int LlruPolicy::relative_layer_distance(std::uint64_t t, std::uint64_t tau, int layers) {
    if (layers <= 0) throw std::invalid_argument("LlruPolicy: layers must be >= 1");
    const std::int64_t l = layers;
    std::int64_t d = static_cast<std::int64_t>(tau % static_cast<std::uint64_t>(l)) -
                      static_cast<std::int64_t>(t % static_cast<std::uint64_t>(l));
    if (d < 0) d += l;
    return static_cast<int>(d);
}

bool LlruPolicy::evict_before(const LlruPage& a, const LlruPage& b, std::uint64_t t) const {
    const std::uint64_t ra = last_round_index(t, a.last_request, layers_);
    const std::uint64_t rb = last_round_index(t, b.last_request, layers_);
    if (ra != rb) return ra > rb;
    const int da = relative_layer_distance(t, a.last_request, layers_);
    const int db = relative_layer_distance(t, b.last_request, layers_);
    if (da != db) return da > db;
    if (a.last_request != b.last_request) return a.last_request < b.last_request;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
}

} // namespace rocminfer::moe
