#include "moe/expert_layout.h"
#include "moe/expert_residency.h"
#include "moe/llru_policy.h"
#include "moe/moe_group_plan.h"
#include "moe/moe_grouped_exec.h"
#include "moe/moe_logical_cache.h"
#include "moe/moe_prefill_driver.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <vector>

// Always-active check: the default CMake build is Release (NDEBUG), so the original
// assert() checks - including calls with side effects such as cache.acquire() - were
// compiled away entirely. Never use assert() in a test, and never put a tested
// operation inside the assertion expression.
static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                   \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            ++g_failures;                                                                 \
        }                                                                                  \
    } while (0)

using rocminfer::moe::ExpertLayerLayout;
using rocminfer::moe::ExpertResidency;
using rocminfer::moe::GroupedRoute;
using rocminfer::moe::LogicalExpertCache;

static void test_layout_three_plane() {
    rocminfer::artifact::GgufTensor gate;
    gate.name = "blk.0.ffn_gate_exps.weight";
    gate.type = 12; // arbitrary stored type; layout only needs byte geometry
    gate.nbytes = 4ull * 1000ull;
    gate.file_offset = 1000;
    gate.part = 0;
    rocminfer::artifact::GgufTensor up = gate;
    up.name = "blk.0.ffn_up_exps.weight";
    up.nbytes = 4ull * 1200ull;
    rocminfer::artifact::GgufTensor down = gate;
    down.name = "blk.0.ffn_down_exps.weight";
    down.nbytes = 4ull * 1800ull;

    const auto layout = rocminfer::moe::make_expert_layout(0, 4, false, &gate, &up, &down);
    CHECK(layout.planes == 3);
    CHECK(layout.experts == 4);
    CHECK(layout.plane[0].slice_bytes == 1000);
    CHECK(layout.plane[1].slice_bytes == 1200);
    CHECK(layout.plane[2].slice_bytes == 1800);
    CHECK(layout.slot_offset[0] == 0);
    CHECK(layout.slot_offset[1] == 1024); // 1000 aligned to 64
    CHECK(layout.slot_offset[2] == 2240); // 1024 + 1200 = 2224 -> 2240
    CHECK(layout.slot_bytes == 4096);     // 2240 + 1800 = 4040 -> 4096
}

static void test_layout_two_bank() {
    rocminfer::artifact::GgufTensor gate_up;
    gate_up.nbytes = 8ull * 2048ull;
    rocminfer::artifact::GgufTensor down;
    down.nbytes = 8ull * 1024ull;
    const auto layout = rocminfer::moe::make_expert_layout(1, 8, true, &gate_up, nullptr, &down);
    CHECK(layout.planes == 2);
    CHECK(layout.plane[0].slice_bytes == 2048);
    CHECK(layout.plane[1].slice_bytes == 1024);
    CHECK(layout.slot_offset[1] == 2048);
    CHECK(layout.slot_bytes == 4096);
}

static void test_residency_active_set_and_policy() {
    ExpertResidency cache(2, {4, 4}, {2, 2});

    // Fill layer 0's two slots.
    CHECK(cache.acquire(0, 0) == 0);
    CHECK(cache.acquire(0, 1) == 1);
    cache.note_use(0, 0, 10.0);
    cache.note_use(0, 1, 1.0);

    // Both residents are in the current active set. A miss for another expert must not
    // evict an unconsumed active expert, even though expert 1 is colder.
    const int active[] = {0, 1};
    cache.begin_layer_pass(0, active, 2);
    CHECK(cache.acquire(0, 2) == -1);
    CHECK(cache.slot_of(0, 0) == 0);
    CHECK(cache.slot_of(0, 1) == 1);
    CHECK(cache.stats().active_set_protected_skips > 0);

    // Consuming expert 1 releases its slot to the current pass.
    cache.consume(0, 1);
    CHECK(cache.acquire(0, 2) == 1);
    CHECK(cache.slot_of(0, 1) == -1);
    CHECK(cache.slot_of(0, 2) == 1);

    // A pin protects expert 0; the next miss evicts the unpinned/consumed expert 2.
    cache.pin(0, 0);
    CHECK(cache.acquire(0, 3) == 1);
    CHECK(cache.slot_of(0, 0) == 0);
    CHECK(cache.slot_of(0, 2) == -1);
    CHECK(cache.slot_of(0, 3) == 1);
    cache.unpin(0, 0);

    // A protected profile expert is not evicted while an unpinned slot exists.
    cache.set_protected(0, 0, true);
    CHECK(cache.acquire(0, 2) == 1);
    CHECK(cache.slot_of(0, 0) == 0);
    CHECK(cache.slot_of(0, 3) == -1);
    CHECK(cache.stats().evictions > 0);

    // Heat decay changes which unpinned resident is preferred.
    cache.set_protected(0, 0, false);
    cache.begin_layer_pass(1, nullptr, 0);
    CHECK(cache.acquire(1, 0) == 0);
    CHECK(cache.acquire(1, 1) == 1);
    cache.note_use(1, 0, 5.0);
    cache.note_use(1, 1, 2.0);
    cache.decay(0.5);
    CHECK(cache.acquire(1, 2) == 1); // lower heat expert 1 evicted
    CHECK(cache.slot_of(1, 0) == 0);
}

static void test_residency_per_layer_quota() {
    ExpertResidency cache(2, {2, 2}, {1, 1});
    CHECK(cache.acquire(0, 0) == 0);
    CHECK(cache.acquire(1, 0) == 0);
    CHECK(cache.slot_of(0, 0) == 0);
    CHECK(cache.slot_of(1, 0) == 0);
    CHECK(cache.acquire(0, 1) == 0);
    CHECK(cache.slot_of(0, 0) == -1);
    CHECK(cache.slot_of(0, 1) == 0);
    CHECK(cache.slot_of(1, 0) == 0);
}

static void test_llru_policy() {
    using rocminfer::moe::LlruPage;
    using rocminfer::moe::LlruPolicy;
    LlruPolicy policy(4);

    // At t=3 (requesting layer 3), pages from layers 0,1,2 were last used at 0,1,2.
    // All have R=0; D = 1,2,3, so LLRU evicts layer 2 (farthest ahead), not the oldest
    // page (layer 0) which plain LRU would evict.
    const LlruPage p0{0, 0, 0}, p1{1, 0, 1}, p2{2, 0, 2};
    CHECK(LlruPolicy::last_round_index(3, 0, 4) == 0);
    CHECK(LlruPolicy::relative_layer_distance(3, 0, 4) == 1);
    CHECK(LlruPolicy::relative_layer_distance(3, 1, 4) == 2);
    CHECK(LlruPolicy::relative_layer_distance(3, 2, 4) == 3);
    CHECK(policy.evict_before(p2, p0, 3));
    CHECK(policy.evict_before(p2, p1, 3));
    CHECK(!policy.evict_before(p0, p2, 3));

    // Last-round index dominates relative layer distance.
    CHECK(LlruPolicy::last_round_index(9, 0, 4) == 2);
    CHECK(LlruPolicy::last_round_index(9, 8, 4) == 0);
    CHECK(policy.evict_before(LlruPage{0, 0, 0}, LlruPage{3, 0, 8}, 9));

    // Simulate the cyclic 4-layer / capacity-3 trace: LLRU gets 3 hits, plain LRU gets 0.
    auto simulate = [&](bool use_llru) {
        std::vector<LlruPage> cache;
        int hits = 0;
        for (int t = 0; t < 8; ++t) {
            const int layer = t % 4;
            auto it = std::find_if(cache.begin(), cache.end(),
                                    [&](const LlruPage& p) { return p.layer == layer; });
            if (it != cache.end()) {
                ++hits;
                it->last_request = static_cast<std::uint64_t>(t);
                continue;
            }
            if (cache.size() < 3) {
                cache.push_back(LlruPage{layer, 0, static_cast<std::uint64_t>(t)});
                continue;
            }
            std::size_t victim = 0;
            for (std::size_t i = 1; i < cache.size(); ++i) {
                const bool before =
                    use_llru
                        ? policy.evict_before(cache[i], cache[victim],
                                               static_cast<std::uint64_t>(t))
                        : (cache[i].last_request < cache[victim].last_request);
                if (before) victim = i;
            }
            cache[victim] = LlruPage{layer, 0, static_cast<std::uint64_t>(t)};
        }
        return hits;
    };
    const int lru_hits = simulate(false);
    const int llru_hits = simulate(true);
    CHECK(lru_hits == 0);
    CHECK(llru_hits == 3);
}

static void test_grouped_route_and_windows() {
    // 3 tokens, top-2, 5 experts:
    // t0: [2,0], t1: [0,4], t2: [2,4]
    const int ids[] = {2, 0, 0, 4, 2, 4};
    const GroupedRoute route = rocminfer::moe::build_grouped_route(ids, 3, 2, 5);
    CHECK(route.active_experts.size() == 3);
    CHECK((route.active_experts == std::vector<int>{0, 2, 4}));
    CHECK(route.counts[0] == 2 && route.counts[2] == 2 && route.counts[4] == 2);
    CHECK(route.offsets[0] == 0 && route.offsets[1] == 2 && route.offsets[2] == 2);
    CHECK(route.offsets[3] == 4 && route.offsets[4] == 4 && route.offsets[5] == 6);
    // Expert-major rows: expert 0 gets t0,t1; expert 2 gets t0,t2; expert 4 gets t1,t2.
    CHECK((std::vector<int>(route.token_rows.begin(), route.token_rows.end()) ==
            std::vector<int>{0, 1, 0, 2, 1, 2}));
    CHECK(route.route_slot[0] == 2); // t0,j0 -> expert 2 group slot (first expert-2 route)
    CHECK(route.route_slot[1] == 0); // t0,j1 -> expert 0 group slot (first expert-0 route)
    CHECK(route.route_slot[2] == 1); // t1,j0 -> expert 0 group slot (second expert-0 route)

    // Window planner: quota 2, dynamic 1, resident mask only expert 2.
    std::vector<std::uint8_t> resident(5, 0);
    resident[2] = 1;
    const auto windows = rocminfer::moe::plan_active_windows(route, 2, 1, &resident);
    CHECK(windows.size() == 2);
    CHECK((windows[0].experts == std::vector<int>{0, 2})); // resident 2 + missing 0
    CHECK((windows[1].experts == std::vector<int>{4}));
    int total = 0;
    for (const auto& w : windows) total += static_cast<int>(w.experts.size());
    CHECK(total == 3);

    const auto plan = rocminfer::moe::make_macro_chunk_plan(3864, 4096, 1024);
    CHECK(plan.chunks == 1);
    CHECK(plan.macro_tokens == 3864);
    CHECK(plan.sub_chunks_per_macro == 4);
    const auto plan2 = rocminfer::moe::make_macro_chunk_plan(5000, 4096, 1024);
    CHECK(plan2.chunks == 2);
    CHECK(plan2.macro_tokens == 4096);
}

static void test_compact_active_set() {
    using rocminfer::moe::build_compact_active_set;
    // 6 experts, active 1 (3 routes), 3 (1 route), 5 (2 routes); offsets from prefix sums.
    const int counts[] = {0, 3, 0, 1, 0, 2};
    const int offsets[] = {0, 0, 3, 3, 4, 4};
    const auto set = build_compact_active_set(counts, offsets, 6);
    CHECK((set.expert_ids == std::vector<int>{1, 3, 5}));
    CHECK((set.counts == std::vector<int>{3, 1, 2}));
    CHECK((set.slot_offsets == std::vector<int>{0, 3, 4}));
    CHECK(set.total_routes == 6);
    CHECK(set.max_count == 3);

    // Null offsets falls back to prefix sums of counts.
    const auto prefix = build_compact_active_set(counts, nullptr, 6);
    CHECK((prefix.slot_offsets == std::vector<int>{0, 3, 4}));

    // max_active truncates the compact list but keeps empty entries out.
    const auto capped = build_compact_active_set(counts, offsets, 6, 2);
    CHECK((capped.expert_ids == std::vector<int>{1, 3}));
    CHECK(capped.total_routes == 4);

    // All-zero counts produce an empty list.
    const int zeros[] = {0, 0, 0, 0, 0, 0};
    const auto empty = build_compact_active_set(zeros, nullptr, 6);
    CHECK(empty.expert_ids.empty());
    CHECK(empty.total_routes == 0);
    CHECK(empty.max_count == 0);
}

static void test_prefill_driver() {
    using rocminfer::moe::GroupedRoute;
    using rocminfer::moe::MoePrefillDriver;
    MoePrefillDriver::Config cfg;
    cfg.hidden = 64;
    cfg.experts = 5;
    cfg.topk = 2;
    cfg.macro_limit = 4;
    cfg.sub_chunk = 2;
    MoePrefillDriver driver(cfg);
    CHECK(driver.residual_bytes(3) == 3u * 64u * sizeof(float));

    // 3 prompt tokens: one macro-chunk of 3 tokens, attention split into sub-chunks of
    // 2 and 1 tokens. Routes per token: t0=[2,0], t1=[0,4], t2=[2,4].
    const int route_ids[] = {2, 0, 0, 4, 2, 4};
    std::vector<std::pair<int, int>> attention_calls;
    int route_calls = 0;
    int routed_calls = 0;
    int shared_calls = 0;
    std::vector<int> routed_active;
    std::vector<int> routed_counts;
    MoePrefillDriver::Callbacks cb;
    cb.attention = [&](int tok0, int count) {
        attention_calls.emplace_back(tok0, count);
        return true;
    };
    cb.route = [&](std::vector<int>& out) {
        ++route_calls;
        out.assign(std::begin(route_ids), std::end(route_ids));
        return true;
    };
    cb.routed_experts = [&](const GroupedRoute& route) {
        ++routed_calls;
        routed_active = route.active_experts;
        routed_counts = route.counts;
        CHECK(route.token_rows.size() == 6);
        return true;
    };
    cb.shared_and_post = [&](int tokens) {
        ++shared_calls;
        CHECK(tokens == 3);
        return true;
    };

    MoePrefillDriver::Result res;
    CHECK(driver.run(3, 2, cb, res)); // 2 layers
    CHECK(!res.fallback);
    CHECK(res.tokens == 3);
    CHECK(res.sub_chunks == 2);
    CHECK(res.layers == 2);
    CHECK(res.route_plans == 2);
    CHECK(res.active_experts == 6); // 3 active experts per layer x 2 layers
    CHECK(route_calls == 2);
    CHECK(routed_calls == 2);
    CHECK(shared_calls == 2);
    CHECK((routed_active == std::vector<int>{0, 2, 4}));
    CHECK(routed_counts[0] == 2 && routed_counts[2] == 2 && routed_counts[4] == 2);
    CHECK(attention_calls.size() == 4);
    CHECK(attention_calls[0].first == 0 && attention_calls[0].second == 2);
    CHECK(attention_calls[1].first == 2 && attention_calls[1].second == 1);
    CHECK(attention_calls[2].first == 0 && attention_calls[2].second == 2);

    // A rejected callback aborts with a reason and reports fallback to the caller.
    MoePrefillDriver::Callbacks reject = cb;
    reject.routed_experts = [&](const GroupedRoute&) { return false; };
    MoePrefillDriver::Result fres;
    CHECK(!driver.run(3, 2, reject, fres));
    CHECK(fres.fallback);
    CHECK(std::string(fres.fallback_reason) == "routed experts rejected");
    CHECK(fres.route_plans == 1); // aborted in the first layer
}

int main() {
    test_layout_three_plane();
    test_layout_two_bank();
    test_residency_active_set_and_policy();
    test_residency_per_layer_quota();
    test_llru_policy();
    test_grouped_route_and_windows();
    test_compact_active_set();
    test_prefill_driver();
    if (g_failures != 0) {
        std::fprintf(stderr, "moe_streaming: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::cout << "moe_streaming: all checks passed\n";
    return 0;
}
