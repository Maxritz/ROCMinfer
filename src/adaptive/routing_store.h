#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rocminfer::adaptive {

// Compact, bounded routing profile shared by the JSON hot-expert dataset and
// the central MDBX store. JSON carries only the top-N hot experts per layer;
// MDBX carries fixed-size per-layer count rows plus the hot/slot indexes.
struct RoutingProfile {
    static constexpr int kMaxLayers = 160;
    static constexpr int kMaxExperts = 512;
    static constexpr int kMaxTopN = 128;
    static constexpr int kDefaultTopN = 64;
    static constexpr int kNumTimeBuckets = 12;
    static constexpr int kBucketTopN = 16;

    // Session-age buckets (seconds): <1m, <2m, <5m, <10m, <15m, <30m, <40m, <45m, <50m, <55m, <60m, >=60m
    static constexpr std::array<int, kNumTimeBuckets> kBucketThresholdsSec = {
        60, 120, 300, 600, 900, 1800, 2400, 2700, 3000, 3300, 3600,
        std::numeric_limits<int>::max()};
    static constexpr std::array<const char*, kNumTimeBuckets> kBucketLabels = {
        "lt_1m", "lt_2m", "lt_5m", "lt_10m", "lt_15m", "lt_30m",
        "lt_40m", "lt_45m", "lt_50m", "lt_55m", "lt_60m", "ge_60m"};

    static int time_bucket_for_seconds(double elapsed_s) noexcept {
        for (int i = 0; i < kNumTimeBuckets - 1; ++i) {
            if (elapsed_s < double(kBucketThresholdsSec[static_cast<std::size_t>(i)])) return i;
        }
        return kNumTimeBuckets - 1;
    }

    struct TimeBucketSection {
        std::uint64_t runs = 0;
        std::uint64_t routed_calls = 0;
        double total_seconds = 0.0;
        std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> prefill_hot;
        std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> decode_hot;
    };

    std::uint64_t schema = 2;
    std::string fingerprint;
    std::string arch;
    std::string purpose = "chat";
    std::string model; // display basename only (never a full path)
    int layers = 0;
    int experts = 0;
    int top_k = 0;
    int top_n = kDefaultTopN;
    std::uint64_t generation = 0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double reward = 0.0;
    std::string json_hash;

    // [layer][expert] route counts. "counts" is the combined/prefill+decode
    // total used for residency; "decode_counts" is the decode-only split.
    std::vector<std::vector<std::uint32_t>> counts;
    std::vector<std::vector<std::uint32_t>> decode_counts;

    // Derived compact hot lists: per layer, sorted by (count desc, expert asc),
    // truncated to top_n. Exported to JSON and indexed in MDBX.
    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> counts_hot;
    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> decode_hot;

    // Derived preferred residency/shuffle order per layer (all experts sorted
    // hot-first). Stored in MDBX's slot_order table.
    std::vector<std::vector<std::uint16_t>> slot_order;
    std::vector<std::vector<std::uint16_t>> decode_slot_order;

    // Duration-bucketed routing sections so short runs only update lt_1m and never
    // overwrite or decay longer-session buckets, plus consolidated common hot experts.
    std::array<TimeBucketSection, kNumTimeBuckets> time_buckets{};
    int populated_buckets = 0;
    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> common_hot;

    bool has_routing() const;
    bool has_decode() const;
    void resize_rows();
};

class RoutingStore {
public:
    // Hard caps: the compact JSON dataset must stay tiny and MDBX must stay
    // bounded. Exceeding either is an error, never an invitation to grow.
    static constexpr std::uint64_t kMaxJsonBytes = 1ull << 20; // 1 MiB
    static constexpr std::uint64_t kMaxMdbxBytes = 8ull << 20; // 8 MiB

    // Derive hot lists and slot order from counts/decode_counts.
    static void derive(RoutingProfile& profile);

    // Compact JSON dataset (top-N hot experts + meta/perf).
    static bool import_json(const std::string& path, RoutingProfile& out,
                            std::string* err = nullptr);
    static bool export_json(const std::string& path, RoutingProfile& profile,
                            std::string* err = nullptr);

    // Central MDBX store: meta, route_counts, route_decode, hot_experts,
    // slot_order. Fixed keys, small bounded geometry.
    static bool load_mdbx(const std::string& path, RoutingProfile& out,
                          std::string* err = nullptr);
    static bool save_mdbx(const std::string& path, RoutingProfile& profile,
                          std::string* err = nullptr);

    // Unified access: prefer the MDBX store; rebuild/import it from JSON when
    // missing, stale, or corrupt. Never duplicates the JSON document in MDBX.
    static bool load(const std::string& json_path, const std::string& mdbx_path,
                     RoutingProfile& out, std::string* err = nullptr);
    static bool save(const std::string& json_path, const std::string& mdbx_path,
                     RoutingProfile& profile, std::string* err = nullptr);
};

} // namespace rocminfer::adaptive
