#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "adaptive/routing_store.h"

#include "mdbx.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rocminfer::adaptive {
namespace {

namespace fs = std::filesystem;

constexpr const char* kSchema = "2";
constexpr const char* kDbMeta = "meta";
constexpr const char* kDbCounts = "route_counts";
constexpr const char* kDbDecode = "route_decode";
constexpr const char* kDbHot = "hot_experts";
constexpr const char* kDbSlot = "slot_order";
constexpr const char* kDbBuckets = "time_buckets";

std::uint64_t fnv1a64(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex64(std::uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

void put_u32_le(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}

std::uint32_t get_u32_le(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

void put_u16_le(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

std::uint16_t get_u16_le(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8);
}

std::string bounded_basename(const std::string& value) {
    std::string base = value;
    try {
        base = fs::path(value).filename().string();
    } catch (...) {
    }
    if (base.empty()) base = value;
    if (base.size() > 128) base.resize(128);
    return base;
}

struct MdbxEnvGuard {
    MDBX_env* env = nullptr;
    ~MdbxEnvGuard() {
        if (env) mdbx_env_close(env);
    }
};

bool open_env(MdbxEnvGuard& guard, const std::string& path, bool readonly) {
    if (mdbx_env_create(&guard.env) != 0) return false;
    if (mdbx_env_set_maxdbs(guard.env, 16) != 0) return false;
    if (!readonly) {
        // 256 KiB lower / 512 KiB current / 8 MiB hard upper. The store is tiny
        // (fixed rows, no JSON blobs), so it must never grow past the cap.
        (void)mdbx_env_set_geometry(guard.env, 512 * 1024, 1024 * 1024,
                                    8 * 1024 * 1024, 512 * 1024, 2 * 1024 * 1024, -1);
    }
    const MDBX_env_flags_t flags =
        readonly ? static_cast<MDBX_env_flags_t>(MDBX_RDONLY)
                 : static_cast<MDBX_env_flags_t>(0);
    if (mdbx_env_open(guard.env, path.c_str(), flags, 0644) != 0) {
        mdbx_env_close(guard.env);
        guard.env = nullptr;
        return false;
    }
    return true;
}

bool db_put(MDBX_txn* txn, MDBX_dbi dbi, const void* key, std::size_t key_len,
            const void* val, std::size_t val_len) {
    MDBX_val k{const_cast<void*>(key), key_len};
    MDBX_val v{const_cast<void*>(val), val_len};
    return mdbx_put(txn, dbi, &k, &v, static_cast<MDBX_put_flags_t>(0)) == 0;
}

bool db_put_str(MDBX_txn* txn, MDBX_dbi dbi, const char* key, const std::string& value) {
    return db_put(txn, dbi, key, std::strlen(key), value.data(), value.size());
}

bool db_get_str(MDBX_txn* txn, MDBX_dbi dbi, const char* key, std::string& out) {
    MDBX_val k{const_cast<char*>(key), std::strlen(key)};
    MDBX_val v{nullptr, 0};
    if (mdbx_get(txn, dbi, &k, &v) != 0 || !v.iov_base) return false;
    out.assign(static_cast<const char*>(v.iov_base), v.iov_len);
    return true;
}

bool parse_u64(const std::string& s, std::uint64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<std::uint64_t>(v);
    return true;
}

bool parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

std::uint64_t directory_bytes(const std::string& path) {
    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec) || ec) return 0;
    if (!fs::is_directory(p, ec) || ec) {
        const auto sz = fs::file_size(p, ec);
        return ec ? 0 : static_cast<std::uint64_t>(sz);
    }
    std::uint64_t total = 0;
    for (const auto& entry : fs::recursive_directory_iterator(p, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        const auto sz = entry.file_size(ec);
        if (!ec) total += static_cast<std::uint64_t>(sz);
    }
    return total;
}

bool read_small_file(const std::string& path, std::string& out, std::size_t max_bytes,
                     std::string* err) {
    std::error_code ec;
    const auto sz = fs::file_size(path, ec);
    if (ec) {
        set_err(err, "cannot stat JSON sidecar");
        return false;
    }
    if (sz > max_bytes) {
        set_err(err, "JSON sidecar exceeds size cap");
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        set_err(err, "cannot open JSON sidecar");
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool write_atomic(const std::string& path, const std::string& data, std::string* err) {
    const fs::path target(path);
    std::error_code ec;
    if (target.has_parent_path()) fs::create_directories(target.parent_path(), ec);
    fs::path tmp = target;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            set_err(err, "cannot open JSON temp file");
            return false;
        }
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
        f.flush();
        if (!f) {
            set_err(err, "cannot write JSON temp file");
            return false;
        }
    }
#if defined(_WIN32)
    const std::wstring wtmp = tmp.wstring();
    const std::wstring wtgt = target.wstring();
    if (!MoveFileExW(wtmp.c_str(), wtgt.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        fs::remove(tmp, ec);
        set_err(err, "cannot atomically replace JSON sidecar");
        return false;
    }
#else
    if (std::rename(tmp.string().c_str(), target.string().c_str()) != 0) {
        fs::remove(tmp, ec);
        set_err(err, "cannot atomically replace JSON sidecar");
        return false;
    }
#endif
    return true;
}

std::string build_json(const RoutingProfile& p, std::string* err) {
    nlohmann::json j;
    j["schema"] = p.schema;
    j["fingerprint"] = p.fingerprint;
    j["arch"] = p.arch;
    j["purpose"] = p.purpose;
    j["model"] = p.model;
    j["layers"] = p.layers;
    j["experts"] = p.experts;
    j["top_k"] = p.top_k;
    j["top_n"] = p.top_n;
    j["generation"] = p.generation;
    j["prefill_tok_s"] = p.prefill_tok_s;
    j["decode_tok_s"] = p.decode_tok_s;
    j["reward"] = p.reward;
    auto hot_json = [&](const std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>>& rows) {
        nlohmann::json arr = nlohmann::json::array();
        for (int l = 0; l < p.layers; ++l) {
            nlohmann::json row = nlohmann::json::array();
            if (l < static_cast<int>(rows.size())) {
                for (const auto& kv : rows[static_cast<std::size_t>(l)]) {
                    row.push_back(nlohmann::json::array({kv.first, kv.second}));
                }
            }
            arr.push_back(std::move(row));
        }
        return arr;
    };
    std::uint64_t total = 0, dropped = 0, decode_total = 0, decode_dropped = 0;
    auto totals = [&](const std::vector<std::vector<std::uint32_t>>& rows,
                      const std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>>& hot,
                      std::uint64_t& sum, std::uint64_t& drop) {
        for (int l = 0; l < p.layers; ++l) {
            if (l >= static_cast<int>(rows.size())) continue;
            std::uint64_t row_sum = 0, hot_sum = 0;
            for (std::uint32_t c : rows[static_cast<std::size_t>(l)]) row_sum += c;
            if (l < static_cast<int>(hot.size()))
                for (const auto& kv : hot[static_cast<std::size_t>(l)]) hot_sum += kv.second;
            sum += row_sum;
            if (row_sum > hot_sum) drop += row_sum - hot_sum;
        }
    };
    totals(p.counts, p.counts_hot, total, dropped);
    totals(p.decode_counts, p.decode_hot, decode_total, decode_dropped);
    j["prefill"] = {{"route_total", total},
                   {"dropped_mass", dropped},
                   {"hot", hot_json(p.counts_hot)}};
    j["decode"] = {{"route_total", decode_total},
                  {"dropped_mass", decode_dropped},
                  {"hot", hot_json(p.decode_hot)}};
    nlohmann::ordered_json buckets_j = nlohmann::ordered_json::object();
    const int json_bucket_cap =
        p.layers > 64 ? std::max(4, std::min(RoutingProfile::kBucketTopN, 512 / std::max(1, p.layers)))
                      : RoutingProfile::kBucketTopN;
    auto bucket_hot_json = [&](const std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>>& rows) {
        nlohmann::json arr = nlohmann::json::array();
        for (int l = 0; l < p.layers; ++l) {
            nlohmann::json row = nlohmann::json::array();
            if (l < static_cast<int>(rows.size())) {
                const std::size_t lim = std::min<std::size_t>(rows[static_cast<std::size_t>(l)].size(),
                                                              static_cast<std::size_t>(json_bucket_cap));
                for (std::size_t i = 0; i < lim; ++i) {
                    const auto& kv = rows[static_cast<std::size_t>(l)][i];
                    row.push_back(nlohmann::json::array({kv.first, kv.second}));
                }
            }
            arr.push_back(std::move(row));
        }
        return arr;
    };
    for (int bi = 0; bi < RoutingProfile::kNumTimeBuckets; ++bi) {
        const auto& b = p.time_buckets[static_cast<std::size_t>(bi)];
        const char* label = RoutingProfile::kBucketLabels[static_cast<std::size_t>(bi)];
        if (b.runs == 0) {
            buckets_j[label] = {{"runs", 0}};
        } else {
            nlohmann::ordered_json bj;
            bj["runs"] = b.runs;
            bj["routed_calls"] = b.routed_calls;
            bj["total_seconds"] = b.total_seconds;
            bj["prefill_hot"] = bucket_hot_json(b.prefill_hot);
            bj["decode_hot"] = bucket_hot_json(b.decode_hot);
            buckets_j[label] = std::move(bj);
        }
    }
    j["time_buckets"] = std::move(buckets_j);
    j["consolidated_common"] = {
        {"populated_buckets", p.populated_buckets},
        {"hot", hot_json(p.common_hot)}};
    try {
        std::string out = j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        out.push_back('\n');
        if (out.size() > RoutingStore::kMaxJsonBytes) {
            set_err(err, "JSON sidecar would exceed size cap");
            return {};
        }
        return out;
    } catch (const std::exception& e) {
        set_err(err, std::string("JSON serialization failed: ") + e.what());
        return {};
    }
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> deriv_hot_row(
    const std::vector<std::uint32_t>& row, int top_n) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> out;
    for (std::size_t e = 0; e < row.size(); ++e) {
        if (row[e] == 0) continue;
        out.emplace_back(static_cast<std::uint32_t>(e), row[e]);
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    if (static_cast<int>(out.size()) > top_n) out.resize(static_cast<std::size_t>(top_n));
    return out;
}

std::vector<std::uint16_t> deriv_slot_row(const std::vector<std::uint32_t>& row) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(row.size()));
    for (std::size_t e = 0; e < row.size(); ++e) out[e] = static_cast<std::uint16_t>(e);
    std::sort(out.begin(), out.end(), [&](std::uint16_t a, std::uint16_t b) {
        const std::uint32_t ca = a < row.size() ? row[a] : 0;
        const std::uint32_t cb = b < row.size() ? row[b] : 0;
        if (ca != cb) return ca > cb;
        return a < b;
    });
    return out;
}

bool parse_hot_array(const nlohmann::json& arr, int layers, int experts,
                     std::vector<std::vector<std::uint32_t>>& rows,
                     std::string* err) {
    if (!arr.is_array()) {
        set_err(err, "JSON hot list is not an array");
        return false;
    }
    if (static_cast<int>(arr.size()) > layers) {
        set_err(err, "JSON hot list has too many layers");
        return false;
    }
    rows.assign(static_cast<std::size_t>(layers),
                std::vector<std::uint32_t>(static_cast<std::size_t>(experts), 0));
    for (std::size_t l = 0; l < arr.size(); ++l) {
        const auto& row = arr[l];
        if (!row.is_array()) {
            set_err(err, "JSON hot layer is not an array");
            return false;
        }
        std::vector<std::uint32_t> seen;
        seen.reserve(row.size());
        for (const auto& kv : row) {
            if (!kv.is_array() || kv.size() != 2 ||
                !kv[0].is_number_unsigned() && !kv[0].is_number_integer() ||
                !kv[1].is_number_unsigned() && !kv[1].is_number_integer()) {
                set_err(err, "JSON hot entry is not [expert,count]");
                return false;
            }
            const auto e64 = kv[0].get<std::int64_t>();
            const auto c64 = kv[1].get<std::int64_t>();
            if (e64 < 0 || e64 >= experts || c64 < 0) {
                set_err(err, "JSON hot entry out of range");
                return false;
            }
            const std::uint32_t e = static_cast<std::uint32_t>(e64);
            if (std::find(seen.begin(), seen.end(), e) != seen.end()) {
                set_err(err, "JSON hot entry duplicated");
                return false;
            }
            seen.push_back(e);
            const std::int64_t cap = static_cast<std::int64_t>(
                std::numeric_limits<std::uint32_t>::max());
            rows[l][static_cast<std::size_t>(e)] =
                static_cast<std::uint32_t>(c64 < cap ? c64 : cap);
        }
    }
    return true;
}

} // namespace

bool RoutingProfile::has_routing() const {
    for (const auto& row : counts)
        for (std::uint32_t c : row)
            if (c != 0) return true;
    return false;
}

bool RoutingProfile::has_decode() const {
    for (const auto& row : decode_counts)
        for (std::uint32_t c : row)
            if (c != 0) return true;
    return false;
}

void RoutingProfile::resize_rows() {
    if (layers < 0) layers = 0;
    if (experts < 0) experts = 0;
    if (layers > kMaxLayers) layers = kMaxLayers;
    if (experts > kMaxExperts) experts = kMaxExperts;
    if (top_n < 1) top_n = 1;
    if (top_n > kMaxTopN) top_n = kMaxTopN;
    counts.resize(static_cast<std::size_t>(layers));
    decode_counts.resize(static_cast<std::size_t>(layers));
    for (int l = 0; l < layers; ++l) {
        counts[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(experts), 0);
        decode_counts[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(experts), 0);
    }
}

void RoutingStore::derive(RoutingProfile& profile) {
    profile.resize_rows();
    profile.counts_hot.resize(static_cast<std::size_t>(profile.layers));
    profile.decode_hot.resize(static_cast<std::size_t>(profile.layers));
    profile.slot_order.resize(static_cast<std::size_t>(profile.layers));
    profile.decode_slot_order.resize(static_cast<std::size_t>(profile.layers));
    for (int l = 0; l < profile.layers; ++l) {
        const std::size_t li = static_cast<std::size_t>(l);
        profile.counts_hot[li] = deriv_hot_row(profile.counts[li], profile.top_n);
        profile.decode_hot[li] = deriv_hot_row(profile.decode_counts[li], profile.top_n);
        profile.slot_order[li] = deriv_slot_row(profile.counts[li]);
        profile.decode_slot_order[li] = deriv_slot_row(profile.decode_counts[li]);
    }
    // Consolidate common hot experts across all populated duration buckets (empty buckets ignored).
    int pop = 0;
    for (int bi = 0; bi < RoutingProfile::kNumTimeBuckets; ++bi) {
        auto& b = profile.time_buckets[static_cast<std::size_t>(bi)];
        if (b.runs == 0) continue;
        ++pop;
        b.prefill_hot.resize(static_cast<std::size_t>(profile.layers));
        b.decode_hot.resize(static_cast<std::size_t>(profile.layers));
    }
    profile.populated_buckets = pop;
    profile.common_hot.assign(static_cast<std::size_t>(profile.layers), {});
    if (pop > 0) {
        const int cap = std::min(profile.top_n, 32);
        for (int l = 0; l < profile.layers; ++l) {
            const std::size_t li = static_cast<std::size_t>(l);
            std::vector<std::pair<std::uint32_t, std::uint32_t>> score_acc(
                static_cast<std::size_t>(profile.experts), {0u, 0u});
            for (int e = 0; e < profile.experts; ++e)
                score_acc[static_cast<std::size_t>(e)].first = static_cast<std::uint32_t>(e);
            for (int bi = 0; bi < RoutingProfile::kNumTimeBuckets; ++bi) {
                const auto& b = profile.time_buckets[static_cast<std::size_t>(bi)];
                if (b.runs == 0) continue;
                const auto& src = (li < b.decode_hot.size() && !b.decode_hot[li].empty())
                                      ? b.decode_hot[li]
                                      : (li < b.prefill_hot.size() ? b.prefill_hot[li]
                                                                   : b.decode_hot[li]);
                const std::size_t n = src.size();
                for (std::size_t r = 0; r < n; ++r) {
                    const std::uint32_t e = src[r].first;
                    if (e >= static_cast<std::uint32_t>(profile.experts)) continue;
                    const std::uint32_t rank_bonus =
                        static_cast<std::uint32_t>(RoutingProfile::kBucketTopN -
                                                   std::min<std::size_t>(r, RoutingProfile::kBucketTopN));
                    score_acc[e].second += 1000u + rank_bonus;
                }
            }
            std::vector<std::pair<std::uint32_t, std::uint32_t>> out_row;
            for (const auto& kv : score_acc)
                if (kv.second > 0) out_row.push_back(kv);
            std::sort(out_row.begin(), out_row.end(), [](const auto& a, const auto& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
            });
            if (static_cast<int>(out_row.size()) > cap)
                out_row.resize(static_cast<std::size_t>(cap));
            profile.common_hot[li] = std::move(out_row);
        }
    }
}

bool RoutingStore::import_json(const std::string& path, RoutingProfile& out,
                               std::string* err) {
    std::string text;
    if (!read_small_file(path, text, kMaxJsonBytes, err)) return false;
    try {
        const auto j = nlohmann::json::parse(text);
        if (!j.is_object()) {
            set_err(err, "JSON sidecar root is not an object");
            return false;
        }
        const auto schema_it = j.find("schema");
        if (schema_it == j.end() || !schema_it->is_number_unsigned() &&
                                        !schema_it->is_number_integer() ||
            schema_it->get<std::int64_t>() != 2) {
            set_err(err, "JSON sidecar schema is not 2");
            return false;
        }
        RoutingProfile p;
        p.schema = 2;
        p.fingerprint = j.value("fingerprint", std::string());
        p.arch = j.value("arch", std::string());
        p.purpose = j.value("purpose", std::string("chat"));
        p.model = bounded_basename(j.value("model", std::string()));
        if (p.fingerprint.size() > 128 || p.arch.size() > 64) {
            set_err(err, "JSON sidecar meta string exceeds cap");
            return false;
        }
        const auto get_int = [&](const char* key, std::int64_t def) -> std::int64_t {
            auto it = j.find(key);
            if (it == j.end() || !(it->is_number_integer() || it->is_number_unsigned()))
                return def;
            return it->get<std::int64_t>();
        };
        const auto layers = get_int("layers", 0);
        const auto experts = get_int("experts", 0);
        const auto top_k = get_int("top_k", 0);
        const auto top_n = get_int("top_n", RoutingProfile::kDefaultTopN);
        const auto generation = get_int("generation", 0);
        if (layers < 0 || layers > RoutingProfile::kMaxLayers || experts < 0 ||
            experts > RoutingProfile::kMaxExperts || top_k < 0 || top_n < 1 ||
            top_n > RoutingProfile::kMaxTopN || generation < 0) {
            set_err(err, "JSON sidecar dimensions out of range");
            return false;
        }
        p.layers = static_cast<int>(layers);
        p.experts = static_cast<int>(experts);
        p.top_k = static_cast<int>(top_k);
        p.top_n = static_cast<int>(top_n);
        p.generation = static_cast<std::uint64_t>(generation);
        p.prefill_tok_s = j.value("prefill_tok_s", 0.0);
        p.decode_tok_s = j.value("decode_tok_s", 0.0);
        p.reward = j.value("reward", 0.0);
        // Parse compact prefill/decode hot lists into count matrices.
        auto parse_phase = [&](const char* phase,
                               std::vector<std::vector<std::uint32_t>>& rows) -> bool {
            auto it = j.find(phase);
            if (it == j.end() || !it->is_object()) {
                rows.assign(static_cast<std::size_t>(p.layers),
                            std::vector<std::uint32_t>(static_cast<std::size_t>(p.experts), 0));
                return true;
            }
            auto hit = it->find("hot");
            if (hit == it->end() || !hit->is_array()) {
                set_err(err, "JSON phase hot list missing");
                return false;
            }
            return parse_hot_array(*hit, p.layers, p.experts, rows, err);
        };
        if (!parse_phase("prefill", p.counts)) return false;
        if (!parse_phase("decode", p.decode_counts)) return false;
        // Optional backward-compatible time_buckets section.
        if (auto tbit = j.find("time_buckets"); tbit != j.end() && tbit->is_object()) {
            auto parse_bucket_hot =
                [&](const nlohmann::json& arr,
                    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>>& dst) {
                    dst.assign(static_cast<std::size_t>(p.layers), {});
                    if (!arr.is_array()) return;
                    const std::size_t nlayers =
                        std::min<std::size_t>(arr.size(), static_cast<std::size_t>(p.layers));
                    for (std::size_t l = 0; l < nlayers; ++l) {
                        if (!arr[l].is_array()) continue;
                        for (const auto& kv : arr[l]) {
                            if (!kv.is_array() || kv.size() != 2) continue;
                            if (!(kv[0].is_number_integer() || kv[0].is_number_unsigned()) ||
                                !(kv[1].is_number_integer() || kv[1].is_number_unsigned()))
                                continue;
                            const auto e64 = kv[0].get<std::int64_t>();
                            const auto c64 = kv[1].get<std::int64_t>();
                            if (e64 < 0 || e64 >= p.experts || c64 <= 0) continue;
                            const auto cap = static_cast<std::int64_t>(
                                std::numeric_limits<std::uint32_t>::max());
                            dst[l].emplace_back(static_cast<std::uint32_t>(e64),
                                                static_cast<std::uint32_t>(c64 < cap ? c64 : cap));
                            if (static_cast<int>(dst[l].size()) >= RoutingProfile::kBucketTopN)
                                break;
                        }
                    }
                };
            for (int bi = 0; bi < RoutingProfile::kNumTimeBuckets; ++bi) {
                const char* label = RoutingProfile::kBucketLabels[static_cast<std::size_t>(bi)];
                auto bit = tbit->find(label);
                if (bit == tbit->end() || !bit->is_object()) continue;
                auto& b = p.time_buckets[static_cast<std::size_t>(bi)];
                b.runs = static_cast<std::uint64_t>(std::max<std::int64_t>(0, bit->value("runs", 0LL)));
                b.routed_calls = static_cast<std::uint64_t>(
                    std::max<std::int64_t>(0, bit->value("routed_calls", 0LL)));
                b.total_seconds = std::max(0.0, bit->value("total_seconds", 0.0));
                if (b.runs > 0) {
                    if (auto ph = bit->find("prefill_hot"); ph != bit->end())
                        parse_bucket_hot(*ph, b.prefill_hot);
                    if (auto dh = bit->find("decode_hot"); dh != bit->end())
                        parse_bucket_hot(*dh, b.decode_hot);
                }
            }
        }
        derive(p);
        out = std::move(p);
        return true;
    } catch (const std::exception& e) {
        set_err(err, std::string("JSON sidecar parse failed: ") + e.what());
        return false;
    }
}

bool RoutingStore::export_json(const std::string& path, RoutingProfile& profile,
                               std::string* err) {
    derive(profile);
    const std::string text = build_json(profile, err);
    if (text.empty()) return false;
    profile.json_hash = hex64(fnv1a64(text));
    return write_atomic(path, text, err);
}

bool RoutingStore::save_mdbx(const std::string& path, RoutingProfile& profile,
                             std::string* err) {
    derive(profile);
    if (profile.layers < 0 || profile.layers > RoutingProfile::kMaxLayers ||
        profile.experts < 0 || profile.experts > RoutingProfile::kMaxExperts ||
        profile.top_n < 1 || profile.top_n > RoutingProfile::kMaxTopN) {
        set_err(err, "MDBX profile dimensions out of range");
        return false;
    }
    MdbxEnvGuard guard;
    if (!open_env(guard, path, false)) {
        set_err(err, "cannot open MDBX store");
        return false;
    }
    MDBX_txn* txn = nullptr;
    if (mdbx_txn_begin_ex(guard.env, nullptr, MDBX_TXN_READWRITE, &txn, nullptr) != 0) {
        set_err(err, "cannot begin MDBX write transaction");
        return false;
    }
    auto fail = [&](const char* msg) {
        if (txn) mdbx_txn_abort(txn);
        set_err(err, msg);
        return false;
    };
    MDBX_dbi meta = 0, counts_db = 0, decode_db = 0, hot_db = 0, slot_db = 0, bucket_db = 0;
    if (mdbx_dbi_open(txn, kDbMeta, MDBX_CREATE, &meta) != 0 ||
        mdbx_dbi_open(txn, kDbCounts, MDBX_CREATE, &counts_db) != 0 ||
        mdbx_dbi_open(txn, kDbDecode, MDBX_CREATE, &decode_db) != 0 ||
        mdbx_dbi_open(txn, kDbHot, MDBX_CREATE, &hot_db) != 0 ||
        mdbx_dbi_open(txn, kDbSlot, MDBX_CREATE, &slot_db) != 0 ||
        mdbx_dbi_open(txn, kDbBuckets, MDBX_CREATE, &bucket_db) != 0) {
        return fail("cannot open MDBX tables");
    }
    if (mdbx_drop(txn, meta, 0) != 0 || mdbx_drop(txn, counts_db, 0) != 0 ||
        mdbx_drop(txn, decode_db, 0) != 0 || mdbx_drop(txn, hot_db, 0) != 0 ||
        mdbx_drop(txn, slot_db, 0) != 0 || mdbx_drop(txn, bucket_db, 0) != 0) {
        return fail("cannot clear MDBX tables");
    }
    if (!db_put_str(txn, meta, "schema", kSchema) ||
        !db_put_str(txn, meta, "fingerprint", profile.fingerprint) ||
        !db_put_str(txn, meta, "arch", profile.arch) ||
        !db_put_str(txn, meta, "purpose", profile.purpose) ||
        !db_put_str(txn, meta, "model", profile.model) ||
        !db_put_str(txn, meta, "layers", std::to_string(profile.layers)) ||
        !db_put_str(txn, meta, "experts", std::to_string(profile.experts)) ||
        !db_put_str(txn, meta, "top_k", std::to_string(profile.top_k)) ||
        !db_put_str(txn, meta, "top_n", std::to_string(profile.top_n)) ||
        !db_put_str(txn, meta, "generation", std::to_string(profile.generation)) ||
        !db_put_str(txn, meta, "prefill_tok_s", std::to_string(profile.prefill_tok_s)) ||
        !db_put_str(txn, meta, "decode_tok_s", std::to_string(profile.decode_tok_s)) ||
        !db_put_str(txn, meta, "reward", std::to_string(profile.reward)) ||
        !db_put_str(txn, meta, "json_hash", profile.json_hash)) {
        return fail("cannot write MDBX meta");
    }
    std::vector<std::uint8_t> row_bytes(static_cast<std::size_t>(profile.experts) * 4u);
    std::vector<std::uint8_t> hot_bytes;
    std::vector<std::uint8_t> slot_bytes(static_cast<std::size_t>(profile.experts) * 2u);
    for (int l = 0; l < profile.layers; ++l) {
        const std::size_t li = static_cast<std::size_t>(l);
        std::uint8_t layer_key[4];
        put_u32_le(layer_key, static_cast<std::uint32_t>(l));
        auto write_phase = [&](MDBX_dbi db,
                               const std::vector<std::vector<std::uint32_t>>& rows) -> bool {
            for (int e = 0; e < profile.experts; ++e) {
                const std::uint32_t c =
                    (li < rows.size() && static_cast<std::size_t>(e) < rows[li].size())
                        ? rows[li][static_cast<std::size_t>(e)]
                        : 0u;
                put_u32_le(row_bytes.data() + static_cast<std::size_t>(e) * 4u, c);
            }
            return db_put(txn, db, layer_key, sizeof(layer_key), row_bytes.data(),
                          row_bytes.size());
        };
        if (!write_phase(counts_db, profile.counts)) return fail("cannot write route_counts");
        if (!write_phase(decode_db, profile.decode_counts))
            return fail("cannot write route_decode");
        auto put_index = [&](MDBX_dbi db, std::uint8_t phase,
                             const std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>>& hot,
                             const std::vector<std::vector<std::uint16_t>>& order, bool is_hot) -> bool {
            std::uint8_t key[5];
            key[0] = phase;
            key[1] = layer_key[0]; key[2] = layer_key[1];
            key[3] = layer_key[2]; key[4] = layer_key[3];
            if (is_hot) {
                hot_bytes.clear();
                if (li < hot.size()) {
                    for (const auto& kv : hot[li]) {
                        const std::size_t off = hot_bytes.size();
                        hot_bytes.resize(off + 8);
                        put_u32_le(hot_bytes.data() + off, kv.first);
                        put_u32_le(hot_bytes.data() + off + 4, kv.second);
                    }
                }
                return db_put(txn, db, key, sizeof(key), hot_bytes.data(), hot_bytes.size());
            }
            for (int e = 0; e < profile.experts; ++e) {
                const std::uint16_t v =
                    (li < order.size() && static_cast<std::size_t>(e) < order[li].size())
                        ? order[li][static_cast<std::size_t>(e)]
                        : static_cast<std::uint16_t>(e);
                put_u16_le(slot_bytes.data() + static_cast<std::size_t>(e) * 2u, v);
            }
            return db_put(txn, db, key, sizeof(key), slot_bytes.data(), slot_bytes.size());
        };
        if (!put_index(hot_db, 0, profile.counts_hot, profile.slot_order, true) ||
            !put_index(hot_db, 1, profile.decode_hot, profile.decode_slot_order, true) ||
            !put_index(slot_db, 0, profile.counts_hot, profile.slot_order, false) ||
            !put_index(slot_db, 1, profile.decode_hot, profile.decode_slot_order, false)) {
            return fail("cannot write MDBX index rows");
        }
    }
    // Persist populated duration buckets: key=[bucket_idx(1B), phase(1B: 0=meta,1=prefill,2=decode), layer_u32_le(4B)].
    for (int bi = 0; bi < RoutingProfile::kNumTimeBuckets; ++bi) {
        const auto& b = profile.time_buckets[static_cast<std::size_t>(bi)];
        if (b.runs == 0) continue;
        std::uint8_t mkey[6] = {static_cast<std::uint8_t>(bi), 0u, 0u, 0u, 0u, 0u};
        std::uint8_t mval[24];
        std::memcpy(mval + 0, &b.runs, 8);
        std::memcpy(mval + 8, &b.routed_calls, 8);
        std::memcpy(mval + 16, &b.total_seconds, 8);
        if (!db_put(txn, bucket_db, mkey, sizeof(mkey), mval, sizeof(mval)))
            return fail("cannot write MDBX bucket meta");
        auto put_bphase = [&](std::uint8_t phase,
                              const std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>>& rows) {
            for (int l = 0; l < profile.layers; ++l) {
                const std::size_t li = static_cast<std::size_t>(l);
                if (li >= rows.size() || rows[li].empty()) continue;
                std::uint8_t key[6];
                key[0] = static_cast<std::uint8_t>(bi);
                key[1] = phase;
                put_u32_le(key + 2, static_cast<std::uint32_t>(l));
                hot_bytes.clear();
                const std::size_t lim = std::min<std::size_t>(
                    rows[li].size(), static_cast<std::size_t>(RoutingProfile::kBucketTopN));
                hot_bytes.resize(lim * 8u);
                for (std::size_t i = 0; i < lim; ++i) {
                    put_u32_le(hot_bytes.data() + i * 8u, rows[li][i].first);
                    put_u32_le(hot_bytes.data() + i * 8u + 4u, rows[li][i].second);
                }
                if (!db_put(txn, bucket_db, key, sizeof(key), hot_bytes.data(), hot_bytes.size()))
                    return false;
            }
            return true;
        };
        if (!put_bphase(1u, b.prefill_hot) || !put_bphase(2u, b.decode_hot))
            return fail("cannot write MDBX bucket hot rows");
    }
    if (mdbx_txn_commit(txn) != 0) {
        set_err(err, "MDBX commit failed");
        return false;
    }
    if (directory_bytes(path) > kMaxMdbxBytes) {
        set_err(err, "MDBX store exceeds size cap");
        return false;
    }
    return true;
}

bool RoutingStore::load_mdbx(const std::string& path, RoutingProfile& out,
                             std::string* err) {
    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        set_err(err, "MDBX store missing");
        return false;
    }
    MdbxEnvGuard guard;
    if (!open_env(guard, path, true)) {
        set_err(err, "cannot open MDBX store read-only");
        return false;
    }
    MDBX_txn* txn = nullptr;
    if (mdbx_txn_begin_ex(guard.env, nullptr, MDBX_TXN_RDONLY, &txn, nullptr) != 0) {
        set_err(err, "cannot begin MDBX read transaction");
        return false;
    }
    auto fail = [&](const char* msg) {
        if (txn) mdbx_txn_abort(txn);
        set_err(err, msg);
        return false;
    };
    MDBX_dbi meta = 0;
    if (mdbx_dbi_open(txn, kDbMeta, static_cast<MDBX_db_flags_t>(0), &meta) != 0) {
        return fail("MDBX meta table missing");
    }
    std::string v;
    if (!db_get_str(txn, meta, "schema", v) || v != kSchema) {
        return fail("MDBX schema mismatch");
    }
    RoutingProfile p;
    p.schema = 2;
    db_get_str(txn, meta, "fingerprint", p.fingerprint);
    db_get_str(txn, meta, "arch", p.arch);
    db_get_str(txn, meta, "purpose", p.purpose);
    db_get_str(txn, meta, "model", p.model);
    p.model = bounded_basename(p.model);
    if (p.purpose.empty()) p.purpose = "chat";
    if (p.fingerprint.size() > 128 || p.arch.size() > 64)
        return fail("MDBX meta string exceeds cap");
    auto read_int = [&](const char* key, std::uint64_t& out) -> bool {
        std::string s;
        return db_get_str(txn, meta, key, s) && parse_u64(s, out);
    };
    std::uint64_t layers = 0, experts = 0, top_k = 0, top_n = 0, generation = 0;
    if (!read_int("layers", layers) || !read_int("experts", experts) ||
        !read_int("top_k", top_k) || !read_int("top_n", top_n) ||
        !read_int("generation", generation)) {
        return fail("MDBX meta dimensions missing");
    }
    if (layers > RoutingProfile::kMaxLayers || experts > RoutingProfile::kMaxExperts ||
        top_n < 1 || top_n > RoutingProfile::kMaxTopN) {
        return fail("MDBX meta dimensions out of range");
    }
    p.layers = static_cast<int>(layers);
    p.experts = static_cast<int>(experts);
    p.top_k = static_cast<int>(top_k);
    p.top_n = static_cast<int>(top_n);
    p.generation = generation;
    if (db_get_str(txn, meta, "prefill_tok_s", v)) {
        double d = 0.0;
        if (parse_double(v, d)) p.prefill_tok_s = d;
    }
    if (db_get_str(txn, meta, "decode_tok_s", v)) {
        double d = 0.0;
        if (parse_double(v, d)) p.decode_tok_s = d;
    }
    if (db_get_str(txn, meta, "reward", v)) {
        double d = 0.0;
        if (parse_double(v, d)) p.reward = d;
    }
    db_get_str(txn, meta, "json_hash", p.json_hash);
    p.counts.assign(static_cast<std::size_t>(p.layers),
                    std::vector<std::uint32_t>(static_cast<std::size_t>(p.experts), 0));
    p.decode_counts.assign(static_cast<std::size_t>(p.layers),
                           std::vector<std::uint32_t>(static_cast<std::size_t>(p.experts), 0));
    auto read_rows = [&](const char* name, std::vector<std::vector<std::uint32_t>>& rows) {
        MDBX_dbi db = 0;
        if (mdbx_dbi_open(txn, name, static_cast<MDBX_db_flags_t>(0), &db) != 0) return;
        const std::size_t want = static_cast<std::size_t>(p.experts) * 4u;
        for (int l = 0; l < p.layers; ++l) {
            std::uint8_t key[4];
            put_u32_le(key, static_cast<std::uint32_t>(l));
            MDBX_val k{key, sizeof(key)};
            MDBX_val val{nullptr, 0};
            if (mdbx_get(txn, db, &k, &val) != 0 || !val.iov_base) continue;
            const std::size_t n = std::min<std::size_t>(val.iov_len, want) / 4u;
            const auto* src = static_cast<const std::uint8_t*>(val.iov_base);
            for (std::size_t e = 0; e < n; ++e)
                rows[static_cast<std::size_t>(l)][e] = get_u32_le(src + e * 4u);
        }
    };
    read_rows(kDbCounts, p.counts);
    read_rows(kDbDecode, p.decode_counts);
    {
        MDBX_dbi bdb = 0;
        if (mdbx_dbi_open(txn, kDbBuckets, static_cast<MDBX_db_flags_t>(0), &bdb) == 0) {
            for (int bi = 0; bi < RoutingProfile::kNumTimeBuckets; ++bi) {
                std::uint8_t mkey[6] = {static_cast<std::uint8_t>(bi), 0u, 0u, 0u, 0u, 0u};
                MDBX_val k{mkey, sizeof(mkey)};
                MDBX_val val{nullptr, 0};
                if (mdbx_get(txn, bdb, &k, &val) != 0 || !val.iov_base || val.iov_len < 24)
                    continue;
                auto& b = p.time_buckets[static_cast<std::size_t>(bi)];
                const auto* src = static_cast<const std::uint8_t*>(val.iov_base);
                std::memcpy(&b.runs, src + 0, 8);
                std::memcpy(&b.routed_calls, src + 8, 8);
                std::memcpy(&b.total_seconds, src + 16, 8);
                b.prefill_hot.assign(static_cast<std::size_t>(p.layers), {});
                b.decode_hot.assign(static_cast<std::size_t>(p.layers), {});
                auto read_bphase = [&](std::uint8_t phase,
                                       std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>>& dst) {
                    for (int l = 0; l < p.layers; ++l) {
                        std::uint8_t key[6];
                        key[0] = static_cast<std::uint8_t>(bi);
                        key[1] = phase;
                        put_u32_le(key + 2, static_cast<std::uint32_t>(l));
                        MDBX_val bk{key, sizeof(key)};
                        MDBX_val bv{nullptr, 0};
                        if (mdbx_get(txn, bdb, &bk, &bv) != 0 || !bv.iov_base) continue;
                        const std::size_t pairs = std::min<std::size_t>(
                            bv.iov_len / 8u, static_cast<std::size_t>(RoutingProfile::kBucketTopN));
                        const auto* ps = static_cast<const std::uint8_t*>(bv.iov_base);
                        auto& row = dst[static_cast<std::size_t>(l)];
                        row.reserve(pairs);
                        for (std::size_t i = 0; i < pairs; ++i) {
                            const std::uint32_t e = get_u32_le(ps + i * 8u);
                            const std::uint32_t c = get_u32_le(ps + i * 8u + 4u);
                            if (e < static_cast<std::uint32_t>(p.experts) && c > 0)
                                row.emplace_back(e, c);
                        }
                    }
                };
                read_bphase(1u, b.prefill_hot);
                read_bphase(2u, b.decode_hot);
            }
        }
    }
    mdbx_txn_abort(txn);
    derive(p);
    out = std::move(p);
    return true;
}

bool RoutingStore::load(const std::string& json_path, const std::string& mdbx_path,
                        RoutingProfile& out, std::string* err) {
    RoutingProfile db_profile;
    const bool have_db = load_mdbx(mdbx_path, db_profile, nullptr);
    std::error_code ec;
    const bool have_json_file = fs::exists(json_path, ec) && !ec;
    if (have_json_file) {
        std::string text;
        if (read_small_file(json_path, text, kMaxJsonBytes, nullptr)) {
            const std::string hash = hex64(fnv1a64(text));
            if (!have_db || hash != db_profile.json_hash) {
                RoutingProfile imported;
                if (import_json(json_path, imported, nullptr)) {
                    // Rebuild the central MDBX from the compact JSON dataset.
                    if (save(json_path, mdbx_path, imported, nullptr)) {
                        out = std::move(imported);
                        return true;
                    }
                }
            }
        }
    }
    if (have_db) {
        out = std::move(db_profile);
        return true;
    }
    if (have_json_file) {
        RoutingProfile imported;
        if (import_json(json_path, imported, err)) {
            out = std::move(imported);
            return true;
        }
    }
    set_err(err, "no routing profile present");
    return false;
}

bool RoutingStore::save(const std::string& json_path, const std::string& mdbx_path,
                        RoutingProfile& profile, std::string* err) {
    derive(profile);
    const std::string text = build_json(profile, err);
    if (text.empty()) return false;
    profile.json_hash = hex64(fnv1a64(text));
    if (!save_mdbx(mdbx_path, profile, err)) return false;
    if (!write_atomic(json_path, text, err)) return false;
    return true;
}

} // namespace rocminfer::adaptive
