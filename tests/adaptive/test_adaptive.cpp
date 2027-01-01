#include "adaptive/adaptive.h"
#include "adaptive/routing_store.h"
#include "mdbx.h"
#include "nlohmann/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

namespace fs = std::filesystem;
using rocminfer::adaptive::AdaptiveEngine;
using rocminfer::adaptive::RoutingProfile;
using rocminfer::adaptive::RoutingStore;

std::uint64_t dir_bytes(const fs::path& p) {
    std::error_code ec;
    std::uint64_t total = 0;
    if (!fs::exists(p, ec) || ec) return 0;
    if (!fs::is_directory(p, ec) || ec) {
        auto sz = fs::file_size(p, ec);
        return ec ? 0 : static_cast<std::uint64_t>(sz);
    }
    for (const auto& e : fs::recursive_directory_iterator(p, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec) || ec) continue;
        auto sz = e.file_size(ec);
        if (!ec) total += static_cast<std::uint64_t>(sz);
    }
    return total;
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !f.bad();
}

void remove_profile(const std::string& json_path) {
    std::error_code ec;
    fs::remove_all(json_path, ec);
    fs::remove_all(json_path + ".mdbx", ec);
    fs::remove_all(json_path + ".airs.json", ec);
}

bool check(bool ok, const char* msg, int code) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", msg);
    return ok ? true : (std::exit(code), false);
}

} // namespace

int main() {
    const std::string base =
        (fs::temp_directory_path() / "rocminfer_adaptive_test").string();
    remove_profile(base + ".json");

    // 1) Perf-only adaptive finalize: valid compact JSON + small MDBX, and a
    // Windows path must not grow through escaping on repeated round-trips.
    {
        AdaptiveEngine ae("C:\\models\\Qwen4\\model.gguf", "llama", "fp123");
        ae.mip().prefill_tok_s = 123.4;
        ae.mip().decode_tok_s = 56.7;
        ae.finalize(base + ".json");
        const std::string json_path = base + ".json";
        std::string text;
        check(read_file(json_path, text), "json not written", 2);
        check(text.size() <= RoutingStore::kMaxJsonBytes, "json exceeds cap", 3);
        check(text.find("\\\\") == std::string::npos,
              "json contains doubled backslashes", 4);
        try {
            const auto j = nlohmann::json::parse(text);
            check(j.value("prefill_tok_s", 0.0) == 123.4, "json prefill mismatch", 5);
            check(j.value("decode_tok_s", 0.0) == 56.7, "json decode mismatch", 6);
            check(j.value("schema", 0) == 2, "json schema mismatch", 7);
            check(j.value("model", std::string()) == "model.gguf",
                  "json model must be basename", 8);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "json parse failed: %s\n", e.what());
            return 9;
        }
        std::error_code ec;
        check(fs::exists(json_path + ".mdbx", ec), "mdbx missing", 10);
        check(dir_bytes(json_path + ".mdbx") <= RoutingStore::kMaxMdbxBytes,
              "mdbx exceeds cap", 11);
        // Read MDBX meta through the C API to prove the compact schema exists.
        MDBX_env* env = nullptr;
        check(mdbx_env_create(&env) == 0, "env create fail", 12);
        mdbx_env_set_maxdbs(env, 16);
        check(mdbx_env_open(env, (json_path + ".mdbx").c_str(),
                            static_cast<MDBX_env_flags_t>(MDBX_RDONLY), 0644) == 0,
              "env open fail", 13);
        MDBX_txn* txn = nullptr;
        check(mdbx_txn_begin_ex(env, nullptr, MDBX_TXN_RDONLY, &txn, nullptr) == 0,
              "txn fail", 14);
        MDBX_dbi meta = 0;
        check(mdbx_dbi_open(txn, "meta", static_cast<MDBX_db_flags_t>(0), &meta) == 0,
              "meta table missing", 15);
        MDBX_val key{(void*)"schema", 6};
        MDBX_val val{nullptr, 0};
        check(mdbx_get(txn, meta, &key, &val) == 0 && val.iov_len == 1 &&
                  static_cast<const char*>(val.iov_base)[0] == '2',
              "mdbx schema mismatch", 16);
        mdbx_txn_abort(txn);
        mdbx_env_close(env);

        // Repeated finalize on the same Windows-style path must keep sizes stable.
        const auto json_sz = fs::file_size(json_path, ec);
        const auto db_sz = dir_bytes(json_path + ".mdbx");
        for (int i = 0; i < 20; ++i) {
            ae.mip().prefill_tok_s = 123.4;
            ae.mip().decode_tok_s = 56.7;
            ae.finalize(base + ".json");
        }
        check(fs::file_size(json_path, ec) <= json_sz + 256,
              "json size grew across repeated finalize", 17);
        check(dir_bytes(json_path + ".mdbx") <= db_sz + 262144,
              "mdbx size grew across repeated finalize", 18);
    }
    remove_profile(base + ".json");

    // 2) Compact Qwen4-shaped routing dataset: JSON has only top-N hot pairs;
    // MDBX holds full fixed rows; 20 save/load cycles stay bounded.
    {
        const std::string jp =
            (fs::temp_directory_path() / "rocminfer_routing_qwen4.json").string();
        const std::string mp = jp + ".mdbx";
        remove_profile(jp);
        RoutingProfile p;
        p.fingerprint = "0123456789abcdef";
        p.arch = "qwen4exp";
        p.purpose = "chat";
        p.model = "Qwen3.8-Flash-Next.gguf";
        p.layers = 48;
        p.experts = 320;
        p.top_k = 10;
        p.top_n = 64;
        p.generation = 1;
        p.prefill_tok_s = 180.0;
        p.decode_tok_s = 35.0;
        p.reward = 0.8;
        p.counts.assign(48, std::vector<std::uint32_t>(320, 0));
        p.decode_counts.assign(48, std::vector<std::uint32_t>(320, 0));
        for (int l = 0; l < 48; ++l) {
            for (int e = 0; e < 320; ++e) {
                p.counts[l][e] = static_cast<std::uint32_t>((l * 37 + e * 13) % 100 + 1);
                p.decode_counts[l][e] = static_cast<std::uint32_t>((l * 7 + e * 5) % 25);
            }
        }
        p.counts[0][3] = 100000;
        p.decode_counts[0][3] = 5000;
        check(RoutingStore::save(jp, mp, p), "initial routing save failed", 20);
        std::error_code ec;
        const auto json_sz0 = fs::file_size(jp, ec);
        check(json_sz0 <= 256u * 1024u, "compact JSON exceeds 256 KiB", 21);
        check(dir_bytes(mp) <= RoutingStore::kMaxMdbxBytes, "MDBX exceeds 8 MiB", 22);
        std::string text;
        check(read_file(jp, text), "compact JSON unreadable", 23);
        const auto j = nlohmann::json::parse(text);
        check(j["prefill"]["hot"][0].size() == 64, "JSON hot list not top-64", 24);
        check(j["prefill"]["hot"][0][0][0] == 3 &&
                  j["prefill"]["hot"][0][0][1] == 100000,
              "JSON top hot expert wrong", 25);
        check(j.find("counts") == j.end(), "JSON must not carry full count matrix", 26);

        RoutingProfile loaded;
        check(RoutingStore::load(jp, mp, loaded), "routing load failed", 27);
        check(loaded.layers == 48 && loaded.experts == 320, "loaded dims mismatch", 28);
        check(loaded.counts[0][3] == 100000 && loaded.counts[47][319] == p.counts[47][319],
              "loaded counts mismatch", 29);
        check(loaded.decode_counts[0][3] == 5000, "loaded decode counts mismatch", 30);

        // 20 load/merge/save cycles must plateau in size.
        std::uint64_t json_plateau = 0, db_plateau = 0;
        for (int i = 0; i < 20; ++i) {
            RoutingProfile r;
            check(RoutingStore::load(jp, mp, r), "cycle load failed", 31);
            r.generation = loaded.generation + static_cast<std::uint64_t>(i + 1);
            check(RoutingStore::save(jp, mp, r), "cycle save failed", 32);
            if (i == 3) {
                json_plateau = fs::file_size(jp, ec);
                db_plateau = dir_bytes(mp);
            }
        }
        const auto json_sz = fs::file_size(jp, ec);
        const auto db_sz = dir_bytes(mp);
        check(json_sz <= json_plateau + 1024, "JSON grew over cycles", 33);
        check(db_sz <= db_plateau + 262144, "MDBX grew over cycles", 34);
        check(json_sz <= 256u * 1024u, "JSON cap exceeded after cycles", 35);
        check(db_sz <= RoutingStore::kMaxMdbxBytes, "MDBX cap exceeded after cycles", 36);

        // Delete MDBX: next load must rebuild it from the compact JSON dataset.
        fs::remove_all(mp, ec);
        RoutingProfile rebuilt;
        check(RoutingStore::load(jp, mp, rebuilt), "JSON->MDBX rebuild failed", 37);
        check(fs::exists(mp, ec), "MDBX not recreated from JSON", 38);
        check(rebuilt.counts[0][3] == 100000, "rebuilt hot count mismatch", 39);
        // Tail counts intentionally are not in the compact JSON; hot counts survive.
        check(rebuilt.decode_counts[0][3] == 5000, "rebuilt decode count mismatch", 40);
        remove_profile(jp);
    }

    // 3) AdaptiveEngine routing feedback loop + JSON-only round-trip + guards.
    {
        AdaptiveEngine ae2("C:\\models\\qwen3moe-test.gguf", "qwen3moe", "fp-moe");
        const int experts[2] = {3, 7};
        const float scores[2] = {0.6f, 0.4f};
        ae2.record_routing(1, experts, 2, scores);
        ae2.record_routing(1, experts, 2, scores);
        check(ae2.observer().size() >= 2, "observer missing routing", 50);
        check(!ae2.merm().pending_prefetch().empty(), "merm missing prefetch hint", 51);
        ae2.mip().prefill_tok_s = 10.0;
        ae2.mip().decode_tok_s = 20.0;
        const std::string base2 =
            (fs::temp_directory_path() / "rocminfer_adaptive_route").string();
        remove_profile(base2 + ".json");
        ae2.finalize(base2 + ".json");

        AdaptiveEngine ae3("C:\\models\\qwen3moe-test.gguf", "qwen3moe", "fp-moe");
        check(ae3.load_hot(base2 + ".json"), "load_hot failed", 52);
        check(ae3.mip().prefill_tok_s == 10.0 && ae3.mip().decode_tok_s == 20.0,
              "hot-load perf mismatch", 53);
        check(ae3.expert_priority(1, 3) == 2 && ae3.expert_priority(1, 7) == 2 &&
                  ae3.expert_priority(1, 0) == 0 && ae3.expert_priority(0, 0) == 0,
              "hot-load priority mismatch", 54);
        std::size_t snap_routing = 0;
        for (const auto& op : ae3.observer().snapshot())
            if (op.op == "routing") ++snap_routing;

        // JSON-only copy (no MDBX next to it) must import and rebuild MDBX.
        const std::string jpath = base2 + ".jsononly.json";
        std::error_code ec;
        fs::copy_file(base2 + ".json", jpath, fs::copy_options::overwrite_existing, ec);
        check(!ec, "json copy failed", 55);
        AdaptiveEngine ae4("C:\\models\\qwen3moe-test.gguf", "qwen3moe", "fp-moe");
        check(ae4.load_hot(jpath), "json-only load_hot failed", 56);
        check(ae4.expert_priority(1, 3) == 2 && ae4.expert_priority(1, 7) == 2,
              "json-only priority mismatch", 57);
        check(fs::exists(jpath + ".mdbx", ec), "json-only import did not rebuild MDBX", 58);
        remove_profile(jpath);

        AdaptiveEngine ae5("C:\\models\\qwen3moe-test.gguf", "qwen3moe", "different-fp");
        check(!ae5.load_hot(base2 + ".json"), "fingerprint mismatch accepted", 59);

        // Verify MDBX contains the fixed route_counts row for layer 1.
        MDBX_env* env = nullptr;
        mdbx_env_create(&env);
        mdbx_env_set_maxdbs(env, 16);
        check(mdbx_env_open(env, (base2 + ".json.mdbx").c_str(),
                            static_cast<MDBX_env_flags_t>(MDBX_RDONLY), 0644) == 0,
              "route mdbx open fail", 60);
        MDBX_txn* txn = nullptr;
        check(mdbx_txn_begin_ex(env, nullptr, MDBX_TXN_RDONLY, &txn, nullptr) == 0,
              "route mdbx txn fail", 61);
        MDBX_dbi counts_db = 0;
        check(mdbx_dbi_open(txn, "route_counts", static_cast<MDBX_db_flags_t>(0),
                            &counts_db) == 0,
              "route_counts table missing", 62);
        std::uint32_t layer_key = 1;
        MDBX_val rk{&layer_key, 4};
        MDBX_val rv{nullptr, 0};
        check(mdbx_get(txn, counts_db, &rk, &rv) == 0 && rv.iov_len >= 32,
              "layer 1 route row missing", 63);
        mdbx_txn_abort(txn);
        mdbx_env_close(env);
        remove_profile(base2 + ".json");
    }

    // 4) Time-bucketed JSON/MDBX round-trip + consolidation independence.
    {
        const std::string jp =
            (fs::temp_directory_path() / "rocminfer_routing_buckets.json").string();
        const std::string mp = jp + ".mdbx";
        remove_profile(jp);
        RoutingProfile p;
        p.schema = 2;
        p.fingerprint = "fp-buckets";
        p.arch = "qwen35moe";
        p.model = "bucket-test.gguf";
        p.layers = 4;
        p.experts = 64;
        p.top_k = 4;
        p.top_n = 16;
        p.counts.assign(4, std::vector<std::uint32_t>(64, 0));
        p.decode_counts.assign(4, std::vector<std::uint32_t>(64, 0));
        p.counts[0][5] = 100;
        p.decode_counts[0][5] = 50;
        // Bucket 0 (lt_1m): experts 5 (top) and 9 hot.
        auto& b0 = p.time_buckets[0];
        b0.runs = 1;
        b0.routed_calls = 1000;
        b0.total_seconds = 25.0;
        b0.prefill_hot.resize(4);
        b0.decode_hot.resize(4);
        b0.decode_hot[0] = {{5, 100}, {9, 40}};
        // Bucket 3 (lt_10m): experts 5 (top) and 17 hot.
        auto& b3 = p.time_buckets[3];
        b3.runs = 1;
        b3.routed_calls = 5000;
        b3.total_seconds = 420.0;
        b3.prefill_hot.resize(4);
        b3.decode_hot.resize(4);
        b3.decode_hot[0] = {{5, 300}, {17, 120}};

        check(RoutingStore::save(jp, mp, p), "bucket save failed", 70);
        RoutingProfile loaded;
        check(RoutingStore::load(jp, mp, loaded), "bucket mdbx load failed", 71);
        check(loaded.populated_buckets == 2, "expected 2 populated buckets", 72);
        check(loaded.time_buckets[0].runs == 1 && loaded.time_buckets[3].runs == 1,
              "bucket runs lost in MDBX", 73);
        check(loaded.time_buckets[3].decode_hot[0].size() == 2 &&
                  loaded.time_buckets[3].decode_hot[0][1].first == 17,
              "lt_10m bucket content mismatch", 74);
        check(!loaded.common_hot[0].empty() && loaded.common_hot[0][0].first == 5,
              "consolidated_common failed to rank expert 5 first", 75);

        // Update only lt_1m; lt_10m must remain untouched.
        loaded.time_buckets[0].runs += 1;
        loaded.time_buckets[0].routed_calls += 500;
        check(RoutingStore::save(jp, mp, loaded), "bucket update save failed", 76);
        std::error_code ec;
        fs::remove_all(mp, ec);
        RoutingProfile from_json;
        check(RoutingStore::load(jp, mp, from_json), "bucket json->mdbx rebuild failed", 77);
        check(from_json.time_buckets[0].runs == 2 && from_json.time_buckets[3].runs == 1 &&
                  from_json.time_buckets[3].routed_calls == 5000,
              "lt_10m altered or lost on json rebuild", 78);
        check(!from_json.common_hot[0].empty() && from_json.common_hot[0][0].first == 5,
              "json-rebuilt consolidated_common mismatch", 79);
        remove_profile(jp);
    }

    std::printf("adaptive test passed\n");
    return 0;
}
