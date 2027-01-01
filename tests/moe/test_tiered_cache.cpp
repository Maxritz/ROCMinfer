// GPU test for moe::TieredWeightCache (§8.8): VRAM hit/miss, host tier admission and
// eviction protection, active-set epoch protection, warm start, the injected PrefillStager
// ring path and layer residency versions. Uses a tiny synthetic GGUF written on the fly.
#include "moe/tiered_weight_cache.h"

#include "artifact/gguf.h"
#include "artifact/mapped_file.h"
#include "core/device.h"
#include "core/hip_check.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace rocminfer;

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                   \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            ++g_failures;                                                                 \
        }                                                                                  \
    } while (0)

static constexpr int kLayers = 2;
static constexpr int kExperts = 4;
static constexpr int kPlaneBytes = 32; // 8 floats per expert per plane
static constexpr std::uint64_t kPlaneOff[3] = {0, 64, 128};
static constexpr std::uint64_t kSlotBytes = 4096;
static constexpr std::uint64_t kTensorBytes = kExperts * kPlaneBytes;

static float expected_value(int layer, int plane, int expert, int j) {
    return float(((layer * 3 + plane) * kExperts + expert) * 8 + j);
}

static void append_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void append_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void append_str(std::vector<std::uint8_t>& out, const std::string& s) {
    append_u64(out, s.size());
    for (char c : s) out.push_back(static_cast<std::uint8_t>(c));
}

static std::string plane_name(int layer, int plane) {
    static const char* kNames[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    return "blk." + std::to_string(layer) + "." + kNames[plane] + ".weight";
}

static std::string write_synthetic_gguf() {
    const std::size_t tensor_count = std::size_t(kLayers) * 3u;
    std::vector<std::uint8_t> bytes;
    bytes.insert(bytes.end(), {'G', 'G', 'U', 'F'});
    append_u32(bytes, 3); // version
    append_u64(bytes, tensor_count);
    append_u64(bytes, 0); // metadata kv count
    // Tensor directory: offsets are relative to the aligned data section.
    std::uint64_t tensor_offset = 0;
    for (int l = 0; l < kLayers; ++l) {
        for (int p = 0; p < 3; ++p) {
            append_str(bytes, plane_name(l, p));
            append_u32(bytes, 1); // n_dims
            // One tensor per (layer, plane) holds all experts: kExperts * 8 floats.
            append_u64(bytes, std::uint64_t(kExperts) * 8u);
            append_u32(bytes, 0); // GGML_TYPE_F32
            append_u64(bytes, tensor_offset);
            tensor_offset += kTensorBytes;
        }
    }
    const std::size_t align = 32;
    while (bytes.size() % align != 0) bytes.push_back(0);
    // Payload.
    for (int l = 0; l < kLayers; ++l) {
        for (int p = 0; p < 3; ++p) {
            for (int e = 0; e < kExperts; ++e) {
                for (int j = 0; j < 8; ++j) {
                    const float v = expected_value(l, p, e, j);
                    std::uint8_t raw[4];
                    std::memcpy(raw, &v, 4);
                    bytes.insert(bytes.end(), raw, raw + 4);
                }
            }
        }
    }
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "rocminfer_test_tiered_cache.gguf";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    return path.string();
}

static bool verify_slot(Stream& stream, const void* slot, int layer, int expert) {
    if (!slot) return false;
    stream.synchronize();
    std::vector<std::uint8_t> host(kSlotBytes, 0);
    ROCMINFER_HIP_CHECK(hipMemcpy(host.data(), slot, kSlotBytes, hipMemcpyDeviceToHost));
    for (int p = 0; p < 3; ++p) {
        for (int j = 0; j < 8; ++j) {
            const std::uint64_t off = kPlaneOff[p] + std::size_t(j) * 4u;
            float got = 0.0f;
            std::memcpy(&got, host.data() + off, 4);
            if (std::fabs(got - expected_value(layer, p, expert, j)) > 1e-6f) {
                std::fprintf(stderr,
                             "FAIL slot data layer=%d expert=%d plane=%d j=%d got=%g want=%g\n",
                             layer, expert, p, j, got, expected_value(layer, p, expert, j));
                return false;
            }
        }
    }
    return true;
}

static moe::ExpertLayerLayout make_layout(int layer, const artifact::GgufFile& gguf) {
    moe::ExpertLayerLayout lay;
    lay.layer = layer;
    lay.experts = kExperts;
    lay.planes = 3;
    lay.two_bank = false;
    lay.slot_bytes = kSlotBytes;
    for (int p = 0; p < 3; ++p) {
        lay.plane[static_cast<std::size_t>(p)].tensor =
            &gguf.tensor(plane_name(layer, p));
        lay.plane[static_cast<std::size_t>(p)].slice_bytes = kPlaneBytes;
        lay.slot_offset[static_cast<std::size_t>(p)] = kPlaneOff[p];
    }
    return lay;
}

static int run_tests() {
    const std::string gguf_path = write_synthetic_gguf();
    artifact::GgufFile gguf = artifact::parse_gguf_file(gguf_path);
    artifact::MappedFiles files({std::filesystem::path(gguf_path)});
    std::vector<moe::ExpertLayerLayout> layouts;
    for (int l = 0; l < kLayers; ++l) layouts.push_back(make_layout(l, gguf));
    auto make_store = [&]() { return moe::ExpertStore(gguf, files, layouts); };

    Device device;
    auto stream = device.create_stream();

    // Back-to-back direct reads must not overwrite an in-flight pinned source.
    // Warm the scratch allocation first; allocation itself may synchronize HIP.
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * kExperts * kSlotBytes;
        cfg.host_bytes = 0;
        cfg.ring_slots = 0;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({kExperts, kExperts}, {0, 0});
        CHECK(verify_slot(*stream, cache.acquire(1, 0), 1, 0));
        auto backlog = DeviceBuffer::allocate(16u << 20, "tiered_scratch_test");
        for (int i = 0; i < 8; ++i) backlog.zero(*stream);
        const void* slots[kExperts]{};
        for (int e = 0; e < kExperts; ++e) slots[e] = cache.acquire(0, e);
        for (int e = 0; e < kExperts; ++e) CHECK(verify_slot(*stream, slots[e], 0, e));
        CHECK(cache.stats().direct_reads == kExperts + 1);
    }

    // ---- 1. Demand path: disk miss -> host admission -> H2D; then VRAM hit ------------
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({2, 2}, {2, 2});
        CHECK(cache.configured());
        CHECK(cache.vram_quota(0) == 2);
        CHECK(cache.host_quota(1) == 2);

        const std::uint64_t v0 = cache.layer_version(0);
        const void* p = cache.acquire(0, 0);
        CHECK(p != nullptr);
        CHECK(verify_slot(*stream, p, 0, 0));
        CHECK(cache.resident(0, 0));
        CHECK(cache.host_resident(0, 0));
        CHECK(cache.layer_version(0) != v0);
        CHECK(cache.stats().vram_misses == 1);
        CHECK(cache.stats().host_admissions == 1);
        CHECK(cache.stats().h2d_copies >= 1);

        const void* p2 = cache.acquire(0, 0);
        CHECK(p2 == p);
        CHECK(cache.stats().vram_hits == 1);
        CHECK(cache.stats().vram_misses == 1);
    }

    // ---- 2. VRAM active-set protection --------------------------------------------------
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({2, 2}, {2, 2});
        CHECK(cache.acquire(0, 0) != nullptr);
        CHECK(cache.acquire(0, 1) != nullptr);
        CHECK(cache.resident(0, 0) && cache.resident(0, 1));
        // Mark expert 0 as part of the current active set; acquiring the missing expert 2
        // must evict expert 1, not the protected expert 0.
        const int active[] = {0, 2};
        cache.begin_layer_pass(0, active, 2);
        const void* p2 = cache.acquire(0, 2);
        CHECK(p2 != nullptr);
        CHECK(cache.resident(0, 0));
        CHECK(!cache.resident(0, 1));
        CHECK(cache.resident(0, 2));
        CHECK(verify_slot(*stream, cache.slot_ptr(0, 0), 0, 0));
        CHECK(verify_slot(*stream, p2, 0, 2));
        CHECK(cache.residency().stats().active_set_protected_skips > 0);
    }

    // ---- 3. Host tier: epoch protection, consume, eviction of the unconsumed victim -----
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({1, 1}, {2, 2});
        CHECK(cache.prefetch_host(0, 0));
        CHECK(cache.prefetch_host(0, 1));
        CHECK(cache.host_resident(0, 0) && cache.host_resident(0, 1));
        CHECK(cache.resident_host_slots() == 2);
        CHECK(cache.resident_host_bytes() == 2u * kSlotBytes);
        const int active[] = {0, 1};
        cache.begin_layer_pass(0, active, 2);
        // Both host slots are epoch-protected: a third expert cannot be admitted.
        CHECK(!cache.prefetch_host(0, 2));
        CHECK(cache.stats().host_evict_skips_epoch > 0);
        // Consuming expert 1 releases its protection; expert 2 now replaces it, not expert 0.
        cache.consume(0, 1);
        CHECK(cache.prefetch_host(0, 2));
        CHECK(cache.host_resident(0, 0));
        CHECK(!cache.host_resident(0, 1));
        CHECK(cache.host_resident(0, 2));
        CHECK(cache.stats().host_evictions == 1);
        CHECK(cache.stats().host_admissions == 3); // cumulative counter remains cumulative
        CHECK(cache.resident_host_slots() == 2);   // live occupancy remains at the cap
        CHECK(cache.resident_host_bytes() == 2u * kSlotBytes);
        // The host copy has the exact stored plane bytes.
        const std::uint8_t* hp = cache.host_ptr(0, 2);
        CHECK(hp != nullptr);
        float got = 0.0f;
        std::memcpy(&got, hp + kPlaneOff[2] + 4, 4);
        CHECK(std::fabs(got - expected_value(0, 2, 2, 1)) < 1e-6f);
    }

    // ---- 4. Batch host admission reads exact expert planes and respects slot capacity ----
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({1, 1}, {2, 2});
        const int requested[] = {3, 1, 3, 2}; // duplicate 3; only two bounded slots
        CHECK(cache.prefetch_host_batch(0, requested, 4) == 2);
        CHECK(cache.host_resident(0, 3));
        CHECK(cache.host_resident(0, 1));
        CHECK(!cache.host_resident(0, 2));
        for (int expert : {3, 1}) {
            const std::uint8_t* hp = cache.host_ptr(0, expert);
            CHECK(hp != nullptr);
            if (!hp) continue;
            float got = 0.0f;
            std::memcpy(&got, hp + kPlaneOff[2] + 4, 4);
            CHECK(std::fabs(got - expected_value(0, 2, expert, 1)) < 1e-6f);
        }
        CHECK(cache.stats().host_admissions == 2);
        CHECK(cache.stats().host_read_bytes == 2u * kSlotBytes);
        CHECK(cache.resident_host_slots() == 2);
        CHECK(cache.resident_host_bytes() == 2u * kSlotBytes);
    }

    // ---- 5. Async batch admission: reserved slots become visible only after read completion ----
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({1, 1}, {2, 2});
        const int requested[] = {2, 0, 2, 3};
        CHECK(cache.prefetch_host_batch_async(0, requested, 4) == 2);
        // The first lookup joins the read before publishing or returning the host slot.
        CHECK(cache.host_resident(0, 2));
        CHECK(cache.host_resident(0, 0));
        CHECK(!cache.host_resident(0, 3));
        for (int expert : {2, 0}) {
            const std::uint8_t* hp = cache.host_ptr(0, expert);
            CHECK(hp != nullptr);
            if (!hp) continue;
            float got = 0.0f;
            std::memcpy(&got, hp + kPlaneOff[1] + 8, 4);
            CHECK(std::fabs(got - expected_value(0, 1, expert, 2)) < 1e-6f);
        }
        CHECK(cache.stats().host_admissions == 2);
        CHECK(cache.stats().host_read_bytes == 2u * kSlotBytes);
        CHECK(cache.resident_host_slots() == 2);
        CHECK(cache.resident_host_bytes() == 2u * kSlotBytes);
    }

    // ---- 6. Warm-start seed is capped by the byte budget --------------------------------
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({1, 1}, {2, 2});
        // 2 layers x 1 slot per layer fits in 2 * kSlotBytes.
        cache.warm_start({{2, 0}, {3, 1}}, 2 * kSlotBytes);
        CHECK(cache.stats().warm_start_experts == 2);
        CHECK(cache.host_resident(0, 2));
        CHECK(cache.host_resident(1, 3));
        CHECK(!cache.host_resident(0, 0));
    }

    // ---- 6. Injected PrefillStager ring path when there is no host tier ------------------
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * kSlotBytes;
        cfg.host_bytes = 0;
        cfg.ring_slots = 2;
        cfg.io_threads = 1;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        CHECK(cache.stager() != nullptr);
        cache.configure({1, 1}, {0, 0});
        const void* p = cache.acquire(1, 3);
        CHECK(p != nullptr);
        CHECK(verify_slot(*stream, p, 1, 3));
        CHECK(cache.stats().stager_reads == 1);
        CHECK(cache.stats().host_admissions == 0);
    }

    // ---- 7. begin_host_pass protects only the host tier; VRAM stays evictable ------------
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({2, 2}, {2, 2});
        CHECK(cache.acquire(0, 0) != nullptr);
        CHECK(cache.acquire(0, 1) != nullptr);
        CHECK(cache.host_resident(0, 0) && cache.host_resident(0, 1));
        const int active[] = {0, 1};
        cache.begin_host_pass(0, active, 2);
        // Host active set is protected...
        CHECK(!cache.prefetch_host(0, 2));
        CHECK(cache.stats().host_evict_skips_epoch > 0);
        // ...but the VRAM active set is not, so a new expert can evict a VRAM slot and
        // the layer still computes (the batch loop pins acquired experts itself).
        const void* p2 = cache.acquire(0, 2);
        CHECK(p2 != nullptr);
        CHECK(verify_slot(*stream, p2, 0, 2));
        CHECK(cache.resident(0, 2));
        // Consuming an expert releases its host protection.
        cache.consume(0, 0);
        CHECK(cache.prefetch_host(0, 2));
    }

    // ---- 8. VRAM hit must not block/drain an unrelated async host prefetch ---------------
    {
        moe::TieredWeightCache::Config cfg;
        cfg.vram_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        cfg.host_bytes = std::size_t(kLayers) * 2u * kSlotBytes;
        moe::TieredWeightCache cache(make_store(), device, *stream, cfg);
        cache.configure({2, 2}, {2, 2});
        // Put expert 0 in VRAM, then evict host so 2 & 3 are cold disk reads.
        const void* p0 = cache.acquire(0, 0);
        CHECK(p0 != nullptr);
        CHECK(verify_slot(*stream, p0, 0, 0));
        const int want_async[] = {2, 3};
        const int admitted = cache.prefetch_host_batch_async(0, want_async, 2);
        CHECK(admitted >= 1);
        // VRAM hit on expert 0 while {2,3} prefetch is in flight must succeed and preserve data.
        const void* p0_hit = cache.acquire(0, 0);
        CHECK(p0_hit != nullptr);
        CHECK(verify_slot(*stream, p0_hit, 0, 0));
        // Now acquire the async-prefetched experts and verify byte-exact contents.
        const void* p2 = cache.acquire(0, 2);
        CHECK(p2 != nullptr);
        CHECK(verify_slot(*stream, p2, 0, 2));
        const void* p3 = cache.acquire(0, 3);
        CHECK(p3 != nullptr);
        CHECK(verify_slot(*stream, p3, 0, 3));
    }

    std::filesystem::remove(std::filesystem::path(gguf_path));
    if (g_failures != 0) {
        std::fprintf(stderr, "tiered_cache: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("tiered_cache: all checks passed\n");
    return 0;
}

int main() {
    try {
        return run_tests();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tiered_cache exception: %s\n", e.what());
        return 1;
    }
}
