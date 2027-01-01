#include "runtime/gguf_runtime.h"
#include "runtime/gguf_runtime_impl.h"
#include "families/registry.h"
#include "families/qwen35moe/config.h"
#include "families/qwen35moe/layers.h"
#include "runtime/ds41_select.h"
#include "kv/paged_kv_pool.h"
#include "runtime/multi_seq_kv.h"

#include "artifact/mapped_file.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"
#include "ops/ggml_host.h"
#include "ops/ggml_requant.h"
#include "ops/ds41_kernels.h"
#include "ops/qwen4_kernels.h"
#include "ops/extra_kernels.h"
#include "ops/inkling2_kernels.h"
#include "ops/dflash2_kernels.h"
#include "ops/ds4_mtp_kernels.h"
#include "ops/hy4_kernels.h"

#include "nlohmann/json.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <optional>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>


namespace rocminfer {
// Commits one generated token: records it and forwards it to the streaming
// callback when one is installed.



GenericRuntime::GenericRuntime(EngineOptions options, const Device& device, Stream& stream,
                               Trace& trace, const rocminfer::artifact::GgufFile& gguf)
    : impl_(std::make_unique<Impl>(std::move(options), device, stream, trace, gguf)) {}
GenericRuntime::~GenericRuntime() = default;

const text::GgufTokenizer& GenericRuntime::tokenizer() const { return impl_->tokenizer; }
const std::string& GenericRuntime::architecture() const { return impl_->arch; }
std::string GenericRuntime::startup_report() const { return impl_->startup_report(); }

void GenericRuntime::reset_state() { impl_->reset_state(); }

void GenericRuntime::set_moe_route_observer(std::function<void(int, const int*, const float*, int)> hook) {
    impl_->adaptive_moe_route_hook = std::move(hook);
}

void GenericRuntime::set_moe_expert_priority(std::function<int(int, int)> hook) {
    impl_->adaptive_expert_priority = std::move(hook);
}
void GenericRuntime::set_moe_route_counts_sink(
    std::function<void(int, const std::uint32_t*, int)> hook) {
    impl_->adaptive_route_counts_hook = std::move(hook);
}
void GenericRuntime::set_hot_set_callback(std::function<std::vector<int>(int, int)> hook) {
    impl_->adaptive_hot_set_hook = std::move(hook);
}
void GenericRuntime::set_error_callback(
    std::function<std::string(int, const std::string&, int, int)> hook) {
    impl_->adaptive_error_hook = std::move(hook);
}
void GenericRuntime::set_inference_callback(
    std::function<void(bool, std::uint64_t, std::uint64_t)> hook) {
    impl_->adaptive_inference_hook = std::move(hook);
}
void GenericRuntime::set_ivac_callback(
    std::function<double(int, const float*, const float*, std::size_t)> hook) {
    impl_->adaptive_ivac_hook = std::move(hook);
}
GenericRuntime::AutotuneResult GenericRuntime::autotune_inner_loop(
    const std::vector<int>& calib_ids) {
    return impl_->autotune_inner_loop(calib_ids);
}
void GenericRuntime::set_inner_loop(int r, int start, int end) {
    impl_->set_inner_loop(r, start, end);
}
int GenericRuntime::total_layers() const {
    return impl_->total_layers();
}
void GenericRuntime::flush_adaptive_route_counts() {
    impl_->flush_adaptive_route_hist();
}

void GenericRuntime::write_metadata() {
    if (!impl_->trace.enabled()) return;
    auto& tr = impl_->trace;
    const auto& f = impl_->device.facts();
    tr.metadata("runtime", "rdna2 generic streaming GGUF runtime");
    tr.metadata("architecture", impl_->arch);
    tr.metadata("model_path", impl_->options.model_path.string());
    tr.metadata("gguf_shards", std::to_string(impl_->gguf.parts.size()));
    tr.metadata("gguf_file_bytes", std::to_string(impl_->gguf.file_size));
    tr.metadata("gguf_tensors", std::to_string(impl_->gguf.tensors.size()));
    tr.metadata("vram_weight_cache_mib", std::to_string(impl_->cache_budget_mib));
    tr.metadata("host_expert_cache_mib", std::to_string(impl_->cache->host_budget_bytes() >> 20));
    tr.metadata("query_plan_seconds", std::to_string(impl_->options.query_plan_seconds));
    tr.metadata("cache_budget_bytes", std::to_string(impl_->cache->budget_bytes()));
    tr.metadata("cache_pinned_bytes", std::to_string(impl_->cache->pinned_bytes()));
    tr.metadata("cache_resident_expert_vram_bytes",
                std::to_string(impl_->cache->vram_bytes_used()));
    tr.metadata("cache_host_filled_bytes", std::to_string(impl_->cache->host_filled_bytes()));
    tr.metadata("host_slab_bytes", std::to_string(impl_->cache->host_slab_bytes_allocated()));
    tr.metadata("host_slab_allocs", std::to_string(impl_->cache->host_slab_allocations()));
    tr.metadata("kv_bytes", std::to_string(impl_->kv_bytes_total));
    tr.metadata("workspace_bytes", std::to_string(impl_->workspace_bytes_total));
    {
        std::error_code ec;
        const std::filesystem::path jp =
            std::filesystem::path(impl_->options.model_path.string() + ".adaptive.json");
        const std::filesystem::path mp(jp.string() + ".mdbx");
        if (std::filesystem::exists(jp, ec) && !ec) {
            const auto sz = std::filesystem::file_size(jp, ec);
            if (!ec) tr.metadata("routing_profile_json_bytes", std::to_string(sz));
        }
        if (std::filesystem::exists(mp, ec) && !ec) {
            std::uint64_t total = 0;
            if (std::filesystem::is_directory(mp, ec) && !ec) {
                for (const auto& e : std::filesystem::recursive_directory_iterator(mp, ec)) {
                    if (ec) break;
                    if (!e.is_regular_file(ec) || ec) continue;
                    const auto sz = e.file_size(ec);
                    if (!ec) total += sz;
                }
            } else {
                const auto sz = std::filesystem::file_size(mp, ec);
                if (!ec) total = sz;
            }
            tr.metadata("routing_profile_mdbx_bytes", std::to_string(total));
        }
    }
    tr.metadata("weight_storage",
                "read-only GGUF shards; pinned dense VRAM + heat-aware VRAM tile pool + bounded "
                "host RAM tile cache + positioned disk reads");
    tr.metadata("kernel_policy",
                std::string("dense=") + impl_->kernel_policy_.dense_route +
                    " moe=" + impl_->kernel_policy_.moe_route +
                    " a8_x2=" + (impl_->kernel_policy_.a8_x2 ? "1" : "0") +
                    " q8_tiled=" + (impl_->kernel_policy_.q8_tiled ? "1" : "0"));
    tr.metadata("gpu", f.name + " (" + f.gfx + "), " + std::to_string(f.compute_units) +
                           " hip MP, VRAM " + std::to_string(f.vram_total));
    if (families::family_kind(impl_->arch) == families::FamilyKind::deepseek41 /*deepseek41*/ ||
        families::family_kind(impl_->arch) == families::FamilyKind::deepseek4 /*deepseek4*/) {
        tr.metadata("kv_profile",
                    "window FP8 E4M3/E8M0 ring (256 rows/layer); compressed latents FP4 E2M1/E4M3; "
                    "indexer keys FP4 E2M1/E8M0; Engram IQ4_NL table read from mapped shard");
    } else if (families::family_kind(impl_->arch) == families::FamilyKind::deepseek2 /*deepseek2*/) {
        tr.metadata("kv_profile", "BF16 latent cache [layer][context][576]");
    } else if (families::family_kind(impl_->arch) == families::FamilyKind::qwen4exp /*qwen4exp*/) {
        const std::string extra =
            "; GDN FP32 recurrent state 60 MiB + conv state; PLE table read from disk shard 2";
        if (impl_->multi_seq_kv) {
            tr.metadata("kv_profile",
                        std::string("QSA BF16 K/V in shared 4 KiB paged pool (") +
                            std::to_string(impl_->multi_seq_kv->pool.pool_pages) +
                            " pages, " + std::to_string(impl_->options.max_sequences) +
                            " sequences) + per-sequence GDN/PLE state" + extra);
        } else if (impl_->q4_kv_rot4) {
            tr.metadata("kv_profile",
                        "QSA " + impl_->q4_kv_mode_name +
                            " K/V caches (10 layers + MTP)" + extra);
        } else if (impl_->q4_kv_int8) {
            tr.metadata("kv_profile", "QSA int8 per-head K/V caches (10 layers + MTP)" + extra);
        } else if (impl_->q4_kv_paged && impl_->q4_kv_paged_rot && impl_->q4_kv_evict) {
            tr.metadata("kv_profile",
                        "QSA " + impl_->q4_kv_mode_name +
                            " K/V in 4 KiB host-backed LRU pool (" +
                            std::to_string(impl_->kv_pool.pool_pages) +
                            " pages) with async prefetch/indexed page tables" + extra);
        } else if (impl_->q4_kv_paged && impl_->q4_kv_paged_rot) {
            tr.metadata("kv_profile",
                        "QSA " + impl_->q4_kv_mode_name +
                            " K/V in 4 KiB paged shared slab pool" + extra);
        } else if (impl_->q4_kv_paged && impl_->q4_kv_evict) {
            tr.metadata("kv_profile",
                        std::string("QSA BF16 K/V in 4 KiB host-backed LRU pool (") +
                            std::to_string(impl_->kv_pool.pool_pages) +
                            " pages) with async prefetch/indexed page tables" + extra);
        } else if (impl_->q4_kv_paged) {
            tr.metadata("kv_profile", "QSA BF16 K/V in 4 KiB paged shared slab pool" + extra);
        } else {
            tr.metadata("kv_profile", "QSA BF16 K/V caches (10 layers + MTP)" + extra);
        }
    } else if (families::family_kind(impl_->arch) == families::FamilyKind::laguna /*laguna*/) {
        if (impl_->lag_kv_evict) {
            tr.metadata("kv_profile",
                        std::string("Laguna BF16 K/V in 4 KiB host-backed LRU pool (") +
                            std::to_string(impl_->kv_pool.pool_pages) +
                            " pages) with async prefetch; DFlash caches unchanged");
        } else if (impl_->generic_kv_rot4) {
            tr.metadata("kv_profile",
                        impl_->generic_kv_mode_name +
                            " K/V; full-attention layers flat [context], sliding-window "
                            "layers ring-buffered");
        } else {
            tr.metadata("kv_profile",
                        "BF16 K/V; full-attention layers flat [context], sliding-window layers "
                        "ring-buffered to a power-of-two >= window+chunk rows");
        }
    } else if (impl_->generic_kv_rot4) {
        tr.metadata("kv_profile", impl_->generic_kv_mode_name + " K/V");
    } else {
        tr.metadata("kv_profile", "BF16 K / BF16 V");
    }
    tr.metadata("effective_chunk", std::to_string(impl_->chunk_capacity));
    if (impl_->dflash_active) {
        std::string tl;
        for (int id : impl_->dflash_target_layers)
            tl += (tl.empty() ? "" : ",") + std::to_string(id);
        tr.metadata("dflash_model_path", impl_->options.dflash_model_path.string());
        tr.metadata("dflash_block_size", std::to_string(impl_->dflash_block_size));
        tr.metadata("dflash_window", std::to_string(impl_->dflash_window));
        tr.metadata("dflash_target_layers", tl);
        tr.metadata("dflash_vram_bytes", std::to_string(impl_->dflash_vram_estimate));
    }
    tr.note_allocations();
}

std::vector<float> GenericRuntime::score_tokens(const std::vector<int>& tokens, int first_target) {
    auto& im = *impl_;
    if (tokens.empty()) throw std::invalid_argument("score_tokens: empty token list");
    if (first_target < 0 || first_target > static_cast<int>(tokens.size()))
        throw std::invalid_argument("score_tokens: invalid first_target");
    if (static_cast<int>(tokens.size()) > im.options.max_context)
        throw std::invalid_argument("score_tokens: token list exceeds max_context");
    for (int id : tokens) {
        if (id < 0 || id >= im.vocab_size())
            throw std::invalid_argument("score_tokens: token id out of range");
    }
    im.reset_state();
    if (im.multi_seq_kv) im.multi_seq_id = 0;
    const int N = static_cast<int>(tokens.size());
    std::vector<float> out;
    std::vector<float> logits(static_cast<std::size_t>(im.vocab_size()));
    const int valid = static_cast<int>(im.tokenizer.public_token_count());
    for (int p = 0; p < N; ++p) {
        im.forward({tokens[static_cast<std::size_t>(p)]}, p);
        if (p + 1 < N && p + 1 >= first_target) {
            const float* hidden = im.x_buf.as<float>() + 0;
            im.logits_for_hidden(hidden);
            im.copy_logits_to_host(logits.data(), im.vocab_size());
            double max_v = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < valid; ++i)
                max_v = std::max(max_v, double(logits[static_cast<std::size_t>(i)]));
            double sum = 0.0;
            for (int i = 0; i < valid; ++i)
                sum += std::exp(double(logits[static_cast<std::size_t>(i)]) - max_v);
            const double lse = max_v + std::log(sum);
            out.push_back(static_cast<float>(
                double(logits[static_cast<std::size_t>(tokens[static_cast<std::size_t>(p + 1)])]) -
                lse));
        }
    }
    return out;
}

std::vector<float> GenericRuntime::score_logits(const std::vector<int>& tokens,
                                                int first_target) {
    auto& im = *impl_;
    if (tokens.empty()) throw std::invalid_argument("score_logits: empty token list");
    if (first_target < 1 || first_target > static_cast<int>(tokens.size()))
        throw std::invalid_argument("score_logits: first_target must be in [1, tokens.size()]");
    if (static_cast<int>(tokens.size()) > im.options.max_context)
        throw std::invalid_argument("score_logits: token list exceeds max_context");
    for (int id : tokens)
        if (id < 0 || id >= im.vocab_size())
            throw std::invalid_argument("score_logits: token id out of range");
    im.reset_state();
    if (im.multi_seq_kv) im.multi_seq_id = 0;
    const int N = static_cast<int>(tokens.size());
    const int valid = static_cast<int>(im.tokenizer.public_token_count());
    std::vector<float> out;
    out.reserve(static_cast<std::size_t>(N - first_target) * static_cast<std::size_t>(valid));
    std::vector<float> logits(static_cast<std::size_t>(im.vocab_size()));
    for (int p = 0; p < N; ++p) {
        im.forward({tokens[static_cast<std::size_t>(p)]}, p);
        if (p + 1 < N && p + 1 >= first_target) {
            const float* hidden = im.x_buf.as<float>();
            im.logits_for_hidden(hidden);
            im.copy_logits_to_host(logits.data(), im.vocab_size());
            out.insert(out.end(), logits.begin(), logits.begin() + valid);
        }
    }
    return out;
}

GenerationResult GenericRuntime::generate_tokens(std::vector<int> prompt_ids,
                                                 const GenerationOptions& go) {
    auto& im = *impl_;
    if (im.multi_seq_kv) {
        auto out = im.generate_multi_tokens({prompt_ids}, {go});
        return std::move(out[0]);
    }
    if (prompt_ids.empty()) throw std::invalid_argument("prompt must not be empty");
    for (int id : prompt_ids) {
        if (id < 0 || id >= im.vocab_size())
            throw std::invalid_argument("prompt token id outside model vocabulary");
    }
    if (static_cast<int>(prompt_ids.size()) > im.options.max_context)
        throw std::invalid_argument("prompt exceeds max_context");
    GenerationResult result;
    result.prompt_token_ids = prompt_ids;
    result.prefill_tokens = static_cast<int>(prompt_ids.size());
    const double total_start = now_seconds();
    // Adaptive inference boundary: publish InferenceStarted event and sync URIM
    // resource telemetry from cache stats. The adaptive engine uses this to
    // track resource pressure and emit typed events without per-token overhead.
    if (im.adaptive_inference_hook) {
        const std::uint64_t vram_used = im.cache ? im.cache->vram_bytes_used() : 0;
        const std::uint64_t host_used = im.cache ? im.cache->host_filled_bytes() : 0;
        im.adaptive_inference_hook(true, vram_used, host_used);
    }
    im.reset_state();
    if (im.plan_layers > 0 && im.plan_experts > 0) {
        const std::size_t total =
            static_cast<std::size_t>(im.plan_layers) *
            static_cast<std::size_t>(im.plan_experts);
        im.plan_counts.assign(total, 0u);
        im.decode_plan_counts.assign(total, 0u);
    }
    im.decode_phase_active = false;

    const auto& tok = im.tokenizer;
    const int valid_tokens = static_cast<int>(tok.public_token_count());
    std::vector<float> logits(static_cast<std::size_t>(im.vocab_size()));
    auto logit_top5 = [&](const char* tag, int pos_tag, const float* row, int count) {
        if (!std::getenv("ROCMINFER_RDNA2_LOGIT_LOG")) return;
        int bi[5] = {-1, -1, -1, -1, -1};
        float bv[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (int v = 0; v < count; ++v) {
            const float x = row[v];
            for (int k = 0; k < 5; ++k) {
                if (x > bv[k]) {
                    for (int j = 4; j > k; --j) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; }
                    bv[k] = x; bi[k] = v;
                    break;
                }
            }
        }
        std::fprintf(stderr, "[logit] %s pos=%d:", tag, pos_tag);
        for (int k = 0; k < 5; ++k) std::fprintf(stderr, " %d(%.4f)", bi[k], bv[k]);
        std::fprintf(stderr, "\\n");
    };
    int pos = 0;
    const bool logit_debug = std::getenv("ROCMINFER_RDNA2_LOGIT_LOG") != nullptr;
    // Sampling: when temperature > 0, use stochastic sampling instead of argmax.
    // Seed the RNG once from GenerationOptions::seed (0 → already clock-seeded).
    const bool use_sampling = go.temperature > 0.0f;
    if (use_sampling && !im.sample_rng_seeded_) {
        if (go.seed != 0) im.sample_rng_.seed(go.seed);
        im.sample_rng_seeded_ = true;
    }
    const auto run_head = [&](const float* hidden_row) -> int {
        if (use_sampling) {
            im.logits_for_hidden(hidden_row);
            im.copy_logits_to_host(logits.data(), im.vocab_size());
            if (logit_debug) logit_top5("head", pos, logits.data(), valid_tokens);
            return im.sample_token_host(logits.data(), valid_tokens,
                                        go.temperature, go.top_k, go.top_p);
        }
        im.logits_for_hidden(hidden_row);
        if (logit_debug) {
            im.copy_logits_to_host(logits.data(), im.vocab_size());
            logit_top5("head", pos, logits.data(), valid_tokens);
            return im.argmax_logits_host(logits.data(), valid_tokens);
        }
        std::int32_t id = 0;
        im.argmax_logits_rows_to_host(&id, 1, valid_tokens);
        return static_cast<int>(id);
    };

    const bool dflash_use = im.dflash_active && families::family_kind(im.arch) == families::FamilyKind::laguna /*laguna*/;
    const bool q4_mtp_use = families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/ && im.q4_mtp_available &&
                            im.options.mtp_draft_tokens > 0 && go.max_new_tokens > 1;
    const bool q35_mtp_use = families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ && im.q35m_mtp_available &&
                             im.q35m_mtp_active && im.options.mtp_draft_tokens > 0 &&
                             go.max_new_tokens > 1;
    const bool ink_ds_use = families::family_kind(im.arch) == families::FamilyKind::inkling2 /*inkling2_loop*/ && im.ink_ds_available &&
                            im.ink_ds_active && im.options.mtp_draft_tokens > 0 &&
                            go.max_new_tokens > 1;
    const bool q35_df2_use = families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ && im.q35m_df2_available &&
                             im.q35m_df2_active && im.options.mtp_draft_tokens > 0 &&
                             go.max_new_tokens > 1;
    const bool q4_df2_muse =
        families::family_kind(im.arch) == families::FamilyKind::dense && im.dense.muse;
    const bool q4_df2_arch =
        families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/ ||
        q4_df2_muse;
    const int q4_df2_requested =
        im.options.mtp_draft_tokens > 0
            ? im.options.mtp_draft_tokens
            : (im.options.dflash_draft_tokens > 0
                   ? im.options.dflash_draft_tokens
                   : (q4_df2_muse && !im.options.dflash_model_path.empty() ? 3 : 0));
    const bool q4_df2_use = q4_df2_arch && im.q4_df2_available && im.q4_df2_active &&
                             q4_df2_requested > 0 && go.max_new_tokens > 1;
    const bool ds4_mtp_use = families::family_kind(im.arch) == families::FamilyKind::deepseek4 /*deepseek4*/ && im.ds4_mtp_available &&
                             im.ds4_mtp_active && im.options.mtp_draft_tokens > 0 &&
                             go.max_new_tokens > 1;
    const bool mtp_use =
        q4_mtp_use || q35_mtp_use || ink_ds_use || q35_df2_use || q4_df2_use || ds4_mtp_use;
    // Do not let an explicitly requested MTP width silently degrade to ordinary decode.
    // The CLI option is a request for an active draft path, not a generic speculation
    // toggle; callers need a clear failure when this model/build has no compatible draft.
    if (im.options.mtp_draft_tokens > 0 && go.max_new_tokens > 1 && !mtp_use) {
        throw std::runtime_error(
            "MTP speculation was requested, but no active compatible draft path is available "
            "for architecture '" + im.arch + "'. Provide a supported MTP companion or use a "
            "model with embedded MTP weights; ordinary decode was not started.");
    }
    // Prefill touches the combined prompt+decode distribution; decode benefits from keeping
    // the decode-only hot set protected and the remaining slots free as a live LRU cache.
    const bool pin_phases =
        im.cache && std::getenv("ROCMINFER_RDNA2_NO_PIN_PHASES") == nullptr;
    if (pin_phases) im.cache->rebuild_protected_pins(true);
    const double prefill_start = now_seconds();
    int last_row = 0;
    const int prompt_len = static_cast<int>(prompt_ids.size());
    int prefill_step = 0;
    im.deepseek41_begin_prefill();
    int prefix_next = -1;
    const bool prefix_cache = std::getenv("ROCMINFER_RDNA2_PREFIX_CACHE") != nullptr;
    if (prefix_cache && im.prefix_cache_ready()) {
        int hit = 0;
        const int entry = im.prefix_lookup(prompt_ids, &hit);
        if (entry >= 0 && hit > 0) {
            im.prefix_restore(entry);
            pos = hit;
            const int cached_next = im.prefix_snaps[static_cast<std::size_t>(entry)].next;
            if (hit == prompt_len && cached_next >= 0) prefix_next = cached_next;
        }
    }
    while (pos < prompt_len) {
        int T = std::min(im.chunk_capacity, prompt_len - pos);
        if (dflash_use && im.dflash_capture_rows > 0)
            T = std::min(T, static_cast<int>(im.dflash_capture_rows));
        std::vector<int> ids(prompt_ids.begin() + pos, prompt_ids.begin() + pos + T);
        im.trace.set_step("prefill", prefill_step++);
        if (dflash_use) im.dflash_capture_armed = true;
        im.forward(ids, pos);
        if (dflash_use) {
            im.dflash_capture_armed = false;
            im.dflash_process_captured(T, pos);
        }
        if (mtp_use) {
            if (families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/) {
                if (q4_mtp_use) im.q4_mtp_feed_prompt_chunk(ids, pos);
            } else if (families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/)
                im.q35m_mtp_feed_prompt_chunk(ids, pos);
            else if (families::family_kind(im.arch) == families::FamilyKind::deepseek4 /*deepseek4*/)
                im.ds4_mtp_capture_hidden(pos, T);
        }
        if (ink_ds_use) im.ink_ds_inject(T, pos);
        if (q35_df2_use) im.q35m_df2_inject(T, pos);
        if (q4_df2_use) im.q4_df2_inject(T, pos);
        last_row = T - 1;
        pos += T;
    }
    if (families::family_kind(im.arch) == families::FamilyKind::deepseek41 /*deepseek41*/ && im.ds41_bounded_replay) {
        const int replay_T = im.deepseek41_replay_prefill(prompt_ids, prompt_len, prefill_step);
        if (replay_T > 0) last_row = replay_T - 1;
    }
    im.trace.set_step("plan", 0);
    if (im.options.query_plan_seconds > 0.0) im.plan_query_cache();
    const int hidden = families::family_kind(im.arch) == families::FamilyKind::laguna /*laguna*/ ? im.lag.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::qwen3moe /*qwen3moe*/ ? im.q3.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ ? im.q35m.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::qwen35 /*qwen35*/ ? im.q35d.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::k2 /*k2-horizon*/ ? im.k2.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::deepseek2 /*deepseek2*/ ? im.ds2.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::deepseek41 /*deepseek41*/ ? im.ds41.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::deepseek4 /*deepseek4*/ ? im.ds41.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::inkling2 /*inkling2_loop*/ ? im.ink.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/ ? im.q4.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::gemma4 /*gemma4*/ ? im.gemma4.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::flint /*flint*/ ? im.flint.hidden
                      : families::family_kind(im.arch) == families::FamilyKind::hy4 /*hy_v4_flash*/ ? im.hy4.hidden
                      : (families::family_kind(im.arch) == families::FamilyKind::dense /*llama*/ || families::family_kind(im.arch) == families::FamilyKind::dense /*qwen2*/ || families::family_kind(im.arch) == families::FamilyKind::dense /*bitnet*/)
                          ? im.dense.hidden : 0;
    if (std::getenv("ROCMINFER_RDNA2_DEBUG_PREFILL") && families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/) {
        std::vector<float> dbg_rows(std::size_t(last_row + 1) * hidden);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(dbg_rows.data(), im.x_buf.data(),
                                        dbg_rows.size() * 4, hipMemcpyDeviceToHost,
                                        im.stream.handle()));
        im.stream.synchronize();
        for (int r = 0; r <= last_row; ++r) {
            const float* row = dbg_rows.data() + std::size_t(r) * hidden;
            double ss = 0.0;
            int nan = 0;
            for (int d = 0; d < hidden; ++d) {
                const float v = row[d];
                if (!(v == v)) ++nan; else ss += double(v) * double(v);
            }
            std::fprintf(stderr, "[pnorm] %d norm=%.5f nan=%d head=%.5f %.5f %.5f\\n", r,
                         std::sqrt(ss), nan, row[0], row[1], row[2]);
            im.logits_for_hidden(im.x_buf.as<float>() + std::size_t(r) * hidden);
            im.copy_logits_to_host(logits.data(), im.vocab_size());
            logit_top5("prow", r, logits.data(), valid_tokens);
        }
    }
    int next = prefix_next >= 0
                   ? prefix_next
                   : run_head(im.x_buf.as<float>() + std::size_t(last_row) * hidden);
    if (ds4_mtp_use) im.ds4_mtp_seed(prompt_ids);
    const double prefill_end = now_seconds();
    result.prefill_seconds = prefill_end - prefill_start;
    if (prefix_cache && im.prefix_cache_ready())
        im.prefix_capture(prompt_ids, next);

    std::vector<int> stop_ids = go.stop_token_ids;
    if (stop_ids.empty()) {
        stop_ids.push_back(tok.eos_token_id());
        stop_ids.push_back(tok.pad_token_id());
        if (tok.eot_token_id() >= 0) stop_ids.push_back(tok.eot_token_id());
    }
    auto is_stop = [&](int id) {
        return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end();
    };
    if (pin_phases) im.cache->rebuild_protected_pins(false);
    if (im.cache) im.cache->reseed_live_heat(8.0f);
    im.decode_phase_active = true;
    const double decode_start = now_seconds();
    int decode_step = 0;
    const bool spec_arch = families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/ || families::family_kind(im.arch) == families::FamilyKind::deepseek2 /*deepseek2*/ ||
                           families::family_kind(im.arch) == families::FamilyKind::qwen3moe /*qwen3moe*/ || families::family_kind(im.arch) == families::FamilyKind::deepseek41 /*deepseek41*/ ||
                           families::family_kind(im.arch) == families::FamilyKind::laguna /*laguna*/;
    const int lookup_max =
        (!dflash_use && spec_arch && im.options.lookup_draft_tokens > 0)
            ? std::min(7, im.options.lookup_draft_tokens)
            : 0;
    const int df2_max = q4_df2_use ? std::min(7, q4_df2_requested) : 0;
    const int mtp_max = (mtp_use && im.options.mtp_draft_tokens > 0)
                             ? std::min(7, im.options.mtp_draft_tokens)
                             : 0;
    const int spec_max = std::max(std::max(lookup_max, mtp_max), df2_max);
    const bool use_mtp_drafts = mtp_max > 0 || df2_max > 0;
    std::vector<int> history;
    std::vector<float> verify_logits;
    std::vector<std::int32_t> verify_ids;
    // Per-draft-position acceptance (2601.11580: acceptance varies by position, so the
    // aggregate counter is not enough to choose a width). Index r = draft position.
    std::uint64_t spec_pos_verified[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::uint64_t spec_pos_accepted[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (spec_max > 0) history = prompt_ids;
    while (static_cast<int>(result.output_token_ids.size()) < go.max_new_tokens) {
        const int token = next;
        if (is_stop(token)) {
            result.hit_stop = true;
            break;
        }
        emit_token(result, go, token);
        if (static_cast<int>(result.output_token_ids.size()) >= go.max_new_tokens) break;
        if (pos >= im.options.max_context) {
            result.hit_stop = true;
            break;
        }
        if (dflash_use) {
            const int remaining =
                go.max_new_tokens - static_cast<int>(result.output_token_ids.size());
            int draft_cap = im.options.dflash_draft_tokens > 0
                                ? im.options.dflash_draft_tokens
                                : 3;
            draft_cap = std::max(0, std::min(draft_cap, im.dflash_block_size - 1));
            const int want = std::max(
                0, std::min({draft_cap, remaining, im.options.max_context - pos - 1}));
            std::vector<int> drafts;
            if (want > 0) {
                im.trace.set_step("draft", decode_step);
                drafts = im.dflash_draft(token, pos, want);
            }
            if (!drafts.empty()) {
                const int K = 1 + static_cast<int>(drafts.size());
                std::vector<int> batch;
                batch.reserve(static_cast<std::size_t>(K));
                batch.push_back(token);
                for (int d : drafts) batch.push_back(d);
                im.trace.set_step("verify", decode_step++);
                im.dflash_capture_armed = true;
                im.forward(batch, pos);
                im.dflash_capture_armed = false;
                ++im.prof_spec_batches;
                im.prof_spec_verified += static_cast<std::uint64_t>(K);
                const int V = im.vocab_size();
                im.logits_rows(im.x_buf.as<float>(), K);
                verify_ids.assign(static_cast<std::size_t>(K), 0);
                if (logit_debug) {
                    verify_logits.resize(static_cast<std::size_t>(K) * std::size_t(V));
                    im.copy_logits_rows_to_host(verify_logits.data(), K * V);
                    for (int r = 0; r < K; ++r)
                        logit_top5("verify", pos + r,
                                   verify_logits.data() + std::size_t(r) * V, valid_tokens);
                    for (int r = 0; r < K; ++r) {
                        const float* row =
                            verify_logits.data() + std::size_t(r) * std::size_t(V);
                        int cand = 0;
                        float best = row[0];
                        for (int v = 1; v < valid_tokens; ++v) {
                            if (row[v] > best) { best = row[v]; cand = v; }
                        }
                        verify_ids[static_cast<std::size_t>(r)] = cand;
                    }
                } else {
                    im.argmax_logits_rows_to_host(verify_ids.data(), K, valid_tokens);
                }
                int accepted = 1;
                int next_after = -1;
                bool done = false;
                for (int r = 0; r < K; ++r) {
                    const int cand = verify_ids[static_cast<std::size_t>(r)];
                    if (r < K - 1) {
                        const int d = batch[static_cast<std::size_t>(r + 1)];
                        if (cand == d) {
                            if (is_stop(d)) { result.hit_stop = true; done = true; break; }
                            emit_token(result, go, d);
                            ++accepted;
                            if (static_cast<int>(result.output_token_ids.size()) >=
                                go.max_new_tokens) {
                                done = true;
                                break;
                            }
                        } else {
                            next_after = cand;
                            break;
                        }
                    } else {
                        next_after = cand;
                    }
                }
                if (std::getenv("ROCMINFER_RDNA2_SPEC_LOG")) {
                    std::fprintf(stderr,
                                 "[spec] pos=%d out=%zu K=%d accepted=%d next=%d done=%d "
                                 "batch=",
                                 pos, result.output_token_ids.size(), K, accepted, next_after,
                                 int(done));
                    for (int x : batch) std::fprintf(stderr, "%d,", x);
                    std::fprintf(stderr, " cand=");
                    for (int r = 0; r < K; ++r)
                        std::fprintf(stderr, "%d,", int(verify_ids[static_cast<std::size_t>(r)]));
                    std::fprintf(stderr, "\n");
                }
                if (done) break;
                if (next_after < 0)
                    throw std::runtime_error("DFlash verification produced no next token");
                im.prof_spec_accepted += static_cast<std::uint64_t>(accepted);
                im.dflash_process_captured(accepted, pos);
                next = next_after;
                pos += accepted;
                continue;
            }
            im.trace.set_step("decode", decode_step++);
            im.dflash_capture_armed = true;
            // Per-token adaptive looping (TaH2 arXiv:2609.35748, training-free):
            // the first decode token is a probe (R=0); after each token we
            // measure max-softmax confidence and set R for the next token —
            // loop only when the model is uncertain (below threshold).
            if (im.per_token_loop_ && im.per_token_base_r_ < 0) {
                im.per_token_base_r_ = (im.autotune_best_r_ > 0)
                    ? im.autotune_best_r_ : im.inner_loop_r_;
                im.inner_loop_r_ = 0; // first token: probe, no loop
            }
            im.forward({token}, pos);
            im.dflash_capture_armed = false;
            im.dflash_process_captured(1, pos);
            ++pos;
            if (im.per_token_loop_ && im.per_token_base_r_ > 0) {
                // Single D2H copy gives us the token + confidence for the gate.
                im.logits_for_hidden(im.x_buf.as<float>());
                im.copy_logits_to_host(logits.data(), im.vocab_size());
                next = use_sampling
                    ? im.sample_token_host(logits.data(), valid_tokens,
                                           go.temperature, go.top_k, go.top_p)
                    : im.argmax_logits_host(logits.data(), valid_tokens);
                const float conf =
                    im.max_softmax_confidence(logits.data(), valid_tokens);
                im.inner_loop_r_ = (conf < im.loop_confidence_threshold_)
                    ? im.per_token_base_r_ : 0;
                if (std::getenv("ROCMINFER_RDNA2_LOOP_DEBUG"))
                    std::fprintf(stderr,
                        "[loop-per-token] pos=%d conf=%.3f → R=%d%s\n",
                        pos - 1, conf, im.inner_loop_r_,
                        im.inner_loop_r_ > 0 ? " (loop)" : "");
            } else {
                next = run_head(im.x_buf.as<float>());
            }
            continue;
        }
        if (spec_max > 0) {
            const int remaining = go.max_new_tokens - static_cast<int>(result.output_token_ids.size());
            const int active_max = mtp_max > 0 ? mtp_max : (df2_max > 0 ? df2_max : spec_max);
            const int want = std::max(0, std::min({active_max, remaining,
                                                   im.options.max_context - pos - 1}));
            std::vector<int> drafts;
            std::vector<int> tree_parent;
            if (want > 0 && use_mtp_drafts && q4_df2_arch && im.q4_df2_active) {
                im.trace.set_step("draft", decode_step);
                drafts = im.q4_df2_draft(token, pos, want);
            } else if (want > 0 && use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/) {
                im.trace.set_step("draft", decode_step);
                const int base = im.q4_mtp_pos;
                if (base != pos - 1)
                    throw std::runtime_error("qwen4 mtp: head cache position mismatch");
                const float* cond = im.q4_mtp_carry.as<float>();
                int tk = token;
                for (int r = 0; r < want; ++r) {
                    float* out = (r & 1) ? im.q4_mtp_carry.as<float>()
                                         : im.q4_mtp_cond.as<float>();
                    int id = 0;
                    im.q4_mtp_draft_step(cond, tk, base + r, out, id);
                    drafts.push_back(id);
                    tk = id;
                    cond = out;
                }
                // Keep only the first drafted row (made from true main streams and token);
                // the later speculative rows are discarded before target verification.
                im.q4_mtp_pos = base + 1;
            } else if (want > 0 && use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ &&
                       im.q35m_mtp_active) {
                im.trace.set_step("draft", decode_step);
                if (im.q35m_mtp_pos != pos - 1)
                    throw std::runtime_error("qwen35moe mtp: head cache position mismatch");
                im.q35m_mtp_draft_chain(token, want, drafts);
            } else if (want > 0 && use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ &&
                       im.q35m_df2_active) {
                im.trace.set_step("draft", decode_step);
                drafts = im.q35m_df2_draft(token, pos, want);
            } else if (want > 0 && use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::inkling2 /*inkling2_loop*/) {
                im.trace.set_step("draft", decode_step);
                drafts = im.ink_ds_draft(token, pos, want);
            } else if (want > 0 && use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::deepseek4 /*deepseek4*/) {
                im.trace.set_step("draft", decode_step);
                drafts = im.ds4_mtp_draft(token, pos, want);
            } else if (want > 0) {
                std::vector<int> ctx = history;
                ctx.push_back(token);
                auto followers = [&](const std::vector<int>& c, int maxn) {
                    std::vector<int> out;
                    const int N = static_cast<int>(c.size());
                    for (int n = std::min(8, N - 1); n >= 3 && out.empty(); --n) {
                        const int suffix = N - n;
                        for (int p = suffix - 1;
                             p >= 0 && static_cast<int>(out.size()) < maxn; --p) {
                            bool ok = true;
                            for (int i = 0; i < n; ++i) {
                                if (c[static_cast<std::size_t>(p + i)] !=
                                    c[static_cast<std::size_t>(suffix + i)]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) continue;
                            if (p + n < N) {
                                const int f = c[static_cast<std::size_t>(p + n)];
                                if (std::find(out.begin(), out.end(), f) == out.end())
                                    out.push_back(f);
                            }
                        }
                    }
                    return out;
                };
                if (const char* spine_env = std::getenv("ROCMINFER_RDNA2_LOOKUP_SPINE")) {
                    // Goose-style anisotropic tree: a deep spine of the most likely
                    // followers, then the second-best alternative as a sibling branch at
                    // each spine node with the remaining budget, so a reliable
                    // continuation keeps its depth while a wrong token can still be
                    // rescued by a branch.
                    tree_parent.assign(1, -1);
                    const int depth_target = std::max(1, std::atoi(spine_env));
                    std::vector<int> spine_nodes(1, 0); // tree node of each spine row
                    std::vector<int> sc = ctx;
                    for (int i = 0; i < depth_target && static_cast<int>(drafts.size()) < want;
                         ++i) {
                        const auto f = followers(sc, 1);
                        if (f.empty()) break;
                        drafts.push_back(f[0]);
                        tree_parent.push_back(spine_nodes.back());
                        spine_nodes.push_back(static_cast<int>(drafts.size()));
                        sc.push_back(f[0]);
                    }
                    std::vector<int> prefix = ctx;
                    for (std::size_t i = 0; i + 1 < spine_nodes.size() &&
                                           static_cast<int>(drafts.size()) < want;
                         ++i) {
                        const auto f = followers(prefix, 2);
                        if (f.size() >= 2) {
                            drafts.push_back(f[1]);
                            tree_parent.push_back(spine_nodes[i]);
                        }
                        prefix.push_back(drafts[i]);
                    }
                    if (static_cast<int>(drafts.size()) > want)
                        drafts.resize(static_cast<std::size_t>(want));
                    tree_parent.resize(1 + drafts.size());
                    if (drafts.empty()) tree_parent.clear();
                } else if (std::getenv("ROCMINFER_RDNA2_LOOKUP_TREE") != nullptr) {
                    // Branching draft: root, up to two depth-1 children, one grandchild
                    // under each - a real tree for the ancestor-masked verify kernels.
                    tree_parent.assign(1, -1);
                    const auto f1 = followers(ctx, 2);
                    const int n1 = static_cast<int>(f1.size());
                    for (int i = 0; i < n1; ++i) {
                        drafts.push_back(f1[static_cast<std::size_t>(i)]);
                        tree_parent.push_back(0);
                    }
                    for (int i = 0; i < n1 && static_cast<int>(drafts.size()) < want; ++i) {
                        std::vector<int> c2 = ctx;
                        c2.push_back(f1[static_cast<std::size_t>(i)]);
                        const auto f2 = followers(c2, 1);
                        if (!f2.empty()) {
                            drafts.push_back(f2[0]);
                            tree_parent.push_back(1 + i);
                        }
                    }
                    if (static_cast<int>(drafts.size()) > want)
                        drafts.resize(static_cast<std::size_t>(want));
                    tree_parent.resize(1 + drafts.size());
                    if (drafts.empty()) tree_parent.clear();
                } else {
                    const int N = static_cast<int>(ctx.size());
                    for (int n = std::min(8, N - 1); n >= 3 && drafts.empty(); --n) {
                        const int suffix = N - n;
                        for (int p = suffix - 1; p >= 0; --p) {
                            bool ok = true;
                            for (int i = 0; i < n; ++i) {
                                if (ctx[static_cast<std::size_t>(p + i)] !=
                                    ctx[static_cast<std::size_t>(suffix + i)]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) continue;
                            for (int k = 0; k < want && p + n + k < N; ++k)
                                drafts.push_back(ctx[static_cast<std::size_t>(p + n + k)]);
                            if (!drafts.empty()) break;
                        }
                    }
                }
            }
            if (!drafts.empty()) {
                const int K = 1 + static_cast<int>(drafts.size());
                std::vector<int> batch;
                batch.reserve(static_cast<std::size_t>(K));
                batch.push_back(token);
                for (int d : drafts) batch.push_back(d);
                im.trace.set_step("verify", decode_step++);
                if (families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/ && K <= im.q4_verify_max_rows) {
                    // Branching drafts carry a real parent array; everything else is the
                    // chain tree, which is bitwise equivalent to the causal path.
                    std::vector<int> par;
                    if (tree_parent.size() == static_cast<std::size_t>(K)) {
                        par = tree_parent;
                    } else {
                        par.resize(static_cast<std::size_t>(K));
                        for (int r = 0; r < K; ++r) par[std::size_t(r)] = r - 1;
                    }
                    ROCMINFER_HIP_CHECK(hipMemcpy(im.q4_verify_parent.data(), par.data(),
                                               par.size() * sizeof(int),
                                               hipMemcpyHostToDevice));
                    im.q4_verify_nodes = K;
                }
                im.q4_record_state = true;
                im.ds4_record_state = (families::family_kind(im.arch) == families::FamilyKind::deepseek4 /*deepseek4*/);
                im.forward(batch, pos);
                im.q4_record_state = false;
                im.ds4_record_state = false;
                im.q4_verify_nodes = 0;
                ++im.prof_spec_batches;
                im.prof_spec_verified += static_cast<std::uint64_t>(K);
                const int V = im.vocab_size();
                im.logits_rows(im.x_buf.as<float>(), K);
                verify_ids.assign(static_cast<std::size_t>(K), 0);
                if (logit_debug) {
                    verify_logits.resize(static_cast<std::size_t>(K) * std::size_t(V));
                    im.copy_logits_rows_to_host(verify_logits.data(), K * V);
                    for (int r = 0; r < K; ++r)
                        logit_top5("verify", pos + r,
                                   verify_logits.data() + std::size_t(r) * V, valid_tokens);
                    for (int r = 0; r < K; ++r) {
                        const float* row =
                            verify_logits.data() + std::size_t(r) * std::size_t(V);
                        int cand = 0;
                        float best = row[0];
                        for (int v = 1; v < valid_tokens; ++v) {
                            if (row[v] > best) { best = row[v]; cand = v; }
                        }
                        verify_ids[static_cast<std::size_t>(r)] = cand;
                    }
                } else {
                    im.argmax_logits_rows_to_host(verify_ids.data(), K, valid_tokens);
                }
                int accepted = 1;
                int next_after = -1;
                bool done = false;
                std::vector<int> accept_path;
                if (!tree_parent.empty()) {
                    // Walk the draft tree: from each accepted node, follow the child
                    // whose draft token equals the verified argmax.
                    accept_path.push_back(0);
                    int cur = 0;
                    for (;;) {
                        const int pred = verify_ids[static_cast<std::size_t>(cur)];
                        int child = -1;
                        for (int r = 1; r < K; ++r)
                            if (tree_parent[static_cast<std::size_t>(r)] == cur &&
                                batch[static_cast<std::size_t>(r)] == pred) {
                                child = r;
                                break;
                            }
                        if (child < 0) {
                            next_after = pred;
                            break;
                        }
                        if (is_stop(batch[static_cast<std::size_t>(child)])) {
                            result.hit_stop = true;
                            done = true;
                            break;
                        }
                        emit_token(result, go, batch[static_cast<std::size_t>(child)]);
                        accept_path.push_back(child);
                        ++accepted;
                        if (static_cast<int>(result.output_token_ids.size()) >=
                            go.max_new_tokens) {
                            done = true;
                            break;
                        }
                        cur = child;
                    }
                    im.q4_twig_path = accept_path;
                } else {
                    for (int r = 0; r < K; ++r) {
                        const int cand = verify_ids[static_cast<std::size_t>(r)];
                        if (r < K - 1) {
                            const int d = batch[static_cast<std::size_t>(r + 1)];
                            if (cand == d) {
                                if (is_stop(d)) { result.hit_stop = true; done = true; break; }
                                emit_token(result, go, d);
                                ++accepted;
                                if (static_cast<int>(result.output_token_ids.size()) >=
                                    go.max_new_tokens) {
                                    done = true;
                                    break;
                                }
                            } else {
                                next_after = cand;
                                break;
                            }
                        } else {
                            next_after = cand;
                        }
                    }
                }
                for (int r = 0; r < K - 1 && r < 8; ++r) {
                    ++spec_pos_verified[r];
                    if (r < accepted - 1) ++spec_pos_accepted[r];
                }
                if (std::getenv("ROCMINFER_RDNA2_SPEC_LOG")) {
                    std::fprintf(stderr, "[spec] pos=%d out=%zu K=%d accepted=%d next=%d done=%d batch=",
                                 pos, result.output_token_ids.size(), K, accepted, next_after,
                                 int(done));
                    for (int x : batch) std::fprintf(stderr, "%d,", x);
                    std::fprintf(stderr, " cand=");
                    for (int r = 0; r < K; ++r)
                        std::fprintf(stderr, "%d,", int(verify_ids[static_cast<std::size_t>(r)]));
                    std::fprintf(stderr, "\\n");
                }
                if (done) break;
                if (next_after < 0)
                    throw std::runtime_error("speculative verification produced no next token");
                next = next_after;
                im.prof_spec_accepted += static_cast<std::uint64_t>(accepted);
                // With Twig the recurrent state never advanced during verify, so every
                // round (including full acceptance) is committed here. For a branching
                // tree the history is the accepted path's tokens, not a batch prefix.
                std::vector<int> hist_tokens = batch;
                if (!accept_path.empty()) {
                    hist_tokens.clear();
                    hist_tokens.push_back(batch[0]);
                    for (std::size_t pi = 1; pi < accept_path.size(); ++pi)
                        hist_tokens.push_back(batch[static_cast<std::size_t>(accept_path[pi])]);
                }
                if (families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/ && (accepted < K || im.q4_twig_active))
                    im.qwen4_restore_verified_state(accepted, hist_tokens);
                else if (accepted < K && families::family_kind(im.arch) == families::FamilyKind::deepseek41 /*deepseek41*/)
                    im.deepseek41_restore_verified_state(accepted, batch);
                else if (accepted < K && families::family_kind(im.arch) == families::FamilyKind::deepseek4 /*deepseek4*/)
                    im.deepseek4_restore_verified_state(accepted, batch);
                else if (accepted < K && families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ &&
                         (q35_mtp_use || q35_df2_use))
                    im.qwen35moe_restore_verified_state(accepted, batch);
                if (use_mtp_drafts && q4_df2_arch && im.q4_df2_active) {
                    im.q4_df2_inject(accepted, pos);
                } else if (use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/) {
                    const int j = accepted - 1;
                    const int Hm = im.q4.hidden;
                    const int Sm = im.q4.hc_streams;
                    const int Wm = Sm * Hm;
                    if (j > 0) {
                        std::vector<const float*> rows;
                        std::vector<int> toks;
                        for (int r = 0; r < j; ++r) {
                            rows.push_back(im.q4_h.as<float>() +
                                           static_cast<std::size_t>(r) * Wm);
                            toks.push_back(batch[static_cast<std::size_t>(r + 1)]);
                        }
                        im.q4_mtp_append_history(rows, toks);
                    }
                    ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                        im.q4_mtp_carry.data(),
                        im.q4_h.as<float>() + static_cast<std::size_t>(j) * Wm,
                        static_cast<std::size_t>(Wm) * 4, hipMemcpyDeviceToDevice,
                        im.stream.handle()));
                } else if (use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ && im.q35m_mtp_active) {
                    im.q35m_mtp_finalize_verify(batch, accepted);
                } else if (use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ && im.q35m_df2_active) {
                    im.q35m_df2_inject(accepted, pos);
                } else if (use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::inkling2 /*inkling2_loop*/) {
                    im.ink_ds_inject(accepted, pos);
                } else if (use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::deepseek4 /*deepseek4*/) {
                    im.ds4_mtp_commit(batch, accepted, pos);
                }
                for (int i = 0; i < accepted; ++i)
                    history.push_back(batch[static_cast<std::size_t>(i)]);
                pos += accepted;
                continue;
            }
        }
        const bool g4_chain = families::family_kind(im.arch) == families::FamilyKind::gemma4 /*gemma4*/ && im.g4_chain_enabled &&
                              !im.trace.enabled() && !logit_debug && spec_max == 0 &&
                              std::getenv("ROCMINFER_RDNA2_NO_DEVICE_CHAIN") == nullptr;
        if (g4_chain) {
            const int remaining =
                go.max_new_tokens - static_cast<int>(result.output_token_ids.size());
            const int ctx_left = im.options.max_context - pos;
            const int cap = 8;
            const int steps = std::min({cap, remaining, ctx_left});
            if (steps > 0) {
                const bool terminal =
                    remaining <= cap && remaining <= ctx_left;
                std::int32_t chain_ids[8];
                im.gemma4_chain_decode(token, pos, steps, chain_ids);
                const int append_count = terminal ? steps : steps - 1;
                bool stop = false;
                for (int i = 0; i < append_count; ++i) {
                    const int t = chain_ids[i];
                    if (is_stop(t)) {
                        result.hit_stop = true;
                        stop = true;
                        break;
                    }
                    emit_token(result, go, t);
                    if (static_cast<int>(result.output_token_ids.size()) >=
                        go.max_new_tokens) {
                        stop = true;
                        break;
                    }
                }
                if (terminal) {
                    pos += steps;
                    break;
                }
                if (stop) break;
                next = chain_ids[steps - 1];
                pos += steps;
                decode_step += steps;
                continue;
            }
        }
        const bool can_graph_capture =
            !im.trace.enabled() && !logit_debug && spec_max == 0 &&
            !im.graph_capture_disabled_by_env();
        if (can_graph_capture &&
            families::family_kind(im.arch) == families::FamilyKind::dense &&
            im.dense_chain_ready()) {
            const int valid_vocab = static_cast<int>(im.tokenizer.public_token_count());
            if (im.capture_decode_graph(pos, valid_vocab)) {
                const int remaining =
                    go.max_new_tokens - static_cast<int>(result.output_token_ids.size());
                const int ctx_left = im.options.max_context - pos;
                const int cap = 8;
                const int steps = std::min({cap, remaining, ctx_left});
                if (steps > 0) {
                    const bool terminal =
                        remaining <= cap && remaining <= ctx_left;
                    std::int32_t chain_ids[8];
                    if (im.graph_decode_chain(token, pos, valid_vocab, steps, chain_ids)) {
                        const int append_count = terminal ? steps : steps - 1;
                        bool stop = false;
                        for (int i = 0; i < append_count; ++i) {
                            const int t = chain_ids[i];
                            if (is_stop(t)) {
                                result.hit_stop = true;
                                stop = true;
                                break;
                            }
                            emit_token(result, go, t);
                            if (static_cast<int>(result.output_token_ids.size()) >=
                                go.max_new_tokens) {
                                stop = true;
                                break;
                            }
                        }
                        if (terminal) {
                            pos += steps;
                            break;
                        }
                        if (stop) break;
                        next = chain_ids[steps - 1];
                        pos += steps;
                        decode_step += steps;
                        continue;
                    }
                }
            }
        }
        if (can_graph_capture &&
            families::family_kind(im.arch) == families::FamilyKind::qwen35 &&
            im.qwen35d_tok_embd_resident()) {
            const int valid_vocab = static_cast<int>(im.tokenizer.public_token_count());
            if (im.capture_qwen35d_decode_graph(pos, valid_vocab)) {
                const int remaining =
                    go.max_new_tokens - static_cast<int>(result.output_token_ids.size());
                const int ctx_left = im.options.max_context - pos;
                const int cap = 8;
                const int steps = std::min({cap, remaining, ctx_left});
                if (steps > 0) {
                    const bool terminal =
                        remaining <= cap && remaining <= ctx_left;
                    std::int32_t chain_ids[8];
                    if (im.graph_decode_chain(token, pos, valid_vocab, steps, chain_ids)) {
                        const int append_count = terminal ? steps : steps - 1;
                        bool stop = false;
                        for (int i = 0; i < append_count; ++i) {
                            const int t = chain_ids[i];
                            if (is_stop(t)) {
                                result.hit_stop = true;
                                stop = true;
                                break;
                            }
                            emit_token(result, go, t);
                            if (static_cast<int>(result.output_token_ids.size()) >=
                                go.max_new_tokens) {
                                stop = true;
                                break;
                            }
                        }
                        if (terminal) {
                            pos += steps;
                            break;
                        }
                        if (stop) break;
                        next = chain_ids[steps - 1];
                        pos += steps;
                        decode_step += steps;
                        continue;
                    }
                }
            }
        }
        const bool dense_chain = families::family_kind(im.arch) == families::FamilyKind::dense &&
                                 im.dense_chain_ready() &&
                                 !im.trace.enabled() && !logit_debug && spec_max == 0 &&
                                 std::getenv("ROCMINFER_RDNA2_NO_DEVICE_CHAIN") == nullptr;
        if (dense_chain) {
            const int remaining =
                go.max_new_tokens - static_cast<int>(result.output_token_ids.size());
            const int ctx_left = im.options.max_context - pos;
            const int cap = 8;
            const int steps = std::min({cap, remaining, ctx_left});
            if (steps > 0) {
                const bool terminal =
                    remaining <= cap && remaining <= ctx_left;
                std::int32_t chain_ids[8];
                im.dense_chain_decode(token, pos, steps, chain_ids);
                const int append_count = terminal ? steps : steps - 1;
                bool stop = false;
                for (int i = 0; i < append_count; ++i) {
                    const int t = chain_ids[i];
                    if (is_stop(t)) {
                        result.hit_stop = true;
                        stop = true;
                        break;
                    }
                    emit_token(result, go, t);
                    if (static_cast<int>(result.output_token_ids.size()) >=
                        go.max_new_tokens) {
                        stop = true;
                        break;
                    }
                }
                if (terminal) {
                    pos += steps;
                    break;
                }
                if (stop) break;
                next = chain_ids[steps - 1];
                pos += steps;
                decode_step += steps;
                continue;
            }
        }
        im.trace.set_step("decode", decode_step++);
        // Eager decode passes host ids/positions to the family forward. Dense forward
        // uploads only the 4-byte row id into its guarded staging buffer when needed;
        // the device decode chain uses its own device-side token/position buffers.
        im.forward({token}, pos);
        if (ink_ds_use) im.ink_ds_inject(1, pos);
        if (q35_df2_use) im.q35m_df2_inject(1, pos);
        if (q4_df2_use) im.q4_df2_inject(1, pos);
        if (ds4_mtp_use) im.ds4_mtp_commit(std::vector<int>{token}, 1, pos);
        if (use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen4exp /*qwen4exp*/ && im.q4_mtp_active) {
            // Keep the head's history row for the eagerly decoded token: streams at pos-1
            // paired with token at pos, then carry streams at pos.
            std::vector<const float*> rows{im.q4_mtp_carry.as<float>()};
            std::vector<int> toks{token};
            im.q4_mtp_append_history(rows, toks);
            const int Wm = im.q4.hc_streams * im.q4.hidden;
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                im.q4_mtp_carry.data(), im.q4_h.as<float>(),
                static_cast<std::size_t>(Wm) * 4, hipMemcpyDeviceToDevice,
                im.stream.handle()));
        } else if (use_mtp_drafts && families::family_kind(im.arch) == families::FamilyKind::qwen35moe /*qwen35moe*/ && im.q35m_mtp_active) {
            std::vector<int> toks{token};
            im.q35m_mtp_append_batch(im.q35m_mtp_carry_h.as<float>(), toks);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                im.q35m_mtp_carry_h.data(), im.x_buf.as<float>(),
                static_cast<std::size_t>(im.q35m.hidden) * 4u, hipMemcpyDeviceToDevice,
                im.stream.handle()));
        }
        if (spec_max > 0) history.push_back(token);
        ++pos;
        next = run_head(im.x_buf.as<float>());
    }
    const double decode_end = now_seconds();
    result.decode_tokens = static_cast<int>(result.output_token_ids.size());
    result.decode_generated_tokens = std::max(0, result.decode_tokens - 1);
    result.decode_seconds =
        result.decode_generated_tokens > 0 ? decode_end - decode_start : 0.0;
    result.total_seconds = decode_end - total_start;
    if (!go.skip_text_decode) result.text = tok.decode(result.output_token_ids, true);
    im.decode_phase_active = false;
    im.save_route_profile();
    // Adaptive inference boundary: publish InferenceCompleted event and sync
    // URIM resource telemetry with final cache stats.
    if (im.adaptive_inference_hook) {
        const std::uint64_t vram_used = im.cache ? im.cache->vram_bytes_used() : 0;
        const std::uint64_t host_used = im.cache ? im.cache->host_filled_bytes() : 0;
        im.adaptive_inference_hook(false, vram_used, host_used);
    }
    if (std::getenv("ROCMINFER_RDNA2_SPEC_POS_LOG") || std::getenv("ROCMINFER_RDNA2_SPEC_LOG")) {
        std::fprintf(stderr, "[spec-pos]");
        for (int r = 0; r < 8; ++r)
            if (spec_pos_verified[r])
                std::fprintf(stderr, " r%d=%llu/%llu", r,
                             static_cast<unsigned long long>(spec_pos_accepted[r]),
                             static_cast<unsigned long long>(spec_pos_verified[r]));
        std::fprintf(stderr, "\n");
    }
    return result;
}

std::vector<GenerationResult> GenericRuntime::generate_multi_tokens(
    const std::vector<std::vector<int>>& prompts, const std::vector<GenerationOptions>& options) {
    return impl_->generate_multi_tokens(prompts, options);
}

} // namespace rocminfer
