#include "families/registry.h"
#include "engine/engine.h"

#include "artifact/gguf.h"
#include "core/hip_check.h"
#include "core/trace.h"
#include "families/qwen35/forward.h"
#include "runtime/gguf_runtime.h"
#include "ops/kernels.h"
#include "ops/ggml_kernels.h"
#include "adaptive/adaptive.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

namespace rocminfer {
namespace {

using families::qwen35::GgufQwen35Model;
using families::qwen35::LayerWeights;
using families::qwen35::ModelConfig;
using families::qwen35::TensorView;

constexpr int kHidden = ModelConfig::kHidden;
constexpr int kIntermediate = ModelConfig::kIntermediate;
constexpr int kVocab = ModelConfig::kVocab;
constexpr int kHeads = ModelConfig::kHeads;
constexpr int kKvHeads = ModelConfig::kKvHeads;
constexpr int kHeadDim = ModelConfig::kHeadDim;
constexpr int kGdnLayers = 18;
constexpr int kAttnLayers = 6;
constexpr int kGdnChannels = ModelConfig::kGdnChannels;
constexpr int kGdnHeads = ModelConfig::kGdnHeads;
constexpr int kGdnHeadDim = ModelConfig::kGdnHeadDim;
constexpr int kConvStateElements = kGdnChannels * 3;
constexpr int kRecurrentStateFloats = kGdnHeads * kGdnHeadDim * kGdnHeadDim;

constexpr const char* kRouteA16 = "a16-exact";

inline float bf16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    int exp = static_cast<int>((h >> 10) & 0x1Fu);
    std::uint32_t mant = static_cast<std::uint32_t>(h & 0x3FFu);
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<std::uint32_t>(exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | (static_cast<std::uint32_t>(exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

enum class CheckpointDtype { F32, BF16, FP16 };

} // namespace

struct Rdna2Engine::Impl {
    EngineOptions options;
    Device device;
    std::unique_ptr<Stream> stream;
    Trace trace;
    rocminfer::artifact::GgufFile gguf;
    std::unique_ptr<GgufQwen35Model> model;
    std::unique_ptr<GenericRuntime> generic;
    std::unique_ptr<rocminfer::adaptive::AdaptiveEngine> adaptive;
    int chunk_capacity = 1;
    int lanes_per_row = 16;

    DeviceBuffer ids_dev;
    DeviceBuffer logits_dev;
    DeviceBuffer argmax_result_dev; // contiguous {int32 token, float value}
    DeviceBuffer output_tokens_dev; // device-chained decode output tokens
    DeviceBuffer argmax_scratch_val_dev;
    DeviceBuffer argmax_scratch_idx_dev;
    DeviceBuffer conv_state;
    DeviceBuffer recurrent_state;
    DeviceBuffer k_cache;
    DeviceBuffer v_cache;
    DeviceArena workspace;

    // Workspace pointers (token-major layouts; see ops/kernels.h).
    std::uint16_t* residual = nullptr;
    std::uint16_t* hidden = nullptr;
    float* rotated = nullptr;
    DeviceBuffer x_half_dev;
    DeviceBuffer inv_scale_dev;
    DeviceBuffer token_flags_dev;
    DeviceBuffer x_i8_dev;
    DeviceBuffer a8_scale_dev;
    DeviceBuffer a8_sum_dev;
    std::uint16_t* qg = nullptr;
    std::uint16_t* key = nullptr;
    std::uint16_t* value = nullptr;
    std::uint16_t* q_rope = nullptr;
    std::uint16_t* k_rope = nullptr;
    std::uint16_t* attn = nullptr;
    std::uint16_t* gated = nullptr;
    float* gate_f32 = nullptr;
    float* up_f32 = nullptr;
    std::uint16_t* act = nullptr;
    float* qkv_raw = nullptr;
    std::uint16_t* z_bf = nullptr;
    std::uint16_t* q_bf = nullptr;
    std::uint16_t* k_bf = nullptr;
    std::uint16_t* v_bf = nullptr;
    std::uint16_t* o_bf = nullptr;
    std::uint16_t* norm_bf = nullptr;
    float* qn_f32 = nullptr;
    float* kn_f32 = nullptr;
    float* g_f32 = nullptr;
    float* beta_f32 = nullptr;
    std::uint16_t* final_hidden = nullptr;
    float* pred_f32 = nullptr;

    std::size_t workspace_bytes = 0;
    std::size_t kv_bytes_each = 0;
    std::size_t kv_bytes_v = 0;
    std::size_t kv_rot_k_layer_bytes = 0;
    std::size_t kv_rot_v_layer_bytes = 0;
    int kv_rot_k_bits = 0;
    int kv_rot_v_bits = 0;
    std::string kv_rot_mode_name;
    bool kv_rot = false;
    std::size_t state_bytes = 0;
    std::size_t ws_used = 0;
    bool initialized = false;
    bool loop_autotuned_ = false; // inner-loop autotune runs once on first generate
    // Stored autotune result for restoring loop config after RSA/temporary overrides.
    int saved_loop_r_ = -1, saved_loop_start_ = -1, saved_loop_end_ = -1;

    std::uint64_t h2d_bytes = 0, d2h_bytes = 0;

    static const float* signs_ptr(const GgufQwen35Model& m, int width) {
        const float* base = static_cast<const float*>(m.signs_device().data());
        return width == 2048 ? base : base + 2048;
    }

    Impl(EngineOptions opts)
        : options(std::move(opts)), device(0), stream(device.create_stream()),
          trace(options.trace, device, stream->handle()),
          gguf(artifact::parse_gguf_file(options.model_path)) {
        if (options.max_context <= 0 || options.max_context > 1048576)
            throw std::invalid_argument("max_context must be in [1, 1048576]");
        if (options.prefill_chunk < 0)
            throw std::invalid_argument("prefill_chunk must be non-negative");
        if (options.lanes_per_row != 8 && options.lanes_per_row != 16)
            throw std::invalid_argument("lanes_per_row must be 8 or 16");
        chunk_capacity =
            std::min(options.max_context, options.prefill_chunk > 0 ? options.prefill_chunk
                                                                     : 1024);
        lanes_per_row = options.lanes_per_row;
        {
            const char* mode = std::getenv("ROCMINFER_RDNA2_KV_ROT_MODE");
            if (mode || std::getenv("ROCMINFER_RDNA2_KV_ROT4") != nullptr) {
                const std::string m = mode ? mode : "rot4";
                if (m == "rot4" || m == "4") {
                    kv_rot_k_bits = 4;
                    kv_rot_v_bits = 4;
                } else if (m == "rot2" || m == "2") {
                    kv_rot_k_bits = 2;
                    kv_rot_v_bits = 2;
                } else if (m == "rot8" || m == "8") {
                    kv_rot_k_bits = 8;
                    kv_rot_v_bits = 8;
                } else if (m == "k4v8") {
                    kv_rot_k_bits = 4;
                    kv_rot_v_bits = 8;
                } else if (m == "k8v4") {
                    kv_rot_k_bits = 8;
                    kv_rot_v_bits = 4;
                } else if (m == "nvfp4") {
                    kv_rot_k_bits = 16;
                    kv_rot_v_bits = 16;
                } else if (m == "flagrot") {
                    kv_rot_k_bits = 32;
                    kv_rot_v_bits = 16;
                } else if (m == "flagrot-qw" || m == "flagrotqw") {
                    kv_rot_k_bits = 96;
                    kv_rot_v_bits = 16;
                } else if (m == "saw-int4" || m == "saw") {
                    kv_rot_k_bits = 48;
                    kv_rot_v_bits = 48;
                } else if (m == "nvfp4-qjl" || m == "qjl") {
                    kv_rot_k_bits = 64;
                    kv_rot_v_bits = 16;
                } else if (m == "kvlinc") {
                    kv_rot_k_bits = 128;
                    kv_rot_v_bits = 128;
                } else if (m == "kvlinc-qjl" || m == "kvlincqjl") {
                    kv_rot_k_bits = 129;
                    kv_rot_v_bits = 128;
                } else if (m == "kivi") {
                    kv_rot_k_bits = 130;
                    kv_rot_v_bits = 131;
                } else if (m == "kivi-k2v1" || m == "kivi2v1") {
                    kv_rot_k_bits = 130;
                    kv_rot_v_bits = 132;
                } else if (m == "off" || m == "0") {
                    kv_rot_k_bits = 0;
                    kv_rot_v_bits = 0;
                } else {
                    throw std::invalid_argument("unknown ROCMINFER_RDNA2_KV_ROT_MODE=" + m);
                }
                kv_rot = kv_rot_k_bits > 0;
                if (kv_rot) kv_rot_mode_name = m;
            }
        }

        const std::string arch =
            gguf.value("general.architecture").require_string("general.architecture");
        const bool qwen35_registered_2b =
            families::family_kind(arch) == families::FamilyKind::qwen35 && gguf.contains("qwen35.block_count") &&
            gguf.value("qwen35.block_count").require_u64("qwen35.block_count") == 24 &&
            gguf.contains("qwen35.embedding_length") &&
            gguf.value("qwen35.embedding_length").require_u64("qwen35.embedding_length") == 2048 &&
            gguf.contains("prism.hadamard.version") &&
            gguf.value("prism.hadamard.version").require_u64("prism.hadamard.version") == 2;
        if (!qwen35_registered_2b) {
            generic = std::make_unique<GenericRuntime>(options, device, *stream, trace, gguf);
            generic->write_metadata();
            const std::string fp = artifact::content_fingerprint(gguf);
            adaptive = std::make_unique<rocminfer::adaptive::AdaptiveEngine>(
                options.model_path.string(), arch, fp);
            adaptive->load_hot(options.model_path.string() + ".adaptive.json");
            // Configure URIM budget from measured device facts (VRAM total,
            // host RAM estimate, CPU threads). The default budget is a guess;
            // this replaces it with the actual hardware envelope.
            {
                const auto& df = device.facts();
                adaptive->configure_urim(df.vram_total, std::max<std::uint64_t>(df.vram_total * 4, 16ull << 30),
                                         0, static_cast<int>(std::thread::hardware_concurrency()));
            }
            adaptive->inspect_model([&]() {
                rocminfer::adaptive::CapabilityManifest m;
                m.model_fingerprint = fp;
                m.arch = arch;
                auto add = [&](const char* n, rocminfer::adaptive::CapabilityState s, const char* note) {
                    rocminfer::adaptive::Capability c; c.name = n; c.state = s; c.note = note; m.caps.push_back(c);
                };
                using S = rocminfer::adaptive::CapabilityState;
                add("dense_matmul", S::Supported, "quantized i8/A8 path");
                add("moe_streaming", S::Supported, "active experts only");
                add("dense_in_ram", S::Supported, "host tier fallback");
                add("kv_rot4", S::Supported, "ROT4 KV quant");
                add("graph_capture", S::Experimental, "opt-in, ROCMINFER_RDNA2_GRAPH_CAPTURE=1");
                return m;
            }());
            {
                auto* a = adaptive.get();
                generic->set_moe_route_observer([a](int layer, const int* experts, const float* scores, int n) {
                    a->record_routing(layer, experts, n, scores);
                });
                generic->set_moe_expert_priority([a](int layer, int expert) {
                    return a->expert_priority(layer, expert);
                });
                // Mira per-layer hot-set (arXiv:2609.38090): the adaptive engine's
                // lock-free routing counters identify the hottest experts per layer.
                // The runtime protects them from eviction (ROCMINFER_RDNA2_HOT_SET=K).
                generic->set_hot_set_callback([a](int layer, int k) {
                    return a->hot_experts(layer, k);
                });
                // AIRS error reporting: the runtime calls this from NaN/overflow
                // detection points. ErrorClass is passed as int (0=Numerical).
                generic->set_error_callback(
                    [a](int cls, const std::string& msg, int layer, int expert) {
                        using EC = rocminfer::adaptive::ErrorClass;
                        return a->report_error(static_cast<EC>(cls), msg, layer, expert);
                    });
                // Inference boundary hook: publish InferenceStarted/Completed
                // events and sync URIM resource telemetry from cache stats.
                generic->set_inference_callback(
                    [a](bool started, std::uint64_t vram, std::uint64_t host) {
                        const double pressure = a->update_resource_usage(vram, host);
                        a->publish_event(started ? "InferenceStarted" : "InferenceCompleted",
                                         "{\"vram_used\":" + std::to_string(vram) +
                                             ",\"host_used\":" + std::to_string(host) +
                                             ",\"vram_pressure\":" + std::to_string(pressure) + "}");
                    });
                // IVAC correctness verification: device-vs-host MoE comparison
                // feeds IVAC::check_f32. Failures are reported to AIRS.
                generic->set_ivac_callback(
                    [a](int layer, const float* host, const float* dev, std::size_t count) {
                        return a->verify_output(layer, host, dev, count);
                    });
                // Device-side routing histogram: opt-in (`ROCMINFER_ADAPTIVE_ROUTE_OBS=1`)
                // because it adds one tiny atomic kernel per layer per token. No host sync.
                if (std::getenv("ROCMINFER_ADAPTIVE_ROUTE_OBS") != nullptr) {
                    generic->set_moe_route_counts_sink(
                        [a](int layer, const std::uint32_t* counts, int n) {
                            a->add_routing_counts(layer, counts, n);
                        });
                }
            }
            return;
        }
        if (kv_rot && (kv_rot_k_bits == 130 || kv_rot_k_bits == 131))
            throw std::invalid_argument(
                "ROCMINFER_RDNA2_KV_ROT_MODE=kivi is not supported on the registered qwen35-2b "
                "path");

        model = std::make_unique<GgufQwen35Model>(gguf, device, *stream);

        // Allocate all persistent state with explicit initialization (fresh HIP allocations are
        // not guaranteed zeroed; the G0 probe showed stale bytes after reuse).
        conv_state = DeviceBuffer::allocate(static_cast<std::size_t>(kGdnLayers) *
                                                kConvStateElements * sizeof(std::uint16_t),
                                            "conv_state");
        recurrent_state = DeviceBuffer::allocate(static_cast<std::size_t>(kGdnLayers) *
                                                     kRecurrentStateFloats * sizeof(float),
                                                 "recurrent_state");
        state_bytes = conv_state.bytes() + recurrent_state.bytes();
        if (kv_rot) {
            kv_rot_k_layer_bytes =
                ops::qwen35_kv_rot_bytes(options.max_context, kv_rot_k_bits);
            kv_rot_v_layer_bytes =
                ops::qwen35_kv_rot_bytes(options.max_context, kv_rot_v_bits);
            kv_bytes_each = static_cast<std::size_t>(kAttnLayers) * kv_rot_k_layer_bytes;
            kv_bytes_v = static_cast<std::size_t>(kAttnLayers) * kv_rot_v_layer_bytes;
            k_cache = DeviceBuffer::allocate(kv_bytes_each, "k_cache_rot");
            v_cache = DeviceBuffer::allocate(kv_bytes_v, "v_cache_rot");
        } else {
            kv_bytes_each = static_cast<std::size_t>(kAttnLayers) * kKvHeads *
                            static_cast<std::size_t>(options.max_context) * kHeadDim *
                            sizeof(std::uint16_t);
            kv_bytes_v = kv_bytes_each;
            k_cache = DeviceBuffer::allocate(kv_bytes_each, "k_cache_bf16");
            v_cache = DeviceBuffer::allocate(kv_bytes_v, "v_cache_fp16");
        }
        ids_dev = DeviceBuffer::allocate(
            static_cast<std::size_t>(chunk_capacity) * sizeof(std::int32_t), "ids");
        logits_dev = DeviceBuffer::allocate(static_cast<std::size_t>(kVocab) * sizeof(float),
                                            "logits");
        argmax_result_dev = DeviceBuffer::allocate(8, "argmax_result");
        output_tokens_dev = DeviceBuffer::allocate(
            static_cast<std::size_t>(options.max_context + 2) * sizeof(std::int32_t),
            "decode_output_tokens");
        argmax_scratch_val_dev = DeviceBuffer::allocate(256 * sizeof(float), "argmax_part_val");
        argmax_scratch_idx_dev = DeviceBuffer::allocate(256 * sizeof(std::int32_t), "argmax_part_idx");

        conv_state.zero(*stream);
        recurrent_state.zero(*stream);
        k_cache.zero(*stream);
        v_cache.zero(*stream);
        stream->synchronize();
        initialized = true;

        allocate_workspace();
        write_metadata();
        adaptive = std::make_unique<rocminfer::adaptive::AdaptiveEngine>(
            options.model_path.string(), arch, artifact::content_fingerprint(gguf));
        adaptive->load_hot(options.model_path.string() + ".adaptive.json");
        rocminfer::adaptive::CapabilityManifest m;
        m.model_fingerprint = artifact::content_fingerprint(gguf);
        m.arch = arch;
        auto add = [&](const char* n, rocminfer::adaptive::CapabilityState s, const char* note) {
            rocminfer::adaptive::Capability c; c.name = n; c.state = s; c.note = note; m.caps.push_back(c);
        };
        using S = rocminfer::adaptive::CapabilityState;
        add("dense_matmul", S::Supported, "quantized i8/A8 path");
        add("moe_streaming", S::Supported, "active experts only");
        add("dense_in_ram", S::Supported, "host tier fallback");
        add("kv_rot4", S::Supported, "ROT4 KV quant");
        add("graph_capture", S::Experimental, "opt-in, ROCMINFER_RDNA2_GRAPH_CAPTURE=1");
        adaptive->inspect_model(m);
    }

    ~Impl() {
        try {
            if (stream) stream->synchronize();
            trace.finish();
        } catch (...) {
        }
    }

    static std::size_t pad(std::size_t n) { return (n + 255u) & ~std::size_t(255u); }

    void allocate_workspace() {
        const std::size_t T = static_cast<std::size_t>(chunk_capacity);
        std::vector<std::size_t> sizes = {
            pad(T * kHidden * 2),
            pad(T * kHidden * 2),
            pad(T * kIntermediate * 4),
            pad(T * (2 * kHeads * kHeadDim) * 2),
            pad(T * (kKvHeads * kHeadDim) * 2),
            pad(T * (kKvHeads * kHeadDim) * 2),
            pad(T * (kHeads * kHeadDim) * 2),
            pad(T * (kKvHeads * kHeadDim) * 2),
            pad(T * (kHeads * kHeadDim) * 2),
            pad(T * (kHeads * kHeadDim) * 2),
            pad(T * kIntermediate * 4),
            pad(T * kIntermediate * 4),
            pad(T * kIntermediate * 2),
            pad(T * kIntermediate * 4),
            pad(T * kHidden * 2),
            pad(T * kHidden * 2),
            pad(T * kHidden * 2),
            pad(T * kHidden * 2),
            pad(T * kHidden * 2),
            pad(T * kHidden * 2),
            pad(T * kHidden * 4),
            pad(T * kHidden * 4),
            pad(T * kGdnHeads * 4),
            pad(T * kGdnHeads * 4),
            pad(T * kHidden * 2),
            pad(kGdnHeads * kGdnHeadDim * 4),
        };
        workspace_bytes = 0;
        for (const std::size_t s : sizes) workspace_bytes += s;
        workspace = DeviceArena(workspace_bytes, "workspace");
        auto take = [&](std::size_t i) { return workspace.alloc(sizes[i], 256); };
        residual = static_cast<std::uint16_t*>(take(0));
        hidden = static_cast<std::uint16_t*>(take(1));
        rotated = static_cast<float*>(take(2));
        qg = static_cast<std::uint16_t*>(take(3));
        key = static_cast<std::uint16_t*>(take(4));
        value = static_cast<std::uint16_t*>(take(5));
        q_rope = static_cast<std::uint16_t*>(take(6));
        k_rope = static_cast<std::uint16_t*>(take(7));
        attn = static_cast<std::uint16_t*>(take(8));
        gated = static_cast<std::uint16_t*>(take(9));
        gate_f32 = static_cast<float*>(take(10));
        up_f32 = static_cast<float*>(take(11));
        act = static_cast<std::uint16_t*>(take(12));
        qkv_raw = static_cast<float*>(take(13));
        z_bf = static_cast<std::uint16_t*>(take(14));
        q_bf = static_cast<std::uint16_t*>(take(15));
        k_bf = static_cast<std::uint16_t*>(take(16));
        v_bf = static_cast<std::uint16_t*>(take(17));
        o_bf = static_cast<std::uint16_t*>(take(18));
        norm_bf = static_cast<std::uint16_t*>(take(19));
        qn_f32 = static_cast<float*>(take(20));
        kn_f32 = static_cast<float*>(take(21));
        g_f32 = static_cast<float*>(take(22));
        beta_f32 = static_cast<float*>(take(23));
        final_hidden = static_cast<std::uint16_t*>(take(24));
        pred_f32 = static_cast<float*>(take(25));
        ws_used = workspace.used();

        const std::size_t Ta = static_cast<std::size_t>(chunk_capacity);
        x_half_dev = DeviceBuffer::allocate(Ta * kIntermediate * sizeof(std::uint16_t), "x_half");
        inv_scale_dev = DeviceBuffer::allocate(Ta * (kIntermediate / 32) * sizeof(float), "inv_scale");
        token_flags_dev = DeviceBuffer::allocate(Ta * (kIntermediate / 512) * sizeof(std::int32_t), "token_flags");
        x_i8_dev = DeviceBuffer::allocate(Ta * kIntermediate, "x_i8");
        a8_scale_dev = DeviceBuffer::allocate(Ta * (kIntermediate / 32) * sizeof(float), "a8_scale");
        a8_sum_dev = DeviceBuffer::allocate(Ta * (kIntermediate / 32) * sizeof(std::int32_t), "a8_sum");
        token_flags_dev.zero(*stream);
    }

    void rotate_activation(const std::uint16_t* in_bf16, const float* signs, int tokens, int width) {
        if (options.linear_policy == LinearPolicy::AllowA8) {
            ops::rotate_bf16_to_fp32_a8(in_bf16, signs, tokens, width, rotated,
                                        x_i8_dev.as<std::int8_t>(), a8_scale_dev.as<float>(),
                                        a8_sum_dev.as<std::int32_t>(),
                                        token_flags_dev.as<std::int32_t>(), stream->handle());
        } else {
            ops::rotate_bf16_to_fp32_a16fast(
                in_bf16, signs, tokens, width, rotated, x_half_dev.as<std::uint16_t>(),
                inv_scale_dev.as<float>(), token_flags_dev.as<std::int32_t>(), stream->handle());
        }
    }

    void producer_rmsnorm_rotate(const std::uint16_t* in_bf16, const float* gain, float eps,
                                 int tokens) {
        const float* signs = signs_ptr(*model, 2048);
        if (options.linear_policy == LinearPolicy::AllowA8)
            ops::rmsnorm_rotate_fused_a8(
                in_bf16, gain, eps, signs, tokens, rotated, x_i8_dev.as<std::int8_t>(),
                a8_scale_dev.as<float>(), a8_sum_dev.as<std::int32_t>(),
                token_flags_dev.as<std::int32_t>(), stream->handle());
        else
            ops::rmsnorm_rotate_fused_a16fast(
                in_bf16, gain, eps, signs, tokens, rotated, x_half_dev.as<std::uint16_t>(),
                inv_scale_dev.as<float>(), token_flags_dev.as<std::int32_t>(), stream->handle());
    }

    void producer_gated_norm_rotate(const std::uint16_t* o_bf16, const std::uint16_t* z_bf16,
                                    const float* norm, float eps, int tokens) {
        const float* signs = signs_ptr(*model, 2048);
        if (options.linear_policy == LinearPolicy::AllowA8)
            ops::gated_norm_rotate_fused_a8(
                o_bf16, z_bf16, norm, eps, signs, tokens, rotated, x_i8_dev.as<std::int8_t>(),
                a8_scale_dev.as<float>(), a8_sum_dev.as<std::int32_t>(),
                token_flags_dev.as<std::int32_t>(), stream->handle());
        else
            ops::gated_norm_rotate_fused_a16fast(
                o_bf16, z_bf16, norm, eps, signs, tokens, rotated,
                x_half_dev.as<std::uint16_t>(), inv_scale_dev.as<float>(),
                token_flags_dev.as<std::int32_t>(), stream->handle());
    }

    void producer_sigmoid_gate_rotate(const std::uint16_t* qg_bf16, const std::uint16_t* attn_bf16,
                                      int tokens) {
        const float* signs = signs_ptr(*model, 2048);
        if (options.linear_policy == LinearPolicy::AllowA8)
            ops::sigmoid_gate_rotate_fused_a8(
                qg_bf16, attn_bf16, signs, tokens, rotated, x_i8_dev.as<std::int8_t>(),
                a8_scale_dev.as<float>(), a8_sum_dev.as<std::int32_t>(),
                token_flags_dev.as<std::int32_t>(), stream->handle());
        else
            ops::sigmoid_gate_rotate_fused_a16fast(
                qg_bf16, attn_bf16, signs, tokens, rotated, x_half_dev.as<std::uint16_t>(),
                inv_scale_dev.as<float>(), token_flags_dev.as<std::int32_t>(), stream->handle());
    }

    void producer_swiglu_rotate(const float* gate_f32, const float* up_f32, int tokens) {
        const float* signs = signs_ptr(*model, 6144);
        if (options.linear_policy == LinearPolicy::AllowA8)
            ops::swiglu_rotate_fused_a8(gate_f32, up_f32, signs, tokens, rotated,
                                        x_i8_dev.as<std::int8_t>(), a8_scale_dev.as<float>(),
                                        a8_sum_dev.as<std::int32_t>(),
                                        token_flags_dev.as<std::int32_t>(), stream->handle());
        else
            ops::swiglu_rotate_fused_a16fast(
                gate_f32, up_f32, signs, tokens, rotated, x_half_dev.as<std::uint16_t>(),
                inv_scale_dev.as<float>(), token_flags_dev.as<std::int32_t>(), stream->handle());
    }

    const text::GgufTokenizer& tokenizer_ref() const {
        return model ? model->tokenizer() : generic->tokenizer();
    }

    void write_metadata() {
        if (!trace.enabled()) return;
        const auto& f = device.facts();
        trace.metadata("toolchain",
                       "HIP " + std::to_string(f.hip_runtime_version) + " runtime / " +
                           std::to_string(f.hip_driver_version) +
                           " driver; AMD clang 24.0.0git; ROCMINFER_TARGET=rdna2 gfx1031; "
                           "Windows x86_64 WDDM");
        trace.metadata("gpu", f.name + " (" + f.gfx + "), " + std::to_string(f.compute_units) +
                                  " hip MP, warp " + std::to_string(f.warp_size) + ", VRAM " +
                                  std::to_string(f.vram_total) + ", L2 " +
                                  std::to_string(f.l2_bytes) + ", HSA_OVERRIDE=" +
                                  f.hsa_override);
        trace.metadata("model_path", options.model_path.string());
        trace.metadata("model_file_bytes", std::to_string(gguf.file_size));
        trace.metadata("model_metadata_bytes", std::to_string(gguf.metadata_bytes));
        trace.metadata("model_payload_bytes", std::to_string(model->host_payload_bytes()));
        trace.metadata("model_tensors", "320 (151 PTQ1_0 + 169 F32)");
        trace.metadata("host_dense_ram_bytes", std::to_string(model->host_payload_bytes()));
        trace.metadata("device_dense_bytes", std::to_string(model->device_payload_bytes()));
        trace.metadata("state_bytes", std::to_string(state_bytes));
        trace.metadata("kv_bytes", std::to_string(kv_bytes_each + kv_bytes_v));
        trace.metadata("workspace_bytes", std::to_string(workspace_bytes));
        trace.metadata("workspace_layout_bytes", std::to_string(ws_used));
        trace.metadata("linear_policy",
                       options.linear_policy == LinearPolicy::A16Only ? "a16-only" : "allow-a8");
        trace.metadata("lane_selector", std::to_string(lanes_per_row));
        trace.metadata("max_context", std::to_string(options.max_context));
        trace.metadata("prefill_chunk", std::to_string(options.prefill_chunk));
        trace.metadata("kv_profile",
                       kv_rot ? (kv_rot_mode_name + " K/V")
                              : "default BF16 K / FP16_RNE V");
        trace.metadata("kv_flagrot_qw", std::to_string(int(kv_rot_k_bits == 96)));
        trace.metadata("initialization",
                       "explicit zero of state/KV; fresh allocations not assumed zero");
        trace.metadata("compile_flags", "-O3 -fno-fast-math -ffp-contract=on");
        trace.note_allocations();
    }

    template <class F>
    void traced(const char* op, const char* route, int tokens, int n, int k,
                std::uint64_t launches, std::uint64_t weight_bytes, std::uint64_t read_bytes,
                std::uint64_t write_bytes, double flops, F&& fn) {
        auto scope = trace.op(stream->handle(), op, route, tokens, n, k, launches, weight_bytes,
                              read_bytes, write_bytes, flops);
        fn();
    }

    void sync_and_flush() {
        stream->synchronize();
        trace.note_sync();
        if (trace.enabled()) trace.flush();
    }

    void emit_checkpoint(const char* name, int layer, int position, const void* dev_ptr,
                           int width, CheckpointDtype dtype) {
        if (!options.on_checkpoint || dev_ptr == nullptr || width <= 0) return;
        std::vector<float> host(static_cast<std::size_t>(width));
        const hipStream_t sh = stream->handle();
        if (dtype == CheckpointDtype::F32) {
            const std::size_t bytes = host.size() * sizeof(float);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(host.data(), dev_ptr, bytes,
                                                hipMemcpyDeviceToHost, sh));
            trace.note_transfer("D2H", bytes);
        } else {
            std::vector<std::uint16_t> raw(host.size());
            const std::size_t bytes = raw.size() * sizeof(std::uint16_t);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(raw.data(), dev_ptr, bytes,
                                                hipMemcpyDeviceToHost, sh));
            trace.note_transfer("D2H", bytes);
            for (std::size_t i = 0; i < raw.size(); ++i)
                host[i] = dtype == CheckpointDtype::BF16 ? bf16_bits_to_f32(raw[i])
                                                          : fp16_bits_to_f32(raw[i]);
        }
        stream->synchronize();
        trace.note_sync();
        CheckpointSample s;
        s.name = name;
        s.layer = layer;
        s.position = position;
        s.width = width;
        s.values = std::move(host);
        options.on_checkpoint(s);
    }

    void emit_checkpoint_host(const char* name, int layer, int position,
                               std::vector<float> host) {
        if (!options.on_checkpoint) return;
        CheckpointSample s;
        s.name = name;
        s.layer = layer;
        s.position = position;
        s.width = static_cast<int>(host.size());
        s.values = std::move(host);
        options.on_checkpoint(s);
    }

    void launch_linear(const char* op, const TensorView& w, int n, int k, const float* x,
                       int tokens, float* out_f32, std::uint16_t* out_bf16,
                       std::uint16_t* residual_buf, int mode) {
        const std::uint64_t wb = w.bytes;
        const std::uint64_t read =
            wb * static_cast<std::uint64_t>(tokens) +
            static_cast<std::uint64_t>(tokens) * k * 4ull +
            (mode == 2 ? static_cast<std::uint64_t>(tokens) * n * 2ull : 0);
        const std::uint64_t write =
            static_cast<std::uint64_t>(tokens) * n * (mode == 0 ? 4ull : 2ull);
        const double flops = 2.0 * n * k * tokens;
        const char* route = options.linear_policy == LinearPolicy::AllowA8 ? "a8-dot4"
                                                                          : "a16-fast";
        traced(op, route, tokens, n, k, 1, wb, read, write, flops, [&] {
            if (options.linear_policy == LinearPolicy::AllowA8) {
                const auto* x8 = x_i8_dev.as<std::int8_t>();
                const auto* sc = a8_scale_dev.as<float>();
                const auto* sm = a8_sum_dev.as<std::int32_t>();
                const auto* fl = token_flags_dev.as<std::int32_t>();
                if (mode == 0)
                    ops::linear_ptq_a8_f32(w.dev, n, k, x8, sc, sm, fl, tokens, x, out_f32,
                                           lanes_per_row, stream->handle());
                else if (mode == 1)
                    ops::linear_ptq_a8_bf16(w.dev, n, k, x8, sc, sm, fl, tokens, x, out_bf16,
                                            lanes_per_row, stream->handle());
                else
                    ops::linear_ptq_a8_add_bf16(w.dev, n, k, x8, sc, sm, fl, tokens, x,
                                                residual_buf, lanes_per_row, stream->handle());
            } else {
                const auto* xh = x_half_dev.as<std::uint16_t>();
                const auto* inv = inv_scale_dev.as<float>();
                const auto* fl = token_flags_dev.as<std::int32_t>();
                if (mode == 0)
                    ops::linear_ptq_a16fast_f32(w.dev, n, k, xh, inv, fl, tokens, x, out_f32,
                                                lanes_per_row, stream->handle());
                else if (mode == 1)
                    ops::linear_ptq_a16fast_bf16(w.dev, n, k, xh, inv, fl, tokens, x, out_bf16,
                                                 lanes_per_row, stream->handle());
                else
                    ops::linear_ptq_a16fast_add_bf16(w.dev, n, k, xh, inv, fl, tokens, x,
                                                     residual_buf, lanes_per_row, stream->handle());
            }
        });
    }

    bool can_fuse_decode() const noexcept { return lanes_per_row == 16; }

    void trace_fused_linear(const char* op, int total_n, const TensorView& w0, const TensorView& w1,
                            const TensorView* w2, const char* phase_alias, std::uint64_t flops_n,
                            auto&& fn) {
        const char* route =
            options.linear_policy == LinearPolicy::AllowA8 ? "a8-dot4-fused" : "a16-fast-fused";
        auto scope = trace.op(stream->handle(), op, route, 1, total_n, kHidden, 1,
                              w0.bytes + w1.bytes + (w2 ? w2->bytes : 0), 0, 0,
                              2.0 * static_cast<double>(flops_n) * kHidden);
        (void)phase_alias;
        fn();
    }

    void forward_chunk(const std::vector<int>& ids, int start_position, int head_row,
                       const char* phase = "run", int step = 0,
                       const std::int32_t* ids_device_override = nullptr,
                       int history_slot = -1) {
        const int T = static_cast<int>(ids.size());
        if (T <= 0 || T > chunk_capacity || start_position < 0 ||
            start_position + T > options.max_context)
            throw std::invalid_argument("forward_chunk: invalid token extent");
        trace.set_step(phase, step);
        const std::int32_t* ids_d = ids_device_override;
        if (!ids_d) {
            const std::size_t id_bytes = static_cast<std::size_t>(T) * sizeof(std::int32_t);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(ids_dev.data(), ids.data(), id_bytes,
                                            hipMemcpyHostToDevice, stream->handle()));
            trace.note_transfer("H2D", id_bytes);
            h2d_bytes += id_bytes;
            ids_d = ids_dev.as<std::int32_t>();
        }
        auto* residual_d = residual;
        const auto& tok = model->tokenizer();

        const float* signs2048 = signs_ptr(*model, 2048);
        const float* signs6144 = signs_ptr(*model, 6144);

        traced("embedding.gather_inverse", "ptq1_0-inverse-h512", T, 0, kHidden, 1,
               static_cast<std::uint64_t>(T) * 16ull * 28ull,
               static_cast<std::uint64_t>(T) * 16ull * 28ull + 2048ull * 4ull,
               static_cast<std::uint64_t>(T) * kHidden * 2ull, 0.0, [&] {
                   ops::embedding_gather_ptq(model->token_embedding().dev, ids_d, T, signs2048,
                                             residual_d, stream->handle());
               });
        // Capture the last row of each forward: for decode (T == 1) that is the
        // token being generated; for prefill it is the token whose logits predict
        // the first generated token. This keeps R15 layer-order comparison available
        // at the prefill boundary without copying every prompt row.
        const bool ck = static_cast<bool>(options.on_checkpoint);
        const int ck_row = T - 1;
        const int ck_pos = start_position + ck_row;
        const std::size_t ck_off = static_cast<std::size_t>(ck_row);
        if (ck)
            emit_checkpoint("embedding", -1, ck_pos, residual_d + ck_off * kHidden, kHidden,
                             CheckpointDtype::BF16);

        for (int layer = 0; layer < ModelConfig::kLayers; ++layer) {
            const LayerWeights& lw = model->layer(layer);
            if (lw.full_attention) {
                const std::size_t attn_layer = static_cast<std::size_t>(lw.attn_index);
                const std::uint16_t* k_cache_layer = nullptr;
                const std::uint16_t* v_cache_layer = nullptr;
                std::uint8_t* k_cache_rot4_layer = nullptr;
                std::uint8_t* v_cache_rot4_layer = nullptr;
                if (kv_rot) {
                    k_cache_rot4_layer =
                        k_cache.as<std::uint8_t>() + attn_layer * kv_rot_k_layer_bytes;
                    v_cache_rot4_layer =
                        v_cache.as<std::uint8_t>() + attn_layer * kv_rot_v_layer_bytes;
                } else {
                    k_cache_layer = k_cache.as<std::uint16_t>() +
                                    attn_layer * 2ull * options.max_context * kHeadDim;
                    v_cache_layer = v_cache.as<std::uint16_t>() +
                                    attn_layer * 2ull * options.max_context * kHeadDim;
                }
                traced("fused.rmsnorm_rotate.attn_input", "fused-producer-h512", T, 0, kHidden, 1,
                       0, static_cast<std::uint64_t>(T) * kHidden * 6ull + kHidden * 4ull,
                       static_cast<std::uint64_t>(T) * kHidden * 8ull, 14.0 * kHidden * T, [&] {
                           producer_rmsnorm_rotate(
                               residual_d, static_cast<const float*>(lw.input_norm.dev),
                               ModelConfig::kRmsEps, T);
                       });
                if (ck)
                    emit_checkpoint("rmsnorm", layer, ck_pos, rotated + ck_off * kHidden, kHidden,
                                     CheckpointDtype::F32);
                if (T == 1 && can_fuse_decode()) {
                    const int n_qg = 2 * kHeads * kHeadDim;
                    const int n_kv = kKvHeads * kHeadDim;
                    trace_fused_linear("linear.attn_qkv", n_qg + 2 * n_kv, lw.attn_q, lw.attn_k,
                                       &lw.attn_v, "attn", n_qg + 2 * n_kv, [&] {
                        if (options.linear_policy == LinearPolicy::AllowA8)
                            ops::linear_ptq_a8_gemv_fused(
                                lw.attn_q.dev, n_qg, nullptr, qg, 1,
                                lw.attn_k.dev, n_kv, nullptr, key, 1,
                                lw.attn_v.dev, n_kv, nullptr, value, 1,
                                x_i8_dev.as<std::int8_t>(), a8_scale_dev.as<float>(),
                                a8_sum_dev.as<std::int32_t>(), token_flags_dev.as<std::int32_t>(),
                                1, rotated, lanes_per_row, stream->handle());
                        else
                            ops::linear_ptq_a16fast_gemv_fused(
                                lw.attn_q.dev, n_qg, nullptr, qg, 1,
                                lw.attn_k.dev, n_kv, nullptr, key, 1,
                                lw.attn_v.dev, n_kv, nullptr, value, 1,
                                x_half_dev.as<std::uint16_t>(), inv_scale_dev.as<float>(),
                                token_flags_dev.as<std::int32_t>(), 1, rotated, lanes_per_row,
                                stream->handle());
                    });
                } else {
                    launch_linear("linear.attn_q_gate", lw.attn_q, 2 * kHeads * kHeadDim, kHidden,
                                  rotated, T, nullptr, qg, nullptr, 1);
                    launch_linear("linear.attn_k", lw.attn_k, kKvHeads * kHeadDim, kHidden, rotated,
                                  T, nullptr, key, nullptr, 1);
                    launch_linear("linear.attn_v", lw.attn_v, kKvHeads * kHeadDim, kHidden, rotated,
                                  T, nullptr, value, nullptr, 1);
                }
                if (ck) {
                    emit_checkpoint("q", layer, ck_pos, qg + ck_off * (2 * kHeads * kHeadDim),
                                     2 * kHeads * kHeadDim, CheckpointDtype::BF16);
                    emit_checkpoint("k", layer, ck_pos, key + ck_off * (kKvHeads * kHeadDim),
                                     kKvHeads * kHeadDim, CheckpointDtype::BF16);
                    emit_checkpoint("v", layer, ck_pos, value + ck_off * (kKvHeads * kHeadDim),
                                     kKvHeads * kHeadDim, CheckpointDtype::BF16);
                }
                traced("attention.norm_rope", "qk-rmsnorm-partial-rope-d64", T, 0,
                       kHeads * kHeadDim, 1, 0,
                       static_cast<std::uint64_t>(T) *
                           (2 * kHeads * kHeadDim + kKvHeads * kHeadDim) * 2ull,
                       static_cast<std::uint64_t>(T) *
                           (kHeads * kHeadDim + kKvHeads * kHeadDim) * 2ull,
                       0.0, [&] {
                           ops::attention_norm_rope(
                               qg, key, static_cast<const float*>(lw.attn_q_norm.dev),
                               static_cast<const float*>(lw.attn_k_norm.dev),
                               ModelConfig::kRmsEps, T, start_position, q_rope, k_rope,
                               stream->handle());
                       });
                if (ck) {
                    emit_checkpoint("rope_q", layer, ck_pos, q_rope + ck_off * (kHeads * kHeadDim),
                                     kHeads * kHeadDim, CheckpointDtype::BF16);
                    emit_checkpoint("rope_k", layer, ck_pos, k_rope + ck_off * (kKvHeads * kHeadDim),
                                     kKvHeads * kHeadDim, CheckpointDtype::BF16);
                }
                const std::uint64_t attn_cache_bytes =
                    static_cast<std::uint64_t>(kHeads) * 1024ull *
                    static_cast<std::uint64_t>(T) *
                    (static_cast<std::uint64_t>(start_position) + 1ull +
                     static_cast<std::uint64_t>(T - 1) / 2ull);
                if (kv_rot) {
                    const std::string route = kv_rot_mode_name + "-kv";
                    const bool kvlinc_dense = kv_rot_k_bits == 128 || kv_rot_k_bits == 129;
                    const std::uint64_t per_token_bytes =
                        kvlinc_dense
                            ? 288ull
                            : static_cast<std::uint64_t>(2ull) *
                                  ((kv_rot_k_bits == 8 ? 288ull
                                                       : (kv_rot_k_bits == 48
                                                              ? 136ull
                                                              : (kv_rot_k_bits == 64 ? 180ull
                                                                                     : 144ull))) +
                                   (kv_rot_v_bits == 8 ? 288ull
                                                       : (kv_rot_v_bits == 48
                                                              ? 136ull
                                                              : (kv_rot_v_bits == 64 ? 180ull
                                                                                     : 144ull))));
                    traced("kv.append", route.c_str(), T, 0, kKvHeads * kHeadDim, 1, 0,
                           static_cast<std::uint64_t>(T) * 2ull * kKvHeads * kHeadDim * 2ull,
                           static_cast<std::uint64_t>(T) * per_token_bytes, 0.0, [&] {
                               ops::append_kv_rot(kv_rot_k_bits, kv_rot_v_bits, k_rope,
                                                  value, T, start_position,
                                                  options.max_context, k_cache_rot4_layer,
                                                  v_cache_rot4_layer, stream->handle(),
                                                  q_rope, kHeads);
                           });
                    traced("attention.causal_gqa", route.c_str(), T, kHeads, kHeadDim, 1, 0,
                           static_cast<std::uint64_t>(T) * kHeads * kHeadDim * 2ull +
                               attn_cache_bytes / 2ull,
                           static_cast<std::uint64_t>(T) * kHeads * kHeadDim * 2ull,
                           4.0 * T * kHeads * (start_position + T) * kHeadDim, [&] {
                               ops::attention_forward_rot(
                                   kv_rot_k_bits, kv_rot_v_bits, q_rope, k_cache_rot4_layer,
                                   v_cache_rot4_layer, T, start_position,
                                   options.max_context, attn, stream->handle());
                           });
                } else {
                    traced("kv.append", "default-bf16-k-fp16-rne-v", T, 0,
                           kKvHeads * kHeadDim, 1, 0,
                           static_cast<std::uint64_t>(T) * 2ull * kKvHeads * kHeadDim * 2ull,
                           static_cast<std::uint64_t>(T) * 2ull * kKvHeads * kHeadDim * 2ull,
                           0.0, [&] {
                               ops::append_kv_default(
                                   k_rope, value, T, start_position, options.max_context,
                                   const_cast<std::uint16_t*>(k_cache_layer),
                                   const_cast<std::uint16_t*>(v_cache_layer), stream->handle());
                           });
                    if (ck) {
                        std::vector<float> kvals(static_cast<std::size_t>(kKvHeads) * kHeadDim);
                        std::vector<float> vvals(static_cast<std::size_t>(kKvHeads) * kHeadDim);
                        std::vector<std::uint16_t> raw(static_cast<std::size_t>(kKvHeads) * kHeadDim);
                        for (int h = 0; h < kKvHeads; ++h) {
                            const std::size_t off =
                                (static_cast<std::size_t>(h) * options.max_context +
                                 static_cast<std::size_t>(ck_pos)) *
                                kHeadDim;
                            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                                raw.data() + static_cast<std::size_t>(h) * kHeadDim,
                                k_cache_layer + off, kHeadDim * sizeof(std::uint16_t),
                                hipMemcpyDeviceToHost, stream->handle()));
                            stream->synchronize();
                            for (int d = 0; d < kHeadDim; ++d)
                                kvals[static_cast<std::size_t>(h) * kHeadDim + d] =
                                    bf16_bits_to_f32(raw[static_cast<std::size_t>(h) * kHeadDim + d]);
                            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                                raw.data() + static_cast<std::size_t>(h) * kHeadDim,
                                v_cache_layer + off, kHeadDim * sizeof(std::uint16_t),
                                hipMemcpyDeviceToHost, stream->handle()));
                            stream->synchronize();
                            for (int d = 0; d < kHeadDim; ++d)
                                vvals[static_cast<std::size_t>(h) * kHeadDim + d] =
                                    fp16_bits_to_f32(raw[static_cast<std::size_t>(h) * kHeadDim + d]);
                        }
                        emit_checkpoint_host("kv_store_k", layer, ck_pos, std::move(kvals));
                        emit_checkpoint_host("kv_store_v", layer, ck_pos, std::move(vvals));
                    }
                    traced("attention.causal_gqa", "default-bf16-k-fp16-v-fp32-fma", T,
                           kHeads, kHeadDim, 1, 0,
                           static_cast<std::uint64_t>(T) * kHeads * kHeadDim * 2ull +
                               attn_cache_bytes,
                           static_cast<std::uint64_t>(T) * kHeads * kHeadDim * 2ull,
                           4.0 * T * kHeads * (start_position + T) * kHeadDim, [&] {
                               ops::attention_forward_default(
                                   q_rope, k_cache_layer, v_cache_layer, T, start_position,
                                   options.max_context, attn, stream->handle());
                           });
                }
                if (ck)
                    emit_checkpoint("attention", layer, ck_pos, attn + ck_off * (kHeads * kHeadDim),
                                     kHeads * kHeadDim, CheckpointDtype::BF16);
                traced("fused.sigmoid_gate_rotate.attn_output", "fused-producer-h512", T, 0,
                       kHidden, 1, 0,
                       static_cast<std::uint64_t>(T) * (2ull * kHeads * kHeadDim + kHidden) * 2ull,
                       static_cast<std::uint64_t>(T) * kHidden * 8ull, 13.0 * kHidden * T, [&] {
                           producer_sigmoid_gate_rotate(qg, attn, T);
                       });
                launch_linear("linear.attn_output", lw.attn_output, kHidden, kHidden, rotated,
                              T, nullptr, nullptr, residual_d, 2);
                if (ck)
                    emit_checkpoint("o_proj", layer, ck_pos, residual_d + ck_off * kHidden, kHidden,
                                     CheckpointDtype::BF16);
            } else {
                const int gdn_idx = lw.gdn_index;
                auto* gdn_conv_state = conv_state.as<std::uint16_t>() +
                                       static_cast<std::size_t>(gdn_idx) * kConvStateElements;
                float* gdn_recurrent = recurrent_state.as<float>() +
                                       static_cast<std::size_t>(gdn_idx) * kRecurrentStateFloats;
                traced("gdn.norm_control", "rmsnorm-f32gain-alpha-beta-f32", T, 0, kHidden, 1,
                       static_cast<std::uint64_t>(2 * kGdnHeads) * kHidden * 4ull,
                       static_cast<std::uint64_t>(T) * kHidden * 2ull +
                           static_cast<std::uint64_t>(2 * kGdnHeads) * kHidden * 4ull +
                           kHidden * 4ull,
                       static_cast<std::uint64_t>(T) *
                           (kHidden * 2ull + 2ull * kGdnHeads * 4ull),
                       0.0, [&] {
                           ops::gdn_norm_control_parallel_alpha(
                               residual_d, static_cast<const float*>(lw.input_norm.dev),
                               ModelConfig::kRmsEps, static_cast<const float*>(lw.ssm_alpha.dev),
                               static_cast<const float*>(lw.ssm_beta.dev),
                               static_cast<const float*>(lw.ssm_a.dev),
                               static_cast<const float*>(lw.ssm_dt_bias.dev), T, hidden, g_f32,
                               beta_f32, stream->handle());
                       });
                if (ck)
                    emit_checkpoint("rmsnorm", layer, ck_pos, hidden + ck_off * kHidden, kHidden,
                                     CheckpointDtype::BF16);
                traced("rotate.gdn_input", "h512-d-fused-producer", T, 0, kHidden, 1, 0,
                       static_cast<std::uint64_t>(T) * kHidden * 2ull + kHidden * 4ull,
                       static_cast<std::uint64_t>(T) * kHidden * 8ull, 9.0 * kHidden * T, [&] {
                           rotate_activation(hidden, signs2048, T, kHidden);
                       });
                if (T == 1 && can_fuse_decode()) {
                    trace_fused_linear("linear.gdn_qkv_z", kGdnChannels + kHidden, lw.attn_qkv,
                                       lw.attn_gate, nullptr, "gdn", kGdnChannels + kHidden, [&] {
                        if (options.linear_policy == LinearPolicy::AllowA8)
                            ops::linear_ptq_a8_gemv_fused(
                                lw.attn_qkv.dev, kGdnChannels, qkv_raw, nullptr, 0,
                                lw.attn_gate.dev, kHidden, nullptr, z_bf, 1,
                                nullptr, 0, nullptr, nullptr, 0,
                                x_i8_dev.as<std::int8_t>(), a8_scale_dev.as<float>(),
                                a8_sum_dev.as<std::int32_t>(), token_flags_dev.as<std::int32_t>(),
                                1, rotated, lanes_per_row, stream->handle());
                        else
                            ops::linear_ptq_a16fast_gemv_fused(
                                lw.attn_qkv.dev, kGdnChannels, qkv_raw, nullptr, 0,
                                lw.attn_gate.dev, kHidden, nullptr, z_bf, 1,
                                nullptr, 0, nullptr, nullptr, 0,
                                x_half_dev.as<std::uint16_t>(), inv_scale_dev.as<float>(),
                                token_flags_dev.as<std::int32_t>(), 1, rotated, lanes_per_row,
                                stream->handle());
                    });
                } else {
                    launch_linear("linear.gdn_qkv", lw.attn_qkv, kGdnChannels, kHidden, rotated, T,
                                  qkv_raw, nullptr, nullptr, 0);
                    launch_linear("linear.gdn_z", lw.attn_gate, kHidden, kHidden, rotated, T,
                                  nullptr, z_bf, nullptr, 1);
                }
                if (ck)
                    emit_checkpoint("gdn_qkv", layer, ck_pos, qkv_raw + ck_off * kGdnChannels,
                                     kGdnChannels, CheckpointDtype::F32);
                traced("gdn.conv_silu_split", "conv4-silu-state-bf16", T, 0, kGdnChannels, 1,
                       static_cast<std::uint64_t>(kGdnChannels) * 4ull * 4ull,
                       static_cast<std::uint64_t>(T) * kGdnChannels * 4ull +
                           static_cast<std::uint64_t>(kGdnChannels) * 3ull * 2ull,
                       static_cast<std::uint64_t>(T) * kGdnChannels * 2ull, 0.0, [&] {
                           ops::gdn_conv_silu_split(
                               qkv_raw, static_cast<const float*>(lw.ssm_conv.dev),
                               gdn_conv_state, T, q_bf, k_bf, v_bf, stream->handle());
                       });
                traced("gdn.normalize_qk", "l2-norm-eps1e-6", T, 0, kHidden, 1, 0,
                       static_cast<std::uint64_t>(T) * 2ull * kHidden * 2ull,
                       static_cast<std::uint64_t>(T) * 2ull * kHidden * 4ull,
                       3.0 * T * 2 * kHidden, [&] {
                           ops::gdn_normalize_qk(q_bf, k_bf, T, qn_f32, kn_f32,
                                                 stream->handle());
                       });
                const std::uint64_t state_bytes_layer =
                    static_cast<std::uint64_t>(kGdnHeads) * kGdnHeadDim * kGdnHeadDim * 4ull;
                traced("gdn.recurrent", "fp32-state-warp-rows-chunk-registers", T, kGdnHeads,
                       kGdnHeadDim, 1, 0,
                       state_bytes_layer * 2ull + static_cast<std::uint64_t>(T) * kHidden * 8ull,
                       state_bytes_layer + static_cast<std::uint64_t>(T) * kHidden * 2ull,
                       6.0 * T * kGdnHeads * kGdnHeadDim * kGdnHeadDim, [&] {
                           if (T == 1)
                               ops::gdn_recurrent_decode_alpha(
                                   qn_f32, kn_f32, v_bf, g_f32, beta_f32, gdn_recurrent,
                                   o_bf, stream->handle());
                           else
                               ops::gdn_recurrent_chunk_alpha(
                                   qn_f32, kn_f32, v_bf, g_f32, beta_f32, gdn_recurrent, T,
                                   o_bf, stream->handle());
                       });
                if (ck)
                    emit_checkpoint("gdn", layer, ck_pos, o_bf + ck_off * kHidden, kHidden,
                                     CheckpointDtype::BF16);
                traced("fused.gated_norm_rotate.gdn_output", "fused-producer-h512", T, 0,
                       kHidden, 1, 0,
                       static_cast<std::uint64_t>(T) * 2ull * kHidden * 2ull + 128ull * 4ull,
                       static_cast<std::uint64_t>(T) * kHidden * 8ull, 14.0 * kHidden * T, [&] {
                           producer_gated_norm_rotate(
                               o_bf, z_bf, static_cast<const float*>(lw.ssm_norm.dev),
                               ModelConfig::kRmsEps, T);
                       });
                launch_linear("linear.gdn_output", lw.ssm_out, kHidden, kHidden, rotated, T,
                              nullptr, nullptr, residual_d, 2);
                if (ck)
                    emit_checkpoint("o_proj", layer, ck_pos, residual_d + ck_off * kHidden, kHidden,
                                     CheckpointDtype::BF16);
            }

            traced("fused.rmsnorm_rotate.ffn_input", "fused-producer-h512", T, 0, kHidden, 1, 0,
                   static_cast<std::uint64_t>(T) * kHidden * 6ull + kHidden * 4ull,
                   static_cast<std::uint64_t>(T) * kHidden * 8ull, 14.0 * kHidden * T, [&] {
                       producer_rmsnorm_rotate(
                           residual_d, static_cast<const float*>(lw.post_attention_norm.dev),
                           ModelConfig::kRmsEps, T);
                   });
            if (ck)
                emit_checkpoint("ffn_norm", layer, ck_pos, rotated + ck_off * kHidden, kHidden,
                                 CheckpointDtype::F32);
            if (T == 1 && can_fuse_decode()) {
                trace_fused_linear("linear.ffn_gate_up", 2 * kIntermediate, lw.ffn_gate,
                                   lw.ffn_up, nullptr, "ffn", 2 * kIntermediate, [&] {
                    if (options.linear_policy == LinearPolicy::AllowA8)
                        ops::linear_ptq_a8_gemv_fused(
                            lw.ffn_gate.dev, kIntermediate, gate_f32, nullptr, 0,
                            lw.ffn_up.dev, kIntermediate, up_f32, nullptr, 0,
                            nullptr, 0, nullptr, nullptr, 0,
                            x_i8_dev.as<std::int8_t>(), a8_scale_dev.as<float>(),
                            a8_sum_dev.as<std::int32_t>(), token_flags_dev.as<std::int32_t>(),
                            1, rotated, lanes_per_row, stream->handle());
                    else
                        ops::linear_ptq_a16fast_gemv_fused(
                            lw.ffn_gate.dev, kIntermediate, gate_f32, nullptr, 0,
                            lw.ffn_up.dev, kIntermediate, up_f32, nullptr, 0,
                            nullptr, 0, nullptr, nullptr, 0,
                            x_half_dev.as<std::uint16_t>(), inv_scale_dev.as<float>(),
                            token_flags_dev.as<std::int32_t>(), 1, rotated, lanes_per_row,
                            stream->handle());
                });
            } else {
                launch_linear("linear.ffn_gate", lw.ffn_gate, kIntermediate, kHidden, rotated, T,
                              gate_f32, nullptr, nullptr, 0);
                launch_linear("linear.ffn_up", lw.ffn_up, kIntermediate, kHidden, rotated, T,
                              up_f32, nullptr, nullptr, 0);
            }
            traced("fused.swiglu_rotate.ffn_intermediate", "fused-producer-h512-w6144", T, 0,
                   kIntermediate, 1, 0,
                   static_cast<std::uint64_t>(T) * kIntermediate * 8ull,
                   static_cast<std::uint64_t>(T) * kIntermediate * 8ull, 13.0 * kIntermediate * T,
                   [&] {
                       producer_swiglu_rotate(gate_f32, up_f32, T);
                   });
            launch_linear("linear.ffn_down", lw.ffn_down, kHidden, kIntermediate, rotated, T,
                          nullptr, nullptr, residual_d, 2);
            if (ck)
                emit_checkpoint("ffn", layer, ck_pos, residual_d + ck_off * kHidden, kHidden,
                                 CheckpointDtype::BF16);
        }

        traced("fused.rmsnorm_rotate.head_input", "fused-producer-h512", T, 0, kHidden, 1, 0,
               static_cast<std::uint64_t>(T) * kHidden * 6ull + kHidden * 4ull,
               static_cast<std::uint64_t>(T) * kHidden * 8ull, 14.0 * kHidden * T, [&] {
                   producer_rmsnorm_rotate(
                       residual_d, static_cast<const float*>(model->final_norm().dev),
                       ModelConfig::kRmsEps, T);
               });
        if (ck)
            emit_checkpoint("final_norm", -1, ck_pos, rotated + ck_off * kHidden, kHidden,
                             CheckpointDtype::F32);

        if (head_row >= 0) {
            if (head_row >= T) throw std::invalid_argument("head_row outside chunk");
            const float* xrow = rotated + static_cast<std::size_t>(head_row) * kHidden;
            const TensorView& head = model->token_embedding();
            const char* head_route = options.linear_policy == LinearPolicy::AllowA8 ? "a8-dot4"
                                                                                    : "a16-fast";
            traced("linear.head_tied", head_route, 1, kVocab, kHidden, 1, head.bytes,
                   head.bytes + kHidden * 4ull, static_cast<std::uint64_t>(kVocab) * 4ull,
                   2.0 * kVocab * kHidden, [&] {
                       if (options.linear_policy == LinearPolicy::AllowA8) {
                           ops::linear_ptq_a8_f32(
                               head.dev, kVocab, kHidden,
                               x_i8_dev.as<std::int8_t>() + static_cast<std::size_t>(head_row) * kHidden,
                               a8_scale_dev.as<float>() +
                                   static_cast<std::size_t>(head_row) * (kHidden / 32),
                               a8_sum_dev.as<std::int32_t>() +
                                   static_cast<std::size_t>(head_row) * (kHidden / 32),
                               token_flags_dev.as<std::int32_t>() + static_cast<std::size_t>(head_row) * (kHidden / 512), 1, xrow,
                               logits_dev.as<float>(), lanes_per_row, stream->handle());
                       } else {
                           ops::linear_ptq_a16fast_f32(
                               head.dev, kVocab, kHidden,
                               x_half_dev.as<std::uint16_t>() +
                                   static_cast<std::size_t>(head_row) * kHidden,
                               inv_scale_dev.as<float>() +
                                   static_cast<std::size_t>(head_row) * (kHidden / 32),
                               token_flags_dev.as<std::int32_t>() + static_cast<std::size_t>(head_row) * (kHidden / 512), 1, xrow,
                               logits_dev.as<float>(), lanes_per_row, stream->handle());
                       }
                   });
            if (options.on_checkpoint)
                emit_checkpoint("logits", -1, start_position + head_row,
                                 logits_dev.as<float>(), kVocab, CheckpointDtype::F32);
            traced("argmax.logits", "public-token-domain-multiblock", 1, kVocab, 0, 2, 0,
                   static_cast<std::uint64_t>(kVocab) * 4ull, 2048ull, 0.0, [&] {
                       auto* argmax_out = argmax_result_dev.as<unsigned char>();
                       ops::argmax_logits_f32(
                           logits_dev.as<float>(),
                           static_cast<int>(tok.public_token_count()),
                           reinterpret_cast<std::int32_t*>(argmax_out),
                           reinterpret_cast<float*>(argmax_out + 4),
                           argmax_scratch_val_dev.as<float>(),
                           argmax_scratch_idx_dev.as<std::int32_t>(), stream->handle(),
                           history_slot >= 0 ? output_tokens_dev.as<std::int32_t>() : nullptr,
                           history_slot);
                   });
        }
    }

    std::pair<int, float> read_argmax() {
        struct ArgmaxHost {
            std::int32_t token;
            float value;
        } result{-1, 0.0f};
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(&result, argmax_result_dev.data(), sizeof(result),
                                        hipMemcpyDeviceToHost, stream->handle()));
        trace.note_transfer("D2H", sizeof(result));
        d2h_bytes += sizeof(result);
        stream->synchronize();
        trace.note_sync();
        return {static_cast<int>(result.token), result.value};
    }

    void copy_logits_to_host(std::vector<float>& out) {
        out.resize(kVocab);
        const std::size_t bytes = static_cast<std::size_t>(kVocab) * sizeof(float);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(out.data(), logits_dev.data(), bytes,
                                        hipMemcpyDeviceToHost, stream->handle()));
        trace.note_transfer("D2H", bytes);
        d2h_bytes += bytes;
        stream->synchronize();
        trace.note_sync();
        if (trace.enabled()) trace.flush();
    }

    void reset_state() {
        if (generic) { generic->reset_state(); return; }
        conv_state.zero(*stream);
        recurrent_state.zero(*stream);
        k_cache.zero(*stream);
        v_cache.zero(*stream);
        stream->synchronize();
        trace.note_sync();
        if (trace.enabled()) trace.flush();
        initialized = true;
    }

    std::string startup_report() const {
        if (generic) return generic->startup_report();
        const auto& f = device.facts();
        std::ostringstream o;
        o << "ROCmInfer native RDNA2 engine\n"
          << "  target: ROCMINFER_TARGET=rdna2 gfx1031 (RX 6700 XT class), Windows x86_64 WDDM\n"
          << "  GPU: " << f.name << " (" << f.gfx << "), " << f.compute_units
          << " HIP multiprocessor(s), warp " << f.warp_size << "\n"
          << "  HIP runtime/driver: " << f.hip_runtime_version << "/" << f.hip_driver_version
          << ", HSA_OVERRIDE_GFX_VERSION=" << f.hsa_override << "\n"
          << "  model: " << options.model_path.string() << " (" << gguf.file_size << " B file, "
          << model->host_payload_bytes() << " B tensor payload = 151 PTQ1_0 + 169 F32; no "
             "conversion/expansion)\n"
          << "  residency: dense host RAM " << model->host_payload_bytes() << " B + VRAM "
          << model->device_payload_bytes() << " B; GDN state " << state_bytes
          << " B; KV " << (kv_bytes_each + kv_bytes_v) << " B at max_context=" << options.max_context
          << "; workspace " << workspace_bytes << " B (chunk " << chunk_capacity << ")\n"
          << "  policy: linear="
          << (options.linear_policy == LinearPolicy::A16Only ? "A16Only (default)"
                                                            : "AllowA8 (opt-in)")
          << ", KV=" << (kv_rot ? (kv_rot_mode_name + " K/V")
                                : std::string("default BF16 K / FP16_RNE V"))
          << ", lanes/row=" << lanes_per_row << "\n"
          << "  trace: " << (trace.enabled() ? options.trace.path : std::string("off"))
          << "\n";
        // Adaptive Phase 0 / deep-review env-var centralization: dump all
        // active ROCMINFER_RDNA2_* env vars so the scattered policy (108+ unique
        // vars across runtime + ops) is observable at startup. Env-gated:
        // ROCMINFER_RDNA2_POLICY_DUMP=1.
        if (std::getenv("ROCMINFER_RDNA2_POLICY_DUMP") != nullptr) {
#ifdef _WIN32
            char** envp = _environ;
#else
            extern char** environ;
#endif
            o << "  active policy env vars:\n";
#ifdef _WIN32
            for (char** ep = envp; ep && *ep; ++ep) {
#else
            for (char** ep = environ; ep && *ep; ++ep) {
#endif
                std::string entry(*ep);
                if (entry.rfind("ROCMINFER_RDNA2_", 0) == 0 ||
                    entry.rfind("ROCMINFER_ADAPTIVE_", 0) == 0)
                    o << "    " << entry << "\n";
            }
        }
        return o.str();
    }

    std::vector<GenerationResult> generate_multi_tokens(
        const std::vector<std::vector<int>>& prompts,
        const std::vector<GenerationOptions>& options) {
        if (!generic)
            throw std::runtime_error(
                "multi-sequence shared paged-KV generation requires the generic streaming "
                "runtime (Laguna shared paged path); dense PTQ1 engines are single-sequence");
        return generic->generate_multi_tokens(prompts, options);
    }

    std::vector<float> score_tokens(const std::vector<int>& tokens, int first_target) {
        if (generic) return generic->score_tokens(tokens, first_target);
        if (tokens.empty()) return {};
        if (first_target < 1 || first_target > static_cast<int>(tokens.size()))
            throw std::invalid_argument("score_tokens: first_target must be in [1, tokens.size()]");
        const auto& tok = model->tokenizer();
        for (const int id : tokens)
            if (!tok.is_valid_token(id))
                throw std::invalid_argument("score_tokens: token id outside public token domain");
        if (static_cast<int>(tokens.size()) > options.max_context)
            throw std::invalid_argument("score_tokens: token count exceeds max_context");
        reset_state();
        std::vector<float> out;
        out.reserve(static_cast<std::size_t>(tokens.size() - first_target));
        std::vector<float> host_logits;
        for (int i = 0; i + 1 < static_cast<int>(tokens.size()); ++i) {
            forward_chunk({tokens[static_cast<std::size_t>(i)]}, i, 0, "score", i);
            if (trace.enabled() && i + 1 < first_target) sync_and_flush();
            if (i + 1 >= first_target) {
                copy_logits_to_host(host_logits);
                const int target = tokens[static_cast<std::size_t>(i + 1)];
                const int valid = static_cast<int>(tok.public_token_count());
                float max_v = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < valid; ++j) max_v = std::max(max_v, host_logits[j]);
                double sum = 0.0;
                for (int j = 0; j < valid; ++j)
                    sum += std::exp(static_cast<double>(host_logits[j]) -
                                    static_cast<double>(max_v));
                const double logprob = static_cast<double>(host_logits[target]) -
                                       (static_cast<double>(max_v) + std::log(sum));
                out.push_back(static_cast<float>(logprob));
            }
        }
        if (trace.enabled()) trace.flush();
        return out;
    }

    std::vector<float> score_logits(const std::vector<int>& tokens, int first_target) {
        if (generic) return generic->score_logits(tokens, first_target);
        if (tokens.empty()) throw std::invalid_argument("score_logits: empty token list");
        if (first_target < 1 || first_target > static_cast<int>(tokens.size()))
            throw std::invalid_argument("score_logits: first_target must be in [1, tokens.size()]");
        const auto& tok = model->tokenizer();
        for (int id : tokens)
            if (!tok.is_valid_token(id))
                throw std::invalid_argument("score_logits: token id outside public token domain");
        if (static_cast<int>(tokens.size()) > options.max_context)
            throw std::invalid_argument("score_logits: token count exceeds max_context");
        reset_state();
        const int N = static_cast<int>(tokens.size());
        const int valid = static_cast<int>(tok.public_token_count());
        std::vector<float> out;
        out.reserve(static_cast<std::size_t>(N - first_target) * static_cast<std::size_t>(valid));
        std::vector<float> host_logits;
        for (int i = 0; i + 1 < N; ++i) {
            forward_chunk({tokens[static_cast<std::size_t>(i)]}, i, 0, "score", i);
            if (trace.enabled() && i + 1 < first_target) sync_and_flush();
            if (i + 1 >= first_target) {
                copy_logits_to_host(host_logits);
                out.insert(out.end(), host_logits.begin(), host_logits.begin() + valid);
            }
        }
        if (trace.enabled()) trace.flush();
        return out;
    }

    GenerationResult generate_tokens(std::vector<int> prompt_ids,
                                     const GenerationOptions& go) {
        // Inner-loop autotune (arXiv:2602.14759): on the first generate_tokens
        // call, if ROCMINFER_RDNA2_LOOP_AUTOTUNE=1, run the test cycle to find
        // the best (R, start, end) loop config. Uses the first 64 tokens of the
        // prompt as calibration data. The selected config overrides env vars.
        if (generic && !loop_autotuned_ &&
            std::getenv("ROCMINFER_RDNA2_LOOP_AUTOTUNE") != nullptr) {
            loop_autotuned_ = true;
            std::vector<int> calib(prompt_ids.begin(),
                prompt_ids.begin() + std::min<std::size_t>(prompt_ids.size(), 64));
            auto result = generic->autotune_inner_loop(calib);
            if (result.r > 0) {
                saved_loop_r_ = result.r;
                saved_loop_start_ = result.start;
                saved_loop_end_ = result.end;
            }
            if (result.r > 0 && adaptive) {
                adaptive->publish_event("LoopAutotuneCompleted",
                    "{\"R\":" + std::to_string(result.r) +
                    ",\"start\":" + std::to_string(result.start) +
                    ",\"end\":" + std::to_string(result.end) +
                    ",\"score\":" + std::to_string(result.score) + "}");
                adaptive->mip().metadata["inner_loop_r"] = std::to_string(result.r);
                adaptive->mip().metadata["inner_loop_start"] = std::to_string(result.start);
                adaptive->mip().metadata["inner_loop_end"] = std::to_string(result.end);
                adaptive->mip().metadata["inner_loop_score"] = std::to_string(result.score);
            }
        }
        if (generic) return generic->generate_tokens(std::move(prompt_ids), go);
        const auto& tok = tokenizer_ref();
        if (prompt_ids.empty()) throw std::invalid_argument("prompt token list is empty");
        if (go.max_new_tokens < 0) throw std::invalid_argument("max_new_tokens must be nonnegative");
        for (const int id : prompt_ids)
            if (!tok.is_valid_token(id))
                throw std::invalid_argument("prompt token id outside public token domain");
        if (static_cast<int>(prompt_ids.size()) > options.max_context)
            throw std::invalid_argument("prompt exceeds max_context");
        GenerationResult result;
        result.prompt_token_ids = prompt_ids;
        result.prefill_tokens = static_cast<int>(prompt_ids.size());
        const auto total_start = std::chrono::steady_clock::now();
        reset_state();

        const auto prefill_start = std::chrono::steady_clock::now();
        int pos = 0;
        const int prompt_len = static_cast<int>(prompt_ids.size());
        while (pos < prompt_len) {
            const int T = std::min(chunk_capacity, prompt_len - pos);
            std::vector<int> ids(prompt_ids.begin() + pos, prompt_ids.begin() + pos + T);
            const int head_row = (pos + T == prompt_len) ? (T - 1) : -1;
            forward_chunk(ids, pos, head_row, "prefill", pos / chunk_capacity, nullptr,
                          head_row >= 0 ? 0 : -1);
            pos += T;
        }
        std::pair<int, float> next = read_argmax();
        const auto prefill_end = std::chrono::steady_clock::now();
        result.prefill_seconds = std::chrono::duration<double>(prefill_end - prefill_start).count();

        std::vector<int> stop_ids = go.stop_token_ids;
        if (stop_ids.empty()) {
            stop_ids.push_back(tok.eos_token_id());
            stop_ids.push_back(tok.pad_token_id());
        }
        auto is_stop = [&](int id) {
            return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end();
        };
        int decode_step = 0;
        const auto decode_start = std::chrono::steady_clock::now();
        // Fast asynchronous device-token chain: when no configured stop token can occur in the
        // public domain, the head argmax writes each generated token into both argmax_result_dev
        // (the next embedding input) and the device output history, so the host enqueues all
        // decode steps without per-token H2D/D2H/sync and copies the bounded output history once.
        bool stop_reachable = false;
        for (int id : stop_ids)
            if (id >= 0 && id < static_cast<int>(tok.public_token_count())) stop_reachable = true;
        if (!stop_reachable && go.max_new_tokens > 1) {
            const int first_token = next.first;
            if (!is_stop(first_token)) {
                result.output_token_ids.push_back(first_token);
                const int max_extra = std::min(
                    go.max_new_tokens - 1, std::max(0, options.max_context - pos));
                for (int i = 1; i <= max_extra; ++i) {
                    forward_chunk({first_token}, pos, 0, "decode", i - 1,
                                  argmax_result_dev.as<std::int32_t>(), i);
                    ++pos;
                }
                const int produced = 1 + max_extra;
                if (produced < go.max_new_tokens) result.hit_stop = true;
                if (produced > 1) {
                    std::vector<std::int32_t> host_tokens(static_cast<std::size_t>(produced));
                    const std::size_t out_bytes =
                        static_cast<std::size_t>(produced) * sizeof(std::int32_t);
                    ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                        host_tokens.data(), output_tokens_dev.data(), out_bytes,
                        hipMemcpyDeviceToHost, stream->handle()));
                    trace.note_transfer("D2H", out_bytes);
                    d2h_bytes += out_bytes;
                    stream->synchronize();
                    trace.note_sync();
                    for (int i = 1; i < produced; ++i)
                        result.output_token_ids.push_back(host_tokens[static_cast<std::size_t>(i)]);
                }
            } else {
                result.hit_stop = true;
            }
        } else {
            // Stop-checkable decode path: batch up to 8 device-chained decode steps per host
            // sync, then process the produced tokens in order with exact stop/max/context
            // semantics (a stop token is excluded and later batched tokens are discarded).
            std::vector<std::int32_t> queued;
            std::size_t qpos = 0;
            bool use_initial = true;
            while (static_cast<int>(result.output_token_ids.size()) < go.max_new_tokens) {
                const int token = use_initial ? next.first : queued[qpos++];
                use_initial = false;
                if (is_stop(token)) {
                    result.hit_stop = true;
                    break;
                }
                result.output_token_ids.push_back(token);
                if (static_cast<int>(result.output_token_ids.size()) >= go.max_new_tokens) break;
                if (pos >= options.max_context) {
                    result.hit_stop = true;
                    break;
                }
                if (qpos < queued.size()) continue;
                const int remaining = go.max_new_tokens -
                                      static_cast<int>(result.output_token_ids.size());
                const int batch = std::min({8, remaining, options.max_context - pos});
                if (batch <= 0) {
                    result.hit_stop = true;
                    break;
                }
                // argmax_result_dev holds `token` (the previous read/prefill or the last token of
                // the previous batch), which is also the embedding input for each next step.
                queued.resize(static_cast<std::size_t>(batch));
                for (int j = 0; j < batch; ++j) {
                    forward_chunk({token}, pos, 0, "decode", decode_step,
                                  argmax_result_dev.as<std::int32_t>(), j);
                    pos += 1;
                    ++decode_step;
                }
                const std::size_t out_bytes =
                    static_cast<std::size_t>(batch) * sizeof(std::int32_t);
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(queued.data(), output_tokens_dev.data(), out_bytes,
                                                hipMemcpyDeviceToHost, stream->handle()));
                trace.note_transfer("D2H", out_bytes);
                d2h_bytes += out_bytes;
                stream->synchronize();
                trace.note_sync();
                qpos = 0;
            }
        }
        const auto decode_end = std::chrono::steady_clock::now();
        result.decode_tokens = static_cast<int>(result.output_token_ids.size());
        result.decode_generated_tokens = std::max(0, result.decode_tokens - 1);
        result.decode_seconds =
            result.decode_generated_tokens > 0
                ? std::chrono::duration<double>(decode_end - decode_start).count()
                : 0.0;
        result.total_seconds = std::chrono::duration<double>(decode_end - total_start).count();
        if (!go.skip_text_decode) result.text = tok.decode(result.output_token_ids, true);
        return result;
    }
};

Rdna2Engine::Rdna2Engine(EngineOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}
Rdna2Engine::~Rdna2Engine() = default;

const DeviceFacts& Rdna2Engine::facts() const { return impl_->device.facts(); }
std::string Rdna2Engine::startup_report() const { return impl_->startup_report(); }
std::vector<int> Rdna2Engine::tokenize(std::string_view text) const {
    return impl_->tokenizer_ref().encode(text);
}
std::string Rdna2Engine::decode(const std::vector<int>& ids, bool skip_special) const {
    return impl_->tokenizer_ref().decode(ids, skip_special);
}

void Rdna2Engine::decode_single(int id, bool skip_special, std::string& out) const {
    impl_->tokenizer_ref().decode_single(id, skip_special, out);
}
std::string Rdna2Engine::render_chat(std::string_view user_text, std::string_view system_text,
                                     bool enable_thinking) const {
    return impl_->tokenizer_ref().render_chat(user_text, system_text, enable_thinking);
}

std::string Rdna2Engine::render_chat(const std::vector<ChatTurn>& turns,
                                     bool enable_thinking) const {
    std::vector<text::GgufTokenizer::ChatTurn> converted;
    converted.reserve(turns.size());
    for (const ChatTurn& t : turns) converted.push_back({t.role, t.content});
    return impl_->tokenizer_ref().render_chat_turns(converted, enable_thinking);
}
std::size_t Rdna2Engine::public_token_count() const noexcept {
    return impl_->tokenizer_ref().public_token_count();
}
int Rdna2Engine::eos_token_id() const noexcept { return impl_->tokenizer_ref().eos_token_id(); }

GenerationResult Rdna2Engine::generate_tokens(std::vector<int> prompt_token_ids,
                                              const GenerationOptions& options) {
    return impl_->generate_tokens(std::move(prompt_token_ids), options);
}

std::vector<GenerationResult> Rdna2Engine::generate_multi_tokens(
    const std::vector<std::vector<int>>& prompt_token_ids,
    const std::vector<GenerationOptions>& options) {
    return impl_->generate_multi_tokens(prompt_token_ids, options);
}

GenerationResult Rdna2Engine::generate_text(std::string_view prompt,
                                            const GenerationOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> ids;
    if (options.use_chat_template) {
        const std::string rendered = impl_->tokenizer_ref().render_chat(
            prompt, options.system_prompt, options.enable_thinking);
        ids = impl_->tokenizer_ref().encode(rendered);
    } else {
        ids = impl_->tokenizer_ref().encode(prompt);
    }
    const auto t1 = std::chrono::steady_clock::now();
    auto result = impl_->generate_tokens(std::move(ids), options);
    result.prepare_seconds = std::chrono::duration<double>(t1 - t0).count();
    return result;
}

std::vector<float> Rdna2Engine::score_tokens(const std::vector<int>& tokens, int first_target) {
    return impl_->score_tokens(tokens, first_target);
}

std::vector<float> Rdna2Engine::score_logits(const std::vector<int>& tokens,
                                             int first_target) {
    return impl_->score_logits(tokens, first_target);
}

void Rdna2Engine::reset_state() { impl_->reset_state(); }
void Rdna2Engine::write_trace() {
    if (!impl_->stream) return;
    impl_->stream->synchronize();
    impl_->trace.finish();
    if (impl_->adaptive) {
        // Drain any device-side routing histogram (no-op when observation is off).
        if (impl_->generic) impl_->generic->flush_adaptive_route_counts();
        // Record observed ops from the trace into the adaptive observer, and
        // feed KIAE + MIP kernel stats so the kernel-intelligence and profile
        // subsystems are no longer empty shells. Each trace op becomes one
        // KernelStat (aggregated by name in the MIP) and one KernelCandidate
        // (correctness-first selection in KIAE). Adaptive Phase 0/5: make
        // dispatch observable and reproducible.
        auto& kiae = impl_->adaptive->kiae();
        auto& mip_kernels = impl_->adaptive->mip().kernels;
        mip_kernels.clear();
        for (const auto& op : impl_->trace.ops()) {
            const std::string name = op.op ? op.op : "";
            rocminfer::adaptive::ObservedOp o;
            o.op = name;
            o.tokens = op.tokens;
            o.host_ms = op.host_ms;
            o.device_ms = op.device_ms;
            o.launches = op.launches;
            impl_->adaptive->observer().record(o);
            // MIP kernel stats (name, launches, device_ms, host_ms, bytes).
            rocminfer::adaptive::KernelStat ks;
            ks.name = name;
            ks.launches = op.launches;
            ks.device_ms = op.device_ms;
            ks.host_ms = op.host_ms;
            ks.bytes = op.read_bytes + op.write_bytes;
            mip_kernels.push_back(ks);
            // KIAE kernel candidates (correctness-first: tok_s from device_ms).
            // correct=true because the trace recorded the op without an error;
            // AIRS can invalidate later when it reports a numerical issue.
            if (op.device_ms > 0.0 && op.tokens > 0) {
                rocminfer::adaptive::KernelCandidate kc;
                kc.name = name;
                kc.tok_s = double(op.tokens) / (op.device_ms / 1000.0);
                kc.correct = true;
                kc.hw = impl_->device.facts().name;
                kiae.add(kc);
            }
        }
        // Finalize to a sidecar next to the model. Offload to the AsyncWorker
        // pool so file I/O (JSON + MDBX writes) does not block the caller.
        // The AdaptiveEngine destructor calls worker_.stop(), which joins all
        // pending tasks, so the engine outlives any submitted work.
        std::string base = impl_->options.model_path.string();
        impl_->adaptive->worker().submit(
            [a = impl_->adaptive.get(), base]() { a->finalize(base + ".adaptive.json"); });
    }
}

void Rdna2Engine::set_adaptive_perf(double prefill_tok_s, double decode_tok_s) {
    if (impl_->adaptive) {
        impl_->adaptive->mip().prefill_tok_s = prefill_tok_s;
        impl_->adaptive->mip().decode_tok_s = decode_tok_s;
    }
}
Rdna2Engine::AutotuneResult Rdna2Engine::autotune_inner_loop(
    const std::vector<int>& calib_ids) {
    if (!impl_->generic) return {};
    auto r = impl_->generic->autotune_inner_loop(calib_ids);
    return {r.r, r.start, r.end, r.score, r.diverged};
}
void Rdna2Engine::set_inner_loop(int r, int start, int end) {
    if (impl_->generic) impl_->generic->set_inner_loop(r, start, end);
}

GenerationResult Rdna2Engine::recursive_self_aggregation(
    std::string_view prompt, const GenerationOptions& options,
    int population_n, int rounds) {
    // Recursive Self-Aggregation (arXiv:2509.26626): test-time scaling via
    // population generation + iterative recombination. No training needed.
    //
    // Diversity comes from two sources:
    // 1. Temperature sampling (primary): each candidate runs with temperature
    //    0.7 / top_p 0.9 (or the caller's temperature if set). The RNG is
    //    clock-seeded, so each candidate draws different tokens.
    // 2. Different inner-loop configs (structural): R=0 baseline, R=2/R=3 at
    //    different layer ranges produce different hidden states via MoE routing
    //    divergence (arXiv:2605.09165, 2609.40316). This adds structural
    //    diversity on top of the stochastic diversity.
    //
    // Algorithm:
    //   1. Generate N candidates with different loop configs.
    //   2. Build an aggregation prompt: question + all candidates → "combine".
    //   3. Generate the aggregated answer.
    //   4. For rounds 2..K: replace the weakest candidate with the previous
    //      aggregate, re-aggregate.
    //   5. Return the final aggregate.
    const auto& tok = impl_->tokenizer_ref();
    const int L = impl_->generic ? impl_->generic->total_layers() : 0;

    // Diverse loop configs for the population. Falls back to R=0 (no loop) if
    // the model has too few layers or the loop isn't supported. With
    // temperature > 0, diversity also comes from stochastic sampling — the loop
    // configs add structural diversity on top.
    struct LoopCfg { int r, s, e; };
    std::vector<LoopCfg> cfgs;
    if (L >= 8) {
        cfgs.push_back({0, 0, 0});                              // baseline, no loop
        cfgs.push_back({2, L * 3 / 10, L * 4 / 10});           // early-mid, R=2
        cfgs.push_back({2, L * 4 / 10, L * 5 / 10});           // mid, R=2
        cfgs.push_back({3, L * 5 / 10, L * 6 / 10});           // late-mid, R=3
    } else {
        for (int i = 0; i < population_n; ++i) cfgs.push_back({0, 0, 0});
    }
    while (static_cast<int>(cfgs.size()) < population_n)
        cfgs.push_back(cfgs.back());

    auto run_with_cfg = [&](const LoopCfg& cfg, std::string_view p) -> GenerationResult {
        if (impl_->generic) impl_->generic->set_inner_loop(cfg.r, cfg.s, cfg.e);
        auto go = options;
        go.on_token = nullptr; // no streaming during population generation
        // If temperature is 0, use a moderate temperature for population diversity.
        if (go.temperature <= 0.0f) {
            go.temperature = 0.7f;
            go.top_p = 0.9f;
            go.seed = 0; // clock-seeded → different per call
        }
        return impl_->generate_tokens(
            tok.encode(tok.render_chat(p, options.system_prompt, options.enable_thinking)),
            go);
    };

    // Step 1: generate the population.
    std::vector<GenerationResult> population;
    population.reserve(static_cast<std::size_t>(population_n));
    for (int i = 0; i < population_n; ++i)
        population.push_back(run_with_cfg(cfgs[static_cast<std::size_t>(i)], prompt));

    // Reset loop to off for aggregation rounds (the aggregate itself doesn't loop).
    if (impl_->generic) impl_->generic->set_inner_loop(0, 0, 0);

    GenerationResult best = population[0];
    auto build_agg_prompt = [&](const std::vector<GenerationResult>& pop) -> std::string {
        std::string s = "Below is a question with ";
        s += std::to_string(pop.size());
        s += " candidate answers. Combine the correct parts of all candidates ";
        s += "into a single improved answer. Discard any incorrect reasoning.\n\n";
        s += "Question: ";
        s += prompt;
        s += "\n\n";
        for (std::size_t i = 0; i < pop.size(); ++i) {
            s += "Candidate ";
            s += std::to_string(i + 1);
            s += ": ";
            s += pop[i].text.empty() ? tok.decode(pop[i].output_token_ids) : pop[i].text;
            s += "\n\n";
        }
        s += "Combined answer:";
        return s;
    };

    // Steps 2-4: iterative aggregation.
    for (int round = 0; round < rounds; ++round) {
        const std::string agg_prompt = build_agg_prompt(population);
        auto go = options;
        go.on_token = nullptr;
        auto agg = impl_->generate_tokens(
            tok.encode(tok.render_chat(agg_prompt, options.system_prompt, options.enable_thinking)),
            go);
        if (std::getenv("ROCMINFER_RDNA2_RSA_DEBUG"))
            std::fprintf(stderr, "[rsa] round %d aggregate: %.80s...\n",
                         round, agg.text.c_str());
        // Replace the weakest candidate (shortest output = likely worst) with
        // the aggregate, keeping diversity in the population.
        std::size_t weakest = 0;
        for (std::size_t i = 1; i < population.size(); ++i)
            if (population[i].output_token_ids.size() < population[weakest].output_token_ids.size())
                weakest = i;
        population[weakest] = std::move(agg);
        best = population[weakest];
    }

    // Step 5: final aggregation over the evolved population.
    if (rounds > 0) {
        const std::string final_prompt = build_agg_prompt(population);
        auto go = options;
        best = impl_->generate_tokens(
            tok.encode(tok.render_chat(final_prompt, options.system_prompt, options.enable_thinking)),
            go);
    }

    // Restore loop to autotuned/env config.
    if (impl_->saved_loop_r_ > 0)
        impl_->generic->set_inner_loop(impl_->saved_loop_r_,
                                       impl_->saved_loop_start_,
                                       impl_->saved_loop_end_);
    return best;
}

void Rdna2Engine::write_adaptive(const std::string& path) {
    if (!impl_->adaptive) return;
    if (impl_->generic) impl_->generic->flush_adaptive_route_counts();
    impl_->adaptive->finalize(path);
}

} // namespace rocminfer
