#include "engine/models/qwen35/gguf_model.h"
#include "engine/core/hip_check.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace rocminfer::engine::models::qwen35 {
namespace {

using artifact::GgufError;
using artifact::GgufValue;

std::string layer_prefix(int l) { return "blk." + std::to_string(l) + "."; }

struct ExpectedTensor {
    std::vector<std::uint64_t> raw_dims; // GGUF ne[] order
    std::uint32_t type;
};

std::map<std::string, ExpectedTensor> expected_tensors() {
    std::map<std::string, ExpectedTensor> out;
    out["output_norm.weight"] = {{2048}, 0};
    out["token_embd.weight"] = {{2048, 248320}, 143};
    for (int l = 0; l < ModelConfig::kLayers; ++l) {
        const std::string p = layer_prefix(l);
        out[p + "attn_norm.weight"] = {{2048}, 0};
        out[p + "post_attention_norm.weight"] = {{2048}, 0};
        out[p + "ffn_gate.weight"] = {{2048, 6144}, 143};
        out[p + "ffn_up.weight"] = {{2048, 6144}, 143};
        out[p + "ffn_down.weight"] = {{6144, 2048}, 143};
        if (l % 4 == 3) {
            out[p + "attn_q.weight"] = {{2048, 4096}, 143};
            out[p + "attn_k.weight"] = {{2048, 512}, 143};
            out[p + "attn_v.weight"] = {{2048, 512}, 143};
            out[p + "attn_output.weight"] = {{2048, 2048}, 143};
            out[p + "attn_q_norm.weight"] = {{256}, 0};
            out[p + "attn_k_norm.weight"] = {{256}, 0};
        } else {
            out[p + "attn_qkv.weight"] = {{2048, 6144}, 143};
            out[p + "attn_gate.weight"] = {{2048, 2048}, 143};
            out[p + "ssm_out.weight"] = {{2048, 2048}, 143};
            out[p + "ssm_alpha.weight"] = {{2048, 16}, 0};
            out[p + "ssm_beta.weight"] = {{2048, 16}, 0};
            out[p + "ssm_a"] = {{16}, 0};
            out[p + "ssm_dt.bias"] = {{16}, 0};
            out[p + "ssm_conv1d.weight"] = {{4, 6144}, 0};
            out[p + "ssm_norm.weight"] = {{128}, 0};
        }
    }
    return out;
}

void expect_u64(const artifact::GgufFile& g, const char* key, std::uint64_t expected) {
    const auto got = g.value(key).require_u64(key);
    if (got != expected)
        throw GgufError(std::string("GGUF key '") + key + "' = " + std::to_string(got) +
                        ", expected " + std::to_string(expected));
}
void expect_neg1(const artifact::GgufFile& g, const char* key) {
    const auto got = g.value(key).require_i64(key);
    if (got != -1)
        throw GgufError(std::string("GGUF key '") + key + "' = " + std::to_string(got) +
                        ", expected -1");
}
void expect_str(const artifact::GgufFile& g, const char* key, std::string_view expected) {
    const auto& got = g.value(key).require_string(key);
    if (got != expected)
        throw GgufError(std::string("GGUF key '") + key + "' = '" + got + "', expected '" +
                        std::string(expected) + "'");
}

} // namespace

GgufQwen35Model::GgufQwen35Model(const artifact::GgufFile& gguf, const Device& device,
                                 const Stream& stream)
    : gguf_(gguf) {
    // ---- Metadata validation (fail closed on any mismatch for this registered recipe) ----
    expect_str(gguf_, "general.architecture", "qwen35");
    expect_str(gguf_, "general.type", "model");
    expect_u64(gguf_, "qwen35.block_count", 24);
    expect_u64(gguf_, "qwen35.embedding_length", 2048);
    expect_u64(gguf_, "qwen35.feed_forward_length", 6144);
    expect_u64(gguf_, "qwen35.attention.head_count", 8);
    expect_u64(gguf_, "qwen35.attention.head_count_kv", 2);
    expect_u64(gguf_, "qwen35.attention.key_length", 256);
    expect_u64(gguf_, "qwen35.attention.value_length", 256);
    expect_u64(gguf_, "qwen35.ssm.conv_kernel", 4);
    expect_u64(gguf_, "qwen35.ssm.state_size", 128);
    expect_u64(gguf_, "qwen35.ssm.group_count", 16);
    expect_u64(gguf_, "qwen35.ssm.time_step_rank", 16);
    expect_u64(gguf_, "qwen35.ssm.inner_size", 2048);
    expect_u64(gguf_, "qwen35.full_attention_interval", 4);
    expect_u64(gguf_, "qwen35.rope.dimension_count", 64);
    const auto& sections = gguf_.value("qwen35.rope.dimension_sections")
                               .require_ints("qwen35.rope.dimension_sections");
    if (sections.size() != 4 || sections[0] != 11 || sections[1] != 11 ||
        sections[2] != 10 || sections[3] != 0)
        throw GgufError("qwen35.rope.dimension_sections must be [11,11,10,0]");
    const double freq = gguf_.value("qwen35.rope.freq_base").require_f64("qwen35.rope.freq_base");
    if (freq != 1.0e7) throw GgufError("qwen35.rope.freq_base must be 1e7");
    const double eps = gguf_.value("qwen35.attention.layer_norm_rms_epsilon")
                           .require_f64("qwen35.attention.layer_norm_rms_epsilon");
    if (std::fabs(eps - 1.0e-6) > 1.0e-9) throw GgufError("qwen35 rms epsilon must be 1e-6");
    if (!gguf_.value("prism.hadamard.tied_output").require_bool("prism.hadamard.tied_output"))
        throw GgufError("prism.hadamard.tied_output must be true");
    expect_u64(gguf_, "prism.hadamard.version", 2);
    expect_u64(gguf_, "prism.hadamard.block_size", 512);
    expect_str(gguf_, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    expect_str(gguf_, "prism.hadamard.axis", "input-last-dimension");
    expect_str(gguf_, "prism.hadamard.sign_mode", "explicit");
    const auto& widths = gguf_.value("prism.hadamard.sign_widths")
                             .require_ints("prism.hadamard.sign_widths");
    if (widths.size() != 2 || widths[0] != 2048 || widths[1] != 6144)
        throw GgufError("prism.hadamard.sign_widths must be [2048,6144]");
    const auto& sign_ints = gguf_.value("prism.hadamard.sign_values")
                                .require_ints("prism.hadamard.sign_values");
    if (sign_ints.size() != 8192)
        throw GgufError("prism.hadamard.sign_values must hold 8192 signs");
    signs_host_.resize(8192);
    for (std::size_t i = 0; i < sign_ints.size(); ++i) {
        const std::int64_t v = static_cast<std::int64_t>(sign_ints[i]);
        if (v != 1 && v != -1) throw GgufError("prism.hadamard.sign_values must be +-1");
        signs_host_[i] = static_cast<float>(v);
    }
    const auto& inverse_names = gguf_.value("prism.hadamard.inverse_weight_names")
                                    .require_strings("prism.hadamard.inverse_weight_names");
    if (inverse_names.size() != 1 || inverse_names[0] != "token_embd.weight")
        throw GgufError("prism.hadamard.inverse_weight_names must be [token_embd.weight]");
    const auto& folded_names = gguf_.value("prism.hadamard.weight_names")
                                   .require_strings("prism.hadamard.weight_names");

    // ---- Exact tensor table validation ----
    const auto expected = expected_tensors();
    if (gguf_.tensors.size() != expected.size() || expected.size() != 320)
        throw GgufError("tensor table count differs from the registered Bonsai 2B layout");
    if (gguf_.has_tensor("output.weight"))
        throw GgufError("tied Bonsai 2B GGUF must not carry output.weight");
    std::set<std::string> expected_folded;
    std::uint64_t ptq_bytes = 0, f32_bytes = 0, max_end = 0;
    for (const auto& [name, exp] : expected) {
        if (!gguf_.has_tensor(name))
            throw GgufError("missing expected tensor '" + name + "'");
        const auto& ti = gguf_.tensor(name);
        if (ti.type != exp.type || ti.dims != exp.raw_dims)
            throw GgufError("tensor '" + name + "' has unexpected type or shape");
        if (ti.type == 143) {
            ptq_bytes += ti.nbytes;
            if (name != "token_embd.weight") expected_folded.insert(name);
        } else {
            f32_bytes += ti.nbytes;
        }
        max_end = std::max(max_end, ti.offset + ti.nbytes);
    }
    if (gguf_.tensors.size() != 320)
        throw GgufError("unexpected tensor count");
    if (gguf_.file_size != ModelConfig::kFileBytes ||
        gguf_.data_offset != ModelConfig::kDataOffset ||
        gguf_.payload_bytes != ModelConfig::kPayloadBytes || max_end != ModelConfig::kPayloadBytes ||
        gguf_.file_size - gguf_.data_offset != ModelConfig::kPayloadBytes)
        throw GgufError("Bonsai 2B GGUF byte table differs from the registered file");
    if (ptq_bytes != ModelConfig::kPtqBytes || f32_bytes != ModelConfig::kF32Bytes)
        throw GgufError("Bonsai 2B tensor class byte totals differ from the registered file");
    std::set<std::string> folded_seen;
    for (const auto& name : folded_names) {
        if (!folded_seen.insert(name).second)
            throw GgufError("duplicate prism.hadamard.weight_names entry '" + name + "'");
    }
    if (folded_seen.size() != 150 || folded_seen != expected_folded)
        throw GgufError("prism.hadamard.weight_names differs from the folded PTQ set");

    // ---- Dense payload: read once to host RAM, upload verbatim once to VRAM ----
    artifact::read_gguf_payload_exact(gguf_.path, gguf_, host_payload_);
    if (host_payload_.size() != ModelConfig::kPayloadBytes)
        throw GgufError("GGUF payload size differs from the registered model");
    device_payload_ = DeviceBuffer::allocate(host_payload_.size(), "dense_gguf_payload");
    constexpr std::size_t kStageBytes = 16ULL << 20;
    PinnedBuffer staging = PinnedBuffer::allocate(kStageBytes, 0);
    for (std::size_t off = 0; off < host_payload_.size(); off += kStageBytes) {
        const std::size_t chunk = std::min(kStageBytes, host_payload_.size() - off);
        std::memcpy(staging.data(), host_payload_.data() + off, chunk);
        NINFER_HIP_CHECK(hipMemcpyAsync(static_cast<std::uint8_t*>(device_payload_.data()) + off,
                                        staging.data(), chunk, hipMemcpyHostToDevice,
                                        stream.handle()));
        stream.synchronize();
    }
    signs_device_ = DeviceBuffer::allocate(signs_host_.size() * sizeof(float), "rotation_signs");
    std::memcpy(staging.data(), signs_host_.data(), signs_host_.size() * sizeof(float));
    NINFER_HIP_CHECK(hipMemcpyAsync(signs_device_.data(), staging.data(),
                                    signs_host_.size() * sizeof(float), hipMemcpyHostToDevice,
                                    stream.handle()));
    stream.synchronize();

    // Validate ssm_a now that host payload is available.
    for (int l = 0; l < ModelConfig::kLayers; ++l) {
        if (l % 4 == 3) continue;
        const auto& ti = gguf_.tensor(layer_prefix(l) + "ssm_a");
        const auto* vals = reinterpret_cast<const float*>(host_payload_.data() + ti.offset);
        if (ti.numel != 16) throw GgufError("ssm_a must contain 16 values");
        for (std::uint64_t i = 0; i < ti.numel; ++i) {
            if (!std::isfinite(vals[i]) || !(vals[i] < 0.0f))
                throw GgufError("ssm_a values must be finite and strictly negative");
        }
    }

    auto make_view = [&](const std::string& name) {
        const auto& ti = gguf_.tensor(name);
        TensorView v;
        v.name = name;
        v.ptq1 = ti.type == 143;
        v.numel = ti.numel;
        v.bytes = ti.nbytes;
        v.payload_offset = ti.offset;
        v.host = host_payload_.data() + ti.offset;
        v.dev = static_cast<const std::uint8_t*>(device_payload_.data()) + ti.offset;
        if (ti.dims.size() == 1) {
            v.rows = 1;
            v.width = static_cast<std::uint32_t>(ti.dims[0]);
        } else if (ti.dims.size() == 2) {
            v.width = static_cast<std::uint32_t>(ti.dims[0]);
            v.rows = static_cast<std::uint32_t>(ti.dims[1]);
        } else {
            throw GgufError("registered model expects rank-1/2 tensors");
        }
        if (v.ptq1 && (v.width % 128 != 0))
            throw GgufError("PTQ1_0 tensor width is not a multiple of 128");
        return v;
    };

    token_embedding_ = make_view("token_embd.weight");
    final_norm_ = make_view("output_norm.weight");
    layers_.resize(ModelConfig::kLayers);
    int gdn_index = 0, attn_index = 0;
    for (int l = 0; l < ModelConfig::kLayers; ++l) {
        const std::string p = layer_prefix(l);
        LayerWeights& lw = layers_[l];
        lw.full_attention = (l % 4 == 3);
        lw.input_norm = make_view(p + "attn_norm.weight");
        lw.post_attention_norm = make_view(p + "post_attention_norm.weight");
        lw.ffn_gate = make_view(p + "ffn_gate.weight");
        lw.ffn_up = make_view(p + "ffn_up.weight");
        lw.ffn_down = make_view(p + "ffn_down.weight");
        if (lw.full_attention) {
            lw.attn_index = attn_index++;
            lw.attn_q = make_view(p + "attn_q.weight");
            lw.attn_k = make_view(p + "attn_k.weight");
            lw.attn_v = make_view(p + "attn_v.weight");
            lw.attn_output = make_view(p + "attn_output.weight");
            lw.attn_q_norm = make_view(p + "attn_q_norm.weight");
            lw.attn_k_norm = make_view(p + "attn_k_norm.weight");
        } else {
            lw.gdn_index = gdn_index++;
            lw.attn_qkv = make_view(p + "attn_qkv.weight");
            lw.attn_gate = make_view(p + "attn_gate.weight");
            lw.ssm_out = make_view(p + "ssm_out.weight");
            lw.ssm_alpha = make_view(p + "ssm_alpha.weight");
            lw.ssm_beta = make_view(p + "ssm_beta.weight");
            lw.ssm_a = make_view(p + "ssm_a");
            lw.ssm_dt_bias = make_view(p + "ssm_dt.bias");
            lw.ssm_conv = make_view(p + "ssm_conv1d.weight");
            lw.ssm_norm = make_view(p + "ssm_norm.weight");
        }
    }
    tokenizer_ = std::make_unique<text::GgufTokenizer>(gguf_);
}

} // namespace rocminfer::engine::models::qwen35
