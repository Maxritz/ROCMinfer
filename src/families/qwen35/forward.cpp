#include "families/qwen35/forward.h"
#include "runtime/gguf_runtime_impl.h"
#include "core/hip_check.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace rocminfer::families::qwen35 {
namespace {

using rocminfer::artifact::GgufError;
using rocminfer::artifact::GgufValue;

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

void expect_u64(const rocminfer::artifact::GgufFile& g, const char* key, std::uint64_t expected) {
    const auto got = g.value(key).require_u64(key);
    if (got != expected)
        throw GgufError(std::string("GGUF key '") + key + "' = " + std::to_string(got) +
                        ", expected " + std::to_string(expected));
}
void expect_neg1(const rocminfer::artifact::GgufFile& g, const char* key) {
    const auto got = g.value(key).require_i64(key);
    if (got != -1)
        throw GgufError(std::string("GGUF key '") + key + "' = " + std::to_string(got) +
                        ", expected -1");
}
void expect_str(const rocminfer::artifact::GgufFile& g, const char* key, std::string_view expected) {
    const auto& got = g.value(key).require_string(key);
    if (got != expected)
        throw GgufError(std::string("GGUF key '") + key + "' = '" + got + "', expected '" +
                        std::string(expected) + "'");
}

} // namespace

GgufQwen35Model::GgufQwen35Model(const rocminfer::artifact::GgufFile& gguf, const Device& device,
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
    rocminfer::artifact::read_gguf_payload_exact(gguf_.path, gguf_, host_payload_);
    if (host_payload_.size() != ModelConfig::kPayloadBytes)
        throw GgufError("GGUF payload size differs from the registered model");
    device_payload_ = DeviceBuffer::allocate(host_payload_.size(), "dense_gguf_payload");
    constexpr std::size_t kStageBytes = 16ULL << 20;
    PinnedBuffer staging = PinnedBuffer::allocate(kStageBytes, 0);
    for (std::size_t off = 0; off < host_payload_.size(); off += kStageBytes) {
        const std::size_t chunk = std::min(kStageBytes, host_payload_.size() - off);
        std::memcpy(staging.data(), host_payload_.data() + off, chunk);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(static_cast<std::uint8_t*>(device_payload_.data()) + off,
                                        staging.data(), chunk, hipMemcpyHostToDevice,
                                        stream.handle()));
        stream.synchronize();
    }
    signs_device_ = DeviceBuffer::allocate(signs_host_.size() * sizeof(float), "rotation_signs");
    std::memcpy(staging.data(), signs_host_.data(), signs_host_.size() * sizeof(float));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(signs_device_.data(), staging.data(),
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

} // namespace rocminfer::families::qwen35


namespace rocminfer {

void GenericRuntime::Impl::init_qwen35d() {
        Qwen35DenseConfig& c = q35d;
        const int block_count = static_cast<int>(
            gguf.value("qwen35.block_count").require_u64("qwen35.block_count"));
        c.nextn = gguf.contains("qwen35.nextn_predict_layers")
                      ? static_cast<int>(gguf.value("qwen35.nextn_predict_layers")
                                             .require_u64("qwen35.nextn_predict_layers"))
                      : 0;
        if (c.nextn < 0 || c.nextn > 1)
            throw std::runtime_error("qwen35: unsupported nextn count");
        c.layers = block_count - c.nextn;
        c.hidden = static_cast<int>(
            gguf.value("qwen35.embedding_length").require_u64("qwen35.embedding_length"));
        c.inter = static_cast<int>(
            gguf.value("qwen35.feed_forward_length").require_u64("qwen35.feed_forward_length"));
        c.heads = static_cast<int>(
            gguf.value("qwen35.attention.head_count").require_u64("qwen35.attention.head_count"));
        c.kv_heads = static_cast<int>(gguf.value("qwen35.attention.head_count_kv")
                                          .require_u64("qwen35.attention.head_count_kv"));
        c.head_dim = static_cast<int>(gguf.value("qwen35.attention.key_length")
                                          .require_u64("qwen35.attention.key_length"));
        c.rope_dim = static_cast<int>(gguf.value("qwen35.rope.dimension_count")
                                          .require_u64("qwen35.rope.dimension_count"));
        c.rope_theta = static_cast<float>(
            gguf.value("qwen35.rope.freq_base").require_f64("qwen35.rope.freq_base"));
        c.eps = static_cast<float>(gguf.value("qwen35.attention.layer_norm_rms_epsilon")
                                       .require_f64("qwen35.attention.layer_norm_rms_epsilon"));
        c.gdn_k_heads = static_cast<int>(
            gguf.value("qwen35.ssm.group_count").require_u64("qwen35.ssm.group_count"));
        c.gdn_v_heads = static_cast<int>(
            gguf.value("qwen35.ssm.time_step_rank").require_u64("qwen35.ssm.time_step_rank"));
        c.gdn_head_dim = static_cast<int>(
            gguf.value("qwen35.ssm.state_size").require_u64("qwen35.ssm.state_size"));
        c.gdn_conv = static_cast<int>(
            gguf.value("qwen35.ssm.conv_kernel").require_u64("qwen35.ssm.conv_kernel"));
        if (c.layers <= 0 || c.hidden <= 0 || c.inter <= 0 || c.heads <= 0 || c.kv_heads <= 0 ||
            c.heads % c.kv_heads != 0 || c.head_dim <= 0 || c.head_dim > 512 ||
            c.rope_dim <= 0 || c.rope_dim > c.head_dim || (c.rope_dim & 1) != 0 ||
            c.gdn_k_heads <= 0 || c.gdn_v_heads <= 0 || c.gdn_head_dim != 128 ||
            c.gdn_conv != 4)
            throw std::runtime_error("qwen35 dense: unsupported geometry");
        const int gdn_v_dim = c.gdn_v_heads * c.gdn_head_dim;
        // (Rotated widths must be multiples of the Hadamard block; checked
        // in the rotation-metadata branch below.)
        if (gguf.contains("prism.hadamard.gdn_v_grouped"))
            c.gdn_v_grouped =
                gguf.value("prism.hadamard.gdn_v_grouped").require_bool("prism.hadamard.gdn_v_grouped");
        c.recurrent.resize(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool has_qsa = gguf.has_tensor(p + "attn_q.weight");
            c.recurrent[static_cast<std::size_t>(l)] = !has_qsa;
        }

        // Hadamard metadata and signs. Prism-rotated artifacts carry them; a plain
        // GGUF of the same architecture runs without the activation rotations.
        // Two artifact generations exist:
        //  - block-1024 files (block_size 1024, sign_widths [hidden, gdn_v, inter]);
        //  - Prism Bonsai-2B files (block_size 512, sign_widths [hidden, inter]):
        //    only two sign tables because GDN_V == heads*head_dim == hidden for
        //    that geometry, so the hidden table serves all three rotation sites.
        // Both normalize to the unified device layout [hidden | gdn_v | inter]
        // that qwen35d_forward_chunk reads via fixed offsets.
        if (gguf.contains("prism.hadamard.block_size") ||
            gguf.contains("prism.hadamard.sign_values")) {
            c.rotated = true;
            if (!gguf.contains("prism.hadamard.block_size"))
                throw std::runtime_error("qwen35 dense: missing prism.hadamard.block_size");
            const std::uint64_t blk =
                gguf.value("prism.hadamard.block_size").require_u64("prism.hadamard.block_size");
            if (blk != 512 && blk != 1024)
                throw std::runtime_error("qwen35 dense: unsupported Hadamard block size");
            c.hadamard_block = static_cast<int>(blk);
            if ((c.hidden % c.hadamard_block) != 0 || (gdn_v_dim % c.hadamard_block) != 0 ||
                (c.inter % c.hadamard_block) != 0)
                throw std::runtime_error(
                    "qwen35 dense: rotated widths must be multiples of the Hadamard block");
            {
            const auto& widths = gguf.value("prism.hadamard.sign_widths")
                                     .require_ints("prism.hadamard.sign_widths");
            const auto& signs = gguf.value("prism.hadamard.sign_values")
                                    .require_ints("prism.hadamard.sign_values");
            const std::size_t H = static_cast<std::size_t>(c.hidden);
            const std::size_t GV = static_cast<std::size_t>(gdn_v_dim);
            const std::size_t I = static_cast<std::size_t>(c.inter);
            const std::size_t sign_total = H + GV + I;
            // The attention output Hadamard uses the GDN-V sign table in forward
            // (`signs_gdn`). Only widths equal to GDN_V have a valid sign region.
            if (c.heads * c.head_dim != gdn_v_dim)
                throw std::runtime_error(
                    "qwen35 dense: rotated artifacts require heads*head_dim == gdn_v_dim");
            std::vector<float> host_signs(sign_total);
            auto load_table = [&](std::size_t file_off, std::size_t dst_off, std::size_t n) {
                if (file_off + n > signs.size())
                    throw std::runtime_error("qwen35 dense: sign values length mismatch");
                for (std::size_t i = 0; i < n; ++i) {
                    const std::int64_t v = static_cast<std::int64_t>(signs[file_off + i]);
                    if (v != 1 && v != -1)
                        throw std::runtime_error("qwen35 dense: sign values must be +-1");
                    host_signs[dst_off + i] = static_cast<float>(v);
                }
            };
            if (widths.size() == 3) {
                if (static_cast<int>(widths[0]) != c.hidden ||
                    static_cast<int>(widths[1]) != gdn_v_dim ||
                    static_cast<int>(widths[2]) != c.inter)
                    throw std::runtime_error("qwen35 dense: sign widths mismatch");
                if (signs.size() != sign_total)
                    throw std::runtime_error("qwen35 dense: sign values length mismatch");
                load_table(0, 0, H);
                load_table(H, H, GV);
                load_table(H + GV, H + GV, I);
            } else if (widths.size() == 2) {
                if (static_cast<int>(widths[0]) != c.hidden ||
                    static_cast<int>(widths[1]) != c.inter || GV != H ||
                    signs.size() != H + I)
                    throw std::runtime_error(
                        "qwen35 dense: two-table sign form requires sign_widths [hidden, inter] "
                        "with gdn_v_dim == hidden");
                load_table(0, 0, H);         // hidden table
                load_table(0, H, GV);        // gdn_v aliases the hidden table (GV == H)
                load_table(H, H + GV, I);    // inter table
            } else {
                throw std::runtime_error("qwen35 dense: sign widths mismatch");
            }
            q35d_sign_dev = DeviceBuffer::allocate(sign_total * 4, "q35d_signs");
            if (cpu_backend_enabled() || vulkan_backend_enabled()) {
                std::memcpy(q35d_sign_dev.data(), host_signs.data(), sign_total * 4);
            } else {
                PinnedBuffer pin = PinnedBuffer::allocate(sign_total * 4, 0);
                std::memcpy(pin.data(), host_signs.data(), sign_total * 4);
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(q35d_sign_dev.data(), pin.data(), sign_total * 4,
                                                hipMemcpyHostToDevice, stream.handle()));
                stream.synchronize();
            }
            }
        }

        q35d_tok_embd = &tensor("token_embd.weight");
        q35d_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : q35d_tok_embd;
        q35d_output_norm = &tensor("output_norm.weight");
        if (q35d_tok_embd->dims.size() != 2 ||
            q35d_tok_embd->dims[0] != std::uint64_t(c.hidden))
            throw std::runtime_error("qwen35 dense: token_embd shape mismatch");
        c.vocab = static_cast<int>(q35d_tok_embd->dims[1]);
        copy_tensor_f32_to_device(*q35d_output_norm, q35d_output_norm_dev);
        {
            const int half = c.rope_dim / 2;
            std::vector<float> inv(static_cast<std::size_t>(half));
            for (int p = 0; p < half; ++p)
                inv[static_cast<std::size_t>(p)] = static_cast<float>(
                    1.0 / std::pow(double(c.rope_theta),
                                   2.0 * double(p) / double(c.rope_dim)));
            upload_vector_f32(inv, inv_freq_dev, "inv_freq");
        }

        chunk_capacity = std::max(1, std::min(chunk_capacity, 1024));
        const std::size_t T =
            std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), 8u);
        const std::size_t H = static_cast<std::size_t>(c.hidden);
        const std::size_t I = static_cast<std::size_t>(c.inter);
        const std::size_t Q = std::size_t(c.heads) * c.head_dim;
        const std::size_t KV = std::size_t(c.kv_heads) * c.head_dim;
        const std::size_t GDN_K = std::size_t(c.gdn_k_heads) * c.gdn_head_dim;
        const std::size_t GDN_V = std::size_t(c.gdn_v_heads) * c.gdn_head_dim;
        const std::size_t GDN_QKV = 2 * GDN_K + GDN_V;
        const std::size_t QKVZ = GDN_QKV + GDN_V;

        q35d_layers.resize(static_cast<std::size_t>(c.layers));
        std::uint64_t kv_bytes = 0;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            Qwen35DenseLayer& w = q35d_layers[static_cast<std::size_t>(l)];
            w.recurrent = c.recurrent[static_cast<std::size_t>(l)];
            w.attn_norm = &tensor(p + "attn_norm.weight");
            w.post_attention_norm = &tensor(p + "post_attention_norm.weight");
            copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            copy_tensor_f32_to_device(*w.post_attention_norm, w.post_norm_dev);
            if (w.recurrent) {
                w.attn_qkv = &tensor(p + "attn_qkv.weight");
                w.attn_gate = &tensor(p + "attn_gate.weight");
                w.ssm_beta = &tensor(p + "ssm_beta.weight");
                w.ssm_alpha = &tensor(p + "ssm_alpha.weight");
                w.ssm_out = &tensor(p + "ssm_out.weight");
                w.ssm_conv1d = &tensor(p + "ssm_conv1d.weight");
                copy_tensor_f32_to_device(*w.ssm_conv1d, w.ssm_conv_dev);
                copy_tensor_f32_to_device(tensor(p + "ssm_a"), w.ssm_a_dev);
                copy_tensor_f32_to_device(tensor(p + "ssm_dt.bias"), w.ssm_dt_dev);
                copy_tensor_f32_to_device(tensor(p + "ssm_norm.weight"), w.ssm_norm_dev);
                w.conv_state = DeviceBuffer::allocate(
                    std::size_t(c.gdn_conv - 1) * GDN_QKV * 4, "q35d_gdn_conv");
                w.recurrent_state = DeviceBuffer::allocate(
                    GDN_V * std::size_t(c.gdn_head_dim) * 4, "q35d_gdn_state");
                kv_bytes += w.conv_state.bytes() + w.recurrent_state.bytes();
            } else {
                w.attn_q = &tensor(p + "attn_q.weight");
                w.attn_k = &tensor(p + "attn_k.weight");
                w.attn_v = &tensor(p + "attn_v.weight");
                w.attn_output = &tensor(p + "attn_output.weight");
                copy_tensor_f32_to_device(tensor(p + "attn_q_norm.weight"), w.q_norm_dev);
                copy_tensor_f32_to_device(tensor(p + "attn_k_norm.weight"), w.k_norm_dev);
                std::size_t kb = std::size_t(max_context) * KV * 2;
                std::size_t vb = kb;
                if (generic_kv_rot4) {
                    kb = ops::ggml::kv_rot_bytes(max_context, c.kv_heads, c.head_dim,
                                                 generic_rot_k_bits);
                    vb = ops::ggml::kv_rot_bytes(max_context, c.kv_heads, c.head_dim,
                                                 generic_rot_v_bits);
                }
                w.k_cache = DeviceBuffer::allocate(kb, "q35d_k_cache");
                w.v_cache = DeviceBuffer::allocate(vb, "q35d_v_cache");
                kv_bytes += kb + vb;
                // The Vulkan forward's attention shader reads F32 KV (the
                // HIP path keeps the BF16 caches above).
                if (vulkan_backend_enabled() && !generic_kv_rot4) {
                    const std::size_t fb = std::size_t(max_context) * KV * sizeof(float);
                    w.k_cache_f32 = DeviceBuffer::allocate(fb, "q35d_k_cache_f32");
                    w.v_cache_f32 = DeviceBuffer::allocate(fb, "q35d_v_cache_f32");
                    kv_bytes += 2 * fb;
                }
            }
            w.ffn_gate = &tensor(p + "ffn_gate.weight");
            w.ffn_up = &tensor(p + "ffn_up.weight");
            w.ffn_down = &tensor(p + "ffn_down.weight");
        }

        x_buf = DeviceBuffer::allocate(T * H * 4, "x_f32");
        norm_buf = DeviceBuffer::allocate(T * H * 4, "norm_f32");
        proj_buf = DeviceBuffer::allocate(T * H * 4, "proj_f32");
        ffn_out_buf = DeviceBuffer::allocate(T * H * 4, "ffn_out_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(c.vocab) * 4,
                                            "logits_f32");
        q35d_rot = DeviceBuffer::allocate(T * H * 4, "q35d_rot");
        q35d_qg = DeviceBuffer::allocate(T * 2 * Q * 4, "q35d_qg");
        q35d_q = DeviceBuffer::allocate(T * Q * 4, "q35d_q");
        q35d_gate = DeviceBuffer::allocate(T * Q * 4, "q35d_gate");
        q35d_k_raw = DeviceBuffer::allocate(T * KV * 4, "q35d_k");
        q35d_v_raw = DeviceBuffer::allocate(T * KV * 4, "q35d_v");
        q35d_attn_out = DeviceBuffer::allocate(T * Q * 4, "q35d_attn_out");
        q35d_qkvz = DeviceBuffer::allocate(T * QKVZ * 4, "q35d_qkvz");
        q35d_ba = DeviceBuffer::allocate(T * 2 * std::size_t(c.gdn_v_heads) * 4, "q35d_ba");
        q35d_gated = DeviceBuffer::allocate(T * GDN_V * 4, "q35d_gated");
        q35d_gated_grouped = DeviceBuffer::allocate(T * GDN_V * 4, "q35d_gated_grouped");
        q35d_gate_buf = DeviceBuffer::allocate(T * I * 4, "q35d_gate");
        q35d_up_buf = DeviceBuffer::allocate(T * I * 4, "q35d_up");
        kv_bytes_total = kv_bytes;
        workspace_bytes_total =
            x_buf.bytes() + norm_buf.bytes() + proj_buf.bytes() + ffn_out_buf.bytes() +
            logits_buf.bytes() + q35d_rot.bytes() + q35d_qg.bytes() + q35d_q.bytes() +
            q35d_gate.bytes() + q35d_k_raw.bytes() + q35d_v_raw.bytes() +
            q35d_attn_out.bytes() + q35d_qkvz.bytes() + q35d_ba.bytes() +
            q35d_gated.bytes() + q35d_gated_grouped.bytes() + q35d_gate_buf.bytes() +
            q35d_up_buf.bytes() + row_src.bytes();

        for (int l = 0; l < c.layers; ++l) {
            Qwen35DenseLayer& w = q35d_layers[static_cast<std::size_t>(l)];
            if (w.recurrent) {
                w.conv_state.zero(stream);
                w.recurrent_state.zero(stream);
            } else {
                w.k_cache.zero(stream);
                w.v_cache.zero(stream);
                if (w.k_cache_f32.bytes()) w.k_cache_f32.zero(stream);
                if (w.v_cache_f32.bytes()) w.v_cache_f32.zero(stream);
            }
        }
        stream.synchronize();
        cache->pin_tensor(*q35d_tok_embd);
        cache->pin_tensor(*q35d_output);
        for (int l = 0; l < c.layers; ++l) {
            const Qwen35DenseLayer& w = q35d_layers[static_cast<std::size_t>(l)];
            if (w.recurrent) {
                cache->pin_tensor(*w.attn_qkv);
                cache->pin_tensor(*w.attn_gate);
                cache->pin_tensor(*w.ssm_beta);
                cache->pin_tensor(*w.ssm_alpha);
                cache->pin_tensor(*w.ssm_out);
            } else {
                cache->pin_tensor(*w.attn_q);
                cache->pin_tensor(*w.attn_k);
                cache->pin_tensor(*w.attn_v);
                cache->pin_tensor(*w.attn_output);
            }
            cache->pin_tensor(*w.ffn_gate);
            cache->pin_tensor(*w.ffn_up);
            cache->pin_tensor(*w.ffn_down);
        }
        // Pre-provision the A8 activation workspace for the widest projection so
        // the first default prefill does not allocate device buffers mid-forward.
        if (kernel_policy_.dense_a8_dot4 || kernel_policy_.moe_a8_dot4) {
            const int dense_k = std::max({c.hidden, c.heads * c.head_dim,
                                           c.kv_heads * c.head_dim,
                                           c.gdn_v_heads * c.gdn_head_dim});
            configure_quant_i8(static_cast<int>(T), dense_k, 0, 0);
        }
        // Dense-only runtime: finalize the weight cache so a tight context budget leaves a
        // dense streaming ring for weights that did not fit in the pinned region.
        cache->configure_experts({}, nullptr, nullptr);
}

} // namespace rocminfer
