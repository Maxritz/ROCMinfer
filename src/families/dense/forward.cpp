#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_dense() {
        rocminfer::families::dense::DenseConfig& c = dense;
        const std::string& a = arch;
        c.bitnet = (a == "bitnet");
        c.qwen2 = (a == "qwen2");
        c.muse = (a == "muse-glimmer");
        c.qwen3 = (a == "qwen3");
        c.qk_norm = c.muse || c.qwen3;
        c.phi3 = (a == "phi3");
        c.mistral3 = (a == "mistral3");
        c.layers = static_cast<int>(gguf.value(a + ".block_count").require_u64((a + ".block_count").c_str()));
        c.hidden = static_cast<int>(gguf.value(a + ".embedding_length").require_u64((a + ".embedding_length").c_str()));
        c.heads = static_cast<int>(gguf.value(a + ".attention.head_count").require_u64((a + ".attention.head_count").c_str()));
        c.kv_heads = static_cast<int>(gguf.value(a + ".attention.head_count_kv").require_u64((a + ".attention.head_count_kv").c_str()));
        c.inter = static_cast<int>(gguf.value(a + ".feed_forward_length").require_u64((a + ".feed_forward_length").c_str()));
        c.eps = static_cast<float>(gguf.value(a + ".attention.layer_norm_rms_epsilon")
                                       .require_f64((a + ".attention.layer_norm_rms_epsilon").c_str()));
        if (c.muse) {
            // Muse-Glimmer: hybrid SWA/global layers, embedding RMSNorm, QK norm, sigmoid
            // attention gate, post-attn/post-FFN RMSNorm and scaled/softcapped logits.
            if (gguf.contains(a + ".attention.sliding_window"))
                c.window = static_cast<int>(gguf.value(a + ".attention.sliding_window")
                                                 .require_u64((a + ".attention.sliding_window").c_str()));
            if (gguf.contains(a + ".attention.sliding_window_pattern")) {
                const auto& pat = gguf.value(a + ".attention.sliding_window_pattern");
                if (pat.type != artifact::GgufValueType::Array ||
                    static_cast<int>(pat.bools.size()) != c.layers)
                    throw std::runtime_error("muse-glimmer: sliding_window_pattern length mismatch");
                c.swa_pattern = pat.bools;
            } else {
                c.swa_pattern.assign(static_cast<std::size_t>(c.layers), 0);
                for (int l = 0; l < c.layers; ++l)
                    c.swa_pattern[static_cast<std::size_t>(l)] = ((l % 4) != 3) ? 1 : 0;
            }
            if (gguf.contains(a + ".logit_scale"))
                c.logit_scale = static_cast<float>(gguf.value(a + ".logit_scale")
                                                        .require_f64((a + ".logit_scale").c_str()));
            if (gguf.contains(a + ".final_logit_softcapping"))
                c.logit_softcap = static_cast<float>(
                    gguf.value(a + ".final_logit_softcapping")
                        .require_f64((a + ".final_logit_softcapping").c_str()));
        }
        c.rope_theta = gguf.contains(a + ".rope.freq_base")
                           ? static_cast<float>(gguf.value(a + ".rope.freq_base")
                                                    .require_f64((a + ".rope.freq_base").c_str()))
                           : 10000.0f;
        c.rope_dim = gguf.contains(a + ".rope.dimension_count")
                         ? static_cast<int>(gguf.value(a + ".rope.dimension_count")
                                                .require_u64((a + ".rope.dimension_count").c_str()))
                         : 0;
        dense_tok_embd = &tensor("token_embd.weight");
        if (dense_tok_embd->dims.size() != 2 || static_cast<int>(dense_tok_embd->dims[0]) != c.hidden)
            throw std::runtime_error("dense: token_embd shape mismatch");
        c.vocab = static_cast<int>(dense_tok_embd->dims[1]);
        dense_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : dense_tok_embd;
        dense_output_norm = &tensor("output_norm.weight");
        dense_layers.resize(static_cast<std::size_t>(c.layers));
        const GgufTensor& k0 = tensor(c.phi3 ? "blk.0.attn_qkv.weight" : "blk.0.attn_k.weight");
        if (k0.dims.size() != 2)
            throw std::runtime_error("dense: attn_k shape mismatch");
        std::uint64_t k_out = k0.dims[1];
        if (static_cast<int>(k0.dims[0]) != c.hidden) {
            // Accept flattened [256, N] TQ1_0/TQ2_0 exports whose total elements match [hidden, k_out].
            const std::uint64_t total_elems = k0.dims[0] * k0.dims[1];
            if (k0.dims[0] == 256 && (k0.type == 34 || k0.type == 35) &&
                (total_elems % std::uint64_t(c.hidden)) == 0) {
                k_out = total_elems / std::uint64_t(c.hidden);
            } else {
                throw std::runtime_error("dense: attn_k shape mismatch");
            }
        }
        if (c.phi3) {} else if (c.kv_heads <= 0 || static_cast<int>(k_out) % c.kv_heads != 0)
            throw std::runtime_error("dense: head_dim derivation failed");
        c.head_dim = c.phi3 ? c.hidden / c.heads : static_cast<int>(k_out) / c.kv_heads;
        if (c.rope_dim == 0) c.rope_dim = c.head_dim;
        if (c.rope_dim > c.head_dim || (c.rope_dim & 1) != 0)
            throw std::runtime_error("dense: invalid rope_dim");
        c.moe = gguf.has_tensor("blk.0.ffn_gate_exps.weight");
        if (c.moe) {
            c.experts = static_cast<int>(gguf.value(a + ".expert_count").require_u64((a + ".expert_count").c_str()));
            c.top_k = static_cast<int>(gguf.value(a + ".expert_used_count").require_u64((a + ".expert_used_count").c_str()));
        c.top_k = moe_topk_override(c.top_k);
            if (c.experts > 32 || c.top_k > 8)
                throw std::runtime_error("dense: unsupported expert geometry");
        }
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::dense::DenseLayer& w = dense_layers[static_cast<std::size_t>(l)];
            if (c.phi3) {
                w.attn_q = w.attn_k = w.attn_v = &tensor(p + "attn_qkv.weight");
            } else {
                w.attn_q = &tensor(p + "attn_q.weight");
                w.attn_k = &tensor(p + "attn_k.weight");
                w.attn_v = &tensor(p + "attn_v.weight");
            }
            w.attn_output = &tensor(p + "attn_output.weight");
            if (gguf.has_tensor(p + "attn_norm.weight")) {
                w.attn_norm = &tensor(p + "attn_norm.weight");
                copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            } else {
                fill_ones_to_device(c.hidden, w.attn_norm_dev);
            }
            if (gguf.has_tensor(p + "ffn_norm.weight")) {
                w.ffn_norm = &tensor(p + "ffn_norm.weight");
                copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
            } else {
                fill_ones_to_device(c.hidden, w.ffn_norm_dev);
            }
            if (c.qwen3) {
                w.attn_q_norm = &tensor(p + "attn_q_norm.weight");
                w.attn_k_norm = &tensor(p + "attn_k_norm.weight");
                copy_tensor_f32_to_device(*w.attn_q_norm, w.q_norm_dev);
                copy_tensor_f32_to_device(*w.attn_k_norm, w.k_norm_dev);
            }
            if (c.muse) {
                // Muse-Glimmer per-layer pieces: QK RMSNorm weights, post-attention and
                // post-FFN RMSNorm weights (eps 1e-8), and the sigmoid attention gate.
                w.swa = static_cast<std::size_t>(l) < c.swa_pattern.size() &&
                        c.swa_pattern[static_cast<std::size_t>(l)] != 0;
                w.attn_q_norm = &tensor(p + "attn_q_norm.weight");
                w.attn_k_norm = &tensor(p + "attn_k_norm.weight");
                w.attn_post_norm = &tensor(p + "post_attention_norm.weight");
                w.ffn_post_norm = &tensor(p + "post_ffw_norm.weight");
                w.attn_gate = &tensor(p + "attn_gate.weight");
                copy_tensor_f32_to_device(*w.attn_q_norm, w.q_norm_dev);
                copy_tensor_f32_to_device(*w.attn_k_norm, w.k_norm_dev);
                copy_tensor_f32_to_device(*w.attn_post_norm, w.attn_post_norm_dev);
                copy_tensor_f32_to_device(*w.ffn_post_norm, w.ffn_post_norm_dev);
            }
            if (gguf.has_tensor(p + "attn_q.bias")) w.attn_q_bias = &tensor(p + "attn_q.bias");
            if (gguf.has_tensor(p + "attn_k.bias")) w.attn_k_bias = &tensor(p + "attn_k.bias");
            if (gguf.has_tensor(p + "attn_v.bias")) w.attn_v_bias = &tensor(p + "attn_v.bias");
            if (gguf.has_tensor(p + "attn_sub_norm.weight"))
                w.attn_sub_norm = &tensor(p + "attn_sub_norm.weight");
            if (gguf.has_tensor(p + "ffn_sub_norm.weight"))
                w.ffn_sub_norm = &tensor(p + "ffn_sub_norm.weight");
            if (c.moe) {
                w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
                w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
                w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
                w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
            } else {
                if (c.phi3) {
                    w.ffn_gate = w.ffn_up = &tensor(p + "ffn_up.weight");
                } else {
                    w.ffn_gate = &tensor(p + "ffn_gate.weight");
                    w.ffn_up = &tensor(p + "ffn_up.weight");
                }
                w.ffn_down = &tensor(p + "ffn_down.weight");
            }
            if (w.attn_q_bias) { c.has_q_bias = true; copy_tensor_f32_to_device(*w.attn_q_bias, w.q_bias_dev); }
            if (w.attn_k_bias) { c.has_k_bias = true; copy_tensor_f32_to_device(*w.attn_k_bias, w.k_bias_dev); }
            if (w.attn_v_bias) { c.has_v_bias = true; copy_tensor_f32_to_device(*w.attn_v_bias, w.v_bias_dev); }
            if (w.attn_sub_norm) { c.has_attn_sub_norm = true; copy_tensor_f32_to_device(*w.attn_sub_norm, w.attn_sub_norm_dev); }
            if (w.ffn_sub_norm) { c.has_ffn_sub_norm = true; copy_tensor_f32_to_device(*w.ffn_sub_norm, w.ffn_sub_norm_dev); }
        }
        copy_tensor_f32_to_device(*dense_output_norm, dense_output_norm_dev);

        // RoPE inverse frequencies with optional Llama-3.2 rope_freqs scaling and linear scaling.
        const int half = c.rope_dim / 2;
        std::vector<float> inv(static_cast<std::size_t>(half));
        for (int p = 0; p < half; ++p) {
            const double exponent = 2.0 * double(p) / double(c.rope_dim);
            inv[static_cast<std::size_t>(p)] =
                static_cast<float>(1.0 / std::pow(double(c.rope_theta), exponent));
        }
        if (gguf.contains(a + ".rope.scaling.type")) {
            const auto& rt = gguf.value(a + ".rope.scaling.type").require_string((a + ".rope.scaling.type").c_str());
            const float factor = gguf.contains(a + ".rope.scaling.factor")
                ? static_cast<float>(gguf.value(a + ".rope.scaling.factor").require_f64((a + ".rope.scaling.factor").c_str()))
                : 1.0f;
            if (rt == "linear") {
                if (factor > 0.0f && factor != 1.0f)
                    for (float& f : inv) f /= factor;
            } else if (rt == "yarn") {
                const int orig_ctx = gguf.contains(a + ".rope.scaling.original_context_length")
                    ? static_cast<int>(gguf.value(a + ".rope.scaling.original_context_length")
                                           .require_u64((a + ".rope.scaling.original_context_length").c_str()))
                    : 4096;
                const float beta_fast = gguf.contains(a + ".rope.scaling.yarn_beta_fast")
                    ? static_cast<float>(gguf.value(a + ".rope.scaling.yarn_beta_fast").require_f64("yarn_beta_fast"))
                    : (gguf.contains(a + ".rope.scaling.beta_fast")
                           ? static_cast<float>(gguf.value(a + ".rope.scaling.beta_fast").require_f64("beta_fast"))
                           : 32.0f);
                const float beta_slow = gguf.contains(a + ".rope.scaling.yarn_beta_slow")
                    ? static_cast<float>(gguf.value(a + ".rope.scaling.yarn_beta_slow").require_f64("yarn_beta_slow"))
                    : (gguf.contains(a + ".rope.scaling.beta_slow")
                           ? static_cast<float>(gguf.value(a + ".rope.scaling.beta_slow").require_f64("beta_slow"))
                           : 1.0f);
                const float yarn_log_mul = gguf.contains(a + ".rope.scaling.yarn_log_multiplier")
                    ? static_cast<float>(gguf.value(a + ".rope.scaling.yarn_log_multiplier").require_f64("yarn_log_multiplier"))
                    : 0.0f;
                if (factor > 1.0f && orig_ctx > 0) {
                    const double freq_scale = 1.0 / double(factor);
                    auto corr_dim = [&](double n_rot) {
                        return double(c.rope_dim) *
                               std::log(double(orig_ctx) / (n_rot * 2.0 * 3.14159265358979323846)) /
                               (2.0 * std::log(double(c.rope_theta)));
                    };
                    const double corr0 = std::max(0.0, std::floor(corr_dim(double(beta_fast))));
                    const double corr1 = std::min(double(c.rope_dim - 1), std::ceil(corr_dim(double(beta_slow))));
                    for (int p = 0; p < half; ++p) {
                        const double inv_base = 1.0 / std::pow(double(c.rope_theta), 2.0 * p / double(c.rope_dim));
                        const double y = (double(p) - corr0) / std::max(0.001, corr1 - corr0);
                        const double ramp = 1.0 - std::min(1.0, std::max(0.0, y));
                        inv[static_cast<std::size_t>(p)] =
                            static_cast<float>(inv_base * (freq_scale * (1.0 - ramp) + ramp));
                    }
                    if (yarn_log_mul > 0.0f) {
                        const double mscale = 1.0 + 0.1 * double(yarn_log_mul) * std::log(double(factor));
                        c.rope_attn_scale *= static_cast<float>(mscale * mscale);
                    }
                }
            } else if (rt != "none") {
                throw std::runtime_error("dense: unsupported rope scaling type '" + rt + "'");
            }
        }
        if (c.phi3) {
            const bool use_long = max_context > (gguf.contains(a + ".rope.scaling.original_context_length") ? int(gguf.value(a + ".rope.scaling.original_context_length").require_u64("orig_ctx")) : 4096);
            const char* fname = use_long ? "rope_factors_long.weight" : "rope_factors_short.weight";
            if (gguf.has_tensor(fname)) {
                const GgufTensor& rf = tensor(fname);
                const std::uint8_t* src = files.at(rf.part, rf.file_offset, rf.nbytes);
                for (int p = 0; p < half && p < int(rf.dims[0]); ++p) {
                    float v = 1.0f;
                    if (rf.type == 0) {
                        std::memcpy(&v, src + 4 * p, 4);
                    } else if (rf.type == 1) {
                        std::uint16_t h; std::memcpy(&h, src + 2 * p, 2); v = host_half_to_float(h);
                    } else if (rf.type == 30) {
                        std::uint16_t h; std::memcpy(&h, src + 2 * p, 2); v = host_bf16_to_float(h);
                    } else {
                        throw std::runtime_error("dense: unsupported phi3 rope_factors type");
                    }
                    inv[std::size_t(p)] /= v;
                }
            }
            if (gguf.contains(a + ".rope.scaling.attn_factor")) {
                const float af = float(gguf.value(a + ".rope.scaling.attn_factor").require_f64("attn_factor"));
                c.rope_attn_scale = af * af;
            }
        }
        if (gguf.has_tensor("rope_freqs.weight")) {
            const GgufTensor& rf = tensor("rope_freqs.weight");
            const std::uint8_t* src = files.at(rf.part, rf.file_offset, rf.nbytes);
            std::vector<float> factors(static_cast<std::size_t>(rf.dims[0]));
            for (std::size_t i = 0; i < factors.size(); ++i) {
                if (rf.type == 0) {
                    float v; std::memcpy(&v, src + 4 * i, 4); factors[i] = v;
                } else if (rf.type == 1) {
                    std::uint16_t v; std::memcpy(&v, src + 2 * i, 2); factors[i] = host_half_to_float(v);
                } else if (rf.type == 30) {
                    std::uint16_t v; std::memcpy(&v, src + 2 * i, 2); factors[i] = host_bf16_to_float(v);
                } else {
                    throw std::runtime_error("dense: unsupported rope_freqs type");
                }
            }
            for (int p = 0; p < half && p < static_cast<int>(factors.size()); ++p)
                inv[static_cast<std::size_t>(p)] /= factors[static_cast<std::size_t>(p)];
        }
        inv_freq_dev = DeviceBuffer::allocate(static_cast<std::size_t>(half) * 4, "inv_freq");
        if (cpu_backend_enabled()) {
            std::memcpy(inv_freq_dev.data(), inv.data(), inv.size() * 4);
        } else {
            PinnedBuffer pin = PinnedBuffer::allocate(inv.size() * 4, 0);
            std::memcpy(pin.data(), inv.data(), inv.size() * 4);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(inv_freq_dev.data(), pin.data(), inv.size() * 4,
                                            hipMemcpyHostToDevice, stream.handle()));
            stream.synchronize();
        }

        const std::size_t T = std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), 8u);
        const std::size_t H = static_cast<std::size_t>(c.hidden);
        const std::size_t Q = std::size_t(c.heads) * c.head_dim;
        const std::size_t KV = std::size_t(c.kv_heads) * c.head_dim;
        const std::size_t FF = static_cast<std::size_t>(c.inter);
        const std::size_t norm_w = std::max<std::size_t>(H, FF);
        x_buf = DeviceBuffer::allocate(T * H * 4, "x_f32");
        norm_buf = DeviceBuffer::allocate(T * norm_w * 4, "norm_f32");
        proj_buf = DeviceBuffer::allocate(T * H * 4, "proj_f32");
        ffn_out_buf = DeviceBuffer::allocate(T * H * 4, "ffn_out_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(c.vocab) * 4, "logits_f32");
        dense_q_buf = DeviceBuffer::allocate(T * Q * 4, "dense_q");
        dense_k_buf = DeviceBuffer::allocate(T * KV * 4, "dense_k");
        dense_v_buf = DeviceBuffer::allocate(T * KV * 4, "dense_v");
        dense_attn_out_buf = DeviceBuffer::allocate(T * Q * 4, "dense_attn_out");
        dense_gate_buf = DeviceBuffer::allocate(T * FF * 4, "dense_gate");
        dense_up_buf = DeviceBuffer::allocate(T * FF * 4, "dense_up");
        dense_down_buf = DeviceBuffer::allocate(T * H * 4, "dense_down");
        if (c.moe) {
            const std::size_t routes = T * std::size_t(c.top_k);
            dense_route_logits_buf = DeviceBuffer::allocate(T * std::size_t(c.experts) * 4, "dense_route_logits");
            dense_route_ids_dev = DeviceBuffer::allocate(routes * 4, "dense_route_ids");
            dense_route_weights_dev = DeviceBuffer::allocate(routes * 4, "dense_route_weights");
            dense_route_ids_pin = PinnedBuffer::allocate(routes * 4, 0);
            dense_route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
            dense_gather_ids_dev = DeviceBuffer::allocate(routes * 4, "dense_gather_ids");
            dense_gather_w_dev = DeviceBuffer::allocate(routes * 4, "dense_gather_w");
        }
        std::uint64_t kv_bytes = 0;
        const bool cpu_kv = cpu_backend_enabled();
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::dense::DenseLayer& w = dense_layers[static_cast<std::size_t>(l)];
            // CPU backend stores KV cache in F32 (4 bytes/elem) for accuracy and
            // simplicity; GPU path uses bf16 (2 bytes/elem) or rot4 quantization.
            std::size_t kb = cpu_kv ? std::size_t(max_context) * KV * 4
                                    : std::size_t(max_context) * KV * 2;
            std::size_t vb = kb;
            if (!cpu_kv && generic_kv_rot4) {
                kb = ops::ggml::kv_rot_bytes(max_context, c.kv_heads, c.head_dim, generic_rot_k_bits);
                vb = ops::ggml::kv_rot_bytes(max_context, c.kv_heads, c.head_dim, generic_rot_v_bits);
            }
            w.k_cache = DeviceBuffer::allocate(kb, cpu_kv ? "dense_cpu_k_cache" : "dense_k_cache");
            w.v_cache = DeviceBuffer::allocate(vb, cpu_kv ? "dense_cpu_v_cache" : "dense_v_cache");
            w.k_cache.zero(stream);
            w.v_cache.zero(stream);
            kv_bytes += kb + vb;
        }
        kv_bytes_total = kv_bytes;
        workspace_bytes_total = x_buf.bytes() + norm_buf.bytes() + proj_buf.bytes() +
            ffn_out_buf.bytes() + logits_buf.bytes() + dense_q_buf.bytes() + dense_k_buf.bytes() +
            dense_v_buf.bytes() + dense_attn_out_buf.bytes() + dense_gate_buf.bytes() +
            dense_up_buf.bytes() + dense_down_buf.bytes() + row_src.bytes() +
            (c.moe ? dense_route_logits_buf.bytes() + dense_route_ids_dev.bytes() +
                     dense_route_weights_dev.bytes() + dense_gather_ids_dev.bytes() +
                     dense_gather_w_dev.bytes() : 0);
        // Pin dense weights: head first (tied head shares token_embd), then every layer matrix.
        // The token embedding table is read by row and can stay in the mmap (host) when it is
        // large relative to the VRAM cache (e.g. Muse-Glimmer: 2.5 GiB table + 9.4 GiB of
        // layers vs a 10.5 GiB budget). Small tables are pinned up front as before; large ones
        // are deferred until after the layers and pinned only if room remains.
        if (c.muse) fill_ones_to_device(c.hidden, dense_embed_ones_dev);
        const bool defer_tok_embd =
            dense_output != dense_tok_embd &&
            dense_tok_embd->nbytes > (cache->budget_bytes() / 8);
        cache->pin_tensor(*dense_output);
        if (dense_output != dense_tok_embd && !defer_tok_embd)
            cache->pin_tensor(*dense_tok_embd);
        if (dense_output == dense_tok_embd && c.moe)
            cache->pin_tensor(*dense_tok_embd);
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::dense::DenseLayer& w = dense_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.attn_q);
            cache->pin_tensor(*w.attn_k);
            cache->pin_tensor(*w.attn_v);
            cache->pin_tensor(*w.attn_output);
            if (c.muse) cache->pin_tensor(*w.attn_gate);
            if (c.moe) {
                cache->pin_tensor(*w.ffn_gate_inp);
                cache->pin_tensor(*w.ffn_gate_exps);
                cache->pin_tensor(*w.ffn_up_exps);
                cache->pin_tensor(*w.ffn_down_exps);
            } else {
                cache->pin_tensor(*w.ffn_gate);
                cache->pin_tensor(*w.ffn_up);
                cache->pin_tensor(*w.ffn_down);
            }
        }
        if (dense_output != dense_tok_embd && defer_tok_embd &&
            cache->can_pin(dense_tok_embd->nbytes))
            cache->pin_tensor(*dense_tok_embd);
        // Pre-allocate the shared A8 activation workspace at the largest dimensions this
        // dense model will use, so the first prefill layer does not pay a 20ms
        // reallocation gap mid-trace.
        ensure_a8_workspace(static_cast<int>(std::max<std::size_t>(T, 256)),
                            std::max(c.hidden, c.inter));
        if (!decode_pos_dev.data()) {
            decode_pos_dev = DeviceBuffer::allocate(4, "decode_pos");
            decode_pos_host = PinnedBuffer::allocate(4, 0);
        }
        if (!decode_token_dev.data()) {
            decode_token_dev = DeviceBuffer::allocate(4, "decode_token");
            decode_token_host = PinnedBuffer::allocate(4, 0);
        }
        decode_chain_ids_dev = DeviceBuffer::allocate(static_cast<std::size_t>(65) * 4, "decode_chain_ids");
        decode_chain_pos_dev = DeviceBuffer::allocate(static_cast<std::size_t>(64) * 4, "decode_chain_pos");
        decode_chain_host = PinnedBuffer::allocate(static_cast<std::size_t>(256) * 4, 0);
        row_ids_dev = DeviceBuffer::allocate(static_cast<std::size_t>(T) * sizeof(int) + 4, "row_ids");
        // Do not duplicate pinned Q8 weights in VRAM unless the slower
        // prepacked route is explicitly enabled. The ordinary path uses the
        // stored GGUF weights directly and needs no extra copy.
        if (q8_prepack_enabled()) {
            auto prepack_tensor = [&](const GgufTensor* t) {
                if (!t || t->dims.size() != 2) return;
                if (gemm_type_id(t->type) != 8u) return;
                const void* base = cache->pinned_tensor_ptr(*t);
                if (!base) return;
                ensure_prepacked_q8(*t, base, static_cast<int>(t->dims[1]),
                                   static_cast<int>(t->dims[0]));
            };
            prepack_tensor(dense_output);
            prepack_tensor(dense_tok_embd);
            for (int l = 0; l < c.layers; ++l) {
                const rocminfer::families::dense::DenseLayer& w =
                    dense_layers[static_cast<std::size_t>(l)];
                prepack_tensor(w.attn_q);
                prepack_tensor(w.attn_k);
                prepack_tensor(w.attn_v);
                prepack_tensor(w.attn_output);
                if (c.moe) {
                    prepack_tensor(w.ffn_gate_exps);
                    prepack_tensor(w.ffn_up_exps);
                    prepack_tensor(w.ffn_down_exps);
                } else {
                    prepack_tensor(w.ffn_gate);
                    prepack_tensor(w.ffn_up);
                    prepack_tensor(w.ffn_down);
                }
            }
        }
        stream.synchronize();
        // Dense-only runtimes do not call configure_experts normally; finalize the cache so a
        // tight budget with partially pinned dense weights allocates its fallback tile ring.
        cache->configure_experts({}, nullptr, nullptr);
        if (q4_df2_planned) load_qwen4exp_dflash2();
}

} // namespace rocminfer
