#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_k2() {
        rocminfer::families::k2::K2Config& c = k2;
        auto key_u64 = [&](const char* suffix) -> std::uint64_t {
            const std::string k = std::string("k2-horizon.") + suffix;
            return gguf.value(k).require_u64(k.c_str());
        };
        auto key_f64 = [&](const char* suffix) -> double {
            const std::string k = std::string("k2-horizon.") + suffix;
            return gguf.value(k).require_f64(k.c_str());
        };
        c.layers = static_cast<int>(key_u64("block_count"));
        c.hidden = static_cast<int>(key_u64("embedding_length"));
        c.inter = static_cast<int>(key_u64("feed_forward_length"));
        c.heads = static_cast<int>(key_u64("attention.head_count"));
        c.kv_heads = static_cast<int>(key_u64("attention.head_count_kv"));
        c.head_dim = static_cast<int>(key_u64("attention.key_length"));
        c.rope_dim = gguf.contains("k2-horizon.rope.dimension_count")
                         ? static_cast<int>(key_u64("rope.dimension_count"))
                         : c.head_dim;
        c.rope_theta = static_cast<float>(key_f64("rope.freq_base"));
        c.eps = static_cast<float>(key_f64("attention.layer_norm_rms_epsilon"));
        c.experts = static_cast<int>(key_u64("expert_count"));
        c.top_k = static_cast<int>(key_u64("expert_used_count"));
        c.top_k = moe_topk_override(c.top_k);
        c.expert_ff = static_cast<int>(key_u64("expert_feed_forward_length"));
        c.shared_ff = static_cast<int>(key_u64("expert_shared_feed_forward_length"));
        c.dense_lead = gguf.contains("k2-horizon.leading_dense_block_count")
                           ? static_cast<int>(key_u64("leading_dense_block_count"))
                           : 0;
        c.val_experts = gguf.contains("k2-horizon.attention.value_expert_count")
                            ? static_cast<int>(key_u64("attention.value_expert_count"))
                            : 0;
        c.val_top_k = gguf.contains("k2-horizon.attention.value_expert_used_count")
                          ? static_cast<int>(key_u64("attention.value_expert_used_count"))
                          : 0;
        c.norm_groups = gguf.contains("k2-horizon.attention.group_norm_groups")
                            ? static_cast<int>(key_u64("attention.group_norm_groups"))
                            : 1;
        c.routed_scale = static_cast<float>(key_f64("expert_weights_scale"));
        c.routed_norm = gguf.contains("k2-horizon.expert_weights_norm")
                            ? gguf.value("k2-horizon.expert_weights_norm")
                                  .require_bool("k2-horizon.expert_weights_norm")
                            : true;
        (void)key_u64;
        if (c.layers <= 0 || c.hidden <= 0 || c.inter <= 0 || c.heads <= 0 || c.kv_heads <= 0 ||
            c.heads % c.kv_heads != 0 || c.head_dim <= 0 || c.head_dim > 512 ||
            c.rope_dim <= 0 || c.rope_dim > c.head_dim || (c.rope_dim & 1) != 0 ||
            c.experts <= 0 || c.experts > 512 || c.top_k <= 0 || c.top_k > 16 ||
            c.top_k > c.experts || c.expert_ff <= 0 || c.shared_ff < 0 ||
            c.dense_lead < 0 || c.dense_lead > c.layers || c.norm_groups <= 0 ||
            c.hidden % c.norm_groups != 0 || (c.hidden / c.norm_groups) % 32 != 0 ||
            (c.val_experts > 0 && (c.val_top_k <= 0 || c.val_top_k > c.val_experts ||
                                   c.val_experts > 512)))
            throw std::runtime_error("k2-horizon: unsupported geometry");
        if (c.rope_dim != c.head_dim)
            throw std::runtime_error("k2-horizon: partial rotary not supported");

        k2_tok_embd = &tensor("token_embd.weight");
        k2_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : k2_tok_embd;
        k2_output_norm = &tensor("output_norm.weight");
        if (k2_tok_embd->dims.size() != 2 ||
            k2_tok_embd->dims[0] != std::uint64_t(c.hidden))
            throw std::runtime_error("k2-horizon: token_embd shape mismatch");
        c.vocab = static_cast<int>(k2_tok_embd->dims[1]);
        copy_tensor_f32_to_device(*k2_output_norm, k2_output_norm_dev);

        // Full-dimension NEOX RoPE frequencies (split-half pairing, matching
        // llama.cpp's LLAMA_ROPE_TYPE_NEOX for K2_HORIZON; see k2_forward_chunk).
        {
            const int half = c.rope_dim / 2;
            std::vector<float> inv(static_cast<std::size_t>(half));
            for (int p = 0; p < half; ++p)
                inv[static_cast<std::size_t>(p)] = static_cast<float>(
                    1.0 / std::pow(double(c.rope_theta),
                                   2.0 * double(p) / double(c.rope_dim)));
            inv_freq_dev = DeviceBuffer::allocate(inv.size() * 4, "inv_freq");
            PinnedBuffer pin = PinnedBuffer::allocate(inv.size() * 4, 0);
            std::memcpy(pin.data(), inv.data(), inv.size() * 4);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(inv_freq_dev.data(), pin.data(), inv.size() * 4,
                                            hipMemcpyHostToDevice, stream.handle()));
            stream.synchronize();
        }

        chunk_capacity = std::max(1, std::min(chunk_capacity, 1024));
        const std::size_t T = std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), 8u);
        const std::size_t H = static_cast<std::size_t>(c.hidden);
        const std::size_t Q = std::size_t(c.heads) * c.head_dim;
        const std::size_t KV = std::size_t(c.kv_heads) * c.head_dim;

        k2_layers.resize(static_cast<std::size_t>(c.layers));
        std::uint64_t kv_bytes = 0;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::k2::K2Layer& w = k2_layers[static_cast<std::size_t>(l)];
            w.moe = l >= c.dense_lead && c.experts > 0;
            w.mova = w.moe && c.val_experts > 0;
            w.attn_norm = &tensor(p + "attn_norm.weight");
            copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            w.ffn_norm = &tensor(p + "ffn_norm.weight");
            copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
            w.attn_q = &tensor(p + "attn_q.weight");
            w.attn_k = &tensor(p + "attn_k.weight");
            w.attn_output = &tensor(p + "attn_output.weight");
            if (gguf.has_tensor(p + "attn_gate.weight"))
                w.attn_gate = &tensor(p + "attn_gate.weight");
            if (!w.mova) {
                w.attn_v = &tensor(p + "attn_v.weight");
            } else {
                w.attn_v_gate = &tensor(p + "attn_v_gate.weight");
                w.attn_v_exps = &tensor(p + "attn_v_exps.weight");
                if (gguf.has_tensor(p + "attn_v_gate.bias")) {
                    copy_tensor_f32_to_device(tensor(p + "attn_v_gate.bias"), w.v_gate_bias_dev);
                } else {
                    std::vector<float> z(static_cast<std::size_t>(c.val_experts), 0.0f);
                    w.v_gate_bias_dev = DeviceBuffer::allocate(z.size() * 4, "k2_v_gate_bias");
                    PinnedBuffer pin = PinnedBuffer::allocate(z.size() * 4, 0);
                    std::memcpy(pin.data(), z.data(), z.size() * 4);
                    ROCMINFER_HIP_CHECK(hipMemcpyAsync(w.v_gate_bias_dev.data(), pin.data(),
                                                    z.size() * 4, hipMemcpyHostToDevice,
                                                    stream.handle()));
                    stream.synchronize();
                }
                if (w.attn_v_exps->nbytes % std::uint64_t(c.val_experts) != 0)
                    throw std::runtime_error("k2-horizon: value expert bytes mismatch");
                w.v_exp_slice = w.attn_v_exps->nbytes / std::uint64_t(c.val_experts);
            }
            if (!w.moe) {
                w.ffn_gate = &tensor(p + "ffn_gate.weight");
                w.ffn_up = &tensor(p + "ffn_up.weight");
                w.ffn_down = &tensor(p + "ffn_down.weight");
            } else {
                w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
                w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
                w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
                w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
                w.ffn_gate_shexp = &tensor(p + "ffn_gate_shexp.weight");
                w.ffn_up_shexp = &tensor(p + "ffn_up_shexp.weight");
                w.ffn_down_shexp = &tensor(p + "ffn_down_shexp.weight");
                if (gguf.has_tensor(p + "exp_probs_b.bias")) {
                    copy_tensor_f32_to_device(tensor(p + "exp_probs_b.bias"), w.router_bias_dev);
                } else {
                    std::vector<float> z(static_cast<std::size_t>(c.experts), 0.0f);
                    w.router_bias_dev = DeviceBuffer::allocate(z.size() * 4, "k2_router_bias");
                    PinnedBuffer pin = PinnedBuffer::allocate(z.size() * 4, 0);
                    std::memcpy(pin.data(), z.data(), z.size() * 4);
                    ROCMINFER_HIP_CHECK(hipMemcpyAsync(w.router_bias_dev.data(), pin.data(),
                                                    z.size() * 4, hipMemcpyHostToDevice,
                                                    stream.handle()));
                    stream.synchronize();
                }
                w.gate_exp_row_bytes = meta_of(*w.ffn_gate_exps).row_bytes;
                w.up_exp_row_bytes = meta_of(*w.ffn_up_exps).row_bytes;
                w.down_exp_row_bytes = meta_of(*w.ffn_down_exps).row_bytes;
            }
            if (!kv_host_env) {
                std::size_t kb = std::size_t(max_context) * KV * 2;
                std::size_t vb = kb;
                if (generic_kv_rot4) {
                    kb = ops::ggml::kv_rot_bytes(max_context, c.kv_heads, c.head_dim,
                                                 generic_rot_k_bits);
                    vb = ops::ggml::kv_rot_bytes(max_context, c.kv_heads, c.head_dim,
                                                 generic_rot_v_bits);
                }
                w.k_cache = DeviceBuffer::allocate(kb, "k2_k_cache");
                w.v_cache = DeviceBuffer::allocate(vb, "k2_v_cache");
                kv_bytes += kb + vb;
            }
        }
        if (kv_host_env) {
            k2_host_kv.init(device, stream, c.layers, c.kv_heads, c.head_dim, max_context,
                            generic_rot_k_bits, generic_rot_v_bits, k2_host_stage_rows,
                            static_cast<int>(T), c.heads);
            kv_bytes += k2_host_kv.stage_bytes;
        }

        x_buf = DeviceBuffer::allocate(T * H * 4, "x_f32");
        norm_buf = DeviceBuffer::allocate(T * H * 4, "norm_f32");
        proj_buf = DeviceBuffer::allocate(T * H * 4, "proj_f32");
        ffn_out_buf = DeviceBuffer::allocate(T * H * 4, "ffn_out_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(c.vocab) * 4,
                                            "logits_f32");
        k2_q = DeviceBuffer::allocate(T * Q * 4, "k2_q");
        k2_k = DeviceBuffer::allocate(T * KV * 4, "k2_k");
        k2_v = DeviceBuffer::allocate(T * KV * 4, "k2_v");
        const int val_top = std::max(c.val_top_k, 1);
        k2_v_partial = DeviceBuffer::allocate(T * std::size_t(val_top) * KV * 4,
                                              "k2_v_partial");
        k2_attn_out = DeviceBuffer::allocate(T * Q * 4, "k2_attn_out");
        k2_attn_gate = DeviceBuffer::allocate(T * Q * 4, "k2_attn_gate");
        k2_v_router_logits = DeviceBuffer::allocate(
            T * std::size_t(std::max(c.val_experts, 1)) * 4, "k2_v_router_logits");
        const std::size_t max_routes = T * static_cast<std::size_t>(std::max(c.top_k, val_top));
        k2_v_route_ids_dev = DeviceBuffer::allocate(T * std::size_t(val_top) * 4, "k2_v_route_ids");
        k2_v_route_weights_dev =
            DeviceBuffer::allocate(T * std::size_t(val_top) * 4, "k2_v_route_weights");
        k2_v_route_ids_pin = PinnedBuffer::allocate(T * std::size_t(val_top) * 4, 0);
        k2_v_route_weights_pin = PinnedBuffer::allocate(T * std::size_t(val_top) * 4, 0);
        k2_v_group_ids_dev = DeviceBuffer::allocate(T * std::size_t(val_top) * 4,
                                                    "k2_v_group_ids");
        k2_v_group_w_dev = DeviceBuffer::allocate(T * std::size_t(val_top) * 4,
                                                  "k2_v_group_w");
        k2_route_logits = DeviceBuffer::allocate(T * std::size_t(c.experts) * 4,
                                                 "k2_route_logits");
        const std::size_t routes = T * std::size_t(c.top_k);
        k2_route_ids_dev = DeviceBuffer::allocate(routes * 4, "k2_route_ids");
        k2_route_weights_dev = DeviceBuffer::allocate(routes * 4, "k2_route_weights");
        k2_route_ids_pin = PinnedBuffer::allocate(routes * 4, 0);
        k2_route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
        k2_grouped_ids_dev = DeviceBuffer::allocate(routes * 4, "k2_grouped_ids");
        k2_grouped_weights_dev = DeviceBuffer::allocate(routes * 4, "k2_grouped_weights");
        const std::size_t EF = static_cast<std::size_t>(c.expert_ff);
        const std::size_t SF = static_cast<std::size_t>(std::max(c.shared_ff, 0));
        const std::size_t FFBUF = std::max(EF, SF);
        k2_gate_buf = DeviceBuffer::allocate(max_routes * FFBUF * 4, "k2_gate");
        k2_up_buf = DeviceBuffer::allocate(max_routes * FFBUF * 4, "k2_up");
        k2_down_buf = DeviceBuffer::allocate(max_routes * H * 4, "k2_down");
        k2_shexp_out = DeviceBuffer::allocate(T * H * 4, "k2_shexp_out");
        configure_grouped_moe(routes);
        configure_quant_i8(static_cast<int>(T), c.hidden, static_cast<int>(routes),
                           c.expert_ff);

        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::k2::K2Layer& w = k2_layers[static_cast<std::size_t>(l)];
            if (!kv_host_env) {
                w.k_cache.zero(stream);
                w.v_cache.zero(stream);
            }
        }
        stream.synchronize();

        kv_bytes_total = kv_bytes;
        workspace_bytes_total =
            x_buf.bytes() + norm_buf.bytes() + proj_buf.bytes() + ffn_out_buf.bytes() +
            logits_buf.bytes() + k2_q.bytes() + k2_k.bytes() + k2_v.bytes() +
            k2_v_partial.bytes() + k2_attn_out.bytes() + k2_attn_gate.bytes() +
            k2_v_router_logits.bytes() + k2_v_route_ids_dev.bytes() +
            k2_v_route_weights_dev.bytes() + k2_v_group_ids_dev.bytes() +
            k2_v_group_w_dev.bytes() + k2_route_logits.bytes() + k2_route_ids_dev.bytes() +
            k2_route_weights_dev.bytes() + k2_grouped_ids_dev.bytes() +
            k2_grouped_weights_dev.bytes() + k2_gate_buf.bytes() + k2_up_buf.bytes() +
            k2_down_buf.bytes() + k2_shexp_out.bytes() + row_src.bytes() +
            (kv_host_env ? k2_host_kv.state_bytes() : 0);

        // Pin the dense matrices and MoVA value banks; configure MoE experts in the bounded
        // whole-expert cache (VRAM + host tiers).
        cache->pin_tensor(*k2_output);
        cache->pin_tensor(*k2_tok_embd);
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::k2::K2Layer& w = k2_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.attn_q);
            cache->pin_tensor(*w.attn_k);
            if (w.attn_v) cache->pin_tensor(*w.attn_v);
            cache->pin_tensor(*w.attn_output);
            if (w.attn_gate) cache->pin_tensor(*w.attn_gate);
            if (w.attn_v_exps) cache->pin_tensor(*w.attn_v_exps);
            if (w.attn_v_gate) cache->pin_tensor(*w.attn_v_gate);
            if (!w.moe) {
                cache->pin_tensor(*w.ffn_gate);
                cache->pin_tensor(*w.ffn_up);
                cache->pin_tensor(*w.ffn_down);
            } else {
                cache->pin_tensor(*w.ffn_gate_inp);
                cache->pin_tensor(*w.ffn_gate_shexp);
                cache->pin_tensor(*w.ffn_up_shexp);
                cache->pin_tensor(*w.ffn_down_shexp);
            }
        }
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const auto& w = k2_layers[static_cast<std::size_t>(l)];
            specs[static_cast<std::size_t>(l)] =
                w.moe ? WeightCache::ExpertLayerSpec{c.experts, w.ffn_gate_exps,
                                                      w.ffn_up_exps, w.ffn_down_exps}
                      : WeightCache::ExpertLayerSpec{};
        }
        loaded_profile_ = load_route_profile(specs);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
}

} // namespace rocminfer
