#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_qwen3moe() {
        q3.layers = static_cast<int>(gguf.value("qwen3moe.block_count").require_u64("qwen3moe.block_count"));
        q3.hidden = static_cast<int>(gguf.value("qwen3moe.embedding_length").require_u64("qwen3moe.embedding_length"));
        q3.heads = static_cast<int>(gguf.value("qwen3moe.attention.head_count").require_u64("qwen3moe.attention.head_count"));
        q3.kv_heads = static_cast<int>(gguf.value("qwen3moe.attention.head_count_kv").require_u64("qwen3moe.attention.head_count_kv"));
        q3.head_dim = gguf.contains("qwen3moe.attention.key_length")
                          ? static_cast<int>(gguf.value("qwen3moe.attention.key_length").require_u64("qwen3moe.attention.key_length"))
                          : q3.hidden / q3.heads;
        q3.rope_dim = gguf.contains("qwen3moe.rope.dimension_count")
                          ? static_cast<int>(gguf.value("qwen3moe.rope.dimension_count").require_u64("qwen3moe.rope.dimension_count"))
                          : q3.head_dim;
        q3.experts = static_cast<int>(gguf.value("qwen3moe.expert_count").require_u64("qwen3moe.expert_count"));
        q3.top_k = static_cast<int>(gguf.value("qwen3moe.expert_used_count").require_u64("qwen3moe.expert_used_count"));
        q3.top_k = moe_topk_override(q3.top_k);
        q3.expert_ff = static_cast<int>(gguf.value("qwen3moe.expert_feed_forward_length").require_u64("qwen3moe.expert_feed_forward_length"));
        q3.eps = static_cast<float>(gguf.value("qwen3moe.attention.layer_norm_rms_epsilon").require_f64("qwen3moe.attention.layer_norm_rms_epsilon"));
        q3.rope_theta = static_cast<float>(gguf.value("qwen3moe.rope.freq_base").require_f64("qwen3moe.rope.freq_base"));
        q3_tok_embd = &tensor("token_embd.weight");
        q3_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : q3_tok_embd;
        q3_output_norm = &tensor("output_norm.weight");
        if (q3_tok_embd->dims.size() != 2 || q3_tok_embd->dims[0] != std::uint64_t(q3.hidden))
            throw std::runtime_error("qwen3moe: token_embd shape mismatch");
        q3.vocab = static_cast<int>(q3_tok_embd->dims[1]);
        if (q3.experts > kMaxExpertsForRoute)
            throw std::runtime_error("qwen3moe: too many experts for route kernel");
        if (q3.rope_dim <= 0 || q3.rope_dim > q3.head_dim || (q3.rope_dim & 1) != 0)
            throw std::runtime_error("qwen3moe: invalid rotary dimension");

        q3_layers.resize(static_cast<std::size_t>(q3.layers));
        for (int l = 0; l < q3.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::qwen3moe::Qwen3MoeLayer& w = q3_layers[static_cast<std::size_t>(l)];
            w.attn_norm = &tensor(p + "attn_norm.weight");
            w.attn_q = &tensor(p + "attn_q.weight");
            w.attn_k = &tensor(p + "attn_k.weight");
            w.attn_v = &tensor(p + "attn_v.weight");
            w.attn_output = &tensor(p + "attn_output.weight");
            w.attn_q_norm = &tensor(p + "attn_q_norm.weight");
            w.attn_k_norm = &tensor(p + "attn_k_norm.weight");
            w.ffn_norm = &tensor(p + "ffn_norm.weight");
            w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
            w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
            w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
            w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
            copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
            copy_tensor_f32_to_device(*w.attn_q_norm, w.q_norm_dev);
            copy_tensor_f32_to_device(*w.attn_k_norm, w.k_norm_dev);
        }
        copy_tensor_f32_to_device(*q3_output_norm, q3_output_norm_dev);

        // RoPE inverse frequencies (NEOX pair layout: x[p] pairs x[p + rope_dim/2]).
        const int half = q3.rope_dim / 2;
        std::vector<float> inv(static_cast<std::size_t>(half));
        for (int p = 0; p < half; ++p) {
            const double exponent = 2.0 * double(p) / double(q3.rope_dim);
            inv[static_cast<std::size_t>(p)] =
                static_cast<float>(1.0 / std::pow(double(q3.rope_theta), exponent));
        }
        inv_freq_dev = DeviceBuffer::allocate(static_cast<std::size_t>(half) * 4, "inv_freq");
        PinnedBuffer pin = PinnedBuffer::allocate(inv.size() * 4, 0);
        std::memcpy(pin.data(), inv.data(), inv.size() * 4);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(inv_freq_dev.data(), pin.data(), inv.size() * 4,
                                        hipMemcpyHostToDevice, stream.handle()));
        stream.synchronize();

        // Workspace (at least 8 rows so speculative verification batches up to 8 fit even
        // when the prompt chunk is configured smaller).
        const std::size_t T =
            std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), 8u);
        const std::size_t H = static_cast<std::size_t>(q3.hidden);
        const std::size_t Q = std::size_t(q3.heads) * q3.head_dim;
        const std::size_t KV = std::size_t(q3.kv_heads) * q3.head_dim;
        const std::size_t E = static_cast<std::size_t>(q3.expert_ff);
        x_buf = DeviceBuffer::allocate(T * H * 4, "x_f32");
        norm_buf = DeviceBuffer::allocate(T * H * 4, "norm_f32");
        proj_buf = DeviceBuffer::allocate(T * H * 4, "proj_f32");
        ffn_out_buf = DeviceBuffer::allocate(T * H * 4, "ffn_out_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(q3.vocab) * 4,
                                            "logits_f32");
        q3_q_buf = DeviceBuffer::allocate(T * Q * 4, "q_f32");
        q3_k_buf = DeviceBuffer::allocate(T * KV * 4, "k_f32");
        q3_v_buf = DeviceBuffer::allocate(T * KV * 4, "v_f32");
        q3_attn_out_buf = DeviceBuffer::allocate(T * Q * 4, "attn_out_f32");
        q3_gate_buf = DeviceBuffer::allocate(T * E * 4, "expert_gate_f32");
        q3_up_buf = DeviceBuffer::allocate(T * E * 4, "expert_up_f32");
        q3_down_buf = DeviceBuffer::allocate(T * H * 4, "expert_down_f32");
        route_logits_buf = DeviceBuffer::allocate(T * q3.experts * 4, "route_logits_f32");
        const std::size_t routes = T * std::size_t(q3.top_k);
        q3_grouped_gate = DeviceBuffer::allocate(routes * E * 4, "q3_grouped_gate");
        q3_grouped_down = DeviceBuffer::allocate(routes * H * 4, "q3_grouped_down");
        configure_grouped_moe(routes);
        route_ids_dev = DeviceBuffer::allocate(routes * 4, "route_ids");
        route_weights_dev = DeviceBuffer::allocate(routes * 4, "route_weights");
        grouped_ids_dev = DeviceBuffer::allocate(routes * 4, "grouped_ids");
        grouped_weights_dev = DeviceBuffer::allocate(routes * 4, "grouped_weights");
        route_ids_pin = PinnedBuffer::allocate(routes * 4, 0);
        route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
        const std::size_t flat_kv_per_cache =
            std::size_t(q3.layers) * max_context * KV * sizeof(std::uint16_t);
        const std::size_t k_kv_per_cache =
            generic_kv_rot4
                ? std::size_t(q3.layers) *
                      ops::ggml::kv_rot_bytes(max_context, q3.kv_heads, q3.head_dim,
                                              generic_rot_k_bits)
                : flat_kv_per_cache;
        const std::size_t v_kv_per_cache =
            generic_kv_rot4
                ? std::size_t(q3.layers) *
                      ops::ggml::kv_rot_bytes(max_context, q3.kv_heads, q3.head_dim,
                                              generic_rot_v_bits)
                : flat_kv_per_cache;
        if (kv_host_env) {
            q3_host_kv.init(device, stream, q3.layers, q3.kv_heads, q3.head_dim, max_context,
                            generic_rot_k_bits, generic_rot_v_bits, q3_host_stage_rows,
                            static_cast<int>(T), q3.heads);
            kv_bytes_total = q3_host_kv.stage_bytes;
        } else {
            q3_k_cache = DeviceBuffer::allocate(k_kv_per_cache, "k_cache_bf16");
            q3_v_cache = DeviceBuffer::allocate(v_kv_per_cache, "v_cache_bf16");
            kv_bytes_total = k_kv_per_cache + v_kv_per_cache;
            q3_k_cache.zero(stream);
            q3_v_cache.zero(stream);
            stream.synchronize();
        }
        workspace_bytes_total = x_buf.bytes() + norm_buf.bytes() + proj_buf.bytes() +
                                ffn_out_buf.bytes() + logits_buf.bytes() + q3_q_buf.bytes() +
                                q3_k_buf.bytes() + q3_v_buf.bytes() + q3_attn_out_buf.bytes() +
                                q3_gate_buf.bytes() + q3_up_buf.bytes() + q3_down_buf.bytes() +
                                route_logits_buf.bytes() + route_ids_dev.bytes() +
                                route_weights_dev.bytes() + grouped_ids_dev.bytes() +
                                grouped_weights_dev.bytes() + q3_grouped_gate.bytes() +
                                q3_grouped_down.bytes() + moe_route_dev.bytes() +
                                moe_meta_dev.bytes() + row_src.bytes() +
                                (kv_host_env ? q3_host_kv.state_bytes() : 0);

        // Pin hot dense weights in priority order within the cache budget: head first, then the
        // per-layer attention matrices and routers. Experts stay in the LRU pool.
        cache->pin_tensor(*q3_output);
        for (int l = 0; l < q3.layers; ++l) {
            const rocminfer::families::qwen3moe::Qwen3MoeLayer& w = q3_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.attn_k);
            cache->pin_tensor(*w.attn_v);
            cache->pin_tensor(*w.attn_q);
            cache->pin_tensor(*w.attn_output);
        }
        for (int l = 0; l < q3.layers; ++l) {
            cache->pin_tensor(*q3_layers[static_cast<std::size_t>(l)].ffn_gate_inp);
        }
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(q3.layers));
        for (int l = 0; l < q3.layers; ++l) {
            const auto& w = q3_layers[static_cast<std::size_t>(l)];
            specs[static_cast<std::size_t>(l)] = {q3.experts, w.ffn_gate_exps, w.ffn_up_exps,
                                                  w.ffn_down_exps};
        }
        loaded_profile_ = load_route_profile(specs);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
}

} // namespace rocminfer
