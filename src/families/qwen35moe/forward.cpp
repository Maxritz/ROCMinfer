#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_qwen35moe() {
        rocminfer::families::qwen35moe::Qwen35MoeConfig& c = q35m;
        const int block_count = static_cast<int>(
            gguf.value("qwen35moe.block_count").require_u64("qwen35moe.block_count"));
        c.nextn = gguf.contains("qwen35moe.nextn_predict_layers")
                      ? static_cast<int>(gguf.value("qwen35moe.nextn_predict_layers")
                                             .require_u64("qwen35moe.nextn_predict_layers"))
                      : 0;
        if (c.nextn < 0 || c.nextn > 1)
            throw std::runtime_error("qwen35moe: unsupported nextn count");
        c.layers = block_count - c.nextn;
        c.hidden = static_cast<int>(
            gguf.value("qwen35moe.embedding_length").require_u64("qwen35moe.embedding_length"));
        c.heads = static_cast<int>(
            gguf.value("qwen35moe.attention.head_count").require_u64("qwen35moe.attention.head_count"));
        c.kv_heads = static_cast<int>(gguf.value("qwen35moe.attention.head_count_kv")
                                          .require_u64("qwen35moe.attention.head_count_kv"));
        c.head_dim = static_cast<int>(gguf.value("qwen35moe.attention.key_length")
                                          .require_u64("qwen35moe.attention.key_length"));
        c.rope_dim = static_cast<int>(gguf.value("qwen35moe.rope.dimension_count")
                                          .require_u64("qwen35moe.rope.dimension_count"));
        c.rope_theta = static_cast<float>(
            gguf.value("qwen35moe.rope.freq_base").require_f64("qwen35moe.rope.freq_base"));
        c.eps = static_cast<float>(gguf.value("qwen35moe.attention.layer_norm_rms_epsilon")
                                       .require_f64("qwen35moe.attention.layer_norm_rms_epsilon"));
        c.experts = static_cast<int>(
            gguf.value("qwen35moe.expert_count").require_u64("qwen35moe.expert_count"));
        c.top_k = static_cast<int>(
            gguf.value("qwen35moe.expert_used_count").require_u64("qwen35moe.expert_used_count"));
        c.top_k = moe_topk_override(c.top_k);
        c.expert_ff = static_cast<int>(gguf.value("qwen35moe.expert_feed_forward_length")
                                           .require_u64("qwen35moe.expert_feed_forward_length"));
        c.shared_ff = static_cast<int>(
            gguf.value("qwen35moe.expert_shared_feed_forward_length")
                .require_u64("qwen35moe.expert_shared_feed_forward_length"));
        c.gdn_k_heads = static_cast<int>(
            gguf.value("qwen35moe.ssm.group_count").require_u64("qwen35moe.ssm.group_count"));
        c.gdn_v_heads = static_cast<int>(
            gguf.value("qwen35moe.ssm.time_step_rank").require_u64("qwen35moe.ssm.time_step_rank"));
        c.gdn_head_dim = static_cast<int>(
            gguf.value("qwen35moe.ssm.state_size").require_u64("qwen35moe.ssm.state_size"));
        c.gdn_conv = static_cast<int>(
            gguf.value("qwen35moe.ssm.conv_kernel").require_u64("qwen35moe.ssm.conv_kernel"));
        if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || c.kv_heads <= 0 ||
            c.heads % c.kv_heads != 0 || c.head_dim <= 0 || c.head_dim > 512 ||
            c.rope_dim <= 0 || c.rope_dim > c.head_dim || (c.rope_dim & 1) != 0 ||
            c.experts <= 0 || c.experts > 512 || c.top_k <= 0 || c.top_k > 32 ||
            c.top_k > c.experts || c.expert_ff <= 0 || c.shared_ff <= 0 ||
            c.gdn_k_heads <= 0 || c.gdn_v_heads <= 0 || c.gdn_head_dim != 128 ||
            c.gdn_conv != 4)
            throw std::runtime_error("qwen35moe: unsupported geometry");

        // Recurrent layer map.
        c.recurrent.resize(static_cast<std::size_t>(c.layers));
        if (gguf.contains("qwen35moe.attention.recurrent_layers")) {
            const auto& rl = gguf.value("qwen35moe.attention.recurrent_layers");
            if (rl.type != artifact::GgufValueType::Array ||
                rl.array_element != artifact::GgufValueType::Bool ||
                static_cast<int>(rl.bools.size()) < c.layers)
                throw std::runtime_error("qwen35moe: recurrent_layers metadata mismatch");
            for (int l = 0; l < c.layers; ++l)
                c.recurrent[static_cast<std::size_t>(l)] = rl.bools[static_cast<std::size_t>(l)] != 0;
        } else {
            const int interval = gguf.contains("qwen35moe.full_attention_interval")
                                     ? static_cast<int>(gguf.value("qwen35moe.full_attention_interval")
                                                            .require_u64("qwen35moe.full_attention_interval"))
                                     : 4;
            if (interval <= 0) throw std::runtime_error("qwen35moe: invalid attention interval");
            for (int l = 0; l < c.layers; ++l)
                c.recurrent[static_cast<std::size_t>(l)] = ((l + 1) % interval) != 0;
        }
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool has_qsa = gguf.has_tensor(p + "attn_q.weight");
            if (has_qsa == c.recurrent[static_cast<std::size_t>(l)])
                throw std::runtime_error("qwen35moe: layer type disagrees with tensors");
        }

        q35m_tok_embd = &tensor("token_embd.weight");
        q35m_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : q35m_tok_embd;
        q35m_output_norm = &tensor("output_norm.weight");
        if (q35m_tok_embd->dims.size() != 2 ||
            q35m_tok_embd->dims[0] != std::uint64_t(c.hidden))
            throw std::runtime_error("qwen35moe: token_embd shape mismatch");
        c.vocab = static_cast<int>(q35m_tok_embd->dims[1]);
        copy_tensor_f32_to_device(*q35m_output_norm, q35m_output_norm_dev);

        // RoPE frequencies for the partial 64-dim NeoX rotation.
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
        const std::size_t Q = std::size_t(c.heads) * c.head_dim;
        const std::size_t KV = std::size_t(c.kv_heads) * c.head_dim;
        const std::size_t GDN_K = std::size_t(c.gdn_k_heads) * c.gdn_head_dim;
        const std::size_t GDN_V = std::size_t(c.gdn_v_heads) * c.gdn_head_dim;
        const std::size_t GDN_QKV = 2 * GDN_K + GDN_V;
        const std::size_t QKVZ = GDN_QKV + GDN_V;
        const std::size_t E = static_cast<std::size_t>(c.expert_ff);
        const std::size_t SF = static_cast<std::size_t>(c.shared_ff);
        const std::size_t FFBUF = std::max(E, SF);

        q35m_layers.resize(static_cast<std::size_t>(c.layers));
        std::uint64_t kv_bytes = 0;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::qwen35moe::Qwen35MoeLayer& w = q35m_layers[static_cast<std::size_t>(l)];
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
                    std::size_t(c.gdn_conv - 1) * GDN_QKV * 4, "q35m_gdn_conv");
                w.recurrent_state = DeviceBuffer::allocate(
                    GDN_V * std::size_t(c.gdn_head_dim) * 4, "q35m_gdn_state");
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
                w.k_cache = DeviceBuffer::allocate(kb, "q35m_k_cache");
                w.v_cache = DeviceBuffer::allocate(vb, "q35m_v_cache");
                kv_bytes += kb + vb;
            }
            w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
            w.shexp_gate_inp = &tensor(p + "ffn_gate_inp_shexp.weight");
            w.ffn_gate_shexp = &tensor(p + "ffn_gate_shexp.weight");
            w.ffn_up_shexp = &tensor(p + "ffn_up_shexp.weight");
            w.ffn_down_shexp = &tensor(p + "ffn_down_shexp.weight");
            w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
            w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
            w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
            copy_tensor_f32_to_device(*w.shexp_gate_inp, w.shexp_gate_dev);
            w.gate_exp_row_bytes = meta_of(*w.ffn_gate_exps).row_bytes;
            w.up_exp_row_bytes = meta_of(*w.ffn_up_exps).row_bytes;
            w.down_exp_row_bytes = meta_of(*w.ffn_down_exps).row_bytes;
        }

        x_buf = DeviceBuffer::allocate(T * H * 4, "x_f32");
        norm_buf = DeviceBuffer::allocate(T * H * 4, "norm_f32");
        proj_buf = DeviceBuffer::allocate(T * H * 4, "proj_f32");
        ffn_out_buf = DeviceBuffer::allocate(T * H * 4, "ffn_out_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(c.vocab) * 4,
                                            "logits_f32");
        q35m_qg = DeviceBuffer::allocate(T * 2 * Q * 4, "q35m_qg");
        q35m_q = DeviceBuffer::allocate(T * Q * 4, "q35m_q");
        q35m_gate = DeviceBuffer::allocate(T * Q * 4, "q35m_gate");
        q35m_k_raw = DeviceBuffer::allocate(T * KV * 4, "q35m_k");
        q35m_v_raw = DeviceBuffer::allocate(T * KV * 4, "q35m_v");
        q35m_attn_out = DeviceBuffer::allocate(T * Q * 4, "q35m_attn_out");
        q35m_qkvz = DeviceBuffer::allocate(T * QKVZ * 4, "q35m_qkvz");
        q35m_ba = DeviceBuffer::allocate(T * 2 * std::size_t(c.gdn_v_heads) * 4, "q35m_ba");
        q35m_gated = DeviceBuffer::allocate(T * GDN_V * 4, "q35m_gated");
        const std::size_t routes = T * std::size_t(c.top_k);
        q35m_moe_route_capacity = static_cast<int>(routes);
        q35m_gate_buf = DeviceBuffer::allocate(routes * FFBUF * 4, "q35m_gate");
        q35m_up_buf = DeviceBuffer::allocate(routes * FFBUF * 4, "q35m_up");
        q35m_down_buf = DeviceBuffer::allocate(routes * H * 4, "q35m_down");
        q35m_shexp_out = DeviceBuffer::allocate(T * H * 4, "q35m_shexp_out");
        q35m_shexp_gate = DeviceBuffer::allocate(T * 4, "q35m_shexp_gate");
        route_logits_buf = DeviceBuffer::allocate(T * std::size_t(c.experts) * 4,
                                                  "route_logits_f32");
        route_ids_dev = DeviceBuffer::allocate(routes * 4, "route_ids");
        route_weights_dev = DeviceBuffer::allocate(routes * 4, "route_weights");
        grouped_ids_dev = DeviceBuffer::allocate(routes * 4, "grouped_ids");
        grouped_weights_dev = DeviceBuffer::allocate(routes * 4, "grouped_weights");
        route_ids_pin = PinnedBuffer::allocate(routes * 4, 0);
        route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
        configure_grouped_moe(routes);
        // Device-routed grouped MoE buffers (§8.6): the optimistic resident-only path
        // resolves `slot_table[route_ids[j]]` on the device and keeps the per-layer slot
        // table / resident mask in GPU memory.
        configure_device_moe(c.layers, c.experts, c.top_k, static_cast<int>(routes));
        // Size the A8 activation workspace for the widest dense reduction, not just
        // the hidden width: the attention output projection has k = heads * head_dim.
        const int dense_k = std::max({c.hidden, c.heads * c.head_dim,
                                      c.kv_heads * c.head_dim,
                                      c.gdn_v_heads * c.gdn_head_dim, c.shared_ff});
        configure_quant_i8(static_cast<int>(T), dense_k, static_cast<int>(routes),
                           c.expert_ff);
        kv_bytes_total = kv_bytes;
        workspace_bytes_total =
            x_buf.bytes() + norm_buf.bytes() + proj_buf.bytes() + ffn_out_buf.bytes() +
            logits_buf.bytes() + q35m_qg.bytes() + q35m_q.bytes() + q35m_gate.bytes() +
            q35m_k_raw.bytes() + q35m_v_raw.bytes() + q35m_attn_out.bytes() +
            q35m_qkvz.bytes() + q35m_ba.bytes() + q35m_gated.bytes() +
            q35m_gate_buf.bytes() + q35m_up_buf.bytes() + q35m_down_buf.bytes() +
            q35m_shexp_out.bytes() + q35m_shexp_gate.bytes() + route_logits_buf.bytes() +
            route_ids_dev.bytes() + route_weights_dev.bytes() + grouped_ids_dev.bytes() +
            grouped_weights_dev.bytes() + moe_route_dev.bytes() + moe_meta_dev.bytes() +
            i8_xq_dev.bytes() + i8_sx_dev.bytes() + i8_sumq_dev.bytes() + i8_xq2_dev.bytes() +
            i8_sx2_dev.bytes() + i8_sumq2_dev.bytes() + i8_gate_xq_dev.bytes() +
            i8_gate_sx_dev.bytes() + i8_gate_sumq_dev.bytes() + i8_gate_xq2_dev.bytes() +
            i8_gate_sx2_dev.bytes() + i8_gate_sumq2_dev.bytes() + row_src.bytes();
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::qwen35moe::Qwen35MoeLayer& w = q35m_layers[static_cast<std::size_t>(l)];
            if (w.recurrent) {
                w.conv_state.zero(stream);
                w.recurrent_state.zero(stream);
            } else {
                w.k_cache.zero(stream);
                w.v_cache.zero(stream);
            }
        }
        stream.synchronize();

        cache->pin_tensor(*q35m_output);
        if (q35m_output == q35m_tok_embd) cache->pin_tensor(*q35m_tok_embd);
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::qwen35moe::Qwen35MoeLayer& w = q35m_layers[static_cast<std::size_t>(l)];
            if (w.recurrent) {
                cache->pin_tensor(*w.attn_qkv);
                cache->pin_tensor(*w.attn_gate);
                cache->pin_tensor(*w.ssm_beta);
                cache->pin_tensor(*w.ssm_alpha);
                cache->pin_tensor(*w.ssm_out);
            } else {
                cache->pin_tensor(*w.attn_k);
                cache->pin_tensor(*w.attn_v);
                cache->pin_tensor(*w.attn_q);
                cache->pin_tensor(*w.attn_output);
            }
            cache->pin_tensor(*w.ffn_gate_inp);
            cache->pin_tensor(*w.ffn_gate_shexp);
            cache->pin_tensor(*w.ffn_up_shexp);
            cache->pin_tensor(*w.ffn_down_shexp);
        }
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const auto& w = q35m_layers[static_cast<std::size_t>(l)];
            specs[static_cast<std::size_t>(l)] = {c.experts, w.ffn_gate_exps, w.ffn_up_exps,
                                                  w.ffn_down_exps};
        }
        loaded_profile_ = load_route_profile(specs);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
        if (q35m_mtp_planned) load_qwen35moe_mtp();
        if (q35m_df2_planned) load_qwen35moe_dflash2();
}

} // namespace rocminfer
