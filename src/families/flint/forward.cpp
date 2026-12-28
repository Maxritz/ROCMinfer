#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_flint() {
        chunk_capacity = std::max(1, std::min(chunk_capacity, 1024));
        rocminfer::families::flint::FlintConfig& c = flint;
        auto req_u = [&](const char* key) -> std::uint64_t {
            return gguf.value(key).require_u64(key);
        };
        auto opt_u = [&](const char* key, std::uint64_t fallback) -> std::uint64_t {
            if (!gguf.contains(key)) return fallback;
            const auto& v = gguf.value(key);
            return v.is_integer() ? v.require_u64(key) : fallback;
        };
        auto req_f = [&](const char* key) -> double {
            return gguf.value(key).require_f64(key);
        };
        auto opt_f = [&](const char* key, double fallback) -> double {
            if (!gguf.contains(key)) return fallback;
            const auto& v = gguf.value(key);
            return v.is_float() ? v.require_f64(key) : fallback;
        };
        c.layers = static_cast<int>(req_u("flint.block_count"));
        c.hidden = static_cast<int>(req_u("flint.embedding_length"));
        c.inter = static_cast<int>(req_u("flint.feed_forward_length"));
        c.heads = static_cast<int>(req_u("flint.attention.head_count"));
        c.kv_heads = static_cast<int>(req_u("flint.attention.head_count_kv"));
        c.head_dim = static_cast<int>(req_u("flint.attention.key_length"));
        const int vdim = static_cast<int>(
            opt_u("flint.attention.value_length", static_cast<std::uint64_t>(c.head_dim)));
        c.window = static_cast<int>(req_u("flint.attention.sliding_window"));
        c.rope_theta = static_cast<float>(opt_f("flint.rope.freq_base", 10000.0));
        c.eps = static_cast<float>(req_f("flint.attention.layer_norm_rms_epsilon"));
        c.experts = static_cast<int>(opt_u("flint.expert_count", 0));
        c.top_k = static_cast<int>(opt_u("flint.expert_used_count", 0));
        c.top_k = moe_topk_override(c.top_k);
        c.expert_ff = static_cast<int>(opt_u("flint.expert_feed_forward_length", 0));
        c.shared_ff = static_cast<int>(opt_u("flint.expert_shared_feed_forward_length", 0));
        c.dense_blocks = static_cast<int>(opt_u("flint.leading_dense_block_count", 0));
        if (c.layers <= 0 || c.hidden <= 0 || c.inter <= 0 || c.heads <= 0 ||
            c.kv_heads <= 0 || (c.heads % c.kv_heads) != 0 || c.head_dim <= 0 ||
            c.head_dim > 512 || (c.head_dim & 1) != 0 || c.head_dim != vdim ||
            c.window <= 0 || c.dense_blocks < 0 || c.dense_blocks > c.layers ||
            (c.dense_blocks < c.layers &&
             (c.experts <= 0 || c.experts > 512 || c.top_k <= 0 || c.top_k > c.experts ||
              c.top_k > 8 || c.expert_ff <= 0 || (c.expert_ff & 31) != 0 ||
              c.shared_ff <= 0 || (c.shared_ff & 31) != 0)))
            throw std::runtime_error("flint: unsupported geometry");
        c.sliding.assign(static_cast<std::size_t>(c.layers), 0);
        if (gguf.contains("flint.attention.sliding_window_pattern")) {
            const auto& pat = gguf.value("flint.attention.sliding_window_pattern");
            if (pat.type != artifact::GgufValueType::Array ||
                static_cast<int>(pat.bools.size()) < c.layers)
                throw std::runtime_error("flint: invalid sliding_window_pattern");
            for (int l = 0; l < c.layers; ++l)
                c.sliding[static_cast<std::size_t>(l)] =
                    pat.bools[static_cast<std::size_t>(l)] != 0 ? 1 : 0;
        }
        c.rope.assign(static_cast<std::size_t>(c.layers), 0);
        if (gguf.contains("flint.attention.rope_pattern")) {
            const auto& pat = gguf.value("flint.attention.rope_pattern");
            if (pat.type != artifact::GgufValueType::Array || pat.bools.empty() ||
                static_cast<int>(pat.bools.size()) < c.layers)
                throw std::runtime_error("flint: invalid rope_pattern");
            for (int l = 0; l < c.layers; ++l)
                c.rope[static_cast<std::size_t>(l)] =
                    pat.bools[static_cast<std::size_t>(l)] != 0 ? 1 : 0;
        } else {
            for (int l = 0; l < c.layers; ++l)
                c.rope[static_cast<std::size_t>(l)] =
                    c.sliding[static_cast<std::size_t>(l)];
        }

        flint_tok_embd = &tensor("token_embd.weight");
        if (flint_tok_embd->dims.size() != 2 ||
            flint_tok_embd->dims[0] != static_cast<std::uint64_t>(c.hidden))
            throw std::runtime_error("flint: token_embd shape mismatch");
        c.vocab = static_cast<int>(flint_tok_embd->dims[1]);
        flint_output = gguf.has_tensor("output.weight") ? &tensor("output.weight")
                                                        : flint_tok_embd;
        if (flint_output->dims.size() != 2 ||
            flint_output->dims[0] != static_cast<std::uint64_t>(c.hidden) ||
            flint_output->dims[1] != static_cast<std::uint64_t>(c.vocab))
            throw std::runtime_error("flint: output shape mismatch");
        copy_tensor_f32_to_device(tensor("output_norm.weight"), flint_output_norm_dev);

        const int half = c.head_dim / 2;
        std::vector<float> inv(static_cast<std::size_t>(half));
        for (int i = 0; i < half; ++i)
            inv[static_cast<std::size_t>(i)] = static_cast<float>(
                1.0 / std::pow(double(c.rope_theta), 2.0 * double(i) / double(c.head_dim)));
        upload_vector_f32(inv, flint_freq_dev, "flint_inv_freq");
        {
            const int n = std::max(1, c.experts);
            std::vector<float> zero(static_cast<std::size_t>(n), 0.0f);
            upload_vector_f32(zero, flint_zero_bias_dev, "flint_route_bias");
        }

        auto check_vec = [&](const GgufTensor& t, std::uint64_t n) {
            if (t.dims.size() != 1 || t.dims[0] != n)
                throw std::runtime_error("flint: vector '" + t.name + "' shape mismatch");
        };
        auto check_mat = [&](const GgufTensor& t, std::uint64_t k, std::uint64_t rows) {
            if (t.dims.size() != 2 || t.dims[0] != k || t.dims[1] != rows)
                throw std::runtime_error("flint: matrix '" + t.name + "' shape mismatch");
        };

        const std::uint64_t H = static_cast<std::uint64_t>(c.hidden);
        const std::uint64_t Qd = static_cast<std::uint64_t>(c.heads) * c.head_dim;
        const std::uint64_t KVd = static_cast<std::uint64_t>(c.kv_heads) * c.head_dim;
        const std::uint64_t E = static_cast<std::uint64_t>(c.experts);
        const std::uint64_t EF = static_cast<std::uint64_t>(c.expert_ff);
        const std::uint64_t SF = static_cast<std::uint64_t>(c.shared_ff);
        const int ring = ((c.window + chunk_capacity + 255) / 256) * 256;
        flint_layers.resize(static_cast<std::size_t>(c.layers));
        std::uint64_t kv_bytes = 0;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::flint::FlintLayer& w = flint_layers[static_cast<std::size_t>(l)];
            const bool dense = l < c.dense_blocks;
            w.attn_norm = &tensor(p + "attn_norm.weight");
            w.attn_q = &tensor(p + "attn_q.weight");
            w.attn_k = &tensor(p + "attn_k.weight");
            w.attn_v = &tensor(p + "attn_v.weight");
            w.attn_output = &tensor(p + "attn_output.weight");
            w.q_norm = &tensor(p + "attn_q_norm.weight");
            w.k_norm = &tensor(p + "attn_k_norm.weight");
            w.sinks = &tensor(p + "attn_sinks.weight");
            w.ffn_norm = &tensor(p + "ffn_norm.weight");
            check_vec(*w.attn_norm, H);
            check_vec(*w.ffn_norm, H);
            check_vec(*w.q_norm, c.head_dim);
            check_vec(*w.k_norm, c.head_dim);
            check_vec(*w.sinks, c.heads);
            check_mat(*w.attn_q, H, Qd);
            check_mat(*w.attn_k, H, KVd);
            check_mat(*w.attn_v, H, KVd);
            check_mat(*w.attn_output, Qd, H);
            copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
            copy_tensor_f32_to_device(*w.q_norm, w.q_norm_dev);
            copy_tensor_f32_to_device(*w.k_norm, w.k_norm_dev);
            copy_tensor_f32_to_device(*w.sinks, w.sinks_dev);
            if (dense) {
                w.ffn_gate = &tensor(p + "ffn_gate.weight");
                w.ffn_up = &tensor(p + "ffn_up.weight");
                w.ffn_down = &tensor(p + "ffn_down.weight");
                check_mat(*w.ffn_gate, H, static_cast<std::uint64_t>(c.inter));
                check_mat(*w.ffn_up, H, static_cast<std::uint64_t>(c.inter));
                check_mat(*w.ffn_down, static_cast<std::uint64_t>(c.inter), H);
            } else {
                w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
                w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
                w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
                w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
                w.ffn_gate_shexp = &tensor(p + "ffn_gate_shexp.weight");
                w.ffn_up_shexp = &tensor(p + "ffn_up_shexp.weight");
                w.ffn_down_shexp = &tensor(p + "ffn_down_shexp.weight");
                check_mat(*w.ffn_gate_inp, H, E);
                if (w.ffn_gate_exps->dims.size() != 3 ||
                    w.ffn_gate_exps->dims[0] != H || w.ffn_gate_exps->dims[1] != EF ||
                    w.ffn_gate_exps->dims[2] != E)
                    throw std::runtime_error("flint: gate experts shape mismatch");
                if (w.ffn_up_exps->dims.size() != 3 || w.ffn_up_exps->dims[0] != H ||
                    w.ffn_up_exps->dims[1] != EF || w.ffn_up_exps->dims[2] != E)
                    throw std::runtime_error("flint: up experts shape mismatch");
                if (w.ffn_down_exps->dims.size() != 3 ||
                    w.ffn_down_exps->dims[0] != EF || w.ffn_down_exps->dims[1] != H ||
                    w.ffn_down_exps->dims[2] != E)
                    throw std::runtime_error("flint: down experts shape mismatch");
                check_mat(*w.ffn_gate_shexp, H, SF);
                check_mat(*w.ffn_up_shexp, H, SF);
                check_mat(*w.ffn_down_shexp, SF, H);
            }
            const bool sliding = c.sliding[static_cast<std::size_t>(l)] != 0;
            const int rows = sliding ? std::min(max_context, ring) : max_context;
            const std::size_t rows_sz = rows > 0 ? static_cast<std::size_t>(rows) : 1;
            const std::size_t bytes = rows_sz * static_cast<std::size_t>(c.kv_heads) *
                                      static_cast<std::size_t>(c.head_dim) * 2ull;
            w.k_cache = DeviceBuffer::allocate(bytes, "flint_k_cache");
            w.v_cache = DeviceBuffer::allocate(bytes, "flint_v_cache");
            w.k_cache.zero(stream);
            w.v_cache.zero(stream);
            w.cache_rows = sliding ? rows : 0;
            kv_bytes += 2ull * bytes;
        }

        const std::size_t Tc = static_cast<std::size_t>(std::max(chunk_capacity, 8));
        const std::size_t Hc = static_cast<std::size_t>(c.hidden);
        const std::size_t routes =
            c.experts > 0 ? Tc * static_cast<std::size_t>(c.top_k) : 0;
        const std::size_t gate_elems = std::max(
            Tc * static_cast<std::size_t>(std::max(c.inter, c.shared_ff)),
            routes * static_cast<std::size_t>(std::max(1, c.expert_ff)));
        const std::size_t down_rows = std::max(Tc, routes);
        x_buf = DeviceBuffer::allocate(Tc * Hc * 4, "x_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * static_cast<std::size_t>(c.vocab) * 4,
                                            "logits_f32");
        f_q = DeviceBuffer::allocate(Tc * static_cast<std::size_t>(Qd) * 4, "flint_q");
        f_k = DeviceBuffer::allocate(Tc * static_cast<std::size_t>(KVd) * 4, "flint_k");
        f_v = DeviceBuffer::allocate(Tc * static_cast<std::size_t>(KVd) * 4, "flint_v");
        f_attn_out = DeviceBuffer::allocate(Tc * static_cast<std::size_t>(Qd) * 4, "flint_attn_out");
        f_proj = DeviceBuffer::allocate(Tc * Hc * 4, "flint_proj");
        f_moe_out = DeviceBuffer::allocate(Tc * Hc * 4, "flint_moe_out");
        f_norm = DeviceBuffer::allocate(Tc * Hc * 4, "flint_norm");
        f_gate_buf = DeviceBuffer::allocate(gate_elems * 4, "flint_gate");
        f_up_buf = DeviceBuffer::allocate(gate_elems * 4, "flint_up");
        f_down_buf = DeviceBuffer::allocate(down_rows * Hc * 4, "flint_down");
        std::uint64_t workspace_bytes =
            x_buf.bytes() + logits_buf.bytes() + f_q.bytes() + f_k.bytes() + f_v.bytes() +
            f_attn_out.bytes() + f_proj.bytes() + f_moe_out.bytes() + f_norm.bytes() +
            f_gate_buf.bytes() + f_up_buf.bytes() + f_down_buf.bytes() + row_src.bytes();
        if (c.experts > 0 && c.dense_blocks < c.layers) {
            const std::size_t rb = std::max<std::size_t>(routes, 1) * 4;
            f_router_logits = DeviceBuffer::allocate(Tc * static_cast<std::size_t>(c.experts) * 4,
                                                     "flint_router_logits");
            f_route_ids_dev = DeviceBuffer::allocate(rb, "flint_route_ids");
            f_route_weights_dev = DeviceBuffer::allocate(rb, "flint_route_weights");
            f_group_ids_dev = DeviceBuffer::allocate(rb, "flint_group_ids");
            f_group_weights_dev = DeviceBuffer::allocate(rb, "flint_group_weights");
            f_route_ids_pin = PinnedBuffer::allocate(rb, 0);
            f_route_weights_pin = PinnedBuffer::allocate(rb, 0);
            f_group_ids_pin = PinnedBuffer::allocate(rb, 0);
            f_group_weights_pin = PinnedBuffer::allocate(rb, 0);
            workspace_bytes += f_router_logits.bytes() + f_route_ids_dev.bytes() +
                               f_route_weights_dev.bytes() + f_group_ids_dev.bytes() +
                               f_group_weights_dev.bytes();
            // Grouped-MoE metadata buffers for the shared active-only executor (O-09).
            configure_grouped_moe(routes);
        }
        kv_bytes_total = kv_bytes;
        workspace_bytes_total = workspace_bytes;
        stream.synchronize();

        cache->pin_tensor(*flint_tok_embd);
        if (flint_output != flint_tok_embd) cache->pin_tensor(*flint_output);
        for (auto& w : flint_layers) {
            cache->pin_tensor(*w.attn_q);
            cache->pin_tensor(*w.attn_k);
            cache->pin_tensor(*w.attn_v);
            cache->pin_tensor(*w.attn_output);
            if (w.ffn_gate) {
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
        const bool have_moe = c.experts > 0 && c.dense_blocks < c.layers;
        if (have_moe) {
            for (int l = c.dense_blocks; l < c.layers; ++l) {
                auto& w = flint_layers[static_cast<std::size_t>(l)];
                specs[static_cast<std::size_t>(l)] = {
                    c.experts, w.ffn_gate_exps, w.ffn_up_exps, w.ffn_down_exps};
            }
            loaded_profile_ = load_route_profile(specs);
            cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                     loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
        } else {
            cache->configure_experts({}, nullptr, nullptr);
        }
}

} // namespace rocminfer
