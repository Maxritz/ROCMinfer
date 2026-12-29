#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_deepseek2() {
        ds2.layers = static_cast<int>(gguf.value("deepseek2.block_count").require_u64("deepseek2.block_count"));
        ds2.hidden = static_cast<int>(gguf.value("deepseek2.embedding_length").require_u64("deepseek2.embedding_length"));
        ds2.heads = static_cast<int>(gguf.value("deepseek2.attention.head_count").require_u64("deepseek2.attention.head_count"));
        ds2.head_dim_k = static_cast<int>(gguf.value("deepseek2.attention.key_length").require_u64("deepseek2.attention.key_length"));
        ds2.head_dim_v = static_cast<int>(gguf.value("deepseek2.attention.value_length").require_u64("deepseek2.attention.value_length"));
        ds2.q_lora_rank = gguf.contains("deepseek2.attention.q_lora_rank")
                              ? static_cast<int>(gguf.value("deepseek2.attention.q_lora_rank")
                                                     .require_u64("deepseek2.attention.q_lora_rank"))
                              : 0;
        ds2.split_mla = gguf.contains("deepseek2.attention.key_length_mla") ||
                        gguf.has_tensor("blk.0.attn_k_b.weight");
        if (gguf.contains("deepseek2.attention.key_length_mla"))
            ds2.head_dim_k = static_cast<int>(
                gguf.value("deepseek2.attention.key_length_mla")
                    .require_u64("deepseek2.attention.key_length_mla"));
        if (gguf.contains("deepseek2.attention.value_length_mla"))
            ds2.head_dim_v = static_cast<int>(
                gguf.value("deepseek2.attention.value_length_mla")
                    .require_u64("deepseek2.attention.value_length_mla"));
        ds2.kv_rank = static_cast<int>(gguf.value("deepseek2.attention.kv_lora_rank").require_u64("deepseek2.attention.kv_lora_rank"));
        ds2.rope_dim = static_cast<int>(gguf.value("deepseek2.rope.dimension_count").require_u64("deepseek2.rope.dimension_count"));
        ds2.dense_ff = static_cast<int>(gguf.value("deepseek2.feed_forward_length").require_u64("deepseek2.feed_forward_length"));
        ds2.experts = static_cast<int>(gguf.value("deepseek2.expert_count").require_u64("deepseek2.expert_count"));
        ds2.top_k = static_cast<int>(gguf.value("deepseek2.expert_used_count").require_u64("deepseek2.expert_used_count"));
        ds2.top_k = moe_topk_override(ds2.top_k);
        ds2.expert_ff = static_cast<int>(gguf.value("deepseek2.expert_feed_forward_length").require_u64("deepseek2.expert_feed_forward_length"));
        ds2.shared_ff = ds2.expert_ff * static_cast<int>(gguf.contains("deepseek2.expert_shared_count")
                                                              ? gguf.value("deepseek2.expert_shared_count").require_u64("deepseek2.expert_shared_count")
                                                              : 2);
        ds2.dense_layers = static_cast<int>(gguf.contains("deepseek2.leading_dense_block_count")
                                               ? gguf.value("deepseek2.leading_dense_block_count").require_u64("deepseek2.leading_dense_block_count")
                                               : 1);
        ds2.eps = static_cast<float>(gguf.value("deepseek2.attention.layer_norm_rms_epsilon").require_f64("deepseek2.attention.layer_norm_rms_epsilon"));
        ds2.rope_theta = static_cast<float>(gguf.value("deepseek2.rope.freq_base").require_f64("deepseek2.rope.freq_base"));
        if (gguf.contains("deepseek2.rope.scaling.type")) {
            const auto& rt = gguf.value("deepseek2.rope.scaling.type").require_string("deepseek2.rope.scaling.type");
            if (rt != "yarn") throw std::runtime_error("deepseek2: only yarn rope scaling supported");
        }
        ds2.rope_factor = static_cast<float>(gguf.contains("deepseek2.rope.scaling.factor")
                                                ? gguf.value("deepseek2.rope.scaling.factor").require_f64("deepseek2.rope.scaling.factor")
                                                : 1.0f);
        ds2.yarn_orig_ctx = static_cast<int>(gguf.contains("deepseek2.rope.scaling.original_context_length")
                                                ? gguf.value("deepseek2.rope.scaling.original_context_length").require_u64("deepseek2.rope.scaling.original_context_length")
                                                : 4096);
        ds2.yarn_beta_fast = static_cast<float>(gguf.contains("deepseek2.rope.scaling.beta_fast")
                                                   ? gguf.value("deepseek2.rope.scaling.beta_fast").require_f64("deepseek2.rope.scaling.beta_fast")
                                                   : 32.0f);
        ds2.yarn_beta_slow = static_cast<float>(gguf.contains("deepseek2.rope.scaling.beta_slow")
                                                   ? gguf.value("deepseek2.rope.scaling.beta_slow").require_f64("deepseek2.rope.scaling.beta_slow")
                                                   : 1.0f);
        ds2.yarn_log_mul = static_cast<float>(gguf.contains("deepseek2.rope.scaling.yarn_log_multiplier")
                                                 ? gguf.value("deepseek2.rope.scaling.yarn_log_multiplier").require_f64("deepseek2.rope.scaling.yarn_log_multiplier") / 0.1
                                                 : 0.0f);
        ds2.expert_weight_scale = static_cast<float>(gguf.contains("deepseek2.expert_weights_scale")
                                                        ? gguf.value("deepseek2.expert_weights_scale").require_f64("deepseek2.expert_weights_scale")
                                                        : 1.0f);
        ds2.expert_weight_norm = gguf.contains("deepseek2.expert_weights_norm")
                                     ? gguf.value("deepseek2.expert_weights_norm").require_bool("deepseek2.expert_weights_norm")
                                     : false;
        ds2.nope_dim = ds2.head_dim_k - ds2.rope_dim;
        if (ds2.split_mla) {
            if (ds2.q_lora_rank <= 0 || ds2.kv_rank != 512 || ds2.rope_dim != 64 ||
                ds2.head_dim_k != 256 || ds2.head_dim_v != 256 || ds2.nope_dim != 192)
                throw std::runtime_error("deepseek2: unsupported split MLA geometry");
        } else if (ds2.kv_rank != 512 || ds2.rope_dim != 64 || ds2.head_dim_v != 128 ||
                   ds2.head_dim_k != 192) {
            throw std::runtime_error("deepseek2: unsupported MLA geometry");
        }
        if (ds2.experts > kMaxExpertsForRoute)
            throw std::runtime_error("deepseek2: too many experts for route kernel");

        const int half = ds2.rope_dim / 2;
        const double freq_scale = 1.0 / double(ds2.rope_factor);
        auto corr_dim = [&](double n_rot) {
            return double(ds2.rope_dim) *
                   std::log(double(ds2.yarn_orig_ctx) / (n_rot * 2.0 * 3.14159265358979323846)) /
                   (2.0 * std::log(double(ds2.rope_theta)));
        };
        const double corr0 = std::max(0.0, std::floor(corr_dim(double(ds2.yarn_beta_fast))));
        const double corr1 = std::min(double(ds2.rope_dim - 1),
                                      std::ceil(corr_dim(double(ds2.yarn_beta_slow))));
        std::vector<float> inv(static_cast<std::size_t>(half));
        for (int p = 0; p < half; ++p) {
            const double inv_base = 1.0 / std::pow(double(ds2.rope_theta), 2.0 * p / double(ds2.rope_dim));
            const double y = (double(p) - corr0) / std::max(0.001, corr1 - corr0);
            const double ramp = 1.0 - std::min(1.0, std::max(0.0, y));
            inv[static_cast<std::size_t>(p)] =
                static_cast<float>(inv_base * (freq_scale * (1.0 - ramp) + ramp));
        }
        upload_f32_device(inv_freq_dev, inv.data(), inv.size(), "ds2_inv_freq");
        const double mscale =
            1.0 + 0.1 * double(ds2.yarn_log_mul) * std::log(double(ds2.rope_factor));
        ds2.score_scale = static_cast<float>(mscale * mscale / std::sqrt(double(ds2.head_dim_k)));

        ds2_tok_embd = &tensor("token_embd.weight");
        ds2_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : ds2_tok_embd;
        ds2_output_norm = &tensor("output_norm.weight");
        if (ds2_tok_embd->dims.size() != 2 || ds2_tok_embd->dims[0] != std::uint64_t(ds2.hidden))
            throw std::runtime_error("deepseek2: token_embd shape mismatch");
        ds2.vocab = static_cast<int>(ds2_tok_embd->dims[1]);
        ds2.gating_sigmoid = (ds2.layers == 47 || ds2.layers == 48) && ds2.vocab == 154880;
        copy_tensor_f32_to_device(*ds2_output_norm, ds2_output_norm_dev);

        ds2_layers.resize(static_cast<std::size_t>(ds2.layers));
        std::uint64_t kv_b_total = 0;
        std::uint64_t k_b_total = 0;
        std::uint64_t v_b_total = 0;
        for (int l = 0; l < ds2.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::deepseek2::DeepSeek2Layer& w = ds2_layers[static_cast<std::size_t>(l)];
            w.attn_norm = &tensor(p + "attn_norm.weight");
            if (ds2.split_mla) {
                w.attn_q_a = &tensor(p + "attn_q_a.weight");
                w.attn_q_a_norm = &tensor(p + "attn_q_a_norm.weight");
                w.attn_q_b = &tensor(p + "attn_q_b.weight");
                w.attn_k_b = &tensor(p + "attn_k_b.weight");
                w.attn_v_b = &tensor(p + "attn_v_b.weight");
                const GgufTensor& q_a = *w.attn_q_a;
                const GgufTensor& q_b = *w.attn_q_b;
                const GgufTensor& k_b = *w.attn_k_b;
                const GgufTensor& v_b = *w.attn_v_b;
                if (q_a.dims.size() != 2 || q_a.dims[0] != std::uint64_t(ds2.hidden) ||
                    q_a.dims[1] != std::uint64_t(ds2.q_lora_rank) ||
                    q_b.dims.size() != 2 || q_b.dims[0] != std::uint64_t(ds2.q_lora_rank) ||
                    q_b.dims[1] != std::uint64_t(ds2.heads * ds2.head_dim_k) ||
                    k_b.dims.size() != 3 || k_b.dims[0] != std::uint64_t(ds2.nope_dim) ||
                    k_b.dims[1] != std::uint64_t(ds2.kv_rank) ||
                    k_b.dims[2] != std::uint64_t(ds2.heads) ||
                    v_b.dims.size() != 3 || v_b.dims[0] != std::uint64_t(ds2.kv_rank) ||
                    v_b.dims[1] != std::uint64_t(ds2.head_dim_v) ||
                    v_b.dims[2] != std::uint64_t(ds2.heads)) {
                    throw std::runtime_error("deepseek2: unexpected split MLA tensor layout in layer " +
                                             std::to_string(l));
                }
                w.k_b_offset = k_b_total;
                k_b_total += k_b.nbytes;
                w.v_b_offset = v_b_total;
                v_b_total += v_b.nbytes;
                copy_tensor_f32_to_device(*w.attn_q_a_norm, w.q_a_norm_dev);
            } else {
                w.attn_q = &tensor(p + "attn_q.weight");
                const GgufTensor& kv_b = tensor(p + "attn_kv_b.weight");
                if (kv_b.type != 12 || kv_b.dims.size() != 2 || kv_b.dims[0] != 512 ||
                    kv_b.dims[1] != 4096)
                    throw std::runtime_error("deepseek2: unexpected attn_kv_b layout in layer " +
                                             std::to_string(l));
                w.kv_b_offset = kv_b_total;
                kv_b_total += kv_b.nbytes;
            }
            w.attn_kv_a_mqa = &tensor(p + "attn_kv_a_mqa.weight");
            w.attn_kv_a_norm = &tensor(p + "attn_kv_a_norm.weight");
            w.attn_output = &tensor(p + "attn_output.weight");
            w.ffn_norm = &tensor(p + "ffn_norm.weight");
            if (l < ds2.dense_layers) {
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
                    w.exp_probs_b = &tensor(p + "exp_probs_b.bias");
                    copy_tensor_f32_to_device(*w.exp_probs_b, w.exp_bias_dev);
                } else if (ds2.gating_sigmoid) {
                    throw std::runtime_error("deepseek2: missing exp_probs_b.bias in layer " +
                                             std::to_string(l));
                }
            }
            copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            copy_tensor_f32_to_device(*w.attn_kv_a_norm, w.kv_a_norm_dev);
            copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
        }
        if (!ds2.split_mla) {
            ds2_kv_b = DeviceBuffer::allocate(kv_b_total, "ds2_kv_b_resident");
            PinnedBuffer pin = PinnedBuffer::allocate(std::min<std::uint64_t>(4u << 20, kv_b_total), 0);
            for (int l = 0; l < ds2.layers; ++l) {
                const rocminfer::families::deepseek2::DeepSeek2Layer& w = ds2_layers[static_cast<std::size_t>(l)];
                const GgufTensor& kv_b = tensor("blk." + std::to_string(l) + ".attn_kv_b.weight");
                std::uint64_t done = 0;
                while (done < kv_b.nbytes) {
                    const std::uint64_t chunk = std::min<std::uint64_t>(pin.bytes(), kv_b.nbytes - done);
                    std::memcpy(pin.data(), files.at(kv_b.part, kv_b.file_offset + done, chunk), chunk);
                    if (cpu_backend_enabled()) {
                        std::memcpy(static_cast<std::uint8_t*>(ds2_kv_b.data()) + w.kv_b_offset + done,
                                    pin.data(), chunk);
                    } else {
                        ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                            static_cast<std::uint8_t*>(ds2_kv_b.data()) + w.kv_b_offset + done,
                            pin.data(), chunk, hipMemcpyHostToDevice, stream.handle()));
                        stream.synchronize();
                    }
                    done += chunk;
                }
            }
        } else {
            // Split MLA needs the full per-layer k_b/v_b matrices for the absorbed fused
            // kernels. Keep them in dedicated resident buffers so correctness never depends
            // on the bounded weight cache being large enough to pin them (small caches at
            // long context used to fail with "attn_k_b is not resident").
            if (k_b_total == 0 || v_b_total == 0)
                throw std::runtime_error("deepseek2: empty split MLA weight buffers");
            ds2_k_b = DeviceBuffer::allocate(k_b_total, "ds2_k_b_resident");
            ds2_v_b = DeviceBuffer::allocate(v_b_total, "ds2_v_b_resident");
            const std::uint64_t stage_bytes =
                std::min<std::uint64_t>(4ull << 20, std::max(k_b_total, v_b_total));
            PinnedBuffer pin = PinnedBuffer::allocate(stage_bytes, 0);
            for (int l = 0; l < ds2.layers; ++l) {
                const rocminfer::families::deepseek2::DeepSeek2Layer& w = ds2_layers[static_cast<std::size_t>(l)];
                auto load_tensor = [&](const GgufTensor& t, DeviceBuffer& dst,
                                       std::uint64_t off) {
                    std::uint64_t done = 0;
                    while (done < t.nbytes) {
                        const std::uint64_t chunk =
                            std::min<std::uint64_t>(pin.bytes(), t.nbytes - done);
                        std::memcpy(pin.data(), files.at(t.part, t.file_offset + done, chunk),
                                    chunk);
                        if (cpu_backend_enabled()) {
                            std::memcpy(static_cast<std::uint8_t*>(dst.data()) + off + done,
                                        pin.data(), chunk);
                        } else {
                            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                                static_cast<std::uint8_t*>(dst.data()) + off + done, pin.data(),
                                chunk, hipMemcpyHostToDevice, stream.handle()));
                            stream.synchronize();
                        }
                        done += chunk;
                    }
                };
                load_tensor(*w.attn_k_b, ds2_k_b, w.k_b_offset);
                load_tensor(*w.attn_v_b, ds2_v_b, w.v_b_offset);
            }
        }

        const std::size_t T =
            std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), 8u);
        const std::size_t H = static_cast<std::size_t>(ds2.hidden);
        const std::size_t Q = std::size_t(ds2.heads) * ds2.head_dim_k;
        const std::size_t VW = std::size_t(ds2.heads) * ds2.head_dim_v;
        const std::size_t KVW = std::size_t(ds2.kv_rank + ds2.rope_dim);
        const std::size_t FFMAX = std::max({std::size_t(ds2.dense_ff), std::size_t(ds2.shared_ff),
                                            std::size_t(ds2.expert_ff)});
        x_buf = DeviceBuffer::allocate(T * H * 4, "x_f32");
        norm_buf = DeviceBuffer::allocate(T * H * 4, "norm_f32");
        proj_buf = DeviceBuffer::allocate(T * H * 4, "proj_f32");
        ffn_out_buf = DeviceBuffer::allocate(T * H * 4, "ffn_out_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(ds2.vocab) * 4,
                                            "logits_f32");
        ds2_q_proj_buf = DeviceBuffer::allocate(T * Q * 4, "ds2_q_f32");
        ds2_kv_pe_buf = DeviceBuffer::allocate(T * KVW * 4, "ds2_kv_pe_f32");
        ds2_q_cat_buf = DeviceBuffer::allocate(T * ds2.heads * KVW * 4, "ds2_q_cat_f32");
        ds2_latent_buf = DeviceBuffer::allocate(T * ds2.heads * ds2.kv_rank * 4, "ds2_latent_f32");
        ds2_v_buf = DeviceBuffer::allocate(T * std::max(H, VW) * 4, "ds2_v_f32");
        q3_gate_buf = DeviceBuffer::allocate(T * FFMAX * 4, "gate_f32");
        q3_up_buf = DeviceBuffer::allocate(T * FFMAX * 4, "up_f32");
        q3_down_buf = DeviceBuffer::allocate(T * H * 4, "down_f32");
        // Split-KV decode workspace for MLA attention: up to 8 tokens, HPB=4, 16 chunks.
        const std::size_t ds2_mla_groups = std::size_t((ds2.heads + 3) / 4);
        const std::size_t ds2_mla_split_floats =
            std::size_t(8) * ds2_mla_groups * std::size_t(16) * std::size_t(4) *
            std::size_t(2 + ds2.kv_rank);
        ds2_attn_split = DeviceBuffer::allocate(ds2_mla_split_floats * 4, "ds2_mla_split");
        ds2_router_buf = DeviceBuffer::allocate(T * std::size_t(ds2.experts) * 4, "ds2_router_f32");
        const std::size_t routes = T * std::size_t(ds2.top_k);
        ds2_route_ids_dev = DeviceBuffer::allocate(routes * 4, "ds2_route_ids");
        ds2_route_weights_dev = DeviceBuffer::allocate(routes * 4, "ds2_route_weights");
        ds2_grouped_ids_dev = DeviceBuffer::allocate(routes * 4, "ds2_grouped_ids");
        ds2_grouped_weights_dev = DeviceBuffer::allocate(routes * 4, "ds2_grouped_weights");
        ds2_grouped_gate = DeviceBuffer::allocate(
            routes * std::size_t(ds2.expert_ff) * 4, "ds2_grouped_gate");
        ds2_grouped_down = DeviceBuffer::allocate(routes * H * 4, "ds2_grouped_down");
        configure_grouped_moe(routes);
        configure_quant_i8(static_cast<int>(T), ds2.hidden,
                           static_cast<int>(routes), ds2.expert_ff);
        configure_device_moe(ds2.layers, ds2.experts, ds2.top_k,
                             static_cast<int>(routes));
        ds2_route_ids_pin = PinnedBuffer::allocate(routes * 4, 0);
        ds2_route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
        const std::size_t cache_bytes =
            std::size_t(ds2.layers) * max_context * KVW * sizeof(std::uint16_t);
        ds2_kv_cache = DeviceBuffer::allocate(cache_bytes, "ds2_kv_bf16");
        kv_bytes_total = cache_bytes;
        workspace_bytes_total = x_buf.bytes() + norm_buf.bytes() + proj_buf.bytes() +
                                ffn_out_buf.bytes() + logits_buf.bytes() +
                                ds2_q_proj_buf.bytes() + ds2_kv_pe_buf.bytes() +
                                ds2_q_cat_buf.bytes() + ds2_latent_buf.bytes() +
                                ds2_v_buf.bytes() + q3_gate_buf.bytes() + q3_up_buf.bytes() +
                                q3_down_buf.bytes() + ds2_attn_split.bytes() + ds2_router_buf.bytes() +
                                ds2_route_ids_dev.bytes() + ds2_route_weights_dev.bytes() +
                                ds2_grouped_ids_dev.bytes() + ds2_grouped_weights_dev.bytes() +
                                ds2_grouped_gate.bytes() + ds2_grouped_down.bytes() +
                                moe_route_dev.bytes() + moe_meta_dev.bytes() + i8_xq_dev.bytes() +
                                i8_sx_dev.bytes() + i8_sumq_dev.bytes() +
                                i8_xq2_dev.bytes() + i8_sx2_dev.bytes() + i8_sumq2_dev.bytes() +
                                i8_gate_xq_dev.bytes() + i8_gate_sx_dev.bytes() +
                                i8_gate_sumq_dev.bytes() + i8_gate_xq2_dev.bytes() +
                                i8_gate_sx2_dev.bytes() + i8_gate_sumq2_dev.bytes() +
                                row_src.bytes();
        ds2_kv_cache.zero(stream);
        stream.synchronize();

        cache->pin_tensor(*ds2_output);
        for (int l = 0; l < ds2.layers; ++l) {
            const rocminfer::families::deepseek2::DeepSeek2Layer& w = ds2_layers[static_cast<std::size_t>(l)];
            if (ds2.split_mla) {
                cache->pin_tensor(*w.attn_q_a);
                cache->pin_tensor(*w.attn_q_b);
            } else {
                cache->pin_tensor(*w.attn_q);
            }
            cache->pin_tensor(*w.attn_kv_a_mqa);
            cache->pin_tensor(*w.attn_output);
        }
        for (int l = 0; l < ds2.layers; ++l) {
            const rocminfer::families::deepseek2::DeepSeek2Layer& w = ds2_layers[static_cast<std::size_t>(l)];
            if (w.ffn_gate_shexp) {
                cache->pin_tensor(*w.ffn_gate_shexp);
                cache->pin_tensor(*w.ffn_up_shexp);
                cache->pin_tensor(*w.ffn_down_shexp);
            } else {
                cache->pin_tensor(*w.ffn_gate);
                cache->pin_tensor(*w.ffn_up);
                cache->pin_tensor(*w.ffn_down);
            }
        }
        for (int l = ds2.dense_layers; l < ds2.layers; ++l)
            cache->pin_tensor(*ds2_layers[static_cast<std::size_t>(l)].ffn_gate_inp);
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(ds2.layers));
        for (int l = 0; l < ds2.layers; ++l) {
            if (l < ds2.dense_layers) continue;
            const auto& w = ds2_layers[static_cast<std::size_t>(l)];
            specs[static_cast<std::size_t>(l)] = {ds2.experts, w.ffn_gate_exps, w.ffn_up_exps,
                                                  w.ffn_down_exps};
        }
        loaded_profile_ = load_route_profile(specs);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
        cache->preload_all_experts_vram();
}

} // namespace rocminfer
