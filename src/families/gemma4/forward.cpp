#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_gemma4() {
        chunk_capacity = std::max(1, std::min(chunk_capacity, 2048));
        gemma4_kv_quant = generic_kv_rot4
                              ? 2
                              : (std::getenv("ROCMINFER_RDNA2_KV_INT8") != nullptr ? 1 : 0);
        if (kv_host_env && gemma4_kv_quant != 0)
            throw std::runtime_error(
                "gemma4: ROCMINFER_RDNA2_KV_HOST currently backs BF16 KV only; unset the "
                "KV_ROT_MODE/KV_INT8 selection");
        rocminfer::families::gemma4::Gemma4Config& c = gemma4;
        auto req_u = [&](const char* key) -> std::uint64_t {
            return gguf.value(key).require_u64(key);
        };
        auto opt_u = [&](const char* key, std::uint64_t fallback) -> std::uint64_t {
            if (!gguf.contains(key)) return fallback;
            const auto& v = gguf.value(key);
            if (!v.is_integer()) return fallback;
            return v.require_u64(key);
        };
        auto req_f = [&](const char* key) -> double {
            return gguf.value(key).require_f64(key);
        };
        auto opt_f = [&](const char* key, double fallback) -> double {
            if (!gguf.contains(key)) return fallback;
            const auto& v = gguf.value(key);
            if (!v.is_float()) return fallback;
            return v.require_f64(key);
        };
        c.layers = static_cast<int>(req_u("gemma4.block_count"));
        c.hidden = static_cast<int>(req_u("gemma4.embedding_length"));
        c.inter = static_cast<int>(req_u("gemma4.feed_forward_length"));
        c.heads = static_cast<int>(req_u("gemma4.attention.head_count"));
        c.window = static_cast<int>(req_u("gemma4.attention.sliding_window"));
        c.head_dim_full = static_cast<int>(req_u("gemma4.attention.key_length"));
        c.head_dim_swa = static_cast<int>(
            opt_u("gemma4.attention.key_length_swa", static_cast<std::uint64_t>(c.head_dim_full)));
        const int value_full = static_cast<int>(
            opt_u("gemma4.attention.value_length", static_cast<std::uint64_t>(c.head_dim_full)));
        const int value_swa = static_cast<int>(
            opt_u("gemma4.attention.value_length_swa", static_cast<std::uint64_t>(c.head_dim_swa)));
        c.rope_theta_full = static_cast<float>(opt_f("gemma4.rope.freq_base", 1e6));
        c.rope_theta_swa = static_cast<float>(opt_f("gemma4.rope.freq_base_swa", 1e4));
        c.eps = static_cast<float>(req_f("gemma4.attention.layer_norm_rms_epsilon"));
        c.softcap = static_cast<float>(opt_f("gemma4.final_logit_softcapping", 0.0));
        c.per_layer_dim = static_cast<int>(
            opt_u("gemma4.embedding_length_per_layer_input", 0));
        if (c.per_layer_dim < 0 ||
            c.per_layer_dim > std::numeric_limits<int>::max() / std::max(1, c.layers))
            throw std::runtime_error("gemma4: invalid per-layer embedding geometry");
        if (c.layers <= 0 || c.hidden <= 0 || c.inter <= 0 || c.heads <= 0 ||
            c.window <= 0 || c.head_dim_full <= 0 || c.head_dim_swa <= 0 ||
            c.head_dim_full > 512 || c.head_dim_swa > 512 || (c.head_dim_full & 1) != 0 ||
            (c.head_dim_swa & 1) != 0 || c.head_dim_full != value_full ||
            c.head_dim_swa != value_swa)
            throw std::runtime_error("gemma4: unsupported geometry");

        c.moe = gguf.contains("gemma4.expert_count") &&
                gguf.value("gemma4.expert_count").require_u64("gemma4.expert_count") > 0;
        if (c.moe) {
            c.expert_count = static_cast<int>(req_u("gemma4.expert_count"));
            c.top_k = static_cast<int>(req_u("gemma4.expert_used_count"));
            c.top_k = moe_topk_override(c.top_k);
            c.expert_ff = static_cast<int>(req_u("gemma4.expert_feed_forward_length"));
            if (c.expert_count <= 0 || c.expert_count > 512 || c.top_k <= 0 ||
                c.top_k > c.expert_count || c.top_k > 8 || c.expert_ff <= 0 ||
                (c.expert_ff % 32) != 0)
                throw std::runtime_error("gemma4: unsupported expert geometry");
        } else {
            c.expert_count = 0;
            c.top_k = 0;
            c.expert_ff = 0;
        }
        if (c.per_layer_dim > 0 &&
            (c.moe || (c.per_layer_dim & 31) != 0 || c.per_layer_dim > 4096))
            throw std::runtime_error("gemma4: unsupported per-layer embedding geometry");

        c.kv_heads.assign(static_cast<std::size_t>(c.layers), 0);
        if (gguf.contains("gemma4.attention.head_count_kv")) {
            const auto& kvv = gguf.value("gemma4.attention.head_count_kv");
            if (kvv.type == artifact::GgufValueType::Array) {
                if (static_cast<int>(kvv.ints.size()) < c.layers)
                    throw std::runtime_error("gemma4: head_count_kv array is short");
                for (int l = 0; l < c.layers; ++l)
                    c.kv_heads[static_cast<std::size_t>(l)] =
                        static_cast<int>(kvv.ints[static_cast<std::size_t>(l)]);
            } else {
                const int kh = static_cast<int>(kvv.require_u64("gemma4.attention.head_count_kv"));
                std::fill(c.kv_heads.begin(), c.kv_heads.end(), kh);
            }
        } else {
            throw std::runtime_error("gemma4: missing attention.head_count_kv");
        }
        c.full.assign(static_cast<std::size_t>(c.layers), 0);
        if (gguf.contains("gemma4.attention.sliding_window_pattern")) {
            const auto& pat = gguf.value("gemma4.attention.sliding_window_pattern");
            if (pat.type != artifact::GgufValueType::Array || pat.bools.empty() ||
                static_cast<int>(pat.bools.size()) < c.layers)
                throw std::runtime_error("gemma4: invalid sliding_window_pattern");
            for (int l = 0; l < c.layers; ++l)
                c.full[static_cast<std::size_t>(l)] =
                    pat.bools[static_cast<std::size_t>(l)] == 0 ? 1 : 0; // false = full
        } else {
            for (int l = 0; l < c.layers; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                c.full[static_cast<std::size_t>(l)] =
                    gguf.has_tensor(p + "attn_v.weight") ? 0 : 1;
            }
        }
        c.head_dim.resize(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const bool full = c.full[static_cast<std::size_t>(l)] != 0;
            c.head_dim[static_cast<std::size_t>(l)] = full ? c.head_dim_full : c.head_dim_swa;
            const int kh = c.kv_heads[static_cast<std::size_t>(l)];
            if (kh <= 0 || kh > c.heads || (c.heads % kh) != 0)
                throw std::runtime_error("gemma4: unsupported per-layer KV head count");
        }

        gemma4_tok_embd = &tensor("token_embd.weight");
        if (gemma4_tok_embd->dims.size() != 2 ||
            gemma4_tok_embd->dims[0] != static_cast<std::uint64_t>(c.hidden))
            throw std::runtime_error("gemma4: token_embd shape mismatch");
        c.vocab = static_cast<int>(gemma4_tok_embd->dims[1]);
        gemma4_output = gguf.has_tensor("output.weight") ? &tensor("output.weight")
                                                        : gemma4_tok_embd;
        if (gemma4_output->dims.size() != 2 ||
            gemma4_output->dims[0] != static_cast<std::uint64_t>(c.hidden) ||
            gemma4_output->dims[1] != static_cast<std::uint64_t>(c.vocab))
            throw std::runtime_error("gemma4: output head shape mismatch");
        copy_tensor_f32_to_device(tensor("output_norm.weight"), gemma4_output_norm_dev);

        const int half_swa = c.head_dim_swa / 2;
        const int half_full = c.head_dim_full / 2;
        std::vector<float> inv_swa(static_cast<std::size_t>(half_swa));
        for (int i = 0; i < half_swa; ++i)
            inv_swa[static_cast<std::size_t>(i)] = static_cast<float>(
                1.0 / std::pow(double(c.rope_theta_swa),
                               2.0 * double(i) / double(c.head_dim_swa)));
        std::vector<float> inv_full(static_cast<std::size_t>(half_full));
        for (int i = 0; i < half_full; ++i)
            inv_full[static_cast<std::size_t>(i)] = static_cast<float>(
                1.0 / std::pow(double(c.rope_theta_full),
                               2.0 * double(i) / double(c.head_dim_full)));
        if (gguf.has_tensor("rope_freqs.weight")) {
            const auto rf = read_tensor_f32_host(tensor("rope_freqs.weight"));
            for (int i = 0; i < half_full && static_cast<std::size_t>(i) < rf.size(); ++i) {
                const float f = rf[static_cast<std::size_t>(i)];
                inv_full[static_cast<std::size_t>(i)] =
                    f != 0.0f ? inv_full[static_cast<std::size_t>(i)] / f : 0.0f;
            }
        }
        upload_vector_f32(inv_swa, gemma4_freq_swa_dev, "gemma4_inv_freq_swa");
        upload_vector_f32(inv_full, gemma4_freq_full_dev, "gemma4_inv_freq_full");
        {
            const int ones_n = std::max({c.hidden, c.head_dim_full, c.head_dim_swa});
            std::vector<float> ones(static_cast<std::size_t>(ones_n), 1.0f);
            upload_vector_f32(ones, gemma4_ones_head_dev, "gemma4_ones");
        }

        auto check_vec = [&](const GgufTensor& t, std::uint64_t n) {
            if (t.dims.size() != 1 || t.dims[0] != n)
                throw std::runtime_error("gemma4: vector '" + t.name + "' shape mismatch");
        };
        auto check_mat = [&](const GgufTensor& t, std::uint64_t k, std::uint64_t rows) {
            if (t.dims.size() != 2 || t.dims[0] != k || t.dims[1] != rows)
                throw std::runtime_error("gemma4: matrix '" + t.name + "' shape mismatch");
        };

        const std::uint64_t H = static_cast<std::uint64_t>(c.hidden);
        const std::uint64_t E = static_cast<std::uint64_t>(c.expert_count);
        const std::uint64_t EF = static_cast<std::uint64_t>(c.expert_ff);
        if (c.per_layer_dim > 0) {
            const std::uint64_t per = static_cast<std::uint64_t>(c.per_layer_dim);
            const std::uint64_t PL = static_cast<std::uint64_t>(c.layers) * per;
            gemma4_ple_tok = &tensor("per_layer_token_embd.weight");
            if (gemma4_ple_tok->dims.size() != 2 || gemma4_ple_tok->dims[0] != PL ||
                gemma4_ple_tok->dims[1] != static_cast<std::uint64_t>(c.vocab))
                throw std::runtime_error("gemma4: per_layer_token_embd shape mismatch");
            gemma4_ple_model_proj = &tensor("per_layer_model_proj.weight");
            check_mat(*gemma4_ple_model_proj, H, PL);
            gemma4_ple_proj_norm = &tensor("per_layer_proj_norm.weight");
            check_vec(*gemma4_ple_proj_norm, per);
            copy_tensor_f32_to_device(*gemma4_ple_proj_norm, gemma4_ple_proj_norm_dev);
        }
        const int ring = ((c.window + chunk_capacity + 255) / 256) * 256;
        gemma4_layers.resize(static_cast<std::size_t>(c.layers));
        std::uint64_t kv_bytes = 0;
        std::vector<int> host_kv_gh, host_kv_d;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::gemma4::Gemma4Layer& w = gemma4_layers[static_cast<std::size_t>(l)];
            w.full = c.full[static_cast<std::size_t>(l)] != 0;
            w.kv_heads = c.kv_heads[static_cast<std::size_t>(l)];
            w.head_dim = c.head_dim[static_cast<std::size_t>(l)];
            const std::uint64_t d = static_cast<std::uint64_t>(w.head_dim);
            const std::uint64_t kv = static_cast<std::uint64_t>(w.kv_heads);
            const std::uint64_t q = static_cast<std::uint64_t>(c.heads) * d;

            w.attn_norm = &tensor(p + "attn_norm.weight");
            w.attn_q = &tensor(p + "attn_q.weight");
            w.attn_k = &tensor(p + "attn_k.weight");
            w.attn_v = gguf.has_tensor(p + "attn_v.weight") ? &tensor(p + "attn_v.weight")
                                                           : nullptr;
            if (!w.full && w.attn_v == nullptr)
                throw std::runtime_error("gemma4: sliding layer is missing attn_v.weight");
            w.attn_output = &tensor(p + "attn_output.weight");
            w.q_norm = &tensor(p + "attn_q_norm.weight");
            w.k_norm = &tensor(p + "attn_k_norm.weight");
            w.post_attention_norm = &tensor(p + "post_attention_norm.weight");
            w.ffn_norm = &tensor(p + "ffn_norm.weight");
            w.post_ffw_norm = &tensor(p + "post_ffw_norm.weight");
            w.ffn_gate = &tensor(p + "ffn_gate.weight");
            w.ffn_up = &tensor(p + "ffn_up.weight");
            w.ffn_down = &tensor(p + "ffn_down.weight");
            if (c.per_layer_dim > 0) {
                const std::uint64_t per = static_cast<std::uint64_t>(c.per_layer_dim);
                w.ple_inp_gate = &tensor(p + "inp_gate.weight");
                w.ple_proj = &tensor(p + "proj.weight");
                w.ple_post_norm = &tensor(p + "post_norm.weight");
                check_mat(*w.ple_inp_gate, H, per);
                check_mat(*w.ple_proj, per, H);
                check_vec(*w.ple_post_norm, H);
                copy_tensor_f32_to_device(*w.ple_post_norm, w.ple_post_norm_dev);
            }
            check_vec(*w.attn_norm, H);
            check_vec(*w.q_norm, d);
            check_vec(*w.k_norm, d);
            check_vec(*w.post_attention_norm, H);
            check_vec(*w.ffn_norm, H);
            check_vec(*w.post_ffw_norm, H);
            check_mat(*w.attn_q, H, q);
            check_mat(*w.attn_k, H, kv * d);
            if (w.attn_v) check_mat(*w.attn_v, H, kv * d);
            check_mat(*w.attn_output, q, H);
            check_mat(*w.ffn_gate, H, static_cast<std::uint64_t>(c.inter));
            check_mat(*w.ffn_up, H, static_cast<std::uint64_t>(c.inter));
            check_mat(*w.ffn_down, static_cast<std::uint64_t>(c.inter), H);
            copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            copy_tensor_f32_to_device(*w.post_attention_norm, w.post_attn_norm_dev);
            copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
            copy_tensor_f32_to_device(*w.post_ffw_norm, w.post_ffw_norm_dev);
            copy_tensor_f32_to_device(*w.q_norm, w.q_norm_dev);
            copy_tensor_f32_to_device(*w.k_norm, w.k_norm_dev);
            w.layer_scale = 1.0f;
            if (gguf.has_tensor(p + "layer_output_scale.weight")) {
                const auto ls = read_tensor_f32_host(tensor(p + "layer_output_scale.weight"));
                if (!ls.empty()) w.layer_scale = ls[0];
            }
            if (c.moe) {
                w.post_ffw_norm_1 = &tensor(p + "post_ffw_norm_1.weight");
                w.pre_ffw_norm_2 = &tensor(p + "pre_ffw_norm_2.weight");
                w.post_ffw_norm_2 = &tensor(p + "post_ffw_norm_2.weight");
                w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
                w.router_scale = &tensor(p + "ffn_gate_inp.scale");
                w.ffn_gate_up_exps = &tensor(p + "ffn_gate_up_exps.weight");
                w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
                check_vec(*w.post_ffw_norm_1, H);
                check_vec(*w.pre_ffw_norm_2, H);
                check_vec(*w.post_ffw_norm_2, H);
                check_vec(*w.router_scale, H);
                check_mat(*w.ffn_gate_inp, H, E);
                if (w.ffn_gate_up_exps->dims.size() != 3 ||
                    w.ffn_gate_up_exps->dims[0] != H ||
                    w.ffn_gate_up_exps->dims[1] != 2 * EF ||
                    w.ffn_gate_up_exps->dims[2] != E)
                    throw std::runtime_error("gemma4: gate_up experts shape mismatch");
                if (w.ffn_down_exps->dims.size() != 3 ||
                    w.ffn_down_exps->dims[0] != EF || w.ffn_down_exps->dims[1] != H ||
                    w.ffn_down_exps->dims[2] != E)
                    throw std::runtime_error("gemma4: down experts shape mismatch");
                copy_tensor_f32_to_device(*w.post_ffw_norm_1, w.post_ffw_norm_1_dev);
                copy_tensor_f32_to_device(*w.pre_ffw_norm_2, w.pre_ffw_norm_2_dev);
                copy_tensor_f32_to_device(*w.post_ffw_norm_2, w.post_ffw_norm_2_dev);
                copy_tensor_f32_to_device(*w.router_scale, w.router_scale_dev);
                w.expert_scale.assign(static_cast<std::size_t>(c.expert_count), 1.0f);
                if (gguf.has_tensor(p + "ffn_down_exps.scale")) {
                    const auto es = read_tensor_f32_host(tensor(p + "ffn_down_exps.scale"));
                    for (std::size_t i = 0; i < es.size() && i < w.expert_scale.size(); ++i)
                        w.expert_scale[i] = es[i];
                }
            }
            if (w.full && kv_host_env && gemma4_kv_quant == 0) {
                w.host_kv_index = static_cast<int>(host_kv_gh.size());
                host_kv_gh.push_back(w.kv_heads);
                host_kv_d.push_back(w.head_dim);
                w.cache_rows = 0;
                gemma4_host_kv_active = true;
            } else {
                // KVLINC (128/129-bit) stores absolute-position rows and its attention
                // kernel applies the sliding window itself; ring buffers are unsupported.
                const bool flat_kv = (generic_rot_k_bits == 128 || generic_rot_k_bits == 129 ||
                                      generic_rot_v_bits == 128 || generic_rot_v_bits == 129);
                const int rows = (w.full || flat_kv) ? max_context : std::min(max_context, ring);
                const std::size_t rows_sz = rows > 0 ? static_cast<std::size_t>(rows) : 1;
                auto cache_rows_for = [&]() { return (w.full || flat_kv) ? 0 : rows; };
                if (gemma4_kv_quant == 1) {
                    const std::size_t elems = rows_sz * static_cast<std::size_t>(w.kv_heads) *
                                              static_cast<std::size_t>(w.head_dim);
                    const std::size_t bytes = ((elems + 3ull) & ~3ull) +
                                              rows_sz * static_cast<std::size_t>(w.kv_heads) * 4ull;
                    w.k_cache = DeviceBuffer::allocate(bytes, "gemma4_k_cache");
                    w.v_cache = DeviceBuffer::allocate(bytes, "gemma4_v_cache");
                    w.k_cache.zero(stream);
                    w.v_cache.zero(stream);
                    w.cache_rows = cache_rows_for();
                    kv_bytes += 2ull * bytes;
                } else if (gemma4_kv_quant == 2) {
                    const std::size_t kbytes = ops::ggml::kv_rot_bytes(
                        rows, w.kv_heads, w.head_dim, generic_rot_k_bits);
                    const std::size_t vbytes = ops::ggml::kv_rot_bytes(
                        rows, w.kv_heads, w.head_dim, generic_rot_v_bits);
                    w.k_cache = DeviceBuffer::allocate(kbytes, "gemma4_k_cache");
                    w.v_cache = DeviceBuffer::allocate(vbytes, "gemma4_v_cache");
                    w.k_cache.zero(stream);
                    w.v_cache.zero(stream);
                    w.cache_rows = cache_rows_for();
                    kv_bytes += kbytes + vbytes;
                } else {
                    const std::size_t bytes = rows_sz * static_cast<std::size_t>(w.kv_heads) *
                                              static_cast<std::size_t>(w.head_dim) * 2ull;
                    w.k_cache = DeviceBuffer::allocate(bytes, "gemma4_k_cache");
                    w.v_cache = DeviceBuffer::allocate(bytes, "gemma4_v_cache");
                    w.k_cache.zero(stream);
                    w.v_cache.zero(stream);
                    w.cache_rows = cache_rows_for();
                    kv_bytes += 2ull * bytes;
                }
            }
        }
        if (gemma4_host_kv_active) {
            int stage_rows = std::min(max_context, 4096);
            if (const char* sr = std::getenv("ROCMINFER_RDNA2_KV_HOST_STAGE_ROWS"))
                if (*sr) stage_rows = std::atoi(sr);
            if (stage_rows < 4) stage_rows = 4;
            if (stage_rows > max_context) stage_rows = max_context;
            const int token_cap = std::max(1, std::min(chunk_capacity, max_context));
            if (stage_rows < token_cap) stage_rows = token_cap;
            gemma4_host_kv.init(device, stream, host_kv_gh, host_kv_d, max_context, stage_rows,
                                token_cap, c.heads);
            kv_bytes += gemma4_host_kv.vram_bytes();
        }

        const std::size_t Tc = static_cast<std::size_t>(std::max(chunk_capacity, 8));
        const std::size_t Hc = static_cast<std::size_t>(c.hidden);
        std::size_t q_dim_max = 0;
        for (const auto& w : gemma4_layers)
            q_dim_max = std::max(q_dim_max,
                                 static_cast<std::size_t>(c.heads) * static_cast<std::size_t>(w.head_dim));
        std::size_t kv_dim_max = 0;
        for (const auto& w : gemma4_layers)
            kv_dim_max = std::max(kv_dim_max,
                                  static_cast<std::size_t>(w.kv_heads) * static_cast<std::size_t>(w.head_dim));
        // Split-KV decode workspace: 8 token rows x 8 chunks x 4 warps of
        // (m, l, acc[head_dim]) state for the widest head.
        attn_split_state = DeviceBuffer::allocate(
            std::size_t(8) * static_cast<std::size_t>(c.heads) * 8ull * 4ull *
                std::size_t(512 + 2) * 4ull,
            "attn_split_state");
        const std::size_t routes = c.moe ? Tc * static_cast<std::size_t>(c.top_k) : 0;
        const std::size_t gate_elems = std::max(
            Tc * static_cast<std::size_t>(c.inter),
            routes * static_cast<std::size_t>(std::max(1, c.expert_ff)));
        const std::size_t down_rows = std::max(Tc, routes);
        x_buf = DeviceBuffer::allocate(Tc * Hc * 4, "x_f32");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * static_cast<std::size_t>(c.vocab) * 4,
                                            "logits_f32");
        g4_q = DeviceBuffer::allocate(Tc * q_dim_max * 4, "gemma4_q");
        g4_k = DeviceBuffer::allocate(Tc * kv_dim_max * 4, "gemma4_k");
        g4_v = DeviceBuffer::allocate(Tc * kv_dim_max * 4, "gemma4_v");
        g4_attn_out = DeviceBuffer::allocate(Tc * q_dim_max * 4, "gemma4_attn_out");
        g4_proj = DeviceBuffer::allocate(Tc * Hc * 4, "gemma4_proj");
        g4_dense_out = DeviceBuffer::allocate(Tc * Hc * 4, "gemma4_dense_out");
        g4_moe_out = DeviceBuffer::allocate(Tc * Hc * 4, "gemma4_moe_out");
        g4_post1 = DeviceBuffer::allocate(Tc * Hc * 4, "gemma4_post1");
        g4_post2 = DeviceBuffer::allocate(Tc * Hc * 4, "gemma4_post2");
        g4_norm = DeviceBuffer::allocate(Tc * Hc * 4, "gemma4_norm");
        g4_gate_buf = DeviceBuffer::allocate(gate_elems * 4, "gemma4_gate");
        g4_up_buf = DeviceBuffer::allocate(gate_elems * 4, "gemma4_up");
        g4_down_buf = DeviceBuffer::allocate(down_rows * Hc * 4, "gemma4_down");
        if (c.per_layer_dim > 0) {
            const std::size_t ple_elems =
                Tc * static_cast<std::size_t>(c.layers) *
                static_cast<std::size_t>(c.per_layer_dim);
            g4_ple_raw = DeviceBuffer::allocate(ple_elems * 4, "gemma4_ple_raw");
            g4_ple_proj = DeviceBuffer::allocate(ple_elems * 4, "gemma4_ple_proj");
            g4_ple_buf = DeviceBuffer::allocate(ple_elems * 4, "gemma4_ple_buf");
            g4_ple_gate = DeviceBuffer::allocate(
                Tc * static_cast<std::size_t>(c.per_layer_dim) * 4, "gemma4_ple_gate");
        }
        {
            const std::size_t embed_row_bytes = static_cast<std::size_t>(
                std::max<std::uint64_t>(8, meta_of(*gemma4_tok_embd).row_bytes));
            g4_embed_row = DeviceBuffer::allocate(embed_row_bytes, "gemma4_embed_row");
            g4_chain_ids_dev =
                DeviceBuffer::allocate(64 * sizeof(std::int32_t), "gemma4_chain_ids");
            g4_chain_ids_pin = PinnedBuffer::allocate(64 * sizeof(std::int32_t), 0);
        }
        std::uint64_t workspace_bytes =
            x_buf.bytes() + logits_buf.bytes() + g4_q.bytes() + g4_k.bytes() + g4_v.bytes() +
            g4_attn_out.bytes() + g4_proj.bytes() + g4_dense_out.bytes() + g4_moe_out.bytes() +
            g4_post1.bytes() + g4_post2.bytes() + g4_norm.bytes() + g4_gate_buf.bytes() +
            g4_up_buf.bytes() + g4_down_buf.bytes() + g4_ple_raw.bytes() +
            g4_ple_proj.bytes() + g4_ple_buf.bytes() + g4_ple_gate.bytes() +
            g4_embed_row.bytes() + g4_chain_ids_dev.bytes() + row_src.bytes();
        if (c.moe) {
            g4_router_in = DeviceBuffer::allocate(Tc * Hc * 4, "gemma4_router_in");
            g4_router_logits = DeviceBuffer::allocate(
                Tc * static_cast<std::size_t>(c.expert_count) * 4, "gemma4_router_logits");
            const std::size_t rb = std::max<std::size_t>(routes, 1) * 4;
            g4_route_ids_dev = DeviceBuffer::allocate(rb, "gemma4_route_ids");
            g4_route_weights_dev = DeviceBuffer::allocate(rb, "gemma4_route_weights");
            g4_group_ids_dev = DeviceBuffer::allocate(rb, "gemma4_group_ids");
            g4_group_weights_dev = DeviceBuffer::allocate(rb, "gemma4_group_weights");
            g4_token_routes_dev = DeviceBuffer::allocate(rb, "gemma4_token_routes");
            g4_route_ids_pin = PinnedBuffer::allocate(rb, 0);
            g4_route_weights_pin = PinnedBuffer::allocate(rb, 0);
            g4_group_ids_pin = PinnedBuffer::allocate(rb, 0);
            g4_group_weights_pin = PinnedBuffer::allocate(rb, 0);
            g4_token_routes_pin = PinnedBuffer::allocate(rb, 0);
            workspace_bytes += g4_router_in.bytes() + g4_router_logits.bytes() +
                               g4_route_ids_dev.bytes() + g4_route_weights_dev.bytes() +
                               g4_group_ids_dev.bytes() + g4_group_weights_dev.bytes() +
                               g4_token_routes_dev.bytes();
            if (!std::getenv("ROCMINFER_RDNA2_NO_GROUPED_MOE") &&
                !std::getenv("ROCMINFER_RDNA2_NO_FUSED_MOE")) {
                configure_grouped_moe(routes);
                workspace_bytes += std::size_t(kMoeMetaRing) * kMoeMetaSlotBytes +
                                   moe_route_dev.bytes();
                if (!std::getenv("ROCMINFER_RDNA2_NO_DEV_ROUTE")) {
                    configure_device_moe(c.layers, c.expert_count, c.top_k,
                                         static_cast<int>(routes));
                    workspace_bytes += moe_slot_table_dev.bytes() + moe_job_wg_dev.bytes() +
                                       moe_job_wu_dev.bytes() + moe_job_wd_dev.bytes() +
                                       moe_job_w_dev.bytes() + moe_dev_counts_dev.bytes() +
                                       moe_dev_offsets_dev.bytes() +
                                       moe_dev_token_routes_dev.bytes() +
                                       moe_dev_row_ids_dev.bytes();
                }
                std::vector<float> scales(
                    static_cast<std::size_t>(c.layers) * static_cast<std::size_t>(E), 1.0f);
                for (int l = 0; l < c.layers; ++l) {
                    const auto& w = gemma4_layers[static_cast<std::size_t>(l)];
                    for (int e = 0; e < E && static_cast<std::size_t>(e) < w.expert_scale.size();
                         ++e)
                        scales[static_cast<std::size_t>(l) * std::size_t(E) +
                               static_cast<std::size_t>(e)] = w.expert_scale[static_cast<std::size_t>(e)];
                }
                upload_vector_f32(scales, g4_expert_scale_dev, "gemma4_expert_scale");
                workspace_bytes += g4_expert_scale_dev.bytes();
            }
        }
        if ((kernel_policy_.dense_a8_dot4 || kernel_policy_.moe_a8_dot4) &&
            std::getenv("ROCMINFER_RDNA2_NO_DENSE_A8") == nullptr) {
            const int dense_k = std::max({c.hidden, c.inter, static_cast<int>(q_dim_max)});
            const int gate_rows = std::max<int>(1, static_cast<int>(routes));
            const int gate_k = std::max<int>(32, c.moe ? c.expert_ff : 32);
            configure_quant_i8(static_cast<int>(Tc), dense_k, gate_rows, gate_k);
            workspace_bytes += i8_xq_dev.bytes() + i8_sx_dev.bytes() + i8_sumq_dev.bytes() +
                               i8_xq2_dev.bytes() + i8_sx2_dev.bytes() +
                               i8_sumq2_dev.bytes() + i8_gate_xq_dev.bytes() +
                               i8_gate_sx_dev.bytes() + i8_gate_sumq_dev.bytes() +
                               i8_gate_xq2_dev.bytes() + i8_gate_sx2_dev.bytes() +
                               i8_gate_sumq2_dev.bytes();
        }
        kv_bytes_total = kv_bytes;
        workspace_bytes_total = workspace_bytes;
        stream.synchronize();

        cache->pin_tensor(*gemma4_output);
        if (c.per_layer_dim > 0) {
            cache->pin_tensor(*gemma4_ple_model_proj);
            for (auto& w : gemma4_layers) {
                cache->pin_tensor(*w.ple_inp_gate);
                cache->pin_tensor(*w.ple_proj);
            }
        }
        for (auto& w : gemma4_layers) {
            cache->pin_tensor(*w.attn_q);
            cache->pin_tensor(*w.attn_k);
            if (w.attn_v) cache->pin_tensor(*w.attn_v);
            cache->pin_tensor(*w.attn_output);
            cache->pin_tensor(*w.ffn_gate);
            cache->pin_tensor(*w.ffn_up);
            cache->pin_tensor(*w.ffn_down);
            if (c.moe) cache->pin_tensor(*w.ffn_gate_inp);
        }
        g4_chain_enabled = c.per_layer_dim == 0 && gemma4_tok_embd != nullptr &&
                           cache->pinned_tensor_ptr(*gemma4_tok_embd) != nullptr;
        if (c.moe) {
            std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(c.layers));
            for (int l = 0; l < c.layers; ++l) {
                auto& w = gemma4_layers[static_cast<std::size_t>(l)];
                specs[static_cast<std::size_t>(l)] = {
                    c.expert_count, nullptr, nullptr, w.ffn_down_exps, w.ffn_gate_up_exps};
            }
            loaded_profile_ = load_route_profile(specs);
            cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                     loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
            cache->preload_all_experts_vram();
        } else {
            cache->configure_experts({}, nullptr, nullptr);
        }
}

} // namespace rocminfer
