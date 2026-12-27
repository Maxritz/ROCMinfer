#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_hy4() {
        chunk_capacity = std::max(1, std::min(chunk_capacity, 512));
        rocminfer::families::hy4::Hy4Config& c = hy4;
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
        auto opt_b = [&](const char* key, bool fallback) -> bool {
            if (!gguf.contains(key)) return fallback;
            const auto& v = gguf.value(key);
            if (v.type == artifact::GgufValueType::Bool) return v.require_bool(key);
            if (v.is_integer()) return v.require_u64(key) != 0;
            return fallback;
        };

        c.layers = static_cast<int>(req_u("hy_v4_flash.block_count"));
        c.hidden = static_cast<int>(req_u("hy_v4_flash.embedding_length"));
        c.inter = static_cast<int>(req_u("hy_v4_flash.feed_forward_length"));
        c.q_lora = static_cast<int>(req_u("hy_v4_flash.attention.q_lora_rank"));
        c.kv_lora = static_cast<int>(req_u("hy_v4_flash.attention.kv_lora_rank"));
        c.qk_dim = static_cast<int>(req_u("hy_v4_flash.attention.key_length_mla"));
        c.rope_dim = static_cast<int>(req_u("hy_v4_flash.rope.dimension_count"));
        c.qk_nope = c.qk_dim - c.rope_dim;
        c.v_dim = static_cast<int>(req_u("hy_v4_flash.attention.value_length_mla"));
        c.window = static_cast<int>(req_u("hy_v4_flash.attention.sliding_window"));
        c.rope_theta = static_cast<float>(opt_f("hy_v4_flash.rope.freq_base", 10000000.0));
        c.rope_theta_swa = static_cast<float>(opt_f("hy_v4_flash.rope.freq_base_swa", 10000.0));
        c.eps = static_cast<float>(req_f("hy_v4_flash.attention.layer_norm_rms_epsilon"));
        c.dense_layers = static_cast<int>(opt_u("hy_v4_flash.leading_dense_block_count", 0));
        c.experts = static_cast<int>(opt_u("hy_v4_flash.expert_count", 0));
        c.top_k = static_cast<int>(opt_u("hy_v4_flash.expert_used_count", 0));
        c.top_k = moe_topk_override(c.top_k);
        c.expert_ff = static_cast<int>(opt_u("hy_v4_flash.expert_feed_forward_length", 0));
        c.shared_count = static_cast<int>(opt_u("hy_v4_flash.expert_shared_count", 1));
        c.expert_lat = static_cast<int>(opt_u("hy_v4_flash.expert_latent_length", 0));
        c.routed_scale = static_cast<float>(opt_f("hy_v4_flash.expert_weights_scale", 1.0));
        c.hc_streams = static_cast<int>(opt_u("hy_v4_flash.hyper_connection.count", 4));
        c.hc_eps = static_cast<float>(opt_f("hy_v4_flash.hyper_connection.epsilon", 1e-6));
        c.hc_mag = static_cast<float>(opt_f("hy_v4_flash.hyper_connection.magnitude", 2.0));
        c.idx_heads = static_cast<int>(opt_u("hy_v4_flash.attention.indexer.head_count", 0));
        c.idx_dim = static_cast<int>(opt_u("hy_v4_flash.attention.indexer.key_length", 0));
        c.idx_topk = static_cast<int>(opt_u("hy_v4_flash.attention.indexer.top_k", 0));
        c.kpool = static_cast<int>(opt_u("hy_v4_flash.attention.indexer.kpool", 0));
        c.select_tail = opt_b("hy_v4_flash.attention.indexer.kpool_select_tail", true);

        c.heads.assign(static_cast<std::size_t>(c.layers), 0);
        {
            const auto& hv = gguf.value("hy_v4_flash.attention.head_count");
            if (hv.type == artifact::GgufValueType::Array) {
                const auto& ints = hv.require_ints("hy_v4_flash.attention.head_count");
                if (static_cast<int>(ints.size()) < c.layers)
                    throw std::runtime_error("hy4: attention.head_count shorter than layers");
                for (int l = 0; l < c.layers; ++l)
                    c.heads[static_cast<std::size_t>(l)] =
                        static_cast<int>(ints[static_cast<std::size_t>(l)]);
            } else if (hv.is_integer()) {
                const int n = static_cast<int>(hv.require_u64("hy_v4_flash.attention.head_count"));
                std::fill(c.heads.begin(), c.heads.end(), n);
            } else {
                throw std::runtime_error("hy4: invalid attention.head_count");
            }
        }
        c.swa.assign(static_cast<std::size_t>(c.layers), 0);
        {
            const auto& pv =
                gguf.value("hy_v4_flash.attention.sliding_window_pattern");
            if (pv.type != artifact::GgufValueType::Array ||
                static_cast<int>(pv.array_size()) < c.layers)
                throw std::runtime_error("hy4: invalid sliding_window_pattern");
            if (!pv.bools.empty()) {
                for (int l = 0; l < c.layers; ++l)
                    c.swa[static_cast<std::size_t>(l)] =
                        pv.bools[static_cast<std::size_t>(l)] ? 1 : 0;
            } else if (!pv.ints.empty()) {
                for (int l = 0; l < c.layers; ++l)
                    c.swa[static_cast<std::size_t>(l)] =
                        pv.ints[static_cast<std::size_t>(l)] != 0 ? 1 : 0;
            } else {
                throw std::runtime_error("hy4: empty sliding_window_pattern");
            }
        }
        c.swiglu_limits.assign(static_cast<std::size_t>(c.layers), 10.0f);
        if (gguf.contains("hy_v4_flash.swiglu_clamp_exp")) {
            const auto& v = gguf.value("hy_v4_flash.swiglu_clamp_exp");
            if (v.type == artifact::GgufValueType::Array) {
                if (v.array_size() == 1) {
                    const float lim = !v.floats.empty()
                                          ? static_cast<float>(v.floats[0])
                                          : static_cast<float>(v.ints[0]);
                    std::fill(c.swiglu_limits.begin(), c.swiglu_limits.end(), lim);
                } else if (static_cast<int>(v.array_size()) >= c.layers) {
                    for (int l = 0; l < c.layers; ++l)
                        c.swiglu_limits[static_cast<std::size_t>(l)] =
                            !v.floats.empty()
                                ? static_cast<float>(v.floats[static_cast<std::size_t>(l)])
                                : static_cast<float>(v.ints[static_cast<std::size_t>(l)]);
                } else {
                    throw std::runtime_error("hy4: invalid swiglu_clamp_exp");
                }
            } else if (v.is_float()) {
                const float lim =
                    static_cast<float>(v.require_f64("hy_v4_flash.swiglu_clamp_exp"));
                std::fill(c.swiglu_limits.begin(), c.swiglu_limits.end(), lim);
            } else if (v.is_integer()) {
                const float lim = static_cast<float>(
                    v.require_u64("hy_v4_flash.swiglu_clamp_exp"));
                std::fill(c.swiglu_limits.begin(), c.swiglu_limits.end(), lim);
            }
        }

        // Engram metadata.
        c.engram_layers.clear();
        if (gguf.contains("hy_v4_flash.ple.layers")) {
            const auto& pv = gguf.value("hy_v4_flash.ple.layers");
            if (pv.type == artifact::GgufValueType::Array) {
                const auto& ints = pv.require_ints("hy_v4_flash.ple.layers");
                for (std::uint64_t v : ints) {
                    const int l = static_cast<int>(v);
                    if (l < 0 || l >= c.layers)
                        throw std::runtime_error("hy4: engram layer out of range");
                    c.engram_layers.push_back(l);
                }
            } else {
                throw std::runtime_error("hy4: invalid ple.layers");
            }
        }
        if (!c.engram_layers.empty()) {
            c.engram_ngram = static_cast<int>(req_u("hy_v4_flash.ple.ngram_size"));
            c.engram_heads_per_ngram =
                static_cast<int>(req_u("hy_v4_flash.ple.heads_per_ngram"));
            c.engram_head_dim = static_cast<int>(
                req_u("hy_v4_flash.embedding_length_per_layer_input"));
            if (c.engram_ngram < 2 || c.engram_ngram > 16 ||
                c.engram_heads_per_ngram <= 0 || c.engram_head_dim <= 0)
                throw std::runtime_error("hy4: invalid Engram geometry");
            c.engram_cols = (c.engram_ngram - 1) * c.engram_heads_per_ngram;
            auto read_u64_array = [&](const char* key, std::size_t expect)
                -> std::vector<std::uint64_t> {
                const auto& ints = gguf.value(key).require_ints(key);
                if (ints.size() != expect)
                    throw std::runtime_error(std::string("hy4: invalid ") + key + " size");
                std::vector<std::uint64_t> out;
                out.reserve(ints.size());
                for (std::uint64_t v : ints) {
                    if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                        throw std::runtime_error(std::string("hy4: negative ") + key);
                    out.push_back(v);
                }
                return out;
            };
            const std::size_t ne = c.engram_layers.size();
            c.engram_multipliers = read_u64_array("hy_v4_flash.ple.layer_multipliers",
                                                  ne * static_cast<std::size_t>(c.engram_ngram));
            c.engram_offsets = read_u64_array("hy_v4_flash.ple.head_offsets",
                                              ne * static_cast<std::size_t>(c.engram_cols));
            c.engram_vocab_sizes = read_u64_array("hy_v4_flash.ple.head_vocab_sizes",
                                                  ne * static_cast<std::size_t>(c.engram_cols));
            const auto& tm = gguf.value("hy_v4_flash.engram.token_map")
                                 .require_ints("hy_v4_flash.engram.token_map");
            c.engram_token_map.resize(tm.size());
            for (std::size_t i = 0; i < tm.size(); ++i)
                c.engram_token_map[i] =
                    static_cast<int>(static_cast<std::uint32_t>(tm[i]));
        }

        const int abs_dim = c.kv_lora + c.rope_dim;
        bool any_sparse = false;
        for (int l = 0; l < c.layers; ++l)
            if (!c.swa[static_cast<std::size_t>(l)]) any_sparse = true;
        if (c.layers <= 0 || c.hidden <= 0 || c.inter <= 0 || c.hc_streams <= 0 ||
            c.hc_streams > 8 || c.q_lora <= 0 || c.kv_lora <= 0 || c.qk_dim <= 0 ||
            c.rope_dim <= 0 || (c.rope_dim & 1) != 0 || c.qk_nope <= 0 || c.v_dim <= 0 ||
            c.window <= 0 || c.dense_layers < 0 || c.dense_layers > c.layers ||
            abs_dim > 640 || c.kv_lora > 640)
            throw std::runtime_error("hy4: unsupported geometry");
        for (int l = 0; l < c.layers; ++l)
            if (c.heads[static_cast<std::size_t>(l)] <= 0)
                throw std::runtime_error("hy4: invalid per-layer head count");
        if (any_sparse) {
            if (c.idx_heads <= 0 || c.idx_dim <= 0 || c.idx_topk <= 0 || c.kpool <= 0 ||
                c.idx_dim > 512 || c.rope_dim > c.idx_dim || c.idx_topk < c.kpool)
                throw std::runtime_error("hy4: unsupported indexer geometry");
            if (c.idx_topk % c.kpool != 0)
                throw std::runtime_error("hy4: indexer top_k must be a multiple of kpool");
            c.n_picks = c.idx_topk / c.kpool - (c.select_tail ? 1 : 0);
            if (c.n_picks <= 0) throw std::runtime_error("hy4: empty indexer picks");
        }
        const bool has_moe_part = c.layers > c.dense_layers;
        if (has_moe_part) {
            if (c.experts <= 0 || c.experts > 512 || c.top_k <= 0 || c.top_k > c.experts ||
                c.top_k > 32 || c.expert_ff <= 0 || c.expert_lat <= 0 || c.shared_count != 1)
                throw std::runtime_error("hy4: unsupported MoE geometry");
        }
        if (c.engram_cols > 0 && c.idx_dim > 0) {
            // Engram and indexer are independent; nothing to do.
        }
        if (!c.engram_layers.empty() && !gguf.has_tensor("per_layer_token_embd.weight"))
            throw std::runtime_error("hy4: missing per_layer_token_embd.weight");

        hy4_tok_embd = &tensor("token_embd.weight");
        if (hy4_tok_embd->dims.size() != 2 ||
            hy4_tok_embd->dims[0] != static_cast<std::uint64_t>(c.hidden))
            throw std::runtime_error("hy4: token_embd shape mismatch");
        c.vocab = static_cast<int>(hy4_tok_embd->dims[1]);
        hy4_output = gguf.has_tensor("output.weight") ? &tensor("output.weight")
                                                      : hy4_tok_embd;
        if (hy4_output->dims.size() != 2 ||
            hy4_output->dims[0] != static_cast<std::uint64_t>(c.hidden) ||
            hy4_output->dims[1] != static_cast<std::uint64_t>(c.vocab))
            throw std::runtime_error("hy4: output shape mismatch");

        auto check_flat = [&](const GgufTensor& t, std::uint64_t n) {
            if (t.numel != n)
                throw std::runtime_error("hy4: vector '" + t.name + "' length mismatch");
        };
        auto check_mat = [&](const GgufTensor& t, std::uint64_t k, std::uint64_t rows) {
            if (t.dims.size() != 2 || t.dims[0] != k || t.dims[1] != rows)
                throw std::runtime_error("hy4: matrix '" + t.name + "' shape mismatch");
        };
        auto check_experts = [&](const GgufTensor& t, std::uint64_t k, std::uint64_t rows,
                                 std::uint64_t e) {
            if (t.dims.empty() || t.dims[0] != k)
                throw std::runtime_error("hy4: expert tensor '" + t.name + "' shape mismatch");
            if (t.dims.size() == 3) {
                if (t.dims[1] != rows || t.dims[2] != e)
                    throw std::runtime_error("hy4: expert tensor '" + t.name +
                                             "' shape mismatch");
            } else if (t.dims.size() == 2) {
                if (t.dims[1] != rows * e)
                    throw std::runtime_error("hy4: expert tensor '" + t.name +
                                             "' shape mismatch");
            } else {
                throw std::runtime_error("hy4: expert tensor '" + t.name + "' rank mismatch");
            }
        };
        const std::uint64_t H = static_cast<std::uint64_t>(c.hidden);
        const std::uint64_t S = static_cast<std::uint64_t>(c.hc_streams);
        const std::uint64_t W = S * H;
        const std::uint64_t abs_d = static_cast<std::uint64_t>(abs_dim);
        copy_tensor_f32_to_device(tensor("output_norm.weight"), hy4_output_norm_dev);
        hy4_output_hc_fn = &tensor("output_hc_fn.weight");
        check_mat(*hy4_output_hc_fn, W, S);
        {
            const auto base1 = read_tensor_f32_host(tensor("output_hc_base.weight"));
            if (base1.size() != S)
                throw std::runtime_error("hy4: output_hc_base shape mismatch");
            std::vector<float> base2(static_cast<std::size_t>(2 * S), 0.0f);
            std::memcpy(base2.data(), base1.data(), S * sizeof(float));
            upload_vector_f32(base2, hy4_hc_head_base_dev, "hy4_output_hc_base");
            const auto scale1 = read_tensor_f32_host(tensor("output_hc_scale.weight"));
            if (scale1.size() != 1)
                throw std::runtime_error("hy4: output_hc_scale shape mismatch");
            std::vector<float> scale2 = {scale1[0], 0.0f};
            upload_vector_f32(scale2, hy4_hc_head_scale_dev, "hy4_output_hc_scale");
        }

        if (!c.engram_layers.empty()) {
            hy4_engram_table = &tensor("per_layer_token_embd.weight");
            const auto& et = *hy4_engram_table;
            if (et.dims.size() != 2 ||
                et.dims[0] != static_cast<std::uint64_t>(c.engram_head_dim))
                throw std::runtime_error("hy4: Engram table layout mismatch");
            const std::uint64_t rows = et.dims[1];
            if (c.engram_token_map.size() != static_cast<std::size_t>(c.vocab))
                throw std::runtime_error("hy4: Engram token map size mismatch");
            const int pad_token_id = static_cast<int>(req_u("hy_v4_flash.engram.pad_token_id"));
            if (pad_token_id < 0 || pad_token_id >= c.vocab)
                throw std::runtime_error("hy4: Engram pad token out of range");
            c.engram_pad_id = c.engram_token_map[static_cast<std::size_t>(pad_token_id)];
            if (c.engram_pad_id < 0)
                throw std::runtime_error("hy4: Engram pad token maps to dead id");
            for (std::size_t i = 0; i < c.engram_vocab_sizes.size(); ++i) {
                if (c.engram_vocab_sizes[i] == 0 ||
                    c.engram_offsets[i] + c.engram_vocab_sizes[i] > rows)
                    throw std::runtime_error("hy4: Engram head exceeds table");
            }
        }

        auto upload_freq = [&](float theta, DeviceBuffer& dst, const char* name) {
            const int half = c.rope_dim / 2;
            std::vector<float> inv(static_cast<std::size_t>(half));
            for (int i = 0; i < half; ++i)
                inv[static_cast<std::size_t>(i)] = static_cast<float>(
                    1.0 / std::pow(double(theta), 2.0 * double(i) / double(c.rope_dim)));
            upload_vector_f32(inv, dst, name);
        };
        upload_freq(c.rope_theta_swa, hy4_freq_swa_dev, "hy4_freq_swa");
        upload_freq(c.rope_theta, hy4_freq_sparse_dev, "hy4_freq_sparse");
        {
            std::vector<float> ones(static_cast<std::size_t>(W), 1.0f);
            upload_vector_f32(ones, hy4_ones_flat_dev, "hy4_ones_flat");
        }

        const std::uint64_t EF = static_cast<std::uint64_t>(c.expert_ff);
        const std::uint64_t ELAT = static_cast<std::uint64_t>(c.expert_lat);
        const std::uint64_t E = static_cast<std::uint64_t>(c.experts);
        const std::uint64_t idx_cols = static_cast<std::uint64_t>(c.engram_cols);
        const std::uint64_t enghd = static_cast<std::uint64_t>(c.engram_head_dim);
        const int ring = ((c.window + chunk_capacity + 255) / 256) * 256;
        hy4_layers.resize(static_cast<std::size_t>(c.layers));
        std::uint64_t kv_bytes = 0;
        std::uint64_t idx_state_bytes = 0;
        int max_heads = 0;
        int max_shared_ff = 0;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::hy4::Hy4Layer& w = hy4_layers[static_cast<std::size_t>(l)];
            w.swa = c.swa[static_cast<std::size_t>(l)] != 0;
            w.heads = c.heads[static_cast<std::size_t>(l)];
            max_heads = std::max(max_heads, w.heads);
            const std::uint64_t nh = static_cast<std::uint64_t>(w.heads);
            const std::uint64_t qd = nh * static_cast<std::uint64_t>(c.qk_dim);
            const std::uint64_t vd = nh * static_cast<std::uint64_t>(c.v_dim);

            w.attn_norm_dev = DeviceBuffer();
            copy_tensor_f32_to_device(tensor(p + "attn_norm.weight"), w.attn_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "post_attention_norm.weight"),
                                      w.post_attn_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "ffn_norm.weight"), w.ffn_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "post_ffw_norm.weight"), w.post_ffw_norm_dev);
            w.hc_attn_fn = &tensor(p + "hc_attn_fn.weight");
            w.hc_ffn_fn = &tensor(p + "hc_ffn_fn.weight");
            check_mat(*w.hc_attn_fn, W, 2 * S);
            check_mat(*w.hc_ffn_fn, W, 2 * S);
            copy_tensor_f32_to_device(tensor(p + "hc_attn_base.weight"), w.hc_attn_base_dev);
            copy_tensor_f32_to_device(tensor(p + "hc_attn_scale.weight"), w.hc_attn_scale_dev);
            copy_tensor_f32_to_device(tensor(p + "hc_ffn_base.weight"), w.hc_ffn_base_dev);
            copy_tensor_f32_to_device(tensor(p + "hc_ffn_scale.weight"), w.hc_ffn_scale_dev);
            check_flat(tensor(p + "hc_attn_base.weight"), 2 * S);
            check_flat(tensor(p + "hc_attn_scale.weight"), 2);
            check_flat(tensor(p + "hc_ffn_base.weight"), 2 * S);
            check_flat(tensor(p + "hc_ffn_scale.weight"), 2);

            w.attn_q_a = &tensor(p + "attn_q_a.weight");
            w.attn_q_b = &tensor(p + "attn_q_b.weight");
            w.attn_kv_a_mqa = &tensor(p + "attn_kv_a_mqa.weight");
            w.attn_k_b = &tensor(p + "attn_k_b.weight");
            w.attn_v_b = &tensor(p + "attn_v_b.weight");
            w.attn_gate = &tensor(p + "attn_gate.weight");
            w.attn_output = &tensor(p + "attn_output.weight");
            w.attn_sinks = &tensor(p + "attn_sinks.weight");
            check_mat(*w.attn_q_a, H, static_cast<std::uint64_t>(c.q_lora));
            check_mat(*w.attn_q_b, static_cast<std::uint64_t>(c.q_lora), qd);
            check_mat(*w.attn_kv_a_mqa, H, abs_d);
            check_experts(*w.attn_k_b, static_cast<std::uint64_t>(c.qk_nope),
                          static_cast<std::uint64_t>(c.kv_lora), nh);
            check_experts(*w.attn_v_b, static_cast<std::uint64_t>(c.kv_lora),
                          static_cast<std::uint64_t>(c.v_dim), nh);
            check_mat(*w.attn_gate, H, vd);
            check_mat(*w.attn_output, vd, H);
            check_flat(*w.attn_sinks, nh);
            copy_tensor_f32_to_device(tensor(p + "attn_q_a_norm.weight"), w.q_a_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_kv_a_norm.weight"), w.kv_a_norm_dev);
            copy_tensor_f32_to_device(*w.attn_sinks, w.sinks_dev);
            check_flat(tensor(p + "attn_q_a_norm.weight"),
                       static_cast<std::uint64_t>(c.q_lora));
            check_flat(tensor(p + "attn_kv_a_norm.weight"),
                       static_cast<std::uint64_t>(c.kv_lora));
            if (w.swa) {
                if (w.heads != static_cast<int>(nh))
                    throw std::runtime_error("hy4: invalid layer heads");
            } else {
                w.idx_q_b = &tensor(p + "indexer.attn_q_b.weight");
                w.idx_k = &tensor(p + "indexer.attn_k.weight");
                w.idx_proj = &tensor(p + "indexer.proj.weight");
                w.idx_comp_value = &tensor(p + "indexer_compressor_value.weight");
                w.idx_comp_gate = &tensor(p + "indexer_compressor_gate.weight");
                const std::uint64_t ih = static_cast<std::uint64_t>(c.idx_heads);
                const std::uint64_t idim = static_cast<std::uint64_t>(c.idx_dim);
                check_mat(*w.idx_q_b, static_cast<std::uint64_t>(c.q_lora), ih * idim);
                check_mat(*w.idx_k, H, idim);
                check_mat(*w.idx_proj, H, ih);
                check_mat(*w.idx_comp_value, idim, idim);
                check_mat(*w.idx_comp_gate, idim, idim);
                check_flat(tensor(p + "indexer_compressor_ape.weight"),
                           static_cast<std::uint64_t>(c.kpool) * idim);
                check_flat(tensor(p + "indexer.k_norm.weight"), idim);
                check_flat(tensor(p + "indexer_compressor_norm.weight"), idim);
                copy_tensor_f32_to_device(tensor(p + "indexer.k_norm.weight"),
                                          w.idx_k_norm_dev);
                copy_tensor_f32_to_device(tensor(p + "indexer_compressor_norm.weight"),
                                          w.idx_comp_norm_dev);
                copy_tensor_f32_to_device(tensor(p + "indexer_compressor_ape.weight"),
                                          w.idx_comp_ape_dev);
                const std::uint64_t pool_rows =
                    static_cast<std::uint64_t>(max_context / c.kpool + 2);
                w.idx_pooled = DeviceBuffer::allocate(pool_rows * idim * 4ull,
                                                      "hy4_indexer_pooled");
                w.idx_pooled.zero(stream);
                w.idx_tail_iv =
                    DeviceBuffer::allocate(static_cast<std::uint64_t>(c.kpool) * idim * 4ull,
                                           "hy4_indexer_tail_iv");
                w.idx_tail_ig =
                    DeviceBuffer::allocate(static_cast<std::uint64_t>(c.kpool) * idim * 4ull,
                                           "hy4_indexer_tail_ig");
                w.idx_tail_iv.zero(stream);
                w.idx_tail_ig.zero(stream);
                idx_state_bytes += w.idx_pooled.bytes() + w.idx_tail_iv.bytes() +
                                   w.idx_tail_ig.bytes();
            }
            auto en_it = std::find(c.engram_layers.begin(), c.engram_layers.end(), l);
            if (en_it != c.engram_layers.end()) {
                w.engram_module = static_cast<int>(en_it - c.engram_layers.begin());
                w.engram_kv = &tensor(p + "engram_kv.weight");
                check_mat(*w.engram_kv,
                          idx_cols * enghd, (S + 1) * H);
                copy_tensor_f32_to_device(tensor(p + "engram_kv_b.weight"),
                                          w.engram_kv_b_dev);
                copy_tensor_f32_to_device(tensor(p + "engram_gate.weight"),
                                          w.engram_gate_dev);
                copy_tensor_f32_to_device(tensor(p + "engram_lookup_norm.weight"),
                                          w.engram_lookup_norm_dev);
                copy_tensor_f32_to_device(tensor(p + "engram_pre_gamma.weight"),
                                          w.engram_pre_gamma_dev);
                copy_tensor_f32_to_device(tensor(p + "engram_hc_scale.weight"),
                                          w.engram_hc_scale_dev);
                check_flat(tensor(p + "engram_kv_b.weight"), (S + 1) * H);
                check_flat(tensor(p + "engram_gate.weight"), S * H);
                check_flat(tensor(p + "engram_lookup_norm.weight"), idx_cols * enghd);
                check_flat(tensor(p + "engram_pre_gamma.weight"), H);
                check_flat(tensor(p + "engram_hc_scale.weight"), S * H);
            }
            if (l < c.dense_layers) {
                w.ffn_gate = &tensor(p + "ffn_gate.weight");
                w.ffn_up = &tensor(p + "ffn_up.weight");
                w.ffn_down = &tensor(p + "ffn_down.weight");
                check_mat(*w.ffn_gate, H, static_cast<std::uint64_t>(c.inter));
                check_mat(*w.ffn_up, H, static_cast<std::uint64_t>(c.inter));
                check_mat(*w.ffn_down, static_cast<std::uint64_t>(c.inter), H);
            } else {
                w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
                w.ffn_routed_down = &tensor(p + "ffn_routed_down.weight");
                w.ffn_routed_up = &tensor(p + "ffn_routed_up.weight");
                w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
                w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
                w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
                w.ffn_gate_shexp = &tensor(p + "ffn_gate_shexp.weight");
                w.ffn_up_shexp = &tensor(p + "ffn_up_shexp.weight");
                w.ffn_down_shexp = &tensor(p + "ffn_down_shexp.weight");
                check_mat(*w.ffn_gate_inp, H, E);
                check_mat(*w.ffn_routed_down, H, ELAT);
                check_mat(*w.ffn_routed_up, ELAT, H);
                check_experts(*w.ffn_gate_exps, ELAT, EF, E);
                check_experts(*w.ffn_up_exps, ELAT, EF, E);
                check_experts(*w.ffn_down_exps, EF, ELAT, E);
                if (w.ffn_gate_shexp->dims.size() != 2 ||
                    w.ffn_gate_shexp->dims[0] != H)
                    throw std::runtime_error("hy4: shared expert gate shape mismatch");
                const int sf = static_cast<int>(w.ffn_gate_shexp->dims[1]);
                if (sf <= 0 || w.ffn_up_shexp->dims.size() != 2 ||
                    w.ffn_up_shexp->dims[0] != H || w.ffn_up_shexp->dims[1] != std::uint64_t(sf) ||
                    w.ffn_down_shexp->dims.size() != 2 ||
                    w.ffn_down_shexp->dims[0] != std::uint64_t(sf) ||
                    w.ffn_down_shexp->dims[1] != H)
                    throw std::runtime_error("hy4: shared expert shape mismatch");
                w.shared_ff = sf;
                max_shared_ff = std::max(max_shared_ff, sf);
                if (gguf.has_tensor(p + "exp_probs_b.bias")) {
                    w.router_bias = &tensor(p + "exp_probs_b.bias");
                    check_flat(*w.router_bias, E);
                    copy_tensor_f32_to_device(*w.router_bias, w.router_bias_dev);
                } else {
                    std::vector<float> zeros(static_cast<std::size_t>(E), 0.0f);
                    upload_vector_f32(zeros, w.router_bias_dev, "hy4_router_bias");
                }
                const TensorMeta gm = meta_of(*w.ffn_gate_exps);
                const TensorMeta um = meta_of(*w.ffn_up_exps);
                const TensorMeta dm = meta_of(*w.ffn_down_exps);
                w.gate_slice_bytes = EF * gm.row_bytes;
                w.up_slice_bytes = EF * um.row_bytes;
                w.down_slice_bytes = ELAT * dm.row_bytes;
            }
            const int rows = w.swa ? std::min(max_context, ring) : max_context;
            if (!w.swa && kv_host_env) {
                const std::size_t elems =
                    static_cast<std::size_t>(max_context) * static_cast<std::size_t>(abs_dim);
                try {
                    w.host_kv.reset(new std::uint16_t[elems]);
                } catch (const std::bad_alloc&) {
                    throw std::runtime_error(
                        "hy4: cannot allocate host KV (" + std::to_string(elems * 2ull >> 20) +
                        " MiB)");
                }
                w.cache_rows = 0;
            } else {
                const std::size_t kvb =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(abs_dim) * 2ull;
                w.k_cache = DeviceBuffer::allocate(kvb, "hy4_kv_cache");
                w.k_cache.zero(stream);
                w.cache_rows = (w.swa && rows < max_context) ? rows : 0;
                kv_bytes += kvb;
            }
        }
        c.shared_ff = max_shared_ff;
        hy4_max_heads = max_heads;
        hy4_max_inter = std::max(c.inter, c.shared_ff);

        const std::size_t Tc = static_cast<std::size_t>(std::max(chunk_capacity, 8));
        const std::size_t Hs = static_cast<std::size_t>(c.hidden);
        const std::size_t Ss = static_cast<std::size_t>(c.hc_streams);
        const std::size_t Ws = Hs * Ss;
        const std::size_t MH = static_cast<std::size_t>(hy4_max_heads);
        const std::size_t abss = static_cast<std::size_t>(abs_dim);
        const std::size_t kls = static_cast<std::size_t>(c.kv_lora);
        const std::size_t qks = static_cast<std::size_t>(c.qk_dim);
        const std::size_t qns = static_cast<std::size_t>(c.qk_nope);
        const std::size_t vds = static_cast<std::size_t>(c.v_dim);
        const std::size_t is = static_cast<std::size_t>(c.inter);
        const std::size_t mis = static_cast<std::size_t>(hy4_max_inter);
        const std::size_t efs = static_cast<std::size_t>(std::max(1, c.expert_ff));
        const std::size_t els = static_cast<std::size_t>(std::max(1, c.expert_lat));
        const std::size_t route_n =
            has_moe_part ? Tc * static_cast<std::size_t>(c.top_k) : 1;
        const std::size_t experts_n = static_cast<std::size_t>(std::max(1, c.experts));
        x_buf = DeviceBuffer::allocate(Tc * Hs * 4, "x_f32");
        logits_buf =
            DeviceBuffer::allocate(std::size_t(8) * static_cast<std::size_t>(c.vocab) * 4,
                                   "logits_f32");
        hy4_h = DeviceBuffer::allocate(Tc * Ws * 4, "hy4_h");
        hy4_stream_norm = DeviceBuffer::allocate(Tc * Ws * 4, "hy4_stream_norm");
        hy4_mix = DeviceBuffer::allocate(Tc * 2 * Ss * 4, "hy4_mix");
        hy4_pre = DeviceBuffer::allocate(Tc * Ss * 4, "hy4_pre");
        hy4_post = DeviceBuffer::allocate(Tc * Ss * 4, "hy4_post");
        hy4_cur = DeviceBuffer::allocate(Tc * Hs * 4, "hy4_cur");
        hy4_qr = DeviceBuffer::allocate(
            Tc * static_cast<std::size_t>(c.q_lora) * 4, "hy4_qr");
        hy4_q = DeviceBuffer::allocate(Tc * MH * qks * 4, "hy4_q");
        hy4_qn = DeviceBuffer::allocate(MH * Tc * qns * 4, "hy4_qn");
        hy4_qabs = DeviceBuffer::allocate(Tc * MH * abss * 4, "hy4_qabs");
        hy4_kv = DeviceBuffer::allocate(Tc * abss * 4, "hy4_kv");
        hy4_latent = DeviceBuffer::allocate(Tc * MH * kls * 4, "hy4_latent");
        hy4_latent_t = DeviceBuffer::allocate(MH * Tc * kls * 4, "hy4_latent_t");
        hy4_attn = DeviceBuffer::allocate(Tc * MH * vds * 4, "hy4_attn");
        hy4_gate = DeviceBuffer::allocate(Tc * MH * vds * 4, "hy4_gate");
        hy4_proj = DeviceBuffer::allocate(Tc * Hs * 4, "hy4_proj");
        hy4_ffn_out = DeviceBuffer::allocate(Tc * Hs * 4, "hy4_ffn_out");
        hy4_moe_out = DeviceBuffer::allocate(Tc * Hs * 4, "hy4_moe_out");
        hy4_dense_gate = DeviceBuffer::allocate(Tc * mis * 4, "hy4_dense_gate");
        hy4_dense_up = DeviceBuffer::allocate(Tc * mis * 4, "hy4_dense_up");
        hy4_dense_down = DeviceBuffer::allocate(Tc * Hs * 4, "hy4_dense_down");
        hy4_expert_gate = DeviceBuffer::allocate(route_n * efs * 4, "hy4_expert_gate");
        hy4_expert_up = DeviceBuffer::allocate(route_n * efs * 4, "hy4_expert_up");
        hy4_expert_down = DeviceBuffer::allocate(route_n * els * 4, "hy4_expert_down");
        hy4_moe_lat = DeviceBuffer::allocate(Tc * els * 4, "hy4_moe_lat");
        hy4_routed_in = DeviceBuffer::allocate(Tc * els * 4, "hy4_routed_in");
        hy4_router_logits = DeviceBuffer::allocate(Tc * experts_n * 4, "hy4_router_logits");
        std::uint64_t workspace_bytes =
            x_buf.bytes() + logits_buf.bytes() + hy4_h.bytes() + hy4_stream_norm.bytes() +
            hy4_mix.bytes() + hy4_pre.bytes() + hy4_post.bytes() + hy4_cur.bytes() +
            hy4_qr.bytes() + hy4_q.bytes() + hy4_qn.bytes() + hy4_qabs.bytes() +
            hy4_kv.bytes() + hy4_latent.bytes() + hy4_latent_t.bytes() + hy4_attn.bytes() +
            hy4_gate.bytes() + hy4_proj.bytes() + hy4_ffn_out.bytes() + hy4_moe_out.bytes() +
            hy4_dense_gate.bytes() + hy4_dense_up.bytes() + hy4_dense_down.bytes() +
            hy4_expert_gate.bytes() + hy4_expert_up.bytes() + hy4_expert_down.bytes() +
            hy4_moe_lat.bytes() + hy4_routed_in.bytes() + hy4_router_logits.bytes() +
            idx_state_bytes + row_src.bytes();
        if (has_moe_part) {
            const std::size_t rb = route_n * 4;
            hy4_route_ids_dev = DeviceBuffer::allocate(rb, "hy4_route_ids");
            hy4_route_weights_dev = DeviceBuffer::allocate(rb, "hy4_route_weights");
            hy4_group_ids_dev = DeviceBuffer::allocate(rb, "hy4_group_ids");
            hy4_group_weights_dev = DeviceBuffer::allocate(rb, "hy4_group_weights");
            hy4_route_ids_pin = PinnedBuffer::allocate(rb, 0);
            hy4_route_weights_pin = PinnedBuffer::allocate(rb, 0);
            hy4_group_ids_pin = PinnedBuffer::allocate(rb, 0);
            hy4_group_weights_pin = PinnedBuffer::allocate(rb, 0);
            workspace_bytes += hy4_route_ids_dev.bytes() + hy4_route_weights_dev.bytes() +
                               hy4_group_ids_dev.bytes() + hy4_group_weights_dev.bytes();
        }
        if (!c.engram_layers.empty()) {
            const std::size_t cols = static_cast<std::size_t>(c.engram_cols);
            const std::size_t hd = static_cast<std::size_t>(c.engram_head_dim);
            hy4_en_rows = DeviceBuffer::allocate(Tc * cols * hd * 4, "hy4_en_rows");
            hy4_en_flat = DeviceBuffer::allocate(Tc * cols * hd * 4, "hy4_en_flat");
            hy4_en_valid_dev = DeviceBuffer::allocate(Tc * cols * 4, "hy4_en_valid");
            hy4_en_kv = DeviceBuffer::allocate(Tc * (Ss + 1) * Hs * 4, "hy4_en_kv");
            hy4_en_valid_pin = PinnedBuffer::allocate(Tc * cols * 4, 0);
            workspace_bytes += hy4_en_rows.bytes() + hy4_en_flat.bytes() +
                               hy4_en_valid_dev.bytes() + hy4_en_kv.bytes();
        }
        if (any_sparse) {
            const std::size_t idim = static_cast<std::size_t>(c.idx_dim);
            const std::size_t ih = static_cast<std::size_t>(c.idx_heads);
            hy4_scores_stride =
                std::max(1, max_context / std::max(1, c.kpool) + 1);
            hy4_idx_ik = DeviceBuffer::allocate(Tc * idim * 4, "hy4_idx_ik");
            hy4_idx_iv = DeviceBuffer::allocate(Tc * idim * 4, "hy4_idx_iv");
            hy4_idx_ig = DeviceBuffer::allocate(Tc * idim * 4, "hy4_idx_ig");
            hy4_idx_iq = DeviceBuffer::allocate(Tc * ih * idim * 4, "hy4_idx_iq");
            hy4_idx_iweights = DeviceBuffer::allocate(Tc * ih * 4, "hy4_idx_iweights");
            hy4_idx_scores = DeviceBuffer::allocate(
                Tc * static_cast<std::size_t>(hy4_scores_stride) * 4, "hy4_idx_scores");
            hy4_idx_picks = DeviceBuffer::allocate(
                Tc * static_cast<std::size_t>(std::max(1, c.n_picks)) * 4, "hy4_idx_picks");
            workspace_bytes += hy4_idx_ik.bytes() + hy4_idx_iv.bytes() +
                               hy4_idx_ig.bytes() + hy4_idx_iq.bytes() +
                               hy4_idx_iweights.bytes() + hy4_idx_scores.bytes() +
                               hy4_idx_picks.bytes();
            if (kv_host_env) {
                const std::size_t picks_n =
                    static_cast<std::size_t>(std::max(1, c.n_picks));
                const std::size_t kpool_sz = static_cast<std::size_t>(c.kpool);
                const std::uint64_t stage_rows =
                    (static_cast<std::uint64_t>(picks_n) + 1) * kpool_sz +
                    static_cast<std::uint64_t>(Tc) * picks_n * kpool_sz +
                    (c.select_tail ? static_cast<std::uint64_t>(Tc) * kpool_sz : 0);
                if (stage_rows > (1ull << 31) / (abs_dim * 2))
                    throw std::runtime_error("hy4: host KV staging too large");
                hy4_stage_rows_cap = stage_rows;
                const std::size_t stage_bytes =
                    static_cast<std::size_t>(stage_rows) * static_cast<std::size_t>(abs_dim) * 2;
                hy4_stage_cache = DeviceBuffer::allocate(stage_bytes, "hy4_stage_cache");
                hy4_stage_pin = PinnedBuffer::allocate(stage_bytes, 0);
                hy4_newkv_dev = DeviceBuffer::allocate(Tc * abss * 2, "hy4_newkv_dev");
                hy4_newkv_pin = PinnedBuffer::allocate(Tc * abss * 2, 0);
                hy4_stage_picks_dev =
                    DeviceBuffer::allocate(Tc * picks_n * 4, "hy4_stage_picks_dev");
                hy4_pick_pin = PinnedBuffer::allocate(Tc * picks_n * 4, 0);
                hy4_stage_picks_host.assign(Tc * picks_n, -1);
                workspace_bytes += hy4_stage_cache.bytes() + hy4_newkv_dev.bytes() +
                                   hy4_stage_picks_dev.bytes();
            }
        }
        kv_bytes_total = kv_bytes;
        workspace_bytes_total = workspace_bytes;
        stream.synchronize();

        // Pin hot dense weights in priority order; anything that does not fit falls back to
        // the bounded tile cache / streaming path inside `linear`.
        auto pin = [&](const GgufTensor* t) {
            if (t) cache->pin_tensor(*t);
        };
        pin(hy4_output);
        pin(hy4_output_hc_fn);
        for (auto& w : hy4_layers) {
            pin(w.hc_attn_fn);
            pin(w.hc_ffn_fn);
            if (!w.swa) {
                pin(w.idx_q_b);
                pin(w.idx_k);
                pin(w.idx_proj);
                pin(w.idx_comp_value);
                pin(w.idx_comp_gate);
            }
            if (w.engram_module >= 0) pin(w.engram_kv);
        }
        for (auto& w : hy4_layers) {
            pin(w.attn_q_a);
            pin(w.attn_q_b);
            pin(w.attn_kv_a_mqa);
            pin(w.attn_k_b);
            pin(w.attn_v_b);
            pin(w.attn_gate);
            pin(w.attn_output);
            if (w.ffn_gate) {
                pin(w.ffn_gate);
                pin(w.ffn_up);
                pin(w.ffn_down);
            } else {
                pin(w.ffn_gate_inp);
                pin(w.ffn_routed_down);
                pin(w.ffn_routed_up);
                pin(w.ffn_gate_shexp);
                pin(w.ffn_up_shexp);
                pin(w.ffn_down_shexp);
            }
        }
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(c.layers));
        if (has_moe_part) {
            for (int l = c.dense_layers; l < c.layers; ++l) {
                auto& w = hy4_layers[static_cast<std::size_t>(l)];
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
