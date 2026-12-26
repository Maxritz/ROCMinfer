#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_deepseek41() {
        rocminfer::families::deepseek_v41::DeepSeek41Config& c = ds41;
        c.layers = static_cast<int>(
            gguf.value("deepseek41.block_count").require_u64("deepseek41.block_count"));
        c.hidden = static_cast<int>(
            gguf.value("deepseek41.embedding_length").require_u64("deepseek41.embedding_length"));
        c.heads = static_cast<int>(
            gguf.value("deepseek41.attention.head_count").require_u64("deepseek41.attention.head_count"));
        c.head_dim = static_cast<int>(
            gguf.value("deepseek41.attention.key_length").require_u64("deepseek41.attention.key_length"));
        c.rope_dim = static_cast<int>(
            gguf.value("deepseek41.rope.dimension_count").require_u64("deepseek41.rope.dimension_count"));
        c.q_lora_rank = static_cast<int>(
            gguf.value("deepseek41.attention.q_lora_rank").require_u64("deepseek41.attention.q_lora_rank"));
        c.o_groups = static_cast<int>(
            gguf.value("deepseek41.attention.output_group_count").require_u64("deepseek41.attention.output_group_count"));
        c.o_lora_rank = static_cast<int>(
            gguf.value("deepseek41.attention.output_lora_rank").require_u64("deepseek41.attention.output_lora_rank"));
        c.window = static_cast<int>(
            gguf.value("deepseek41.attention.sliding_window").require_u64("deepseek41.attention.sliding_window"));
        c.eps = static_cast<float>(
            gguf.value("deepseek41.attention.layer_norm_rms_epsilon")
                .require_f64("deepseek41.attention.layer_norm_rms_epsilon"));
        c.experts = static_cast<int>(
            gguf.value("deepseek41.expert_count").require_u64("deepseek41.expert_count"));
        c.top_k = static_cast<int>(
            gguf.value("deepseek41.expert_used_count").require_u64("deepseek41.expert_used_count"));
        c.expert_ff = static_cast<int>(
            gguf.value("deepseek41.expert_feed_forward_length")
                .require_u64("deepseek41.expert_feed_forward_length"));
        c.expert_shared_count = gguf.contains("deepseek41.expert_shared_count")
            ? static_cast<int>(gguf.value("deepseek41.expert_shared_count")
                                   .require_u64("deepseek41.expert_shared_count"))
            : 1;
        if (c.expert_shared_count < 0)
            throw std::runtime_error("deepseek41: negative expert_shared_count");
        c.shared_ff = c.expert_ff * std::max(1, c.expert_shared_count);
        c.hc_streams = static_cast<int>(
            gguf.value("deepseek41.hyper_connection.count").require_u64("deepseek41.hyper_connection.count"));
        c.hc_iters = static_cast<int>(
            gguf.value("deepseek41.hyper_connection.sinkhorn_iterations")
                .require_u64("deepseek41.hyper_connection.sinkhorn_iterations"));
        c.hc_eps = static_cast<float>(
            gguf.value("deepseek41.hyper_connection.epsilon")
                .require_f64("deepseek41.hyper_connection.epsilon"));
        c.routed_scale = static_cast<float>(
            gguf.value("deepseek41.expert_weights_scale").require_f64("deepseek41.expert_weights_scale"));
        // Per-layer SwiGLU clamps for routed and shared experts. Both default to
        // 10.0; a missing swiglu_clamp_shexp inherits the routed clamp.
        c.swiglu_limits.assign(static_cast<std::size_t>(c.layers), 10.0f);
        auto read_clamp = [&](const char* key, std::vector<float>& out) {
            if (!gguf.contains(key)) return;
            const auto& v = gguf.value(key);
            std::vector<float> lim;
            if (v.is_float()) {
                lim.push_back(static_cast<float>(v.require_f64(key)));
            } else if (v.is_integer()) {
                lim.push_back(static_cast<float>(v.require_i64(key)));
            } else if (v.array_element == artifact::GgufValueType::Float32 ||
                       v.array_element == artifact::GgufValueType::Float64) {
                const auto& fv = v.require_floats(key);
                lim.assign(fv.begin(), fv.end());
            } else {
                const auto& iv = v.require_ints(key);
                for (std::int64_t x : iv) lim.push_back(static_cast<float>(x));
            }
            if (lim.empty()) return;
            if (lim.size() == 1 && c.layers > 1) {
                std::fill(out.begin(), out.end(), lim[0]);
            } else {
                for (int l = 0; l < c.layers && l < static_cast<int>(lim.size()); ++l)
                    out[static_cast<std::size_t>(l)] = lim[static_cast<std::size_t>(l)];
            }
        };
        read_clamp("deepseek41.swiglu_clamp_exp", c.swiglu_limits);
        c.swiglu_limits_shexp = c.swiglu_limits;
        read_clamp("deepseek41.swiglu_clamp_shexp", c.swiglu_limits_shexp);
        c.swiglu_limit = c.swiglu_limits.empty() ? 10.0f : c.swiglu_limits.front();
        c.index_heads = static_cast<int>(
            gguf.value("deepseek41.attention.indexer.head_count")
                .require_u64("deepseek41.attention.indexer.head_count"));
        c.index_dim = static_cast<int>(
            gguf.value("deepseek41.attention.indexer.key_length")
                .require_u64("deepseek41.attention.indexer.key_length"));
        c.index_topk = static_cast<int>(
            gguf.value("deepseek41.attention.indexer.top_k")
                .require_u64("deepseek41.attention.indexer.top_k"));
        c.candidate_source = static_cast<int>(
            gguf.value("deepseek41.attention.indexer.candidate_source_layer")
                .require_i64("deepseek41.attention.indexer.candidate_source_layer"));
        c.candidate_block = static_cast<int>(
            gguf.value("deepseek41.attention.indexer.candidate_block_size")
                .require_u64("deepseek41.attention.indexer.candidate_block_size"));
        c.candidate_keep = static_cast<int>(
            gguf.value("deepseek41.attention.indexer.candidate_top_k_blocks")
                .require_u64("deepseek41.attention.indexer.candidate_top_k_blocks"));
        if (c.heads != 64 || c.head_dim != 512 || c.rope_dim != 64 || c.hidden != 5120 ||
            c.q_lora_rank != 1280 || c.o_groups != 8 || c.o_lora_rank != 1024 ||
            c.hc_streams != 4 || c.window != 128 || c.experts != 192 || c.top_k != 6 ||
            c.expert_ff != 2304 || c.index_heads != 32 || c.index_dim != 128 ||
            c.index_topk != 512)
            throw std::runtime_error("deepseek41: unsupported geometry");
        c.top_k = moe_topk_override(c.top_k);

        const auto& ratios = gguf.value("deepseek41.attention.compress_ratios")
                                 .require_ints("deepseek41.attention.compress_ratios");
        if (static_cast<int>(ratios.size()) < c.layers)
            throw std::runtime_error("deepseek41: compress_ratios shorter than block count");
        c.ratio.resize(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            c.ratio[static_cast<std::size_t>(l)] = static_cast<int>(ratios[static_cast<std::size_t>(l)]);
            if (c.ratio[static_cast<std::size_t>(l)] < 0 || c.ratio[static_cast<std::size_t>(l)] > 2)
                throw std::runtime_error("deepseek41: unsupported compress ratio");
        }
        c.kv_source.assign(static_cast<std::size_t>(c.layers), false);
        c.index_source.assign(static_cast<std::size_t>(c.layers), false);
        for (const auto v : gguf.value("deepseek41.attention.kv_source_layers")
                                .require_ints("deepseek41.attention.kv_source_layers")) {
            if (v >= static_cast<std::uint64_t>(c.layers))
                throw std::runtime_error("deepseek41: kv source layer out of range");
            c.kv_source[static_cast<std::size_t>(v)] = true;
        }
        for (const auto v : gguf.value("deepseek41.attention.indexer.source_layers")
                                .require_ints("deepseek41.attention.indexer.source_layers")) {
            if (v >= static_cast<std::uint64_t>(c.layers))
                throw std::runtime_error("deepseek41: index source layer out of range");
            c.index_source[static_cast<std::size_t>(v)] = true;
        }
        c.kv_from.assign(static_cast<std::size_t>(c.layers), -1);
        c.index_from.assign(static_cast<std::size_t>(c.layers), -1);
        for (int l = 0; l < c.layers; ++l) {
            if (c.ratio[static_cast<std::size_t>(l)] == 0) continue;
            int kv = -1, ix = -1;
            for (int j = l; j >= 0; --j) {
                if (kv < 0 && c.kv_source[static_cast<std::size_t>(j)]) kv = j;
                if (ix < 0 && c.index_source[static_cast<std::size_t>(j)]) ix = j;
            }
            if (kv < 0 || ix < 0 || c.ratio[static_cast<std::size_t>(kv)] !=
                                           c.ratio[static_cast<std::size_t>(l)] ||
                c.ratio[static_cast<std::size_t>(ix)] != c.ratio[static_cast<std::size_t>(l)])
                throw std::runtime_error("deepseek41: compressed layer lacks matching source");
            c.kv_from[static_cast<std::size_t>(l)] = kv;
            c.index_from[static_cast<std::size_t>(l)] = ix;
        }

        // Engram / PLE metadata and token map.
        const auto& ple_layers = gguf.value("deepseek41.ple.layers")
                                     .require_ints("deepseek41.ple.layers");
        for (const auto v : ple_layers) {
            if (v >= static_cast<std::uint64_t>(c.layers))
                throw std::runtime_error("deepseek41: engram layer out of range");
            c.engram_layers.push_back(static_cast<int>(v));
        }
        c.engram_ngram = static_cast<int>(
            gguf.value("deepseek41.ple.ngram_size").require_u64("deepseek41.ple.ngram_size"));
        const int heads_per_ngram = static_cast<int>(
            gguf.value("deepseek41.ple.heads_per_ngram").require_u64("deepseek41.ple.heads_per_ngram"));
        c.engram_columns = (c.engram_ngram - 1) * heads_per_ngram;
        c.engram_head_dim = static_cast<int>(
            gguf.value("deepseek41.embedding_length_per_layer_input")
                .require_u64("deepseek41.embedding_length_per_layer_input"));
        if (c.engram_columns != 24 || c.engram_head_dim != 256 || c.engram_ngram != 4 ||
            c.engram_layers.size() < 2)
            throw std::runtime_error("deepseek41: unsupported Engram geometry");
        c.engram_multipliers = gguf.value("deepseek41.ple.layer_multipliers")
                                   .require_ints("deepseek41.ple.layer_multipliers");
        c.engram_offsets = gguf.value("deepseek41.ple.head_offsets")
                               .require_ints("deepseek41.ple.head_offsets");
        c.engram_vocab_sizes = gguf.value("deepseek41.ple.head_vocab_sizes")
                                   .require_ints("deepseek41.ple.head_vocab_sizes");
        const int total_heads = static_cast<int>(c.engram_layers.size()) * c.engram_columns;
        if (static_cast<int>(c.engram_multipliers.size()) !=
                static_cast<int>(c.engram_layers.size()) * c.engram_ngram ||
            static_cast<int>(c.engram_offsets.size()) != total_heads ||
            static_cast<int>(c.engram_vocab_sizes.size()) != total_heads)
            throw std::runtime_error("deepseek41: inconsistent Engram metadata arrays");
        c.engram_pad_id = static_cast<int>(
            gguf.value("deepseek41.engram.pad_token_id").require_i64("deepseek41.engram.pad_token_id"));
        const auto& tok_map = gguf.value("deepseek41.engram.token_map")
                                  .require_ints("deepseek41.engram.token_map");
        c.engram_token_map.resize(tok_map.size());
        for (std::size_t i = 0; i < tok_map.size(); ++i)
            c.engram_token_map[i] = static_cast<int>(tok_map[i]);

        ds41_tok_embd = &tensor("token_embd.weight");
        ds41_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : ds41_tok_embd;
        ds41_output_norm = &tensor("output_norm.weight");
        if (ds41_tok_embd->dims.size() != 2 || ds41_tok_embd->dims[0] != std::uint64_t(c.hidden))
            throw std::runtime_error("deepseek41: token_embd shape mismatch");
        c.vocab = static_cast<int>(ds41_tok_embd->dims[1]);
        if (static_cast<int>(c.engram_token_map.size()) != c.vocab)
            throw std::runtime_error("deepseek41: Engram token map size mismatch");
        ds41_engram_columns = c.engram_columns;
        copy_tensor_f32_to_device(*ds41_output_norm, ds41_output_norm_dev);
        if (!gguf.has_tensor("per_layer_token_embd.weight"))
            throw std::runtime_error("deepseek41: missing per_layer_token_embd.weight");
        ds41_engram_table = &tensor("per_layer_token_embd.weight");
        const TensorMeta em = meta_of(*ds41_engram_table);
        if (ds41_engram_table->dims.size() != 2 ||
            ds41_engram_table->dims[0] != std::uint64_t(c.engram_head_dim) ||
            em.row_bytes != 144)
            throw std::runtime_error("deepseek41: unexpected Engram table layout");
        for (int e = 0; e < static_cast<int>(c.engram_layers.size()); ++e) {
            for (int col = 0; col < c.engram_columns; ++col) {
                const std::size_t idx = static_cast<std::size_t>(e * c.engram_columns + col);
                if (c.engram_vocab_sizes[idx] == 0 ||
                    c.engram_offsets[idx] + c.engram_vocab_sizes[idx] > em.rows)
                    throw std::runtime_error("deepseek41: Engram head exceeds table");
            }
        }

        // RoPE frequencies (window: plain base; compressed: YaRN like the release).
        auto rope_freq = [](int dim, float base, std::uint32_t original, float factor,
                            float beta_fast, float beta_slow) {
            std::vector<float> f(static_cast<std::size_t>(dim) / 2);
            for (std::size_t i = 0; i < f.size(); ++i)
                f[i] = static_cast<float>(1.0 / std::pow(double(base), 2.0 * double(i) / dim));
            if (original == 0) return f;
            const auto corrected = [&](double rotations) {
                return double(dim) * std::log(double(original) / (rotations * 2.0 * 3.14159265358979323846)) /
                       (2.0 * std::log(double(base)));
            };
            const double low = std::max(std::floor(corrected(beta_fast)), 0.0);
            const double high = std::min(std::ceil(corrected(beta_slow)), double(dim - 1));
            const float span = static_cast<float>(std::max(high - low, 1e-3));
            for (std::size_t i = 0; i < f.size(); ++i) {
                const float ramp = std::clamp((static_cast<float>(i) - static_cast<float>(low)) / span,
                                              0.0f, 1.0f);
                const float smooth = 1.0f - ramp;
                f[i] = f[i] / factor * (1.0f - smooth) + f[i] * smooth;
            }
            return f;
        };
        const float rope_theta = static_cast<float>(
            gguf.value("deepseek41.rope.freq_base").require_f64("deepseek41.rope.freq_base"));
        const float compress_theta = static_cast<float>(
            gguf.value("deepseek41.attention.compress_rope_freq_base")
                .require_f64("deepseek41.attention.compress_rope_freq_base"));
        const std::uint32_t yarn_orig = static_cast<std::uint32_t>(
            gguf.value("deepseek41.rope.scaling.original_context_length")
                .require_u64("deepseek41.rope.scaling.original_context_length"));
        const float yarn_factor = static_cast<float>(
            gguf.value("deepseek41.rope.scaling.factor").require_f64("deepseek41.rope.scaling.factor"));
        const float yarn_fast = static_cast<float>(
            gguf.value("deepseek41.rope.scaling.yarn_beta_fast").require_f64("deepseek41.rope.scaling.yarn_beta_fast"));
        const float yarn_slow = static_cast<float>(
            gguf.value("deepseek41.rope.scaling.yarn_beta_slow").require_f64("deepseek41.rope.scaling.yarn_beta_slow"));
        const std::vector<float> window_freq =
            rope_freq(c.rope_dim, rope_theta, 0, 1.0f, 0.0f, 0.0f);
        const std::vector<float> compressed_freq =
            rope_freq(c.rope_dim, compress_theta, yarn_orig, yarn_factor, yarn_fast, yarn_slow);
        auto upload_vec = [&](const std::vector<float>& v, DeviceBuffer& dst, const char* name) {
            dst = DeviceBuffer::allocate(v.size() * 4, name);
            PinnedBuffer pin = PinnedBuffer::allocate(v.size() * 4, 0);
            std::memcpy(pin.data(), v.data(), v.size() * 4);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst.data(), pin.data(), v.size() * 4,
                                            hipMemcpyHostToDevice, stream.handle()));
            stream.synchronize();
        };
        upload_vec(window_freq, ds41_freq_window_dev, "ds41_freq_window");
        upload_vec(compressed_freq, ds41_freq_compressed_dev, "ds41_freq_compressed");

        chunk_capacity = std::max(1, std::min(chunk_capacity, 512));
        ds41_chunk_capacity = chunk_capacity;
        ds41_ring = ((c.window + chunk_capacity + 255) / 256) * 256;
        if (ds41_ring < 256) ds41_ring = 256;
        ds41_width = std::max(1, max_context);
        ds41_candidate_words =
            std::max(1, (((max_context + c.candidate_block - 1) / c.candidate_block) + 31) / 32);

        ds41_layers.resize(static_cast<std::size_t>(c.layers));
        std::uint64_t kv_bytes = 0;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            w.ratio = c.ratio[static_cast<std::size_t>(l)];
            w.kv_source = c.kv_source[static_cast<std::size_t>(l)];
            w.index_source = c.index_source[static_cast<std::size_t>(l)];
            w.kv_from = c.kv_from[static_cast<std::size_t>(l)];
            w.index_from = c.index_from[static_cast<std::size_t>(l)];
            w.candidate_source = (l == c.candidate_source);
            w.uses_candidates = w.index_source && c.candidate_source >= 0 && c.candidate_source < l;
            w.swiglu_limit = c.swiglu_limits[static_cast<std::size_t>(l)];
            w.swiglu_limit_shexp = c.swiglu_limits_shexp[static_cast<std::size_t>(l)];
            w.attn_q_a = &tensor(p + "attn_q_a.weight");
            w.attn_kv = &tensor(p + "attn_kv.weight");
            w.attn_q_b = &tensor(p + "attn_q_b.weight");
            w.attn_output_a = &tensor(p + "attn_output_a.weight");
            w.attn_output_b = &tensor(p + "attn_output_b.weight");
            w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
            w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
            w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
            w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
            w.ffn_gate_shexp = &tensor(p + "ffn_gate_shexp.weight");
            w.ffn_up_shexp = &tensor(p + "ffn_up_shexp.weight");
            w.ffn_down_shexp = &tensor(p + "ffn_down_shexp.weight");
            w.hc_attn_fn = &tensor(p + "hc_attn_fn.weight");
            w.hc_ffn_fn = &tensor(p + "hc_ffn_fn.weight");
            copy_tensor_f32_to_device(tensor(p + "attn_norm.weight"), w.attn_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_q_a_norm.weight"), w.q_a_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_kv_a_norm.weight"), w.kv_a_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "ffn_norm.weight"), w.ffn_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_sinks.weight"), w.sinks_dev);
            copy_tensor_f32_to_device(tensor(p + "exp_probs_b.bias"), w.router_bias_dev);
            copy_tensor_f32_to_device(tensor(p + "hc_attn_base.weight"), w.hc_attn_base_dev);
            copy_tensor_f32_to_device(tensor(p + "hc_attn_scale.weight"), w.hc_attn_scale_dev);
            copy_tensor_f32_to_device(tensor(p + "hc_ffn_base.weight"), w.hc_ffn_base_dev);
            copy_tensor_f32_to_device(tensor(p + "hc_ffn_scale.weight"), w.hc_ffn_scale_dev);
            if (w.kv_source) {
                w.compressor_kv = &tensor(p + "attn_compressor_kv.weight");
                if (w.ratio > 1) w.compressor_gate = &tensor(p + "attn_compressor_gate.weight");
                copy_tensor_f32_to_device(tensor(p + "attn_compressor_norm.weight"),
                                          w.compressor_norm_dev);
                copy_tensor_f32_to_device(tensor(p + "indexer.k_norm.weight"), w.index_k_norm_dev);
                w.index_attn_k = &tensor(p + "indexer.attn_k.weight");
            }
            if (w.index_source) {
                w.index_attn_q_b = &tensor(p + "indexer.attn_q_b.weight");
                w.index_proj = &tensor(p + "indexer.proj.weight");
            }
            for (std::size_t e = 0; e < c.engram_layers.size(); ++e) {
                if (c.engram_layers[e] == l) {
                    w.engram_module = static_cast<int>(e);
                    w.engram_kv = &tensor(p + "engram_kv.weight");
                    copy_tensor_f32_to_device(tensor(p + "engram_gate.weight"), w.engram_gate_dev);
                }
            }
            w.output_a_row_bytes = meta_of(*w.attn_output_a).row_bytes;
            w.gate_exp_row_bytes = meta_of(*w.ffn_gate_exps).row_bytes;
            w.up_exp_row_bytes = meta_of(*w.ffn_up_exps).row_bytes;
            w.down_exp_row_bytes = meta_of(*w.ffn_down_exps).row_bytes;
            w.window_cache = DeviceBuffer::allocate(
                static_cast<std::size_t>(ds41_ring) * ops::ds41::kWindowRowBytes, "ds41_window");
            kv_bytes += w.window_cache.bytes();
            // Compressed caches exist only on source layers; other compressed layers read the
            // preceding matching source layer (kv_from). This removes ~1.2 GiB of unused
            // allocation at 128K context.
            if (w.kv_source && w.ratio > 0) {
                const int rows = (max_context + w.ratio - 1) / w.ratio;
                w.latent_cache = DeviceBuffer::allocate(
                    static_cast<std::size_t>(rows) * ops::ds41::kLatentRowBytes, "ds41_latent");
                w.key_cache = DeviceBuffer::allocate(
                    static_cast<std::size_t>(rows) * ops::ds41::kKeyRowBytes, "ds41_key");
                w.key_scale_cache = DeviceBuffer::allocate(
                    static_cast<std::size_t>(rows) * ops::ds41::kKeyScaleBytes, "ds41_key_scale");
                kv_bytes += w.latent_cache.bytes() + w.key_cache.bytes() +
                            w.key_scale_cache.bytes();
                if (w.ratio > 1) {
                    w.tail_kv = DeviceBuffer::allocate(16u * 512u * 4u, "ds41_tail_kv");
                    w.tail_score = DeviceBuffer::allocate(16u * 512u * 4u, "ds41_tail_score");
                    kv_bytes += w.tail_kv.bytes() + w.tail_score.bytes();
                }
            }
        }

        const std::size_t T = std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), 8u);
        const std::size_t H = static_cast<std::size_t>(c.hidden);
        const std::size_t S = static_cast<std::size_t>(c.hc_streams);
        const std::size_t Q = static_cast<std::size_t>(c.heads) * c.head_dim;
        const std::size_t R = std::size_t(c.q_lora_rank);
        const std::size_t LAT = T * std::size_t(c.o_groups) * c.o_lora_rank;
        const std::size_t W = static_cast<std::size_t>(ds41_width);
        const std::size_t ROUTES = T * std::size_t(c.top_k);
        ds41_tail_snap_kv.resize(static_cast<std::size_t>(c.layers));
        ds41_tail_snap_score.resize(static_cast<std::size_t>(c.layers));
        ds41_comp_rec_kv.resize(static_cast<std::size_t>(c.layers));
        ds41_comp_rec_score.resize(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            if (w.kv_source && w.ratio > 1) {
                ds41_tail_snap_kv[static_cast<std::size_t>(l)] =
                    DeviceBuffer::allocate(16u * 512u * 4u, "ds41_tail_snap_kv");
                ds41_tail_snap_score[static_cast<std::size_t>(l)] =
                    DeviceBuffer::allocate(16u * 512u * 4u, "ds41_tail_snap_score");
                ds41_comp_rec_kv[static_cast<std::size_t>(l)] =
                    DeviceBuffer::allocate(T * 512u * 4u, "ds41_comp_rec_kv");
                ds41_comp_rec_score[static_cast<std::size_t>(l)] =
                    DeviceBuffer::allocate(T * 512u * 4u, "ds41_comp_rec_score");
            }
        }
        x_buf = DeviceBuffer::allocate(T * H * 4, "ds41_head_rows");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(c.vocab) * 4,
                                            "ds41_logits");
        ds41_h = DeviceBuffer::allocate(T * S * H * 4, "ds41_h");
        ds41_mixes = DeviceBuffer::allocate(T * 24u * 4, "ds41_mixes");
        for (int i = 0; i < 2; ++i) {
            ds41_hc_pre[i] = DeviceBuffer::allocate(T * S * 4, "ds41_pre");
            ds41_hc_post[i] = DeviceBuffer::allocate(T * S * 4, "ds41_post");
            ds41_hc_comb[i] = DeviceBuffer::allocate(T * S * S * 4, "ds41_comb");
        }
        ds41_x = DeviceBuffer::allocate(T * H * 4, "ds41_x");
        ds41_qr_raw = DeviceBuffer::allocate(T * R * 4, "ds41_qr_raw");
        ds41_qr = DeviceBuffer::allocate(T * R * 4, "ds41_qr");
        ds41_kv_raw = DeviceBuffer::allocate(T * 512u * 4, "ds41_kv_raw");
        ds41_q = DeviceBuffer::allocate(T * Q * 4, "ds41_q");
        ds41_o = DeviceBuffer::allocate(T * Q * 4, "ds41_o");
        ds41_attn_latent = DeviceBuffer::allocate(LAT * 4, "ds41_attn_latent");
        ds41_y = DeviceBuffer::allocate(T * H * 4, "ds41_y");
        ds41_ffn_out = DeviceBuffer::allocate(T * H * 4, "ds41_ffn_out");
        ds41_comp_kv = DeviceBuffer::allocate(T * 512u * 4, "ds41_comp_kv");
        ds41_comp_score = DeviceBuffer::allocate(T * 512u * 4, "ds41_comp_score");
        ds41_comp_latent = DeviceBuffer::allocate(T * 512u * 4, "ds41_comp_latent");
        ds41_index_key = DeviceBuffer::allocate(T * 128u * 4, "ds41_index_key");
        ds41_index_q_raw = DeviceBuffer::allocate(
            T * std::size_t(c.index_heads) * c.index_dim * 4, "ds41_index_q_raw");
        ds41_index_q = DeviceBuffer::allocate(
            T * std::size_t(c.index_heads) * c.index_dim * 4, "ds41_index_q");
        ds41_index_weights = DeviceBuffer::allocate(T * std::size_t(c.index_heads) * 4,
                                                    "ds41_index_weights");
        ds41_router_logits = DeviceBuffer::allocate(T * std::size_t(c.experts) * 4,
                                                    "ds41_router_logits");
        ds41_route_ids_dev = DeviceBuffer::allocate(ROUTES * 4, "ds41_route_ids");
        ds41_route_weights_dev = DeviceBuffer::allocate(ROUTES * 4, "ds41_route_weights");
        ds41_grouped_ids_dev = DeviceBuffer::allocate(ROUTES * 4, "ds41_grouped_ids");
        ds41_grouped_weights_dev = DeviceBuffer::allocate(ROUTES * 4, "ds41_grouped_weights");
        ds41_route_ids_pin = PinnedBuffer::allocate(ROUTES * 4, 0);
        ds41_route_weights_pin = PinnedBuffer::allocate(ROUTES * 4, 0);
        configure_grouped_moe(ROUTES);
        ds41_topk_dev = DeviceBuffer::allocate(
            T * std::size_t(c.index_topk) * 4, "ds41_topk");
        ds41_topk_pin = PinnedBuffer::allocate(T * std::size_t(c.index_topk) * 4, 0);
        ds41_scores_dev = DeviceBuffer::allocate(T * W * 4, "ds41_scores");
        ds41_scores_pin = PinnedBuffer::allocate(T * W * 4, 0);
        ds41_candidate_mask_dev = DeviceBuffer::allocate(
            T * std::size_t(ds41_candidate_words) * 4, "ds41_candidate_mask");
        ds41_candidate_mask_host.assign(T * std::size_t(ds41_candidate_words), 0);
        ds41_engram_e = DeviceBuffer::allocate(
            T * std::size_t(c.engram_columns) * c.engram_head_dim * 4, "ds41_engram_e");
        ds41_engram_kv = DeviceBuffer::allocate(
            T * (S + 1) * H * 4, "ds41_engram_kv");
        const std::size_t EF = static_cast<std::size_t>(c.expert_ff);
        const std::size_t SF = static_cast<std::size_t>(
            std::max(c.expert_ff, c.shared_ff > 0 ? c.shared_ff : c.expert_ff));
        ds41_gate = DeviceBuffer::allocate(ROUTES * SF * 4, "ds41_gate");
        ds41_up = DeviceBuffer::allocate(ROUTES * SF * 4, "ds41_up");
        ds41_down = DeviceBuffer::allocate(ROUTES * H * 4, "ds41_down");

        // Decoder SWA Bounded Replay (opt-in ROCMINFER_RDNA2_DS41_REPLAY): the encoder half
        // processes all prompt chunks, its boundary state for the last window is saved here, and
        // decoder layers replay only those last `window` positions through truncated SWA.
        ds41_replay_width = std::max(1, c.window);
        ds41_replay_h = DeviceBuffer::allocate(
            std::size_t(ds41_replay_width) * S * H * 4, "ds41_replay_h");
        ds41_replay_pre = DeviceBuffer::allocate(
            std::size_t(ds41_replay_width) * S * 4, "ds41_replay_pre");
        ds41_replay_h.zero(stream);
        ds41_replay_pre.zero(stream);
        ds41_bounded_replay = std::getenv("ROCMINFER_RDNA2_DS41_REPLAY") != nullptr;
        if (ds41_bounded_replay) {
            const int split = c.layers / 2;
            if ((c.layers & 1) != 0 || split <= 0 || split >= c.layers ||
                !ds41_layers[static_cast<std::size_t>(split)].kv_source ||
                ds41_layers[static_cast<std::size_t>(split)].ratio != 1 || c.window <= 0)
                throw std::runtime_error(
                    "deepseek41: bounded replay requires an even layer split with a ratio-1 "
                    "decoder KV source layer at L/2 and a positive SWA window");
        }

        workspace_bytes_total =
            x_buf.bytes() + logits_buf.bytes() + ds41_h.bytes() + ds41_mixes.bytes() +
            ds41_hc_pre[0].bytes() * 2 + ds41_hc_post[0].bytes() * 2 +
            ds41_hc_comb[0].bytes() * 2 + ds41_x.bytes() + ds41_qr_raw.bytes() +
            ds41_qr.bytes() + ds41_kv_raw.bytes() + ds41_q.bytes() + ds41_o.bytes() +
            ds41_attn_latent.bytes() + ds41_y.bytes() + ds41_ffn_out.bytes() +
            ds41_comp_kv.bytes() + ds41_comp_score.bytes() + ds41_comp_latent.bytes() +
            ds41_index_key.bytes() + ds41_index_q_raw.bytes() + ds41_index_q.bytes() +
            ds41_index_weights.bytes() + ds41_router_logits.bytes() +
            ds41_route_ids_dev.bytes() + ds41_route_weights_dev.bytes() +
            ds41_grouped_ids_dev.bytes() + ds41_grouped_weights_dev.bytes() +
            ds41_topk_dev.bytes() + ds41_scores_dev.bytes() + ds41_candidate_mask_dev.bytes() +
            ds41_engram_e.bytes() + ds41_engram_kv.bytes() + ds41_gate.bytes() +
            ds41_up.bytes() + ds41_down.bytes() + row_src.bytes() +
            moe_route_dev.bytes() + moe_meta_dev.bytes();
        for (int l = 0; l < c.layers; ++l) {
            workspace_bytes_total += ds41_tail_snap_kv[static_cast<std::size_t>(l)].bytes() +
                                     ds41_tail_snap_score[static_cast<std::size_t>(l)].bytes() +
                                     ds41_comp_rec_kv[static_cast<std::size_t>(l)].bytes() +
                                     ds41_comp_rec_score[static_cast<std::size_t>(l)].bytes();
        }
        kv_bytes_total = kv_bytes;

        // Clear state buffers so every sequence starts from a defined zero state.
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            ROCMINFER_HIP_CHECK(hipMemsetAsync(w.window_cache.data(), 0, w.window_cache.bytes(),
                                            stream.handle()));
            if (w.kv_source && w.ratio > 0) {
                ROCMINFER_HIP_CHECK(hipMemsetAsync(w.latent_cache.data(), 0, w.latent_cache.bytes(),
                                                stream.handle()));
                ROCMINFER_HIP_CHECK(hipMemsetAsync(w.key_cache.data(), 0, w.key_cache.bytes(),
                                                stream.handle()));
                ROCMINFER_HIP_CHECK(hipMemsetAsync(w.key_scale_cache.data(), 0,
                                                w.key_scale_cache.bytes(), stream.handle()));
                if (w.ratio > 1) {
                    ROCMINFER_HIP_CHECK(hipMemsetAsync(w.tail_kv.data(), 0, w.tail_kv.bytes(),
                                                    stream.handle()));
                    ROCMINFER_HIP_CHECK(hipMemsetAsync(w.tail_score.data(), 0, w.tail_score.bytes(),
                                                    stream.handle()));
                }
            }
        }
        stream.synchronize();

        // Pin all dense weights in priority order (head, attention core, output projections,
        // shared experts/routers, compressors/indexers, hyper-connections, Engram projections).
        // The full dense set fits the automatic cache budget; under a smaller budget the tail
        // streams through the bounded dense ring.
        cache->pin_tensor(*ds41_output);
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.attn_q_a);
            cache->pin_tensor(*w.attn_kv);
            cache->pin_tensor(*w.attn_q_b);
        }
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.attn_output_a);
            cache->pin_tensor(*w.attn_output_b);
        }
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.ffn_gate_inp);
            cache->pin_tensor(*w.ffn_gate_shexp);
            cache->pin_tensor(*w.ffn_up_shexp);
            cache->pin_tensor(*w.ffn_down_shexp);
        }
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            if (w.compressor_kv) cache->pin_tensor(*w.compressor_kv);
            if (w.compressor_gate) cache->pin_tensor(*w.compressor_gate);
            if (w.index_attn_k) cache->pin_tensor(*w.index_attn_k);
            if (w.index_attn_q_b) cache->pin_tensor(*w.index_attn_q_b);
            if (w.index_proj) cache->pin_tensor(*w.index_proj);
        }
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.hc_attn_fn);
            cache->pin_tensor(*w.hc_ffn_fn);
        }
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::deepseek_v41::DeepSeek41Layer& w = ds41_layers[static_cast<std::size_t>(l)];
            if (w.engram_kv) cache->pin_tensor(*w.engram_kv);
        }
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const auto& w = ds41_layers[static_cast<std::size_t>(l)];
            specs[static_cast<std::size_t>(l)] = {c.experts, w.ffn_gate_exps, w.ffn_up_exps,
                                                  w.ffn_down_exps};
        }
        loaded_profile_ = load_route_profile(specs);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
}

} // namespace rocminfer
