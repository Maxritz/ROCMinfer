#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_laguna() {
        if (const char* rl = std::getenv("ROCMINFER_RDNA2_ROUTE_LOG"))
            route_log = std::fopen(rl, "w");
        rocminfer::families::laguna::LagunaConfig& c = lag;
        c.layers = static_cast<int>(
            gguf.value("laguna.block_count").require_u64("laguna.block_count"));
        c.hidden = static_cast<int>(
            gguf.value("laguna.embedding_length").require_u64("laguna.embedding_length"));
        {
            // Newer Laguna GGUFs store head_count_kv as a per-layer array (all equal);
            // older ones store a scalar.
            const auto& kv_val = gguf.value("laguna.attention.head_count_kv");
            if (kv_val.type == artifact::GgufValueType::Array) {
                const auto& kv_arr =
                    kv_val.require_ints("laguna.attention.head_count_kv");
                if (static_cast<int>(kv_arr.size()) != c.layers)
                    throw std::runtime_error("laguna: head_count_kv array length mismatch");
                c.kv_heads = static_cast<int>(kv_arr[0]);
                for (int l = 1; l < c.layers; ++l)
                    if (static_cast<int>(kv_arr[static_cast<std::size_t>(l)]) != c.kv_heads)
                        throw std::runtime_error(
                            "laguna: per-layer head_count_kv must be uniform");
            } else {
                c.kv_heads = static_cast<int>(
                    kv_val.require_u64("laguna.attention.head_count_kv"));
            }
        }
        if (gguf.contains("laguna.attention.sliding_window_pattern")) {
            const auto& pat_val = gguf.value("laguna.attention.sliding_window_pattern");
            if (pat_val.type != artifact::GgufValueType::Array ||
                static_cast<int>(pat_val.bools.size()) != c.layers)
                throw std::runtime_error("laguna: sliding_window_pattern array length mismatch");
            c.swa_pattern = pat_val.bools;
        }
        c.head_dim = static_cast<int>(
            gguf.value("laguna.attention.key_length").require_u64("laguna.attention.key_length"));
        c.experts = static_cast<int>(
            gguf.value("laguna.expert_count").require_u64("laguna.expert_count"));
        c.top_k = static_cast<int>(
            gguf.value("laguna.expert_used_count").require_u64("laguna.expert_used_count"));
        c.top_k = moe_topk_override(c.top_k);
        c.expert_ff = static_cast<int>(
            gguf.value("laguna.expert_feed_forward_length")
                .require_u64("laguna.expert_feed_forward_length"));
        c.shared_ff = gguf.contains("laguna.expert_shared_feed_forward_length")
                          ? static_cast<int>(gguf.value("laguna.expert_shared_feed_forward_length")
                                                 .require_u64("laguna.expert_shared_feed_forward_length"))
                          : c.expert_ff;
        c.dense_ff = static_cast<int>(
            gguf.value("laguna.feed_forward_length").require_u64("laguna.feed_forward_length"));
        c.leading_dense = gguf.contains("laguna.leading_dense_block_count")
                              ? static_cast<int>(gguf.value("laguna.leading_dense_block_count")
                                                     .require_u64("laguna.leading_dense_block_count"))
                              : 0;
        c.window = gguf.contains("laguna.attention.sliding_window")
                       ? static_cast<int>(gguf.value("laguna.attention.sliding_window")
                                              .require_u64("laguna.attention.sliding_window"))
                       : 0;
        c.eps = static_cast<float>(gguf.value("laguna.attention.layer_norm_rms_epsilon")
                                       .require_f64("laguna.attention.layer_norm_rms_epsilon"));
        c.rope_dim = gguf.contains("laguna.rope.dimension_count")
                         ? static_cast<int>(gguf.value("laguna.rope.dimension_count")
                                                .require_u64("laguna.rope.dimension_count"))
                         : c.head_dim;
        c.rope_dim_swa = gguf.contains("laguna.rope.dimension_count_swa")
                             ? static_cast<int>(gguf.value("laguna.rope.dimension_count_swa")
                                                    .require_u64("laguna.rope.dimension_count_swa"))
                             : c.head_dim;
        c.rope_base = static_cast<float>(
            gguf.value("laguna.rope.freq_base").require_f64("laguna.rope.freq_base"));
        c.rope_base_swa = gguf.contains("laguna.rope.freq_base_swa")
                              ? static_cast<float>(gguf.value("laguna.rope.freq_base_swa")
                                                       .require_f64("laguna.rope.freq_base_swa"))
                              : c.rope_base;
        if (gguf.contains("laguna.rope.scaling.type")) {
            const auto& rt = gguf.value("laguna.rope.scaling.type")
                                 .require_string("laguna.rope.scaling.type");
            if (rt != "yarn" && rt != "none")
                throw std::runtime_error("laguna: unsupported rope scaling type '" + rt + "'");
            if (rt == "yarn") {
                c.rope_factor = gguf.contains("laguna.rope.scaling.factor")
                                    ? static_cast<float>(gguf.value("laguna.rope.scaling.factor")
                                                             .require_f64("laguna.rope.scaling.factor"))
                                    : 1.0f;
                c.yarn_orig_ctx = gguf.contains("laguna.rope.scaling.original_context_length")
                                      ? static_cast<int>(
                                            gguf.value("laguna.rope.scaling.original_context_length")
                                                .require_u64("laguna.rope.scaling.original_context_length"))
                                      : 0;
                c.yarn_beta_fast = gguf.contains("laguna.rope.scaling.yarn_beta_fast")
                                       ? static_cast<float>(
                                             gguf.value("laguna.rope.scaling.yarn_beta_fast")
                                                 .require_f64("laguna.rope.scaling.yarn_beta_fast"))
                                       : 32.0f;
                c.yarn_beta_slow = gguf.contains("laguna.rope.scaling.yarn_beta_slow")
                                       ? static_cast<float>(
                                             gguf.value("laguna.rope.scaling.yarn_beta_slow")
                                                 .require_f64("laguna.rope.scaling.yarn_beta_slow"))
                                       : 1.0f;
            }
        }
        c.rope_scale = c.rope_factor > 1.0f
                           ? static_cast<float>(1.0 + 0.1 * std::log(double(c.rope_factor)))
                           : 1.0f;
        c.routed_scale = gguf.contains("laguna.expert_weights_scale")
                             ? static_cast<float>(gguf.value("laguna.expert_weights_scale")
                                                      .require_f64("laguna.expert_weights_scale"))
                             : 1.0f;
        c.routed_norm = gguf.contains("laguna.expert_weights_norm")
                            ? gguf.value("laguna.expert_weights_norm")
                                  .require_bool("laguna.expert_weights_norm")
                            : true;
        if (gguf.contains("laguna.expert_gating_func")) {
            const auto gating = gguf.value("laguna.expert_gating_func")
                                    .require_u64("laguna.expert_gating_func");
            if (gating != 2)
                throw std::runtime_error("laguna: only sigmoid expert gating is supported");
        }
        const auto& head_arr = gguf.value("laguna.attention.head_count")
                                   .require_ints("laguna.attention.head_count");
        if (static_cast<int>(head_arr.size()) != c.layers)
            throw std::runtime_error("laguna: head_count array length mismatch");
        c.heads.resize(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) c.heads[static_cast<std::size_t>(l)] = static_cast<int>(head_arr[static_cast<std::size_t>(l)]);
        if (c.hidden <= 0 || c.kv_heads <= 0 || c.head_dim <= 0 || c.head_dim > 512 ||
            c.experts <= 0 || c.experts > kMaxExpertsForRoute || c.top_k <= 0 || c.top_k > 16 ||
            c.leading_dense < 0 || c.leading_dense > c.layers)
            throw std::runtime_error("laguna: unsupported geometry");
        if (c.head_dim % 32 != 0 || c.rope_dim <= 0 || c.rope_dim > c.head_dim ||
            (c.rope_dim & 1) != 0 || c.rope_dim_swa <= 0 || c.rope_dim_swa > c.head_dim ||
            (c.rope_dim_swa & 1) != 0)
            throw std::runtime_error("laguna: unsupported head/rope dimensions");
        for (int l = 0; l < c.layers; ++l) {
            const int h = c.heads[static_cast<std::size_t>(l)];
            if (h <= 0 || h % c.kv_heads != 0)
                throw std::runtime_error("laguna: per-layer head counts must be multiples of kv heads");
        }

        // RoPE tables: YaRN-interpolated partial RoPE on full-attention layers and plain full
        // rotary on sliding-window layers.
        auto make_freq = [&](int dim, float base, bool yarn, std::vector<float>& out) {
            const int half = dim / 2;
            out.resize(static_cast<std::size_t>(half));
            for (int p = 0; p < half; ++p)
                out[static_cast<std::size_t>(p)] =
                    static_cast<float>(1.0 / std::pow(double(base), 2.0 * p / double(dim)));
            if (!yarn || c.rope_factor <= 1.0f || c.yarn_orig_ctx <= 0) return;
            const auto corr = [&](double n_rot) {
                return double(dim) *
                       std::log(double(c.yarn_orig_ctx) / (n_rot * 6.28318530717958647692)) /
                       (2.0 * std::log(double(base)));
            };
            const double low = std::max(0.0, std::floor(corr(double(c.yarn_beta_fast))));
            const double high = std::min(double(dim - 1), std::ceil(corr(double(c.yarn_beta_slow))));
            const double span = std::max(high - low, 1e-3);
            for (int p = 0; p < half; ++p) {
                const float ramp = static_cast<float>(
                    std::clamp((double(p) - low) / span, 0.0, 1.0));
                const float f = out[static_cast<std::size_t>(p)];
                out[static_cast<std::size_t>(p)] =
                    f / c.rope_factor * ramp + f * (1.0f - ramp);
            }
        };
        std::vector<float> inv_full, inv_swa;
        make_freq(c.rope_dim, c.rope_base, true, inv_full);
        make_freq(c.rope_dim_swa, c.rope_base_swa, false, inv_swa);
        auto upload_freq = [&](const std::vector<float>& v, DeviceBuffer& dst, const char* name) {
            dst = DeviceBuffer::allocate(v.size() * 4, name);
            PinnedBuffer pin = PinnedBuffer::allocate(v.size() * 4, 0);
            std::memcpy(pin.data(), v.data(), v.size() * 4);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst.data(), pin.data(), v.size() * 4,
                                            hipMemcpyHostToDevice, stream.handle()));
            stream.synchronize();
        };
        upload_freq(inv_full, lag_freq_full_dev, "laguna_freq_full");
        upload_freq(inv_swa, lag_freq_swa_dev, "laguna_freq_swa");

        lag_tok_embd = &tensor("token_embd.weight");
        lag_output = gguf.has_tensor("output.weight")
                         ? lag_quant_or_pin(&tensor("output.weight"))
                         : lag_tok_embd;
        lag_output_norm = &tensor("output_norm.weight");
        if (lag_tok_embd->dims.size() != 2 || lag_tok_embd->dims[0] != std::uint64_t(c.hidden))
            throw std::runtime_error("laguna: token_embd shape mismatch");
        c.vocab = static_cast<int>(lag_tok_embd->dims[1]);
        copy_tensor_f32_to_device(*lag_output_norm, lag_output_norm_dev);

        chunk_capacity = std::max(1, std::min(chunk_capacity, 512));
        multi_prefill_batch_rows = 0;
        if (options.max_sequences > 1) {
            const int route_cap = std::max(1, 4096 / std::max(1, c.top_k));
            multi_prefill_batch_rows = std::max(
                1, std::min({128, options.max_sequences * chunk_capacity, route_cap}));
        }
        if (dflash_planned) {
            if (dflash_hidden != c.hidden || dflash_kv_heads != c.kv_heads ||
                dflash_head_dim != c.head_dim)
                throw std::runtime_error(
                    "DFlash drafter hidden/KV geometry does not match Laguna target");
            for (int id : dflash_target_layers)
                if (id < 0 || id > c.layers)
                    throw std::runtime_error("DFlash target layer id exceeds Laguna depth");
        }
        lag_layers.resize(static_cast<std::size_t>(c.layers));
        lag_kv_tpp = 1;
        if (options.max_sequences > 1 || kv_pool_pages_cfg > 0) {
            const std::size_t lag_row_bytes =
                std::size_t(c.kv_heads) * static_cast<std::size_t>(c.head_dim) *
                sizeof(std::uint16_t);
            if (2 * lag_row_bytes > 4096)
                throw std::runtime_error("laguna paged KV: KV row pair exceeds a 4 KiB page");
            lag_kv_tpp = std::max(1, static_cast<int>(4096 / (2 * lag_row_bytes)));
        }
        if (options.max_sequences > 1) {
            multi_seq_layers = c.layers;
            multi_seq_tpp = lag_kv_tpp;
            multi_seq_logical_pages = (max_context + multi_seq_tpp - 1) / multi_seq_tpp;
            const int total_pages =
                options.max_sequences * multi_seq_layers * multi_seq_logical_pages;
            multi_seq_pool_pages = kv_pool_pages_cfg > 0 ? kv_pool_pages_cfg : total_pages;
            if (multi_seq_pool_pages < multi_seq_logical_pages)
                throw std::runtime_error(
                    "multi-sequence KV pool pages (" + std::to_string(multi_seq_pool_pages) +
                    ") smaller than per-layer logical pages (" +
                    std::to_string(multi_seq_logical_pages) + ")");
            multi_seq_kv = std::make_unique<MultiSeqPagedKvScheduler>();
            multi_seq_kv->init(device, stream, trace, options.max_sequences, multi_seq_layers,
                               multi_seq_logical_pages, multi_seq_pool_pages, multi_seq_tpp,
                               "laguna_multi_kv_table");
        }
        lag_kv_evict = !multi_seq_kv && kv_pool_pages_cfg > 0;
        lag_pool_tid.assign(static_cast<std::size_t>(c.layers), -1);
        if (lag_kv_evict) {
            const int max_table_pages = (max_context + lag_kv_tpp - 1) / lag_kv_tpp;
            kv_pool.init(device, stream, trace, kv_pool_pages_cfg, max_table_pages);
        }
        const std::size_t kv_width = std::size_t(c.kv_heads) * c.head_dim;
        std::uint64_t kv_total = 0;
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::laguna::LagunaLayer& w = lag_layers[static_cast<std::size_t>(l)];
            w.heads = c.heads[static_cast<std::size_t>(l)];
            w.q_dim = w.heads * c.head_dim;
            w.dense = l < c.leading_dense;
            w.swa = c.window > 0 &&
                    (c.swa_pattern.empty()
                         ? (l % c.swa_period) != 0
                         : c.swa_pattern[static_cast<std::size_t>(l)] != 0);
            w.attn_norm = &tensor(p + "attn_norm.weight");
            w.attn_q = lag_quant_or_pin(&tensor(p + "attn_q.weight"));
            w.attn_k = lag_quant_or_pin(&tensor(p + "attn_k.weight"));
            w.attn_v = lag_quant_or_pin(&tensor(p + "attn_v.weight"));
            w.attn_output = lag_quant_or_pin(&tensor(p + "attn_output.weight"));
            w.attn_gate = &tensor(p + "attn_gate.weight");
            w.q_norm = &tensor(p + "attn_q_norm.weight");
            w.k_norm = &tensor(p + "attn_k_norm.weight");
            w.ffn_norm = &tensor(p + "ffn_norm.weight");
            if (w.attn_gate->dims.size() != 2 ||
                static_cast<int>(w.attn_gate->dims[1]) != w.heads)
                throw std::runtime_error("laguna: only per-head attention gating is supported");
            copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            copy_tensor_f32_to_device(*w.q_norm, w.q_norm_dev);
            copy_tensor_f32_to_device(*w.k_norm, w.k_norm_dev);
            copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
            if (w.dense) {
                w.ffn_gate = lag_quant_or_pin(&tensor(p + "ffn_gate.weight"));
                w.ffn_up = lag_quant_or_pin(&tensor(p + "ffn_up.weight"));
                w.ffn_down = lag_quant_or_pin(&tensor(p + "ffn_down.weight"));
            } else {
                w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
                w.ffn_exp_probs_b = &tensor(p + "exp_probs_b.bias");
                w.ffn_gate_exps = &tensor(p + "ffn_gate_exps.weight");
                w.ffn_up_exps = &tensor(p + "ffn_up_exps.weight");
                w.ffn_down_exps = &tensor(p + "ffn_down_exps.weight");
                w.ffn_gate_shexp = lag_quant_or_pin(&tensor(p + "ffn_gate_shexp.weight"));
                w.ffn_up_shexp = lag_quant_or_pin(&tensor(p + "ffn_up_shexp.weight"));
                w.ffn_down_shexp = lag_quant_or_pin(&tensor(p + "ffn_down_shexp.weight"));
                copy_tensor_f32_to_device(*w.ffn_exp_probs_b, w.router_bias_dev);
            }
            int rows = max_context;
            int cache_rows = 0;
            if (w.swa && c.window > 0 && generic_rot_k_bits != 128 &&
                generic_rot_k_bits != 129) {
                const int need = c.window + std::max(chunk_capacity, 8) + 8;
                int ring = 1;
                while (ring < need && ring < max_context) ring <<= 1;
                if (ring < max_context) {
                    rows = ring;
                    cache_rows = ring;
                }
            }
            w.cache_rows = cache_rows;
            if (multi_seq_kv) {
                // Shared scheduler owns all per-sequence/per-layer page tables and pool pages.
            } else if (lag_kv_evict) {
                const int pages = (rows + lag_kv_tpp - 1) / lag_kv_tpp;
                lag_pool_tid[static_cast<std::size_t>(l)] =
                    kv_pool.add_table(pages, stream, "laguna_kv_page_table");
                kv_total += static_cast<std::uint64_t>(pages) * sizeof(std::uint64_t);
            } else {
                const std::size_t flat_kv_alloc =
                    static_cast<std::size_t>(rows) * kv_width * sizeof(std::uint16_t);
                const std::size_t k_kv_alloc_bytes =
                    generic_kv_rot4
                        ? ops::ggml::kv_rot_bytes(rows, c.kv_heads, c.head_dim,
                                                  generic_rot_k_bits)
                        : flat_kv_alloc;
                const std::size_t v_kv_alloc_bytes =
                    generic_kv_rot4
                        ? ops::ggml::kv_rot_bytes(rows, c.kv_heads, c.head_dim,
                                                  generic_rot_v_bits)
                        : flat_kv_alloc;
                w.k_cache = DeviceBuffer::allocate(k_kv_alloc_bytes, "laguna_k_cache");
                w.v_cache = DeviceBuffer::allocate(v_kv_alloc_bytes, "laguna_v_cache");
                kv_total += w.k_cache.bytes() + w.v_cache.bytes();
            }
        }
        if (multi_seq_kv) {
            kv_total = multi_seq_kv->pool.allocated_pool_bytes +
                       multi_seq_kv->pool.table_bytes_total();
        }
        kv_bytes_total = kv_total;

        std::size_t logits_rows_cap = std::max<std::size_t>(
            std::max<std::size_t>(8u, dflash_planned
                                         ? static_cast<std::size_t>(dflash_block_size)
                                         : 0u),
            multi_seq_kv ? static_cast<std::size_t>(options.max_sequences) : 0u);
        if (multi_seq_kv) {
            int draft_cap = 0;
            if (dflash_planned) {
                draft_cap = options.dflash_draft_tokens > 0 ? options.dflash_draft_tokens : 3;
                draft_cap = std::min(draft_cap, dflash_block_size - 1);
            } else if (options.lookup_draft_tokens > 0) {
                draft_cap = std::min(7, options.lookup_draft_tokens);
            }
            draft_cap = std::max(0, draft_cap);
            const std::size_t desired = std::min<std::size_t>(
                64u, static_cast<std::size_t>(options.max_sequences) *
                         static_cast<std::size_t>(1 + draft_cap));
            logits_rows_cap = std::max(logits_rows_cap, desired);
            if (dflash_planned && logits_rows_cap > dflash_capture_rows)
                throw std::runtime_error("DFlash: capture rows smaller than verification batch");
        }
        lag_verify_row_cap = static_cast<int>(logits_rows_cap);
        if (argmax_ids_dev.bytes() < logits_rows_cap * 4) {
            argmax_ids_dev = DeviceBuffer::allocate(logits_rows_cap * 4, "argmax_ids");
            argmax_ids_pin = PinnedBuffer::allocate(logits_rows_cap * 4, 0);
        }
        const std::size_t T = std::max<std::size_t>(
            std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), logits_rows_cap),
            multi_seq_kv ? static_cast<std::size_t>(multi_prefill_batch_rows) : 0u);
        const std::size_t H = static_cast<std::size_t>(c.hidden);
        std::size_t max_heads = 0;
        std::size_t max_qdim = 0;
        for (const auto& w : lag_layers) {
            max_heads = std::max<std::size_t>(max_heads, static_cast<std::size_t>(w.heads));
            max_qdim = std::max<std::size_t>(max_qdim, static_cast<std::size_t>(w.q_dim));
        }
        const std::size_t KV = kv_width;
        const std::size_t FF =
            std::max<std::size_t>({static_cast<std::size_t>(c.dense_ff),
                                    static_cast<std::size_t>(c.shared_ff),
                                    static_cast<std::size_t>(c.expert_ff)});
        const std::size_t routes = T * static_cast<std::size_t>(c.top_k);
        x_buf = DeviceBuffer::allocate(T * H * 4, "laguna_x");
        norm_buf = DeviceBuffer::allocate(T * H * 4, "laguna_norm");
        proj_buf = DeviceBuffer::allocate(T * H * 4, "laguna_proj");
        ffn_out_buf = DeviceBuffer::allocate(T * H * 4, "laguna_ffn_out");
        logits_buf = DeviceBuffer::allocate(logits_rows_cap * std::size_t(c.vocab) * 4,
                                            "laguna_logits");
        lag_q_buf = DeviceBuffer::allocate(T * max_qdim * 4, "laguna_q");
        lag_k_buf = DeviceBuffer::allocate(T * KV * 4, "laguna_k");
        lag_v_buf = DeviceBuffer::allocate(T * KV * 4, "laguna_v");
        lag_attn_out_buf = DeviceBuffer::allocate(T * max_qdim * 4, "laguna_attn_out");
        lag_gate_buf = DeviceBuffer::allocate(T * FF * 4, "laguna_gate");
        lag_up_buf = DeviceBuffer::allocate(T * FF * 4, "laguna_up");
        lag_down_buf = DeviceBuffer::allocate(routes * H * 4, "laguna_down");
        lag_grouped_gate = DeviceBuffer::allocate(
            routes * static_cast<std::size_t>(c.expert_ff) * 4, "laguna_grouped_gate");
        route_logits_buf = DeviceBuffer::allocate(
            T * std::max<std::size_t>(static_cast<std::size_t>(c.experts), max_heads) * 4,
            "laguna_router");
        configure_grouped_moe(routes);
        if (kernel_policy_.dense_a8_dot4 || kernel_policy_.moe_a8_dot4) {
            const int dense_k = std::max({c.hidden, static_cast<int>(max_qdim), c.dense_ff});
            configure_quant_i8(static_cast<int>(T), dense_k, static_cast<int>(routes),
                               c.expert_ff);
        }
        route_ids_dev = DeviceBuffer::allocate(routes * 4, "laguna_route_ids");
        route_weights_dev = DeviceBuffer::allocate(routes * 4, "laguna_route_weights");
        grouped_ids_dev = DeviceBuffer::allocate(routes * 4, "laguna_grouped_ids");
        grouped_weights_dev = DeviceBuffer::allocate(routes * 4, "laguna_grouped_weights");
        route_ids_pin = PinnedBuffer::allocate(routes * 4, 0);
        route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
        workspace_bytes_total =
            x_buf.bytes() + norm_buf.bytes() + proj_buf.bytes() + ffn_out_buf.bytes() +
            logits_buf.bytes() + lag_q_buf.bytes() + lag_k_buf.bytes() + lag_v_buf.bytes() +
            lag_attn_out_buf.bytes() + lag_gate_buf.bytes() + lag_up_buf.bytes() +
            lag_down_buf.bytes() + lag_grouped_gate.bytes() + route_logits_buf.bytes() +
            route_ids_dev.bytes() + route_weights_dev.bytes() + grouped_ids_dev.bytes() +
            grouped_weights_dev.bytes() + moe_route_dev.bytes() + moe_meta_dev.bytes() +
            i8_xq_dev.bytes() + i8_sx_dev.bytes() + i8_sumq_dev.bytes() +
            i8_xq2_dev.bytes() + i8_sx2_dev.bytes() + i8_sumq2_dev.bytes() +
            i8_gate_xq_dev.bytes() + i8_gate_sx_dev.bytes() + i8_gate_sumq_dev.bytes() +
            i8_gate_xq2_dev.bytes() + i8_gate_sx2_dev.bytes() + i8_gate_sumq2_dev.bytes() +
            row_src.bytes();
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::laguna::LagunaLayer& w = lag_layers[static_cast<std::size_t>(l)];
            if (w.k_cache.data())
                ROCMINFER_HIP_CHECK(hipMemsetAsync(w.k_cache.data(), 0, w.k_cache.bytes(),
                                                stream.handle()));
            if (w.v_cache.data())
                ROCMINFER_HIP_CHECK(hipMemsetAsync(w.v_cache.data(), 0, w.v_cache.bytes(),
                                                stream.handle()));
        }
        stream.synchronize();

        // Pin signal-path weights first: output head, attention matrices, dense MLP, shared
        // experts, then routers. Routed experts stream through the bounded expert cache.
        cache->pin_tensor(*lag_output);
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::laguna::LagunaLayer& w = lag_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.attn_k);
            cache->pin_tensor(*w.attn_v);
            cache->pin_tensor(*w.attn_q);
            cache->pin_tensor(*w.attn_output);
            cache->pin_tensor(*w.attn_gate);
        }
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::laguna::LagunaLayer& w = lag_layers[static_cast<std::size_t>(l)];
            if (w.dense) {
                cache->pin_tensor(*w.ffn_gate);
                cache->pin_tensor(*w.ffn_up);
                cache->pin_tensor(*w.ffn_down);
            } else {
                cache->pin_tensor(*w.ffn_gate_shexp);
                cache->pin_tensor(*w.ffn_up_shexp);
                cache->pin_tensor(*w.ffn_down_shexp);
            }
        }
        for (int l = c.leading_dense; l < c.layers; ++l)
            cache->pin_tensor(*lag_layers[static_cast<std::size_t>(l)].ffn_gate_inp);
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(c.layers));
        for (int l = c.leading_dense; l < c.layers; ++l) {
            const auto& w = lag_layers[static_cast<std::size_t>(l)];
            specs[static_cast<std::size_t>(l)] = {c.experts, w.ffn_gate_exps, w.ffn_up_exps,
                                                  w.ffn_down_exps};
        }
        loaded_profile_ = load_route_profile(specs);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
        if (dflash_planned) load_dflash_model();
}

} // namespace rocminfer
