#include "runtime/gguf_runtime_impl.h"

namespace rocminfer {

void GenericRuntime::Impl::init_qwen4() {
        rocminfer::families::qwen4exp::Qwen4Config& c = q4;
        const int block_count = static_cast<int>(
            gguf.value("qwen4exp.block_count").require_u64("qwen4exp.block_count"));
        const int nextn = gguf.contains("qwen4exp.nextn_predict_layers")
                              ? static_cast<int>(gguf.value("qwen4exp.nextn_predict_layers")
                                                     .require_u64("qwen4exp.nextn_predict_layers"))
                              : 0;
        if (nextn > 1)
            throw std::runtime_error("qwen4exp: only a single nextn/MTP block is supported");
        c.layers = block_count - nextn;
        c.hidden = static_cast<int>(
            gguf.value("qwen4exp.embedding_length").require_u64("qwen4exp.embedding_length"));
        c.hc_streams = static_cast<int>(
            gguf.value("qwen4exp.hyper_connection.count").require_u64("qwen4exp.hyper_connection.count"));
        c.hc_lowrank = static_cast<int>(
            gguf.value("qwen4exp.hyper_connection.low_rank").require_u64("qwen4exp.hyper_connection.low_rank"));
        c.q_heads = static_cast<int>(
            gguf.value("qwen4exp.attention.head_count").require_u64("qwen4exp.attention.head_count"));
        c.kv_heads = static_cast<int>(
            gguf.value("qwen4exp.attention.head_count_kv").require_u64("qwen4exp.attention.head_count_kv"));
        c.head_dim = static_cast<int>(
            gguf.value("qwen4exp.attention.key_length").require_u64("qwen4exp.attention.key_length"));
        c.rope_dim = static_cast<int>(
            gguf.value("qwen4exp.rope.dimension_count").require_u64("qwen4exp.rope.dimension_count"));
        c.rope_theta = static_cast<float>(
            gguf.value("qwen4exp.rope.freq_base").require_f64("qwen4exp.rope.freq_base"));
        c.eps = static_cast<float>(
            gguf.value("qwen4exp.attention.layer_norm_rms_epsilon")
                .require_f64("qwen4exp.attention.layer_norm_rms_epsilon"));
        c.experts = static_cast<int>(
            gguf.value("qwen4exp.expert_count").require_u64("qwen4exp.expert_count"));
        c.top_k = static_cast<int>(
            gguf.value("qwen4exp.expert_used_count").require_u64("qwen4exp.expert_used_count"));
        c.top_k = moe_topk_override(c.top_k);
        c.expert_ff = static_cast<int>(
            gguf.value("qwen4exp.expert_feed_forward_length")
                .require_u64("qwen4exp.expert_feed_forward_length"));
        c.shared_ff = static_cast<int>(
            gguf.value("qwen4exp.expert_shared_feed_forward_length")
                .require_u64("qwen4exp.expert_shared_feed_forward_length"));
        c.gdn_k_heads = static_cast<int>(
            gguf.value("qwen4exp.ssm.group_count").require_u64("qwen4exp.ssm.group_count"));
        c.gdn_v_heads = static_cast<int>(
            gguf.value("qwen4exp.ssm.time_step_rank").require_u64("qwen4exp.ssm.time_step_rank"));
        c.gdn_head_dim = static_cast<int>(
            gguf.value("qwen4exp.ssm.state_size").require_u64("qwen4exp.ssm.state_size"));
        c.gdn_conv = static_cast<int>(
            gguf.value("qwen4exp.ssm.conv_kernel").require_u64("qwen4exp.ssm.conv_kernel"));
        if (gguf.contains("qwen4exp.ssm.output_gate")) {
            const std::string gate =
                gguf.value("qwen4exp.ssm.output_gate").require_string("qwen4exp.ssm.output_gate");
            if (gate == "silu") c.gdn_gate_silu = true;
            else if (gate == "sigmoid") c.gdn_gate_silu = false;
            else throw std::runtime_error("qwen4exp: unknown ssm.output_gate");
        }
        if (const char* gs = std::getenv("ROCMINFER_RDNA2_GDN_SILU")) c.gdn_gate_silu = gs[0] != '0';
        c.idx_heads = static_cast<int>(
            gguf.value("qwen4exp.attention.indexer.head_count")
                .require_u64("qwen4exp.attention.indexer.head_count"));
        c.idx_dim = static_cast<int>(
            gguf.value("qwen4exp.attention.indexer.key_length")
                .require_u64("qwen4exp.attention.indexer.key_length"));
        c.idx_topk = static_cast<int>(
            gguf.value("qwen4exp.attention.indexer.top_k")
                .require_u64("qwen4exp.attention.indexer.top_k"));
        c.idx_block = 4;
        if (c.layers <= 0 || c.hidden <= 0 || c.hc_streams <= 0 || c.hc_streams > 8 ||
            c.hc_lowrank <= 0 || c.q_heads <= 0 || c.kv_heads <= 0 ||
            c.q_heads % c.kv_heads != 0 || c.head_dim <= 0 || c.head_dim > 512 ||
            c.rope_dim <= 0 || c.rope_dim > c.head_dim || (c.rope_dim & 1) != 0 ||
            c.experts <= 0 || c.experts > 512 || c.top_k <= 0 || c.top_k > 32 ||
            c.top_k > c.experts || c.expert_ff <= 0 || c.shared_ff <= 0 ||
            c.gdn_k_heads <= 0 || c.gdn_v_heads <= 0 || c.gdn_head_dim != 128 ||
            c.gdn_conv != 4 || c.idx_heads <= 0 || c.idx_dim <= 0 || c.idx_dim > 128 ||
            c.idx_topk <= 0)
            throw std::runtime_error("qwen4exp: unsupported geometry");
        if (c.idx_topk % c.idx_block != 0)
            throw std::runtime_error("qwen4exp: indexer top_k is not a multiple of block size");
        c.idx_budget_blocks = c.idx_topk / c.idx_block;
        if (gguf.contains("qwen4exp.attention.recurrent_layers")) {
            const auto& rl = gguf.value("qwen4exp.attention.recurrent_layers");
            if (rl.type != artifact::GgufValueType::Array ||
                rl.array_element != artifact::GgufValueType::Bool ||
                static_cast<int>(rl.bools.size()) < c.layers)
                throw std::runtime_error("qwen4exp: recurrent_layers metadata mismatch");
            c.recurrent.resize(static_cast<std::size_t>(c.layers));
            for (int l = 0; l < c.layers; ++l)
                c.recurrent[static_cast<std::size_t>(l)] =
                    rl.bools[static_cast<std::size_t>(l)] != 0;
        } else if (gguf.contains("qwen4exp.full_attention_interval")) {
            const int interval = static_cast<int>(
                gguf.value("qwen4exp.full_attention_interval")
                    .require_u64("qwen4exp.full_attention_interval"));
            if (interval <= 0) throw std::runtime_error("qwen4exp: invalid full_attention_interval");
            c.recurrent.resize(static_cast<std::size_t>(c.layers));
            for (int l = 0; l < c.layers; ++l)
                c.recurrent[static_cast<std::size_t>(l)] = ((l + 1) % interval) != 0;
        } else {
            c.recurrent.resize(static_cast<std::size_t>(c.layers));
            for (int l = 0; l < c.layers; ++l) {
                const std::string bp = "blk." + std::to_string(l) + ".";
                const bool has_qsa =
                    gguf.has_tensor(bp + "attn_q.weight") ||
                    gguf.has_tensor(bp + "attn_qkv.weight") ||
                    gguf.has_tensor(bp + "attn_qkv_gate.weight");
                const bool is_qsa = gguf.has_tensor(bp + "attn_q.weight");
                if (!has_qsa)
                    throw std::runtime_error("qwen4exp: cannot classify layer " +
                                             std::to_string(l));
                c.recurrent[static_cast<std::size_t>(l)] = !is_qsa;
            }
        }
        for (int l = 0; l < c.layers; ++l) {
            const std::string bp = "blk." + std::to_string(l) + ".";
            const bool tensor_qsa = gguf.has_tensor(bp + "attn_q.weight");
            if (tensor_qsa == c.recurrent[static_cast<std::size_t>(l)])
                throw std::runtime_error("qwen4exp: recurrent_layers disagrees with tensors");
        }
        const int max_visible_blocks = max_context / c.idx_block;
        c.qsa_sparse = c.idx_budget_blocks < max_visible_blocks;
        {
            const bool qsa_paged = kv_paged_env || kv_pool_pages_cfg > 0;
            const bool qsa_int8 = std::getenv("ROCMINFER_RDNA2_KV_INT8") != nullptr;
            if (qsa_paged && qsa_int8)
                throw std::runtime_error(
                    "qwen4exp: paged KV does not combine with KV_INT8");
            if (qsa_paged && generic_kv_rot4 && !q4_rot_bits_paged_ok(generic_rot_k_bits, generic_rot_v_bits))
                throw std::runtime_error(
                    "qwen4exp: paged KV supports only ROT 2/4/8-bit K/V "
                    "(rot2/rot4/rot8/k4v8/k8v4); got mode '" +
                    generic_kv_mode_name + "'");
            if (!qsa_paged && c.qsa_sparse && generic_kv_rot4) {
                const bool bits_ok =
                    (generic_rot_k_bits == 2 && generic_rot_v_bits == 2) ||
                    ((generic_rot_k_bits == 4 || generic_rot_k_bits == 8) &&
                     (generic_rot_v_bits == 4 || generic_rot_v_bits == 8)) ||
                    (generic_rot_k_bits == 130 &&
                     (generic_rot_v_bits == 131 || generic_rot_v_bits == 132)) ||
                    (generic_rot_v_bits == 16 &&
                     (generic_rot_k_bits == 16 || generic_rot_k_bits == 32 ||
                      generic_rot_k_bits == 64 || generic_rot_k_bits == 96)) ||
                    (generic_rot_k_bits == 48 && generic_rot_v_bits == 48) ||
                    ((generic_rot_k_bits == 128 || generic_rot_k_bits == 129) &&
                     generic_rot_v_bits == 128);
                if (!bits_ok)
                    throw std::runtime_error(
                        "qwen4exp: QSA sparse selection does not support flat KV mode '" +
                        generic_kv_mode_name + "'");
            }
        }

        // PLE metadata.
        const auto& ple_layers = gguf.value("qwen4exp.ple.layers").require_ints("qwen4exp.ple.layers");
        if (ple_layers.size() != 1) throw std::runtime_error("qwen4exp: expected one PLE layer");
        c.ple_layer = static_cast<int>(ple_layers[0]);
        if (c.ple_layer < 0 || c.ple_layer >= c.layers ||
            !c.recurrent[static_cast<std::size_t>(c.ple_layer)])
            throw std::runtime_error("qwen4exp: PLE layer must be a recurrent layer");
        c.ple_ngram = static_cast<int>(
            gguf.value("qwen4exp.ple.ngram_size").require_u64("qwen4exp.ple.ngram_size"));
        c.ple_heads_per_ngram = static_cast<int>(
            gguf.value("qwen4exp.ple.heads_per_ngram").require_u64("qwen4exp.ple.heads_per_ngram"));
        c.ple_head_dim = static_cast<int>(
            gguf.value("qwen4exp.embedding_length_per_layer_input")
                .require_u64("qwen4exp.embedding_length_per_layer_input"));
        if (gguf.contains("qwen4exp.ple.conv_kernel"))
            c.ple_conv_kernel = static_cast<int>(
                gguf.value("qwen4exp.ple.conv_kernel").require_u64("qwen4exp.ple.conv_kernel"));
        c.ple_heads = (c.ple_ngram - 1) * c.ple_heads_per_ngram;
        c.ple_eos = static_cast<int>(
            gguf.value("qwen4exp.ple.eos_token_id").require_i64("qwen4exp.ple.eos_token_id"));
        c.ple_multipliers = gguf.value("qwen4exp.ple.layer_multipliers")
                                .require_ints("qwen4exp.ple.layer_multipliers");
        c.ple_offsets = gguf.value("qwen4exp.ple.head_offsets")
                            .require_ints("qwen4exp.ple.head_offsets");
        c.ple_vocab_sizes = gguf.value("qwen4exp.ple.head_vocab_sizes")
                                .require_ints("qwen4exp.ple.head_vocab_sizes");
        if (c.ple_heads <= 0 || c.ple_head_dim <= 0 || c.ple_ngram != 3 ||
            c.ple_conv_kernel != 4 || c.ple_heads_per_ngram <= 0 ||
            c.ple_heads * c.ple_head_dim != c.hidden ||
            static_cast<int>(c.ple_multipliers.size()) != c.ple_ngram ||
            static_cast<int>(c.ple_offsets.size()) != c.ple_heads ||
            static_cast<int>(c.ple_vocab_sizes.size()) != c.ple_heads)
            throw std::runtime_error("qwen4exp: unsupported PLE geometry");

        c.tok_embd = &tensor("token_embd.weight");
        c.output = &tensor("output.weight");
        c.ple_table = &tensor("per_layer_token_embd.weight");
        c.output_hc_up = &tensor("output_hc_up.weight");
        c.output_hc_down = &tensor("output_hc_down.weight");
        if (c.tok_embd->dims.size() != 2 || c.tok_embd->dims[0] != std::uint64_t(c.hidden))
            throw std::runtime_error("qwen4exp: token_embd shape mismatch");
        c.vocab = static_cast<int>(c.tok_embd->dims[1]);
        if (c.output->dims.size() != 2 || c.output->dims[1] != std::uint64_t(c.vocab))
            throw std::runtime_error("qwen4exp: output shape mismatch");
        const TensorMeta tm = meta_of(*c.ple_table);
        if (c.ple_table->dims.size() != 2 || c.ple_table->dims[0] != std::uint64_t(c.ple_head_dim) ||
            tm.row_bytes == 0)
            throw std::runtime_error("qwen4exp: unexpected PLE table layout");
        (void)gemm_type_id(c.ple_table->type);
        for (int h = 0; h < c.ple_heads; ++h) {
            if (c.ple_vocab_sizes[static_cast<std::size_t>(h)] == 0 ||
                c.ple_offsets[static_cast<std::size_t>(h)] +
                        c.ple_vocab_sizes[static_cast<std::size_t>(h)] >
                    tm.rows)
                throw std::runtime_error("qwen4exp: PLE head exceeds table");
        }
        copy_tensor_f32_to_device(tensor("output_hc_norm.weight"), q4_output_hc_norm_dev);

        // RoPE frequencies for the partial 64-dim NeoX rotation.
        {
            std::vector<float> inv(static_cast<std::size_t>(c.rope_dim) / 2);
            for (std::size_t i = 0; i < inv.size(); ++i)
                inv[i] = static_cast<float>(
                    1.0 / std::pow(double(c.rope_theta), 2.0 * double(i) / c.rope_dim));
            upload_vector_f32(inv, q4_freq_dev, "qwen4_freq");
        }

        // Qwen4 wide rows: the old 1024-row cap was driven by the 128 KiB
        // grouped-MoE meta slot overflow (falling back to a Block32 matmul
        // double-buffer read bug) at T>1024. Both are fixed; cap only by the
        // 512 KiB route-meta capacity (4096 rows at top-10).
        chunk_capacity = std::max(1, std::min(chunk_capacity, 4096));
        multi_prefill_batch_rows = 0;
        if (options.max_sequences > 1) {
            multi_prefill_batch_rows =
                std::max(1, std::min(128, options.max_sequences * chunk_capacity));
        }
        q4_attn_count = 0;
        for (int l = 0; l < c.layers; ++l)
            if (!c.recurrent[static_cast<std::size_t>(l)]) ++q4_attn_count;
        q4_attn_slot.assign(static_cast<std::size_t>(c.layers), -1);
        if (options.max_sequences > 1) {
            const std::size_t row_bytes =
                static_cast<std::size_t>(c.kv_heads) * static_cast<std::size_t>(c.head_dim) * 2;
            if (2 * row_bytes > 4096)
                throw std::runtime_error("qwen4 multi seq KV: KV row pair exceeds a 4 KiB page");
            multi_seq_layers = q4_attn_count;
            multi_seq_tpp = std::max(1, static_cast<int>(4096 / (2 * row_bytes)));
            multi_seq_logical_pages = (max_context + multi_seq_tpp - 1) / multi_seq_tpp;
            const int total_pages =
                options.max_sequences * multi_seq_layers * multi_seq_logical_pages;
            multi_seq_pool_pages = kv_pool_pages_cfg > 0 ? kv_pool_pages_cfg : total_pages;
            if (multi_seq_pool_pages < multi_seq_logical_pages)
                throw std::runtime_error(
                    "qwen4 multi-sequence KV pool pages (" +
                    std::to_string(multi_seq_pool_pages) +
                    ") smaller than per-layer logical pages (" +
                    std::to_string(multi_seq_logical_pages) + ")");
            multi_seq_kv = std::make_unique<MultiSeqPagedKvScheduler>();
            multi_seq_kv->init(device, stream, trace, options.max_sequences, multi_seq_layers,
                               multi_seq_logical_pages, multi_seq_pool_pages, multi_seq_tpp,
                               "qwen4_multi_kv_table");
        }
        q4_kv_paged = !multi_seq_kv && (kv_paged_env || kv_pool_pages_cfg > 0);
        q4_kv_evict = q4_kv_paged && kv_pool_pages_cfg > 0;
        q4_kv_paged_rot = q4_kv_paged && generic_kv_rot4 && q4_rot_bits_paged_ok(generic_rot_k_bits, generic_rot_v_bits);
        q4_kv_int8 = !multi_seq_kv && !q4_kv_paged &&
                     std::getenv("ROCMINFER_RDNA2_KV_INT8") != nullptr;
        q4_kv_rot4 = !multi_seq_kv && !q4_kv_paged && !q4_kv_int8 && generic_kv_rot4;
        q4_rot_k_bits =
            (q4_kv_rot4 || q4_kv_paged_rot) ? generic_rot_k_bits : 0;
        q4_rot_v_bits =
            (q4_kv_rot4 || q4_kv_paged_rot) ? generic_rot_v_bits : 0;
        q4_kv_mode_name =
            (q4_kv_rot4 || q4_kv_paged_rot) ? generic_kv_mode_name : std::string();
        if (q4_kv_paged) {
            if (q4_kv_paged_rot) {
                const std::uint64_t sb = q4_paged_rot_slot_bytes_fn(
                    static_cast<std::uint64_t>(c.kv_heads),
                    static_cast<std::uint64_t>(c.head_dim), q4_rot_k_bits, q4_rot_v_bits);
                if (sb == 0 || sb > 4096)
                    throw std::runtime_error(
                        "qwen4 paged ROT KV: token slot exceeds a 4 KiB page");
                q4_kv_tpp = std::max(1, static_cast<int>(4096 / sb));
            } else {
                const std::size_t row_bytes =
                    static_cast<std::size_t>(c.kv_heads) * static_cast<std::size_t>(c.head_dim) * 2;
                if (2 * row_bytes > 4096)
                    throw std::runtime_error("qwen4 paged KV: KV row pair exceeds a 4 KiB page");
                q4_kv_tpp = std::max(1, static_cast<int>(4096 / (2 * row_bytes)));
            }
        }
        q4_verify_max_rows = std::max(
            1, std::min(8, std::max(options.lookup_draft_tokens, options.mtp_draft_tokens) + 1));
        q4_layers.resize(static_cast<std::size_t>(c.layers));
        if (q4_kv_paged_rot && q4_rot_k_bits == 130) {
            // KIVI needs the FP32 residual window and 32-token K group scales outside the
            // per-token page slots; one pair per layer.
            const std::size_t win_bytes =
                std::size_t(32) * static_cast<std::size_t>(c.kv_heads) *
                static_cast<std::size_t>(c.head_dim) * 4u;
            const std::size_t gsc_bytes =
                std::size_t(max_context / 32) * static_cast<std::size_t>(c.kv_heads) *
                static_cast<std::size_t>(c.head_dim) * 2u * 4u;
            for (auto& w : q4_layers) {
                w.kivi_k_window = DeviceBuffer::allocate(win_bytes, "q4_kivi_kwin");
                w.kivi_v_window = DeviceBuffer::allocate(win_bytes, "q4_kivi_vwin");
                w.kivi_k_group_scales = DeviceBuffer::allocate(gsc_bytes, "q4_kivi_kgs");
                w.kivi_k_window.zero(stream);
                w.kivi_v_window.zero(stream);
                w.kivi_k_group_scales.zero(stream);
            }
        }
        int q4_attn_slot_next = 0;
        if (q4_kv_evict) {
            const int max_table_pages = (max_context + 32 + q4_kv_tpp - 1) / q4_kv_tpp;
            kv_pool.init(device, stream, trace, kv_pool_pages_cfg, max_table_pages);
            q4_pool_tid.assign(static_cast<std::size_t>(c.layers) + 1, -1);
        } else if (q4_kv_paged) {
            q4_paged_host.assign(static_cast<std::size_t>(c.layers) + 1, {});
            q4_paged_dev.resize(static_cast<std::size_t>(c.layers) + 1);
            q4_paged_pin.resize(static_cast<std::size_t>(c.layers) + 1);
        }
        std::uint64_t kv_bytes = 0;
        auto alloc_paged_table = [&](int layer, int rows) {
            const int pages = (rows + q4_kv_tpp - 1) / q4_kv_tpp;
            const int segments = (pages + 15) / 16;
            const std::size_t bytes = static_cast<std::size_t>(segments) * 8;
            q4_paged_host[static_cast<std::size_t>(layer)].assign(
                static_cast<std::size_t>(segments), 0);
            q4_paged_dev[static_cast<std::size_t>(layer)] =
                DeviceBuffer::allocate(bytes, "qwen4_kv_page_table");
            q4_paged_pin[static_cast<std::size_t>(layer)] =
                PinnedBuffer::allocate(bytes, 0);
            std::memset(q4_paged_pin[static_cast<std::size_t>(layer)].data(), 0, bytes);
            kv_bytes += bytes;
        };
        if (q4_kv_evict) {
            const int pages = (max_context + q4_kv_tpp - 1) / q4_kv_tpp;
            for (int l = 0; l < c.layers; ++l) {
                if (!c.recurrent[static_cast<std::size_t>(l)]) {
                    q4_pool_tid[static_cast<std::size_t>(l)] =
                        kv_pool.add_table(pages, stream, "qwen4_kv_page_table");
                    kv_bytes += static_cast<std::uint64_t>(pages) * sizeof(std::uint64_t);
                }
            }
        } else if (q4_kv_paged) {
            for (int l = 0; l < c.layers; ++l)
                if (!c.recurrent[static_cast<std::size_t>(l)])
                    alloc_paged_table(l, max_context);
        }
        auto optional_tensor = [&](const std::string& name) -> const GgufTensor* {
            return gguf.has_tensor(name) ? &tensor(name) : nullptr;
        };
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::qwen4exp::Qwen4Layer& w = q4_layers[static_cast<std::size_t>(l)];
            w.recurrent = c.recurrent[static_cast<std::size_t>(l)];
            w.hc_attn_norm = &tensor(p + "hc_attn_norm.weight");
            w.hc_attn_up = &tensor(p + "hc_attn_up.weight");
            w.hc_attn_down_inject = optional_tensor(p + "hc_attn_down_inject.weight");
            if (!w.hc_attn_down_inject) {
                w.hc_attn_down = &tensor(p + "hc_attn_down.weight");
                w.hc_attn_inject = &tensor(p + "hc_attn_inject.weight");
            }
            w.hc_ffn_norm = &tensor(p + "hc_ffn_norm.weight");
            w.hc_ffn_up = &tensor(p + "hc_ffn_up.weight");
            w.hc_ffn_down_inject = optional_tensor(p + "hc_ffn_down_inject.weight");
            if (!w.hc_ffn_down_inject) {
                w.hc_ffn_down = &tensor(p + "hc_ffn_down.weight");
                w.hc_ffn_inject = &tensor(p + "hc_ffn_inject.weight");
            }
            copy_tensor_f32_to_device(*w.hc_attn_norm, w.hc_attn_norm_dev);
            copy_tensor_f32_to_device(*w.hc_ffn_norm, w.hc_ffn_norm_dev);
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
            if (w.recurrent) {
                w.attn_qkv_gate = optional_tensor(p + "attn_qkv_gate.weight");
                if (!w.attn_qkv_gate) {
                    w.attn_qkv = &tensor(p + "attn_qkv.weight");
                    w.attn_gate = &tensor(p + "attn_gate.weight");
                }
                w.ssm_beta_alpha = optional_tensor(p + "ssm_beta_alpha.weight");
                if (!w.ssm_beta_alpha) {
                    w.ssm_beta = &tensor(p + "ssm_beta.weight");
                    w.ssm_alpha = &tensor(p + "ssm_alpha.weight");
                }
                w.ssm_out = &tensor(p + "ssm_out.weight");
                w.ssm_conv1d = &tensor(p + "ssm_conv1d.weight");
                copy_tensor_f32_to_device(*w.ssm_conv1d, w.ssm_conv_dev);
                copy_tensor_f32_to_device(tensor(p + "ssm_a"), w.ssm_a_dev);
                copy_tensor_f32_to_device(tensor(p + "ssm_dt.bias"), w.ssm_dt_dev);
                copy_tensor_f32_to_device(tensor(p + "ssm_norm.weight"), w.ssm_norm_dev);
                if (!multi_seq_kv) {
                    w.conv_state = DeviceBuffer::allocate(
                        std::size_t(c.gdn_conv - 1) * (2 * c.gdn_k_heads + c.gdn_v_heads) *
                            c.gdn_head_dim * 4,
                        "qwen4_gdn_conv");
                    w.recurrent_state = DeviceBuffer::allocate(
                        std::size_t(c.gdn_v_heads) * c.gdn_head_dim * c.gdn_head_dim * 4,
                        "qwen4_gdn_state");
                    kv_bytes += w.conv_state.bytes() + w.recurrent_state.bytes();
                }
            } else {
                w.attn_q = &tensor(p + "attn_q.weight");
                w.attn_k = &tensor(p + "attn_k.weight");
                w.attn_v = &tensor(p + "attn_v.weight");
                w.attn_output = &tensor(p + "attn_output.weight");
                copy_tensor_f32_to_device(tensor(p + "attn_q_norm.weight"), w.q_norm_dev);
                copy_tensor_f32_to_device(tensor(p + "attn_k_norm.weight"), w.k_norm_dev);
                w.idx_q_proj = &tensor(p + "indexer.q_proj.weight");
                w.idx_k_proj = &tensor(p + "indexer.k_proj.weight");
                copy_tensor_f32_to_device(tensor(p + "indexer.q_norm.weight"), w.idx_q_norm_dev);
                copy_tensor_f32_to_device(tensor(p + "indexer.k_norm.weight"), w.idx_k_norm_dev);
                if (multi_seq_kv) {
                    q4_attn_slot[static_cast<std::size_t>(l)] = q4_attn_slot_next++;
                } else if (!q4_kv_paged) {
                    const std::size_t kv_row = std::size_t(c.kv_heads) * c.head_dim * 2;
                    std::size_t k_alloc = static_cast<std::size_t>(max_context) * kv_row;
                    std::size_t v_alloc = k_alloc;
                    if (q4_kv_int8) {
                        const std::size_t data =
                            (static_cast<std::size_t>(max_context) * c.kv_heads *
                                 static_cast<std::size_t>(c.head_dim) + 3) &
                            ~std::size_t(3);
                        k_alloc = v_alloc =
                            data + static_cast<std::size_t>(max_context) * c.kv_heads * 4;
                    } else if (q4_kv_rot4) {
                        k_alloc = ops::ggml::kv_rot_bytes(max_context, c.kv_heads,
                                                          c.head_dim, q4_rot_k_bits);
                        v_alloc = ops::ggml::kv_rot_bytes(max_context, c.kv_heads,
                                                          c.head_dim, q4_rot_v_bits);
                    }
                    w.k_cache = DeviceBuffer::allocate(k_alloc, "qwen4_k_cache");
                    w.v_cache = DeviceBuffer::allocate(v_alloc, "qwen4_v_cache");
                    kv_bytes += w.k_cache.bytes() + w.v_cache.bytes();
                }
            }
            if (l == c.ple_layer) {
                w.ple_module = 0;
                w.ple_key = &tensor(p + "ple_key.weight");
                w.ple_value = &tensor(p + "ple_value.weight");
                w.ple_conv1d = &tensor(p + "ple_conv1d.weight");
                copy_tensor_f32_to_device(tensor(p + "ple_norm_key.weight"), w.ple_norm_key_dev);
                copy_tensor_f32_to_device(tensor(p + "ple_norm_query.weight"),
                                          w.ple_norm_query_dev);
                copy_tensor_f32_to_device(tensor(p + "ple_norm_conv.weight"), w.ple_norm_conv_dev);
                copy_tensor_f32_to_device(*w.ple_conv1d, w.ple_conv_dev);
            }
        }
        if (multi_seq_kv) {
            const std::size_t conv_layer_bytes =
                std::size_t(c.gdn_conv - 1) *
                std::size_t(2 * c.gdn_k_heads + c.gdn_v_heads) *
                std::size_t(c.gdn_head_dim) * 4u;
            const std::size_t rec_layer_bytes =
                std::size_t(c.gdn_v_heads) * std::size_t(c.gdn_head_dim) *
                std::size_t(c.gdn_head_dim) * 4u;
            q4_multi_conv_off.assign(static_cast<std::size_t>(c.layers), 0);
            q4_multi_rec_off.assign(static_cast<std::size_t>(c.layers), 0);
            std::size_t coff = 0, roff = 0;
            int nrec = 0;
            for (int l = 0; l < c.layers; ++l) {
                if (!c.recurrent[static_cast<std::size_t>(l)]) continue;
                q4_multi_conv_off[static_cast<std::size_t>(l)] = coff;
                q4_multi_rec_off[static_cast<std::size_t>(l)] = roff;
                coff += conv_layer_bytes;
                roff += rec_layer_bytes;
                ++nrec;
            }
            const std::size_t ple_bytes =
                9u * std::size_t(c.hc_streams) * std::size_t(c.hidden) * 4u;
            const int slots = options.max_sequences;
            q4_state_offload = options.offload_multi_sequence_state;
            q4_layer_conv_bytes = conv_layer_bytes;
            q4_layer_rec_bytes = rec_layer_bytes;
            q4_multi_conv_total_bytes = coff;
            q4_multi_rec_total_bytes = roff;
            q4_multi_ple_bytes = ple_bytes;
            q4_multi_recurrent_layers = nrec;
            q4_host_state_bytes = 0;
            q4_state_h2d_bytes = 0;
            q4_state_d2h_bytes = 0;
            multi_q4_conv.resize(static_cast<std::size_t>(slots));
            multi_q4_rec.resize(static_cast<std::size_t>(slots));
            multi_q4_ple_conv.resize(static_cast<std::size_t>(slots));
            multi_q4_history.assign(static_cast<std::size_t>(slots), {});
            multi_q4_state_ready.assign(static_cast<std::size_t>(slots), 0);
            if (q4_state_offload) {
                multi_q4_conv_host.resize(static_cast<std::size_t>(slots));
                multi_q4_rec_host.resize(static_cast<std::size_t>(slots));
            }
        }

        const std::size_t T = std::max<std::size_t>(
            std::max(static_cast<std::size_t>(chunk_capacity),
                     static_cast<std::size_t>(q4_verify_max_rows)),
            multi_seq_kv ? static_cast<std::size_t>(
                               std::max(options.max_sequences, multi_prefill_batch_rows))
                         : 0u);
        const std::size_t H = static_cast<std::size_t>(c.hidden);
        const std::size_t S = static_cast<std::size_t>(c.hc_streams);
        const std::size_t W = S * H;
        const std::size_t LR = static_cast<std::size_t>(c.hc_lowrank);
        const std::size_t QD = std::size_t(c.q_heads) * c.head_dim;
        const std::size_t GDN_QKV = std::size_t(2 * c.gdn_k_heads + c.gdn_v_heads) * c.gdn_head_dim;
        const std::size_t GDN_V = std::size_t(c.gdn_v_heads) * c.gdn_head_dim;
        const std::size_t QKVZ = GDN_QKV + GDN_V;
        q4_h = DeviceBuffer::allocate(T * W * 4, "qwen4_h");
        q4_xn = DeviceBuffer::allocate(T * W * 4, "qwen4_xn");
        q4_hc_down = DeviceBuffer::allocate(T * (LR + S) * 4, "qwen4_hc_down");
        q4_hc_lo = DeviceBuffer::allocate(T * LR * 4, "qwen4_hc_lo");
        q4_hc_gate = DeviceBuffer::allocate(T * W * 4, "qwen4_hc_gate");
        q4_w_inj = DeviceBuffer::allocate(T * S * 4, "qwen4_w_inj");
        q4_mixed = DeviceBuffer::allocate(T * H * 4, "qwen4_mixed");
        q4_y = DeviceBuffer::allocate(T * H * 4, "qwen4_y");
        q4_ffn_out = DeviceBuffer::allocate(T * H * 4, "qwen4_ffn_out");
        q4_qkvz = DeviceBuffer::allocate(T * QKVZ * 4, "qwen4_qkvz");
        q4_ba = DeviceBuffer::allocate(T * 2 * c.gdn_v_heads * 4, "qwen4_ba");
        q4_beta = DeviceBuffer::allocate(T * c.gdn_v_heads * 4, "qwen4_beta");
        q4_g = DeviceBuffer::allocate(T * c.gdn_v_heads * 4, "qwen4_g");
        q4_rec = DeviceBuffer::allocate(T * GDN_V * 4, "qwen4_rec");
        q4_gated = DeviceBuffer::allocate(T * GDN_V * 4, "qwen4_gated");
        q4_qg = DeviceBuffer::allocate(T * 2 * QD * 4, "qwen4_qg");
        q4_q = DeviceBuffer::allocate(T * QD * 4, "qwen4_q");
        q4_gate = DeviceBuffer::allocate(T * QD * 4, "qwen4_gate");
        q4_k_raw = DeviceBuffer::allocate(T * std::size_t(c.kv_heads) * c.head_dim * 4,
                                          "qwen4_k_raw");
        q4_v_raw = DeviceBuffer::allocate(T * std::size_t(c.kv_heads) * c.head_dim * 4,
                                          "qwen4_v_raw");
        q4_attn_out = DeviceBuffer::allocate(T * QD * 4, "qwen4_attn_out");
        q4_ple_emb = DeviceBuffer::allocate(T * H * 4, "qwen4_ple_emb");
        q4_ple_k_raw = DeviceBuffer::allocate(T * W * 4, "qwen4_ple_k_raw");
        q4_ple_k = DeviceBuffer::allocate(T * W * 4, "qwen4_ple_k");
        q4_ple_q = DeviceBuffer::allocate(T * W * 4, "qwen4_ple_q");
        q4_ple_val = DeviceBuffer::allocate(T * H * 4, "qwen4_ple_val");
        q4_ple_g = DeviceBuffer::allocate(T * W * 4, "qwen4_ple_g");
        q4_ple_n = DeviceBuffer::allocate(T * W * 4, "qwen4_ple_n");
        q4_ple_conv_out = DeviceBuffer::allocate(T * W * 4, "qwen4_ple_conv_out");
        if (!multi_seq_kv)
            q4_ple_conv_state = DeviceBuffer::allocate(9 * W * 4, "qwen4_ple_conv_state");
        const std::size_t routes = T * std::size_t(c.top_k);
        q4_router_logits = DeviceBuffer::allocate(T * std::size_t(c.experts) * 4,
                                                  "qwen4_router_logits");
        q4_route_ids_dev = DeviceBuffer::allocate(routes * 4, "qwen4_route_ids");
        q4_route_weights_dev = DeviceBuffer::allocate(routes * 4, "qwen4_route_weights");
        q4_grouped_ids_dev = DeviceBuffer::allocate(routes * 4, "qwen4_grouped_ids");
        q4_grouped_weights_dev = DeviceBuffer::allocate(routes * 4, "qwen4_grouped_weights");
        // The device prefill histogram copies E counters into route_ids_pin, which
        // can be larger than T*top_k for a small explicit --chunk.
        const std::size_t route_pin_elems =
            std::max(routes, static_cast<std::size_t>(c.experts));
        q4_route_ids_pin = PinnedBuffer::allocate(route_pin_elems * 4, 0);
        q4_route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
        q4_shexp_gate_dev = DeviceBuffer::allocate(T * 4, "qwen4_shexp_gate");
        q4_shexp_out = DeviceBuffer::allocate(T * H * 4, "qwen4_shexp_out");
        const std::size_t EF = static_cast<std::size_t>(c.expert_ff);
        const std::size_t FFBUF =
            std::max<std::size_t>(EF, static_cast<std::size_t>(c.shared_ff));
        q4_gate_buf = DeviceBuffer::allocate(routes * FFBUF * 4, "qwen4_gate");
        q4_up_buf = DeviceBuffer::allocate(routes * FFBUF * 4, "qwen4_up");
        q4_down_buf = DeviceBuffer::allocate(routes * H * 4, "qwen4_down");
        configure_grouped_moe(routes);
        configure_device_moe(c.layers, c.experts, c.top_k, static_cast<int>(routes));
        // T=1 Q8_0 linears quantize their activation in-kernel (no activation scratch bound).
        // Multi-token batches keep the H-wide activation scratch: widening it to W=4H enabled
        // A8 for the wide hyper-connection projections but added one quantize launch per such
        // linear per verify batch, which measured slower overall on this path.
        // Size the A8 activation workspace for the widest dense reduction, not just
        // the hidden width: the attention output projection has k = q_heads * head_dim.
        const int dense_k = std::max({c.hidden, c.q_heads * c.head_dim,
                                      c.kv_heads * c.head_dim,
                                      c.gdn_v_heads * c.gdn_head_dim, c.shared_ff});
        configure_quant_i8(static_cast<int>(T), dense_k, static_cast<int>(routes),
                           c.expert_ff);
        const std::size_t logits_rows_cap = std::max<std::size_t>(
            static_cast<std::size_t>(q4_verify_max_rows),
            multi_seq_kv ? static_cast<std::size_t>(options.max_sequences) : 0u);
        x_buf = DeviceBuffer::allocate(T * H * 4, "qwen4_head_rows");
        logits_buf = DeviceBuffer::allocate(
            logits_rows_cap * std::size_t(c.vocab) * 4, "qwen4_logits");
        {
            const std::size_t need = logits_rows_cap * std::size_t(c.vocab) * 4;
            if (logits_pin.bytes() < need) logits_pin = PinnedBuffer::allocate(need, 0);
        }
        q4_gdn_layer_ids.clear();
        q4_rec_snap_off.assign(static_cast<std::size_t>(c.layers), 0);
        q4_conv_snap_off.assign(static_cast<std::size_t>(c.layers), 0);
        std::uint64_t rec_total = 0, conv_total = 0;
        for (int l = 0; l < c.layers; ++l) {
            const auto& w = q4_layers[static_cast<std::size_t>(l)];
            if (!w.recurrent) continue;
            q4_gdn_layer_ids.push_back(l);
            q4_rec_snap_off[static_cast<std::size_t>(l)] = rec_total;
            q4_conv_snap_off[static_cast<std::size_t>(l)] = conv_total;
            rec_total += w.recurrent_state.bytes();
            conv_total += w.conv_state.bytes();
        }
        if (!multi_seq_kv) {
            if (rec_total > 0) q4_rec_snap = DeviceBuffer::allocate(rec_total, "qwen4_rec_snapshot");
            if (conv_total > 0)
                q4_conv_snap = DeviceBuffer::allocate(conv_total, "qwen4_conv_snapshot");
            q4_ple_conv_snap =
                DeviceBuffer::allocate(q4_ple_conv_state.bytes(), "qwen4_ple_snapshot");
            const std::size_t q4_qkvz_width =
                2u * (static_cast<std::size_t>(c.gdn_k_heads) +
                      static_cast<std::size_t>(c.gdn_v_heads)) *
                static_cast<std::size_t>(c.gdn_head_dim);
            q4_hist_qkvz = DeviceBuffer::allocate(
                static_cast<std::size_t>(c.layers) *
                    static_cast<std::size_t>(q4_verify_max_rows) * q4_qkvz_width * 4,
                "qwen4_verify_qkvz");
            q4_hist_ba = DeviceBuffer::allocate(
                static_cast<std::size_t>(c.layers) *
                    static_cast<std::size_t>(q4_verify_max_rows) *
                    static_cast<std::size_t>(2 * c.gdn_v_heads) * 4,
                "qwen4_verify_ba");
            // Twig factors (U and log path product) per layer/node, plus the accepted-node
            // list, for the accepted-path commit that replaces snapshot + replay.
            q4_twig_u = DeviceBuffer::allocate(
                static_cast<std::size_t>(c.layers) *
                    static_cast<std::size_t>(q4_verify_max_rows) *
                    static_cast<std::size_t>(c.gdn_v_heads * c.gdn_head_dim) * 4,
                "qwen4_twig_u");
            q4_twig_p = DeviceBuffer::allocate(
                static_cast<std::size_t>(c.layers) *
                    static_cast<std::size_t>(q4_verify_max_rows) *
                    static_cast<std::size_t>(c.gdn_v_heads) * 4,
                "qwen4_twig_p");
            q4_twig_nodes = DeviceBuffer::allocate(
                static_cast<std::size_t>(q4_verify_max_rows) * 4, "qwen4_twig_nodes");
            q4_verify_parent = DeviceBuffer::allocate(
                static_cast<std::size_t>(q4_verify_max_rows) * 4, "qwen4_verify_parent");
        }

        // Embedded Qwen4 MTP block (block c.layers): one QSA+MoE layer plus the nextn stem and
        // hyper-connection head. Its routed experts share the bounded WeightCache as an extra
        // layer; its dense weights are pinned beside the main model.
        q4_mtp_available = false;
        std::uint64_t q4_mtp_ws = 0;
        const std::string mtp_pref = "blk." + std::to_string(c.layers) + ".";
        const bool mtp_companion = q4_mtp_gguf != nullptr;
        const bool mtp_block_present =
            gguf.has_tensor(mtp_pref + "nextn.eh_proj.weight") ||
            q4_mtp_ext.find(mtp_pref + "nextn.eh_proj.weight") != q4_mtp_ext.end();
        if (!multi_seq_kv && (nextn == 1 || mtp_companion) &&
            mtp_block_present) {
            q4_mtp_available = true;
            const std::string mp = mtp_pref;
            // The MTP block's tensors come from the target's own file when the block is
            // embedded, or from the standalone shared MTP head when one is given.
            auto mtp_tensor = [&](const std::string& name) -> const GgufTensor& {
                const auto it = q4_mtp_ext.find(name);
                return it != q4_mtp_ext.end() ? it->second : tensor(name);
            };
            auto mtp_optional_tensor = [&](const std::string& name) -> const GgufTensor* {
                const auto it = q4_mtp_ext.find(name);
                return it != q4_mtp_ext.end() ? &it->second : optional_tensor(name);
            };
            rocminfer::families::qwen4exp::Qwen4Layer& mw = q4_mtp_layer;
            mw.recurrent = false;
            mw.ple_module = -1;
            mw.hc_attn_norm = &mtp_tensor(mp + "hc_attn_norm.weight");
            mw.hc_attn_up = &mtp_tensor(mp + "hc_attn_up.weight");
            mw.hc_attn_down_inject = mtp_optional_tensor(mp + "hc_attn_down_inject.weight");
            if (!mw.hc_attn_down_inject) {
                mw.hc_attn_down = &mtp_tensor(mp + "hc_attn_down.weight");
                mw.hc_attn_inject = &mtp_tensor(mp + "hc_attn_inject.weight");
            }
            mw.hc_ffn_norm = &mtp_tensor(mp + "hc_ffn_norm.weight");
            mw.hc_ffn_up = &mtp_tensor(mp + "hc_ffn_up.weight");
            mw.hc_ffn_down_inject = mtp_optional_tensor(mp + "hc_ffn_down_inject.weight");
            if (!mw.hc_ffn_down_inject) {
                mw.hc_ffn_down = &mtp_tensor(mp + "hc_ffn_down.weight");
                mw.hc_ffn_inject = &mtp_tensor(mp + "hc_ffn_inject.weight");
            }
            copy_tensor_f32_to_device(*mw.hc_attn_norm, mw.hc_attn_norm_dev);
            copy_tensor_f32_to_device(*mw.hc_ffn_norm, mw.hc_ffn_norm_dev);
            mw.attn_q = &mtp_tensor(mp + "attn_q.weight");
            mw.attn_k = &mtp_tensor(mp + "attn_k.weight");
            mw.attn_v = &mtp_tensor(mp + "attn_v.weight");
            mw.attn_output = &mtp_tensor(mp + "attn_output.weight");
            copy_tensor_f32_to_device(mtp_tensor(mp + "attn_q_norm.weight"), mw.q_norm_dev);
            copy_tensor_f32_to_device(mtp_tensor(mp + "attn_k_norm.weight"), mw.k_norm_dev);
            mw.ffn_gate_inp = &mtp_tensor(mp + "ffn_gate_inp.weight");
            mw.shexp_gate_inp = &mtp_tensor(mp + "ffn_gate_inp_shexp.weight");
            mw.ffn_gate_shexp = &mtp_tensor(mp + "ffn_gate_shexp.weight");
            mw.ffn_up_shexp = &mtp_tensor(mp + "ffn_up_shexp.weight");
            mw.ffn_down_shexp = &mtp_tensor(mp + "ffn_down_shexp.weight");
            mw.ffn_gate_exps = &mtp_tensor(mp + "ffn_gate_exps.weight");
            mw.ffn_up_exps = &mtp_tensor(mp + "ffn_up_exps.weight");
            mw.ffn_down_exps = &mtp_tensor(mp + "ffn_down_exps.weight");
            copy_tensor_f32_to_device(*mw.shexp_gate_inp, mw.shexp_gate_dev);
            mw.gate_exp_row_bytes = meta_of(*mw.ffn_gate_exps).row_bytes;
            mw.up_exp_row_bytes = meta_of(*mw.ffn_up_exps).row_bytes;
            mw.down_exp_row_bytes = meta_of(*mw.ffn_down_exps).row_bytes;
            const std::size_t mtp_kvwidth =
                static_cast<std::size_t>(c.kv_heads) * static_cast<std::size_t>(c.head_dim);
            const std::size_t mtp_rows = static_cast<std::size_t>(max_context + 32);
            if (q4_kv_paged) {
                if (q4_kv_evict) {
                    const int pages = (max_context + 32 + q4_kv_tpp - 1) / q4_kv_tpp;
                    q4_pool_tid[static_cast<std::size_t>(c.layers)] =
                        kv_pool.add_table(pages, stream, "qwen4_mtp_kv_page_table");
                    kv_bytes += static_cast<std::uint64_t>(pages) * sizeof(std::uint64_t);
                } else {
                    alloc_paged_table(c.layers, max_context + 32);
                }
            } else {
                std::size_t mtp_k_alloc = mtp_rows * mtp_kvwidth * sizeof(std::uint16_t);
                std::size_t mtp_v_alloc = mtp_k_alloc;
                if (q4_kv_int8) {
                    const std::size_t data = (mtp_rows * mtp_kvwidth + 3) & ~std::size_t(3);
                    mtp_k_alloc = mtp_v_alloc = data + mtp_rows * c.kv_heads * 4;
                } else if (q4_kv_rot4) {
                    mtp_k_alloc = ops::ggml::kv_rot_bytes(max_context + 32, c.kv_heads,
                                                          c.head_dim, q4_rot_k_bits);
                    mtp_v_alloc = ops::ggml::kv_rot_bytes(max_context + 32, c.kv_heads,
                                                          c.head_dim, q4_rot_v_bits);
                }
                mw.k_cache = DeviceBuffer::allocate(mtp_k_alloc, "qwen4_mtp_k_cache");
                mw.v_cache = DeviceBuffer::allocate(mtp_v_alloc, "qwen4_mtp_v_cache");
                kv_bytes += mw.k_cache.bytes() + mw.v_cache.bytes();
            }
            q4_mtp_eh_proj = &mtp_tensor(mp + "nextn.eh_proj.weight");
            q4_mtp_hc_head_up = &mtp_tensor(mp + "nextn.hc_head_up.weight");
            q4_mtp_hc_head_down = &mtp_tensor(mp + "nextn.hc_head_down.weight");
            copy_tensor_f32_to_device(mtp_tensor(mp + "nextn.enorm.weight"), q4_mtp_enorm_dev);
            copy_tensor_f32_to_device(mtp_tensor(mp + "nextn.hnorm.weight"), q4_mtp_hnorm_dev);
            copy_tensor_f32_to_device(mtp_tensor(mp + "nextn.hc_head_norm.weight"),
                                      q4_mtp_hc_head_norm_dev);
            const std::size_t MT =
                std::max<std::size_t>(static_cast<std::size_t>(16),
                                      static_cast<std::size_t>(q4_verify_max_rows));
            q4_mtp_cond = DeviceBuffer::allocate(MT * W * 4, "qwen4_mtp_cond");
            q4_mtp_h = DeviceBuffer::allocate(MT * W * 4, "qwen4_mtp_h");
            q4_mtp_carry = DeviceBuffer::allocate(W * 4, "qwen4_mtp_carry");
            q4_mtp_emb = DeviceBuffer::allocate(MT * H * 4, "qwen4_mtp_emb");
            q4_mtp_e_norm = DeviceBuffer::allocate(MT * H * 4, "qwen4_mtp_e_norm");
            q4_mtp_h_norm = DeviceBuffer::allocate(MT * W * 4, "qwen4_mtp_h_norm");
            q4_mtp_concat = DeviceBuffer::allocate(MT * S * 2 * H * 4, "qwen4_mtp_concat");
            q4_mtp_hidden = DeviceBuffer::allocate(MT * H * 4, "qwen4_mtp_hidden");
            q4_mtp_ws = q4_mtp_cond.bytes() + q4_mtp_h.bytes() + q4_mtp_carry.bytes() +
                        q4_mtp_emb.bytes() + q4_mtp_e_norm.bytes() + q4_mtp_h_norm.bytes() +
                        q4_mtp_concat.bytes() + q4_mtp_hidden.bytes();
            q4_mtp_pos = 0;
        }

        q4_qsa_slot.assign(static_cast<std::size_t>(c.layers), -1);
        if (c.qsa_sparse) {
            int qsa_slot_next = 0;
            for (int l = 0; l < c.layers; ++l)
                if (!c.recurrent[static_cast<std::size_t>(l)])
                    q4_qsa_slot[static_cast<std::size_t>(l)] = qsa_slot_next++;
            q4_idx_budget_blocks = c.idx_budget_blocks;
        // Debug knob: shrink the indexer budget so QSA pruning engages at short context
        // (the budget is otherwise fixed by the model's indexer top-k).
        if (const char* bb = std::getenv("ROCMINFER_RDNA2_QSA_BUDGET_BLOCKS")) {
            const int v = std::atoi(bb);
            if (v > 0) q4_idx_budget_blocks = v;
        }
        if (std::getenv("ROCMINFER_RDNA2_MOE_DEBUG"))
            std::fprintf(stderr, "[qsa] budget_blocks=%d idx_block=%d sparse=%d\n",
                         q4_idx_budget_blocks, c.idx_block, int(c.qsa_sparse));
            q4_idx_pooled_slots = max_context / c.idx_block + 1;
            // QSA indexer state (pooled keys + tail) is per sequence: each sequence has its
            // own KV history, so sharing one pooled buffer across a batch corrupts every
            // sequence's selection. Slots are laid out [attention layer][sequence].
            q4_qsa_seq_slots = std::max(1, options.max_sequences);
            const std::size_t slots = static_cast<std::size_t>(std::max(1, q4_attn_count)) *
                                      static_cast<std::size_t>(q4_qsa_seq_slots);
            const std::size_t pooled_bytes =
                slots * static_cast<std::size_t>(q4_idx_pooled_slots) *
                static_cast<std::size_t>(c.idx_dim) * 4u;
            const std::size_t tail_bytes =
                slots * 3u * static_cast<std::size_t>(c.idx_dim) * 4u;
            const std::size_t budget =
                static_cast<std::size_t>(std::max(1, q4_idx_budget_blocks));
            q4_qsa_pooled = DeviceBuffer::allocate(pooled_bytes, "qwen4_qsa_pooled");
            q4_qsa_tail = DeviceBuffer::allocate(tail_bytes, "qwen4_qsa_tail");
            q4_idx_k_raw = DeviceBuffer::allocate(
                T * static_cast<std::size_t>(c.idx_dim) * 4u, "qwen4_idx_k_raw");
            q4_idx_q = DeviceBuffer::allocate(
                T * static_cast<std::size_t>(c.idx_heads) *
                    static_cast<std::size_t>(c.idx_dim) * 4u,
                "qwen4_idx_q");
            q4_idx_scores = DeviceBuffer::allocate(
                T * static_cast<std::size_t>(q4_idx_pooled_slots) * 4u, "qwen4_idx_scores");
            q4_idx_selected = DeviceBuffer::allocate(
                T * budget * 4u, "qwen4_idx_selected");
            q4_idx_counts = DeviceBuffer::allocate(T * 4u, "qwen4_idx_counts");
            q4_idx_selected_pin = PinnedBuffer::allocate(T * budget * 4u, 0);
            q4_idx_counts_pin = PinnedBuffer::allocate(T * 4u, 0);
            q4_qsa_tail_snap = DeviceBuffer::allocate(tail_bytes, "qwen4_qsa_tail_snap");
            q4_hist_idx_k = DeviceBuffer::allocate(
                std::size_t(std::max(1, q4_attn_count)) *
                    static_cast<std::size_t>(q4_verify_max_rows) *
                    static_cast<std::size_t>(c.idx_dim) * 4u,
                "qwen4_hist_idx_k");
            ROCMINFER_HIP_CHECK(hipMemsetAsync(q4_qsa_tail.data(), 0, tail_bytes, stream.handle()));
            ROCMINFER_HIP_CHECK(hipMemsetAsync(q4_qsa_tail_snap.data(), 0, tail_bytes,
                                            stream.handle()));
            kv_bytes += pooled_bytes + tail_bytes;
        }
        if (multi_seq_kv) {
            kv_bytes += multi_seq_kv->pool.allocated_pool_bytes +
                        multi_seq_kv->pool.table_bytes_total();
        }
        workspace_bytes_total =
            q4_h.bytes() + q4_xn.bytes() + q4_hc_down.bytes() + q4_hc_lo.bytes() +
            q4_hc_gate.bytes() + q4_w_inj.bytes() + q4_mixed.bytes() + q4_y.bytes() +
            q4_ffn_out.bytes() + q4_qkvz.bytes() + q4_ba.bytes() + q4_beta.bytes() +
            q4_g.bytes() + q4_rec.bytes() + q4_gated.bytes() + q4_qg.bytes() + q4_q.bytes() +
            q4_gate.bytes() + q4_k_raw.bytes() + q4_v_raw.bytes() + q4_attn_out.bytes() +
            q4_ple_emb.bytes() + q4_ple_k_raw.bytes() + q4_ple_k.bytes() + q4_ple_q.bytes() +
            q4_ple_val.bytes() + q4_ple_g.bytes() + q4_ple_n.bytes() +
            q4_ple_conv_out.bytes() + q4_ple_conv_state.bytes() + q4_router_logits.bytes() +
            q4_route_ids_dev.bytes() + q4_route_weights_dev.bytes() +
            q4_grouped_ids_dev.bytes() + q4_grouped_weights_dev.bytes() +
            q4_shexp_gate_dev.bytes() + q4_shexp_out.bytes() + q4_gate_buf.bytes() +
            q4_up_buf.bytes() + q4_down_buf.bytes() + moe_route_dev.bytes() +
            moe_meta_dev.bytes() + i8_xq_dev.bytes() + i8_sx_dev.bytes() +
            i8_sumq_dev.bytes() + i8_xq2_dev.bytes() + i8_sx2_dev.bytes() +
            i8_sumq2_dev.bytes() + i8_gate_xq_dev.bytes() + i8_gate_sx_dev.bytes() +
            i8_gate_sumq_dev.bytes() + i8_gate_xq2_dev.bytes() + i8_gate_sx2_dev.bytes() +
            i8_gate_sumq2_dev.bytes() + x_buf.bytes() + logits_buf.bytes() + row_src.bytes() +
            q4_mtp_ws + q4_idx_k_raw.bytes() + q4_idx_q.bytes() + q4_idx_scores.bytes() +
            q4_idx_selected.bytes() + q4_idx_counts.bytes() + q4_qsa_tail_snap.bytes() +
            q4_hist_idx_k.bytes() + gemm_split_ws.bytes();
        if (std::getenv("ROCMINFER_RDNA2_MOE_DEBUG")) {
            const std::pair<const char*, std::uint64_t> ws[] = {
                {"h", q4_h.bytes()}, {"xn", q4_xn.bytes()}, {"hc_down", q4_hc_down.bytes()},
                {"hc_lo", q4_hc_lo.bytes()}, {"hc_gate", q4_hc_gate.bytes()},
                {"w_inj", q4_w_inj.bytes()}, {"mixed", q4_mixed.bytes()}, {"y", q4_y.bytes()},
                {"ffn_out", q4_ffn_out.bytes()}, {"qkvz", q4_qkvz.bytes()}, {"ba", q4_ba.bytes()},
                {"beta", q4_beta.bytes()}, {"g", q4_g.bytes()}, {"rec", q4_rec.bytes()},
                {"gated", q4_gated.bytes()}, {"qg", q4_qg.bytes()}, {"q", q4_q.bytes()},
                {"gate", q4_gate.bytes()}, {"k_raw", q4_k_raw.bytes()}, {"v_raw", q4_v_raw.bytes()},
                {"attn_out", q4_attn_out.bytes()}, {"ple_emb", q4_ple_emb.bytes()},
                {"ple_conv_state", q4_ple_conv_state.bytes()}, {"gate_buf", q4_gate_buf.bytes()},
                {"up_buf", q4_up_buf.bytes()}, {"down_buf", q4_down_buf.bytes()},
                {"x_buf", x_buf.bytes()}, {"logits", logits_buf.bytes()},
                {"mtp_ws", q4_mtp_ws}, {"idx_k_raw", q4_idx_k_raw.bytes()},
                {"idx_q", q4_idx_q.bytes()}, {"idx_scores", q4_idx_scores.bytes()},
                {"idx_selected", q4_idx_selected.bytes()},
                {"hist_idx_k", q4_hist_idx_k.bytes()},
                {"i8_xq", i8_xq_dev.bytes()}, {"i8_gate_xq", i8_gate_xq_dev.bytes()}};
            std::fprintf(stderr, "[ws] total %.1f MB T=%d H=%d\n",
                         double(workspace_bytes_total) / 1e6, static_cast<int>(T),
                         static_cast<int>(H));
            for (const auto& e : ws)
                if (e.second > (8u << 20))
                    std::fprintf(stderr, "[ws] %-14s %8.1f MB\n", e.first,
                                 double(e.second) / 1e6);
        }
        kv_bytes_total = kv_bytes;

        // Clear state buffers for a defined zero start.
        if (!multi_seq_kv) {
            for (int l = 0; l < c.layers; ++l) {
                rocminfer::families::qwen4exp::Qwen4Layer& w = q4_layers[static_cast<std::size_t>(l)];
                if (w.recurrent) {
                    ROCMINFER_HIP_CHECK(hipMemsetAsync(w.conv_state.data(), 0,
                                                    w.conv_state.bytes(), stream.handle()));
                    ROCMINFER_HIP_CHECK(hipMemsetAsync(w.recurrent_state.data(), 0,
                                                    w.recurrent_state.bytes(), stream.handle()));
                } else if (!q4_kv_paged) {
                    ROCMINFER_HIP_CHECK(hipMemsetAsync(w.k_cache.data(), 0, w.k_cache.bytes(),
                                                    stream.handle()));
                    ROCMINFER_HIP_CHECK(hipMemsetAsync(w.v_cache.data(), 0, w.v_cache.bytes(),
                                                    stream.handle()));
                }
            }
            ROCMINFER_HIP_CHECK(hipMemsetAsync(q4_ple_conv_state.data(), 0,
                                            q4_ple_conv_state.bytes(), stream.handle()));
        }
        if (q4_mtp_available && !q4_kv_paged) {
            ROCMINFER_HIP_CHECK(hipMemsetAsync(q4_mtp_layer.k_cache.data(), 0,
                                            q4_mtp_layer.k_cache.bytes(), stream.handle()));
            ROCMINFER_HIP_CHECK(hipMemsetAsync(q4_mtp_layer.v_cache.data(), 0,
                                            q4_mtp_layer.v_cache.bytes(), stream.handle()));
        }
        stream.synchronize();

        // Pin all dense non-expert weights in VRAM (the PLE table and token embedding stay
        // disk-backed and are read a row at a time). `allow_requant` marks the tensors whose
        // only consumer is linear(), so `-RQ` may re-encode them into a smaller format.
        cache->pin_tensor(*c.output, true);
        cache->pin_tensor(*c.output_hc_up, true);
        cache->pin_tensor(*c.output_hc_down, true);
        for (int l = 0; l < c.layers; ++l) {
            rocminfer::families::qwen4exp::Qwen4Layer& w = q4_layers[static_cast<std::size_t>(l)];
            cache->pin_tensor(*w.hc_attn_up, true);
            if (w.hc_attn_down_inject) {
                cache->pin_tensor(*w.hc_attn_down_inject, true);
            } else {
                cache->pin_tensor(*w.hc_attn_down, true);
                cache->pin_tensor(*w.hc_attn_inject, true);
            }
            cache->pin_tensor(*w.hc_ffn_up, true);
            if (w.hc_ffn_down_inject) {
                cache->pin_tensor(*w.hc_ffn_down_inject, true);
            } else {
                cache->pin_tensor(*w.hc_ffn_down, true);
                cache->pin_tensor(*w.hc_ffn_inject, true);
            }
            cache->pin_tensor(*w.ffn_gate_inp, true);
            cache->pin_tensor(*w.ffn_gate_shexp, true);
            cache->pin_tensor(*w.ffn_up_shexp, true);
            cache->pin_tensor(*w.ffn_down_shexp, true);
            if (w.recurrent) {
                if (w.attn_qkv_gate) {
                    cache->pin_tensor(*w.attn_qkv_gate, true);
                } else {
                    cache->pin_tensor(*w.attn_qkv, true);
                    cache->pin_tensor(*w.attn_gate, true);
                }
                if (w.ssm_beta_alpha) {
                    cache->pin_tensor(*w.ssm_beta_alpha);
                } else {
                    cache->pin_tensor(*w.ssm_beta);
                    cache->pin_tensor(*w.ssm_alpha);
                }
                cache->pin_tensor(*w.ssm_out);
            } else {
                cache->pin_tensor(*w.attn_q);
                cache->pin_tensor(*w.attn_k);
                cache->pin_tensor(*w.attn_v);
                cache->pin_tensor(*w.attn_output);
                cache->pin_tensor(*w.idx_q_proj);
                cache->pin_tensor(*w.idx_k_proj);
            }
            if (w.ple_module >= 0) {
                cache->pin_tensor(*w.ple_key);
                cache->pin_tensor(*w.ple_value);
            }
        }
        q4_mtp_active = q4_mtp_available && options.mtp_draft_tokens > 0;
        // The DFlash2 companion, when given, is the drafter; the embedded MTP block stands
        // down so that only one drafter runs.
        if (q4_df2_planned) {
            load_qwen4exp_dflash2();
            if (q4_df2_active) q4_mtp_active = false;
        }
        if (q4_mtp_available) {
            // The DFlash2 drafter reuses the nextn block (stem, head and block
            // projections) even when the MTP drafter itself stands down, so the
            // block's dense weights stay pinned whenever the component exists.
            const rocminfer::families::qwen4exp::Qwen4Layer& mw = q4_mtp_layer;
            cache->pin_tensor(*q4_mtp_eh_proj);
            cache->pin_tensor(*q4_mtp_hc_head_up);
            cache->pin_tensor(*q4_mtp_hc_head_down);
            cache->pin_tensor(*mw.hc_attn_up);
            if (mw.hc_attn_down_inject) {
                cache->pin_tensor(*mw.hc_attn_down_inject);
            } else {
                cache->pin_tensor(*mw.hc_attn_down);
                cache->pin_tensor(*mw.hc_attn_inject);
            }
            cache->pin_tensor(*mw.hc_ffn_up);
            if (mw.hc_ffn_down_inject) {
                cache->pin_tensor(*mw.hc_ffn_down_inject);
            } else {
                cache->pin_tensor(*mw.hc_ffn_down);
                cache->pin_tensor(*mw.hc_ffn_inject);
            }
            cache->pin_tensor(*mw.attn_q);
            cache->pin_tensor(*mw.attn_k);
            cache->pin_tensor(*mw.attn_v);
            cache->pin_tensor(*mw.attn_output);
            cache->pin_tensor(*mw.ffn_gate_inp);
            cache->pin_tensor(*mw.ffn_gate_shexp);
            cache->pin_tensor(*mw.ffn_up_shexp);
            cache->pin_tensor(*mw.ffn_down_shexp);
        }
        const int cache_layers = c.layers + (q4_mtp_active ? 1 : 0);
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(cache_layers));
        for (int l = 0; l < c.layers; ++l) {
            const auto& w = q4_layers[static_cast<std::size_t>(l)];
            specs[static_cast<std::size_t>(l)] = {c.experts, w.ffn_gate_exps, w.ffn_up_exps,
                                                  w.ffn_down_exps};
        }
        if (q4_mtp_active) {
            const rocminfer::families::qwen4exp::Qwen4Layer& mw = q4_mtp_layer;
            specs[static_cast<std::size_t>(c.layers)] = {
                c.experts, mw.ffn_gate_exps, mw.ffn_up_exps, mw.ffn_down_exps};
            // The draft block runs two single-token steps per verify batch while each main
            // layer runs the full K-row target batch; cap its share so the main experts keep
            // their VRAM slots until the measured MTP draft route spread justifies more.
            cache->set_vram_quota_cap(c.layers, 64);
        }
        loaded_profile_ = load_route_profile(specs);
        cache->set_dynamic_reserve(c.top_k);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
        // Speculative VRAM prefetch (cross-layer predictor) default ON as of 2026-12-31:
        // with ReBAR zero-copy serving + the staging-window fix, the old 14-25% regression
        // (copy-stream contention) inverted — measured decode 18.3 -> 25.0 tok/s and
        // prefill 121.7 -> 179.1 tok/s on Qwen4-35B at --vram-mib 4096. ROCMINFER_RDNA2_NO_VRAM_PREFETCH=1
        // restores the old off-by-default behavior.
        q4_vram_prefetch = std::getenv("ROCMINFER_RDNA2_NO_VRAM_PREFETCH") == nullptr;
        if (q4_vram_prefetch) {
            q4_pred_counts.assign(
                static_cast<std::size_t>(std::max(0, c.layers - 1)) *
                    static_cast<std::size_t>(c.experts) * static_cast<std::size_t>(c.experts),
                0u);
            q4_pred_last_routes.assign(
                static_cast<std::size_t>(c.layers) * static_cast<std::size_t>(c.top_k), -1);
            q4_pred_scores.assign(static_cast<std::size_t>(c.experts), 0u);
        }
}

} // namespace rocminfer
