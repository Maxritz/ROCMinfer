#include "runtime/gguf_runtime_impl.h"

#include <cstdio>
#include <cstdlib>

namespace rocminfer {

void GenericRuntime::Impl::init_inkling() {
        auto stage = [](const char* label) {
            if (std::getenv("ROCMINFER_RDNA2_INK_INIT_TRACE") != nullptr) {
                std::fprintf(stderr, "[inkling2-init] %s\n", label);
                std::fflush(stderr);
            }
        };
        stage("begin");
        rocminfer::families::inkling2::InklingConfig& c = ink;
        const std::string pre = "inkling2_loop.";
        auto U = [&](const char* suffix) -> std::uint64_t {
            const std::string k = pre + suffix;
            return gguf.value(k).require_u64(k.c_str());
        };
        auto F = [&](const char* suffix) -> double {
            const std::string k = pre + suffix;
            return gguf.value(k).require_f64(k.c_str());
        };
        c.layers = static_cast<int>(U("block_count"));
        c.hidden = static_cast<int>(U("embedding_length"));
        const auto& hc = gguf.value(pre + "attention.head_count")
                             .require_ints((pre + "attention.head_count").c_str());
        const auto& kvc = gguf.value(pre + "attention.head_count_kv")
                              .require_ints((pre + "attention.head_count_kv").c_str());
        if (hc.empty() || kvc.empty())
            throw std::runtime_error("inkling2: empty head_count array");
        c.q_heads = static_cast<int>(hc[0]);
        c.kv_heads = static_cast<int>(kvc[0]);
        for (std::uint64_t v : hc)
            if (static_cast<int>(v) != c.q_heads)
                throw std::runtime_error("inkling2: per-layer query heads differ");
        for (std::uint64_t v : kvc)
            if (static_cast<int>(v) != c.kv_heads)
                throw std::runtime_error("inkling2: per-layer kv heads differ");
        c.head_dim = static_cast<int>(U("attention.key_length"));
        c.eps = static_cast<float>(F("attention.layer_norm_rms_epsilon"));
        c.window = static_cast<int>(U("attention.sliding_window"));
        c.rel = static_cast<int>(U("attention.relative_length"));
        c.rel_extent = static_cast<int>(U("attention.relative_extent"));
        c.qk_clip = static_cast<float>(F("attention.qk_clip"));
        c.rel_clip = static_cast<float>(F("attention.relative_clip"));
        c.log_floor = static_cast<float>(F("attention.log_scale_floor"));
        c.log_alpha = static_cast<float>(F("attention.log_scale_alpha"));
        c.block = static_cast<int>(U("attn_res.block_size"));
        c.taps = static_cast<int>(U("shortconv.l_cache"));
        c.experts = static_cast<int>(U("expert_count"));
        c.top_k = static_cast<int>(U("expert_used_count"));
        c.expert_ff = static_cast<int>(U("expert_feed_forward_length"));
        c.route_scale = static_cast<float>(F("expert_weights_scale"));
        c.gate_cap = static_cast<float>(F("activation.situ_beta"));
        c.up_cap = static_cast<float>(F("activation.situ_linear_beta"));
        c.softcap = static_cast<float>(F("final_logit_softcapping"));
        c.vocab_padded = static_cast<int>(U("vocab_size"));
        c.vocab = static_cast<int>(U("vocab_size_unpadded"));
        c.loop_start = static_cast<int>(U("loop.start"));
        c.loop_end = static_cast<int>(U("loop.end"));
        c.passes = static_cast<int>(U("loop.count"));
        c.gate_rank = static_cast<int>(U("loop.gate_rank"));
        c.varying = gguf.contains(pre + "loop.varying")
                        ? gguf.value(pre + "loop.varying")
                              .require_bool((pre + "loop.varying").c_str())
                        : false;
        if (c.varying && c.passes != 1)
            throw std::runtime_error("inkling2: variable loop with >1 pass is unsupported");
        if (c.passes < 1 || c.loop_start <= 0 || c.loop_start >= c.loop_end ||
            c.loop_end > c.layers || (c.loop_start % c.block) != 0 ||
            (c.loop_end % c.block) != 0)
            throw std::runtime_error("inkling2: invalid loop core");
        if (c.hidden != 2304 || c.q_heads != 24 || c.kv_heads != 8 || c.head_dim != 128 ||
            c.rel != 16 || c.rel_extent != 1024 || c.window != 1024 || c.block != 6 ||
            c.taps != 4 || c.gate_rank != 64 || c.experts != 128 || c.top_k != 8 ||
            c.expert_ff != 1152 || c.vocab <= 0 || c.vocab_padded < c.vocab)
            throw std::runtime_error("inkling2: unsupported geometry");
        stage("geometry-valid");
        c.top_k = moe_topk_override(c.top_k);
        const auto& pat = gguf.value(pre + "attention.sliding_window_pattern");
        if (pat.type != artifact::GgufValueType::Array || pat.bools.size() < c.layers)
            throw std::runtime_error("inkling2: bad sliding_window_pattern");
        c.sliding.resize(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l)
            c.sliding[static_cast<std::size_t>(l)] = pat.bools[static_cast<std::size_t>(l)] != 0;

        ink_tok_embd = &tensor("token_embd.weight");
        ink_output = gguf.has_tensor("output.weight") ? &tensor("output.weight") : nullptr;
        if (gguf.has_tensor("nf_table")) ink_nf_table = &tensor("nf_table");
        if (!ink_output && gguf.has_tensor("output.nf_q4")) {
            static const char* kOutputNfNames[] = {
                "output.nf_q4", "output.nf_q3", "output.nf_tail", "output.nf_tail_index",
                "output.nf_tail_scale", "output.nf_tail_codebook", "output.rest",
                "output.nf_pos", "output.nf_rot_sign", "output.nf_rot_q"};
            const GgufTensor** output_nf[] = {
                &ink_output_nf_q4, &ink_output_nf_q3, &ink_output_nf_tail,
                &ink_output_nf_tail_index, &ink_output_nf_tail_scale,
                &ink_output_nf_tail_codebook, &ink_output_nf_rest, &ink_output_nf_pos,
                &ink_output_nf_rot_sign, &ink_output_nf_rot_q};
            for (std::size_t i = 0; i < 10; ++i) {
                if (!gguf.has_tensor(kOutputNfNames[i]))
                    throw std::runtime_error(std::string("inkling2: incomplete native-bit output; missing '") +
                                             kOutputNfNames[i] + "'");
                *output_nf[i] = &tensor(kOutputNfNames[i]);
            }
            if (!gguf.has_tensor("nf_table"))
                throw std::runtime_error("inkling2: native-bit matrices require nf_table");
        }
        if (!ink_output && !ink_output_nf_q4)
            throw std::runtime_error("inkling2: missing dense output.weight and native-bit output table");
        if (ink_output_nf_q4) {
            if (ink_output_nf_q4->dims.size() != 3 || ink_output_nf_q3->dims.size() != 3 ||
                ink_output_nf_rest->dims.size() != 2 || ink_output_nf_pos->numel !=
                    static_cast<std::uint64_t>(c.vocab))
                throw std::runtime_error("inkling2: malformed native-bit output dimensions");
            const std::uint64_t rows_q4 = ink_output_nf_q4->dims[2] * 32u;
            const std::uint64_t rows_q3 = ink_output_nf_q3->dims[2] * 32u;
            const std::uint64_t rows_tail = ink_output_nf_tail_scale->numel;
            const std::uint64_t rows_rest = ink_output_nf_rest->dims[1];
            if (rows_q4 + rows_q3 + rows_tail + rows_rest !=
                static_cast<std::uint64_t>(c.vocab))
                throw std::runtime_error("inkling2: native-bit output tiers do not cover the vocabulary");
            const auto* pos = reinterpret_cast<const std::int32_t*>(
                files.at(ink_output_nf_pos->part, ink_output_nf_pos->file_offset,
                         ink_output_nf_pos->nbytes));
            std::vector<std::int32_t> inverse(static_cast<std::size_t>(c.vocab), -1);
            for (int token = 0; token < c.vocab; ++token) {
                const std::int32_t packed_row = pos[token];
                if (packed_row < 0 || packed_row >= c.vocab ||
                    inverse[static_cast<std::size_t>(packed_row)] != -1)
                    throw std::runtime_error("inkling2: output.nf_pos is not a vocabulary permutation");
                inverse[static_cast<std::size_t>(packed_row)] = token;
            }
            ink_nf_row_to_vocab_dev = DeviceBuffer::allocate(
                inverse.size() * sizeof(std::int32_t), "ink_nf_row_to_vocab");
            ROCMINFER_HIP_CHECK(hipMemcpy(ink_nf_row_to_vocab_dev.data(), inverse.data(),
                                          inverse.size() * sizeof(std::int32_t),
                                          hipMemcpyHostToDevice));
        }
        stage("output-metadata-ready");
        ink_output_norm = &tensor("output_norm.weight");
        ink_tok_norm = &tensor("token_embd_norm.weight");
        if (ink_tok_embd->dims.size() != 2 ||
            ink_tok_embd->dims[0] != std::uint64_t(c.hidden)) {
            throw std::runtime_error("inkling2: token_embd shape mismatch");
        }
        if (static_cast<int>(ink_tok_embd->dims[1]) != c.vocab_padded ||
            (ink_output && static_cast<int>(ink_output->dims[1]) != c.vocab_padded))
            throw std::runtime_error("inkling2: padded vocab mismatch");
        copy_tensor_f32_to_device(*ink_tok_norm, ink_tok_norm_dev);
        copy_tensor_f32_to_device(*ink_output_norm, ink_output_norm_dev);
        copy_tensor_f32_to_device(tensor("output_res_query.weight"), ink_output_res_dev);

        chunk_capacity = std::max(1, std::min(chunk_capacity, 1024));
        if (ink_nf_table) {
            ink_nf_scales_2304 = DeviceBuffer::allocate(
                std::size_t(chunk_capacity) * 18u * sizeof(float), "ink_nf_scales_2304");
            ink_nf_quant_2304 = DeviceBuffer::allocate(
                std::size_t(chunk_capacity) * 2304u, "ink_nf_quant_2304");
            ink_nf_scales_3072 = DeviceBuffer::allocate(
                std::size_t(chunk_capacity) * 24u * sizeof(float), "ink_nf_scales_3072");
            ink_nf_quant_3072 = DeviceBuffer::allocate(
                std::size_t(chunk_capacity) * 3072u, "ink_nf_quant_3072");
            ink_nf_corr_hidden = DeviceBuffer::allocate(
                std::size_t(chunk_capacity) * 32u * sizeof(float), "ink_nf_corr_hidden");
            ink_nf_corr_out = DeviceBuffer::allocate(
                std::size_t(chunk_capacity) * 3072u * sizeof(float), "ink_nf_corr_out");
            if (ink_output_nf_q4)
                ink_nf_tail_ids_dev = DeviceBuffer::allocate(
                    std::size_t(chunk_capacity) * sizeof(std::int32_t), "ink_nf_tail_ids");
            if (ink_output_nf_q4) {
                ink_output_tb_y = DeviceBuffer::allocate(
                    std::size_t(chunk_capacity) * 580u * sizeof(std::uint32_t),
                    "ink_output_tb_y");
                ink_output_nf_rest_logits = DeviceBuffer::allocate(
                    std::size_t(chunk_capacity) * std::size_t(ink_output_nf_rest->dims[1]) *
                        sizeof(float), "ink_output_nf_rest_logits");
                std::vector<std::int32_t> zeros(static_cast<std::size_t>(chunk_capacity), 0);
                ROCMINFER_HIP_CHECK(hipMemcpy(ink_nf_tail_ids_dev.data(), zeros.data(),
                                              zeros.size() * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice));
            }
        }
        ink_group_act = DeviceBuffer::allocate(
            std::size_t(chunk_capacity) * std::size_t(c.top_k) * std::size_t(c.expert_ff) * 4u,
            "ink_group_act");
        ink_group_partial = DeviceBuffer::allocate(
            std::size_t(chunk_capacity) * std::size_t(c.top_k) * std::size_t(c.hidden) * 4u,
            "ink_group_partial");
        // Trellis token-id LUT: token_ids[t*TOPK + u] = t (filled once, reused per chunk).
        {
            std::vector<std::int32_t> tids(
                static_cast<std::size_t>(chunk_capacity) * static_cast<std::size_t>(c.top_k));
            for (int t = 0; t < chunk_capacity; ++t)
                for (int u = 0; u < c.top_k; ++u)
                    tids[static_cast<std::size_t>(t) * c.top_k + u] = t;
            ink_tb_token_ids_dev = DeviceBuffer::allocate(tids.size() * 4, "ink_tb_token_ids");
            ROCMINFER_HIP_CHECK(hipMemcpy(ink_tb_token_ids_dev.data(), tids.data(),
                                          tids.size() * 4, hipMemcpyHostToDevice));
        }
        configure_device_moe(c.layers, c.experts, c.top_k, chunk_capacity * c.top_k);
        configure_grouped_moe(std::size_t(chunk_capacity) * std::size_t(c.top_k));
        const std::size_t T = std::max<std::size_t>(static_cast<std::size_t>(chunk_capacity), 8u);
        const std::size_t H = static_cast<std::size_t>(c.hidden);
        const std::size_t Q = std::size_t(c.q_heads) * c.head_dim;
        const std::size_t KV = std::size_t(c.kv_heads) * c.head_dim;
        const int slide_ring = std::min(max_context, c.window + chunk_capacity);

        ink_layers.resize(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            rocminfer::families::inkling2::InklingLayer& w = ink_layers[static_cast<std::size_t>(l)];
            w.full = !c.sliding[static_cast<std::size_t>(l)];
            w.core = l >= c.loop_start && l < c.loop_end;
            const bool native_nf = gguf.has_tensor(p + "attn_q.nf_data");
            if (native_nf) {
                static const char* kNfNames[] = {"attn_q", "attn_k", "attn_v",
                                                  "attn_output", "attn_rel", "attn_gate"};
                const GgufTensor** nf[] = {&w.attn_q_nf, &w.attn_k_nf, &w.attn_v_nf,
                                           &w.attn_output_nf, &w.attn_rel_nf,
                                           &w.attn_gate_nf};
                for (std::size_t i = 0; i < 6; ++i) {
                    const std::string name = p + kNfNames[i] + ".nf_data";
                    if (!gguf.has_tensor(name))
                        throw std::runtime_error("inkling2: incomplete native-bit attention; missing '" +
                                                 name + "'");
                    *nf[i] = &tensor(name);
                }
                w.attn_nf_rot_sign = &tensor(p + "attn_q.nf_rot_sign");
                w.attn_nf_rot_q = &tensor(p + "attn_q.nf_rot_q");
                w.attn_output_nf_rot_sign = &tensor(p + "attn_output.nf_rot_sign");
                w.attn_output_nf_rot_q = &tensor(p + "attn_output.nf_rot_q");
                const std::string q_corr_a = p + "attn_q.corr_a";
                const std::string q_corr_b = p + "attn_q.corr_b";
                const std::string o_corr_a = p + "attn_output.corr_a";
                const std::string o_corr_b = p + "attn_output.corr_b";
                if (gguf.has_tensor(q_corr_a) != gguf.has_tensor(q_corr_b) ||
                    gguf.has_tensor(o_corr_a) != gguf.has_tensor(o_corr_b))
                    throw std::runtime_error("inkling2: incomplete native-bit EoRA correction pair");
                if (gguf.has_tensor(q_corr_a)) {
                    w.attn_q_corr_a = &tensor(q_corr_a);
                    w.attn_q_corr_b = &tensor(q_corr_b);
                }
                if (gguf.has_tensor(o_corr_a)) {
                    w.attn_output_corr_a = &tensor(o_corr_a);
                    w.attn_output_corr_b = &tensor(o_corr_b);
                }
            } else {
                w.attn_q = &tensor(p + "attn_q.weight");
                w.attn_k = &tensor(p + "attn_k.weight");
                w.attn_v = &tensor(p + "attn_v.weight");
                w.attn_output = &tensor(p + "attn_output.weight");
                w.attn_rel = &tensor(p + "attn_rel.weight");
                w.attn_gate = &tensor(p + "attn_gate.weight");
            }
            w.attn_sink_proj = &tensor(p + "attn_sink_proj.weight");
            w.ffn_gate_inp = &tensor(p + "ffn_gate_inp.weight");
            // Trellis-coded experts (Fermion/Neutrino-2 packed format): when the
            // packed GGUF replaces ffn_gate_up_exps/ffn_down_exps with tb_data +
            // tb_index + tb_scale + rotation params, detect and load them here.
            // The router (ffn_gate_inp) and routing logic are unchanged.
            if (gguf.has_tensor(p + "ffn_gate_up_exps.tb_data")) {
                w.trellis_experts = true;
                w.tb_data = &tensor(p + "ffn_gate_up_exps.tb_data");
                w.tb_index = &tensor(p + "ffn_gate_up_exps.tb_index");
                w.tb_scale_gu = &tensor(p + "ffn_gate_up_exps.tb_scale");
                w.tb_scale_dn = &tensor(p + "ffn_down_exps.tb_scale");
                // Down experts are a separate matrix [H, EF] with their own trellis
                // codes — they MUST have separate tb_data/tb_index tensors.
                // Fall back to gate_up's tensors only if the format omits them
                // (some packed formats may share a combined tile bank).
                if (gguf.has_tensor(p + "ffn_down_exps.tb_data")) {
                    w.tb_data_dn = &tensor(p + "ffn_down_exps.tb_data");
                    w.tb_index_dn = &tensor(p + "ffn_down_exps.tb_index");
                } else {
                    w.tb_data_dn = w.tb_data;
                    w.tb_index_dn = w.tb_index;
                }
                if (gguf.has_tensor(p + "ffn_gate_up_exps.tb_rot_sign")) {
                    w.tb_rot_sign_gu = &tensor(p + "ffn_gate_up_exps.tb_rot_sign");
                    w.tb_rot_q_gu = &tensor(p + "ffn_gate_up_exps.tb_rot_q");
                }
                if (gguf.has_tensor(p + "ffn_down_exps.tb_rot_sign")) {
                    w.tb_rot_sign_dn = &tensor(p + "ffn_down_exps.tb_rot_sign");
                    w.tb_rot_q_dn = &tensor(p + "ffn_down_exps.tb_rot_q");
                }
                // Keep ordinary expert-plane pointers null: trellis tensors are
                // registered and pinned through tb_* below and must never masquerade
                // as row-major quantized gate/up/down matrices.
                w.ffn_gate_up = nullptr;
                w.ffn_down = nullptr;
                w.gu_slice_bytes = 0;
                w.down_slice_bytes = 0;
            } else {
                w.ffn_gate_up = &tensor(p + "ffn_gate_up_exps.weight");
                w.ffn_down = &tensor(p + "ffn_down_exps.weight");
                if (w.ffn_gate_up->nbytes % std::uint64_t(c.experts) != 0 ||
                    w.ffn_down->nbytes % std::uint64_t(c.experts) != 0)
                    throw std::runtime_error("inkling2: expert bank not divisible");
                w.gu_slice_bytes = w.ffn_gate_up->nbytes / std::uint64_t(c.experts);
                w.down_slice_bytes = w.ffn_down->nbytes / std::uint64_t(c.experts);
                if (w.ffn_gate_up->nbytes == 0 || w.ffn_down->nbytes == 0)
                    throw std::runtime_error("inkling2: expert bank empty");
            }
            if (w.full) {
                w.q_inp_norm = &tensor(p + "attn_q_inp_norm.weight");
                w.k_inp_norm = &tensor(p + "attn_k_inp_norm.weight");
                w.v_inp_norm = &tensor(p + "attn_v_inp_norm.weight");
                copy_tensor_f32_to_device(*w.q_inp_norm, w.q_inp_norm_dev);
                copy_tensor_f32_to_device(*w.k_inp_norm, w.k_inp_norm_dev);
                copy_tensor_f32_to_device(*w.v_inp_norm, w.v_inp_norm_dev);
                w.attn_k_conv_proj = &tensor(p + "attn_k_conv_proj.weight");
                w.attn_v_conv_proj = &tensor(p + "attn_v_conv_proj.weight");
            } else {
                w.attn_norm = &tensor(p + "attn_norm.weight");
                copy_tensor_f32_to_device(*w.attn_norm, w.attn_norm_dev);
            }
            w.ffn_norm = &tensor(p + "ffn_norm.weight");
            copy_tensor_f32_to_device(*w.ffn_norm, w.ffn_norm_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_q_clip.weight"), w.q_clip_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_rel_clip.weight"), w.rel_clip_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_rel_bias.weight"), w.rel_bias_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_k_conv.weight"), w.k_conv_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_v_conv.weight"), w.v_conv_dev);
            copy_tensor_f32_to_device(tensor(p + "attn_post_conv.weight"), w.attn_post_conv_dev);
            copy_tensor_f32_to_device(tensor(p + "ffn_post_conv.weight"), w.ffn_post_conv_dev);
            copy_tensor_f32_to_device(tensor(p + "ffn_res_query.weight"), w.ffn_res_dev);
            if (gguf.has_tensor(p + "exp_probs_b.bias"))
                copy_tensor_f32_to_device(tensor(p + "exp_probs_b.bias"), w.ffn_bias_dev);
            if (gguf.has_tensor(p + "ffn_gate_up_exps.scale"))
                copy_tensor_f32_to_device(tensor(p + "ffn_gate_up_exps.scale"), w.gu_scale_dev);
            if (gguf.has_tensor(p + "ffn_down_exps.scale"))
                copy_tensor_f32_to_device(tensor(p + "ffn_down_exps.scale"), w.down_scale_dev);
            if (l > 0) {
                w.attn_res_query = &tensor(p + "attn_res_query.weight");
                const GgufTensor& tq = *w.attn_res_query;
                w.n_attn_queries =
                    tq.dims.size() >= 2 ? static_cast<int>(tq.dims[1]) : 1;
                if (w.n_attn_queries != (w.full ? 3 : 1))
                    throw std::runtime_error("inkling2: attn_res_query width mismatch");
                copy_tensor_f32_to_device(tq, w.attn_res_dev);
            }
            if (w.core) {
                static const char* kCtrlNames[4] = {"q", "k", "v", "ffn"};
                w.loop_msg_query = &tensor(p + "loop_msg_query.weight");
                copy_tensor_f32_to_device(*w.loop_msg_query, w.msg_query_dev);
                for (int j = 0; j < 4; ++j) {
                    const std::string stem =
                        p + "loop_" + kCtrlNames[j] + "_ctrl_";
                    w.ctrl_down[j] = &tensor(stem + "down.weight");
                    w.ctrl_gain[j] = &tensor(stem + "gain.weight");
                    w.ctrl_forget[j] = &tensor(stem + "forget.weight");
                }
            }
        }
        stage("layer-tensors-ready");

        // Visit schedule.
        c.visits = 0;
        // LooM cache groups per layer: group[pass] names the shared cache a pass reads, and
        // write[pass] says whether that pass still computes K/V into it (last writer wins).
        struct LoomPreset {
            int group[3];
            bool write[3];
        };
        auto loom_preset = [&]() -> LoomPreset {
            if (ink_loom_mode == "pair_first") return {{0, 0, 1}, {true, false, true}};
            if (ink_loom_mode == "pair_last") return {{0, 1, 1}, {true, true, false}};
            if (ink_loom_mode == "pair_outer") return {{0, 1, 0}, {true, true, false}};
            if (ink_loom_mode == "overwrite") return {{0, 0, 0}, {true, true, true}};
            if (ink_loom_mode == "mid") return {{0, 0, 0}, {true, true, false}};
            return {{0, 0, 0}, {true, false, false}};  // publish (paper semantics)
        };
        const LoomPreset loom = loom_preset();
        std::vector<int> layer_group_leader(static_cast<std::size_t>(c.layers) * 3u, -1);
        auto add_visit = [&](int layer, int pass) {
            rocminfer::families::inkling2::InklingVisit v;
            v.layer = layer;
            v.pass = pass;
            v.core = layer >= c.loop_start && layer < c.loop_end;
            v.has_messages = v.core && pass > 0;
            v.full = !c.sliding[static_cast<std::size_t>(layer)];
            v.block_start = (layer % c.block) == 0;
            v.kv_ring = v.full ? max_context : std::max(1, slide_ring);
            // KIVI groups K scales per 32-token group: a wrapping ring must be a whole
            // number of groups so a group never straddles the wrap.
            if (generic_kv_rot4 && generic_rot_k_bits == 130 && !v.full)
                v.kv_ring = ((v.kv_ring + 31) / 32) * 32;
            const int index = static_cast<int>(ink_visits.size());
            const bool layer_share_ok = ink_loom_layer_enabled(layer, v.full);
            const bool group_looping = ink_loom && v.core && layer_share_ok && c.passes == 3;
            const int group = group_looping ? loom.group[pass] : pass;
            auto& leader =
                layer_group_leader[static_cast<std::size_t>(layer) * 3u +
                                    static_cast<std::size_t>(group)];
            if (v.core && group_looping && pass > 0 && leader >= 0) {
                v.kv_owner = leader;
                v.kv_write = loom.write[pass];
            }
            if (v.core && group < 3 && leader < 0) leader = index;
            ink_visits.push_back(std::move(v));
            ++c.visits;
        };
        if (c.passes == 1) {
            for (int l = 0; l < c.layers; ++l) add_visit(l, 0);
        } else {
            for (int l = 0; l < c.loop_start; ++l) add_visit(l, 0);
            for (int pass = 0; pass < c.passes; ++pass)
                for (int l = c.loop_start; l < c.loop_end; ++l) add_visit(l, pass);
            for (int l = c.loop_end; l < c.layers; ++l) add_visit(l, 0);
        }
        if (c.visits > 96) throw std::runtime_error("inkling2: too many visits");

        if (generic_kv_rot4) {
            const bool kivi =
                generic_rot_k_bits == 130 &&
                (generic_rot_v_bits == 131 || generic_rot_v_bits == 132);
            const bool bits_ok =
                ((generic_rot_k_bits == 4 || generic_rot_k_bits == 8) &&
                 (generic_rot_v_bits == 4 || generic_rot_v_bits == 8)) ||
                kivi;
            if (!bits_ok || c.head_dim != 128)
                throw std::runtime_error(
                    "inkling2: ROT KV supports only 4/8-bit K and V (rot4/rot8/k4v8/k8v4) "
                    "or kivi");
        }
        const std::size_t hist_slot_stride = 2 * KV + 2 * H;
        ink_history = DeviceBuffer::allocate(
            std::size_t(c.visits) * 32u * hist_slot_stride * 4u, "ink_history");
        ink_history.zero(stream);
        std::uint64_t kv_bytes = ink_history.bytes();
        for (auto& v : ink_visits) {
            if (v.kv_owner >= 0) continue;
            const std::size_t cache_bytes =
                generic_kv_rot4
                    ? static_cast<std::size_t>(ops::ggml::kv_rot_bytes(
                          v.kv_ring, c.kv_heads, c.head_dim, generic_rot_k_bits))
                    : std::size_t(v.kv_ring) * std::size_t(c.kv_heads) * c.head_dim * 2u;
            const std::size_t vcache_bytes =
                generic_kv_rot4
                    ? static_cast<std::size_t>(ops::ggml::kv_rot_bytes(
                          v.kv_ring, c.kv_heads, c.head_dim, generic_rot_v_bits))
                    : cache_bytes;
            v.k_cache = DeviceBuffer::allocate(cache_bytes, "ink_k_cache");
            v.v_cache = DeviceBuffer::allocate(vcache_bytes, "ink_v_cache");
            v.k_cache.zero(stream);
            v.v_cache.zero(stream);
            kv_bytes += v.k_cache.bytes() + v.v_cache.bytes();
        }
        kv_bytes_total = kv_bytes;

        const std::size_t states_slots = std::size_t(c.visits) + 2;
        ink_states = DeviceBuffer::allocate(states_slots * T * H * 4u, "ink_states");
        ink_q = DeviceBuffer::allocate(T * Q * 4, "ink_q");
        ink_r = DeviceBuffer::allocate(T * std::size_t(c.q_heads * c.rel) * 4, "ink_r");
        ink_gate = DeviceBuffer::allocate(T * Q * 4, "ink_gate");
        ink_sinks = DeviceBuffer::allocate(T * std::size_t(c.q_heads) * 4, "ink_sinks");
        ink_k_raw = DeviceBuffer::allocate(T * KV * 4, "ink_k_raw");
        ink_v_raw = DeviceBuffer::allocate(T * KV * 4, "ink_v_raw");
        ink_ktaps = DeviceBuffer::allocate(T * 32u * 4, "ink_ktaps");
        ink_vtaps = DeviceBuffer::allocate(T * 32u * 4, "ink_vtaps");
        ink_kconv = DeviceBuffer::allocate(T * KV * 4, "ink_kconv");
        ink_vconv = DeviceBuffer::allocate(T * KV * 4, "ink_vconv");
        ink_attn_out = DeviceBuffer::allocate(T * Q * 4, "ink_attn_out");
        // Split-KV decode workspace (FlashDecoding++): 8 token rows x 8 chunks x 8 warps of
        // (m, l, acc[128]) state per (token, head).
        ink_split_state = DeviceBuffer::allocate(
            std::size_t(8) * std::size_t(c.q_heads) * 8ull * 8ull * 130ull * 4ull,
            "ink_split_state");
        ink_attn_proj = DeviceBuffer::allocate(T * H * 4, "ink_attn_proj");
        ink_attn_conv = DeviceBuffer::allocate(T * H * 4, "ink_attn_conv");
        ink_moe_out = DeviceBuffer::allocate(T * H * 4, "ink_moe_out");
        ink_ffn_conv = DeviceBuffer::allocate(T * H * 4, "ink_ffn_conv");
        ink_router_logits = DeviceBuffer::allocate(T * std::size_t(c.experts) * 4,
                                                   "ink_router_logits");
        const std::size_t routes = T * std::size_t(c.top_k);
        ink_route_ids_dev = DeviceBuffer::allocate(routes * 4, "ink_route_ids");
        ink_route_weights_dev = DeviceBuffer::allocate(routes * 4, "ink_route_weights");
        ink_pair_scale_dev = DeviceBuffer::allocate(routes * 4, "ink_pair_scale");
        ink_route_ids_pin = PinnedBuffer::allocate(routes * 4, 0);
        ink_route_weights_pin = PinnedBuffer::allocate(routes * 4, 0);
        ink_pair_scale_pin = PinnedBuffer::allocate(routes * 4, 0);
        ink_group_ids_dev = DeviceBuffer::allocate(routes * 4, "ink_group_ids");
        ink_group_w_dev = DeviceBuffer::allocate(routes * 4, "ink_group_w");
        const std::size_t EF = static_cast<std::size_t>(c.expert_ff);
        ink_gu_buf = DeviceBuffer::allocate(T * 2 * EF * 4, "ink_gu_buf");
        ink_act_buf = DeviceBuffer::allocate(T * EF * 4, "ink_act_buf");
        ink_down_buf = DeviceBuffer::allocate(T * H * 4, "ink_down_buf");
        for (int j = 0; j < 3; ++j)
            ink_norm[j] = DeviceBuffer::allocate(T * H * 4, "ink_norm");
        ink_mix_attn = DeviceBuffer::allocate(T * 3 * H * 4, "ink_mix_attn");
        ink_mix_ffn = DeviceBuffer::allocate(T * H * 4, "ink_mix_ffn");
        ink_msg = DeviceBuffer::allocate(T * 4 * H * 4, "ink_msg");
        ink_ctrl_concat = DeviceBuffer::allocate(T * 2 * H * 4, "ink_ctrl_concat");
        ink_ctrl_h = DeviceBuffer::allocate(T * std::size_t(c.gate_rank) * 4, "ink_ctrl_h");
        ink_ctrl_gain = DeviceBuffer::allocate(T * H * 4, "ink_ctrl_gain");
        ink_ctrl_forget = DeviceBuffer::allocate(T * H * 4, "ink_ctrl_forget");
        ink_ctrl_out = DeviceBuffer::allocate(T * H * 4, "ink_ctrl_out");
        x_buf = DeviceBuffer::allocate(T * H * 4, "ink_head_rows");
        logits_buf = DeviceBuffer::allocate(std::size_t(8) * std::size_t(c.vocab) * 4,
                                            "ink_logits");
        workspace_bytes_total =
            ink_states.bytes() + ink_q.bytes() + ink_r.bytes() + ink_gate.bytes() +
            ink_sinks.bytes() + ink_k_raw.bytes() + ink_v_raw.bytes() + ink_ktaps.bytes() +
            ink_vtaps.bytes() + ink_kconv.bytes() + ink_vconv.bytes() +
            ink_attn_out.bytes() + ink_attn_proj.bytes() + ink_attn_conv.bytes() +
            ink_moe_out.bytes() + ink_ffn_conv.bytes() + ink_router_logits.bytes() +
            ink_route_ids_dev.bytes() + ink_route_weights_dev.bytes() +
            ink_pair_scale_dev.bytes() + ink_group_ids_dev.bytes() + ink_group_w_dev.bytes() +
            ink_gu_buf.bytes() + ink_act_buf.bytes() + ink_down_buf.bytes() +
            ink_split_state.bytes() +
            ink_norm[0].bytes() * 3 + ink_mix_attn.bytes() + ink_mix_ffn.bytes() +
            ink_msg.bytes() + ink_ctrl_concat.bytes() + ink_ctrl_h.bytes() +
            ink_ctrl_gain.bytes() + ink_ctrl_forget.bytes() + ink_ctrl_out.bytes() +
            x_buf.bytes() + logits_buf.bytes() + row_src.bytes();
        if (ink_ds_planned) load_inkling_dspark();

        // Pin dense projections/norms/controllers; configure two-bank expert cache.
        if (ink_output && !cache->pin_tensor(*ink_output))
            throw std::runtime_error("inkling2: output.weight does not fit the configured pinned GPU budget");
        if (ink_nf_table && !cache->pin_tensor(*ink_nf_table))
            throw std::runtime_error("inkling2: nf_table does not fit the configured pinned GPU budget");
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::inkling2::InklingLayer& w = ink_layers[static_cast<std::size_t>(l)];
            if (w.attn_q_nf) {
                const GgufTensor* nf_tensors[] = {w.attn_q_nf, w.attn_k_nf, w.attn_v_nf,
                    w.attn_output_nf, w.attn_rel_nf, w.attn_gate_nf,
                    w.attn_nf_rot_sign, w.attn_nf_rot_q,
                    w.attn_output_nf_rot_sign, w.attn_output_nf_rot_q};
                for (const GgufTensor* t : nf_tensors)
                    if (!t || !cache->pin_tensor(*t))
                        throw std::runtime_error("inkling2: native-bit attention tensor does not fit the configured pinned GPU budget");
                if (w.attn_q_corr_a &&
                    (!cache->pin_tensor(*w.attn_q_corr_a) || !cache->pin_tensor(*w.attn_q_corr_b)))
                    throw std::runtime_error("inkling2: q EoRA correction does not fit the configured pinned GPU budget");
                if (w.attn_output_corr_a &&
                    (!cache->pin_tensor(*w.attn_output_corr_a) ||
                     !cache->pin_tensor(*w.attn_output_corr_b)))
                    throw std::runtime_error("inkling2: output EoRA correction does not fit the configured pinned GPU budget");
            } else {
                if (!cache->pin_tensor(*w.attn_q) || !cache->pin_tensor(*w.attn_k) ||
                    !cache->pin_tensor(*w.attn_v) || !cache->pin_tensor(*w.attn_output) ||
                    !cache->pin_tensor(*w.attn_rel) || !cache->pin_tensor(*w.attn_gate))
                    throw std::runtime_error("inkling2: dense attention tensor does not fit the configured pinned GPU budget");
            }
            cache->pin_tensor(*w.attn_sink_proj);
            cache->pin_tensor(*w.ffn_gate_inp);
            if (w.attn_k_conv_proj) cache->pin_tensor(*w.attn_k_conv_proj);
            if (w.attn_v_conv_proj) cache->pin_tensor(*w.attn_v_conv_proj);
            if (w.core) {
                for (int j = 0; j < 4; ++j) {
                    cache->pin_tensor(*w.ctrl_down[j]);
                    cache->pin_tensor(*w.ctrl_gain[j]);
                    cache->pin_tensor(*w.ctrl_forget[j]);
                }
            }
        }
        if (ink_output_nf_q4) {
            const GgufTensor* nf_output_tensors[] = {
                ink_output_nf_q4, ink_output_nf_q3, ink_output_nf_tail,
                ink_output_nf_tail_index, ink_output_nf_tail_scale,
                ink_output_nf_tail_codebook, ink_output_nf_rest, ink_output_nf_pos,
                ink_output_nf_rot_sign, ink_output_nf_rot_q};
            for (const GgufTensor* t : nf_output_tensors)
                if (!t || !cache->pin_tensor(*t))
                    throw std::runtime_error("inkling2: native-bit output tensor does not fit the configured pinned GPU budget");
        }
        stage("weights-pinned");
        // Trellis-coded expert support (Fermion/Neutrino-2 packed format).
        // Pin the shared codebook + per-layer tile data/index/scale/rotation
        // into VRAM so the HIP trellis kernels can read them directly.
        // FORMAT.md defines the canonical tensor as `trellis_codebook`.
        // Accept the older `.weight` spelling too for already-converted files.
        if (gguf.has_tensor("trellis_codebook")) {
            ink_trellis_codebook = &tensor("trellis_codebook");
        } else if (gguf.has_tensor("trellis_codebook.weight")) {
            ink_trellis_codebook = &tensor("trellis_codebook.weight");
        }
        if (ink_trellis_codebook) {
            if (ink_trellis_codebook->nbytes < 1024u * sizeof(std::uint32_t))
                throw std::runtime_error(
                    "inkling2: trellis codebook is shorter than the 1024-entry I32 table");
            cache->pin_tensor(*ink_trellis_codebook);
            ink_has_trellis = true;
            for (int l = 0; l < c.layers; ++l) {
                auto& w = ink_layers[static_cast<std::size_t>(l)];
                if (!w.trellis_experts) continue;
                // Pin tile data + metadata so they're in VRAM for the kernels.
                cache->pin_tensor(*w.tb_data);
                cache->pin_tensor(*w.tb_index);
                if (w.tb_data_dn != w.tb_data) cache->pin_tensor(*w.tb_data_dn);
                if (w.tb_index_dn != w.tb_index) cache->pin_tensor(*w.tb_index_dn);
                cache->pin_tensor(*w.tb_scale_gu);
                cache->pin_tensor(*w.tb_scale_dn);
                if (w.tb_rot_sign_gu) cache->pin_tensor(*w.tb_rot_sign_gu);
                if (w.tb_rot_q_gu) cache->pin_tensor(*w.tb_rot_q_gu);
                if (w.tb_rot_sign_dn) cache->pin_tensor(*w.tb_rot_sign_dn);
                if (w.tb_rot_q_dn) cache->pin_tensor(*w.tb_rot_q_dn);
                // Allocate rotated+quantized input scratch.
                // gu: one rotated vector per token (shared across routes).
                //   y_stride = n_tiles + n_cols/4 = 4 + 576 = 580 uint32s per token.
                // dn: one rotated vector per (token, route) pair (per-route activation).
                //   y_stride = 2 + 288 = 290 uint32s, TOPK vectors per token.
                const int gu_y_stride = 4 + 576;
                const int dn_y_stride = 2 + 288;
                const std::size_t gu_y_bytes =
                    std::size_t(chunk_capacity) * gu_y_stride * 4;
                const std::size_t dn_y_bytes =
                    std::size_t(chunk_capacity) * std::size_t(c.top_k) * dn_y_stride * 4;
                w.tb_y_gu_dev = DeviceBuffer::allocate(gu_y_bytes, "ink_tb_y_gu");
                w.tb_y_dn_dev = DeviceBuffer::allocate(dn_y_bytes, "ink_tb_y_dn");
            }
        }
        for (int l = 0; l < c.layers; ++l) {
            const auto& w = ink_layers[static_cast<std::size_t>(l)];
            if (w.trellis_experts && !ink_trellis_codebook)
                throw std::runtime_error(
                    "inkling2: packed trellis experts require trellis_codebook (or legacy trellis_codebook.weight)");
            if (w.trellis_experts &&
                (!w.tb_data_dn || !w.tb_index_dn || !w.tb_scale_gu || !w.tb_scale_dn ||
                 !w.tb_rot_sign_gu || !w.tb_rot_q_gu || !w.tb_rot_sign_dn || !w.tb_rot_q_dn))
                throw std::runtime_error(
                    "inkling2: packed trellis layer is missing down/scale/rotation tensors");
        }
        std::vector<WeightCache::ExpertLayerSpec> specs(static_cast<std::size_t>(c.layers));
        for (int l = 0; l < c.layers; ++l) {
            const rocminfer::families::inkling2::InklingLayer& w = ink_layers[static_cast<std::size_t>(l)];
            WeightCache::ExpertLayerSpec sp;
            sp.experts = c.experts;
            // Trellis-coded experts bypass the WeightCache entirely: tile data is
            // pinned at init and decoded on-the-fly during matmul. Leave gate_up/down
            // null so configure_experts / preload_all_experts_vram skip these layers.
            if (!w.trellis_experts) {
                sp.gate_up = w.ffn_gate_up;
                sp.down = w.ffn_down;
            }
            specs[static_cast<std::size_t>(l)] = sp;
        }
        loaded_profile_ = load_route_profile(specs);
        cache->configure_experts(specs, loaded_profile_ ? &*loaded_profile_ : nullptr,
                                 loaded_decode_profile_ ? &*loaded_decode_profile_ : nullptr);
        stage("expert-cache-configured");
        cache->preload_all_experts_vram();
        stage("complete");
}

} // namespace rocminfer
