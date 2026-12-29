// Attention/QSA correctness oracles for the RDNA2 extension paths:
//  1. attention_gqa_f32 prefill kernel for high GQA reuse (Qwen4: q_per_kv = 12)
//     against an independent CPU softmax oracle, including windows and ring caches.
//  2. QSA grouped tree-masked sparse attention (qsa_sparse_attention_bf16_grouped_tree_f32)
//     against a CPU oracle that applies the ancestor mask, and against the reference
//     per-head tree kernel.
#include "core/device.h"
#include "core/hip_check.h"
#include "core/trace.h"
#include "ops/ggml_kernels.h"
#include "ops/qwen4_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

using namespace rocminfer;

namespace {

std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<std::uint16_t>(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct DiffStats {
    double max_abs = 0.0;
    double cosine = 1.0;
};

DiffStats compare_vectors(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats s;
    double dot = 0.0, rn = 0.0, gn = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        s.max_abs = std::max(s.max_abs, std::abs(a - b));
        dot += a * b;
        rn += a * a;
        gn += b * b;
    }
    if (rn > 0.0 && gn > 0.0) s.cosine = dot / std::sqrt(rn * gn);
    return s;
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value ? value : "");
#else
    if (value != nullptr) {
        (void)setenv(name, value, 1);
    } else {
        (void)unsetenv(name);
    }
#endif
}

// MLA attention oracle: compares the original per-(token, head) kernel, the head-shared
// prefill kernel, the head-shared decode kernel and the split-KV decode kernel (mode 0/1/2/3)
// against a CPU softmax reference. Mode 1 forces the prefill shared kernel even for a single
// token; mode 2 forces the decode shared kernel; mode 3 forces the decode shared kernel with
// split-KV chunks and the deterministic merge kernel.
bool run_mla_case(const char* label, int heads, int tokens, int pos0, int qk_dim, int v_dim,
                   int hpb, int mode) {
    const int max_context = pos0 + tokens + 2;
    const std::size_t qsz = std::size_t(tokens) * heads * qk_dim;
    const std::size_t ksz = std::size_t(max_context) * qk_dim;
    const std::size_t osz = std::size_t(tokens) * heads * v_dim;
    std::mt19937 rng(0x51Au + heads * 131 + tokens * 17 + pos0 * 7 + qk_dim * 3 +
                      v_dim * 5 + hpb);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> q(qsz);
    for (auto& v : q) v = dist(rng);
    std::vector<std::uint16_t> kc(ksz);
    for (auto& e : kc) e = f32_to_bf16(dist(rng));

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer qd = DeviceBuffer::allocate(std::max<std::size_t>(qsz * 4, 16), "mla_q");
    DeviceBuffer kd = DeviceBuffer::allocate(std::max<std::size_t>(ksz * 2, 16), "mla_k");
    DeviceBuffer od = DeviceBuffer::allocate(std::max<std::size_t>(osz * 4, 16), "mla_o");
    const int split_chunks = 8;
    const std::size_t ssz = mode == 3
        ? std::size_t(tokens) * std::size_t((heads + 3) / 4) * std::size_t(split_chunks) *
              std::size_t(4) * std::size_t(2 + v_dim)
        : 0;
    DeviceBuffer sd = DeviceBuffer::allocate(std::max<std::size_t>(ssz * 4, 16), "mla_split");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(qd.data(), q.data(), qsz * 4, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(kd.data(), kc.data(), ksz * 2, hipMemcpyHostToDevice,
                                        stream->handle()));
    stream->synchronize();

    if (mode == 0) {
        set_env_var("ROCMINFER_RDNA2_MLA_SHARE", "0");
        set_env_var("ROCMINFER_RDNA2_MLA_DECODE_SHARE", "0");
    } else if (mode == 1) {
        set_env_var("ROCMINFER_RDNA2_MLA_SHARE", "1");
        set_env_var("ROCMINFER_RDNA2_MLA_DECODE_SHARE", "0");
    } else {
        set_env_var("ROCMINFER_RDNA2_MLA_SHARE", "decode");
        set_env_var("ROCMINFER_RDNA2_MLA_DECODE_SHARE", "1");
    }
    set_env_var("ROCMINFER_RDNA2_MLA_DECODE_SPLIT", mode == 3 ? "8" : "0");
    set_env_var("ROCMINFER_RDNA2_MLA_HEADS", hpb <= 4 ? "4" : "8");
    set_env_var("ROCMINFER_RDNA2_MLA_DECODE_HEADS", hpb <= 2 ? "2" : "4");
    const float scale = 1.0f / std::sqrt(float(qk_dim));
    ops::ggml::mla_attention_f32(qd.as<float>(), kd.as<std::uint16_t>(), tokens, pos0,
                                   max_context, heads, qk_dim, v_dim, scale, od.as<float>(),
                                   stream->handle(), mode == 3 ? sd.as<float>() : nullptr,
                                   mode == 3 ? split_chunks : 0);
    stream->synchronize();
    set_env_var("ROCMINFER_RDNA2_MLA_SHARE", nullptr);
    set_env_var("ROCMINFER_RDNA2_MLA_DECODE_SHARE", nullptr);
    set_env_var("ROCMINFER_RDNA2_MLA_DECODE_SPLIT", nullptr);
    set_env_var("ROCMINFER_RDNA2_MLA_HEADS", nullptr);
    set_env_var("ROCMINFER_RDNA2_MLA_DECODE_HEADS", nullptr);

    std::vector<float> got(osz);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), osz * 4, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    std::vector<float> ref(osz, 0.0f);
    std::vector<double> scores;
    for (int t = 0; t < tokens; ++t) {
        const int qpos = pos0 + t;
        for (int h = 0; h < heads; ++h) {
            const float* qrow = q.data() + (std::size_t(t) * heads + h) * qk_dim;
            scores.clear();
            double m = -INFINITY;
            for (int s = 0; s <= qpos; ++s) {
                const std::uint16_t* krow = kc.data() + std::size_t(s) * qk_dim;
                double dot = 0.0;
                for (int d = 0; d < qk_dim; ++d)
                    dot += double(qrow[d]) * double(bf16_to_f32(krow[d]));
                const double sc = dot * double(scale);
                scores.push_back(sc);
                m = std::max(m, sc);
            }
            double l = 0.0;
            for (double sc : scores) l += std::exp(sc - m);
            float* orow = ref.data() + (std::size_t(h) * tokens + t) * v_dim;
            for (std::size_t i = 0; i < scores.size(); ++i) {
                const double p = std::exp(scores[i] - m) / l;
                const std::uint16_t* krow = kc.data() + i * std::size_t(qk_dim);
                for (int d = 0; d < v_dim; ++d)
                    orow[d] += float(p * double(bf16_to_f32(krow[d])));
            }
        }
    }

    const DiffStats st = compare_vectors(ref, got);
    const bool pass = std::isfinite(st.max_abs) && st.max_abs <= 5e-4 &&
                       st.cosine > 0.999999;
    std::printf(
        "MLA %-20s heads=%2d tok=%2d pos0=%2d qk=%3d v=%3d hpb=%d mode=%d max_abs=%.3g "
        "cosine=%.9f %s\n",
        label, heads, tokens, pos0, qk_dim, v_dim, hpb, mode, st.max_abs, st.cosine,
        pass ? "PASS" : "FAIL");
    return pass;
}

bool run_gqa_case(const char* label, int q_heads, int kv_heads, int head_dim, int tokens,
                   int pos0, int max_context, int window, int cache_rows,
                   bool non_causal = false, int split_chunks = 0) {
    const int rows = cache_rows > 0 ? cache_rows : max_context;
    const std::size_t qsz = std::size_t(tokens) * q_heads * head_dim;
    const std::size_t csz = std::size_t(rows) * kv_heads * head_dim;

    std::mt19937 rng(0x6A71u + q_heads * 131 + kv_heads * 17 + head_dim * 3 +
                      tokens * 7 + pos0 * 11 + window * 5 + cache_rows);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q(qsz);
    for (auto& v : q) v = dist(rng);
    std::vector<std::uint16_t> k(csz), v(csz);
    for (auto& e : k) e = f32_to_bf16(dist(rng));
    for (auto& e : v) e = f32_to_bf16(dist(rng));

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer qd = DeviceBuffer::allocate(qsz * 4, "gqa_q");
    DeviceBuffer kd = DeviceBuffer::allocate(csz * 2, "gqa_k");
    DeviceBuffer vd = DeviceBuffer::allocate(csz * 2, "gqa_v");
    DeviceBuffer od = DeviceBuffer::allocate(qsz * 4, "gqa_o");
    DeviceBuffer split_state;
    if (split_chunks > 0) {
        const std::size_t state_n = std::size_t(tokens) * q_heads * split_chunks * 4u;
        split_state = DeviceBuffer::allocate(
            state_n * (std::size_t(head_dim) + 2u) * sizeof(float), "gqa_split");
    }
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(qd.data(), q.data(), qsz * 4, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(kd.data(), k.data(), csz * 2, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(vd.data(), v.data(), csz * 2, hipMemcpyHostToDevice,
                                        stream->handle()));
    stream->synchronize();

    const char* expect_kernel = std::strstr(label, "qwen4-24q2kv-d256") ? "attention_gqa_prefill_kernel" : nullptr;
    std::string trace_path;
    if (expect_kernel != nullptr) {
        trace_path = (std::filesystem::temp_directory_path() / "rocminfer_test_gqa_trace.jsonl").string();
        std::remove(trace_path.c_str());
        TraceOptions topts;
        topts.enabled = true;
        topts.path = trace_path;
        topts.format = TraceFormat::Jsonl;
        Trace trace(topts, device, stream->handle());
        {
            auto scope = trace.op(stream->handle(), "test.attention_gqa", "rdna2", tokens, q_heads,
                                   head_dim, 1, 0, 0, 0, 0.0);
            ops::ggml::attention_gqa_f32(
                qd.as<float>(), kd.as<std::uint16_t>(), vd.as<std::uint16_t>(), tokens, pos0,
                max_context, q_heads, kv_heads, head_dim, od.as<float>(), stream->handle(), 0.0f,
                window, cache_rows, split_chunks > 0 ? split_state.as<float>() : nullptr,
                split_chunks, nullptr, non_causal);
        }
        trace.finish();
    } else {
        ops::ggml::attention_gqa_f32(
            qd.as<float>(), kd.as<std::uint16_t>(), vd.as<std::uint16_t>(), tokens, pos0,
            max_context, q_heads, kv_heads, head_dim, od.as<float>(), stream->handle(), 0.0f,
            window, cache_rows, split_chunks > 0 ? split_state.as<float>() : nullptr,
            split_chunks, nullptr, non_causal);
    }
    stream->synchronize();

    bool kernel_ok = true;
    if (expect_kernel != nullptr) {
        std::ifstream tf(trace_path);
        std::stringstream buf;
        buf << tf.rdbuf();
        const std::string text = buf.str();
        kernel_ok = text.find(expect_kernel) != std::string::npos;
        std::remove(trace_path.c_str());
    }

    std::vector<float> got(qsz);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), qsz * 4, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    // CPU oracle: GQA attention with the same BF16 cache, causal/non-causal mask, window and
    // ring rows.
    std::vector<float> ref(qsz, 0.0f);
    const int q_per_kv = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(double(head_dim));
    for (int t = 0; t < tokens; ++t) {
        const int qpos = pos0 + t;
        const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
        const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / q_per_kv;
            const float* qrow = q.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            std::vector<int> cand;
            std::vector<double> scores;
            for (int s = s_begin; s <= attend_end; ++s) {
                if (s < 0 || s >= max_context) continue;
                const int row = cache_rows > 0 ? (s % cache_rows) : s;
                if (row < 0 || row >= max_context) continue;
                const std::uint16_t* krow =
                    k.data() + (std::size_t(row) * kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += double(qrow[d]) * bf16_to_f32(krow[d]);
                cand.push_back(s);
                scores.push_back(dot * scale);
            }
            double m = -INFINITY;
            for (double sc : scores) m = std::max(m, sc);
            double l = 0.0;
            for (double sc : scores) l += std::exp(sc - m);
            float* orow = ref.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            for (std::size_t i = 0; i < cand.size(); ++i) {
                const double p = std::exp(scores[i] - m) / l;
                const int row = cache_rows > 0 ? (cand[i] % cache_rows) : cand[i];
                const std::uint16_t* vrow =
                    v.data() + (std::size_t(row) * kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d)
                    orow[d] += float(p * double(bf16_to_f32(vrow[d])));
            }
        }
    }

    const DiffStats st = compare_vectors(ref, got);
    const bool pass = std::isfinite(st.max_abs) && st.max_abs <= 5e-4 && st.cosine > 0.999999 &&
                       kernel_ok;
    std::printf("GQA %-22s q=%2d kv=%2d D=%3d tok=%2d pos0=%2d win=%2d rows=%2d split=%2d nc=%d max_abs=%.3g cosine=%.9f%s %s\n",
                label, q_heads, kv_heads, head_dim, tokens, pos0, window, cache_rows,
                split_chunks, int(non_causal), st.max_abs, st.cosine,
                expect_kernel != nullptr ? (kernel_ok ? " kernel=PASS" : " kernel=FAIL") : "",
                pass ? "PASS" : "FAIL");
    return pass;
}

bool run_gqa_dynamic_pos_case() {
    constexpr int q_heads = 2;
    constexpr int kv_heads = 1;
    constexpr int head_dim = 64;
    constexpr int max_context = 4;
    std::vector<float> q(q_heads * head_dim, 0.0f);
    std::vector<std::uint16_t> k(max_context * kv_heads * head_dim, f32_to_bf16(0.0f));
    std::vector<std::uint16_t> v(max_context * kv_heads * head_dim);
    for (int row = 0; row < max_context; ++row)
        for (int d = 0; d < head_dim; ++d)
            v[std::size_t(row) * head_dim + d] = f32_to_bf16(float(row + 1));

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * sizeof(float), "gqa_dyn_q");
    DeviceBuffer kd = DeviceBuffer::allocate(k.size() * sizeof(std::uint16_t), "gqa_dyn_k");
    DeviceBuffer vd = DeviceBuffer::allocate(v.size() * sizeof(std::uint16_t), "gqa_dyn_v");
    DeviceBuffer pd = DeviceBuffer::allocate(sizeof(int), "gqa_dyn_pos");
    DeviceBuffer od = DeviceBuffer::allocate(q.size() * sizeof(float), "gqa_dyn_out");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(qd.data(), q.data(), q.size() * sizeof(float),
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(kd.data(), k.data(), k.size() * sizeof(std::uint16_t),
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(vd.data(), v.data(), v.size() * sizeof(std::uint16_t),
                                        hipMemcpyHostToDevice, stream->handle()));

    std::vector<float> got(q.size());
    bool pass = true;
    for (const int pos : {0, 3}) {
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(pd.data(), &pos, sizeof(pos), hipMemcpyHostToDevice,
                                            stream->handle()));
        ops::ggml::attention_gqa_f32(qd.as<float>(), kd.as<std::uint16_t>(),
                                      vd.as<std::uint16_t>(), 1, 0, max_context, q_heads,
                                      kv_heads, head_dim, od.as<float>(), stream->handle(), 0.0f,
                                      0, 0, nullptr, 0, pd.as<int>(), false);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), got.size() * sizeof(float),
                                            hipMemcpyDeviceToHost, stream->handle()));
        stream->synchronize();
        const float expected = pos == 0 ? 1.0f : 2.5f;
        for (float x : got) pass = pass && std::abs(x - expected) < 1e-5f;
    }
    std::printf("GQA dynamic-pos device replay expected={1.0,2.5} %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

bool run_qsa_tree_case(const char* label, int q_heads, int kv_heads, int head_dim, int tokens,
                        int pos0, int max_context, int block_budget,
                        const std::vector<int>& counts, const std::vector<int>& selected,
                        const std::vector<int>& parent, int cache_rows, bool cross_check_tree) {
    const int rows = cache_rows > 0 ? cache_rows : max_context;
    const std::size_t qsz = std::size_t(tokens) * q_heads * head_dim;
    const std::size_t csz = std::size_t(rows) * kv_heads * head_dim;

    std::mt19937 rng(0x5A17u + q_heads * 97 + kv_heads * 13 + head_dim * 5 + tokens * 3 +
                      pos0 * 19 + block_budget * 7 + cache_rows);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q(qsz);
    for (auto& v : q) v = dist(rng);
    std::vector<std::uint16_t> k(csz), v(csz);
    for (auto& e : k) e = f32_to_bf16(dist(rng));
    for (auto& e : v) e = f32_to_bf16(dist(rng));

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer qd = DeviceBuffer::allocate(qsz * 4, "qsa_q");
    DeviceBuffer kd = DeviceBuffer::allocate(csz * 2, "qsa_k");
    DeviceBuffer vd = DeviceBuffer::allocate(csz * 2, "qsa_v");
    DeviceBuffer sd = DeviceBuffer::allocate(selected.size() * 4, "qsa_sel");
    DeviceBuffer cd = DeviceBuffer::allocate(counts.size() * 4, "qsa_cnt");
    DeviceBuffer pd = DeviceBuffer::allocate(parent.size() * 4, "qsa_parent");
    DeviceBuffer od = DeviceBuffer::allocate(qsz * 4, "qsa_out");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(qd.data(), q.data(), qsz * 4, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(kd.data(), k.data(), csz * 2, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(vd.data(), v.data(), csz * 2, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sd.data(), selected.data(), selected.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(cd.data(), counts.data(), counts.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(pd.data(), parent.data(), parent.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    stream->synchronize();

    ops::qwen4::qsa_sparse_attention_bf16_grouped_tree_f32(
        qd.as<float>(), kd.as<std::uint16_t>(), vd.as<std::uint16_t>(),
        sd.as<std::int32_t>(), cd.as<std::int32_t>(), pd.as<std::int32_t>(), tokens, pos0,
        max_context, q_heads, kv_heads, head_dim, block_budget, od.as<float>(),
        stream->handle(), 0.0f, cache_rows);
    stream->synchronize();

    std::vector<float> got(qsz);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), qsz * 4, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    // CPU oracle: exact position list, ancestor mask for verify-batch positions, softmax.
    std::vector<float> ref(qsz, 0.0f);
    const int q_per_kv = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(double(head_dim));
    for (int t = 0; t < tokens; ++t) {
        unsigned int anc_mask = 0;
        for (int a = t; a >= 0 && a < 8;) {
            anc_mask |= (1u << a);
            const int p = parent[static_cast<std::size_t>(a)];
            if (p == a) break;
            a = p;
        }
        const int qpos = pos0 + t;
        const int count = counts[static_cast<std::size_t>(t)];
        const int* sel = selected.data() + std::size_t(t) * block_budget;
        const int vt = (qpos + 1) / 4;
        const int tail_begin = vt * 4;
        const int tail_count = qpos + 1 - tail_begin;
        const int total = count * 4 + tail_count;
        std::vector<int> pos_list;
        for (int ii = 0; ii < total; ++ii) {
            int pos;
            if (ii < count * 4) {
                const int b = sel[ii >> 2];
                pos = b * 4 + (ii & 3);
            } else {
                pos = tail_begin + (ii - count * 4);
            }
            if (pos < 0 || pos >= max_context) continue;
            if (pos >= pos0) {
                const int node = pos - pos0;
                if (node >= 8 || ((anc_mask >> node) & 1u) == 0) continue;
            }
            const int row = cache_rows > 0 ? (pos % cache_rows) : pos;
            if (row < 0 || row >= max_context) continue;
            pos_list.push_back(pos);
        }
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / q_per_kv;
            const float* qrow = q.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            std::vector<double> scores;
            scores.reserve(pos_list.size());
            for (int pos : pos_list) {
                const int row = cache_rows > 0 ? (pos % cache_rows) : pos;
                const std::uint16_t* krow =
                    k.data() + (std::size_t(row) * kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += double(qrow[d]) * bf16_to_f32(krow[d]);
                scores.push_back(dot * scale);
            }
            double m = -INFINITY;
            for (double sc : scores) m = std::max(m, sc);
            double l = 0.0;
            for (double sc : scores) l += std::exp(sc - m);
            float* orow = ref.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            for (std::size_t i = 0; i < pos_list.size(); ++i) {
                const double p = std::exp(scores[i] - m) / l;
                const int row = cache_rows > 0 ? (pos_list[i] % cache_rows) : pos_list[i];
                const std::uint16_t* vrow =
                    v.data() + (std::size_t(row) * kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d)
                    orow[d] += float(p * double(bf16_to_f32(vrow[d])));
            }
        }
    }

    const DiffStats st = compare_vectors(ref, got);
    bool pass = std::isfinite(st.max_abs) && st.max_abs <= 5e-4 && st.cosine > 0.999999;
    double tree_max_abs = 0.0;
    if (cross_check_tree) {
        DeviceBuffer od2 = DeviceBuffer::allocate(qsz * 4, "qsa_out_tree");
        ops::qwen4::qsa_sparse_attention_bf16_tree_f32(
            qd.as<float>(), kd.as<std::uint16_t>(), vd.as<std::uint16_t>(),
            sd.as<std::int32_t>(), cd.as<std::int32_t>(), pd.as<std::int32_t>(), tokens,
            pos0, max_context, q_heads, kv_heads, head_dim, block_budget, od2.as<float>(),
            stream->handle(), 0.0f, cache_rows);
        stream->synchronize();
        std::vector<float> got2(qsz);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(got2.data(), od2.data(), qsz * 4,
                                            hipMemcpyDeviceToHost, stream->handle()));
        stream->synchronize();
        tree_max_abs = compare_vectors(got2, got).max_abs;
        pass = pass && std::isfinite(tree_max_abs) && tree_max_abs <= 5e-4;
    }
    std::printf("QSA-tree %-17s q=%2d kv=%2d D=%3d tok=%d pos0=%2d budget=%d max_abs=%.3g cosine=%.9f",
                label, q_heads, kv_heads, head_dim, tokens, pos0, block_budget, st.max_abs,
                st.cosine);
    if (cross_check_tree) std::printf(" tree_max_abs=%.3g", tree_max_abs);
    std::printf(" %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

template <class Fn>
bool run_traced(Device& device, Stream& stream, int tokens, int q_heads, int head_dim,
                 const char* expect_kernel, Fn&& fn) {
    const std::string path =
        (std::filesystem::temp_directory_path() / "rocminfer_test_attn_trace.jsonl").string();
    std::remove(path.c_str());
    TraceOptions topts;
    topts.enabled = true;
    topts.path = path;
    topts.format = TraceFormat::Jsonl;
    {
        Trace trace(topts, device, stream.handle());
        {
            auto scope = trace.op(stream.handle(), "test.attention", "rdna2", tokens, q_heads,
                                   head_dim, 1, 0, 0, 0, 0.0);
            fn();
        }
        trace.finish();
    }
    std::ifstream tf(path);
    std::stringstream buf;
    buf << tf.rdbuf();
    const bool ok = buf.str().find(expect_kernel) != std::string::npos;
    tf.close();
    std::remove(path.c_str());
    return ok;
}

bool run_gqa_int8_case(const char* label, int q_heads, int kv_heads, int head_dim, int tokens,
                        int pos0, int max_context, int window, int cache_rows) {
    const int rows = cache_rows > 0 ? cache_rows : max_context;
    const std::size_t qsz = std::size_t(tokens) * q_heads * head_dim;
    const std::size_t kvrows = std::size_t(rows) * kv_heads;
    const std::size_t data_bytes =
        (kvrows * std::size_t(head_dim) + 3ull) & ~std::size_t(3ull);
    const std::size_t cache_bytes = data_bytes + kvrows * 4;

    std::mt19937 rng(0x19A7u + q_heads * 131 + kv_heads * 17 + head_dim * 3 + tokens * 7 +
                      pos0 * 11 + window * 5 + cache_rows);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.002f, 0.02f);
    std::vector<float> q(qsz);
    for (auto& v : q) v = fdist(rng);
    std::vector<std::uint8_t> kbuf(cache_bytes, 0), vbuf(cache_bytes, 0);
    for (std::size_t i = 0; i < data_bytes; ++i) {
        kbuf[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(idist(rng)));
        vbuf[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(idist(rng)));
    }
    auto* ksc = reinterpret_cast<float*>(kbuf.data() + data_bytes);
    auto* vsc = reinterpret_cast<float*>(vbuf.data() + data_bytes);
    for (std::size_t i = 0; i < kvrows; ++i) {
        ksc[i] = sdist(rng);
        vsc[i] = sdist(rng);
    }

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer qd = DeviceBuffer::allocate(qsz * 4, "gqa8_q");
    DeviceBuffer kd = DeviceBuffer::allocate(cache_bytes, "gqa8_k");
    DeviceBuffer vd = DeviceBuffer::allocate(cache_bytes, "gqa8_v");
    DeviceBuffer od = DeviceBuffer::allocate(qsz * 4, "gqa8_o");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(qd.data(), q.data(), qsz * 4, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(kd.data(), kbuf.data(), cache_bytes, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(vd.data(), vbuf.data(), cache_bytes, hipMemcpyHostToDevice,
                                        stream->handle()));
    stream->synchronize();

    const bool traced = tokens >= 8;
    bool kernel_ok = true;
    auto launch = [&]() {
        ops::ggml::attention_gqa_int8_f32(
            qd.as<float>(), kd.as<std::uint8_t>(), vd.as<std::uint8_t>(), tokens, pos0,
            max_context, q_heads, kv_heads, head_dim, od.as<float>(), stream->handle(), 0.0f,
            window, cache_rows);
    };
    if (traced) {
        kernel_ok = run_traced(device, *stream, tokens, q_heads, head_dim,
                                "attention_gqa_int8_grouped_kernel", launch);
    } else {
        launch();
    }
    stream->synchronize();

    std::vector<float> got(qsz);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), qsz * 4, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    std::vector<float> ref(qsz, 0.0f);
    const int q_per_kv = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(double(head_dim));
    for (int t = 0; t < tokens; ++t) {
        const int qpos = pos0 + t;
        const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / q_per_kv;
            const float* qrow = q.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            std::vector<int> cand;
            std::vector<double> scores;
            for (int s = s_begin; s <= qpos; ++s) {
                if (s < 0 || s >= max_context) continue;
                const int row = cache_rows > 0 ? (s % cache_rows) : s;
                if (row < 0 || row >= max_context) continue;
                const std::size_t kvrow = std::size_t(row) * kv_heads + kvh;
                const std::int8_t* krow = reinterpret_cast<const std::int8_t*>(kbuf.data()) +
                                           kvrow * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += double(qrow[d]) * float(krow[d]);
                cand.push_back(s);
                scores.push_back(dot * scale * double(ksc[kvrow]));
            }
            double m = -INFINITY;
            for (double sc : scores) m = std::max(m, sc);
            double l = 0.0;
            for (double sc : scores) l += std::exp(sc - m);
            float* orow = ref.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            for (std::size_t i = 0; i < cand.size(); ++i) {
                const double p = std::exp(scores[i] - m) / l;
                const int row = cache_rows > 0 ? (cand[i] % cache_rows) : cand[i];
                const std::size_t kvrow = std::size_t(row) * kv_heads + kvh;
                const std::int8_t* vrow = reinterpret_cast<const std::int8_t*>(vbuf.data()) +
                                           kvrow * head_dim;
                const double vscale = double(vsc[kvrow]);
                for (int d = 0; d < head_dim; ++d)
                    orow[d] += float(p * double(vrow[d]) * vscale);
            }
        }
    }

    const DiffStats st = compare_vectors(ref, got);
    const bool pass = std::isfinite(st.max_abs) && st.max_abs <= 5e-4 &&
                       st.cosine > 0.999999 && kernel_ok;
    std::printf("GQA-int8 %-18s q=%2d kv=%2d D=%3d tok=%2d pos0=%2d win=%2d rows=%2d max_abs=%.3g cosine=%.9f%s %s\n",
                label, q_heads, kv_heads, head_dim, tokens, pos0, window, cache_rows,
                st.max_abs, st.cosine, traced ? (kernel_ok ? " kernel=PASS" : " kernel=FAIL") : "",
                pass ? "PASS" : "FAIL");
    return pass;
}

bool run_qsa_int8_case(const char* label, int q_heads, int kv_heads, int head_dim, int tokens,
                        int pos0, int max_context, int block_budget,
                        const std::vector<int>& counts, const std::vector<int>& selected,
                        const std::vector<int>& parent) {
    const int rows = max_context;
    const std::size_t qsz = std::size_t(tokens) * q_heads * head_dim;
    const std::size_t kvrows = std::size_t(rows) * kv_heads;
    const std::size_t data_bytes =
        (kvrows * std::size_t(head_dim) + 3ull) & ~std::size_t(3ull);
    const std::size_t cache_bytes = data_bytes + kvrows * 4;

    std::mt19937 rng(0x51A8u + q_heads * 97 + kv_heads * 13 + head_dim * 5 + tokens * 3 +
                      pos0 * 19 + block_budget * 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.002f, 0.02f);
    std::vector<float> q(qsz);
    for (auto& v : q) v = fdist(rng);
    std::vector<std::uint8_t> kbuf(cache_bytes, 0), vbuf(cache_bytes, 0);
    for (std::size_t i = 0; i < data_bytes; ++i) {
        kbuf[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(idist(rng)));
        vbuf[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(idist(rng)));
    }
    auto* ksc = reinterpret_cast<float*>(kbuf.data() + data_bytes);
    auto* vsc = reinterpret_cast<float*>(vbuf.data() + data_bytes);
    for (std::size_t i = 0; i < kvrows; ++i) {
        ksc[i] = sdist(rng);
        vsc[i] = sdist(rng);
    }

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer qd = DeviceBuffer::allocate(qsz * 4, "qsa8_q");
    DeviceBuffer kd = DeviceBuffer::allocate(cache_bytes, "qsa8_k");
    DeviceBuffer vd = DeviceBuffer::allocate(cache_bytes, "qsa8_v");
    DeviceBuffer sd = DeviceBuffer::allocate(selected.size() * 4, "qsa8_sel");
    DeviceBuffer cd = DeviceBuffer::allocate(counts.size() * 4, "qsa8_cnt");
    DeviceBuffer pd = DeviceBuffer::allocate(parent.size() * 4, "qsa8_parent");
    DeviceBuffer od = DeviceBuffer::allocate(qsz * 4, "qsa8_out");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(qd.data(), q.data(), qsz * 4, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(kd.data(), kbuf.data(), cache_bytes, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(vd.data(), vbuf.data(), cache_bytes, hipMemcpyHostToDevice,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sd.data(), selected.data(), selected.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(cd.data(), counts.data(), counts.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(pd.data(), parent.data(), parent.size() * 4,
                                        hipMemcpyHostToDevice, stream->handle()));
    stream->synchronize();

    const bool traced = tokens >= 8;
    bool kernel_ok = true;
    auto launch = [&]() {
        ops::qwen4::qsa_sparse_attention_int8_f32(
            qd.as<float>(), kd.as<std::uint8_t>(), vd.as<std::uint8_t>(),
            sd.as<std::int32_t>(), cd.as<std::int32_t>(), tokens, pos0, max_context, q_heads,
            kv_heads, head_dim, block_budget, od.as<float>(), stream->handle(), 0.0f, 0,
            pd.as<std::int32_t>());
    };
    if (traced) {
        kernel_ok = run_traced(device, *stream, tokens, q_heads, head_dim,
                                "qwen4_qsa_sparse_attention_int8_grouped", launch);
    } else {
        launch();
    }
    stream->synchronize();

    std::vector<float> got(qsz);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od.data(), qsz * 4, hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();

    std::vector<float> ref(qsz, 0.0f);
    const int q_per_kv = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(double(head_dim));
    for (int t = 0; t < tokens; ++t) {
        unsigned int anc_mask = 0;
        for (int a = t; a >= 0 && a < 8;) {
            anc_mask |= (1u << a);
            const int p = parent[static_cast<std::size_t>(a)];
            if (p == a) break;
            a = p;
        }
        const int qpos = pos0 + t;
        const int count = counts[static_cast<std::size_t>(t)];
        const int* sel = selected.data() + std::size_t(t) * block_budget;
        const int vt = (qpos + 1) / 4;
        const int tail_begin = vt * 4;
        const int tail_count = qpos + 1 - tail_begin;
        const int total = count * 4 + tail_count;
        std::vector<int> pos_list;
        for (int ii = 0; ii < total; ++ii) {
            int pos;
            if (ii < count * 4) {
                const int b = sel[ii >> 2];
                pos = b * 4 + (ii & 3);
            } else {
                pos = tail_begin + (ii - count * 4);
            }
            if (pos < 0 || pos >= max_context) continue;
            if (pos >= pos0) {
                const int node = pos - pos0;
                if (node >= 8 || ((anc_mask >> node) & 1u) == 0) continue;
            }
            pos_list.push_back(pos);
        }
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / q_per_kv;
            const float* qrow = q.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            std::vector<double> scores;
            for (int pos : pos_list) {
                const std::size_t kvrow = std::size_t(pos) * kv_heads + kvh;
                const std::int8_t* krow = reinterpret_cast<const std::int8_t*>(kbuf.data()) +
                                           kvrow * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += double(qrow[d]) * float(krow[d]);
                scores.push_back(dot * scale * double(ksc[kvrow]));
            }
            double m = -INFINITY;
            for (double sc : scores) m = std::max(m, sc);
            double l = 0.0;
            for (double sc : scores) l += std::exp(sc - m);
            float* orow = ref.data() + (std::size_t(t) * q_heads + qh) * head_dim;
            for (std::size_t i = 0; i < pos_list.size(); ++i) {
                const double p = std::exp(scores[i] - m) / l;
                const std::size_t kvrow = std::size_t(pos_list[i]) * kv_heads + kvh;
                const std::int8_t* vrow = reinterpret_cast<const std::int8_t*>(vbuf.data()) +
                                           kvrow * head_dim;
                const double vscale = double(vsc[kvrow]);
                for (int d = 0; d < head_dim; ++d)
                    orow[d] += float(p * double(vrow[d]) * vscale);
            }
        }
    }

    const DiffStats st = compare_vectors(ref, got);
    const bool pass = std::isfinite(st.max_abs) && st.max_abs <= 5e-4 &&
                       st.cosine > 0.999999 && kernel_ok;
    std::printf("QSA-int8 %-18s q=%2d kv=%2d D=%3d tok=%2d pos0=%2d budget=%d max_abs=%.3g cosine=%.9f%s %s\n",
                label, q_heads, kv_heads, head_dim, tokens, pos0, block_budget, st.max_abs,
                st.cosine, traced ? (kernel_ok ? " kernel=PASS" : " kernel=FAIL") : "",
                pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    bool ok = true;

    // A captured decode graph updates this device-resident position between replays.
    ok = run_gqa_dynamic_pos_case() && ok;

    // GQA prefill cases. Qwen4 geometry is 24 Q heads / 2 KV heads = q_per_kv 12,
    // head_dim 256 (NQ=4, bq=(8*4)/12=2 with the tloc < bq guard).
    ok = run_gqa_case("qwen4-24q2kv-d256", 24, 2, 256, 10, 0, 64, 0, 0) && ok;
    ok = run_gqa_case("qwen4-pos7", 24, 2, 256, 9, 7, 64, 0, 0) && ok;
    ok = run_gqa_case("qwen4-d128", 24, 2, 128, 13, 5, 64, 0, 0) && ok;
    ok = run_gqa_case("d512-q16", 16, 1, 512, 9, 3, 32, 0, 0) && ok;
    ok = run_gqa_case("qperkv3", 24, 8, 128, 11, 0, 64, 0, 0) && ok;
    ok = run_gqa_case("qperkv8", 32, 4, 128, 12, 0, 64, 0, 0) && ok;
    ok = run_gqa_case("qwen4-window-ring", 24, 2, 256, 10, 8, 64, 12, 16) && ok;
    ok = run_gqa_case("qperkv4", 8, 2, 128, 9, 4, 32, 0, 0) && ok;
    // Non-causal attention (DFlash) must be honoured by every dispatch branch:
    // query-tiled prefill, tile kernel, grouped decode kernel, fixed/generic fallbacks and
    // the BF16 split-KV path (split needs span_rows >= 2048).
    ok = run_gqa_case("nc-prefill-d128", 8, 2, 128, 9, 4, 32, 0, 0, true) && ok;
    ok = run_gqa_case("nc-tile-d64", 4, 2, 64, 9, 0, 32, 0, 0, true) && ok;
    ok = run_gqa_case("nc-grouped", 8, 1, 128, 4, 2, 32, 0, 0, true) && ok;
    ok = run_gqa_case("nc-fixed-d128", 2, 1, 128, 4, 2, 32, 0, 0, true) && ok;
    ok = run_gqa_case("nc-generic-d64", 2, 1, 64, 4, 2, 32, 0, 0, true) && ok;
    ok = run_gqa_case("causal-prefill-d128", 8, 2, 128, 9, 4, 32, 0, 0, false) && ok;
    ok = run_gqa_case("nc-split-d128", 8, 2, 128, 4, 2048, 2056, 0, 0, true, 4) && ok;
    ok = run_gqa_case("causal-split-d128", 8, 2, 128, 4, 2048, 2056, 0, 0, false, 4) && ok;

    // INT8 dense KV attention: grouped GQA kernel for prefill (tokens >= 8), original
    // per-head kernel for small decode batches.
    ok = run_gqa_int8_case("qwen4-24q2kv-d256", 24, 2, 256, 10, 0, 64, 0, 0) && ok;
    ok = run_gqa_int8_case("qwen4-window-ring", 24, 2, 256, 10, 8, 64, 12, 16) && ok;
    ok = run_gqa_int8_case("d512-q16", 16, 1, 512, 9, 3, 32, 0, 0) && ok;
    ok = run_gqa_int8_case("qperkv8", 32, 4, 128, 12, 0, 64, 0, 0) && ok;
    ok = run_gqa_int8_case("decode-ungrouped", 24, 2, 256, 4, 0, 64, 0, 0) && ok;

    // INT8 QSA sparse attention: grouped GQA kernel for prefill rows (tokens >= 8) with
    // verification tree, plus the original per-head kernel below that threshold.
    {
        std::vector<int> c8 = {1, 1, 1, 2, 2, 2, 2, 3};
        std::vector<int> s8;
        for (int t = 0; t < 8; ++t) {
            s8.push_back(0);
            s8.push_back(1);
            s8.push_back(2);
        }
        std::vector<int> parent8 = {-1, 0, 0, 1, 1, 2, 2, 3};
        ok = run_qsa_int8_case("qwen4-8tok-tree", 24, 2, 256, 8, 4, 32, 3, c8, s8,
                                parent8) && ok;
        std::vector<int> c4 = {1, 1, 1, 1};
        std::vector<int> s4 = {0, 0, 0, 0};
        std::vector<int> parent4 = {-1, 0, 0, 2};
        ok = run_qsa_int8_case("qwen4-4tok-tree", 24, 2, 256, 4, 4, 32, 1, c4, s4,
                                parent4) && ok;
        std::vector<int> parent8b = {-1, 0, 0, 1, 1, 2, 2, 3};
        ok = run_qsa_int8_case("d128-qperkv4", 8, 2, 128, 8, 4, 32, 3, c8, s8,
                                parent8b) && ok;
    }

    // QSA grouped tree cases. Verify-batch positions (tail and selected blocks) must be
    // visible only to their descendants.
    {
        std::vector<int> counts = {1, 2, 2, 3};
        std::vector<int> selected = {0, 0, 0, 1, 0, 1, 0, 1}; // 4 tokens x budget 2
        // tokens=4, pos0=8, budget=2: t0 count1 block0; t1 count2 blocks0,1;
        // t2 count2 blocks0,1; t3 count2 blocks0,1 (tail_count=0 at qpos=11).
        std::vector<int> c2 = {1, 2, 2, 2};
        std::vector<int> parent_branch = {-1, 0, 0, 2};
        std::vector<int> parent_chain = {-1, 0, 1, 2};
        ok = run_qsa_tree_case("qwen4-branch", 24, 2, 256, 4, 8, 32, 2, c2, selected,
                                parent_branch, 0, true) && ok;
        ok = run_qsa_tree_case("qwen4-chain", 24, 2, 256, 4, 8, 32, 2, c2, selected,
                                parent_chain, 0, false) && ok;
        // Verify-batch positions come from the tail here (pos0=4, block 0 is prefix).
        std::vector<int> c3 = {1, 1, 1, 1};
        std::vector<int> sel3 = {0, 0, 0, 0};
        ok = run_qsa_tree_case("verify-tail-branch", 24, 2, 256, 4, 4, 24, 1, c3, sel3,
                                parent_branch, 0, true) && ok;
        // D=128 grouped tree with q_per_kv=4 and a 3-node tree.
        std::vector<int> c4 = {1, 1, 1};
        std::vector<int> sel4 = {0, 0, 0};
        std::vector<int> parent4 = {-1, 0, 0};
        ok = run_qsa_tree_case("d128-qperkv4", 8, 2, 128, 3, 4, 24, 1, c4, sel4, parent4, 0,
                                true) && ok;
    }

    // MLA attention: original kernel, head-shared prefill kernel (mode 1) and head-shared
    // decode kernel (mode 2).
    ok = run_mla_case("mla-old-t1", 16, 1, 0, 64, 32, 8, 0) && ok;
    ok = run_mla_case("mla-old-t3", 16, 3, 5, 96, 64, 8, 0) && ok;
    ok = run_mla_case("mla-shared-h8-t1", 16, 1, 0, 64, 32, 8, 1) && ok;
    ok = run_mla_case("mla-shared-h8-partial", 5, 3, 2, 96, 64, 8, 1) && ok;
    ok = run_mla_case("mla-shared-h4-t2", 16, 2, 7, 64, 32, 4, 1) && ok;
    ok = run_mla_case("mla-shared-full", 16, 2, 3, 576, 512, 8, 1) && ok;
    ok = run_mla_case("mla-decode-h4-t1", 16, 1, 3, 64, 32, 4, 2) && ok;
    ok = run_mla_case("mla-decode-h2-partial", 5, 3, 4, 96, 64, 2, 2) && ok;
    ok = run_mla_case("mla-decode-h4-t2", 16, 2, 15, 64, 32, 4, 2) && ok;
    ok = run_mla_case("mla-decode-full", 16, 1, 5, 576, 512, 4, 2) && ok;
    ok = run_mla_case("mla-split-h4-t1", 16, 1, 33, 64, 32, 4, 3) && ok;
    ok = run_mla_case("mla-split-h2-partial", 5, 3, 40, 96, 64, 2, 3) && ok;
    ok = run_mla_case("mla-split-h4-multi", 16, 2, 21, 64, 32, 4, 3) && ok;
    ok = run_mla_case("mla-split-full", 16, 1, 50, 576, 512, 4, 3) && ok;

    std::printf("%s\n", ok ? "attention oracles PASS" : "attention oracles FAIL");
    return ok ? 0 : 1;
}
