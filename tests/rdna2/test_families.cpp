// Kernel oracle checks for the Gemma 4 / Flint elementwise ops and attention sinks.
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/ops/ggml_kernels.h"
#include "rdna2/ops/hy4_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace ninfer::rdna2;

namespace {

std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if (u & 0x007FFFFFu) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
        return static_cast<std::uint16_t>(u >> 16);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32_bits(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

template <class T>
std::vector<T> copy_d2h(DeviceBuffer& b, std::size_t n, Stream& s) {
    std::vector<T> out(n);
    NINFER_HIP_CHECK(hipMemcpyAsync(out.data(), b.data(), n * sizeof(T),
                                   hipMemcpyDeviceToHost, s.handle()));
    s.synchronize();
    return out;
}

template <class T>
void copy_h2d(DeviceBuffer& b, const std::vector<T>& src, Stream& s) {
    NINFER_HIP_CHECK(hipMemcpyAsync(b.data(), src.data(), src.size() * sizeof(T),
                                   hipMemcpyHostToDevice, s.handle()));
    s.synchronize();
}

double gelu_tanh(double x) {
    return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

bool close_f32(const std::vector<float>& got, const std::vector<double>& ref, double tol,
               const char* label, double* max_abs_out) {
    double max_abs = 0.0;
    int bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(double(got[i]) - ref[i]);
        max_abs = std::max(max_abs, d);
        if (d > tol + 1e-5 * std::fabs(ref[i])) {
            if (bad < 4)
                std::fprintf(stderr, "%s[%zu]: got=%.9g ref=%.9g d=%.3g\n", label, i, got[i],
                             ref[i], d);
            ++bad;
        }
    }
    if (max_abs_out) *max_abs_out = max_abs;
    std::printf("%s: n=%zu max_abs=%.4g bad=%d PASS=%d\n", label, got.size(), max_abs, bad,
                bad == 0 ? 1 : 0);
    return bad == 0;
}

} // namespace

int main() {
    try {
        Device device;
        auto stream = device.create_stream();
        auto& s = *stream;
        bool ok = true;

        // ---- Elementwise Gemma 4 / Flint ops ----
        {
            const int n = 1025;
            std::mt19937 rng(17);
            std::normal_distribution<float> dist(0.0f, 1.5f);
            std::vector<float> gate(n), up(n), x(n);
            for (int i = 0; i < n; ++i) {
                gate[i] = dist(rng);
                up[i] = dist(rng);
                x[i] = dist(rng);
            }
            DeviceBuffer gd = DeviceBuffer::allocate(n * 4, "gate");
            DeviceBuffer ud = DeviceBuffer::allocate(n * 4, "up");
            DeviceBuffer xd = DeviceBuffer::allocate(n * 4, "x");
            DeviceBuffer sd = DeviceBuffer::allocate(n * 4, "scale");
            std::vector<float> scale(16);
            for (int i = 0; i < 16; ++i) scale[i] = 0.25f + 0.1f * float(i);
            DeviceBuffer cold = DeviceBuffer::allocate(16 * 4, "col");
            copy_h2d(gd, gate, s);
            copy_h2d(ud, up, s);
            copy_h2d(xd, x, s);
            copy_h2d(cold, scale, s);

            ops::ggml::gelu_tanh_mul_f32(gd.as<float>(), ud.as<float>(), n, gd.as<float>(),
                                         s.handle());
            auto got = copy_d2h<float>(gd, n, s);
            std::vector<double> ref(n);
            for (int i = 0; i < n; ++i) ref[i] = gelu_tanh(gate[i]) * up[i];
            double e = 0.0;
            ok &= close_f32(got, ref, 1e-5, "gelu_tanh_mul", &e);

            ops::ggml::scale_inplace_f32(xd.as<float>(), n, -0.375f, s.handle());
            got = copy_d2h<float>(xd, n, s);
            for (int i = 0; i < n; ++i) ref[i] = double(x[i]) * -0.375;
            ok &= close_f32(got, ref, 1e-6, "scale_inplace", &e);

            const int rows = 3, width = 16;
            std::vector<float> colx(rows * width);
            for (int i = 0; i < rows * width; ++i) colx[i] = float(i % width) - 7.5f;
            copy_h2d(sd, colx, s);
            ops::ggml::scale_cols_f32(sd.as<float>(), cold.as<float>(), rows, width, s.handle());
            got = copy_d2h<float>(sd, rows * width, s);
            for (int i = 0; i < rows * width; ++i)
                ref[i] = double(colx[i]) * scale[i % width];
            ok &= close_f32(got, ref, 1e-6, "scale_cols", &e);

            const float cap = 30.0f;
            ops::ggml::softcap_f32(xd.as<float>(), n, cap, s.handle());
            got = copy_d2h<float>(xd, n, s);
            for (int i = 0; i < n; ++i) {
                const double y = double(x[i]) * -0.375;
                ref[i] = double(cap) * std::tanh(y / double(cap));
            }
            ok &= close_f32(got, ref, 2e-6, "softcap", &e);
        }

        // ---- Attention with per-head learnable sink logits (Flint) ----
        {
            const int T = 4, pos0 = 2, max_context = 16;
            const int q_heads = 4, kv_heads = 2, head_dim = 8;
            const int window = 3; // query sees itself and two previous positions
            const int cache_rows = 0;
            std::mt19937 rng(91);
            std::normal_distribution<float> dist(0.0f, 0.6f);
            std::vector<float> q(T * q_heads * head_dim);
            for (float& v : q) v = dist(rng);
            std::vector<float> all_k(max_context * kv_heads * head_dim);
            std::vector<float> all_v(max_context * kv_heads * head_dim);
            for (float& v : all_k) v = dist(rng);
            for (float& v : all_v) v = dist(rng);
            std::vector<float> sinks(q_heads);
            for (int h = 0; h < q_heads; ++h) sinks[h] = dist(rng) * 1.5f;

            std::vector<std::uint16_t> kbf(max_context * kv_heads * head_dim);
            std::vector<std::uint16_t> vbf(max_context * kv_heads * head_dim);
            std::vector<double> ref(T * q_heads * head_dim, 0.0);
            for (int pos = 0; pos < max_context; ++pos) {
                for (int i = 0; i < kv_heads * head_dim; ++i) {
                    kbf[pos * kv_heads * head_dim + i] = f32_to_bf16(all_k[pos * kv_heads * head_dim + i]);
                    vbf[pos * kv_heads * head_dim + i] = f32_to_bf16(all_v[pos * kv_heads * head_dim + i]);
                }
            }
            for (int t = 0; t < T; ++t) {
                const int qpos = pos0 + t;
                for (int h = 0; h < q_heads; ++h) {
                    const int kvh = h / (q_heads / kv_heads);
                    const int s_begin = std::max(0, qpos - window + 1);
                    std::vector<double> sc(qpos - s_begin + 1, 0.0);
                    double mx = sinks[h];
                    for (int sp = s_begin; sp <= qpos; ++sp) {
                        double dot = 0.0;
                        for (int dd = 0; dd < head_dim; ++dd) {
                            const double kv = bf16_to_f32_bits(
                                kbf[sp * kv_heads * head_dim + kvh * head_dim + dd]);
                            dot += double(q[(t * q_heads + h) * head_dim + dd]) * kv;
                        }
                        sc[sp - s_begin] = dot / std::sqrt(double(head_dim));
                        mx = std::max(mx, sc[sp - s_begin]);
                    }
                    double denom = std::exp(double(sinks[h]) - mx);
                    for (double& v : sc) {
                        v = std::exp(v - mx);
                        denom += v;
                    }
                    for (int dd = 0; dd < head_dim; ++dd) {
                        double acc = 0.0;
                        for (int sp = s_begin; sp <= qpos; ++sp) {
                            const double vv = bf16_to_f32_bits(
                                vbf[sp * kv_heads * head_dim + kvh * head_dim + dd]);
                            acc += sc[sp - s_begin] * vv;
                        }
                        ref[(t * q_heads + h) * head_dim + dd] = acc / denom;
                    }
                }
            }
            DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "q");
            DeviceBuffer kd = DeviceBuffer::allocate(kbf.size() * 2, "k");
            DeviceBuffer vd = DeviceBuffer::allocate(vbf.size() * 2, "v");
            DeviceBuffer sd = DeviceBuffer::allocate(sinks.size() * 4, "sinks");
            DeviceBuffer od = DeviceBuffer::allocate(q.size() * 4, "out");
            copy_h2d(qd, q, s);
            copy_h2d(kd, kbf, s);
            copy_h2d(vd, vbf, s);
            copy_h2d(sd, sinks, s);
            // Store every position (including prefill prefix) through the ordinary KV store.
            std::vector<float> khost(max_context * kv_heads * head_dim);
            std::vector<float> vhost(max_context * kv_heads * head_dim);
            for (std::size_t i = 0; i < khost.size(); ++i) {
                khost[i] = all_k[i];
                vhost[i] = all_v[i];
            }
            std::vector<std::uint16_t> zero_k = kbf;
            (void)zero_k;
            for (int pos = 0; pos < pos0; ++pos) {
                DeviceBuffer kt = DeviceBuffer::allocate(kv_heads * head_dim * 4, "kt");
                DeviceBuffer vt = DeviceBuffer::allocate(kv_heads * head_dim * 4, "vt");
                std::vector<float> sk(khost.begin() + pos * kv_heads * head_dim,
                                      khost.begin() + (pos + 1) * kv_heads * head_dim);
                std::vector<float> sv(vhost.begin() + pos * kv_heads * head_dim,
                                      vhost.begin() + (pos + 1) * kv_heads * head_dim);
                copy_h2d(kt, sk, s);
                copy_h2d(vt, sv, s);
                ops::ggml::kv_store_bf16(kd.as<std::uint16_t>(), vd.as<std::uint16_t>(),
                                         kt.as<float>(), vt.as<float>(), 1, pos, kv_heads,
                                         head_dim, max_context, s.handle(), cache_rows);
            }
            // The current T positions are stored to kd/vd in a scratch buffer first; reuse
            // the all-position cache built above only for the prefix. For simplicity store
            // the whole prefix up to pos0 + T in one call using the raw host arrays.
            DeviceBuffer kcur = DeviceBuffer::allocate(T * kv_heads * head_dim * 4, "kcur");
            DeviceBuffer vcur = DeviceBuffer::allocate(T * kv_heads * head_dim * 4, "vcur");
            std::vector<float> kt(T * kv_heads * head_dim), vt(T * kv_heads * head_dim);
            for (int i = 0; i < T * kv_heads * head_dim; ++i) {
                kt[i] = khost[pos0 * kv_heads * head_dim + i];
                vt[i] = vhost[pos0 * kv_heads * head_dim + i];
            }
            copy_h2d(kcur, kt, s);
            copy_h2d(vcur, vt, s);
            ops::ggml::kv_store_bf16(kd.as<std::uint16_t>(), vd.as<std::uint16_t>(),
                                     kcur.as<float>(), vcur.as<float>(), T, pos0, kv_heads,
                                     head_dim, max_context, s.handle(), cache_rows);
            ops::ggml::attention_gqa_sink_f32(
                qd.as<float>(), kd.as<std::uint16_t>(), vd.as<std::uint16_t>(), T, pos0,
                max_context, q_heads, kv_heads, head_dim, sd.as<float>(), od.as<float>(),
                s.handle(), 1.0f / std::sqrt(float(head_dim)), window, cache_rows);
            auto got = copy_d2h<float>(od, q.size(), s);
            double e = 0.0;
            ok &= close_f32(got, ref, 2e-3, "attention_gqa_sink", &e);
        }

        // ---- GQA attention oracle: SWA (head_dim 256, q/kv 2) and full (head_dim 512, q/kv 8) ----
        {
            auto run_case = [&](const char* name, int T, int q_heads, int kv_heads,
                                int head_dim, int window, int max_context, int cache_rows,
                                int pos0) {
                std::mt19937 rng(77 + head_dim + window + cache_rows + pos0);
                std::normal_distribution<float> dist(0.0f, 0.5f);
                std::vector<float> q(T * q_heads * head_dim);
                for (float& x : q) x = dist(rng);
                const int max_pos = pos0 + T;
                std::vector<std::uint16_t> kpos(max_pos * kv_heads * head_dim);
                std::vector<std::uint16_t> vpos(max_pos * kv_heads * head_dim);
                for (std::uint16_t& x : kpos) x = f32_to_bf16(dist(rng));
                for (std::uint16_t& x : vpos) x = f32_to_bf16(dist(rng));
                std::vector<std::uint16_t> kbf(max_context * kv_heads * head_dim);
                std::vector<std::uint16_t> vbf(max_context * kv_heads * head_dim);
                for (int sp = 0; sp < max_pos; ++sp) {
                    const int row = (cache_rows > 0) ? (sp % cache_rows) : sp;
                    if (row >= max_context) continue;
                    for (int i = 0; i < kv_heads * head_dim; ++i) {
                        kbf[std::size_t(row) * kv_heads * head_dim + i] =
                            kpos[std::size_t(sp) * kv_heads * head_dim + i];
                        vbf[std::size_t(row) * kv_heads * head_dim + i] =
                            vpos[std::size_t(sp) * kv_heads * head_dim + i];
                    }
                }
                const double scale = 1.0 / std::sqrt(double(head_dim));
                std::vector<double> ref(q.size());
                for (int t = 0; t < T; ++t) {
                    const int qpos = pos0 + t;
                    const int s_begin = (window > 0 && qpos - window + 1 > 0)
                                            ? (qpos - window + 1)
                                            : 0;
                    for (int qh = 0; qh < q_heads; ++qh) {
                        const int kvh = qh / (q_heads / kv_heads);
                        std::vector<double> sc(qpos - s_begin + 1);
                        double mx = -std::numeric_limits<double>::infinity();
                        for (int sp = s_begin; sp <= qpos; ++sp) {
                            const int row = (cache_rows > 0) ? (sp % cache_rows) : sp;
                            double dot = 0.0;
                            if (sp >= 0 && sp < max_context && row >= 0 && row < max_context) {
                                for (int d = 0; d < head_dim; ++d) {
                                    const double kv = bf16_to_f32_bits(
                                        kbf[(std::size_t(row) * kv_heads + kvh) * head_dim + d]);
                                    dot += double(q[(std::size_t(t) * q_heads + qh) * head_dim + d]) *
                                           kv;
                                }
                            }
                            sc[sp - s_begin] = dot * scale;
                            mx = std::max(mx, sc[sp - s_begin]);
                        }
                        double den = 0.0;
                        for (double& x : sc) {
                            x = std::exp(x - mx);
                            den += x;
                        }
                        for (int d = 0; d < head_dim; ++d) {
                            double acc = 0.0;
                            for (int sp = s_begin; sp <= qpos; ++sp) {
                                const int row = (cache_rows > 0) ? (sp % cache_rows) : sp;
                                if (sp < 0 || sp >= max_context || row < 0 || row >= max_context)
                                    continue;
                                const double vv = bf16_to_f32_bits(
                                    vbf[(std::size_t(row) * kv_heads + kvh) * head_dim + d]);
                                acc += sc[sp - s_begin] * vv;
                            }
                            ref[(std::size_t(t) * q_heads + qh) * head_dim + d] =
                                den > 0.0 ? acc / den : 0.0;
                        }
                    }
                }
                DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "q");
                DeviceBuffer kbd = DeviceBuffer::allocate(kbf.size() * 2, "k");
                DeviceBuffer vbd = DeviceBuffer::allocate(vbf.size() * 2, "v");
                DeviceBuffer od = DeviceBuffer::allocate(q.size() * 4, "o");
                copy_h2d(qd, q, s);
                copy_h2d(kbd, kbf, s);
                copy_h2d(vbd, vbf, s);
                auto check = [&](const char* path, bool tile_off, const char* tmode) {
                    od.zero(s);
                    _putenv_s("NINFER_RDNA2_NO_TILE_ATTN", tile_off ? "1" : "");
                    _putenv_s("NINFER_RDNA2_TILE_ATTN_MODE", tmode);
                    ops::ggml::attention_gqa_f32(
                        qd.as<float>(), kbd.as<std::uint16_t>(), vbd.as<std::uint16_t>(), T, pos0,
                        max_context, q_heads, kv_heads, head_dim, od.as<float>(), s.handle(),
                        float(scale), window, cache_rows);
                    _putenv_s("NINFER_RDNA2_NO_TILE_ATTN", "");
                    _putenv_s("NINFER_RDNA2_TILE_ATTN_MODE", "");
                    auto got = copy_d2h<float>(od, q.size(), s);
                    double e = 0.0;
                    std::string label = std::string(name) + ":" + path;
                    ok &= close_f32(got, ref, 2e-3, label.c_str(), &e);
                };
                check("old", true, "");
                check("tile", false, (head_dim <= 256) ? "swa" : "full");
                check("auto", false, "");
            };
            run_case("gqa_swa", 12, 16, 8, 256, 1024, 64, 64, 0);
            run_case("gqa_swa_win", 12, 16, 8, 256, 5, 64, 64, 0);
            run_case("gqa_swa_wrap", 12, 16, 8, 256, 20, 64, 32, 28);
            run_case("gqa_full", 12, 16, 2, 512, 0, 64, 0, 0);
            run_case("gqa_single", 1, 16, 8, 256, 1024, 64, 64, 0);
        }

        // ---- Hy4-Flash op oracles: iHC, Engram, clamped SwiGLU, MLA attention, indexer ----
        {
            constexpr double kPi = 3.14159265358979323846;
            auto norm_vec = [](const std::vector<double>& v) {
                double s = 0.0;
                for (double x : v) s += x * x;
                return std::sqrt(s);
            };
            (void)norm_vec;

            // iHC gates / collapse+norm / post and clamped SwiGLU.
            {
                const int T = 5, S = 4, H = 32, W = S * H;
                std::mt19937 rng(301);
                std::normal_distribution<float> dist(0.0f, 0.7f);
                std::vector<float> mix(T * 2 * S), scale = {0.35f, -0.45f},
                    base(2 * S), pre(T * S), post(T * S);
                for (float& v : mix) v = dist(rng);
                for (float& v : base) v = dist(rng);
                DeviceBuffer md = DeviceBuffer::allocate(mix.size() * 4, "m");
                DeviceBuffer scd = DeviceBuffer::allocate(scale.size() * 4, "s");
                DeviceBuffer bd = DeviceBuffer::allocate(base.size() * 4, "b");
                DeviceBuffer pred = DeviceBuffer::allocate(pre.size() * 4, "pre");
                DeviceBuffer postd = DeviceBuffer::allocate(post.size() * 4, "post");
                copy_h2d(md, mix, s);
                copy_h2d(scd, scale, s);
                copy_h2d(bd, base, s);
                const float hc_eps = 1e-6f, hc_mag = 2.0f;
                ops::hy4::ihc_gates_f32(md.as<float>(), scd.as<float>(), bd.as<float>(), T, S,
                                        hc_eps, hc_mag, pred.as<float>(), postd.as<float>(),
                                        s.handle());
                auto got_pre = copy_d2h<float>(pred, pre.size(), s);
                auto got_post = copy_d2h<float>(postd, post.size(), s);
                std::vector<double> ref_pre(T * S), ref_post(T * S);
                for (int t = 0; t < T; ++t)
                    for (int q = 0; q < S; ++q) {
                        const float* row = mix.data() + t * 2 * S;
                        ref_pre[t * S + q] =
                            1.0 / (1.0 + std::exp(-(double(row[q]) * scale[0] + base[q]))) +
                            hc_eps;
                        ref_post[t * S + q] =
                            hc_mag / (1.0 + std::exp(-(double(row[S + q]) * scale[1] +
                                                       base[S + q]))) +
                            hc_eps;
                    }
                ok &= close_f32(got_pre, ref_pre, 2e-6, "hy4_ihc_gates_pre", nullptr);
                ok &= close_f32(got_post, ref_post, 2e-6, "hy4_ihc_gates_post", nullptr);

                std::vector<float> h(T * S * H), weight(H), y(T * H);
                for (float& v : h) v = dist(rng);
                for (float& v : weight) v = 1.0f + 0.2f * dist(rng);
                for (float& v : y) v = dist(rng);
                DeviceBuffer hd = DeviceBuffer::allocate(h.size() * 4, "h");
                DeviceBuffer wd = DeviceBuffer::allocate(weight.size() * 4, "w");
                DeviceBuffer yd = DeviceBuffer::allocate(y.size() * 4, "y");
                DeviceBuffer curd = DeviceBuffer::allocate(T * H * 4, "cur");
                copy_h2d(hd, h, s);
                copy_h2d(wd, weight, s);
                copy_h2d(yd, y, s);
                ops::hy4::ihc_collapse_norm_f32(hd.as<float>(), pred.as<float>(),
                                                wd.as<float>(), T, S, H, 1e-5f, 1,
                                                curd.as<float>(), s.handle());
                auto got_cur = copy_d2h<float>(curd, T * H, s);
                std::vector<double> ref_cur(T * H);
                for (int t = 0; t < T; ++t) {
                    double ss = 0.0;
                    std::vector<double> c(H, 0.0);
                    for (int d = 0; d < H; ++d) {
                        double sum = 0.0;
                        for (int q = 0; q < S; ++q)
                            sum += double(ref_pre[t * S + q]) *
                                   h[(t * S + q) * H + d];
                        c[d] = sum;
                        ss += sum * sum;
                    }
                    double inv = 1.0 / std::sqrt(ss / H + 1e-5);
                    for (int d = 0; d < H; ++d)
                        ref_cur[t * H + d] = c[d] * inv * weight[d];
                }
                ok &= close_f32(got_cur, ref_cur, 2e-5, "hy4_ihc_collapse", nullptr);

                ops::hy4::ihc_post_f32(hd.as<float>(), yd.as<float>(), postd.as<float>(), T, S,
                                       H, s.handle());
                auto got_h = copy_d2h<float>(hd, h.size(), s);
                std::vector<double> ref_h(h.size());
                for (int t = 0; t < T; ++t)
                    for (int q = 0; q < S; ++q)
                        for (int d = 0; d < H; ++d)
                            ref_h[(t * S + q) * H + d] =
                                h[(t * S + q) * H + d] +
                                double(ref_post[t * S + q]) * y[t * H + d];
                ok &= close_f32(got_h, ref_h, 2e-5, "hy4_ihc_post", nullptr);

                const int n = 1025;
                std::vector<float> gate(n), up(n);
                for (int i = 0; i < n; ++i) {
                    gate[i] = dist(rng) * 4.0f;
                    up[i] = dist(rng) * 4.0f;
                }
                DeviceBuffer gd = DeviceBuffer::allocate(n * 4, "g");
                DeviceBuffer ud = DeviceBuffer::allocate(n * 4, "u");
                DeviceBuffer od = DeviceBuffer::allocate(n * 4, "o");
                copy_h2d(gd, gate, s);
                copy_h2d(ud, up, s);
                const float lim = 1.75f;
                ops::hy4::swiglu_clamped_f32(gd.as<float>(), ud.as<float>(), n, lim,
                                             od.as<float>(), s.handle());
                auto got_o = copy_d2h<float>(od, n, s);
                std::vector<double> ref_o(n);
                for (int i = 0; i < n; ++i) {
                    double g = std::min<double>(gate[i], lim);
                    double u = std::max<double>(-lim, std::min<double>(lim, up[i]));
                    ref_o[i] = g / (1.0 + std::exp(-g)) * u;
                }
                ok &= close_f32(got_o, ref_o, 2e-5, "hy4_swiglu_clamped", nullptr);
            }

            // Engram lookup norm and residual application.
            {
                const int T = 4, S = 4, H = 32, cols = 3, hd = 16;
                std::mt19937 rng(411);
                std::normal_distribution<float> dist(0.0f, 0.6f);
                std::vector<float> rows(T * cols * hd), ln(cols * hd), valid(T * cols);
                for (float& v : rows) v = dist(rng);
                for (float& v : ln) v = dist(rng);
                for (int i = 0; i < T * cols; ++i)
                    valid[i] = (i == 3 || i == 4) ? 0.0f : 1.0f;
                DeviceBuffer rd = DeviceBuffer::allocate(rows.size() * 4, "r");
                DeviceBuffer lnd = DeviceBuffer::allocate(ln.size() * 4, "ln");
                DeviceBuffer vd = DeviceBuffer::allocate(valid.size() * 4, "v");
                DeviceBuffer outd = DeviceBuffer::allocate(rows.size() * 4, "out");
                copy_h2d(rd, rows, s);
                copy_h2d(lnd, ln, s);
                copy_h2d(vd, valid, s);
                ops::hy4::engram_lookup_norm_f32(rd.as<float>(), lnd.as<float>(),
                                                 vd.as<float>(), T, cols, hd, 1.1920929e-7f,
                                                 outd.as<float>(), s.handle());
                auto got = copy_d2h<float>(outd, rows.size(), s);
                std::vector<double> ref(rows.size());
                for (int t = 0; t < T; ++t)
                    for (int c = 0; c < cols; ++c) {
                        double ss = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            const double x = rows[(t * cols + c) * hd + d];
                            ss += x * x;
                        }
                        const double inv = 1.0 / std::sqrt(ss / hd + 1.1920929e-7f);
                        for (int d = 0; d < hd; ++d)
                            ref[(t * cols + c) * hd + d] =
                                rows[(t * cols + c) * hd + d] * inv *
                                ln[c * hd + d] * valid[t * cols + c];
                    }
                ok &= close_f32(got, ref, 2e-5, "hy4_engram_lookup_norm", nullptr);

                std::vector<float> h(T * S * H), kv(T * (S + 1) * H), gw(S * H),
                    pg(H), hcs(S * H);
                for (float& v : h) v = dist(rng);
                for (float& v : kv) v = dist(rng);
                for (float& v : gw) v = dist(rng);
                for (float& v : pg) v = 1.0f + 0.1f * dist(rng);
                for (float& v : hcs) v = 0.2f * dist(rng);
                DeviceBuffer hd_b = DeviceBuffer::allocate(h.size() * 4, "h");
                DeviceBuffer kvd = DeviceBuffer::allocate(kv.size() * 4, "kv");
                DeviceBuffer gwd = DeviceBuffer::allocate(gw.size() * 4, "gw");
                DeviceBuffer pgd = DeviceBuffer::allocate(pg.size() * 4, "pg");
                DeviceBuffer hcsd = DeviceBuffer::allocate(hcs.size() * 4, "hcs");
                copy_h2d(hd_b, h, s);
                copy_h2d(kvd, kv, s);
                copy_h2d(gwd, gw, s);
                copy_h2d(pgd, pg, s);
                copy_h2d(hcsd, hcs, s);
                const float eeps = 1.1920929e-7f;
                ops::hy4::engram_apply_f32(hd_b.as<float>(), kvd.as<float>(),
                                           gwd.as<float>(), pgd.as<float>(),
                                           hcsd.as<float>(), vd.as<float>(), T, S, H, cols,
                                           eeps, s.handle());
                auto got_h = copy_d2h<float>(hd_b, h.size(), s);
                std::vector<double> ref_h(h.size());
                for (int t = 0; t < T; ++t) {
                    bool any = false;
                    for (int c = 0; c < cols; ++c)
                        if (valid[t * cols + c] > 0.0f) any = true;
                    if (!any) {
                        for (int q = 0; q < S * H; ++q)
                            ref_h[t * S * H + q] = h[t * S * H + q];
                        continue;
                    }
                    std::vector<double> vinv(H, 0.0), signal(H, 0.0), gate_s(S, 0.0);
                    double ss = 0.0;
                    for (int d = 0; d < H; ++d) {
                        const double x = kv[(t * (S + 1) + S) * H + d];
                        ss += x * x;
                    }
                    const double vi = 1.0 / std::sqrt(ss / H + eeps);
                    for (int d = 0; d < H; ++d)
                        signal[d] = kv[(t * (S + 1) + S) * H + d] * vi * pg[d];
                    for (int q = 0; q < S; ++q) {
                        double sx = 0.0, sk = 0.0, dot = 0.0;
                        for (int d = 0; d < H; ++d) {
                            const double xv = h[(t * S + q) * H + d];
                            const double kvv = kv[(t * (S + 1) + q) * H + d];
                            sx += xv * xv;
                            sk += kvv * kvv;
                        }
                        const double xi = 1.0 / std::sqrt(sx / H + eeps);
                        const double ki = 1.0 / std::sqrt(sk / H + eeps);
                        for (int d = 0; d < H; ++d) {
                            const double xv = h[(t * S + q) * H + d];
                            const double kvv = kv[(t * (S + 1) + q) * H + d];
                            dot += (xv * xi) * (kvv * ki) * gw[q * H + d];
                        }
                        dot /= std::sqrt(double(H));
                        const double sign = dot < 0.0 ? -1.0 : 1.0;
                        gate_s[q] = 1.0 / (1.0 + std::exp(-(sign * std::sqrt(
                                                              std::max(std::fabs(dot), 1e-6)))));
                    }
                    for (int q = 0; q < S; ++q)
                        for (int d = 0; d < H; ++d)
                            ref_h[(t * S + q) * H + d] =
                                h[(t * S + q) * H + d] +
                                signal[d] * (gate_s[q] + hcs[q * H + d]);
                }
                ok &= close_f32(got_h, ref_h, 4e-5, "hy4_engram_apply", nullptr);
            }

            // MLA BF16-cache attention with sinks: sliding ring window and sparse picks.
            {
                const int qk = 16, vd = 8, heads = 2;
                std::mt19937 rng(512);
                std::normal_distribution<float> dist(0.0f, 0.5f);
                std::vector<float> sinks(heads);
                for (float& v : sinks) v = dist(rng);
                {
                    const int cache_rows = 8, pos0 = 6, T = 4, max_rows = 12;
                    std::vector<std::uint16_t> cache(cache_rows * qk, 0);
                    std::vector<float> kpos(max_rows * qk);
                    for (float& v : kpos) v = dist(rng);
                    for (int pos = 0; pos < pos0 + T; ++pos) {
                        const int row = pos % cache_rows;
                        for (int d = 0; d < qk; ++d)
                            cache[row * qk + d] = f32_to_bf16(kpos[pos * qk + d]);
                    }
                    std::vector<float> q(T * heads * qk);
                    for (float& v : q) v = dist(rng);
                    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "q");
                    DeviceBuffer kd = DeviceBuffer::allocate(cache.size() * 2, "k");
                    DeviceBuffer sd = DeviceBuffer::allocate(heads * 4, "s");
                    DeviceBuffer od = DeviceBuffer::allocate(T * heads * vd * 4, "o");
                    copy_h2d(qd, q, s);
                    copy_h2d(kd, cache, s);
                    copy_h2d(sd, sinks, s);
                    const float scale = 1.0f / std::sqrt(float(qk));
                    const int window = 4;
                    ops::hy4::mla_attention_f32(qd.as<float>(), kd.as<std::uint16_t>(),
                                                T, pos0, heads, qk, vd, sd.as<float>(), scale,
                                                window, cache_rows, nullptr, 0, 4, 0,
                                                od.as<float>(), s.handle());
                    auto got = copy_d2h<float>(od, T * heads * vd, s);
                    std::vector<double> ref(T * heads * vd, 0.0);
                    for (int t = 0; t < T; ++t) {
                        const int qpos = pos0 + t;
                        for (int h = 0; h < heads; ++h) {
                            const float* qrow = q.data() + (t * heads + h) * qk;
                            std::vector<int> poss;
                            for (int sp = std::max(0, qpos - window + 1); sp <= qpos; ++sp)
                                poss.push_back(sp);
                            double mx = sinks[h];
                            std::vector<double> sc(poss.size());
                            for (std::size_t i = 0; i < poss.size(); ++i) {
                                const int row = poss[i] % cache_rows;
                                double dot = 0.0;
                                for (int d = 0; d < qk; ++d)
                                    dot += double(qrow[d]) *
                                           double(bf16_to_f32_bits(cache[row * qk + d]));
                                sc[i] = dot * scale;
                                mx = std::max(mx, sc[i]);
                            }
                            double den = std::exp(double(sinks[h]) - mx);
                            for (double& x : sc) {
                                x = std::exp(x - mx);
                                den += x;
                            }
                            for (int d = 0; d < vd; ++d) {
                                double acc = 0.0;
                                for (std::size_t i = 0; i < poss.size(); ++i) {
                                    const int row = poss[i] % cache_rows;
                                    acc += sc[i] *
                                           double(bf16_to_f32_bits(cache[row * qk + d]));
                                }
                                ref[((t * heads + h) * vd) + d] = acc / den;
                            }
                        }
                    }
                    ok &= close_f32(got, ref, 2e-5, "hy4_mla_ring_window", nullptr);
                }
                {
                    const int T = 2, pos0 = 8, kpool = 4, n_picks = 1;
                    std::vector<std::uint16_t> cache(16 * qk, 0);
                    std::vector<float> kpos(16 * qk);
                    for (float& v : kpos) v = dist(rng);
                    for (int pos = 0; pos < 12; ++pos)
                        for (int d = 0; d < qk; ++d)
                            cache[pos * qk + d] = f32_to_bf16(kpos[pos * qk + d]);
                    std::vector<float> q(T * heads * qk);
                    for (float& v : q) v = dist(rng);
                    std::vector<std::int32_t> picks = {0, 1};
                    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "q");
                    DeviceBuffer kd = DeviceBuffer::allocate(cache.size() * 2, "k");
                    DeviceBuffer sd = DeviceBuffer::allocate(heads * 4, "s");
                    DeviceBuffer pd = DeviceBuffer::allocate(picks.size() * 4, "p");
                    DeviceBuffer od = DeviceBuffer::allocate(T * heads * vd * 4, "o");
                    copy_h2d(qd, q, s);
                    copy_h2d(kd, cache, s);
                    copy_h2d(sd, sinks, s);
                    copy_h2d(pd, picks, s);
                    const float scale = 1.0f / std::sqrt(float(qk));
                    ops::hy4::mla_attention_f32(qd.as<float>(), kd.as<std::uint16_t>(),
                                                T, pos0, heads, qk, vd, sd.as<float>(), scale,
                                                0, 0, pd.as<std::int32_t>(), n_picks, kpool,
                                                1, od.as<float>(), s.handle());
                    auto got = copy_d2h<float>(od, T * heads * vd, s);
                    std::vector<double> ref(T * heads * vd, 0.0);
                    for (int t = 0; t < T; ++t) {
                        const int qpos = pos0 + t;
                        const int grp = qpos / kpool;
                        std::vector<int> poss;
                        const int blk = picks[t];
                        for (int k = 0; k < kpool; ++k) poss.push_back(blk * kpool + k);
                        for (int sp = grp * kpool; sp <= qpos; ++sp) poss.push_back(sp);
                        for (int h = 0; h < heads; ++h) {
                            const float* qrow = q.data() + (t * heads + h) * qk;
                            double mx = sinks[h];
                            std::vector<double> sc(poss.size());
                            for (std::size_t i = 0; i < poss.size(); ++i) {
                                const int row = poss[i];
                                double dot = 0.0;
                                for (int d = 0; d < qk; ++d)
                                    dot += double(qrow[d]) *
                                           double(bf16_to_f32_bits(cache[row * qk + d]));
                                sc[i] = dot * scale;
                                mx = std::max(mx, sc[i]);
                            }
                            double den = std::exp(double(sinks[h]) - mx);
                            for (double& x : sc) {
                                x = std::exp(x - mx);
                                den += x;
                            }
                            for (int d = 0; d < vd; ++d) {
                                double acc = 0.0;
                                for (std::size_t i = 0; i < poss.size(); ++i) {
                                    const int row = poss[i];
                                    acc += sc[i] *
                                           double(bf16_to_f32_bits(cache[row * qk + d]));
                                }
                                ref[((t * heads + h) * vd) + d] = acc / den;
                            }
                        }
                    }
                    ok &= close_f32(got, ref, 2e-5, "hy4_mla_sparse_picks", nullptr);
                }
                {
                    // Host-staged MLA: token0 picks block 1 (positions 4..7) + tail 8;
                    // token1 picks block 0 (positions 0..3) + tail 8..9.
                    const int T = 2, pos0 = 8, kpool = 4, n_picks = 1, tail_start = 8;
                    std::vector<float> kpos(10 * qk);
                    for (float& v : kpos) v = dist(rng);
                    std::vector<std::uint16_t> stage(16 * qk, 0);
                    auto put_row = [&](int stage_row, int abs_pos) {
                        for (int d = 0; d < qk; ++d)
                            stage[stage_row * qk + d] = f32_to_bf16(kpos[abs_pos * qk + d]);
                    };
                    for (int j = 0; j < 4; ++j) put_row(j, 4 + j);       // block 1
                    for (int j = 0; j < 4; ++j) put_row(4 + j, j);       // block 0
                    put_row(8, 8);                                       // token0 tail
                    put_row(12, 8);                                      // token1 tail
                    put_row(13, 9);
                    std::vector<float> q(T * heads * qk);
                    for (float& v : q) v = dist(rng);
                    std::vector<std::int32_t> picks = {0, 4};
                    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "q");
                    DeviceBuffer sd = DeviceBuffer::allocate(stage.size() * 2, "stage");
                    DeviceBuffer pd = DeviceBuffer::allocate(picks.size() * 4, "picks");
                    DeviceBuffer sk = DeviceBuffer::allocate(heads * 4, "sinks");
                    DeviceBuffer od = DeviceBuffer::allocate(T * heads * vd * 4, "o");
                    copy_h2d(qd, q, s);
                    copy_h2d(sd, stage, s);
                    copy_h2d(pd, picks, s);
                    copy_h2d(sk, sinks, s);
                    const float scale = 1.0f / std::sqrt(float(qk));
                    ops::hy4::mla_attention_staged_f32(
                        qd.as<float>(), sd.as<std::uint16_t>(), pd.as<std::int32_t>(), T,
                        pos0, heads, qk, vd, sk.as<float>(), scale, n_picks, kpool, 1,
                        tail_start, od.as<float>(), s.handle());
                    auto got = copy_d2h<float>(od, T * heads * vd, s);
                    std::vector<double> ref(T * heads * vd, 0.0);
                    const std::vector<std::vector<int>> rows = {
                        {0, 1, 2, 3, 8}, {4, 5, 6, 7, 12, 13}};
                    for (int t = 0; t < T; ++t)
                        for (int h = 0; h < heads; ++h) {
                            const float* qrow = q.data() + (t * heads + h) * qk;
                            std::vector<double> sc(rows[t].size());
                            double mx = sinks[h];
                            for (std::size_t i = 0; i < rows[t].size(); ++i) {
                                double dot = 0.0;
                                const int sr = rows[t][i];
                                for (int d = 0; d < qk; ++d)
                                    dot += double(qrow[d]) *
                                           double(bf16_to_f32_bits(stage[sr * qk + d]));
                                sc[i] = dot * scale;
                                mx = std::max(mx, sc[i]);
                            }
                            double den = std::exp(double(sinks[h]) - mx);
                            for (double& x : sc) {
                                x = std::exp(x - mx);
                                den += x;
                            }
                            for (int d = 0; d < vd; ++d) {
                                double acc = 0.0;
                                for (std::size_t i = 0; i < rows[t].size(); ++i) {
                                    const int sr = rows[t][i];
                                    acc += sc[i] *
                                           double(bf16_to_f32_bits(stage[sr * qk + d]));
                                }
                                ref[((t * heads + h) * vd) + d] = acc / den;
                            }
                        }
                    ok &= close_f32(got, ref, 2e-5, "hy4_mla_staged_host", nullptr);
                }
                {
                    // Batched Q8_0 MLA value projection: [heads][v_dim][kv_rank] weight rows.
                    const int T = 3, heads = 2, vdim = 3, kv = 64;
                    const int rows = heads * vdim;
                    std::vector<std::uint8_t> w(
                        static_cast<std::size_t>(rows * (kv / 32) * 34));
                    for (int row = 0; row < rows; ++row)
                        for (int b = 0; b < kv / 32; ++b) {
                            std::uint8_t* blk = w.data() + (row * 2 + b) * 34;
                            blk[0] = 0x00;
                            blk[1] = 0x3C; // half 1.0
                            for (int j = 0; j < 32; ++j) {
                                const int v = ((row * 31 + b * 17 + j * 13) % 251) - 125;
                                blk[2 + j] = static_cast<std::uint8_t>(
                                    static_cast<std::int8_t>(v));
                            }
                        }
                    std::vector<float> latent(T * heads * kv), out(T * rows);
                    for (float& v : latent) v = dist(rng);
                    DeviceBuffer wd = DeviceBuffer::allocate(w.size(), "wv");
                    DeviceBuffer ld = DeviceBuffer::allocate(latent.size() * 4, "lat");
                    DeviceBuffer od = DeviceBuffer::allocate(out.size() * 4, "out");
                    copy_h2d(wd, w, s);
                    copy_h2d(ld, latent, s);
                    ops::hy4::mla_v_batched_f32(8, wd.data(), T, heads, vdim, kv,
                                                ld.as<float>(), rows, od.as<float>(), s.handle());
                    auto got = copy_d2h<float>(od, out.size(), s);
                    std::vector<double> ref(out.size(), 0.0);
                    for (int t = 0; t < T; ++t)
                        for (int h = 0; h < heads; ++h)
                            for (int vo = 0; vo < vdim; ++vo) {
                                const int row = h * vdim + vo;
                                double acc = 0.0;
                                for (int b = 0; b < kv / 32; ++b) {
                                    const std::uint8_t* blk = w.data() + (row * 2 + b) * 34;
                                    for (int j = 0; j < 32; ++j) {
                                        const auto q = static_cast<std::int8_t>(blk[2 + j]);
                                        acc += double(q) *
                                               latent[(t * heads + h) * kv + b * 32 + j];
                                    }
                                }
                                ref[t * rows + row] = acc;
                            }
                    ok &= close_f32(got, ref, 2e-5, "hy4_mla_v_batched_q8", nullptr);
                }
            }

            // Indexer: tail latest-token write, pooling/RMS/RoPE, scores and top-k select.
            {
                std::mt19937 rng(613);
                std::normal_distribution<float> dist(0.0f, 0.7f);
                {
                    const int tokens = 8, kpool = 4, idim = 4;
                    std::vector<float> iv(tokens * idim), ig(tokens * idim);
                    for (int t = 0; t < tokens; ++t)
                        for (int d = 0; d < idim; ++d) {
                            iv[t * idim + d] = 100.0f * t + d;
                            ig[t * idim + d] = -100.0f * t - d;
                        }
                    std::vector<float> tv(kpool * idim, -7.0f), tg(kpool * idim, -7.0f);
                    DeviceBuffer ivd = DeviceBuffer::allocate(iv.size() * 4, "iv");
                    DeviceBuffer igd = DeviceBuffer::allocate(ig.size() * 4, "ig");
                    DeviceBuffer tvd = DeviceBuffer::allocate(tv.size() * 4, "tv");
                    DeviceBuffer tgd = DeviceBuffer::allocate(tg.size() * 4, "tg");
                    copy_h2d(ivd, iv, s);
                    copy_h2d(igd, ig, s);
                    copy_h2d(tvd, tv, s);
                    copy_h2d(tgd, tg, s);
                    ops::hy4::indexer_tail_write_f32(ivd.as<float>(), igd.as<float>(),
                                                     tvd.as<float>(), tgd.as<float>(), 0,
                                                     tokens, kpool, idim, s.handle());
                    auto gotv = copy_d2h<float>(tvd, tv.size(), s);
                    auto gotg = copy_d2h<float>(tgd, tg.size(), s);
                    std::vector<double> refv(tv.size()), refg(tg.size());
                    for (int slot = 0; slot < kpool; ++slot)
                        for (int d = 0; d < idim; ++d) {
                            int latest = -1;
                            for (int t = 0; t < tokens; ++t)
                                if (t % kpool == slot) latest = t;
                            refv[slot * idim + d] = iv[latest * idim + d];
                            refg[slot * idim + d] = ig[latest * idim + d];
                        }
                    ok &= close_f32(gotv, refv, 0.0, "hy4_indexer_tail_latest_iv", nullptr);
                    ok &= close_f32(gotg, refg, 0.0, "hy4_indexer_tail_latest_ig", nullptr);
                }
                {
                    const int pos0 = 4, tokens = 5, kpool = 4, idim = 32, rope = 16;
                    std::vector<float> iv(tokens * idim), ig(tokens * idim);
                    std::vector<float> tv(kpool * idim), tg(kpool * idim);
                    for (float& v : iv) v = dist(rng);
                    for (float& v : ig) v = dist(rng);
                    for (float& v : tv) v = dist(rng);
                    for (float& v : tg) v = dist(rng);
                    std::vector<float> ape(kpool * idim), cn(idim), freq(rope / 2);
                    for (float& v : ape) v = dist(rng) * 0.3f;
                    for (float& v : cn) v = 1.0f + 0.1f * dist(rng);
                    const double base = 10000.0;
                    for (int i = 0; i < rope / 2; ++i)
                        freq[i] = static_cast<float>(1.0 / std::pow(base, 2.0 * i / rope));
                    DeviceBuffer ivd = DeviceBuffer::allocate(iv.size() * 4, "iv");
                    DeviceBuffer igd = DeviceBuffer::allocate(ig.size() * 4, "ig");
                    DeviceBuffer tvd = DeviceBuffer::allocate(tv.size() * 4, "tv");
                    DeviceBuffer tgd = DeviceBuffer::allocate(tg.size() * 4, "tg");
                    DeviceBuffer aped = DeviceBuffer::allocate(ape.size() * 4, "ape");
                    DeviceBuffer cnd = DeviceBuffer::allocate(cn.size() * 4, "cn");
                    DeviceBuffer fd = DeviceBuffer::allocate(freq.size() * 4, "freq");
                    DeviceBuffer poold = DeviceBuffer::allocate(3 * idim * 4, "pool");
                    copy_h2d(ivd, iv, s);
                    copy_h2d(igd, ig, s);
                    copy_h2d(tvd, tv, s);
                    copy_h2d(tgd, tg, s);
                    copy_h2d(aped, ape, s);
                    copy_h2d(cnd, cn, s);
                    copy_h2d(fd, freq, s);
                    poold.zero(s);
                    const float eps = 1e-5f;
                    const int b_first = 1, nb = 1;
                    ops::hy4::indexer_pool_f32(ivd.as<float>(), igd.as<float>(),
                                               tvd.as<float>(), tgd.as<float>(),
                                               aped.as<float>(), cnd.as<float>(),
                                               fd.as<float>(), poold.as<float>(), pos0, tokens,
                                               kpool, idim, rope, b_first, nb, eps,
                                               s.handle());
                    auto gotp = copy_d2h<float>(poold, 3 * idim, s);
                    std::vector<double> refp(idim, 0.0);
                    std::vector<double> raw(idim, 0.0);
                    const int base_pos = 4;
                    for (int d = 0; d < idim; ++d) {
                        double mx = -1e300;
                        for (int j = 0; j < kpool; ++j) {
                            const int p = base_pos + j;
                            const double g = (p >= pos0 ? ig[((p - pos0) * idim) + d]
                                                        : tg[(p % kpool) * idim + d]) +
                                             ape[j * idim + d];
                            mx = std::max(mx, g);
                        }
                        double sum = 0.0, acc = 0.0;
                        for (int j = 0; j < kpool; ++j) {
                            const int p = base_pos + j;
                            const double g = (p >= pos0 ? ig[((p - pos0) * idim) + d]
                                                        : tg[(p % kpool) * idim + d]) +
                                             ape[j * idim + d];
                            const double e = std::exp(g - mx);
                            const double v = p >= pos0 ? iv[((p - pos0) * idim) + d]
                                                       : tv[(p % kpool) * idim + d];
                            sum += e;
                            acc += e * v;
                        }
                        raw[d] = acc / sum;
                    }
                    double ss = 0.0;
                    for (double v : raw) ss += v * v;
                    const double inv = 1.0 / std::sqrt(ss / idim + eps);
                    std::vector<double> norm(idim);
                    for (int d = 0; d < idim; ++d) norm[d] = raw[d] * inv * cn[d];
                    for (int d = 0; d < idim; ++d) refp[d] = norm[d];
                    const int rs = idim - rope;
                    for (int d = rs; d < idim; d += 2) {
                        const int p = (d - rs) / 2;
                        const double ang = base_pos * double(freq[p]);
                        const double c = std::cos(ang), sn = std::sin(ang);
                        const double a = norm[d], b = norm[d + 1];
                        refp[d] = a * c - b * sn;
                        refp[d + 1] = a * sn + b * c;
                    }
                    std::vector<float> refp1(idim), gotp1(idim);
                    for (int d = 0; d < idim; ++d) {
                        refp1[d] = static_cast<float>(refp[d]);
                        gotp1[d] = gotp[idim + d];
                    }
                    ok &= close_f32(gotp1, refp, 3e-5, "hy4_indexer_pool_rope", nullptr);
                }
                {
                    const int tokens = 3, pos0 = 8, kpool = 4, ih = 2, idim = 8,
                              max_blocks = 4;
                    std::vector<float> iq(tokens * ih * idim), iw(tokens * ih);
                    std::vector<float> pooled(2 * idim);
                    for (float& v : iq) v = dist(rng);
                    for (float& v : iw) v = dist(rng);
                    for (float& v : pooled) v = dist(rng);
                    DeviceBuffer iqd = DeviceBuffer::allocate(iq.size() * 4, "iq");
                    DeviceBuffer iwd = DeviceBuffer::allocate(iw.size() * 4, "iw");
                    DeviceBuffer poold = DeviceBuffer::allocate(pooled.size() * 4, "pool");
                    DeviceBuffer scd = DeviceBuffer::allocate(tokens * max_blocks * 4, "sc");
                    copy_h2d(iqd, iq, s);
                    copy_h2d(iwd, iw, s);
                    copy_h2d(poold, pooled, s);
                    ops::hy4::indexer_scores_f32(iqd.as<float>(), iwd.as<float>(),
                                                 poold.as<float>(), scd.as<float>(), tokens,
                                                 pos0, kpool, ih, idim, max_blocks, s.handle());
                    auto got = copy_d2h<float>(scd, tokens * max_blocks, s);
                    std::vector<double> ref(tokens * max_blocks, 0.0);
                    for (int t = 0; t < tokens; ++t) {
                        const int grp = (pos0 + t) / kpool;
                        for (int g = 0; g < grp; ++g) {
                            double sc = 0.0;
                            for (int h = 0; h < ih; ++h) {
                                double dot = 0.0;
                                for (int d = 0; d < idim; ++d)
                                    dot += double(iq[(t * ih + h) * idim + d]) *
                                           pooled[g * idim + d];
                                if (dot > 0.0) sc += dot * iw[t * ih + h];
                            }
                            ref[t * max_blocks + g] = sc;
                        }
                    }
                    std::vector<float> got_g2;
                    std::vector<double> ref_g2;
                    for (int t = 0; t < tokens; ++t) {
                        const int grp = (pos0 + t) / kpool;
                        for (int g = 0; g < grp; ++g) {
                            got_g2.push_back(got[t * max_blocks + g]);
                            ref_g2.push_back(ref[t * max_blocks + g]);
                        }
                    }
                    ok &= close_f32(got_g2, ref_g2, 2e-5, "hy4_indexer_scores", nullptr);
                }
                {
                    const int tokens = 4, pos0 = 8, kpool = 4, max_blocks = 4, n_picks = 1;
                    std::vector<float> scores(tokens * max_blocks, -99.0f);
                    scores[0 * max_blocks + 0] = 1.0f;
                    scores[0 * max_blocks + 1] = 2.0f;
                    scores[1 * max_blocks + 0] = 3.0f;
                    scores[1 * max_blocks + 1] = 3.0f; // tie -> lower block
                    scores[2 * max_blocks + 0] = -1.0f;
                    scores[2 * max_blocks + 1] = -5.0f;
                    scores[3 * max_blocks + 0] = 0.5f;
                    scores[3 * max_blocks + 1] = 0.6f;
                    DeviceBuffer sd = DeviceBuffer::allocate(scores.size() * 4, "sc");
                    DeviceBuffer pd = DeviceBuffer::allocate(tokens * n_picks * 4, "picks");
                    copy_h2d(sd, scores, s);
                    ops::hy4::indexer_select_f32(sd.as<float>(), pd.as<std::int32_t>(), tokens,
                                                 pos0, kpool, max_blocks, n_picks, s.handle());
                    auto got = copy_d2h<std::int32_t>(pd, tokens * n_picks, s);
                    std::vector<std::int32_t> exp = {1, 0, 0, 1};
                    bool same = true;
                    for (int i = 0; i < tokens; ++i)
                        same &= got[i] == exp[i];
                    std::printf("hy4_indexer_select: picks=[%d %d %d %d] bad=%d PASS=%d\n",
                                got[0], got[1], got[2], got[3], same ? 0 : 1, same ? 1 : 0);
                    ok &= same;
                }
            }
        }

        std::printf("test.families.result=%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
