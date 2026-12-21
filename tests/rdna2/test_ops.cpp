#include "rdna2/artifact/gguf.h"
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/models/qwen35/gguf_model.h"
#include "rdna2/ops/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer::rdna2;
using namespace ninfer::rdna2::models::qwen35;

static std::uint16_t f2bf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
        return static_cast<std::uint16_t>(u >> 16);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}
static float bf2f(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static float f16_to_f32(std::uint16_t h) {
    const int s = (h >> 15) & 1;
    const int e = (h >> 10) & 31;
    const int m = h & 1023;
    double v;
    if (e == 0) v = std::ldexp(double(m), -24);
    else if (e == 31) v = m ? std::numeric_limits<double>::quiet_NaN()
                            : std::numeric_limits<double>::infinity();
    else v = std::ldexp(double(1024 + m), e - 25);
    return static_cast<float>(s ? -v : v);
}

static void fwht512_norm(std::vector<double>& v, bool invert_signs = false) {
    // v is a 512-block; transform in place using Sylvester stages over global index bits.
    for (int stride = 1; stride < 512; stride <<= 1) {
        for (int base = 0; base < 512; base += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const double a = v[base + j];
                const double b = v[base + j + stride];
                v[base + j] = a + b;
                v[base + j + stride] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(512.0);
    for (double& x : v) x *= s;
    (void)invert_signs;
}

static int ptq_digit(std::uint8_t q, int t) {
    static const int p3[5] = {1, 3, 9, 27, 81};
    const int rem = (int(q) * p3[t]) & 0xff;
    return (rem * 3) >> 8;
}
static double ptq_value(const std::uint8_t* block, int j) {
    const std::uint16_t db = std::uint16_t(block[26]) | (std::uint16_t(block[27]) << 8);
    const double d = f16_to_f32(db);
    int q = 0, t = 0;
    if (j < 80) { t = j / 16; q = block[j % 16]; }
    else if (j < 120) { int jj = j - 80; t = jj / 8; q = block[16 + (jj % 8)]; }
    else { int jj = j - 120; t = jj / 2; q = block[24 + (jj % 2)]; }
    return (double(ptq_digit(std::uint8_t(q), t)) - 1.0) * d;
}

struct CheckStats {
    int count = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
};
static bool close_bf16(const std::vector<std::uint16_t>& got,
                       const std::vector<double>& ref, const char* label, double* max_abs_out = nullptr) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "%s size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return false;
    }
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = bf2f(got[i]);
        const double d = std::fabs(g - ref[i]);
        const double r = d / std::max(1.0e-12, std::fabs(ref[i]));
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, r);
        // BF16 has ~3 significant decimal digits; allow one BF16 step of rounding plus FP32 order.
        if (d > 0.016 * std::max(1.0, std::fabs(ref[i])) && r > 0.016) {
            if (bad < 5) std::fprintf(stderr, "%s[%zu] got=%.7g ref=%.7g d=%.3g r=%.3g\n", label, i, g, ref[i], d, r);
            ++bad;
        }
    }
    std::printf("%s: n=%zu max_abs=%.4g max_rel=%.4g bad=%d\n", label, got.size(), max_abs, max_rel, bad);
    if (max_abs_out) *max_abs_out = max_abs;
    return bad == 0;
}
static bool close_f32(const std::vector<float>& got, const std::vector<double>& ref,
                      const char* label, double tol_rel, double tol_abs) {
    if (got.size() != ref.size()) return false;
    double max_abs = 0, max_rel = 0;
    int bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(double(got[i]) - ref[i]);
        const double r = d / std::max(1.0e-12, std::fabs(ref[i]));
        max_abs = std::max(max_abs, d); max_rel = std::max(max_rel, r);
        if (!(d <= tol_abs + tol_rel * std::fabs(ref[i]))) {
            if (bad < 5) std::fprintf(stderr, "%s[%zu] got=%.9g ref=%.9g d=%.3g r=%.3g\n", label, i, got[i], ref[i], d, r);
            ++bad;
        }
    }
    std::printf("%s: n=%zu max_abs=%.4g max_rel=%.4g bad=%d\n", label, got.size(), max_abs, max_rel, bad);
    return bad == 0;
}

static std::vector<std::uint16_t> random_bf16(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<std::uint16_t> out(n);
    for (auto& x : out) x = f2bf(dist(rng));
    return out;
}

template <class T> static std::vector<T> copy_d2h(DeviceBuffer& buf, std::size_t n, Stream& s) {
    std::vector<T> out(n);
    NINFER_HIP_CHECK(hipMemcpyAsync(out.data(), buf.data(), n * sizeof(T), hipMemcpyDeviceToHost, s.handle()));
    s.synchronize();
    return out;
}
template <class T> static void copy_h2d(DeviceBuffer& buf, const std::vector<T>& src, Stream& s) {
    NINFER_HIP_CHECK(hipMemcpyAsync(buf.data(), src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice, s.handle()));
    s.synchronize();
}

int main(int argc, char** argv) {
    try {
        const char* model_path = argc > 1 ? argv[1] : std::getenv("NINFER_RDNA2_MODEL");
        if (!model_path) return 2;
        Device device;
        auto stream = device.create_stream();
        artifact::GgufFile gguf = artifact::parse_gguf_file(model_path);
        GgufQwen35Model model(gguf, device, *stream);
        bool ok = true;

        // ---- PTQ decode / GPU embedding inverse vs FP64 oracle ----
        {
            const TensorView& tab = model.token_embedding();
            const auto* host_tab = static_cast<const std::uint8_t*>(tab.host);
            const std::vector<int> ids = {9419, 0, 11, 248044};
            DeviceBuffer ids_d = DeviceBuffer::allocate(ids.size() * 4, "ids");
            copy_h2d(ids_d, ids, *stream);
            DeviceBuffer out_d = DeviceBuffer::allocate(ids.size() * 2048 * 2, "emb");
            ops::embedding_gather_ptq(tab.dev, ids_d.as<std::int32_t>(), int(ids.size()),
                                      static_cast<const float*>(model.signs_device().data()),
                                      out_d.as<std::uint16_t>(), stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got = copy_d2h<std::uint16_t>(out_d, ids.size() * 2048, *stream);
            std::vector<double> ref(ids.size() * 2048);
            for (std::size_t t = 0; t < ids.size(); ++t) {
                const auto* row = host_tab + std::uint64_t(ids[t]) * (16 * 28);
                for (int b512 = 0; b512 < 4; ++b512) {
                    std::vector<double> z(512);
                    for (int sub = 0; sub < 4; ++sub) {
                        const auto* blk = row + (b512 * 4 + sub) * 28;
                        for (int j = 0; j < 128; ++j) z[sub * 128 + j] = ptq_value(blk, j);
                    }
                    fwht512_norm(z);
                    for (int j = 0; j < 512; ++j) {
                        const int feature = b512 * 512 + j;
                        ref[t * 2048 + feature] = z[j] * model.signs_host()[feature]; // H then D
                    }
                }
            }
            ok &= close_bf16(got, ref, "embedding_inverse_oracle");
        }

        // ---- rotate forward vs FP64 oracle ----
        {
            const int T = 3, K = 2048;
            auto x = random_bf16(std::size_t(T) * K, 123, 1.2f);
            DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 2, "x");
            DeviceBuffer outd = DeviceBuffer::allocate(std::size_t(T) * K * 4, "rot");
            copy_h2d(xd, x, *stream);
            ops::rotate_bf16_to_fp32(xd.as<std::uint16_t>(),
                                     static_cast<const float*>(model.signs_device().data()), T, K,
                                     outd.as<float>(), stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got = copy_d2h<float>(outd, std::size_t(T) * K, *stream);
            std::vector<double> ref(std::size_t(T) * K);
            for (int t = 0; t < T; ++t) {
                for (int b512 = 0; b512 < 4; ++b512) {
                    std::vector<double> z(512);
                    for (int j = 0; j < 512; ++j) {
                        const int feature = b512 * 512 + j;
                        z[j] = double(bf2f(x[t * K + feature])) * model.signs_host()[feature];
                    }
                    fwht512_norm(z);
                    for (int j = 0; j < 512; ++j) ref[t * K + b512 * 512 + j] = z[j];
                }
            }
            ok &= close_f32(got, ref, "rotate_forward_oracle", 2e-5, 2e-5);
        }

        // ---- linear PTQ A16-exact (8 and 16 lanes/row) vs FP64 oracle on real weight rows ----
        for (const int lanes : {8, 16}) {
            const TensorView& w = model.layer(0).ffn_gate; // [6144, 2048]
            const int N = 17, K = 2048, T = 2;
            const auto* host_w = static_cast<const std::uint8_t*>(w.host);
            std::mt19937 rng(77 + lanes);
            std::normal_distribution<float> dist(0.0f, 0.7f);
            std::vector<float> x(std::size_t(T) * K);
            for (auto& v : x) v = dist(rng);
            DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "xlin");
            DeviceBuffer wd = DeviceBuffer::allocate(std::size_t(N) * (K / 128) * 28, "wlin");
            DeviceBuffer outd = DeviceBuffer::allocate(std::size_t(T) * N * 4, "outlin");
            copy_h2d(xd, x, *stream);
            copy_h2d(wd, std::vector<std::uint8_t>(host_w, host_w + std::size_t(N) * (K / 128) * 28), *stream);
            ops::linear_ptq_f32(wd.data(), N, K, xd.as<float>(), T, outd.as<float>(), lanes,
                                stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got = copy_d2h<float>(outd, std::size_t(T) * N, *stream);
            std::vector<double> ref(std::size_t(T) * N, 0.0);
            for (int n = 0; n < N; ++n) {
                const auto* row = static_cast<const std::uint8_t*>(wd.data()) + 0; // placeholder below
                (void)row;
                const auto* hrow = w.host;
                const auto* base = static_cast<const std::uint8_t*>(hrow) + std::size_t(n) * (K / 128) * 28;
                for (int t = 0; t < T; ++t) {
                    double acc = 0.0;
                    for (int b = 0; b < K / 128; ++b) {
                        const auto* blk = base + b * 28;
                        double sum = 0.0;
                        for (int j = 0; j < 128; ++j) sum += ptq_value(blk, j) * x[t * K + b * 128 + j];
                        acc += sum;
                    }
                    ref[t * N + n] = acc;
                }
            }
            ok &= close_f32(got, ref, lanes == 8 ? "linear_ptq_lanes8_oracle" : "linear_ptq_lanes16_oracle", 3e-5, 1e-3);
        }

        // ---- RMSNorm F32 gain oracle ----
        {
            const int T = 3, W = 2048;
            auto x = random_bf16(std::size_t(T) * W, 201, 1.5f);
            std::vector<float> gain(W);
            std::mt19937 rng(202);
            std::uniform_real_distribution<float> gdist(0.3f, 1.7f);
            for (auto& g : gain) g = gdist(rng);
            DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 2, "x");
            DeviceBuffer gd = DeviceBuffer::allocate(gain.size() * 4, "g");
            DeviceBuffer od = DeviceBuffer::allocate(x.size() * 2, "o");
            copy_h2d(xd, x, *stream); copy_h2d(gd, gain, *stream);
            ops::rmsnorm_bf16_f32_gain(xd.as<std::uint16_t>(), gd.as<float>(), 1e-6f, T, W,
                                       od.as<std::uint16_t>(), stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got = copy_d2h<std::uint16_t>(od, x.size(), *stream);
            std::vector<double> ref(x.size());
            for (int t = 0; t < T; ++t) {
                double s = 0.0;
                for (int k = 0; k < W; ++k) { double v = bf2f(x[t * W + k]); s += v * v; }
                const double inv = 1.0 / std::sqrt(s / W + 1e-6);
                for (int k = 0; k < W; ++k) ref[t * W + k] = bf2f(x[t * W + k]) * inv * gain[k];
            }
            ok &= close_bf16(got, ref, "rmsnorm_oracle");
        }

        // ---- GDN normalize qk / gated norm / conv / recurrent single token oracles ----
        {
            const int T = 2;
            auto q = random_bf16(std::size_t(T) * 2048, 301, 0.8f);
            auto k = random_bf16(std::size_t(T) * 2048, 302, 0.8f);
            DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 2, "q"), kd = DeviceBuffer::allocate(k.size() * 2, "k");
            DeviceBuffer qnd = DeviceBuffer::allocate(std::size_t(T) * 2048 * 4, "qn"), knd = DeviceBuffer::allocate(std::size_t(T) * 2048 * 4, "kn");
            copy_h2d(qd, q, *stream); copy_h2d(kd, k, *stream);
            ops::gdn_normalize_qk(qd.as<std::uint16_t>(), kd.as<std::uint16_t>(), T,
                                  qnd.as<float>(), knd.as<float>(), stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got_qn = copy_d2h<float>(qnd, std::size_t(T) * 2048, *stream);
            std::vector<double> ref_qn(std::size_t(T) * 2048), ref_kn(std::size_t(T) * 2048);
            for (int t = 0; t < T; ++t) for (int h = 0; h < 16; ++h) {
                double sq = 0, sk = 0;
                for (int d = 0; d < 128; ++d) {
                    double vq = bf2f(q[t * 2048 + h * 128 + d]), vk = bf2f(k[t * 2048 + h * 128 + d]);
                    sq += vq * vq; sk += vk * vk;
                }
                double iq = 1.0 / std::sqrt(sq + 1e-6), ik = 1.0 / std::sqrt(sk + 1e-6);
                for (int d = 0; d < 128; ++d) {
                    ref_qn[t * 2048 + h * 128 + d] = bf2f(q[t * 2048 + h * 128 + d]) * iq;
                    ref_kn[t * 2048 + h * 128 + d] = bf2f(k[t * 2048 + h * 128 + d]) * ik;
                }
            }
            ok &= close_f32(got_qn, ref_qn, "gdn_normalize_qk_oracle", 1e-5, 1e-5);
        }
        {
            const int T = 3;
            auto o = random_bf16(std::size_t(T) * 2048, 401, 1.0f);
            auto z = random_bf16(std::size_t(T) * 2048, 402, 1.0f);
            std::vector<float> norm(128);
            std::mt19937 rng(403); std::uniform_real_distribution<float> ndist(0.2f, 1.5f);
            for (auto& v : norm) v = ndist(rng);
            DeviceBuffer od = DeviceBuffer::allocate(o.size() * 2, "o"), zd = DeviceBuffer::allocate(z.size() * 2, "z");
            DeviceBuffer nd = DeviceBuffer::allocate(128 * 4, "n"), outd = DeviceBuffer::allocate(o.size() * 2, "out");
            copy_h2d(od, o, *stream); copy_h2d(zd, z, *stream); copy_h2d(nd, norm, *stream);
            ops::gdn_gated_norm_silu(od.as<std::uint16_t>(), zd.as<std::uint16_t>(), nd.as<float>(),
                                     1e-6f, T, outd.as<std::uint16_t>(), stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got = copy_d2h<std::uint16_t>(outd, o.size(), *stream);
            std::vector<double> ref(o.size());
            for (int t = 0; t < T; ++t) for (int h = 0; h < 16; ++h) {
                double s = 0;
                for (int d = 0; d < 128; ++d) { double v = bf2f(o[t * 2048 + h * 128 + d]); s += v * v; }
                double inv = 1.0 / std::sqrt(s / 128.0 + 1e-6);
                for (int d = 0; d < 128; ++d) {
                    double v = bf2f(o[t * 2048 + h * 128 + d]) * inv * norm[d];
                    double zz = bf2f(z[t * 2048 + h * 128 + d]);
                    double silu = zz / (1.0 + std::exp(-zz));
                    ref[t * 2048 + h * 128 + d] = v * silu;
                }
            }
            ok &= close_bf16(got, ref, "gdn_gated_norm_silu_oracle");
        }
        {
            const int T = 3;
            std::mt19937 rng(501);
            std::normal_distribution<float> pd(0.0f, 1.0f);
            std::vector<float> qkv(std::size_t(T) * 6144), cw(6144 * 4);
            for (auto& v : qkv) v = pd(rng);
            for (auto& v : cw) v = pd(rng) * 0.5f;
            auto st_init = random_bf16(6144 * 3, 502, 0.5f);
            DeviceBuffer qkvd = DeviceBuffer::allocate(qkv.size() * 4, "qkv"), cwd = DeviceBuffer::allocate(cw.size() * 4, "cw");
            DeviceBuffer std = DeviceBuffer::allocate(st_init.size() * 2, "st");
            DeviceBuffer qd = DeviceBuffer::allocate(std::size_t(T) * 2048 * 2, "q");
            DeviceBuffer kd = DeviceBuffer::allocate(std::size_t(T) * 2048 * 2, "k");
            DeviceBuffer vd = DeviceBuffer::allocate(std::size_t(T) * 2048 * 2, "v");
            copy_h2d(qkvd, qkv, *stream); copy_h2d(cwd, cw, *stream); copy_h2d(std, st_init, *stream);
            ops::gdn_conv_silu_split(qkvd.as<float>(), cwd.as<float>(), std.as<std::uint16_t>(), T,
                                     qd.as<std::uint16_t>(), kd.as<std::uint16_t>(), vd.as<std::uint16_t>(),
                                     stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got_q = copy_d2h<std::uint16_t>(qd, std::size_t(T) * 2048, *stream);
            auto got_state = copy_d2h<std::uint16_t>(std, 6144 * 3, *stream);
            std::vector<double> ref_q(std::size_t(T) * 2048), ref_state(6144 * 3);
            for (int c = 0; c < 6144; ++c) {
                double h0 = bf2f(st_init[c * 3 + 0]), h1 = bf2f(st_init[c * 3 + 1]), h2 = bf2f(st_init[c * 3 + 2]);
                for (int t = 0; t < T; ++t) {
                    const double p = qkv[t * 6144 + c];
                    double s = cw[c * 4 + 0] * h0 + cw[c * 4 + 1] * h1 + cw[c * 4 + 2] * h2 + cw[c * 4 + 3] * p;
                    const double y = s / (1.0 + std::exp(-s));
                    if (c < 2048) ref_q[t * 2048 + c] = y;
                    h0 = h1; h1 = h2; h2 = double(bf2f(f2bf(float(p))));
                }
                ref_state[c * 3 + 0] = h0; ref_state[c * 3 + 1] = h1; ref_state[c * 3 + 2] = h2;
            }
            ok &= close_bf16(got_q, ref_q, "gdn_conv_q_oracle");
            std::vector<double> got_state_d(got_state.size());
            for (std::size_t i = 0; i < got_state.size(); ++i) got_state_d[i] = bf2f(got_state[i]);
            ok &= close_bf16(got_state, ref_state, "gdn_conv_state_oracle");
            (void)got_state_d;
        }
        {
            // Recurrent one-token step: small state (16*128*128 ~ 8MB fp32).
            const int T = 1;
            std::mt19937 rng(601); std::normal_distribution<float> nd(0.0f, 0.3f), vd(0.0f, 0.5f);
            std::vector<float> qn(2048), kn(2048), g(16), beta(16), state(16 * 128 * 128);
            for (auto& v : qn) v = nd(rng) * 0.2f;
            for (auto& v : kn) v = nd(rng) * 0.2f;
            for (auto& v : g) v = -std::abs(nd(rng)) * 0.5f;
            for (auto& v : beta) v = 0.1f + std::abs(nd(rng)) * 0.4f;
            for (auto& v : state) v = nd(rng) * 0.1f;
            auto vbf = random_bf16(2048, 602, 0.4f);
            DeviceBuffer qnd = DeviceBuffer::allocate(qn.size() * 4, "qn"), knd = DeviceBuffer::allocate(kn.size() * 4, "kn");
            DeviceBuffer gd = DeviceBuffer::allocate(g.size() * 4, "g"), bd = DeviceBuffer::allocate(beta.size() * 4, "b");
            DeviceBuffer sd = DeviceBuffer::allocate(state.size() * 4, "state"), pd = DeviceBuffer::allocate(16 * 128 * 4, "pred");
            DeviceBuffer vd_bf = DeviceBuffer::allocate(vbf.size() * 2, "v"), od = DeviceBuffer::allocate(2048 * 2, "o");
            copy_h2d(qnd, qn, *stream); copy_h2d(knd, kn, *stream); copy_h2d(gd, g, *stream); copy_h2d(bd, beta, *stream);
            copy_h2d(sd, state, *stream); copy_h2d(vd_bf, vbf, *stream);
            ops::gdn_recurrent_token(qnd.as<float>(), knd.as<float>(), vd_bf.as<std::uint16_t>(),
                                     gd.as<float>(), bd.as<float>(), sd.as<float>(), pd.as<float>(), 0, od.as<std::uint16_t>(),
                                     stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got = copy_d2h<std::uint16_t>(od, 2048, *stream);
            auto got_state = copy_d2h<float>(sd, state.size(), *stream);
            std::vector<double> ref_o(2048), ref_state(state.size());
            for (int h = 0; h < 16; ++h) {
                const double alpha = std::exp(double(g[h]));
                const double b = beta[h];
                const float* qh = qn.data() + h * 128;
                const float* kh = kn.data() + h * 128;
                for (int dv = 0; dv < 128; ++dv) {
                    float* srow = state.data() + (h * 128 + dv) * 128;
                    double pred = 0.0;
                    for (int c = 0; c < 128; ++c) pred += double(srow[c]) * kh[c];
                    const double v = bf2f(vbf[h * 128 + dv]);
                    const double delta = b * (v - alpha * pred);
                    double out = 0.0;
                    for (int c = 0; c < 128; ++c) {
                        const double s = alpha * double(srow[c]) + delta * kh[c];
                        ref_state[(h * 128 + dv) * 128 + c] = s;
                        out += s * qh[c];
                    }
                    ref_o[h * 128 + dv] = out / std::sqrt(128.0);
                }
            }
            ok &= close_bf16(got, ref_o, "gdn_recurrent_out_oracle");
            ok &= close_f32(got_state, ref_state, "gdn_recurrent_state_oracle", 2e-5, 2e-5);
        }

        // ---- attention norm + rope oracle ----
        {
            const int T = 2, W = 2048, H = 8, KV = 2;
            auto qg = random_bf16(std::size_t(T) * 4096, 701, 1.0f);
            auto kraw = random_bf16(std::size_t(T) * 512, 702, 1.0f);
            std::vector<float> qn(256), kn(256);
            std::mt19937 rng(703); std::uniform_real_distribution<float> nd(0.5f, 1.5f);
            for (auto& v : qn) v = nd(rng); for (auto& v : kn) v = nd(rng);
            DeviceBuffer qgd = DeviceBuffer::allocate(qg.size() * 2, "qg"), kd = DeviceBuffer::allocate(kraw.size() * 2, "k");
            DeviceBuffer qnd = DeviceBuffer::allocate(256 * 4, "qn"), knd = DeviceBuffer::allocate(256 * 4, "kn");
            DeviceBuffer qod = DeviceBuffer::allocate(std::size_t(T) * 2048 * 2, "qo"), kod = DeviceBuffer::allocate(std::size_t(T) * 512 * 2, "ko");
            copy_h2d(qgd, qg, *stream); copy_h2d(kd, kraw, *stream); copy_h2d(qnd, qn, *stream); copy_h2d(knd, kn, *stream);
            ops::attention_norm_rope(qgd.as<std::uint16_t>(), kd.as<std::uint16_t>(), qnd.as<float>(), knd.as<float>(),
                                     1e-6f, T, 7, qod.as<std::uint16_t>(), kod.as<std::uint16_t>(), stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got_q = copy_d2h<std::uint16_t>(qod, std::size_t(T) * 2048, *stream);
            auto got_k = copy_d2h<std::uint16_t>(kod, std::size_t(T) * 512, *stream);
            std::vector<double> ref_q(std::size_t(T) * 2048), ref_k(std::size_t(T) * 512);
            auto norm_rope = [&](const std::vector<std::uint16_t>& src, int token, int offset, int stride, const float* gain,
                                 std::vector<double>& dst, int out_base, int out_stride) {
                double x[256];
                double s = 0;
                for (int d = 0; d < 256; ++d) { x[d] = bf2f(src[token * stride + offset + d]); s += x[d] * x[d]; }
                const double inv = 1.0 / std::sqrt(s / 256.0 + 1e-6);
                double nb[256];
                for (int d = 0; d < 256; ++d) { nb[d] = double(bf2f(f2bf(float(x[d] * inv * gain[d])))); }
                const double pos = double(7 + token);
                for (int l = 0; l < 32; ++l) {
                    const double freq = std::pow(1.0e7, -2.0 * l / 64.0);
                    const double ang = pos * freq;
                    const double c = std::cos(ang), sn = std::sin(ang);
                    const double n0 = nb[l], n1 = nb[l + 32];
                    nb[l] = n0 * c - n1 * sn;
                    nb[l + 32] = n1 * c + n0 * sn;
                }
                for (int d = 0; d < 256; ++d) dst[out_base + d] = nb[d];
                (void)out_stride;
            };
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h)
                    norm_rope(qg, t, h * 512, 4096, qn.data(), ref_q, t * 2048 + h * 256, 0);
                for (int h = 0; h < KV; ++h)
                    norm_rope(kraw, t, h * 256, 512, kn.data(), ref_k, t * 512 + h * 256, 0);
            }
            ok &= close_bf16(got_q, ref_q, "attention_norm_rope_q_oracle");
            ok &= close_bf16(got_k, ref_k, "attention_norm_rope_k_oracle");
        }

        // ---- attention default oracle on T=3 causal context ----
        {
            const int T = 3, maxctx = 8, start = 2;
            auto q = random_bf16(std::size_t(T) * 2048, 801, 0.5f);
            auto kcache = random_bf16(std::size_t(2) * maxctx * 256, 802, 0.5f);
            std::vector<std::uint16_t> vcache(std::size_t(2) * maxctx * 256);
            std::mt19937 vrng(803);
            for (auto& v : vcache) {
                // Construct finite FP16 bit patterns in roughly [-2, 2].
                do { v = static_cast<std::uint16_t>(vrng() & 0xc3ffu); }
                while (((v >> 10) & 31) == 31);
            }
            DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 2, "q"), kd = DeviceBuffer::allocate(kcache.size() * 2, "kc"),
                               vd = DeviceBuffer::allocate(vcache.size() * 2, "vc"), od = DeviceBuffer::allocate(q.size() * 2, "o");
            copy_h2d(qd, q, *stream); copy_h2d(kd, kcache, *stream); copy_h2d(vd, vcache, *stream);
            ops::attention_forward_default(qd.as<std::uint16_t>(), kd.as<std::uint16_t>(), vd.as<std::uint16_t>(), T, start, maxctx,
                                           od.as<std::uint16_t>(), stream->handle());
            NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
            auto got = copy_d2h<std::uint16_t>(od, q.size(), *stream);
            std::vector<double> ref(q.size());
            for (int t = 0; t < T; ++t) for (int h = 0; h < 8; ++h) {
                const int kvh = h / 4;
                std::vector<double> scores(start + t + 1);
                double mx = -1e300;
                for (int pos = 0; pos <= start + t; ++pos) {
                    double dot = 0;
                    for (int d = 0; d < 256; ++d) {
                        double kv = bf2f(kcache[(kvh * maxctx + pos) * 256 + d]);
                        dot += bf2f(q[t * 2048 + h * 256 + d]) * kv;
                    }
                    scores[pos] = dot / 16.0;
                    mx = std::max(mx, scores[pos]);
                }
                double sum = 0;
                for (auto& s : scores) { s = std::exp(s - mx); sum += s; }
                for (int d = 0; d < 256; ++d) {
                    double o = 0;
                    for (int pos = 0; pos <= start + t; ++pos) {
                        double vv = f16_to_f32(vcache[(kvh * maxctx + pos) * 256 + d]);
                        o += scores[pos] * vv;
                    }
                    ref[t * 2048 + h * 256 + d] = o / sum;
                }
            }
            ok &= close_bf16(got, ref, "attention_default_oracle");
        }

        std::printf("test.ops.result=%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
