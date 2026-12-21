// Qualification tests for optimized decode routes: fused GEMV equivalence, alpha-precomputed
// GDN recurrence equivalence, device history argmax, and extreme-range fallbacks.
#include "rdna2/artifact/gguf.h"
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/models/qwen35/gguf_model.h"
#include "rdna2/ops/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer::rdna2;
using namespace ninfer::rdna2::models::qwen35;

static float bf2f(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char** argv) {
    try {
        const char* model_path = argc > 1 ? argv[1] : nullptr;
        if (!model_path) return 2;
        Device device;
        auto stream = device.create_stream();
        const hipStream_t s = stream->handle();
        artifact::GgufFile gguf = artifact::parse_gguf_file(model_path);
        GgufQwen35Model model(gguf, device, *stream);
        bool ok = true;

        const int K = 2048;
        const int T = 1;
        const LayerWeights& Lg = model.layer(0);
        const LayerWeights& La = model.layer(3);
        std::mt19937 rng(77);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> hx(K);
        for (float& v : hx) v = dist(rng);
        DeviceBuffer xf = DeviceBuffer::allocate(K * 4, "xf");
        DeviceBuffer xh = DeviceBuffer::allocate(K * 2, "xh");
        DeviceBuffer inv = DeviceBuffer::allocate((K / 32) * 4, "inv");
        DeviceBuffer xi8 = DeviceBuffer::allocate(K, "xi8");
        DeviceBuffer sc = DeviceBuffer::allocate((K / 32) * 4, "sc");
        DeviceBuffer sm = DeviceBuffer::allocate((K / 32) * 4, "sm");
        DeviceBuffer fl = DeviceBuffer::allocate(64 * 4, "fl");
        NINFER_HIP_CHECK(hipMemcpyAsync(xf.data(), hx.data(), K * 4, hipMemcpyHostToDevice, s));
        ops::a16fast_prepare(xf.as<float>(), T, K, xh.as<std::uint16_t>(), inv.as<float>(),
                             fl.as<std::int32_t>(), s);
        ops::a8_prepare(xf.as<float>(), T, K, xi8.as<std::int8_t>(), sc.as<float>(),
                        sm.as<std::int32_t>(), fl.as<std::int32_t>(), s);
        NINFER_HIP_CHECK(hipStreamSynchronize(s));

        auto check_f32 = [&](const char* name, DeviceBuffer& a, DeviceBuffer& b, int count) {
            std::vector<float> ha(static_cast<std::size_t>(count)), hb(static_cast<std::size_t>(count));
            NINFER_HIP_CHECK(hipMemcpy(ha.data(), a.data(), ha.size() * 4, hipMemcpyDeviceToHost));
            NINFER_HIP_CHECK(hipMemcpy(hb.data(), b.data(), hb.size() * 4, hipMemcpyDeviceToHost));
            bool same = true;
            double maxd = 0.0;
            for (int i = 0; i < count; ++i) {
                if (std::memcmp(&ha[static_cast<std::size_t>(i)], &hb[static_cast<std::size_t>(i)], 4) != 0)
                    same = false;
                maxd = std::max(maxd, std::fabs(double(ha[static_cast<std::size_t>(i)]) -
                                               double(hb[static_cast<std::size_t>(i)])));
            }
            std::printf("%s count=%d bitwise=%s max_abs=%.6g\n", name, count,
                        same ? "PASS" : "DIFF", maxd);
            ok = ok && same;
        };
        auto check_bf = [&](const char* name, DeviceBuffer& a, DeviceBuffer& b, int count) {
            std::vector<std::uint16_t> ha(static_cast<std::size_t>(count)), hb(static_cast<std::size_t>(count));
            NINFER_HIP_CHECK(hipMemcpy(ha.data(), a.data(), ha.size() * 2, hipMemcpyDeviceToHost));
            NINFER_HIP_CHECK(hipMemcpy(hb.data(), b.data(), hb.size() * 2, hipMemcpyDeviceToHost));
            bool same = std::memcmp(ha.data(), hb.data(), ha.size() * 2) == 0;
            int diff = 0; double maxd = 0.0;
            for (std::size_t i = 0; i < ha.size(); ++i) {
                if (ha[i] != hb[i]) ++diff;
                maxd = std::max(maxd, std::fabs(double(bf2f(ha[i])) - double(bf2f(hb[i]))));
            }
            std::printf("%s count=%d bitwise=%s diffs=%d max_abs=%.6g\n", name, count,
                        same ? "PASS" : "DIFF", diff, maxd);
            ok = ok && same;
        };

        // ---- Fused A16 GEMV (T=1 k=2048) vs separate GEMV routes, bitwise ----
        {
            DeviceBuffer out0 = DeviceBuffer::allocate(Lg.ffn_gate.bytes, "o0");
            DeviceBuffer out1 = DeviceBuffer::allocate(Lg.ffn_up.bytes, "o1");
            DeviceBuffer ref0 = DeviceBuffer::allocate(Lg.ffn_gate.bytes, "r0");
            DeviceBuffer ref1 = DeviceBuffer::allocate(Lg.ffn_up.bytes, "r1");
            const int n = 6144;
            // f32 + f32 pair (ffn gate/up weights share shape)
            ops::linear_ptq_a16fast_f32(Lg.ffn_gate.dev, n, K, xh.as<std::uint16_t>(),
                                        inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                                        ref0.as<float>(), 16, s);
            ops::linear_ptq_a16fast_f32(Lg.ffn_up.dev, n, K, xh.as<std::uint16_t>(),
                                        inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                                        ref1.as<float>(), 16, s);
            ops::linear_ptq_a16fast_gemv_fused(
                Lg.ffn_gate.dev, n, out0.as<float>(), nullptr, 0, Lg.ffn_up.dev, n,
                out1.as<float>(), nullptr, 0, nullptr, 0, nullptr, nullptr, 0,
                xh.as<std::uint16_t>(), inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                16, s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            check_f32("a16_fused_ffn_mat0", ref0, out0, n);
            check_f32("a16_fused_ffn_mat1", ref1, out1, n);
        }
        {
            // f32 + bf16 pair (GDN qkv/z shapes)
            const int n0 = 6144, n1 = 2048;
            DeviceBuffer out0 = DeviceBuffer::allocate(n0 * 4, "g0");
            DeviceBuffer ref0 = DeviceBuffer::allocate(n0 * 4, "gr0");
            DeviceBuffer out1 = DeviceBuffer::allocate(n1 * 2, "g1");
            DeviceBuffer ref1 = DeviceBuffer::allocate(n1 * 2, "gr1");
            ops::linear_ptq_a16fast_f32(Lg.attn_qkv.dev, n0, K, xh.as<std::uint16_t>(),
                                        inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                                        ref0.as<float>(), 16, s);
            ops::linear_ptq_a16fast_bf16(Lg.attn_gate.dev, n1, K, xh.as<std::uint16_t>(),
                                         inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                                         ref1.as<std::uint16_t>(), 16, s);
            ops::linear_ptq_a16fast_gemv_fused(
                Lg.attn_qkv.dev, n0, out0.as<float>(), nullptr, 0, Lg.attn_gate.dev, n1, nullptr,
                out1.as<std::uint16_t>(), 1, nullptr, 0, nullptr, nullptr, 0,
                xh.as<std::uint16_t>(), inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                16, s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            check_f32("a16_fused_gdn_mat0", ref0, out0, n0);
            check_bf("a16_fused_gdn_mat1", ref1, out1, n1);
        }
        {
            // Three bf16 matrices (attention q/k/v shapes).
            const int n0 = 4096, n1 = 512, n2 = 512;
            DeviceBuffer out0 = DeviceBuffer::allocate(n0 * 2, "a0");
            DeviceBuffer ref0 = DeviceBuffer::allocate(n0 * 2, "ar0");
            DeviceBuffer out1 = DeviceBuffer::allocate(n1 * 2, "a1");
            DeviceBuffer ref1 = DeviceBuffer::allocate(n1 * 2, "ar1");
            DeviceBuffer out2 = DeviceBuffer::allocate(n2 * 2, "a2");
            DeviceBuffer ref2 = DeviceBuffer::allocate(n2 * 2, "ar2");
            ops::linear_ptq_a16fast_bf16(La.attn_q.dev, n0, K, xh.as<std::uint16_t>(),
                                         inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                                         ref0.as<std::uint16_t>(), 16, s);
            ops::linear_ptq_a16fast_bf16(La.attn_k.dev, n1, K, xh.as<std::uint16_t>(),
                                         inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                                         ref1.as<std::uint16_t>(), 16, s);
            ops::linear_ptq_a16fast_bf16(La.attn_v.dev, n2, K, xh.as<std::uint16_t>(),
                                         inv.as<float>(), fl.as<std::int32_t>(), 1, xf.as<float>(),
                                         ref2.as<std::uint16_t>(), 16, s);
            ops::linear_ptq_a16fast_gemv_fused(
                La.attn_q.dev, n0, nullptr, out0.as<std::uint16_t>(), 1, La.attn_k.dev, n1, nullptr,
                out1.as<std::uint16_t>(), 1, La.attn_v.dev, n2, nullptr, out2.as<std::uint16_t>(),
                1, xh.as<std::uint16_t>(), inv.as<float>(), fl.as<std::int32_t>(), 1,
                xf.as<float>(), 16, s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            check_bf("a16_fused_attn_mat0", ref0, out0, n0);
            check_bf("a16_fused_attn_mat1", ref1, out1, n1);
            check_bf("a16_fused_attn_mat2", ref2, out2, n2);
        }

        // ---- Fused A8 GEMV vs separate A8 routes, bitwise ----
        {
            const int n0 = 6144, n1 = 2048;
            DeviceBuffer out0 = DeviceBuffer::allocate(n0 * 4, "a8o0");
            DeviceBuffer ref0 = DeviceBuffer::allocate(n0 * 4, "a8r0");
            DeviceBuffer out1 = DeviceBuffer::allocate(n1 * 2, "a8o1");
            DeviceBuffer ref1 = DeviceBuffer::allocate(n1 * 2, "a8r1");
            ops::linear_ptq_a8_f32(Lg.attn_qkv.dev, n0, K, xi8.as<std::int8_t>(),
                                   sc.as<float>(), sm.as<std::int32_t>(), fl.as<std::int32_t>(), 1,
                                   xf.as<float>(), ref0.as<float>(), 16, s);
            ops::linear_ptq_a8_bf16(Lg.attn_gate.dev, n1, K, xi8.as<std::int8_t>(),
                                    sc.as<float>(), sm.as<std::int32_t>(), fl.as<std::int32_t>(),
                                    1, xf.as<float>(), ref1.as<std::uint16_t>(), 16, s);
            ops::linear_ptq_a8_gemv_fused(
                Lg.attn_qkv.dev, n0, out0.as<float>(), nullptr, 0, Lg.attn_gate.dev, n1, nullptr,
                out1.as<std::uint16_t>(), 1, nullptr, 0, nullptr, nullptr, 0, xi8.as<std::int8_t>(),
                sc.as<float>(), sm.as<std::int32_t>(), fl.as<std::int32_t>(), 1, xf.as<float>(), 16,
                s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            check_f32("a8_fused_gdn_mat0", ref0, out0, n0);
            check_bf("a8_fused_gdn_mat1", ref1, out1, n1);
        }

        // ---- Extreme-range fallback triggers flags and matches exact/separate route ----
        {
            std::vector<float> ex(K, 0.0f);
            ex[69] = 1e30f;
            ex[70] = 1e-40f; // subnormal input forces fallback flag
            ex[100] = 2.0f;
            DeviceBuffer xfe = DeviceBuffer::allocate(K * 4, "xfe");
            DeviceBuffer xhe = DeviceBuffer::allocate(K * 2, "xhe");
            DeviceBuffer inve = DeviceBuffer::allocate((K / 32) * 4, "inve");
            DeviceBuffer flge = DeviceBuffer::allocate(64 * 4, "flge");
            NINFER_HIP_CHECK(hipMemcpyAsync(xfe.data(), ex.data(), K * 4, hipMemcpyHostToDevice, s));
            ops::a16fast_prepare(xfe.as<float>(), 1, K, xhe.as<std::uint16_t>(), inve.as<float>(),
                                 flge.as<std::int32_t>(), s);
            ops::a8_prepare(xfe.as<float>(), 1, K, xi8.as<std::int8_t>(), sc.as<float>(),
                            sm.as<std::int32_t>(), flge.as<std::int32_t>(), s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            std::vector<std::int32_t> hf(64);
            NINFER_HIP_CHECK(hipMemcpy(hf.data(), flge.data(), 64 * 4, hipMemcpyDeviceToHost));
            bool a16_flag = false, a8_flag = false;
            for (int i = 0; i < 4; ++i) a16_flag = a16_flag || hf[static_cast<std::size_t>(i)] != 0;
            for (int i = 0; i < 12; ++i) a8_flag = a8_flag || hf[static_cast<std::size_t>(i)] != 0;
            std::printf("extreme_flags a16=%d a8=%d\n", a16_flag ? 1 : 0, a8_flag ? 1 : 0);
            ok = ok && a16_flag && a8_flag;
            // Compare fused fallback outputs against exact linear_ptq_f32 for both routes.
            const int n = 2048;
            DeviceBuffer ref = DeviceBuffer::allocate(n * 4, "xref");
            DeviceBuffer outf = DeviceBuffer::allocate(n * 4, "xoutf");
            DeviceBuffer outf2 = DeviceBuffer::allocate(n * 4, "xoutf2");
            ops::linear_ptq_f32(Lg.attn_gate.dev, n, K, xfe.as<float>(), 1, ref.as<float>(), 16, s);
            ops::linear_ptq_a16fast_gemv_fused(
                Lg.attn_gate.dev, n, outf.as<float>(), nullptr, 0, Lg.attn_gate.dev, n,
                outf2.as<float>(), nullptr, 0, nullptr, 0, nullptr, nullptr, 0,
                xhe.as<std::uint16_t>(), inve.as<float>(), flge.as<std::int32_t>(), 1,
                xfe.as<float>(), 16, s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            check_f32("a16_extreme_fallback", ref, outf, n);
            DeviceBuffer outf8 = DeviceBuffer::allocate(n * 4, "xoutf8");
            ops::linear_ptq_a8_gemv_fused(
                Lg.attn_gate.dev, n, outf8.as<float>(), nullptr, 0, Lg.attn_gate.dev, n,
                outf2.as<float>(), nullptr, 0, nullptr, 0, nullptr, nullptr, 0,
                xi8.as<std::int8_t>(), sc.as<float>(), sm.as<std::int32_t>(),
                flge.as<std::int32_t>(), 1, xfe.as<float>(), 16, s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            check_f32("a8_extreme_fallback", ref, outf8, n);
        }

        // ---- Alpha-precomputed GDN recurrence equals old g+expf pipeline ----
        {
            const int TT = 4;
            DeviceBuffer residual = DeviceBuffer::allocate(TT * K * 2, "res");
            DeviceBuffer gain = DeviceBuffer::allocate(K * 4, "gain");
            DeviceBuffer aw = DeviceBuffer::allocate(16 * K * 4, "aw");
            DeviceBuffer bw = DeviceBuffer::allocate(16 * K * 4, "bw");
            DeviceBuffer sa = DeviceBuffer::allocate(16 * 4, "sa");
            DeviceBuffer db = DeviceBuffer::allocate(16 * 4, "db");
            DeviceBuffer hid = DeviceBuffer::allocate(TT * K * 2, "hid");
            DeviceBuffer g_old = DeviceBuffer::allocate(TT * 16 * 4, "gold");
            DeviceBuffer g_new = DeviceBuffer::allocate(TT * 16 * 4, "gnew");
            DeviceBuffer beta = DeviceBuffer::allocate(TT * 16 * 4, "beta");
            std::vector<std::uint16_t> hres(TT * K);
            std::normal_distribution<float> rd(0.0f, 1.0f);
            for (auto& v : hres) {
                const float f = rd(rng);
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                v = static_cast<std::uint16_t>(u >> 16);
            }
            NINFER_HIP_CHECK(hipMemcpyAsync(residual.data(), hres.data(), hres.size() * 2,
                                            hipMemcpyHostToDevice, s));
            DeviceBuffer qn = DeviceBuffer::allocate(TT * K * 4, "qn");
            DeviceBuffer kn = DeviceBuffer::allocate(TT * K * 4, "kn");
            DeviceBuffer vbf = DeviceBuffer::allocate(TT * K * 2, "vbf");
            std::vector<float> hq(TT * K);
            for (auto& v : hq) v = dist(rng);
            NINFER_HIP_CHECK(hipMemcpyAsync(qn.data(), hq.data(), hq.size() * 4,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(kn.data(), hq.data(), hq.size() * 4,
                                            hipMemcpyHostToDevice, s));
            std::vector<std::uint16_t> hv(TT * K);
            for (auto& v : hv) {
                const float f = rd(rng);
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                v = static_cast<std::uint16_t>(u >> 16);
            }
            NINFER_HIP_CHECK(hipMemcpyAsync(vbf.data(), hv.data(), hv.size() * 2,
                                            hipMemcpyHostToDevice, s));
            std::vector<float> hgain(K), haw(16 * K), hbw(16 * K), hsa(16), hdb(16);
            for (int i = 0; i < K; ++i) hgain[static_cast<std::size_t>(i)] = 1.0f + 0.01f * float(i % 7);
            for (auto& x : haw) x = rd(rng) * (1.0f / 2048.0f);
            for (auto& x : hbw) x = rd(rng) * (1.0f / 2048.0f);
            for (int i = 0; i < 16; ++i) {
                hsa[static_cast<std::size_t>(i)] = -0.1f - 0.02f * float(i % 5);
                hdb[static_cast<std::size_t>(i)] = 0.05f * dist(rng);
            }
            NINFER_HIP_CHECK(hipMemcpy(gain.data(), hgain.data(), K * 4, hipMemcpyHostToDevice));
            NINFER_HIP_CHECK(hipMemcpy(aw.data(), haw.data(), 16 * K * 4, hipMemcpyHostToDevice));
            NINFER_HIP_CHECK(hipMemcpy(bw.data(), hbw.data(), 16 * K * 4, hipMemcpyHostToDevice));
            NINFER_HIP_CHECK(hipMemcpy(sa.data(), hsa.data(), 16 * 4, hipMemcpyHostToDevice));
            NINFER_HIP_CHECK(hipMemcpy(db.data(), hdb.data(), 16 * 4, hipMemcpyHostToDevice));
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            ops::gdn_norm_control_parallel(residual.as<std::uint16_t>(), gain.as<float>(), 1e-6f,
                                           aw.as<float>(), bw.as<float>(), sa.as<float>(),
                                           db.as<float>(), TT, hid.as<std::uint16_t>(),
                                           g_old.as<float>(), beta.as<float>(), s);
            DeviceBuffer hid2 = DeviceBuffer::allocate(TT * K * 2, "hid2");
            DeviceBuffer beta2 = DeviceBuffer::allocate(TT * 16 * 4, "beta2");
            ops::gdn_norm_control_parallel_alpha(residual.as<std::uint16_t>(), gain.as<float>(),
                                                 1e-6f, aw.as<float>(), bw.as<float>(), sa.as<float>(),
                                                 db.as<float>(), TT, hid2.as<std::uint16_t>(),
                                                 g_new.as<float>(), beta2.as<float>(), s);
            DeviceBuffer state_old = DeviceBuffer::allocate(262144 * 4, "sold");
            DeviceBuffer state_old_a = DeviceBuffer::allocate(262144 * 4, "solda");
            DeviceBuffer state_new = DeviceBuffer::allocate(262144 * 4, "snew");
            DeviceBuffer state_dec = DeviceBuffer::allocate(262144 * 4, "sdec");
            state_old.zero(*stream); state_old_a.zero(*stream); state_new.zero(*stream);
            state_dec.zero(*stream);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            DeviceBuffer out_old = DeviceBuffer::allocate(TT * K * 2, "oold");
            DeviceBuffer out_old_a = DeviceBuffer::allocate(TT * K * 2, "oolda");
            DeviceBuffer out_new = DeviceBuffer::allocate(TT * K * 2, "onew");
            ops::gdn_recurrent_chunk(qn.as<float>(), kn.as<float>(), vbf.as<std::uint16_t>(),
                                     g_old.as<float>(), beta.as<float>(), state_old.as<float>(), TT,
                                     out_old.as<std::uint16_t>(), s);
            ops::gdn_recurrent_chunk_alpha(qn.as<float>(), kn.as<float>(),
                                           vbf.as<std::uint16_t>(), g_new.as<float>(),
                                           beta2.as<float>(), state_new.as<float>(), TT,
                                           out_new.as<std::uint16_t>(), s);
            DeviceBuffer out_dec = DeviceBuffer::allocate(K * 2, "odec");
            ops::gdn_recurrent_chunk(qn.as<float>(), kn.as<float>(), vbf.as<std::uint16_t>(),
                                     g_old.as<float>(), beta.as<float>(), state_old_a.as<float>(), 1,
                                     out_old_a.as<std::uint16_t>(), s);
            ops::gdn_recurrent_decode_alpha(qn.as<float>(), kn.as<float>(),
                                            vbf.as<std::uint16_t>(), g_new.as<float>(),
                                            beta2.as<float>(), state_dec.as<float>(),
                                            out_dec.as<std::uint16_t>(), s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            check_bf("gdn_alpha_chunk_out", out_old, out_new, TT * K);
            check_bf("gdn_alpha_decode_out", out_old_a, out_dec, K);
            check_f32("gdn_alpha_chunk_state", state_old, state_new, 262144);
        }

        // ---- Argmax optional device history slot ----
        {
            const int valid = 1024;
            std::vector<float> logits(valid);
            for (int i = 0; i < valid; ++i) logits[static_cast<std::size_t>(i)] = -1.0f;
            logits[777] = 9.5f;
            DeviceBuffer lg = DeviceBuffer::allocate(valid * 4, "lg");
            DeviceBuffer pv = DeviceBuffer::allocate(256 * 4, "pv");
            DeviceBuffer pi = DeviceBuffer::allocate(256 * 4, "pi");
            DeviceBuffer ot = DeviceBuffer::allocate(4, "ot");
            DeviceBuffer ov = DeviceBuffer::allocate(4, "ov");
            DeviceBuffer hist = DeviceBuffer::allocate(16 * 4, "hist");
            NINFER_HIP_CHECK(hipMemcpyAsync(lg.data(), logits.data(), valid * 4,
                                            hipMemcpyHostToDevice, s));
            hist.zero(*stream);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            ops::argmax_logits_f32(lg.as<float>(), valid, ot.as<std::int32_t>(),
                                   ov.as<float>(), pv.as<float>(), pi.as<std::int32_t>(), s,
                                   hist.as<std::int32_t>(), 5);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            std::int32_t tok = -1, histv = -1;
            float val = 0.0f;
            NINFER_HIP_CHECK(hipMemcpy(&tok, ot.data(), 4, hipMemcpyDeviceToHost));
            NINFER_HIP_CHECK(hipMemcpy(&val, ov.data(), 4, hipMemcpyDeviceToHost));
            NINFER_HIP_CHECK(hipMemcpy(&histv, hist.as<std::int32_t>() + 5, 4, hipMemcpyDeviceToHost));
            const bool pass = tok == 777 && histv == 777 && val == 9.5f;
            std::printf("argmax_history token=%d history=%d value=%.1f %s\n", tok, histv, val,
                        pass ? "PASS" : "FAIL");
            ok = ok && pass;
        }

        std::printf("test.optimized.result=%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
