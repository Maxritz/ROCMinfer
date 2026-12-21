// Direct decode and product tests for GGUF MXFP4 (39) and NVFP4 (40) against an independent host
// oracle (formulas from llama.cpp ggml-quants.c and Nibbler docs/spec/05-nvfp4.md).
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/ops/ds41_kernels.h"
#include "rdna2/ops/ggml_kernels.h"
#include "rdna2/runtime/ds41_select.h"
#include "rdna2/ops/qwen4_kernels.h"
#include "rdna2/ops/inkling2_kernels.h"
#include "rdna2/ops/dflash2_kernels.h"
#include "rdna2/ops/ds4_mtp_kernels.h"
#include "rdna2/ops/kernels.h"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ninfer::rdna2;

namespace {

float e2m1_table(unsigned code) {
    static const float k[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return k[code & 15u];
}

// UE4M3 (unsigned E4M3 scale; GGUF stores 4 scale bytes per 64-value block).
float ue4m3_table(unsigned x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const unsigned e = (x >> 3) & 15u, m = x & 7u;
    const double v = e == 0 ? double(m) / 512.0 : (1.0 + double(m) / 8.0) * std::ldexp(1.0, int(e) - 7);
    return static_cast<float>(v);
}

void decode_nvfp4_row(const std::uint8_t* src, int elems, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(elems));
    const int blocks = elems / 64;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = src + std::size_t(b) * 36;
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3_table(blk[s]);
            const std::uint8_t* q = blk + 4 + s * 8;
            for (int j = 0; j < 8; ++j) {
                const unsigned byte = q[j];
                // GGUF NVFP4 nibble order: low = value j, high = value j + 8 in each 16 block.
                out[std::size_t(b) * 64 + s * 16 + j] = e2m1_table(byte & 15u) * d;
                out[std::size_t(b) * 64 + s * 16 + 8 + j] = e2m1_table(byte >> 4) * d;
            }
        }
    }
}

void decode_mxfp4_row(const std::uint8_t* src, int elems, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(elems));
    const int blocks = elems / 32;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = src + std::size_t(b) * 17;
        const float d = std::ldexp(1.0f, int(blk[0]) - 127);
        for (int j = 0; j < 16; ++j) {
            const unsigned byte = blk[1 + j];
            out[std::size_t(b) * 32 + j] = e2m1_table(byte & 15u) * d;
            out[std::size_t(b) * 32 + 16 + j] = e2m1_table(byte >> 4) * d;
        }
    }
}

template <class T>
std::vector<T> d2h(DeviceBuffer& buf, std::size_t n, Stream& stream) {
    std::vector<T> out(n);
    NINFER_HIP_CHECK(hipMemcpyAsync(out.data(), buf.data(), n * sizeof(T), hipMemcpyDeviceToHost,
                                    stream.handle()));
    stream.synchronize();
    return out;
}

template <class T>
void h2d(DeviceBuffer& buf, const std::vector<T>& src, Stream& stream) {
    NINFER_HIP_CHECK(hipMemcpyAsync(buf.data(), src.data(), src.size() * sizeof(T),
                                    hipMemcpyHostToDevice, stream.handle()));
    stream.synchronize();
}

bool test_nvfp4(Device& device, Stream& stream) {
    const int rows = 5, k = 256; // 4 NVFP4 blocks per row
    std::mt19937 rng(4242);
    std::vector<std::uint8_t> packed(std::size_t(rows) * (k / 64) * 36);
    for (auto& b : packed) b = static_cast<std::uint8_t>(rng());
    // Include boundary scales: zero, subnormal, 1.0, max finite, and 0x7F.
    const std::uint8_t boundary[4] = {0x00, 0x01, 0x38, 0x7E};
    for (int r = 0; r < rows; ++r) {
        for (int blk = 0; blk < k / 64; ++blk) {
            std::uint8_t* p = packed.data() + (std::size_t(r) * (k / 64) + blk) * 36;
            for (int s = 0; s < 4; ++s) p[s] = boundary[(r + blk + s) & 3];
        }
    }
    {
        std::uint8_t* p = packed.data();
        p[0] = 0x7F; // llama.cpp decodes 0x7F as zero scale
    }

    DeviceBuffer src = DeviceBuffer::allocate(packed.size(), "nvfp4_src");
    DeviceBuffer out_d = DeviceBuffer::allocate(std::size_t(rows) * k * 4, "nvfp4_out");
    h2d(src, packed, stream);
    ops::ggml::dequant_rows_f32(40, src.data(), rows, k, out_d.as<float>(), stream.handle());
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    auto got = d2h<float>(out_d, std::size_t(rows) * k, stream);
    double max_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> ref;
        decode_nvfp4_row(packed.data() + std::size_t(r) * (k / 64) * 36, k, ref);
        for (int j = 0; j < k; ++j) {
            const double e = std::fabs(double(got[std::size_t(r) * k + j]) - double(ref[j]));
            max_err = std::max(max_err, e);
            if (e > 1e-6 * std::max(1.0, std::fabs(double(ref[j])))) {
                std::fprintf(stderr, "nvfp4 dequant mismatch r=%d j=%d got=%g ref=%g\n", r, j,
                             got[std::size_t(r) * k + j], ref[j]);
                return false;
            }
        }
    }

    // Product against FP64 oracle using independently decoded rows.
    const int tokens = 3;
    std::normal_distribution<float> dist(0.0f, 0.7f);
    std::vector<float> x(std::size_t(tokens) * k);
    for (auto& v : x) v = dist(rng);
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "nvfp4_x");
    DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "nvfp4_y");
    h2d(xd, x, stream);
    ops::ggml::matmul_f32(40, src.data(), rows, k, xd.as<float>(), tokens, rows, yd.as<float>(),
                          stream.handle());
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    auto y = d2h<float>(yd, std::size_t(tokens) * rows, stream);
    double max_prod_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> w;
        decode_nvfp4_row(packed.data() + std::size_t(r) * (k / 64) * 36, k, w);
        for (int t = 0; t < tokens; ++t) {
            double acc = 0.0;
            for (int j = 0; j < k; ++j) acc += double(w[j]) * double(x[std::size_t(t) * k + j]);
            const double gotv = y[std::size_t(t) * rows + r];
            const double e = std::fabs(gotv - acc);
            max_prod_err = std::max(max_prod_err, e);
            if (e > 1e-3 * std::max(1.0, std::fabs(acc))) {
                std::fprintf(stderr, "nvfp4 matmul mismatch t=%d r=%d got=%g ref=%g\n", t, r,
                             gotv, acc);
                return false;
            }
        }
    }
    std::printf("nvfp4: dequant max_abs=%.3g matmul max_abs=%.3g PASS\n", max_err, max_prod_err);
    return true;
}

bool test_mxfp4(Device& device, Stream& stream) {
    const int rows = 4, k = 128; // 4 MXFP4 blocks per row
    std::mt19937 rng(777);
    std::vector<std::uint8_t> packed(std::size_t(rows) * (k / 32) * 17);
    for (auto& b : packed) b = static_cast<std::uint8_t>(rng());
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < k / 32; ++b)
            packed[(std::size_t(r) * (k / 32) + b) * 17] = std::uint8_t(125 + ((r + b) % 5));
    DeviceBuffer src = DeviceBuffer::allocate(packed.size(), "mxfp4_src");
    DeviceBuffer out_d = DeviceBuffer::allocate(std::size_t(rows) * k * 4, "mxfp4_out");
    h2d(src, packed, stream);
    ops::ggml::dequant_rows_f32(39, src.data(), rows, k, out_d.as<float>(), stream.handle());
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    auto got = d2h<float>(out_d, std::size_t(rows) * k, stream);
    double max_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> ref;
        decode_mxfp4_row(packed.data() + std::size_t(r) * (k / 32) * 17, k, ref);
        for (int j = 0; j < k; ++j) {
            const double e = std::fabs(double(got[std::size_t(r) * k + j]) - double(ref[j]));
            max_err = std::max(max_err, e);
            if (e > 1e-5 * std::max(1.0, std::fabs(double(ref[j])))) {
                std::fprintf(stderr, "mxfp4 dequant mismatch r=%d j=%d got=%g ref=%g\n", r, j,
                             got[std::size_t(r) * k + j], ref[j]);
                return false;
            }
        }
    }
    std::printf("mxfp4: dequant max_abs=%.3g PASS\n", max_err);
    return true;
}

bool test_q8_multi(Device& device, Stream& stream) {
    const int rows = 512, k = 2048, blocks = k / 32, tokens = 3;
    std::mt19937 rng(9911);
    std::vector<std::uint8_t> packed(std::size_t(rows) * blocks * 34);
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* blk = packed.data() + (std::size_t(r) * blocks + b) * 34;
            // FP16 scale 0.03125 (0x2800) to keep values well scaled.
            blk[0] = 0x00;
            blk[1] = 0x28;
            for (int j = 0; j < 32; ++j)
                blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
        }
    }
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    std::vector<float> x(std::size_t(tokens) * k);
    for (auto& v : x) v = xdist(rng);
    DeviceBuffer wd = DeviceBuffer::allocate(packed.size(), "q8_w");
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "q8_x");
    h2d(wd, packed, stream);
    h2d(xd, x, stream);
    DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "q8_y");
    ops::ggml::matmul_f32(8, wd.data(), rows, k, xd.as<float>(), tokens, rows, yd.as<float>(),
                          stream.handle(), nullptr);
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    auto got = d2h<float>(yd, std::size_t(tokens) * rows, stream);
    // Verify every token row against a single-token launch and a CPU oracle.
    std::vector<std::int32_t> ids(tokens);
    for (int t = 0; t < tokens; ++t) ids[std::size_t(t)] = t;
    DeviceBuffer idd = DeviceBuffer::allocate(ids.size() * 4, "q8_ids");
    h2d(idd, ids, stream);
    DeviceBuffer ys = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "q8_ys");
    for (int t = 0; t < tokens; ++t) {
        ops::ggml::matmul_f32(8, wd.data(), rows, k, xd.as<float>() + std::size_t(t) * k, 1,
                              rows, ys.as<float>() + std::size_t(t) * rows, stream.handle(),
                              nullptr);
    }
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    auto single = d2h<float>(ys, std::size_t(tokens) * rows, stream);
    double max_err = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
        max_err = std::max(max_err, std::fabs(double(got[i]) - double(single[i])));
    if (max_err > 1e-5) {
        std::fprintf(stderr, "q8_0 multi-token mismatch max_abs=%.6g\n", max_err);
        return false;
    }
    // Routed rows with x_row_ids: output row t must use token ids[t] from x.
    std::vector<std::int32_t> perm = {2, 0, 1};
    DeviceBuffer pid = DeviceBuffer::allocate(perm.size() * 4, "q8_perm");
    h2d(pid, perm, stream);
    ops::ggml::matmul_f32(8, wd.data(), rows, k, xd.as<float>(), tokens, rows, yd.as<float>(),
                          stream.handle(), pid.as<std::int32_t>());
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    got = d2h<float>(yd, std::size_t(tokens) * rows, stream);
    max_err = 0.0;
    for (int t = 0; t < tokens; ++t) {
        const int src = perm[std::size_t(t)];
        for (int r = 0; r < rows; ++r) {
            const double e = std::fabs(double(got[std::size_t(t) * rows + r]) -
                                       double(single[std::size_t(src) * rows + r]));
            max_err = std::max(max_err, e);
        }
    }
    if (max_err > 1e-5) {
        std::fprintf(stderr, "q8_0 routed-row mismatch max_abs=%.6g\n", max_err);
        return false;
    }
    std::printf("q8_0: multi-token and routed-row matmul max_abs=%.3g PASS\n", max_err);
    return true;
}

bool test_q8_i8_dense(Device& device, Stream& stream) {
    (void)device;
    const int rows = 512, k = 2048, blocks = k / 32;
    std::mt19937 rng(7717);
    std::vector<std::uint8_t> packed(std::size_t(rows) * blocks * 34);
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* blk = packed.data() + (std::size_t(r) * blocks + b) * 34;
            blk[0] = 0x00;
            blk[1] = 0x28; // FP16 0.03125
            for (int j = 0; j < 32; ++j)
                blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
        }
    }
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    const auto h = stream.handle();
    DeviceBuffer wd = DeviceBuffer::allocate(packed.size(), "q8i8_w");
    h2d(wd, packed, stream);
    DeviceBuffer single_d = DeviceBuffer::allocate(std::size_t(rows) * 4, "q8i8_single");
    std::vector<int> token_cases = {3, 18, 35};
    for (const int tokens : token_cases) {
        std::vector<float> x(std::size_t(tokens) * k);
        for (auto& v : x) v = xdist(rng);
        std::vector<std::int8_t> xq(std::size_t(tokens) * k);
        std::vector<float> sx(std::size_t(tokens) * blocks);
        for (int t = 0; t < tokens; ++t) {
            for (int b = 0; b < blocks; ++b) {
                const float* xp = x.data() + std::size_t(t) * k + b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xp[j]));
                const float scale = amax * (1.0f / 127.0f);
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                sx[std::size_t(t) * blocks + b] = scale;
                for (int j = 0; j < 32; ++j) {
                    int qi = static_cast<int>(std::nearbyintf(xp[j] * inv));
                    qi = std::max(-127, std::min(127, qi));
                    xq[std::size_t(t) * k + b * 32 + j] = static_cast<std::int8_t>(qi);
                }
            }
        }
        DeviceBuffer xqd = DeviceBuffer::allocate(xq.size(), "q8i8_xq");
        DeviceBuffer sxd = DeviceBuffer::allocate(sx.size() * 4, "q8i8_sx");
        DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "q8i8_y");
        h2d(xqd, xq, stream);
        h2d(sxd, sx, stream);
        ops::ggml::matmul_q8_0_i8_f32(wd.data(), rows, k, xqd.as<std::int8_t>(),
                                      sxd.as<float>(), tokens, rows, yd.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(yd, std::size_t(tokens) * rows, stream);
        double max_err = 0.0, mag = 0.0;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int b = 0; b < blocks; ++b) {
                    const std::uint8_t* blk =
                        packed.data() + (std::size_t(r) * blocks + b) * 34;
                    int dot = 0;
                    for (int j = 0; j < 32; ++j) {
                        const int wv = static_cast<std::int8_t>(blk[2 + j]);
                        const int xv = xq[std::size_t(t) * k + b * 32 + j];
                        dot += wv * xv;
                    }
                    acc += 0.03125 * double(sx[std::size_t(t) * blocks + b]) * double(dot);
                }
                const double g = got[std::size_t(t) * rows + r];
                max_err = std::max(max_err, std::fabs(g - acc));
                mag = std::max(mag, std::fabs(acc));
            }
        }
        // A multi-token batch must preserve the single-token lane reduction order bitwise.
        ops::ggml::matmul_q8_0_i8_f32(wd.data(), rows, k, xqd.as<std::int8_t>(),
                                      sxd.as<float>(), 1, rows, single_d.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto single = d2h<float>(single_d, std::size_t(rows), stream);
        int bit_diff = 0;
        for (int r = 0; r < rows; ++r)
            if (std::memcmp(&single[std::size_t(r)], &got[std::size_t(r)], 4) != 0) ++bit_diff;
        const double tol = 1e-5 + 5e-5 * mag;
        if (max_err > tol || bit_diff != 0) {
            std::fprintf(stderr,
                         "q8_0_i8 dense tokens=%d mismatch max_abs=%.6g mag=%.6g bit_diff=%d\n",
                         tokens, max_err, mag, bit_diff);
            return false;
        }
        std::printf("q8_0_i8 dense tokens=%d max_abs=%.3g max_mag=%.3g bit_diff=0 PASS\n", tokens,
                    max_err, mag);
    }
    // Fused T=1 quantize+matmul must reproduce the separate quantize+matmul bitwise,
    // including a zero activation block and an unpublished wide-K shape (k=8192).
    for (const auto& shape : {std::pair<int, int>{rows, k}, std::pair<int, int>{37, 8192}}) {
        const int fr = shape.first;
        const int fk = shape.second;
        const int fb = fk / 32;
        std::vector<std::uint8_t> fpacked(std::size_t(fr) * fb * 34);
        for (int r = 0; r < fr; ++r) {
            for (int b = 0; b < fb; ++b) {
                std::uint8_t* blk = fpacked.data() + (std::size_t(r) * fb + b) * 34;
                blk[0] = 0x00;
                blk[1] = 0x28;
                for (int j = 0; j < 32; ++j)
                    blk[2 + j] =
                        static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
            }
        }
        std::vector<float> x1(static_cast<std::size_t>(fk));
        for (auto& v : x1) v = xdist(rng);
        for (int j = 0; j < 32; ++j) x1[std::size_t(j)] = 0.0f;
        DeviceBuffer fw = DeviceBuffer::allocate(fpacked.size(), "q8f_w");
        DeviceBuffer xf = DeviceBuffer::allocate(x1.size() * 4, "q8f_x");
        DeviceBuffer xq = DeviceBuffer::allocate(x1.size(), "q8f_xq");
        DeviceBuffer sx = DeviceBuffer::allocate(std::size_t(fb) * 4, "q8f_sx");
        DeviceBuffer sq = DeviceBuffer::allocate(std::size_t(fb) * 4, "q8f_sq");
        DeviceBuffer ysep = DeviceBuffer::allocate(std::size_t(fr) * 4, "q8f_ysep");
        DeviceBuffer yfus = DeviceBuffer::allocate(std::size_t(fr) * 4, "q8f_yfus");
        h2d(fw, fpacked, stream);
        h2d(xf, x1, stream);
        ops::ggml::quantize_x_i8_f32(xf.as<float>(), 1, fk, xq.as<std::int8_t>(),
                                     sx.as<float>(), sq.as<std::int32_t>(), h);
        ops::ggml::matmul_q8_0_i8_f32(fw.data(), fr, fk, xq.as<std::int8_t>(),
                                      sx.as<float>(), 1, fr, ysep.as<float>(), h);
        ops::ggml::matmul_q8_0_i8_fused_t1_f32(fw.data(), fr, fk, xf.as<float>(),
                                               yfus.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(ysep, std::size_t(fr), stream);
        auto b = d2h<float>(yfus, std::size_t(fr), stream);
        int fdiff = 0;
        for (int r = 0; r < fr; ++r)
            if (std::memcmp(&a[std::size_t(r)], &b[std::size_t(r)], 4) != 0) ++fdiff;
        if (fdiff != 0) {
            std::fprintf(stderr, "q8_0_i8 fused T=1 rows=%d k=%d bit_diff=%d\n", fr, fk, fdiff);
            return false;
        }
    }
    std::printf("q8_0_i8 fused T=1 matches separate quantize+matmul bitwise PASS\n");
    // Additional Laguna-shaped single-token checks against the host oracle.
    for (const auto& shape : {std::pair<int, int>{3072, 3072}, std::pair<int, int>{3072, 12288}}) {
        const int r = shape.first;
        const int kk = shape.second;
        const int nb = kk / 32;
        std::vector<std::uint8_t> wp(std::size_t(r) * nb * 34);
        for (int rr = 0; rr < r; ++rr) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* blk = wp.data() + (std::size_t(rr) * nb + b) * 34;
                blk[0] = 0x00;
                blk[1] = 0x28;
                for (int j = 0; j < 32; ++j)
                    blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
            }
        }
        std::vector<float> xv(static_cast<std::size_t>(kk));
        for (auto& v : xv) v = xdist(rng);
        DeviceBuffer wd2 = DeviceBuffer::allocate(wp.size(), "q8s_w");
        DeviceBuffer xd2 = DeviceBuffer::allocate(xv.size() * 4, "q8s_x");
        DeviceBuffer xq2 = DeviceBuffer::allocate(xv.size(), "q8s_xq");
        DeviceBuffer sx2 = DeviceBuffer::allocate(std::size_t(nb) * 4, "q8s_sx");
        DeviceBuffer sq2 = DeviceBuffer::allocate(std::size_t(nb) * 4, "q8s_sq");
        DeviceBuffer yd2 = DeviceBuffer::allocate(std::size_t(r) * 4, "q8s_y");
        h2d(wd2, wp, stream);
        h2d(xd2, xv, stream);
        ops::ggml::quantize_x_i8_f32(xd2.as<float>(), 1, kk, xq2.as<std::int8_t>(),
                                     sx2.as<float>(), sq2.as<std::int32_t>(), h);
        ops::ggml::matmul_q8_0_i8_f32(wd2.data(), r, kk, xq2.as<std::int8_t>(),
                                      sx2.as<float>(), 1, r, yd2.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(yd2, std::size_t(r), stream);
        auto xqh = d2h<std::int8_t>(xq2, std::size_t(kk), stream);
        auto sxh = d2h<float>(sx2, std::size_t(nb), stream);
        double max_err = 0.0, mag = 0.0;
        for (int rr = 0; rr < r; ++rr) {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const std::uint8_t* blk = wp.data() + (std::size_t(rr) * nb + b) * 34;
                int dot = 0;
                for (int j = 0; j < 32; ++j) {
                    const int wv = static_cast<std::int8_t>(blk[2 + j]);
                    const int xq = xqh[std::size_t(b) * 32 + j];
                    dot += wv * xq;
                }
                acc += 0.03125 * double(sxh[std::size_t(b)]) * double(dot);
            }
            max_err = std::max(max_err, std::fabs(double(got[std::size_t(rr)]) - acc));
            mag = std::max(mag, std::fabs(acc));
        }
        if (max_err > 1e-5 + 5e-5 * mag) {
            std::fprintf(stderr, "q8_0_i8 shape rows=%d k=%d mismatch max_abs=%.6g mag=%.6g\n",
                         r, kk, max_err, mag);
            return false;
        }
    }
    std::printf("q8_0_i8 wide/large rows oracle PASS\n");
    return true;
}

bool test_kv_int8_attention(Device& device, Stream& stream) {
    (void)device;
    const int qh = 8, kvh = 2, hd = 128, tokens = 2, maxctx = 8;
    std::mt19937 rng(9917);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const auto h = stream.handle();
    std::vector<float> q(std::size_t(tokens) * qh * hd), k(std::size_t(tokens) * kvh * hd),
        v(std::size_t(tokens) * kvh * hd);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvi_q");
    DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvi_k");
    DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvi_v");
    DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "kvi_kb");
    DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "kvi_vb");
    const std::size_t i8_data =
        ((std::size_t(maxctx) * kvh * hd + 3) & ~std::size_t(3)) +
        std::size_t(maxctx) * kvh * 4;
    DeviceBuffer ki = DeviceBuffer::allocate(i8_data, "kvi_ki");
    DeviceBuffer vi = DeviceBuffer::allocate(i8_data, "kvi_vi");
    DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "kvi_ob");
    DeviceBuffer out_i = DeviceBuffer::allocate(q.size() * 4, "kvi_oi");
    h2d(qd, q, stream);
    h2d(kd, k, stream);
    h2d(vd, v, stream);
    ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                             kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx, h);
    ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                 vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                 out_b.as<float>(), h);
    ops::ggml::kv_store_int8(ki.as<std::uint8_t>(), vi.as<std::uint8_t>(),
                             kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx, h);
    ops::ggml::attention_gqa_int8_f32(qd.as<float>(), ki.as<std::uint8_t>(),
                                      vi.as<std::uint8_t>(), tokens, 0, maxctx, qh, kvh,
                                      hd, out_i.as<float>(), h);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    auto a = d2h<float>(out_b, q.size(), stream);
    auto b = d2h<float>(out_i, q.size(), stream);
    double max_abs = 0.0, max_mag = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
        max_mag = std::max(max_mag, std::fabs(double(a[i])));
    }
    if (max_abs > 2e-2 + 2e-2 * max_mag) {
        std::fprintf(stderr, "kv_int8 attention mismatch max_abs=%.6g mag=%.6g\n", max_abs,
                     max_mag);
        return false;
    }
    std::printf("kv_int8 attention max_abs=%.3g mag=%.3g PASS\n", max_abs, max_mag);
    return true;
}

bool test_kv_paged_attention(Device& device, Stream& stream) {
    (void)device;
    const int qh = 8, kvh = 2, hd = 128, tokens = 3, maxctx = 8, tpp = 2;
    std::mt19937 rng(9931);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const auto h = stream.handle();
    std::vector<float> q(std::size_t(tokens) * qh * hd), k(std::size_t(tokens) * kvh * hd),
        v(std::size_t(tokens) * kvh * hd);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvp_q");
    DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvp_k");
    DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvp_v");
    DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "kvp_kb");
    DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "kvp_vb");
    const int pages = (maxctx + tpp - 1) / tpp;
    const int segments = (pages + 15) / 16;
    DeviceBuffer slab = DeviceBuffer::allocate(std::size_t(segments) * 16 * 4096, "kvp_slab");
    std::vector<std::uint64_t> table_host(static_cast<std::size_t>(segments), 0);
    auto* slab_base = static_cast<std::uint8_t*>(slab.data());
    for (int s = 0; s < segments; ++s)
        table_host[static_cast<std::size_t>(s)] =
            static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(slab_base + s * 16 * 4096));
    DeviceBuffer table = DeviceBuffer::allocate(table_host.size() * 8, "kvp_table");
    DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "kvp_ob");
    DeviceBuffer out_p = DeviceBuffer::allocate(q.size() * 4, "kvp_op");
    h2d(qd, q, stream);
    h2d(kd, k, stream);
    h2d(vd, v, stream);
    h2d(table, table_host, stream);
    ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                             kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx, h);
    ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                 vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                 out_b.as<float>(), h);
    ops::ggml::kv_store_paged_bf16(table.as<std::uint64_t>(), kd.as<float>(),
                                   vd.as<float>(), tokens, 0, kvh, hd, tpp, maxctx, h);
    ops::ggml::attention_gqa_paged_f32(qd.as<float>(), table.as<std::uint64_t>(), tokens, 0,
                                       qh, kvh, hd, tpp, out_p.as<float>(), h);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    auto a = d2h<float>(out_b, q.size(), stream);
    auto b = d2h<float>(out_p, q.size(), stream);
    int bit_diff = 0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) ++bit_diff;
        max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
    }
    if (bit_diff != 0) {
        std::fprintf(stderr, "kv_paged attention mismatch bit_diff=%d max_abs=%.6g\n",
                     bit_diff, max_abs);
        return false;
    }
    std::printf("kv_paged attention matches contiguous BF16 bitwise PASS\n");
    return true;
}

bool test_kv_paged_page_attention(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    bool ok = true;
    auto build_table = [&](int pages, DeviceBuffer& buf, DeviceBuffer& table) {
        const std::size_t raw_bytes = std::size_t(pages) * 4096 + 4096;
        buf = DeviceBuffer::allocate(raw_bytes, "kvpp_pages");
        const std::uint64_t raw =
            static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(buf.data()));
        const std::uint64_t base = (raw + 4095) & ~std::uint64_t(4095);
        std::vector<std::uint64_t> host(static_cast<std::size_t>(pages), 0);
        for (int p = 0; p < pages; ++p) host[static_cast<std::size_t>(p)] = base + std::uint64_t(p) * 4096;
        table = DeviceBuffer::allocate(host.size() * 8, "kvpp_table");
        h2d(table, host, stream);
    };
    // Qwen4 geometry flat table: 4 KiB pages hold 2 tokens (K row then V row).
    {
        const int hd = 256, qh = 16, kvh = 2, tokens = 8, maxctx = 16, tpp = 2;
        std::mt19937 rng(7733);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvpp_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvpp_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvpp_v");
        const std::size_t flat = std::size_t(maxctx) * kvh * hd * 2;
        DeviceBuffer kb = DeviceBuffer::allocate(flat, "kvpp_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(flat, "kvpp_vb");
        DeviceBuffer pages, table;
        const int npages = (maxctx + tpp - 1) / tpp;
        build_table(npages, pages, table);
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "kvpp_ob");
        DeviceBuffer out_p = DeviceBuffer::allocate(q.size() * 4, "kvpp_op");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_paged_page_bf16(table.as<std::uint64_t>(), kd.as<float>(),
                                            vd.as<float>(), tokens, 0, kvh, hd, tpp, maxctx,
                                            0, h);
        ops::ggml::attention_gqa_paged_page_f32(qd.as<float>(),
                                                table.as<std::uint64_t>(), tokens, 0, qh, kvh,
                                                hd, tpp, out_p.as<float>(), h, 0.0f, 0, 0);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_p, q.size(), stream);
        int diff = 0;
        double max_abs = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], 4) != 0) ++diff;
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
        }
        // The contiguous path uses the grouped float4 attention kernel for tokens>=8 while the
        // paged path keeps the original per-block schedule; their FP32 reduction order differs
        // by a few ULPs. Both are checked against the host oracle below in
        // test_attention_grouped_oracle.
        if (max_abs > 1e-5) {
            std::fprintf(stderr, "kv_paged_page attention mismatch diff=%d max_abs=%.6g\n",
                         diff, max_abs);
            ok = false;
        } else {
            std::printf("kv_paged_page attention matches contiguous BF16 max_abs=%.3g PASS\n",
                        max_abs);
        }
    }
    // Laguna ring/window geometry: tpp=1, ring cache_rows=16, window=4, incremental stores.
    {
        const int hd = 128, qh = 8, kvh = 8, maxctx = 32, ring_rows = 16, window = 4,
                  tpp = 1, last = 16;
        std::mt19937 rng(9922);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(last + 1) * qh * hd),
            k(std::size_t(last + 1) * kvh * hd), v(std::size_t(last + 1) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvpr_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvpr_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvpr_v");
        const std::size_t flat = std::size_t(ring_rows) * kvh * hd * 2;
        DeviceBuffer kb = DeviceBuffer::allocate(flat, "kvpr_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(flat, "kvpr_vb");
        DeviceBuffer pages, table;
        build_table(ring_rows / tpp, pages, table);
        DeviceBuffer out_b = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "kvpr_ob");
        DeviceBuffer out_p = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "kvpr_op");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        for (int t = 0; t <= last; ++t) {
            const float* kt = kd.as<float>() + std::size_t(t) * kvh * hd;
            const float* vt = vd.as<float>() + std::size_t(t) * kvh * hd;
            ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(), kt, vt,
                                     1, t, kvh, hd, maxctx, h, ring_rows);
            ops::ggml::kv_store_paged_page_bf16(table.as<std::uint64_t>(), kt, vt, 1, t,
                                                kvh, hd, tpp, maxctx, ring_rows, h);
        }
        const float* qlast = qd.as<float>() + std::size_t(last) * qh * hd;
        ops::ggml::attention_gqa_f32(qlast, kb.as<std::uint16_t>(), vb.as<std::uint16_t>(), 1,
                                     last, maxctx, qh, kvh, hd, out_b.as<float>(), h, 0.0f,
                                     window, ring_rows);
        ops::ggml::attention_gqa_paged_page_f32(qlast, table.as<std::uint64_t>(), 1, last, qh,
                                                kvh, hd, tpp, out_p.as<float>(), h, 0.0f,
                                                window, ring_rows);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, std::size_t(qh) * hd, stream);
        auto b = d2h<float>(out_p, std::size_t(qh) * hd, stream);
        double max_abs = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
        if (max_abs > 1e-6) {
            std::fprintf(stderr, "kv_paged_page ring/window mismatch max_abs=%.6g\n", max_abs);
            ok = false;
        } else {
            std::printf("kv_paged_page ring/window matches contiguous bitwise max_abs=%.3g "
                        "PASS\n",
                        max_abs);
        }
    }
    // Fused per-row page tables/positions vs per-row single-table calls (flat + ring/window).
    auto rows_case = [&](const char* label, int hd, int qh, int kvh, int tpp, int maxctx,
                         int cache_rows, int window, const std::vector<int>& positions) {
        const int rows = static_cast<int>(positions.size());
        const int pages_per = cache_rows > 0 ? (cache_rows + tpp - 1) / tpp
                                             : (maxctx + tpp - 1) / tpp;
        std::mt19937 lrng(8811 + rows * 13 + hd + cache_rows);
        std::normal_distribution<float> ldist(0.0f, 0.5f);
        const std::size_t kv_row = std::size_t(kvh) * hd;
        const std::size_t q_row = std::size_t(qh) * hd;
        std::vector<float> k(std::size_t(rows) * kv_row), v(std::size_t(rows) * kv_row),
            q(std::size_t(rows) * q_row);
        for (auto& x : k) x = ldist(lrng);
        for (auto& x : v) x = ldist(lrng);
        for (auto& x : q) x = ldist(lrng);
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvr_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvr_v");
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvr_q");
        DeviceBuffer oref = DeviceBuffer::allocate(q.size() * 4, "kvr_oref");
        DeviceBuffer obat = DeviceBuffer::allocate(q.size() * 4, "kvr_obat");
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        h2d(qd, q, stream);
        std::vector<DeviceBuffer> pages_ref(rows), pages_bat(rows), tables_ref(rows),
            tables_bat(rows);
        for (int r = 0; r < rows; ++r) {
            const std::size_t ri = static_cast<std::size_t>(r);
            build_table(pages_per, pages_ref[ri], tables_ref[ri]);
            build_table(pages_per, pages_bat[ri], tables_bat[ri]);
            NINFER_HIP_CHECK(hipMemsetAsync(pages_ref[ri].data(), 0, pages_ref[ri].bytes(), h));
            NINFER_HIP_CHECK(hipMemsetAsync(pages_bat[ri].data(), 0, pages_bat[ri].bytes(), h));
        }
        for (int r = 0; r < rows; ++r) {
            const int pos = positions[static_cast<std::size_t>(r)];
            ops::ggml::kv_store_paged_page_bf16(
                tables_ref[static_cast<std::size_t>(r)].as<std::uint64_t>(),
                kd.as<float>() + std::size_t(r) * kv_row,
                vd.as<float>() + std::size_t(r) * kv_row, 1, pos, kvh, hd, tpp, maxctx,
                cache_rows, h);
            ops::ggml::attention_gqa_paged_page_f32(
                qd.as<float>() + std::size_t(r) * q_row,
                tables_ref[static_cast<std::size_t>(r)].as<std::uint64_t>(), 1, pos, qh, kvh,
                hd, tpp, oref.as<float>() + std::size_t(r) * q_row, h, 0.0f, window,
                cache_rows);
        }
        std::vector<const std::uint64_t*> tptrs(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r)
            tptrs[static_cast<std::size_t>(r)] =
                tables_bat[static_cast<std::size_t>(r)].as<std::uint64_t>();
        ops::ggml::kv_store_paged_rows_bf16(tptrs.data(), positions.data(), rows, kd.as<float>(),
                                            vd.as<float>(), kvh, hd, tpp, maxctx, cache_rows,
                                            h);
        ops::ggml::attention_gqa_paged_rows_f32(qd.as<float>(), tptrs.data(), rows,
                                                positions.data(), qh, kvh, hd, tpp,
                                                obat.as<float>(), h, 0.0f, window, cache_rows);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(oref, q.size(), stream);
        auto b = d2h<float>(obat, q.size(), stream);
        double max_err = 0.0;
        int bit_diff = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], 4) != 0) ++bit_diff;
            max_err = std::max(max_err, std::fabs(double(a[i]) - double(b[i])));
        }
        if (bit_diff != 0) {
            std::fprintf(stderr, "kv_paged_rows %s mismatch bit_diff=%d max_abs=%.6g\n", label,
                         bit_diff, max_err);
            ok = false;
        } else {
            std::printf("kv_paged_rows %s bitwise max_abs=%.3g PASS\n", label, max_err);
        }
    };
    std::vector<int> flat_positions(35);
    for (int i = 0; i < 35; ++i) flat_positions[static_cast<std::size_t>(i)] = (i * 3 + 1) % 31;
    rows_case("flat", 128, 4, 2, 2, 32, 0, 0, flat_positions);
    rows_case("ring/window", 128, 4, 2, 1, 32, 16, 4, {7, 15, 2});
    return ok;
}

bool test_kv_rot4_attention(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    bool ok = true;
    for (int hd : {128, 256}) {
        const int qh = 8, kvh = 2, tokens = 24, maxctx = 32;
        std::mt19937 rng(7331 + hd);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kv4_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kv4_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kv4_v");
        DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "kv4_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "kv4_vb");
        const std::size_t rot_bytes = ops::ggml::kv_rot4_bytes(maxctx, kvh, hd);
        DeviceBuffer kr = DeviceBuffer::allocate(rot_bytes, "kv4_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(rot_bytes, "kv4_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "kv4_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 4, "kv4_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_rot4(kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h, 0);
        ops::ggml::attention_gqa_rot4_f32(qd.as<float>(), kr.as<std::uint8_t>(),
                                          vr.as<std::uint8_t>(), tokens, 0, maxctx, qh, kvh,
                                          hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_r, q.size(), stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        const double tol = 0.08 + 0.08 * mag;
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "kv_rot4 hd=%d attention mismatch max_abs=%.6g mag=%.6g\n",
                         hd, max_abs, mag);
            ok = false;
        } else {
            std::printf("kv_rot4 hd=%d attention max_abs=%.4g mag=%.4g PASS\n", hd, max_abs,
                        mag);
        }
    }
    // Ring-buffer path: positions wrap in a 16-row ring; sliding-window attention over the
    // last 16 positions must match the flat cache.
    {
        const int hd = 128, qh = 4, kvh = 2, maxctx = 32, ring_rows = 16, ring_tokens = 17;
        const int window = 16;
        std::mt19937 rng(5521);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(ring_tokens) * qh * hd),
            k(std::size_t(ring_tokens) * kvh * hd), v(std::size_t(ring_tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kv4r_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kv4r_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kv4r_v");
        const std::size_t flat_bytes = ops::ggml::kv_rot4_bytes(maxctx, kvh, hd);
        const std::size_t ring_bytes = ops::ggml::kv_rot4_bytes(ring_rows, kvh, hd);
        DeviceBuffer kf = DeviceBuffer::allocate(flat_bytes, "kv4r_kf");
        DeviceBuffer vf = DeviceBuffer::allocate(flat_bytes, "kv4r_vf");
        DeviceBuffer kr = DeviceBuffer::allocate(ring_bytes, "kv4r_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(ring_bytes, "kv4r_vr");
        DeviceBuffer out_f = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "kv4r_of");
        DeviceBuffer out_r = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "kv4r_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        // Append one token per call (as decode does): a ring row may only be overwritten by a
        // later call, never by another token of the same launch.
        for (int t = 0; t < ring_tokens; ++t) {
            const float* kt = kd.as<float>() + std::size_t(t) * kvh * hd;
            const float* vt = vd.as<float>() + std::size_t(t) * kvh * hd;
            ops::ggml::kv_store_rot4(kf.as<std::uint8_t>(), vf.as<std::uint8_t>(), kt, vt, 1,
                                     t, kvh, hd, maxctx, h, 0);
            ops::ggml::kv_store_rot4(kr.as<std::uint8_t>(), vr.as<std::uint8_t>(), kt, vt, 1,
                                     t, kvh, hd, maxctx, h, ring_rows);
        }
        const int last = ring_tokens - 1;
        const float* qlast = qd.as<float>() + std::size_t(last) * qh * hd;
        ops::ggml::attention_gqa_rot4_f32(qlast, kf.as<std::uint8_t>(),
                                          vf.as<std::uint8_t>(), 1, last, maxctx, qh, kvh,
                                          hd, out_f.as<float>(), h, 0.0f, window, 0);
        ops::ggml::attention_gqa_rot4_f32(qlast, kr.as<std::uint8_t>(),
                                          vr.as<std::uint8_t>(), 1, last, maxctx, qh, kvh,
                                          hd, out_r.as<float>(), h, 0.0f, window, ring_rows);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_f, std::size_t(qh) * hd, stream);
        auto b = d2h<float>(out_r, std::size_t(qh) * hd, stream);
        double max_abs = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
        if (max_abs > 1e-5) {
            std::fprintf(stderr, "kv_rot4 ring wrap mismatch max_abs=%.6g\n", max_abs);
            ok = false;
        } else {
            std::printf("kv_rot4 ring wrap max_abs=%.3g PASS\n", max_abs);
        }
    }
    // Rotated 8-bit and hybrid K/V bit widths against BF16 attention.
    const int mode_pairs[5][2] = {{2, 2}, {4, 8}, {8, 4}, {8, 8}, {64, 16}};
    for (const auto& mp : mode_pairs) {
        const int kbits = mp[0], vbits = mp[1];
        const int hd = 256, qh = 8, kvh = 2, tokens = 24, maxctx = 32;
        std::mt19937 rng(9103 + kbits * 10 + vbits);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvrm_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvrm_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvrm_v");
        DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "kvrm_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "kvrm_vb");
        DeviceBuffer kr = DeviceBuffer::allocate(
            ops::ggml::kv_rot_bytes(maxctx, kvh, hd, kbits), "kvrm_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(
            ops::ggml::kv_rot_bytes(maxctx, kvh, hd, vbits), "kvrm_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "kvrm_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 4, "kvrm_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_rot(kbits, vbits, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0);
        ops::ggml::attention_gqa_rot_f32(kbits, vbits, qd.as<float>(),
                                         kr.as<std::uint8_t>(), vr.as<std::uint8_t>(), tokens,
                                         0, maxctx, qh, kvh, hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_r, q.size(), stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        const double tol = (kbits == 2 || vbits == 2)
                               ? (0.5 + 0.5 * mag)
                               : ((kbits == 8 && vbits == 8)
                                      ? (0.01 + 0.01 * mag)
                                      : ((vbits == 8) ? (0.03 + 0.03 * mag)
                                                      : (0.08 + 0.08 * mag)));
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "kv_rot %d/%d mismatch max_abs=%.6g mag=%.6g\n", kbits,
                         vbits, max_abs, mag);
            ok = false;
        } else {
            std::printf("kv_rot %d/%d attention max_abs=%.4g mag=%.4g PASS\n", kbits, vbits,
                        max_abs, mag);
        }
    }
    // Incremental single-token stores with Qwen4 geometry (16 Q / 2 KV heads, D=256), for
    // both ROT4 and ROT8, against the BF16 cache.
    for (int bits : {4, 8}) {
        const int hd = 256, qh = 16, kvh = 2, tokens = 24, maxctx = 32;
        std::mt19937 rng(1777 + bits);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvri_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvri_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvri_v");
        DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "kvri_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "kvri_vb");
        const std::size_t rb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, bits);
        DeviceBuffer kr = DeviceBuffer::allocate(rb, "kvri_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(rb, "kvri_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "kvri_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "kvri_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        for (int t = 0; t < tokens; ++t) {
            ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                     kd.as<float>() + std::size_t(t) * kvh * hd,
                                     vd.as<float>() + std::size_t(t) * kvh * hd, 1, t, kvh,
                                     hd, maxctx, h);
            ops::ggml::kv_store_rot(bits, bits, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                    kd.as<float>() + std::size_t(t) * kvh * hd,
                                    vd.as<float>() + std::size_t(t) * kvh * hd, 1, t, kvh,
                                    hd, maxctx, h, 0);
        }
        const int last = tokens - 1;
        const float* qlast = qd.as<float>() + std::size_t(last) * qh * hd;
        ops::ggml::attention_gqa_f32(qlast, kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), 1, last, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::attention_gqa_rot_f32(bits, bits, qlast, kr.as<std::uint8_t>(),
                                         vr.as<std::uint8_t>(), 1, last, maxctx, qh, kvh,
                                         hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, std::size_t(qh) * hd, stream);
        auto b = d2h<float>(out_r, std::size_t(qh) * hd, stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        const double tol = bits == 8 ? (0.01 + 0.01 * mag) : (0.08 + 0.08 * mag);
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "kv_rot%d incremental mismatch max_abs=%.6g mag=%.6g\n",
                         bits, max_abs, mag);
            ok = false;
        } else {
            std::printf("kv_rot%d incremental qh16 max_abs=%.4g mag=%.4g PASS\n", bits,
                        max_abs, mag);
        }
    }
    // Host-streamed ROT attention: storing batches through a staging cache into host slices
    // and streaming 12-row chunks through the streaming kernels must reproduce the flat ROT
    // attention output exactly (chunk starts are multiples of 4, preserving warp row order).
    const int stream_pairs[5][2] = {{2, 2}, {4, 4}, {4, 8}, {8, 4}, {8, 8}};
    for (const auto& mp : stream_pairs) {
        const int kbits = mp[0], vbits = mp[1];
        const int hd = 128, qh = 8, kvh = 2, tokens = 37, maxctx = 48;
        const int batch = 10, stage_rows = 12;
        std::mt19937 rng(4811 + kbits * 100 + vbits);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        const std::size_t k_blk = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, kbits);
        const std::size_t v_blk = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, vbits);
        const std::size_t stage_k_bytes =
            ops::ggml::kv_rot_bytes(stage_rows, kvh, hd, kbits);
        const std::size_t stage_v_bytes =
            ops::ggml::kv_rot_bytes(stage_rows, kvh, hd, vbits);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvs_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvs_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvs_v");
        DeviceBuffer kr = DeviceBuffer::allocate(k_blk, "kvs_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(v_blk, "kvs_vr");
        DeviceBuffer out_flat = DeviceBuffer::allocate(q.size() * 4, "kvs_of");
        DeviceBuffer sk = DeviceBuffer::allocate(stage_k_bytes, "kvs_sk");
        DeviceBuffer sv = DeviceBuffer::allocate(stage_v_bytes, "kvs_sv");
        const std::size_t state_n = std::size_t(tokens) * qh * 4;
        DeviceBuffer sm = DeviceBuffer::allocate(state_n * 4, "kvs_sm");
        DeviceBuffer sl = DeviceBuffer::allocate(state_n * 4, "kvs_sl");
        DeviceBuffer sa = DeviceBuffer::allocate(state_n * hd * 4, "kvs_sa");
        DeviceBuffer out_stream = DeviceBuffer::allocate(q.size() * 4, "kvs_os");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_rot(kbits, vbits, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx, h,
                                0);
        ops::ggml::attention_gqa_rot_f32(kbits, vbits, qd.as<float>(),
                                         kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                         tokens, 0, maxctx, qh, kvh, hd,
                                         out_flat.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const std::size_t k_data_head = std::size_t(hd) * kbits / 8;
        const std::size_t k_scale_head = std::size_t(hd / 32) * (kbits == 8 ? 4 : 2);
        const std::size_t v_data_head = std::size_t(hd) * vbits / 8;
        const std::size_t v_scale_head = std::size_t(hd / 32) * (vbits == 8 ? 4 : 2);
        const std::size_t k_data_full = std::size_t(maxctx) * kvh * k_data_head;
        const std::size_t v_data_full = std::size_t(maxctx) * kvh * v_data_head;
        const std::size_t stg_k_data = std::size_t(stage_rows) * kvh * k_data_head;
        const std::size_t stg_v_data = std::size_t(stage_rows) * kvh * v_data_head;
        std::vector<std::uint8_t> hk(k_blk), hv(v_blk);
        for (int p = 0; p < tokens; p += batch) {
            const int tb = std::min(batch, tokens - p);
            ops::ggml::kv_store_rot(kbits, vbits, sk.as<std::uint8_t>(),
                                    sv.as<std::uint8_t>(),
                                    kd.as<float>() + std::size_t(p) * kvh * hd,
                                    vd.as<float>() + std::size_t(p) * kvh * hd, tb, 0, kvh,
                                    hd, stage_rows, h, 0);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            auto ks = d2h<std::uint8_t>(sk, stage_k_bytes, stream);
            auto vs = d2h<std::uint8_t>(sv, stage_v_bytes, stream);
            const std::size_t tow = std::size_t(tb) * kvh;
            const std::size_t rh = std::size_t(p) * kvh;
            std::memcpy(hk.data() + rh * k_data_head, ks.data(), tow * k_data_head);
            std::memcpy(hk.data() + k_data_full + rh * k_scale_head,
                        ks.data() + stg_k_data, tow * k_scale_head);
            std::memcpy(hv.data() + rh * v_data_head, vs.data(), tow * v_data_head);
            std::memcpy(hv.data() + v_data_full + rh * v_scale_head,
                        vs.data() + stg_v_data, tow * v_scale_head);
        }
        auto run_stream = [&](int qtok, int qpos0, const float* qdev, float* outdev) {
            for (int s0 = 0; s0 < qpos0 + qtok; s0 += stage_rows) {
                const int nrows = std::min(stage_rows, qpos0 + qtok - s0);
                const std::size_t src = std::size_t(s0) * kvh;
                std::vector<std::uint8_t> kst(stage_k_bytes), vst(stage_v_bytes);
                std::memcpy(kst.data(), hk.data() + src * k_data_head,
                            std::size_t(nrows) * kvh * k_data_head);
                std::memcpy(kst.data() + stg_k_data,
                            hk.data() + k_data_full + src * k_scale_head,
                            std::size_t(nrows) * kvh * k_scale_head);
                std::memcpy(vst.data(), hv.data() + src * v_data_head,
                            std::size_t(nrows) * kvh * v_data_head);
                std::memcpy(vst.data() + stg_v_data,
                            hv.data() + v_data_full + src * v_scale_head,
                            std::size_t(nrows) * kvh * v_scale_head);
                h2d(sk, kst, stream);
                h2d(sv, vst, stream);
                ops::ggml::attention_gqa_rot_stream_chunk_f32(
                    kbits, vbits, qdev, sk.as<std::uint8_t>(), sv.as<std::uint8_t>(),
                    stage_rows, qtok, qpos0, s0, nrows, qh, kvh, hd, sm.as<float>(),
                    sl.as<float>(), sa.as<float>(), s0 == 0, h);
            }
            ops::ggml::attention_gqa_rot_stream_finalize_f32(
                sm.as<float>(), sl.as<float>(), sa.as<float>(), qtok, qh, hd, outdev, h);
        };
        run_stream(tokens, 0, qd.as<float>(), out_stream.as<float>());
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_flat, q.size(), stream);
        auto b = d2h<float>(out_stream, q.size(), stream);
        double max_abs = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
        // Incremental slice at pos0=20 (8 tokens spanning the 12-row chunk boundary at 24).
        const int slice_pos0 = 20, slice_tok = 8;
        DeviceBuffer out_flat_s =
            DeviceBuffer::allocate(std::size_t(slice_tok) * qh * hd * 4, "kvs_ofs");
        DeviceBuffer out_stream_s =
            DeviceBuffer::allocate(std::size_t(slice_tok) * qh * hd * 4, "kvs_oss");
        const float* q_slice = qd.as<float>() + std::size_t(slice_pos0) * qh * hd;
        ops::ggml::attention_gqa_rot_f32(kbits, vbits, q_slice, kr.as<std::uint8_t>(),
                                         vr.as<std::uint8_t>(), slice_tok, slice_pos0, maxctx,
                                         qh, kvh, hd, out_flat_s.as<float>(), h);
        run_stream(slice_tok, slice_pos0, q_slice, out_stream_s.as<float>());
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto as = d2h<float>(out_flat_s, std::size_t(slice_tok) * qh * hd, stream);
        auto bs = d2h<float>(out_stream_s, std::size_t(slice_tok) * qh * hd, stream);
        double slice_abs = 0.0;
        for (std::size_t i = 0; i < as.size(); ++i)
            slice_abs = std::max(slice_abs, std::fabs(double(as[i]) - double(bs[i])));
        if (max_abs != 0.0 || slice_abs != 0.0) {
            std::fprintf(stderr,
                         "kv_rot_stream %d/%d mismatch max_abs=%.6g slice_abs=%.6g\n",
                         kbits, vbits, max_abs, slice_abs);
            ok = false;
        } else {
            std::printf(
                "kv_rot_stream %d/%d chunked host parity max_abs=0 slice_abs=0 PASS\n", kbits,
                vbits);
        }
    }
    return ok;
}

bool test_dense_kv_rot4(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    const int hd = 256, qh = 8, kvh = 2, tokens = 12, maxctx = 16;
    std::mt19937 rng(8819);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto to_bf16 = [](float x) {
        std::uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        if ((u & 0x7f800000u) != 0x7f800000u) {
            const std::uint32_t lsb = (u >> 16) & 1u;
            u += 0x7fffu + lsb;
            u &= 0xffff0000u;
        }
        return static_cast<std::uint16_t>(u >> 16);
    };
    auto from_bf16 = [](std::uint16_t bits) {
        const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    };
    std::vector<std::uint16_t> q(std::size_t(tokens) * qh * hd),
        k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
    for (auto& x : q) x = to_bf16(dist(rng));
    for (auto& x : k) x = to_bf16(dist(rng));
    for (auto& x : v) x = to_bf16(dist(rng));
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 2, "dkv_q");
    DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 2, "dkv_k");
    DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 2, "dkv_v");
    const std::size_t flat_bytes =
        std::size_t(kvh) * maxctx * hd * std::size_t(sizeof(std::uint16_t));
    const std::size_t rot_bytes = ops::qwen35_kv_rot4_bytes(maxctx);
    DeviceBuffer kf = DeviceBuffer::allocate(flat_bytes, "dkv_kf");
    DeviceBuffer vf = DeviceBuffer::allocate(flat_bytes, "dkv_vf");
    DeviceBuffer kr = DeviceBuffer::allocate(rot_bytes, "dkv_kr");
    DeviceBuffer vr = DeviceBuffer::allocate(rot_bytes, "dkv_vr");
    DeviceBuffer out_f = DeviceBuffer::allocate(q.size() * 2, "dkv_of");
    DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 2, "dkv_or");
    h2d(qd, q, stream);
    h2d(kd, k, stream);
    h2d(vd, v, stream);
    ops::append_kv_default(kd.as<std::uint16_t>(), vd.as<std::uint16_t>(), tokens, 0, maxctx,
                           kf.as<std::uint16_t>(), vf.as<std::uint16_t>(), h);
    ops::attention_forward_default(qd.as<std::uint16_t>(), kf.as<std::uint16_t>(),
                                   vf.as<std::uint16_t>(), tokens, 0, maxctx,
                                   out_f.as<std::uint16_t>(), h);
    ops::append_kv_rot4(kd.as<std::uint16_t>(), vd.as<std::uint16_t>(), tokens, 0, maxctx,
                        kr.as<std::uint8_t>(), vr.as<std::uint8_t>(), h);
    ops::attention_forward_rot4(qd.as<std::uint16_t>(), kr.as<std::uint8_t>(),
                                vr.as<std::uint8_t>(), tokens, 0, maxctx,
                                out_r.as<std::uint16_t>(), h);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    auto a = d2h<std::uint16_t>(out_f, q.size(), stream);
    auto b = d2h<std::uint16_t>(out_r, q.size(), stream);
    double max_abs = 0.0, mag = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float fa = from_bf16(a[i]);
        const float fb = from_bf16(b[i]);
        max_abs = std::max(max_abs, std::fabs(double(fa) - double(fb)));
        mag = std::max(mag, std::fabs(double(fa)));
    }
    const double tol = 0.08 + 0.08 * mag;
    if (!(max_abs <= tol)) {
        std::fprintf(stderr, "dense kv_rot4 mismatch max_abs=%.6g mag=%.6g\n", max_abs, mag);
        return false;
    }
    std::printf("dense kv_rot4 attention max_abs=%.4g mag=%.4g PASS\n", max_abs, mag);
    bool ok = true;
    const int mode_pairs[10][2] = {{4, 8}, {8, 4}, {8, 8}, {16, 16}, {32, 16}, {48, 48},
                                   {64, 16}, {96, 16}, {128, 128}, {129, 128}};
    for (const auto& mp : mode_pairs) {
        const int kbits = mp[0], vbits = mp[1];
        DeviceBuffer krm = DeviceBuffer::allocate(
            ops::qwen35_kv_rot_bytes(maxctx, kbits), "dkv_krm");
        DeviceBuffer vrm = DeviceBuffer::allocate(
            ops::qwen35_kv_rot_bytes(maxctx, vbits), "dkv_vrm");
        DeviceBuffer out_m = DeviceBuffer::allocate(q.size() * 2, "dkv_om");
        ops::append_kv_rot(kbits, vbits, kd.as<std::uint16_t>(), vd.as<std::uint16_t>(),
                           tokens, 0, maxctx, krm.as<std::uint8_t>(),
                           vrm.as<std::uint8_t>(), h, qd.as<std::uint16_t>(), qh);
        ops::attention_forward_rot(kbits, vbits, qd.as<std::uint16_t>(),
                                   krm.as<std::uint8_t>(), vrm.as<std::uint8_t>(), tokens, 0,
                                   maxctx, out_m.as<std::uint16_t>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto c = d2h<std::uint16_t>(out_m, q.size(), stream);
        double ma = 0.0, mg = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const float fa = from_bf16(a[i]);
            const float fc = from_bf16(c[i]);
            ma = std::max(ma, std::fabs(double(fa) - double(fc)));
            mg = std::max(mg, std::fabs(double(fa)));
        }
        const double mtol = (kbits == 8 && vbits == 8)
                                ? (0.01 + 0.01 * mg)
                                : ((vbits == 8) ? (0.03 + 0.03 * mg)
                                                : (0.10 + 0.10 * mg));
        if (!(ma <= mtol)) {
            std::fprintf(stderr, "dense kv_rot %d/%d mismatch max_abs=%.6g mag=%.6g\n",
                         kbits, vbits, ma, mg);
            ok = false;
        } else {
            std::printf("dense kv_rot %d/%d attention max_abs=%.4g mag=%.4g PASS\n", kbits,
                        vbits, ma, mg);
        }
    }
    // Dense KVLinC with one completed 128-token group plus a 12-token residual tail.
    {
        const int dhd = 256, dqh = 8, dkvh = 2, dtokens = 140, dmaxctx = 256;
        std::mt19937 rng2(12802);
        std::normal_distribution<float> dist2(0.0f, 0.5f);
        std::vector<std::uint16_t> dq(std::size_t(dtokens) * dqh * dhd),
            dk(std::size_t(dtokens) * dkvh * dhd), dv(std::size_t(dtokens) * dkvh * dhd);
        for (auto& x : dq) x = to_bf16(dist2(rng2));
        for (auto& x : dk) x = to_bf16(dist2(rng2));
        for (auto& x : dv) x = to_bf16(dist2(rng2));
        DeviceBuffer dqd = DeviceBuffer::allocate(dq.size() * 2, "dkvl_q");
        DeviceBuffer dkd = DeviceBuffer::allocate(dk.size() * 2, "dkvl_k");
        DeviceBuffer dvd = DeviceBuffer::allocate(dv.size() * 2, "dkvl_v");
        const std::size_t dflat =
            std::size_t(dkvh) * dmaxctx * dhd * std::size_t(sizeof(std::uint16_t));
        DeviceBuffer dkf = DeviceBuffer::allocate(dflat, "dkvl_kf");
        DeviceBuffer dvf = DeviceBuffer::allocate(dflat, "dkvl_vf");
        const std::size_t drb = ops::qwen35_kv_rot_bytes(dmaxctx, 128);
        DeviceBuffer dkr = DeviceBuffer::allocate(drb, "dkvl_kr");
        DeviceBuffer dvr = DeviceBuffer::allocate(drb, "dkvl_vr");
        DeviceBuffer dob = DeviceBuffer::allocate(dq.size() * 2, "dkvl_ob");
        DeviceBuffer dor = DeviceBuffer::allocate(dq.size() * 2, "dkvl_or");
        h2d(dqd, dq, stream);
        h2d(dkd, dk, stream);
        h2d(dvd, dv, stream);
        ops::append_kv_default(dkd.as<std::uint16_t>(), dvd.as<std::uint16_t>(), dtokens, 0,
                               dmaxctx, dkf.as<std::uint16_t>(), dvf.as<std::uint16_t>(), h);
        ops::attention_forward_default(dqd.as<std::uint16_t>(), dkf.as<std::uint16_t>(),
                                       dvf.as<std::uint16_t>(), dtokens, 0, dmaxctx,
                                       dob.as<std::uint16_t>(), h);
        ops::append_kv_rot(128, 128, dkd.as<std::uint16_t>(), dvd.as<std::uint16_t>(),
                           dtokens, 0, dmaxctx, dkr.as<std::uint8_t>(),
                           dvr.as<std::uint8_t>(), h, nullptr, 0);
        ops::attention_forward_rot(128, 128, dqd.as<std::uint16_t>(),
                                   dkr.as<std::uint8_t>(), dvr.as<std::uint8_t>(), dtokens,
                                   0, dmaxctx, dor.as<std::uint16_t>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto da = d2h<std::uint16_t>(dob, dq.size(), stream);
        auto db = d2h<std::uint16_t>(dor, dq.size(), stream);
        double dma = 0.0, dmg = 0.0;
        for (std::size_t i = 0; i < da.size(); ++i) {
            const float fa = from_bf16(da[i]);
            const float fb = from_bf16(db[i]);
            dma = std::max(dma, std::fabs(double(fa) - double(fb)));
            dmg = std::max(dmg, std::fabs(double(fa)));
        }
        // Dense token-0 decode oracle: causal attention at token 0 equals dequantized V0
        // (kv_head 0) after the inverse H256 epilogue.
        auto dkbuf = d2h<std::uint8_t>(dkr, drb, stream);
        auto dvbuf = d2h<std::uint8_t>(dvr, drb, stream);
        const std::size_t ddata = std::size_t(dmaxctx) * 2u * 64u;
        const std::size_t dscales = (ddata + 3u) & ~std::size_t(3u);
        const std::size_t dtail = (dscales + 2u * 2u * 256u * 4u + 3u) & ~std::size_t(3u);
        auto df16 = [](std::uint16_t bits) -> float {
            return __half2float(*reinterpret_cast<const __half*>(&bits));
        };
        std::vector<float> dv0(256), dvp(256);
        for (int d = 0; d < 256; ++d) {
            const int r = d / 32, lane = d % 32;
            std::uint32_t vw = 0;
            std::memcpy(&vw, dvbuf.data() + std::size_t(2 * r + (lane >> 4)) * 4u, 4);
            const unsigned vc = (vw >> (2 * (lane & 15))) & 3u;
            const std::size_t vsidx = dscales + std::size_t(r / 4) * 4u;
            std::uint16_t vsb = 0, vzb = 0;
            std::memcpy(&vsb, dvbuf.data() + vsidx, 2);
            std::memcpy(&vzb, dvbuf.data() + vsidx + 2, 2);
            dv0[static_cast<std::size_t>(d)] = float(vc) * df16(vsb) + df16(vzb);
        }
        // Inverse normalized H256 (same butterfly order as dense_fwht256).
        auto dfwht = [](std::vector<float>& values) {
            for (int block = 0; block < 8; ++block) {
                const int bb = block * 32;
                for (int stride = 1; stride <= 16; stride <<= 1)
                    for (int base = 0; base < 32; base += 2 * stride)
                        for (int off = 0; off < stride; ++off) {
                            const int lo = bb + base + off, hi = lo + stride;
                            const float aa = values[static_cast<std::size_t>(lo)];
                            const float bb2 = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = aa + bb2;
                            values[static_cast<std::size_t>(hi)] = aa - bb2;
                        }
            }
            for (int span = 1; span < 8; span <<= 1)
                for (int base = 0; base < 8; base += 2 * span)
                    for (int off = 0; off < span; ++off)
                        for (int lane = 0; lane < 32; ++lane) {
                            const int lo = lane + 32 * (base + off);
                            const int hi = lane + 32 * (base + off + span);
                            const float aa = values[static_cast<std::size_t>(lo)];
                            const float bb2 = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = aa + bb2;
                            values[static_cast<std::size_t>(hi)] = aa - bb2;
                        }
            for (float& y : values) y *= 0.0625f;
        };
        dvp = dv0;
        dfwht(dvp);
        double dtype0 = 0.0;
        for (int d = 0; d < 256; ++d) {
            const float got = from_bf16(db[static_cast<std::size_t>(d)]);
            dtype0 = std::max(dtype0, std::fabs(double(got) - double(dvp[static_cast<std::size_t>(d)])));
        }
        const bool layout_ok = drb == 167936u && dtail == 36864u && dtype0 <= 0.02;
        if (!layout_ok || !(dma <= 0.05 + 0.60 * dmg)) {
            std::fprintf(stderr,
                         "dense kvlinc mismatch layout=%d max_abs=%.6g mag=%.6g "
                         "token0=%.4g\n",
                         int(layout_ok), dma, dmg, dtype0);
            ok = false;
        } else {
            std::printf("dense kvlinc attention max_abs=%.4g mag=%.4g layout=%zu "
                        "token0_diff=%.3g PASS\n",
                        dma, dmg, drb, dtype0);
        }
        // Dense KVLinC-QJL (K buffer carries the QJL sketch region).
        const std::size_t drbq = ops::qwen35_kv_rot_bytes(dmaxctx, 129);
        DeviceBuffer dkrq = DeviceBuffer::allocate(drbq, "dkvlq_kr");
        DeviceBuffer dvrq = DeviceBuffer::allocate(drb, "dkvlq_vr");
        DeviceBuffer dorq = DeviceBuffer::allocate(dq.size() * 2, "dkvlq_or");
        ops::append_kv_rot(129, 128, dkd.as<std::uint16_t>(), dvd.as<std::uint16_t>(),
                           dtokens, 0, dmaxctx, dkrq.as<std::uint8_t>(),
                           dvrq.as<std::uint8_t>(), h, nullptr, 0);
        ops::attention_forward_rot(129, 128, dqd.as<std::uint16_t>(),
                                   dkrq.as<std::uint8_t>(), dvrq.as<std::uint8_t>(), dtokens,
                                   0, dmaxctx, dorq.as<std::uint16_t>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto dbq = d2h<std::uint16_t>(dorq, dq.size(), stream);
        double dmaq = 0.0;
        for (std::size_t i = 0; i < da.size(); ++i)
            dmaq = std::max(dmaq,
                            std::fabs(double(from_bf16(da[i])) - double(from_bf16(dbq[i]))));
        const bool qlayout_ok = drbq == 186368u;
        if (!qlayout_ok || !(dmaq <= 0.05 + 0.60 * dmg)) {
            std::fprintf(stderr,
                         "dense kvlinc-qjl mismatch layout=%d max_abs=%.6g mag=%.6g\n",
                         int(qlayout_ok), dmaq, dmg);
            ok = false;
        } else {
            std::printf("dense kvlinc-qjl attention max_abs=%.4g mag=%.4g layout=%zu PASS\n",
                        dmaq, dmg, drbq);
        }
    }
    return ok;
}

bool test_ds41_select() {
    // Candidate blocks: last block pinned, then highest block maximum, lower block on ties.
    {
        std::vector<float> row(24, 0.0f);
        for (int j = 0; j < 8; ++j) row[j] = 1.0f;         // block 0 max 1
        for (int j = 8; j < 16; ++j) row[j] = 5.0f;        // block 1 max 5
        for (int j = 16; j < 20; ++j) row[j] = 3.0f;       // block 2 (last) pinned
        std::uint32_t mask = 0xFFFFFFFFu;
        ds41_select::select_candidates(row.data(), 20, 8, 2, &mask, 1);
        if (mask != ((1u << 1) | (1u << 2))) {
            std::fprintf(stderr, "ds41 select_candidates select mismatch: 0x%x\n", mask);
            return false;
        }
        // Ties: block 0 and block 1 equal maxima; keep 2 chooses block 0 + pinned last.
        for (int j = 8; j < 16; ++j) row[j] = 1.0f;
        ds41_select::select_candidates(row.data(), 20, 8, 2, &mask, 1);
        if (mask != ((1u << 0) | (1u << 2))) {
            std::fprintf(stderr, "ds41 select_candidates tie mismatch: 0x%x\n", mask);
            return false;
        }
        // Blocks fewer than keep: every finite block plus the pinned last one.
        ds41_select::select_candidates(row.data(), 20, 8, 8, &mask, 1);
        if (mask != 0x7u) {
            std::fprintf(stderr, "ds41 select_candidates all mismatch: 0x%x\n", mask);
            return false;
        }
    }
    // Top-k: finite selectable scores only, masked blocks skipped, ties lower position first,
    // output positions sorted ascending, -1 past the count.
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float row[10] = {1.0f, -inf, 3.0f, 3.0f, 2.0f, -inf, nan, 4.0f, 0.5f, 9.0f};
        std::int32_t out[5] = {};
        const int n = ds41_select::select_topk(row, 7, 5, nullptr, 8, out);
        // visible 0..6: selectable 0(1),2(3),3(3),4(2); 1(inf),5(-inf),6(nan) skipped.
        if (n != 4 || out[0] != 0 || out[1] != 2 || out[2] != 3 || out[3] != 4 || out[4] != -1) {
            std::fprintf(stderr, "ds41 select_topk filter mismatch n=%d out=%d,%d,%d,%d,%d\n", n,
                         out[0], out[1], out[2], out[3], out[4]);
            return false;
        }
        // Top 2 by score: position 3 (3.0, lower index tens are 2,3 tie -> 2 then 3; 2 > 0)
        // Actually scores 2 and 3 tie at 3.0 and beat 0(1.0)/4(2.0): choose 2 and 3.
        std::uint32_t mask = 0;
        std::vector<float> row2(10, 1.0f);
        for (int j = 0; j < 8; ++j) row2[j] = float(j); // block 0 max 7
        for (int j = 8; j < 10; ++j) row2[j] = 0.0f;  // block 1 max 0
        ds41_select::select_candidates(row2.data(), 10, 8, 1, &mask, 1);
        // keep 1 with last block pinned => only block 1 selected.
        if (mask != (1u << 1)) {
            std::fprintf(stderr, "ds41 select_candidates pinned mismatch: 0x%x\n", mask);
            return false;
        }
        std::int32_t out2[3] = {};
        const int n2 = ds41_select::select_topk(row2.data(), 10, 3, &mask, 8, out2);
        if (n2 != 2 || out2[0] != 8 || out2[1] != 9 || out2[2] != -1) {
            std::fprintf(stderr, "ds41 select_topk masked mismatch n=%d out=%d,%d,%d\n", n2,
                         out2[0], out2[1], out2[2]);
            return false;
        }
        // Ties and count limit with k < selectable count.
        const float row3[5] = {2.0f, 2.0f, 2.0f, 1.0f, 5.0f};
        std::int32_t out3[2] = {};
        const int n3 = ds41_select::select_topk(row3, 5, 2, nullptr, 8, out3);
        if (n3 != 2 || out3[0] != 0 || out3[1] != 4) {
            std::fprintf(stderr, "ds41 select_topk tie mismatch n=%d out=%d,%d\n", n3, out3[0],
                         out3[1]);
            return false;
        }
    }
    std::printf("ds41_select: candidate mask and top-k PASS\n");
    return true;
}

void decode_tq1_block_host(const std::uint8_t* blk, float* y) {
    const float d = __half2float(*reinterpret_cast<const __half*>(blk + 52));
    static const int pow3[5] = {1, 3, 9, 27, 81};
    int out = 0;
    for (int j = 0; j < 32; j += 32)
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 32; ++m) {
                const std::uint8_t q = std::uint8_t(blk[j + m] * pow3[n]);
                const int xi = (int(q) * 3) >> 8;
                y[out++] = float(xi - 1) * d;
            }
    for (int j = 32; j < 48; j += 16)
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 16; ++m) {
                const std::uint8_t q = std::uint8_t(blk[j + m] * pow3[n]);
                const int xi = (int(q) * 3) >> 8;
                y[out++] = float(xi - 1) * d;
            }
    for (int n = 0; n < 4; ++n)
        for (int j = 0; j < 4; ++j) {
            const std::uint8_t q = std::uint8_t(blk[48 + j] * pow3[n]);
            const int xi = (int(q) * 3) >> 8;
            y[out++] = float(xi - 1) * d;
        }
}
void decode_tq2_block_host(const std::uint8_t* blk, float* y) {
    const float d = __half2float(*reinterpret_cast<const __half*>(blk + 64));
    int out = 0;
    for (int j = 0; j < 64; j += 32)
        for (int l = 0; l < 4; ++l)
            for (int m = 0; m < 32; ++m) {
                const int q = (blk[j + m] >> (2 * l)) & 3;
                y[out++] = float(q - 1) * d;
            }
}
void decode_tq1_row_host(const std::uint8_t* src, int k, std::vector<float>& out) {
    out.resize(k);
    for (int b = 0; b < k / 256; ++b) decode_tq1_block_host(src + b * 54, out.data() + b * 256);
}
void decode_tq2_row_host(const std::uint8_t* src, int k, std::vector<float>& out) {
    out.resize(k);
    for (int b = 0; b < k / 256; ++b) decode_tq2_block_host(src + b * 66, out.data() + b * 256);
}

void decode_q2_0_row_host(const std::uint8_t* src, int k, int block_elems, int block_bytes,
                          std::uint32_t type, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(k));
    const int blocks = k / block_elems;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = src + std::size_t(b) * block_bytes;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk + (type == 143 ? 26 : 0)));
        for (int j = 0; j < block_elems; ++j) {
            float v = 0.0f;
            if (type == 143) {
                unsigned q = 0;
                int t = 0;
                if (j < 80) { t = j / 16; q = blk[j - t * 16]; }
                else if (j < 120) { const int jj = j - 80; t = jj / 8; q = blk[16 + jj - t * 8]; }
                else { const int jj = j - 120; t = jj / 2; q = blk[24 + (jj - t * 2)]; }
                static const unsigned pow3[5] = {1, 3, 9, 27, 81};
                const unsigned rem = (q * pow3[t]) & 0xFFu;
                const int digit = int((rem * 3u) >> 8);
                v = float(digit - 1) * d;
            } else {
                const int q = (int(blk[2 + (j >> 2)]) >> (2 * (j & 3))) & 3;
                v = float(q - 1) * d;
            }
            out[std::size_t(b) * block_elems + j] = v;
        }
    }
}

// Q2_0 (42, 64-value blocks), PQ2_0 (142, 128), PTQ1_0 (143, 128): independent host oracle
// against the decode matmul and row dequant.
bool test_q2_0_codecs(Device& device, Stream& stream) {
    (void)device;
    const int rows = 8, k = 512;
    std::mt19937 rng(7721);
    bool ok = true;
    for (int variant = 0; variant < 3; ++variant) {
        const std::uint32_t type = variant == 0 ? 42u : variant == 1 ? 142u : 143u;
        const int block_elems = variant == 0 ? 64 : 128;
        const int block_bytes = variant == 0 ? 18 : variant == 1 ? 34 : 28;
        const int blocks = k / block_elems;
        const std::size_t row_bytes = std::size_t(blocks) * block_bytes;
        std::vector<std::uint8_t> packed(row_bytes * rows);
        for (auto& b : packed) b = static_cast<std::uint8_t>(rng());
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) {
                std::uint8_t* blk = packed.data() + std::size_t(r) * row_bytes +
                                    std::size_t(b) * block_bytes;
                const float dv = 0.01f + 0.001f * float(rng() % 90);
                const __half h = __float2half(dv);
                std::memcpy(blk + (type == 143 ? 26 : 0), &h, 2);
            }
        std::vector<std::vector<float>> wrows(rows);
        for (int r = 0; r < rows; ++r)
            decode_q2_0_row_host(packed.data() + std::size_t(r) * row_bytes, k, block_elems,
                                 block_bytes, type, wrows[r]);
        DeviceBuffer wd = DeviceBuffer::allocate(packed.size(), "q2_w");
        h2d(wd, packed, stream);
        DeviceBuffer dd = DeviceBuffer::allocate(std::size_t(rows) * k * 4, "q2_d");
        ops::ggml::dequant_rows_f32(type, wd.data(), rows, k, dd.as<float>(), stream.handle());
        NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
        auto got_d = d2h<float>(dd, std::size_t(rows) * k, stream);
        double derr = 0.0;
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < k; ++d)
                derr = std::max(derr, std::fabs(double(got_d[std::size_t(r) * k + d]) -
                                               double(wrows[r][d])));
        if (derr > 1e-6) {
            std::fprintf(stderr, "small-block type=%u dequant max_abs=%.6g\n", type, derr);
            ok = false;
        }
        for (int T : {1, 3, 8, 13, 33, 64}) {
            std::vector<float> x(std::size_t(T) * k);
            std::normal_distribution<float> xd(0.0f, 0.5f);
            for (auto& v : x) v = xd(rng);
            DeviceBuffer xd_ = DeviceBuffer::allocate(x.size() * 4, "q2_x");
            h2d(xd_, x, stream);
            DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(T) * rows * 4, "q2_y");
            ops::ggml::matmul_f32(type, wd.data(), rows, k, xd_.as<float>(), T, rows,
                                  yd.as<float>(), stream.handle(), nullptr);
            NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
            auto got = d2h<float>(yd, std::size_t(T) * rows, stream);
            double max_err = 0.0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < rows; ++r) {
                    double ref = 0.0;
                    for (int d = 0; d < k; ++d)
                        ref += double(x[std::size_t(t) * k + d]) * double(wrows[r][d]);
                    max_err = std::max(max_err,
                                       std::fabs(double(got[std::size_t(t) * rows + r]) - ref));
                }
            const bool pass = max_err < 2e-3;
            if (!pass) ok = false;
            std::printf("small-block type=%u T=%d max_abs=%.4g %s\n", type, T, max_err,
                        pass ? "PASS" : "FAIL");
        }
    }
    return ok;
}

float rocmfpx_scale_half_host(std::uint8_t e) {
    if (e > 0x7eu) return 0.0f;
    const int exp = e >> 3;
    const int mant = e & 7;
    if (exp == 0) return float(mant) / 1024.0f;
    return float(8 + mant) * std::ldexp(1.0f, exp - 11);
}

int rocmfp4_code_host(unsigned q) {
    const int m = int(q & 7u);
    const int mag = m <= 4 ? m : 2 * m - 4;
    return (q & 8u) ? -mag : mag;
}

int rocmfpx_fp6_code_host(unsigned code) {
    const int mag = int(code & 31u);
    return (code & 32u) ? -(mag == 0 ? 32 : mag) : mag;
}

int rocmfpx_fp3_code_host(unsigned code) {
    const int mag[4] = {0, 1, 2, 4};
    const int v = mag[code & 3u];
    return (code & 4u) ? -v : v;
}

void decode_rocmfpx_row_host(std::uint32_t type, const std::uint8_t* src, int k,
                             std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(k));
    const int block_bytes = type == 100 ? 18 : type == 101 ? 17 : type == 102 ? 26 :
                            type == 103 ? 33 : type == 104 ? 14 : type == 107 ? 10 : 17;
    const int blocks = k / 32;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = src + std::size_t(b) * block_bytes;
        for (int j = 0; j < 32; ++j) {
            float v = 0.0f;
            if (type == 100 || type == 101 || type == 108) {
                const unsigned byte = blk[j & 15];
                const unsigned nib = j < 16 ? (byte & 15u) : (byte >> 4);
                const unsigned e = type == 100 ? blk[16 + (j >= 16 ? 1 : 0)] : blk[16];
                if (type == 108) {
                    const int code = (nib & 8u) ? int(nib) - 16 : int(nib);
                    v = float(code) * rocmfpx_scale_half_host(e);
                } else {
                    v = float(rocmfp4_code_host(nib)) * rocmfpx_scale_half_host(e);
                }
            } else if (type == 102) {
                const int group = j >> 2, lane = j & 3;
                const std::uint8_t* g = blk + group * 3;
                unsigned c = 0;
                if (lane == 0) c = g[0] & 63u;
                else if (lane == 1) c = ((g[0] >> 6) & 3u) | ((g[1] & 15u) << 2);
                else if (lane == 2) c = ((g[1] >> 4) & 15u) | ((g[2] & 3u) << 4);
                else c = (g[2] >> 2) & 63u;
                const unsigned e = blk[24 + (j >= 16 ? 1 : 0)];
                v = float(rocmfpx_fp6_code_host(c)) * rocmfpx_scale_half_host(e);
            } else if (type == 103) {
                v = float(int(static_cast<std::int8_t>(blk[j]))) *
                    rocmfpx_scale_half_host(blk[32]);
            } else if (type == 104) {
                const int group = j >> 3, lane = j & 7;
                const std::uint8_t* g = blk + group * 3;
                unsigned c = 0;
                if (lane == 0) c = g[0] & 7u;
                else if (lane == 1) c = (g[0] >> 3) & 7u;
                else if (lane == 2) c = ((g[0] >> 6) & 3u) | ((g[1] & 1u) << 2);
                else if (lane == 3) c = (g[1] >> 1) & 7u;
                else if (lane == 4) c = (g[1] >> 4) & 7u;
                else if (lane == 5) c = ((g[1] >> 7) & 1u) | ((g[2] & 3u) << 1);
                else if (lane == 6) c = (g[2] >> 2) & 7u;
                else c = (g[2] >> 5) & 7u;
                const unsigned e = blk[12 + (j >= 16 ? 1 : 0)];
                v = float(rocmfpx_fp3_code_host(c)) * rocmfpx_scale_half_host(e);
            } else { // type 107 FP2
                const int half = j >> 4, jj = j & 15;
                const unsigned byte = blk[half * 4 + (jj >> 2)];
                const unsigned code = (byte >> (2 * (jj & 3))) & 3u;
                const int values[4] = {-4, -1, 1, 4};
                v = float(values[code]) * rocmfpx_scale_half_host(blk[8 + half]);
            }
            out[std::size_t(b) * 32 + j] = v;
        }
    }
}

bool test_rocmfpx_codecs(Device& device, Stream& stream) {
    (void)device;
    struct Spec { std::uint32_t type; int block_bytes; };
    const Spec specs[] = {{100, 18}, {101, 17}, {102, 26}, {103, 33},
                          {104, 14}, {107, 10}, {108, 17}};
    const int rows = 8, k = 512;
    std::mt19937 rng(60617);
    bool ok = true;
    for (const Spec& sp : specs) {
        const int blocks = k / 32;
        const std::size_t row_bytes = std::size_t(blocks) * sp.block_bytes;
        std::vector<std::uint8_t> packed(row_bytes * rows);
        for (auto& b : packed) b = static_cast<std::uint8_t>(rng());
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) {
                std::uint8_t* blk = packed.data() + std::size_t(r) * row_bytes +
                                    std::size_t(b) * sp.block_bytes;
                auto set_e = [&](int off) {
                    blk[off] = static_cast<std::uint8_t>(1 + rng() % 64);
                };
                if (sp.type == 100) { set_e(16); set_e(17); }
                else if (sp.type == 102) { set_e(24); set_e(25); }
                else if (sp.type == 104) { set_e(12); set_e(13); }
                else if (sp.type == 107) { set_e(8); set_e(9); }
                else if (sp.type == 103) { set_e(32); }
                else { set_e(16); }
            }
        std::vector<std::vector<float>> wrows(rows);
        for (int r = 0; r < rows; ++r)
            decode_rocmfpx_row_host(sp.type, packed.data() + std::size_t(r) * row_bytes, k,
                                    wrows[r]);
        DeviceBuffer wd = DeviceBuffer::allocate(packed.size(), "rocm_w");
        h2d(wd, packed, stream);
        DeviceBuffer dd = DeviceBuffer::allocate(std::size_t(rows) * k * 4, "rocm_d");
        ops::ggml::dequant_rows_f32(sp.type, wd.data(), rows, k, dd.as<float>(), stream.handle());
        NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
        auto got_d = d2h<float>(dd, std::size_t(rows) * k, stream);
        double derr = 0.0;
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < k; ++d)
                derr = std::max(derr, std::fabs(double(got_d[std::size_t(r) * k + d]) -
                                               double(wrows[r][d])));
        if (derr > 1e-5) {
            std::fprintf(stderr, "rocmfpx type=%u dequant max_abs=%.6g\n", sp.type, derr);
            ok = false;
        }
        for (int T : {1, 3, 8, 13, 33, 64}) {
            std::vector<float> x(std::size_t(T) * k);
            std::normal_distribution<float> xd(0.0f, 0.5f);
            for (auto& v : x) v = xd(rng);
            DeviceBuffer xd_ = DeviceBuffer::allocate(x.size() * 4, "rocm_x");
            h2d(xd_, x, stream);
            DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(T) * rows * 4, "rocm_y");
            ops::ggml::matmul_f32(sp.type, wd.data(), rows, k, xd_.as<float>(), T, rows,
                                  yd.as<float>(), stream.handle(), nullptr);
            NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
            auto got = d2h<float>(yd, std::size_t(T) * rows, stream);
            double max_abs = 0.0, max_rel = 0.0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < rows; ++r) {
                    double ref = 0.0;
                    for (int d = 0; d < k; ++d)
                        ref += double(x[std::size_t(t) * k + d]) * double(wrows[r][d]);
                    const double diff = std::fabs(double(got[std::size_t(t) * rows + r]) - ref);
                    max_abs = std::max(max_abs, diff);
                    max_rel = std::max(max_rel, diff / std::max(1.0, std::fabs(ref)));
                }
            const bool pass = max_rel < 2e-3;
            if (!pass) ok = false;
            std::printf("rocmfpx type=%u T=%d max_abs=%.4g max_rel=%.3g %s\n", sp.type, T,
                        max_abs, max_rel, pass ? "PASS" : "FAIL");
        }
    }
    return ok;
}

bool test_tq_codecs(Device& device, Stream& stream) {
    (void)device;
    std::mt19937 rng(31337);
    const std::uint32_t types[2] = {34u, 35u};
    bool ok = true;
    struct Shape { int rows, k; };
    const Shape shapes[2] = {{8, 512}, {2048, 512}};
    for (const Shape& shape : shapes) {
        const int rows = shape.rows, k = shape.k;
        for (std::uint32_t type : types) {
            const int bs = type == 34u ? 54 : 66;
            std::vector<std::uint8_t> packed(std::size_t(rows) * (k / 256) * bs);
            for (int r = 0; r < rows; ++r)
                for (int b = 0; b < k / 256; ++b) {
                    std::uint8_t* blk = packed.data() + (std::size_t(r) * (k / 256) + b) * bs;
                    for (int i = 0; i < bs - 2; ++i) blk[i] = static_cast<std::uint8_t>(rng());
                    // finite small scale (0.01..0.2) as FP16
                    const float dv = 0.01f + 0.001f * float(rng() % 190);
                    *reinterpret_cast<__half*>(blk + bs - 2) = __float2half(dv);
                }
            std::vector<std::vector<float>> wrows(rows);
            for (int r = 0; r < rows; ++r) {
                const std::uint8_t* row = packed.data() + std::size_t(r) * (k / 256) * bs;
                if (type == 34u) decode_tq1_row_host(row, k, wrows[r]);
                else decode_tq2_row_host(row, k, wrows[r]);
            }
            DeviceBuffer wd = DeviceBuffer::allocate(packed.size(), "tq_w");
            h2d(wd, packed, stream);
            const int ts[7] = {1, 3, 8, 13, 32, 36, 64};
            for (int T : ts) {
                std::vector<float> x(std::size_t(T) * k);
                std::normal_distribution<float> xd(0.0f, 0.5f);
                for (auto& v : x) v = xd(rng);
                DeviceBuffer xd_ = DeviceBuffer::allocate(x.size() * 4, "tq_x");
                h2d(xd_, x, stream);
                DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(T) * rows * 4, "tq_y");
                ops::ggml::matmul_f32(type, wd.data(), rows, k, xd_.as<float>(), T, rows,
                                      yd.as<float>(), stream.handle(), nullptr);
                NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
                auto got = d2h<float>(yd, std::size_t(T) * rows, stream);
                double max_err = 0.0;
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < rows; ++r) {
                        double ref = 0.0;
                        for (int d = 0; d < k; ++d)
                            ref += double(x[std::size_t(t) * k + d]) * double(wrows[r][d]);
                        max_err = std::max(max_err, std::fabs(double(got[std::size_t(t) * rows + r]) - ref));
                    }
                const bool pass = max_err < 2e-3;
                if (!pass) ok = false;
                std::printf("tq%u rows=%d T=%d max_abs=%.4g %s\n", type, rows, T, max_err,
                            pass ? "PASS" : "FAIL");
            }
        }
    }
    return ok;
}

bool test_qwen4_state_ops(Device& device, Stream& stream) {
    std::mt19937 rng(77123);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    const auto h = stream.handle();
    // GDN conv: one T=3 call vs three T=1 calls.
    {
        const int channels = 512, stride = 640, tokens = 3;
        std::vector<float> qkv[2], st[2];
        qkv[0].resize(std::size_t(tokens) * stride);
        for (auto& v : qkv[0]) v = dist(rng);
        qkv[1] = qkv[0];
        st[0].resize(std::size_t(3) * channels);
        for (auto& v : st[0]) v = dist(rng);
        st[1] = st[0];
        std::vector<float> w(std::size_t(channels) * 4);
        for (auto& v : w) v = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(qkv[0].size() * 4, "gdnc_q");
        DeviceBuffer st0 = DeviceBuffer::allocate(st[0].size() * 4, "gdnc_s0");
        DeviceBuffer st1 = DeviceBuffer::allocate(st[0].size() * 4, "gdnc_s1");
        DeviceBuffer wd = DeviceBuffer::allocate(w.size() * 4, "gdnc_w");
        h2d(wd, w, stream);
        h2d(st0, st[0], stream);
        h2d(st1, st[0], stream);
        // Reference: sequential single-token calls.
        for (int t = 0; t < tokens; ++t) {
            h2d(qd, std::vector<float>(qkv[1].begin() + std::size_t(t) * stride,
                                       qkv[1].begin() + std::size_t(t + 1) * stride),
                stream);
            ops::qwen4::gdn_conv_silu_f32(qd.as<float>(), wd.as<float>(), st1.as<float>(), 1,
                                          channels, stride, h);
            auto row = d2h<float>(qd, std::size_t(stride), stream);
            std::copy(row.begin(), row.begin() + stride, qkv[1].begin() + std::size_t(t) * stride);
        }
        h2d(qd, qkv[0], stream);
        ops::qwen4::gdn_conv_silu_f32(qd.as<float>(), wd.as<float>(), st0.as<float>(), tokens,
                                      channels, stride, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto qout = d2h<float>(qd, std::size_t(tokens) * stride, stream);
        auto s0 = d2h<float>(st0, st[0].size(), stream);
        auto s1 = d2h<float>(st1, st[0].size(), stream);
        double max_err = 0.0;
        const std::size_t check = std::size_t(tokens) * stride;
        for (std::size_t i = 0; i < check; i += stride) {
            // q columns [0,channels) are transformed; z columns untouched.
            for (int c = 0; c < stride; ++c) {
                const double ref = c < channels ? qkv[1][i + c] : qkv[0][i + c];
                max_err = std::max(max_err, std::fabs(double(qout[i + c]) - ref));
            }
        }
        for (std::size_t i = 0; i < s0.size(); ++i)
            max_err = std::max(max_err, std::fabs(double(s0[i]) - double(s1[i])));
        if (max_err > 1e-5) {
            std::fprintf(stderr, "qwen4 gdn_conv multi-token mismatch max_abs=%.6g\n", max_err);
            return false;
        }
        std::printf("qwen4 gdn_conv multi-token max_abs=%.3g PASS\n", max_err);
    }
    // GDN recurrence: one T=3 call vs three T=1 calls.
    {
        const int vh = 2, kh = 1, hd = 128, tokens = 3;
        const int gdn_k = kh * hd, gdn_v = vh * hd;
        const int stride = 2 * gdn_k + 2 * gdn_v;
        std::vector<float> qkv0(std::size_t(tokens) * stride), qkv1;
        for (auto& v : qkv0) v = dist(rng) * 0.2f;
        qkv1 = qkv0;
        std::vector<float> state0(std::size_t(vh) * hd * hd), state1;
        for (auto& v : state0) v = dist(rng) * 0.2f;
        state1 = state0;
        std::vector<float> beta(std::size_t(tokens) * vh), gg(std::size_t(tokens) * vh);
        for (auto& v : beta) v = 0.1f + std::fabs(dist(rng));
        for (auto& v : gg) v = -0.5f - std::fabs(dist(rng));
        DeviceBuffer qd = DeviceBuffer::allocate(qkv0.size() * 4, "gdnr_q");
        DeviceBuffer s0 = DeviceBuffer::allocate(state0.size() * 4, "gdnr_s0");
        DeviceBuffer s1 = DeviceBuffer::allocate(state0.size() * 4, "gdnr_s1");
        DeviceBuffer bd = DeviceBuffer::allocate(beta.size() * 4, "gdnr_b");
        DeviceBuffer gd = DeviceBuffer::allocate(gg.size() * 4, "gdnr_g");
        DeviceBuffer o0 = DeviceBuffer::allocate(std::size_t(tokens) * gdn_v * 4, "gdnr_o0");
        DeviceBuffer o1 = DeviceBuffer::allocate(std::size_t(tokens) * gdn_v * 4, "gdnr_o1");
        h2d(bd, beta, stream);
        h2d(gd, gg, stream);
        h2d(s0, state0, stream);
        h2d(s1, state0, stream);
        std::vector<float> oseq(std::size_t(tokens) * gdn_v);
        for (int t = 0; t < tokens; ++t) {
            h2d(qd, std::vector<float>(qkv0.begin() + std::size_t(t) * stride,
                                       qkv0.begin() + std::size_t(t + 1) * stride),
                stream);
            ops::qwen4::gdn_recurrent_f32(qd.as<float>(), s1.as<float>(), o1.as<float>(), 1, vh, kh,
                                          hd, 0, gdn_k, 2 * gdn_k, stride,
                                          bd.as<float>() + std::size_t(t) * vh,
                                          gd.as<float>() + std::size_t(t) * vh, h);
            auto row = d2h<float>(o1, std::size_t(gdn_v), stream);
            std::copy(row.begin(), row.end(), oseq.begin() + std::size_t(t) * gdn_v);
        }
        h2d(qd, qkv0, stream);
        ops::qwen4::gdn_recurrent_f32(qd.as<float>(), s0.as<float>(), o0.as<float>(), tokens, vh,
                                      kh, hd, 0, gdn_k, 2 * gdn_k, stride, bd.as<float>(),
                                      gd.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto ob = d2h<float>(o0, std::size_t(tokens) * gdn_v, stream);
        auto ss0 = d2h<float>(s0, state0.size(), stream);
        auto ss1 = d2h<float>(s1, state0.size(), stream);
        double max_o = 0.0, max_s = 0.0;
        for (std::size_t i = 0; i < ob.size(); ++i)
            max_o = std::max(max_o, std::fabs(double(ob[i]) - double(oseq[i])));
        for (std::size_t i = 0; i < ss0.size(); ++i)
            max_s = std::max(max_s, std::fabs(double(ss0[i]) - double(ss1[i])));
        if (max_o > 1e-4 || max_s > 1e-4) {
            std::fprintf(stderr,
                         "qwen4 gdn_recurrent multi-token mismatch out=%.6g state=%.6g\n", max_o,
                         max_s);
            return false;
        }
        std::printf("qwen4 gdn_recurrent multi-token out=%.3g state=%.3g PASS\n", max_o, max_s);
    }
    // PLE conv: T=3 vs 3 x T=1.
    {
        const int channels = 640, tokens = 3;
        std::vector<float> n(std::size_t(tokens) * channels);
        for (auto& v : n) v = dist(rng);
        std::vector<float> hist0(std::size_t(9) * channels), hist1;
        for (auto& v : hist0) v = dist(rng);
        hist1 = hist0;
        std::vector<float> w(std::size_t(channels) * 4);
        for (auto& v : w) v = dist(rng);
        DeviceBuffer nd = DeviceBuffer::allocate(n.size() * 4, "plec_n");
        DeviceBuffer h0 = DeviceBuffer::allocate(hist0.size() * 4, "plec_h0");
        DeviceBuffer h1 = DeviceBuffer::allocate(hist0.size() * 4, "plec_h1");
        DeviceBuffer wd = DeviceBuffer::allocate(w.size() * 4, "plec_w");
        DeviceBuffer o = DeviceBuffer::allocate(std::size_t(channels) * 4, "plec_o");
        h2d(wd, w, stream);
        h2d(h0, hist0, stream);
        h2d(h1, hist0, stream);
        std::vector<float> oseq(std::size_t(tokens) * channels);
        for (int t = 0; t < tokens; ++t) {
            h2d(nd, std::vector<float>(n.begin() + std::size_t(t) * channels,
                                       n.begin() + std::size_t(t + 1) * channels),
                stream);
            ops::qwen4::ple_conv_f32(h1.as<float>(), nd.as<float>(), wd.as<float>(), 1, channels,
                                     o.as<float>(), h);
            auto row = d2h<float>(o, channels, stream);
            std::copy(row.begin(), row.end(), oseq.begin() + std::size_t(t) * channels);
        }
        h2d(nd, n, stream);
        DeviceBuffer ob = DeviceBuffer::allocate(std::size_t(tokens) * channels * 4, "plec_ob");
        ops::qwen4::ple_conv_f32(h0.as<float>(), nd.as<float>(), wd.as<float>(), tokens, channels,
                                 ob.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(ob, std::size_t(tokens) * channels, stream);
        auto hb = d2h<float>(h0, hist0.size(), stream);
        auto hs = d2h<float>(h1, hist0.size(), stream);
        double max_err = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::fabs(double(got[i]) - double(oseq[i])));
        for (std::size_t i = 0; i < hb.size(); ++i)
            max_err = std::max(max_err, std::fabs(double(hb[i]) - double(hs[i])));
        if (max_err > 1e-5) {
            std::fprintf(stderr, "qwen4 ple_conv multi-token mismatch max_abs=%.6g\n", max_err);
            return false;
        }
        std::printf("qwen4 ple_conv multi-token max_abs=%.3g PASS\n", max_err);
    }
    // Batched one-token PLE conv across independent sequences vs per-row calls (crosses 32-row
    // launch chunk boundary).
    {
        const int rows = 35, channels = 640;
        std::vector<std::vector<float>> h0(rows);
        for (int r = 0; r < rows; ++r) {
            h0[r].resize(std::size_t(9) * channels);
            for (auto& v : h0[r]) v = dist(rng);
        }
        std::vector<float> n(std::size_t(rows) * channels);
        for (auto& v : n) v = dist(rng);
        std::vector<float> w(std::size_t(channels) * 4);
        for (auto& v : w) v = dist(rng);
        DeviceBuffer nd = DeviceBuffer::allocate(n.size() * 4, "pleb_n");
        DeviceBuffer wd = DeviceBuffer::allocate(w.size() * 4, "pleb_w");
        DeviceBuffer oref = DeviceBuffer::allocate(n.size() * 4, "pleb_oref");
        DeviceBuffer obat = DeviceBuffer::allocate(n.size() * 4, "pleb_obat");
        std::vector<DeviceBuffer> href(rows), hbat(rows);
        for (int r = 0; r < rows; ++r) {
            href[r] = DeviceBuffer::allocate(h0[r].size() * 4, "pleb_href");
            hbat[r] = DeviceBuffer::allocate(h0[r].size() * 4, "pleb_hbat");
            h2d(href[r], h0[r], stream);
            h2d(hbat[r], h0[r], stream);
        }
        h2d(nd, n, stream);
        h2d(wd, w, stream);
        for (int r = 0; r < rows; ++r)
            ops::qwen4::ple_conv_f32(
                href[r].as<float>(), nd.as<float>() + std::size_t(r) * channels, wd.as<float>(),
                1, channels, oref.as<float>() + std::size_t(r) * channels, h);
        std::vector<float*> hptrs(rows);
        for (int r = 0; r < rows; ++r) hptrs[r] = hbat[r].as<float>();
        ops::qwen4::ple_conv_batch_f32(hptrs.data(), nd.as<float>(), wd.as<float>(), rows,
                                       channels, obat.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto oref_h = d2h<float>(oref, n.size(), stream);
        auto obat_h = d2h<float>(obat, n.size(), stream);
        double max_err = 0.0;
        for (std::size_t i = 0; i < oref_h.size(); ++i)
            max_err = std::max(max_err, std::fabs(double(oref_h[i]) - double(obat_h[i])));
        for (int r = 0; r < rows; ++r) {
            auto hr = d2h<float>(href[r], h0[r].size(), stream);
            auto hb = d2h<float>(hbat[r], h0[r].size(), stream);
            for (std::size_t i = 0; i < hr.size(); ++i)
                max_err = std::max(max_err, std::fabs(double(hr[i]) - double(hb[i])));
        }
        if (max_err > 1e-5) {
            std::fprintf(stderr, "qwen4 ple_conv batch mismatch max_abs=%.6g\n", max_err);
            return false;
        }
        std::printf("qwen4 ple_conv batch max_abs=%.3g PASS\n", max_err);
    }
    // Attention GQA + KV store: T=3 vs 3 x T=1.
    {
        const int tokens = 3, pos0 = 2, qh = 4, kvh = 2, hd = 128, maxctx = 32;
        std::vector<float> q(std::size_t(tokens) * qh * hd), k(std::size_t(tokens) * kvh * hd),
            v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "att_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "att_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "att_v");
        DeviceBuffer kc0 = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "att_kc0");
        DeviceBuffer vc0 = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "att_vc0");
        DeviceBuffer kc1 = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "att_kc1");
        DeviceBuffer vc1 = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "att_vc1");
        kc0.zero(stream); vc0.zero(stream); kc1.zero(stream); vc1.zero(stream);
        DeviceBuffer ob = DeviceBuffer::allocate(std::size_t(tokens) * qh * hd * 4, "att_ob");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kc0.as<std::uint16_t>(), vc0.as<std::uint16_t>(), kd.as<float>(),
                                 vd.as<float>(), tokens, pos0, kvh, hd, maxctx, h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kc0.as<std::uint16_t>(),
                                     vc0.as<std::uint16_t>(), tokens, pos0, maxctx, qh, kvh, hd,
                                     ob.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(ob, std::size_t(tokens) * qh * hd, stream);
        std::vector<float> ref(std::size_t(tokens) * qh * hd);
        for (int t = 0; t < tokens; ++t) {
            h2d(qd, std::vector<float>(q.begin() + std::size_t(t) * qh * hd,
                                       q.begin() + std::size_t(t + 1) * qh * hd), stream);
            h2d(kd, std::vector<float>(k.begin() + std::size_t(t) * kvh * hd,
                                       k.begin() + std::size_t(t + 1) * kvh * hd), stream);
            h2d(vd, std::vector<float>(v.begin() + std::size_t(t) * kvh * hd,
                                       v.begin() + std::size_t(t + 1) * kvh * hd), stream);
            ops::ggml::kv_store_bf16(kc1.as<std::uint16_t>(), vc1.as<std::uint16_t>(),
                                     kd.as<float>(), vd.as<float>(), 1, pos0 + t, kvh, hd,
                                     maxctx, h);
            DeviceBuffer o1 = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "att_o1");
            ops::ggml::attention_gqa_f32(qd.as<float>(), kc1.as<std::uint16_t>(),
                                         vc1.as<std::uint16_t>(), 1, pos0 + t, maxctx, qh, kvh,
                                         hd, o1.as<float>(), h);
            auto row = d2h<float>(o1, std::size_t(qh) * hd, stream);
            std::copy(row.begin(), row.end(), ref.begin() + std::size_t(t) * qh * hd);
        }
        double max_err = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::fabs(double(got[i]) - double(ref[i])));
        if (max_err > 1e-5) {
            std::fprintf(stderr, "qwen4 attention multi-token mismatch max_abs=%.6g\n", max_err);
            return false;
        }
        std::printf("qwen4 attention multi-token max_abs=%.3g PASS\n", max_err);
    }
    return true;
}

bool test_argmax_prob(Device& device, Stream& stream) {
    const int rows = 4;
    const int vocab = 37;
    const int valid = 29;
    std::mt19937 rng(9917);
    std::normal_distribution<float> dist(0.0f, 1.2f);
    std::vector<float> logits(std::size_t(rows) * vocab);
    for (auto& v : logits) v = dist(rng);
    // Force a tie in row 1 (lowest index wins) and out-of-domain maxima beyond `valid`.
    logits[1 * vocab + 5] = 4.25f;
    logits[1 * vocab + 12] = 4.25f;
    for (int r = 0; r < rows; ++r)
        for (int v = valid; v < vocab; ++v) logits[std::size_t(r) * vocab + v] = 100.0f;
    DeviceBuffer ld = DeviceBuffer::allocate(logits.size() * 4, "argmax_logits");
    DeviceBuffer id_dev = DeviceBuffer::allocate(std::size_t(rows) * 4, "argmax_ids");
    DeviceBuffer prob_dev = DeviceBuffer::allocate(std::size_t(rows) * 4, "argmax_probs");
    h2d(ld, logits, stream);
    ops::ggml::argmax_rows_with_prob_f32(ld.as<float>(), rows, vocab, valid,
                                         id_dev.as<std::int32_t>(), prob_dev.as<float>(),
                                         stream.handle());
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    auto ids = d2h<std::int32_t>(id_dev, rows, stream);
    auto probs = d2h<float>(prob_dev, rows, stream);
    bool ok = true;
    double max_abs = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* row = logits.data() + std::size_t(r) * vocab;
        int best = 0;
        float best_v = row[0];
        for (int v = 1; v < valid; ++v)
            if (row[v] > best_v) { best_v = row[v]; best = v; }
        double sum = 0.0;
        for (int v = 0; v < valid; ++v) sum += std::exp(double(row[v]) - double(best_v));
        const double ref_prob = 1.0 / sum;
        const double err = std::fabs(double(probs[std::size_t(r)]) - ref_prob);
        max_abs = std::max(max_abs, err);
        if (int(ids[std::size_t(r)]) != best || err > 1e-5) ok = false;
    }
    std::printf("argmax rows with probability: max_abs=%.3g PASS\n", max_abs);
    // Vectorized float4 argmax path: vocab divisible by 4, valid has a scalar tail, and a
    // tie spans two different float4 chunks (lowest index must win).
    {
        const int rows2 = 3;
        const int vocab2 = 1028;
        const int valid2 = 1025;
        std::vector<float> logits2(std::size_t(rows2) * vocab2);
        for (auto& v : logits2) v = dist(rng);
        logits2[0 * vocab2 + 17] = 4.5f;
        logits2[0 * vocab2 + 600] = 4.5f;
        logits2[2 * vocab2 + 1024] = 6.0f; // valid tail element
        for (int r = 0; r < rows2; ++r)
            logits2[std::size_t(r) * vocab2 + valid2] = 100.0f;
        DeviceBuffer ld2 = DeviceBuffer::allocate(logits2.size() * 4, "argmax_logits2");
        h2d(ld2, logits2, stream);
        ops::ggml::argmax_rows_f32(ld2.as<float>(), rows2, vocab2, valid2,
                                   id_dev.as<std::int32_t>(), stream.handle());
        NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
        auto ids2 = d2h<std::int32_t>(id_dev, rows2, stream);
        for (int r = 0; r < rows2; ++r) {
            const float* row = logits2.data() + std::size_t(r) * vocab2;
            int best = 0;
            float best_v = row[0];
            for (int v = 1; v < valid2; ++v)
                if (row[v] > best_v) { best_v = row[v]; best = v; }
            if (int(ids2[std::size_t(r)]) != best) {
                std::fprintf(stderr, "argmax vector row=%d got=%d expected=%d\n", r,
                             int(ids2[std::size_t(r)]), best);
                ok = false;
            }
        }
        if (ok) std::printf("argmax vectorized tail/tie path PASS\n");
    }
    return ok;
}

// Independent host oracle for the grouped dense GQA attention path (tokens >= 8, head_dim 256).
bool test_attention_grouped_oracle(Device& device, Stream& stream) {
    (void)device;
    const int hd = 256, qh = 16, kvh = 2, tokens = 16, maxctx = 16;
    const int q_per_kv = qh / kvh;
    std::mt19937 rng(8123);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    auto to_bf16 = [](float x) {
        std::uint32_t u;
        std::memcpy(&u, &x, 4);
        const std::uint32_t lsb = (u >> 16) & 1u;
        u += 0x7fffu + lsb;
        std::uint16_t b = static_cast<std::uint16_t>(u >> 16);
        std::uint32_t r = std::uint32_t(b) << 16;
        float f;
        std::memcpy(&f, &r, 4);
        return f;
    };
    std::vector<float> q(std::size_t(tokens) * qh * hd),
        k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = to_bf16(dist(rng));
    for (auto& x : v) x = to_bf16(dist(rng));
    const auto h = stream.handle();
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "ag_q");
    DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "ag_k");
    DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "ag_v");
    DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "ag_kb");
    DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "ag_vb");
    DeviceBuffer od = DeviceBuffer::allocate(q.size() * 4, "ag_o");
    h2d(qd, q, stream);
    h2d(kd, k, stream);
    h2d(vd, v, stream);
    ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(), kd.as<float>(),
                             vd.as<float>(), tokens, 0, kvh, hd, maxctx, h);
    ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                 vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                 od.as<float>(), h, 1.0f / std::sqrt(float(hd)));
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    auto got = d2h<float>(od, q.size(), stream);
    double max_err = 0.0;
    const float scale = 1.0f / std::sqrt(float(hd));
    std::vector<double> scores(tokens);
    for (int t = 0; t < tokens; ++t) {
        for (int hq = 0; hq < qh; ++hq) {
            const int hkv = hq / q_per_kv;
            double mx = -1e300;
            for (int s = 0; s <= t; ++s) {
                double dot = 0.0;
                for (int d = 0; d < hd; ++d)
                    dot += double(q[(std::size_t(t) * qh + hq) * hd + d]) *
                           double(k[(std::size_t(s) * kvh + hkv) * hd + d]);
                scores[s] = dot * double(scale);
                mx = std::max(mx, scores[s]);
            }
            double sum = 0.0;
            for (int s = 0; s <= t; ++s) { scores[s] = std::exp(scores[s] - mx); sum += scores[s]; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int s = 0; s <= t; ++s)
                    acc += (scores[s] / sum) * double(v[(std::size_t(s) * kvh + hkv) * hd + d]);
                const double ref = acc;
                const double g = got[(std::size_t(t) * qh + hq) * hd + d];
                max_err = std::max(max_err, std::fabs(g - ref));
            }
        }
    }
    const bool ok = max_err <= 2e-4;
    std::printf("attention_gqa grouped oracle max_abs=%.3g %s\n", max_err, ok ? "PASS" : "FAIL");
    return ok;
}

// Independent host oracles for the short-K Q5_1 decode kernel and F32 rowblock decode kernel.
bool test_short_decode_oracles(Device& device, Stream& stream) {
    (void)device;
    std::mt19937 rng(4419);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    const auto h = stream.handle();
    bool ok = true;
    // F32 rowblock: rows <= 512, T=1, aligned k plus a non-multiple-of-4 tail case.
    struct F32Case { int rows, k; };
    for (F32Case c : {F32Case{4, 10240}, F32Case{48, 2560}, F32Case{320, 2560},
                      F32Case{5, 101}}) {
        std::vector<float> w(std::size_t(c.rows) * c.k), x(c.k);
        for (auto& v : w) v = dist(rng);
        for (auto& v : x) v = dist(rng);
        DeviceBuffer wd = DeviceBuffer::allocate(w.size() * 4, "f32o_w");
        DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "f32o_x");
        DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(c.rows) * 4, "f32o_y");
        h2d(wd, w, stream);
        h2d(xd, x, stream);
        ops::ggml::matmul_f32(0, wd.data(), c.rows, c.k, xd.as<float>(), 1, c.rows,
                              yd.as<float>(), h, nullptr);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(yd, c.rows, stream);
        double max_err = 0.0;
        for (int r = 0; r < c.rows; ++r) {
            double ref = 0.0;
            for (int j = 0; j < c.k; ++j)
                ref += double(w[std::size_t(r) * c.k + j]) * double(x[j]);
            max_err = std::max(max_err, std::fabs(double(got[r]) - ref));
        }
        if (max_err > 5e-5) {
            std::fprintf(stderr, "f32 rowblock rows=%d k=%d max_abs=%.6g\n", c.rows, c.k,
                         max_err);
            ok = false;
        }
    }
    if (ok) std::printf("f32 rowblock decode oracle PASS\n");
    // Q5_1 short-K decode: blocks of 32, 24 bytes (d,m, qh u32, qs16).
    for (int k : {320, 512}) {
        const int rows = 16;
        const int blocks = k / 32;
        std::vector<std::uint8_t> packed(std::size_t(rows) * blocks * 24);
        for (auto& b : packed) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) {
                std::uint8_t* blk = packed.data() + (std::size_t(r) * blocks + b) * 24;
                blk[0] = 0x00; blk[1] = 0x3C; // d = 1.0
                blk[2] = 0x00; blk[3] = 0x00; // m = 0.0
            }
        std::vector<float> x(k);
        for (auto& v : x) v = dist(rng);
        DeviceBuffer wd = DeviceBuffer::allocate(packed.size(), "q51o_w");
        DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "q51o_x");
        DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(rows) * 4, "q51o_y");
        h2d(wd, packed, stream);
        h2d(xd, x, stream);
        ops::ggml::matmul_f32(7, wd.data(), rows, k, xd.as<float>(), 1, rows, yd.as<float>(),
                              h, nullptr);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(yd, rows, stream);
        double max_err = 0.0;
        for (int r = 0; r < rows; ++r) {
            double ref = 0.0;
            for (int b = 0; b < blocks; ++b) {
                const std::uint8_t* blk = packed.data() + (std::size_t(r) * blocks + b) * 24;
                std::uint32_t qh = 0;
                for (int i = 0; i < 4; ++i) qh |= std::uint32_t(blk[4 + i]) << (8 * i);
                for (int j = 0; j < 16; ++j) {
                    const int lo = int(blk[8 + j] & 15) | (int((qh >> j) & 1u) << 4);
                    const int hi = int(blk[8 + j] >> 4) | (int((qh >> (j + 16)) & 1u) << 4);
                    ref += double(lo) * double(x[b * 32 + j]);
                    ref += double(hi) * double(x[b * 32 + j + 16]);
                }
            }
            max_err = std::max(max_err, std::fabs(double(got[r]) - ref));
        }
        if (max_err > 5e-4) {
            std::fprintf(stderr, "q5_1 short decode k=%d max_abs=%.6g\n", k, max_err);
            ok = false;
        }
    }
    if (ok) std::printf("q5_1 short decode oracle PASS\n");
    return ok;
}

bool test_matmul_multi_types(Device& device, Stream& stream) {
    struct Spec {
        const char* name;
        std::uint32_t type;
        int block_elems;
        int block_bytes;
        int scale_off;
    };
    const Spec specs[] = {
        {"q4_0", 2, 32, 18, 0},   {"q5_0", 6, 32, 22, 0},   {"q8_0", 8, 32, 34, 0},
        {"q4_k", 12, 256, 144, 0}, {"q5_k", 13, 256, 176, 0}, {"q6_k", 14, 256, 210, 208},
    };
    const int k = 512;
    const int tokens = 16;
    std::mt19937 rng(5521);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    const auto h = stream.handle();
    std::vector<float> x(std::size_t(tokens) * k);
    for (auto& v : x) v = xdist(rng);
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "mm_x");
    h2d(xd, x, stream);
    bool ok = true;
    for (const Spec& sp : specs) {
        for (int rows : {256, 1024}) {
            const int blocks = k / sp.block_elems;
            const std::size_t row_bytes = std::size_t(blocks) * sp.block_bytes;
            std::vector<std::uint8_t> packed(row_bytes * rows);
            for (auto& b : packed) b = static_cast<std::uint8_t>(byte_dist(rng));
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < blocks; ++b) {
                    std::uint8_t* blk = packed.data() + std::size_t(r) * row_bytes +
                                        std::size_t(b) * sp.block_bytes;
                    // FP16 0.03125 scale at the format's scale field.
                    blk[sp.scale_off] = 0x00;
                    blk[sp.scale_off + 1] = 0x28;
                    if (sp.type == 12 || sp.type == 13) {
                        blk[2] = 0x00;
                        blk[3] = 0x28;
                    }
                }
            }
            DeviceBuffer wd = DeviceBuffer::allocate(packed.size(), "mm_w");
            h2d(wd, packed, stream);
            std::vector<float> ref(std::size_t(tokens) * rows);
            for (int t = 0; t < tokens; ++t) {
                DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(rows) * 4, "mm_y1");
                ops::ggml::matmul_f32(sp.type, wd.data(), rows, k,
                                      xd.as<float>() + std::size_t(t) * k, 1, rows,
                                      yd.as<float>(), h, nullptr);
                auto row = d2h<float>(yd, rows, stream);
                std::copy(row.begin(), row.end(), ref.begin() + std::size_t(t) * rows);
            }
            for (int nt : {2, 3, 4, 5, 8, 16}) {
                DeviceBuffer yd = DeviceBuffer::allocate(std::size_t(nt) * rows * 4, "mm_y");
                ops::ggml::matmul_f32(sp.type, wd.data(), rows, k, xd.as<float>(), nt, rows,
                                      yd.as<float>(), h, nullptr);
                NINFER_HIP_CHECK(hipStreamSynchronize(h));
                auto got = d2h<float>(yd, std::size_t(nt) * rows, stream);
                double max_rel = 0.0;
                double max_abs = 0.0;
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        const double a = got[std::size_t(t) * rows + r];
                        const double b = ref[std::size_t(t) * rows + r];
                        max_abs = std::max(max_abs, std::fabs(a - b));
                        max_rel = std::max(max_rel, std::fabs(a - b) / std::max(1.0, std::fabs(b)));
                    }
                }
                // The tile path changes FP32 accumulation order; allow a small relative bound.
                if (max_rel > 1e-3) {
                    std::fprintf(stderr,
                                 "matmul %s rows=%d tokens=%d mismatch max_abs=%.6g max_rel=%.6g\n",
                                 sp.name, rows, nt, max_abs, max_rel);
                    ok = false;
                }
            }
        }
    }
    if (ok) std::printf("matmul: all ggml types multi-token match single-token PASS\n");
    return ok;
}

bool test_gdn_fused(Device& device, Stream& stream) {
    const int vh = 4, kh = 2, hd = 128, tokens = 3;
    const int gdn_k = kh * hd, gdn_v = vh * hd;
    const int gdn_qkv = 2 * gdn_k + gdn_v;
    const int stride = gdn_qkv + gdn_v;
    std::mt19937 rng(4411);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    const auto h = stream.handle();
    std::vector<float> qkv0(std::size_t(tokens) * stride);
    for (auto& v : qkv0) v = dist(rng);
    std::vector<float> wconv(std::size_t(gdn_qkv) * 4);
    for (auto& v : wconv) v = dist(rng);
    std::vector<float> st0(std::size_t(3) * gdn_qkv);
    for (auto& v : st0) v = dist(rng);
    DeviceBuffer qa = DeviceBuffer::allocate(qkv0.size() * 4, "gdnf_qa");
    DeviceBuffer qb = DeviceBuffer::allocate(qkv0.size() * 4, "gdnf_qb");
    DeviceBuffer st_a = DeviceBuffer::allocate(st0.size() * 4, "gdnf_sa");
    DeviceBuffer st_b = DeviceBuffer::allocate(st0.size() * 4, "gdnf_sb");
    DeviceBuffer wc = DeviceBuffer::allocate(wconv.size() * 4, "gdnf_wc");
    h2d(wc, wconv, stream);
    h2d(qa, qkv0, stream);
    h2d(st_a, st0, stream);
    h2d(qb, qkv0, stream);
    h2d(st_b, st0, stream);
    // Reference prep: conv+silu, then q/k L2 norms.
    ops::qwen4::gdn_conv_silu_f32(qb.as<float>(), wc.as<float>(), st_b.as<float>(), tokens,
                                  gdn_qkv, stride, h);
    ops::qwen4::l2norm_heads_f32(qb.as<float>(), tokens, kh, hd, stride, 0,
                                 1.0f / std::sqrt(float(hd)), 1e-6f, h);
    ops::qwen4::l2norm_heads_f32(qb.as<float>(), tokens, kh, hd, stride, gdn_k, 1.0f, 1e-6f,
                                 h);
    ops::qwen4::gdn_prep_f32(qa.as<float>(), wc.as<float>(), st_a.as<float>(), tokens, vh, kh,
                             hd, stride, 1e-6f, h);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    auto qref = d2h<float>(qb, qkv0.size(), stream);
    auto qgot = d2h<float>(qa, qkv0.size(), stream);
    auto sref = d2h<float>(st_b, st0.size(), stream);
    auto sgot = d2h<float>(st_a, st0.size(), stream);
    double max_prep = 0.0;
    for (std::size_t i = 0; i < qref.size(); ++i)
        max_prep = std::max(max_prep, std::fabs(double(qref[i]) - double(qgot[i])));
    for (std::size_t i = 0; i < sref.size(); ++i)
        max_prep = std::max(max_prep, std::fabs(double(sref[i]) - double(sgot[i])));
    // Reference controls + recurrence + gated norm.
    std::vector<float> ba(std::size_t(tokens) * 2 * vh);
    for (auto& v : ba) v = dist(rng);
    std::vector<float> dt(vh), sa(vh), norm_w(hd);
    for (auto& v : dt) v = dist(rng);
    for (auto& v : sa) v = -0.5f - std::fabs(dist(rng));
    for (auto& v : norm_w) v = 1.0f + 0.1f * dist(rng);
    std::vector<float> rs0(std::size_t(vh) * hd * hd);
    for (auto& v : rs0) v = dist(rng) * 0.2f;
    DeviceBuffer ba_d = DeviceBuffer::allocate(ba.size() * 4, "gdnf_ba");
    DeviceBuffer dt_d = DeviceBuffer::allocate(dt.size() * 4, "gdnf_dt");
    DeviceBuffer sa_d = DeviceBuffer::allocate(sa.size() * 4, "gdnf_sa2");
    DeviceBuffer nw_d = DeviceBuffer::allocate(norm_w.size() * 4, "gdnf_nw");
    DeviceBuffer rsa = DeviceBuffer::allocate(rs0.size() * 4, "gdnf_rsa");
    DeviceBuffer rsb = DeviceBuffer::allocate(rs0.size() * 4, "gdnf_rsb");
    h2d(ba_d, ba, stream);
    h2d(dt_d, dt, stream);
    h2d(sa_d, sa, stream);
    h2d(nw_d, norm_w, stream);
    h2d(rsa, rs0, stream);
    h2d(rsb, rs0, stream);
    DeviceBuffer beta_d = DeviceBuffer::allocate(std::size_t(tokens) * vh * 4, "gdnf_beta");
    DeviceBuffer g_d = DeviceBuffer::allocate(std::size_t(tokens) * vh * 4, "gdnf_g");
    DeviceBuffer rec_d = DeviceBuffer::allocate(std::size_t(tokens) * gdn_v * 4, "gdnf_rec");
    DeviceBuffer out_ref = DeviceBuffer::allocate(std::size_t(tokens) * gdn_v * 4, "gdnf_oref");
    DeviceBuffer out_got = DeviceBuffer::allocate(std::size_t(tokens) * gdn_v * 4, "gdnf_ogot");
    ops::qwen4::gdn_controls_f32(ba_d.as<float>(), dt_d.as<float>(), sa_d.as<float>(), tokens, vh,
                                 beta_d.as<float>(), g_d.as<float>(), h);
    ops::qwen4::gdn_recurrent_f32(qb.as<float>(), rsa.as<float>(), rec_d.as<float>(), tokens, vh,
                                  kh, hd, 0, gdn_k, 2 * gdn_k, stride, beta_d.as<float>(),
                                  g_d.as<float>(), h);
    ops::qwen4::gated_norm_gate_f32(rec_d.as<float>(), qb.as<float>(), stride, gdn_qkv,
                                    nw_d.as<float>(), tokens, vh, hd, 1e-6f, out_ref.as<float>(),
                                    h);
    ops::qwen4::gdn_recurrent_norm_f32(qa.as<float>(), rsb.as<float>(), out_got.as<float>(),
                                       tokens, vh, kh, hd, 0, gdn_k, 2 * gdn_k, gdn_qkv,
                                       stride, ba_d.as<float>(), dt_d.as<float>(),
                                       sa_d.as<float>(), nw_d.as<float>(), 1e-6f, h);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    auto oref = d2h<float>(out_ref, std::size_t(tokens) * gdn_v, stream);
    auto ogot = d2h<float>(out_got, std::size_t(tokens) * gdn_v, stream);
    auto rref = d2h<float>(rsa, rs0.size(), stream);
    auto rgot = d2h<float>(rsb, rs0.size(), stream);
    double max_rec = 0.0;
    for (std::size_t i = 0; i < oref.size(); ++i)
        max_rec = std::max(max_rec, std::fabs(double(oref[i]) - double(ogot[i])));
    for (std::size_t i = 0; i < rref.size(); ++i)
        max_rec = std::max(max_rec, std::fabs(double(rref[i]) - double(rgot[i])));
    if (max_prep > 1e-6 || max_rec > 1e-5) {
        std::fprintf(stderr, "gdn fused mismatch prep=%.6g rec_norm=%.6g\n", max_prep, max_rec);
        return false;
    }
    std::printf("gdn fused prep max_abs=%.3g rec_norm max_abs=%.3g PASS\n", max_prep, max_rec);
    // Batched one-token GDN prep + recurrent_norm across independent sequences vs per-row
    // (crosses 32-row launch chunk boundary).
    {
        const int rows = 35;
        std::vector<float> bq(std::size_t(rows) * stride);
        for (auto& v : bq) v = dist(rng);
        DeviceBuffer q_ref = DeviceBuffer::allocate(bq.size() * 4, "gdnb_qref");
        DeviceBuffer q_bat = DeviceBuffer::allocate(bq.size() * 4, "gdnb_qbat");
        h2d(q_ref, bq, stream);
        h2d(q_bat, bq, stream);
        std::vector<DeviceBuffer> cs_ref(rows), cs_bat(rows);
        std::vector<std::vector<float>> cs0(rows);
        for (int r = 0; r < rows; ++r) {
            cs0[r].resize(st0.size());
            for (auto& v : cs0[r]) v = dist(rng);
            cs_ref[r] = DeviceBuffer::allocate(cs0[r].size() * 4, "gdnb_csref");
            cs_bat[r] = DeviceBuffer::allocate(cs0[r].size() * 4, "gdnb_csbat");
            h2d(cs_ref[r], cs0[r], stream);
            h2d(cs_bat[r], cs0[r], stream);
            ops::qwen4::gdn_prep_f32(q_ref.as<float>() + std::size_t(r) * stride, wc.as<float>(),
                                     cs_ref[r].as<float>(), 1, vh, kh, hd, stride, 1e-6f, h);
        }
        std::vector<float*> cs_ptrs(rows);
        for (int r = 0; r < rows; ++r) cs_ptrs[r] = cs_bat[r].as<float>();
        ops::qwen4::gdn_prep_batch_f32(q_bat.as<float>(), wc.as<float>(), cs_ptrs.data(), rows,
                                       vh, kh, hd, stride, 1e-6f, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto qr = d2h<float>(q_ref, bq.size(), stream);
        auto qb = d2h<float>(q_bat, bq.size(), stream);
        double bprep = 0.0;
        for (std::size_t i = 0; i < qr.size(); ++i)
            bprep = std::max(bprep, std::fabs(double(qr[i]) - double(qb[i])));
        for (int r = 0; r < rows; ++r) {
            auto cr = d2h<float>(cs_ref[r], cs0[r].size(), stream);
            auto cb = d2h<float>(cs_bat[r], cs0[r].size(), stream);
            for (std::size_t i = 0; i < cr.size(); ++i)
                bprep = std::max(bprep, std::fabs(double(cr[i]) - double(cb[i])));
        }
        std::vector<float> bba(std::size_t(rows) * 2 * vh);
        for (auto& v : bba) v = dist(rng);
        DeviceBuffer ba_d2 = DeviceBuffer::allocate(bba.size() * 4, "gdnb_ba");
        h2d(ba_d2, bba, stream);
        std::vector<DeviceBuffer> rs_ref(rows), rs_bat(rows);
        DeviceBuffer out_ref2 = DeviceBuffer::allocate(std::size_t(rows) * gdn_v * 4, "gdnb_oref");
        DeviceBuffer out_bat = DeviceBuffer::allocate(std::size_t(rows) * gdn_v * 4, "gdnb_obat");
        for (int r = 0; r < rows; ++r) {
            rs_ref[r] = DeviceBuffer::allocate(rs0.size() * 4, "gdnb_rsref");
            rs_bat[r] = DeviceBuffer::allocate(rs0.size() * 4, "gdnb_rsbat");
            h2d(rs_ref[r], rs0, stream);
            h2d(rs_bat[r], rs0, stream);
            ops::qwen4::gdn_recurrent_norm_f32(
                q_ref.as<float>() + std::size_t(r) * stride, rs_ref[r].as<float>(),
                out_ref2.as<float>() + std::size_t(r) * gdn_v, 1, vh, kh, hd, 0, gdn_k,
                2 * gdn_k, gdn_qkv, stride, ba_d2.as<float>() + std::size_t(r) * 2 * vh,
                dt_d.as<float>(), sa_d.as<float>(), nw_d.as<float>(), 1e-6f, h);
        }
        std::vector<float*> rs_ptrs(rows);
        for (int r = 0; r < rows; ++r) rs_ptrs[r] = rs_bat[r].as<float>();
        ops::qwen4::gdn_recurrent_norm_batch_f32(
            q_bat.as<float>(), rs_ptrs.data(), out_bat.as<float>(), rows, vh, kh, hd, 0, gdn_k,
            2 * gdn_k, gdn_qkv, stride, ba_d2.as<float>(), dt_d.as<float>(), sa_d.as<float>(),
            nw_d.as<float>(), 1e-6f, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto oref2 = d2h<float>(out_ref2, std::size_t(rows) * gdn_v, stream);
        auto obat2 = d2h<float>(out_bat, std::size_t(rows) * gdn_v, stream);
        double brec_out = 0.0, brec_state = 0.0;
        for (std::size_t i = 0; i < oref2.size(); ++i)
            brec_out = std::max(brec_out, std::fabs(double(oref2[i]) - double(obat2[i])));
        for (int r = 0; r < rows; ++r) {
            auto rr = d2h<float>(rs_ref[r], rs0.size(), stream);
            auto rb = d2h<float>(rs_bat[r], rs0.size(), stream);
            for (std::size_t i = 0; i < rr.size(); ++i)
                brec_state = std::max(brec_state, std::fabs(double(rr[i]) - double(rb[i])));
        }
        if (bprep > 1e-6 || brec_out > 1e-5 || brec_state > 1e-5) {
            std::fprintf(stderr,
                         "gdn batch mismatch prep=%.6g rec_out=%.6g rec_state=%.6g\n", bprep,
                         brec_out, brec_state);
            return false;
        }
        std::printf("gdn batch prep max_abs=%.3g rec_norm out=%.3g state=%.3g PASS\n", bprep,
                    brec_out, brec_state);
    }
    return true;
}

bool test_fused_moe(Device& device, Stream& stream) {
    struct Spec {
        const char* name;
        std::uint32_t type;
        int block_elems;
        int block_bytes;
        int scale_off;
    };
    const Spec specs[] = {
        {"q8_0", 8, 32, 34, 0},   {"q5_0", 6, 32, 22, 0},
        {"q4_k", 12, 256, 144, 0}, {"q5_k", 13, 256, 176, 0},
        {"q6_k", 14, 256, 210, 208}, {"f32", 0, 1, 4, -1},
    };
    const int rows = 64, k = 256, tokens = 3;
    std::mt19937 rng(8821);
    std::uniform_int_distribution<int> bd(0, 255);
    std::normal_distribution<float> fd(0.0f, 0.4f);
    const auto h = stream.handle();
    std::vector<float> x(std::size_t(tokens) * k);
    for (auto& v : x) v = fd(rng);
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "fm_x");
    h2d(xd, x, stream);
    std::vector<std::int32_t> xids_h = {2, 0, 1};
    DeviceBuffer xids = DeviceBuffer::allocate(xids_h.size() * 4, "fm_xids");
    h2d(xids, xids_h, stream);
    std::vector<std::int32_t> tids_h = {1, 2, 0};
    DeviceBuffer tids = DeviceBuffer::allocate(tids_h.size() * 4, "fm_tids");
    h2d(tids, tids_h, stream);
    std::vector<float> weights = {0.25f, 0.5f, 0.75f};
    DeviceBuffer wts = DeviceBuffer::allocate(weights.size() * 4, "fm_wts");
    h2d(wts, weights, stream);
    bool ok = true;
    for (const Spec& sp : specs) {
        auto fill_weights = [&](std::vector<std::uint8_t>& packed, int r) {
            if (sp.type == 0) {
                std::vector<float> fv(std::size_t(r) * k);
                for (auto& v : fv) v = fd(rng);
                packed.resize(fv.size() * 4);
                std::memcpy(packed.data(), fv.data(), packed.size());
                return;
            }
            const int blocks = k / sp.block_elems;
            const std::size_t row_bytes = std::size_t(blocks) * sp.block_bytes;
            packed.resize(row_bytes * r);
            for (auto& b : packed) b = static_cast<std::uint8_t>(bd(rng));
            for (int rr = 0; rr < r; ++rr) {
                for (int b = 0; b < blocks; ++b) {
                    std::uint8_t* blk = packed.data() + std::size_t(rr) * row_bytes +
                                        std::size_t(b) * sp.block_bytes;
                    blk[sp.scale_off] = 0x00;
                    blk[sp.scale_off + 1] = 0x28;
                    if (sp.type == 12 || sp.type == 13) {
                        blk[2] = 0x00;
                        blk[3] = 0x28;
                    }
                }
            }
        };
        std::vector<std::uint8_t> pg, pu, pd;
        fill_weights(pg, rows);
        fill_weights(pu, rows);
        fill_weights(pd, rows);
        DeviceBuffer wg = DeviceBuffer::allocate(pg.size(), "fm_wg");
        DeviceBuffer wu = DeviceBuffer::allocate(pu.size(), "fm_wu");
        DeviceBuffer wd = DeviceBuffer::allocate(pd.size(), "fm_wd");
        h2d(wg, pg, stream);
        h2d(wu, pu, stream);
        h2d(wd, pd, stream);
        // gate_up reference: two matmuls + silu_mul.
        DeviceBuffer gr = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "fm_gr");
        DeviceBuffer ur = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "fm_ur");
        DeviceBuffer gf = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "fm_gf");
        ops::ggml::matmul_f32(sp.type, wg.data(), rows, k, xd.as<float>(), tokens, rows,
                              gr.as<float>(), h, xids.as<std::int32_t>());
        ops::ggml::matmul_f32(sp.type, wu.data(), rows, k, xd.as<float>(), tokens, rows,
                              ur.as<float>(), h, xids.as<std::int32_t>());
        ops::ggml::silu_mul_f32(gr.as<float>(), ur.as<float>(), std::int64_t(tokens) * rows,
                                gr.as<float>(), h);
        const bool gu_ok = ops::ggml::fused_moe_gate_up_silu_f32(
            sp.type, wg.data(), wu.data(), rows, k, xd.as<float>(), tokens, rows,
            gf.as<float>(), xids.as<std::int32_t>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto rg = d2h<float>(gr, std::size_t(tokens) * rows, stream);
        auto fg = d2h<float>(gf, std::size_t(tokens) * rows, stream);
        double max_gu = 0.0;
        if (!gu_ok) {
            std::fprintf(stderr, "fused_moe gate_up reported unsupported for %s\n", sp.name);
            ok = false;
        } else {
            for (std::size_t i = 0; i < rg.size(); ++i)
                max_gu = std::max(max_gu, std::fabs(double(rg[i]) - double(fg[i])));
            if (max_gu > 1e-6) {
                std::fprintf(stderr, "fused_moe gate_up %s mismatch max_abs=%.6g\n", sp.name,
                             max_gu);
                ok = false;
            }
        }
        // down + scatter reference: matmul + moe_scatter_add.
        DeviceBuffer gated = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "fm_gated");
        h2d(gated, rg, stream);
        DeviceBuffer dr = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "fm_dr");
        DeviceBuffer dref = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "fm_dref");
        dref.zero(stream);
        ops::ggml::matmul_f32(sp.type, wd.data(), rows, k, gated.as<float>(), tokens, rows,
                              dr.as<float>(), h, nullptr);
        ops::ggml::moe_scatter_add_f32(dref.as<float>(), dr.as<float>(), tids.as<std::int32_t>(),
                                       wts.as<float>(), tokens, rows, h);
        DeviceBuffer df = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "fm_df");
        df.zero(stream);
        const bool dn_ok = ops::ggml::fused_moe_down_scatter_f32(
            sp.type, wd.data(), rows, k, gated.as<float>(), tokens, rows, df.as<float>(),
            tids.as<std::int32_t>(), wts.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto rd = d2h<float>(dref, std::size_t(tokens) * rows, stream);
        auto fdout = d2h<float>(df, std::size_t(tokens) * rows, stream);
        double max_dn = 0.0;
        if (!dn_ok) {
            std::fprintf(stderr, "fused_moe down reported unsupported for %s\n", sp.name);
            ok = false;
        } else {
            for (std::size_t i = 0; i < rd.size(); ++i)
                max_dn = std::max(max_dn, std::fabs(double(rd[i]) - double(fdout[i])));
            if (max_dn > 1e-5) {
                std::fprintf(stderr, "fused_moe down %s mismatch max_abs=%.6g\n", sp.name, max_dn);
                ok = false;
            }
        }
        std::printf("fused_moe %-4s gate_up max_abs=%.3g down max_abs=%.3g\n", sp.name, max_gu,
                    max_dn);
    }
    return ok;
}

bool test_grouped_moe(Device& device, Stream& stream) {
    struct Spec {
        const char* name;
        std::uint32_t type;
        int block_elems;
        int block_bytes;
        int scale_off;
    };
    const Spec specs[] = {{"q8_0", 8, 32, 34, 0},
                          {"q4_k", 12, 256, 144, 0},
                          {"q5_k", 13, 256, 176, 0},
                          {"q6_k", 14, 256, 210, 208},
                          {"iq2_xxs", 16, 256, 66, 0},
                          {"iq1_m", 29, 256, 56, 0}};
    const int width = 512;      // H = EF = width (two block-256 superblocks)
    const int k = 512;
    const int experts = 2;
    const int tokens = 2;       // two tokens -> routes = 2 tokens * topk 2 = 4
    const int topk = 2;
    const int routes = tokens * topk;
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> bd(0, 255);
    std::normal_distribution<float> fd(0.0f, 0.4f);
    const auto h = stream.handle();
    std::vector<float> x(std::size_t(tokens) * k);
    for (auto& v : x) v = fd(rng);
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "gm_x");
    h2d(xd, x, stream);
    std::vector<std::int32_t> ids_h = {0, 1, 0, 1};
    std::vector<std::int32_t> counts_h = {2, 2};
    std::vector<std::int32_t> offsets_h = {0, 2};
    std::vector<float> gw_h = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<std::int32_t> troutes_h = {0, 2, 1, 3};
    DeviceBuffer ids = DeviceBuffer::allocate(ids_h.size() * 4, "gm_ids");
    DeviceBuffer counts = DeviceBuffer::allocate(counts_h.size() * 4, "gm_counts");
    DeviceBuffer offsets = DeviceBuffer::allocate(offsets_h.size() * 4, "gm_offsets");
    DeviceBuffer gweights = DeviceBuffer::allocate(gw_h.size() * 4, "gm_gw");
    DeviceBuffer troutes = DeviceBuffer::allocate(troutes_h.size() * 4, "gm_tr");
    h2d(ids, ids_h, stream);
    h2d(counts, counts_h, stream);
    h2d(offsets, offsets_h, stream);
    h2d(gweights, gw_h, stream);
    h2d(troutes, troutes_h, stream);
    bool ok = true;
    for (const Spec& sp : specs) {
        auto fill = [&](std::vector<std::uint8_t>& packed, int rows, int kk) {
            const int blocks = kk / sp.block_elems;
            const std::size_t row_bytes = std::size_t(blocks) * sp.block_bytes;
            packed.resize(row_bytes * std::size_t(rows));
            for (auto& b : packed) b = static_cast<std::uint8_t>(bd(rng));
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < blocks; ++b) {
                    std::uint8_t* blk = packed.data() + std::size_t(r) * row_bytes +
                                        std::size_t(b) * sp.block_bytes;
                    if (sp.type == 29) {
                        // Packed scale_f16 = 0x2800 (0.03125) with all scale selectors zero.
                        blk[48] = 0x00; blk[49] = 0x20;
                        blk[50] = 0x00; blk[51] = 0x08;
                        blk[52] = 0x00; blk[53] = 0x00;
                        blk[54] = 0x00; blk[55] = 0x00;
                    } else {
                        blk[sp.scale_off] = 0x00;
                        blk[sp.scale_off + 1] = 0x28;
                    }
                    if (sp.type == 12 || sp.type == 13) {
                        blk[2] = 0x00;
                        blk[3] = 0x28;
                    }
                    if (sp.type == 14) {
                        for (int s = 0; s < 16; ++s) blk[192 + s] = 1;
                    }
                }
            }
        };
        std::vector<std::uint8_t> pg[2], pu[2], pd[2];
        DeviceBuffer wg[2], wu[2], wd[2];
        for (int e = 0; e < experts; ++e) {
            fill(pg[e], width, k);
            fill(pu[e], width, k);
            fill(pd[e], width, width);
            wg[e] = DeviceBuffer::allocate(pg[e].size(), "gm_wg");
            wu[e] = DeviceBuffer::allocate(pu[e].size(), "gm_wu");
            wd[e] = DeviceBuffer::allocate(pd[e].size(), "gm_wd");
            h2d(wg[e], pg[e], stream);
            h2d(wu[e], pu[e], stream);
            h2d(wd[e], pd[e], stream);
        }
        std::vector<std::uint64_t> wgp(2), wup(2), wdp(2);
        for (int e = 0; e < experts; ++e) {
            wgp[e] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(wg[e].data()));
            wup[e] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(wu[e].data()));
            wdp[e] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(wd[e].data()));
        }
        DeviceBuffer ptr_g = DeviceBuffer::allocate(16, "gm_pg");
        DeviceBuffer ptr_u = DeviceBuffer::allocate(16, "gm_pu");
        DeviceBuffer ptr_d = DeviceBuffer::allocate(16, "gm_pd");
        h2d(ptr_g, wgp, stream);
        h2d(ptr_u, wup, stream);
        h2d(ptr_d, wdp, stream);
        DeviceBuffer gate_out = DeviceBuffer::allocate(std::size_t(routes) * width * 4, "gm_go");
        DeviceBuffer partial = DeviceBuffer::allocate(std::size_t(routes) * width * 4, "gm_part");
        DeviceBuffer out = DeviceBuffer::allocate(std::size_t(tokens) * width * 4, "gm_out");
        const bool gu_ok = ops::ggml::grouped_moe_gate_up_silu_f32(
            sp.type, reinterpret_cast<const void* const*>(ptr_g.data()),
            reinterpret_cast<const void* const*>(ptr_u.data()), counts.as<std::int32_t>(),
            offsets.as<std::int32_t>(), experts, width, k, xd.as<float>(), tokens, 2,
            ids.as<std::int32_t>(), width, gate_out.as<float>(), h);
        const bool dn_ok = ops::ggml::grouped_moe_down_f32(
            sp.type, reinterpret_cast<const void* const*>(ptr_d.data()),
            counts.as<std::int32_t>(), offsets.as<std::int32_t>(), experts, width, width,
            gate_out.as<float>(), width, partial.as<float>(), width, 2, h);
        ops::ggml::grouped_moe_reduce_f32(partial.as<float>(), gweights.as<float>(),
                                          troutes.as<std::int32_t>(), tokens, topk, width,
                                          out.as<float>(), h);
        // Reference gate_up via the single-expert fused kernel on each expert's two rows.
        DeviceBuffer ref_gate = DeviceBuffer::allocate(std::size_t(routes) * width * 4, "gm_rg");
        for (int e = 0; e < experts; ++e) {
            const int off = offsets_h[static_cast<std::size_t>(e)];
            const int cnt = counts_h[static_cast<std::size_t>(e)];
            ops::ggml::fused_moe_gate_up_silu_f32(
                sp.type, wg[e].data(), wu[e].data(), width, k, xd.as<float>(), cnt, width,
                ref_gate.as<float>() + std::size_t(off) * width,
                ids.as<std::int32_t>() + off, h);
        }
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got_g = d2h<float>(gate_out, std::size_t(routes) * width, stream);
        auto ref_g = d2h<float>(ref_gate, std::size_t(routes) * width, stream);
        double max_g = 0.0, mag_g = 0.0;
        for (std::size_t i = 0; i < got_g.size(); ++i) {
            max_g = std::max(max_g, std::fabs(double(got_g[i] - ref_g[i])));
            mag_g = std::max(mag_g, std::fabs(double(ref_g[i])));
        }
        // Reference down partials + deterministic reduce on host.
        DeviceBuffer ref_part = DeviceBuffer::allocate(std::size_t(routes) * width * 4, "gm_rp");
        for (int e = 0; e < experts; ++e) {
            const int off = offsets_h[static_cast<std::size_t>(e)];
            const int cnt = counts_h[static_cast<std::size_t>(e)];
            ops::ggml::matmul_f32(sp.type, wd[e].data(), width, width,
                                  gate_out.as<float>() + std::size_t(off) * width, cnt, width,
                                  ref_part.as<float>() + std::size_t(off) * width, h, nullptr);
        }
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got_p = d2h<float>(partial, std::size_t(routes) * width, stream);
        auto ref_p = d2h<float>(ref_part, std::size_t(routes) * width, stream);
        auto got_o = d2h<float>(out, std::size_t(tokens) * width, stream);
        double max_p = 0.0, mag_p = 0.0;
        for (std::size_t i = 0; i < got_p.size(); ++i) {
            max_p = std::max(max_p, std::fabs(double(got_p[i] - ref_p[i])));
            mag_p = std::max(mag_p, std::fabs(double(ref_p[i])));
        }
        double max_o = 0.0, mag_o = 0.0;
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < width; ++c) {
                float acc = 0.0f;
                for (int j = 0; j < topk; ++j) {
                    const int slot = troutes_h[std::size_t(t) * topk + j];
                    acc = std::fma(gw_h[std::size_t(slot)],
                                   ref_p[std::size_t(slot) * width + c], acc);
                }
                max_o = std::max(max_o, std::fabs(double(got_o[std::size_t(t) * width + c] - acc)));
                mag_o = std::max(mag_o, std::fabs(double(acc)));
            }
        }
        // DeepSeek-V4.1 clamped/BF16-rounded grouped gate_up against decomposed matmul +
        // clamped_swiglu on the same expert slices.
        const float swiglu_limit = 10.0f;
        DeviceBuffer clamped_out = DeviceBuffer::allocate(std::size_t(routes) * width * 4,
                                                          "gm_clamped");
        const bool cg_ok = ops::ggml::grouped_moe_gate_up_clamped_f32(
            sp.type, reinterpret_cast<const void* const*>(ptr_g.data()),
            reinterpret_cast<const void* const*>(ptr_u.data()), counts.as<std::int32_t>(),
            offsets.as<std::int32_t>(), experts, width, k, xd.as<float>(), tokens, 2,
            ids.as<std::int32_t>(), width, clamped_out.as<float>(), swiglu_limit, h);
        DeviceBuffer ref_cg = DeviceBuffer::allocate(std::size_t(routes) * width * 4,
                                                     "gm_rcg");
        DeviceBuffer ref_cu = DeviceBuffer::allocate(std::size_t(routes) * width * 4,
                                                     "gm_rcu");
        for (int e = 0; e < experts; ++e) {
            const int off = offsets_h[static_cast<std::size_t>(e)];
            const int cnt = counts_h[static_cast<std::size_t>(e)];
            const std::int32_t* eids = ids.as<std::int32_t>() + off;
            ops::ggml::matmul_f32(sp.type, wg[e].data(), width, k, xd.as<float>(), cnt, width,
                                  ref_cg.as<float>() + std::size_t(off) * width, h, eids);
            ops::ggml::matmul_f32(sp.type, wu[e].data(), width, k, xd.as<float>(), cnt, width,
                                  ref_cu.as<float>() + std::size_t(off) * width, h, eids);
        }
        ops::ds41::clamped_swiglu(ref_cg.as<float>(), ref_cu.as<float>(), routes, width,
                                  swiglu_limit, ref_cg.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got_c = d2h<float>(clamped_out, std::size_t(routes) * width, stream);
        auto ref_c = d2h<float>(ref_cg, std::size_t(routes) * width, stream);
        double max_c = 0.0, mag_c = 0.0;
        for (std::size_t i = 0; i < got_c.size(); ++i) {
            max_c = std::max(max_c, std::fabs(double(got_c[i] - ref_c[i])));
            mag_c = std::max(mag_c, std::fabs(double(ref_c[i])));
        }
        // Multi-superblock accumulation order differs slightly between the grouped warp
        // schedule and the reference matmul; compare within FP32 reorder tolerance scaled by
        // the output magnitude (the single-block case is exact).
        const auto tol = [](double mag) { return 1e-5 + 2e-3 * mag; };
        if (!gu_ok || !dn_ok || !cg_ok || max_g > tol(mag_g) || max_p > tol(mag_p) ||
            max_o > tol(mag_o) || max_c > tol(mag_c)) {
            std::fprintf(stderr,
                         "grouped_moe %s mismatch gu=%d dn=%d cg=%d gate=%.6g part=%.6g out=%.6g clamped=%.6g\n",
                         sp.name, int(gu_ok), int(dn_ok), int(cg_ok), max_g, max_p, max_o,
                         max_c);
            ok = false;
        } else {
            std::printf("grouped_moe %-4s gate_up max_abs=%.3g down max_abs=%.3g reduce max_abs=%.3g clamped max_abs=%.3g PASS\n",
                        sp.name, max_g, max_p, max_o, max_c);
        }
        if (ops::ggml::ggml_i8_type_supported(sp.type)) {
            DeviceBuffer xq = DeviceBuffer::allocate(std::size_t(tokens) * k, "gm_xq");
            DeviceBuffer sx = DeviceBuffer::allocate(std::size_t(tokens) * (k / 32) * 4, "gm_sx");
            DeviceBuffer sq = DeviceBuffer::allocate(std::size_t(tokens) * (k / 32) * 4, "gm_sq");
            DeviceBuffer gxq = DeviceBuffer::allocate(std::size_t(routes) * width, "gm_gxq");
            DeviceBuffer gsx = DeviceBuffer::allocate(std::size_t(routes) * (width / 32) * 4,
                                                      "gm_gsx");
            DeviceBuffer gsq = DeviceBuffer::allocate(std::size_t(routes) * (width / 32) * 4,
                                                      "gm_gsq");
            ops::ggml::quantize_x_i8_f32(xd.as<float>(), tokens, k, xq.as<std::int8_t>(),
                                         sx.as<float>(), sq.as<std::int32_t>(), h);
            DeviceBuffer gate_i8 = DeviceBuffer::allocate(std::size_t(routes) * width * 4,
                                                          "gm_gi8");
            DeviceBuffer part_i8 = DeviceBuffer::allocate(std::size_t(routes) * width * 4,
                                                          "gm_pi8");
            const bool igu_ok = ops::ggml::grouped_moe_gate_up_silu_i8_f32(
                sp.type, reinterpret_cast<const void* const*>(ptr_g.data()),
                reinterpret_cast<const void* const*>(ptr_u.data()), counts.as<std::int32_t>(),
                offsets.as<std::int32_t>(), experts, width, k, xq.as<std::int8_t>(),
                sx.as<float>(), sq.as<std::int32_t>(), tokens, 2, ids.as<std::int32_t>(), width,
                gate_i8.as<float>(), h);
            ops::ggml::quantize_x_i8_f32(gate_out.as<float>(), routes, width,
                                         gxq.as<std::int8_t>(), gsx.as<float>(),
                                         gsq.as<std::int32_t>(), h);
            const bool idn_ok = ops::ggml::grouped_moe_down_i8_f32(
                sp.type, reinterpret_cast<const void* const*>(ptr_d.data()),
                counts.as<std::int32_t>(), offsets.as<std::int32_t>(), experts, width, width,
                gxq.as<std::int8_t>(), gsx.as<float>(), gsq.as<std::int32_t>(), 2,
                part_i8.as<float>(), width, h);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            auto gi = d2h<float>(gate_i8, std::size_t(routes) * width, stream);
            auto pi = d2h<float>(part_i8, std::size_t(routes) * width, stream);
            double mgi = 0.0, mpi = 0.0;
            for (std::size_t i = 0; i < gi.size(); ++i) {
                mgi = std::max(mgi, std::fabs(double(gi[i] - got_g[i])));
                mpi = std::max(mpi, std::fabs(double(pi[i] - got_p[i])));
            }
            // A8/dot4 quantizes activations per 32 values; compare against the FP32 grouped
            // result with a relative error bound sized for 8-bit activation rounding.
            const double tgi = 2e-2 + 6e-2 * mag_g;
            const double tpi = 2e-2 + 6e-2 * mag_p;
            if (!igu_ok || !idn_ok || mgi > tgi || mpi > tpi) {
                std::fprintf(stderr,
                             "grouped_moe_i8 %s mismatch gu=%d dn=%d gate=%.6g down=%.6g\n",
                             sp.name, int(igu_ok), int(idn_ok), mgi, mpi);
                ok = false;
            } else {
                std::printf("grouped_moe_i8 %-4s gate_up max_abs=%.3g down max_abs=%.3g PASS\n",
                            sp.name, mgi, mpi);
            }
            // Two-term activation quantization should reduce the error against FP32.
            DeviceBuffer xq0 = DeviceBuffer::allocate(std::size_t(tokens) * k, "gm_xq0");
            DeviceBuffer xq1 = DeviceBuffer::allocate(std::size_t(tokens) * k, "gm_xq1");
            DeviceBuffer sx0 = DeviceBuffer::allocate(std::size_t(tokens) * (k / 32) * 4,
                                                      "gm_sx0");
            DeviceBuffer sx1b = DeviceBuffer::allocate(std::size_t(tokens) * (k / 32) * 4,
                                                       "gm_sx1");
            DeviceBuffer sq0 = DeviceBuffer::allocate(std::size_t(tokens) * (k / 32) * 4,
                                                      "gm_sq0");
            DeviceBuffer sq1 = DeviceBuffer::allocate(std::size_t(tokens) * (k / 32) * 4,
                                                      "gm_sq1");
            DeviceBuffer gxq0 = DeviceBuffer::allocate(std::size_t(routes) * width, "gm_gxq0");
            DeviceBuffer gxq1 = DeviceBuffer::allocate(std::size_t(routes) * width, "gm_gxq1");
            DeviceBuffer gsx0 = DeviceBuffer::allocate(std::size_t(routes) * (width / 32) * 4,
                                                       "gm_gsx0");
            DeviceBuffer gsx1 = DeviceBuffer::allocate(std::size_t(routes) * (width / 32) * 4,
                                                       "gm_gsx1");
            DeviceBuffer gsq0 = DeviceBuffer::allocate(std::size_t(routes) * (width / 32) * 4,
                                                       "gm_gsq0");
            DeviceBuffer gsq1 = DeviceBuffer::allocate(std::size_t(routes) * (width / 32) * 4,
                                                       "gm_gsq1");
            DeviceBuffer gate_x2 = DeviceBuffer::allocate(std::size_t(routes) * width * 4,
                                                          "gm_gx2");
            DeviceBuffer part_x2 = DeviceBuffer::allocate(std::size_t(routes) * width * 4,
                                                          "gm_px2");
            ops::ggml::quantize_x_i8_x2_f32(
                xd.as<float>(), tokens, k, xq0.as<std::int8_t>(), xq1.as<std::int8_t>(),
                sx0.as<float>(), sx1b.as<float>(), sq0.as<std::int32_t>(),
                sq1.as<std::int32_t>(), h);
            const bool x2g_ok = ops::ggml::grouped_moe_gate_up_silu_i8_x2_f32(
                sp.type, reinterpret_cast<const void* const*>(ptr_g.data()),
                reinterpret_cast<const void* const*>(ptr_u.data()), counts.as<std::int32_t>(),
                offsets.as<std::int32_t>(), experts, width, k, xq0.as<std::int8_t>(),
                xq1.as<std::int8_t>(), sx0.as<float>(), sx1b.as<float>(),
                sq0.as<std::int32_t>(), sq1.as<std::int32_t>(), tokens, 2,
                ids.as<std::int32_t>(), width, gate_x2.as<float>(), h);
            ops::ggml::quantize_x_i8_x2_f32(
                gate_out.as<float>(), routes, width, gxq0.as<std::int8_t>(),
                gxq1.as<std::int8_t>(), gsx0.as<float>(), gsx1.as<float>(),
                gsq0.as<std::int32_t>(), gsq1.as<std::int32_t>(), h);
            const bool x2d_ok = ops::ggml::grouped_moe_down_i8_x2_f32(
                sp.type, reinterpret_cast<const void* const*>(ptr_d.data()),
                counts.as<std::int32_t>(), offsets.as<std::int32_t>(), experts, width, width,
                gxq0.as<std::int8_t>(), gxq1.as<std::int8_t>(), gsx0.as<float>(),
                gsx1.as<float>(), gsq0.as<std::int32_t>(), gsq1.as<std::int32_t>(), 2,
                part_x2.as<float>(), width, h);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            auto gx2 = d2h<float>(gate_x2, std::size_t(routes) * width, stream);
            auto px2 = d2h<float>(part_x2, std::size_t(routes) * width, stream);
            double mxg = 0.0, mxp = 0.0;
            for (std::size_t i = 0; i < gx2.size(); ++i) {
                mxg = std::max(mxg, std::fabs(double(gx2[i] - got_g[i])));
                mxp = std::max(mxp, std::fabs(double(px2[i] - got_p[i])));
            }
            const double txg = 2e-2 + 1e-2 * mag_g;
            const double txp = 2e-2 + 1e-2 * mag_p;
            if (!x2g_ok || !x2d_ok || mxg > txg || mxp > txp) {
                std::fprintf(stderr,
                             "grouped_moe_i8_x2 %s mismatch gu=%d dn=%d gate=%.6g down=%.6g\n",
                             sp.name, int(x2g_ok), int(x2d_ok), mxg, mxp);
                ok = false;
            } else {
                std::printf("grouped_moe_i8_x2 %-4s gate_up max_abs=%.3g down max_abs=%.3g PASS\n",
                            sp.name, mxg, mxp);
            }
        }
    }
    return ok;
}

float host_bf16(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) != 0x7f800000u) {
        const std::uint32_t lsb = (u >> 16) & 1u;
        u += 0x7fffu + lsb;
        u &= 0xffff0000u;
    }
    float y = 0.0f;
    std::memcpy(&y, &u, 4);
    return y;
}

bool test_kv_nvfp4_codec(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    auto decode_e4m3_pos = [](int code) -> float {
        const int e = (code >> 3) & 15;
        const int m = code & 7;
        if (e == 0) return std::ldexp(float(m), -9);
        return std::ldexp(1.0f + float(m) / 8.0f, e - 7);
    };
    auto encode_e4m3_rne = [&](float value) -> std::uint8_t {
        const bool neg = std::signbit(value);
        const float mag = std::fabs(value);
        std::uint8_t selected = 0x7e;
        if (mag < 448.0f) {
            for (int upper = 1; upper <= 0x7e; ++upper) {
                const float uv = decode_e4m3_pos(upper);
                if (uv < mag) continue;
                const int lower = upper - 1;
                const float lv = decode_e4m3_pos(lower);
                const float le = mag - lv;
                const float ue = uv - mag;
                selected = static_cast<std::uint8_t>(
                    le < ue ? lower : (ue < le ? upper : ((lower & 1) == 0 ? lower : upper)));
                break;
            }
        }
        return static_cast<std::uint8_t>(selected | (neg ? 0x80 : 0));
    };
    auto decode_e2m1_pos = [](int code) -> float {
        static const float vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        return vals[code & 7];
    };
    auto encode_e2m1_rne = [&](float value) -> std::uint8_t {
        const bool neg = std::signbit(value);
        const float mag = std::fabs(value);
        std::uint8_t selected = 7;
        if (mag < 6.0f) {
            for (int upper = 1; upper <= 7; ++upper) {
                const float uv = decode_e2m1_pos(upper);
                if (uv < mag) continue;
                const int lower = upper - 1;
                const float lv = decode_e2m1_pos(lower);
                const float le = mag - lv;
                const float ue = uv - mag;
                selected = static_cast<std::uint8_t>(
                    le < ue ? lower : (ue < le ? upper : ((lower & 1) == 0 ? lower : upper)));
                break;
            }
        }
        return static_cast<std::uint8_t>(selected | (neg ? 8 : 0));
    };
    auto hadamard_d256 = [](std::vector<float>& values) {
        for (int block = 0; block < 8; ++block) {
            const int block_begin = block * 32;
            for (int stride = 1; stride <= 16; stride <<= 1) {
                for (int base = 0; base < 32; base += 2 * stride) {
                    for (int off = 0; off < stride; ++off) {
                        const int lo = block_begin + base + off;
                        const int hi = lo + stride;
                        const float a = values[lo];
                        const float b = values[hi];
                        values[lo] = a + b;
                        values[hi] = a - b;
                    }
                }
            }
        }
        for (int span = 1; span < 8; span <<= 1) {
            for (int base = 0; base < 8; base += 2 * span) {
                for (int off = 0; off < span; ++off) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int lo = lane + 32 * (base + off);
                        const int hi = lane + 32 * (base + off + span);
                        const float a = values[lo];
                        const float b = values[hi];
                        values[lo] = a + b;
                        values[hi] = a - b;
                    }
                }
            }
        }
        for (float& v : values) v *= 0x1p-4f;
    };
    auto encode_row = [&](const std::vector<float>& rotated, std::vector<std::uint8_t>& codes,
                          std::vector<std::uint8_t>& scales) {
        codes.assign(128, 0);
        scales.assign(16, 0);
        for (int g = 0; g < 16; ++g) {
            const int d0 = g * 16;
            float absmax = 0.0f;
            for (int i = 0; i < 16; ++i) absmax = std::max(absmax, std::fabs(rotated[d0 + i]));
            std::uint8_t sc_code = 0;
            float sc = 0.0f;
            if (absmax != 0.0f) {
                const float bounded = std::fmin(448.0f, std::fmax(std::ldexp(1.0f, -9),
                                                                  absmax / 6.0f));
                sc_code = encode_e4m3_rne(bounded);
                sc = decode_e4m3_pos(sc_code);
            }
            scales[g] = sc_code;
            for (int pair = 0; pair < 8; ++pair) {
                const int d = d0 + 2 * pair;
                const std::uint8_t lo =
                    sc == 0.0f ? 0 : encode_e2m1_rne(rotated[d] / sc);
                const std::uint8_t hi =
                    sc == 0.0f ? 0 : encode_e2m1_rne(rotated[d + 1] / sc);
                codes[g * 8 + pair] = static_cast<std::uint8_t>(lo | (hi << 4));
            }
        }
    };
    auto to_bf16_bits = [](float x) {
        std::uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        if ((u & 0x7f800000u) != 0x7f800000u) {
            const std::uint32_t lsb = (u >> 16) & 1u;
            u += 0x7fffu + lsb;
            u &= 0xffff0000u;
        }
        return static_cast<std::uint16_t>(u >> 16);
    };
    auto from_bf16_bits = [](std::uint16_t bits) {
        const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    bool ok = true;
    // SAW-INT4 attention vs BF16 for dense/Qwen4 256-dim geometry (block H128 + per-head scale).
    {
        const int hd = 256, qh = 16, kvh = 2, tokens = 16, maxctx = 16;
        std::mt19937 rng(6611);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "saw_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "saw_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "saw_v");
        DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "saw_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "saw_vb");
        const std::size_t rb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 48);
        DeviceBuffer kr = DeviceBuffer::allocate(rb, "saw_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(rb, "saw_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "saw_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 4, "saw_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_rot(48, 48, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0);
        ops::ggml::attention_gqa_rot_f32(48, 48, qd.as<float>(), kr.as<std::uint8_t>(),
                                         vr.as<std::uint8_t>(), tokens, 0, maxctx, qh, kvh,
                                         hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_r, q.size(), stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        const double tol = 0.10 + 0.10 * mag;
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "kv saw-int4 attention mismatch max_abs=%.6g mag=%.6g\n",
                         max_abs, mag);
            ok = false;
        } else {
            std::printf("kv saw-int4 attention max_abs=%.4g mag=%.4g PASS\n", max_abs, mag);
        }
    }
    // SAW-INT4 stored codes/scales decode independently to the block-H128 rotated input.
    {
        const int hd = 256;
        std::vector<float> x(static_cast<std::size_t>(hd));
        for (int d = 0; d < hd; ++d)
            x[static_cast<std::size_t>(d)] = 0.5f * std::sin(0.37f * float(d + 1)) +
                                             0.03f * float((d % 7) - 3);
        DeviceBuffer xd = DeviceBuffer::allocate(std::size_t(hd) * 4, "sawc_x");
        DeviceBuffer kc = DeviceBuffer::allocate(ops::ggml::kv_rot_bytes(1, 1, hd, 48), "sawc_k");
        DeviceBuffer vc = DeviceBuffer::allocate(ops::ggml::kv_rot_bytes(1, 1, hd, 48), "sawc_v");
        h2d(xd, x, stream);
        ops::ggml::kv_store_rot(48, 48, kc.as<std::uint8_t>(), vc.as<std::uint8_t>(),
                                xd.as<float>(), xd.as<float>(), 1, 0, 1, hd, 1, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto kb = d2h<std::uint8_t>(kc, ops::ggml::kv_rot_bytes(1, 1, hd, 48), stream);
        float scale = 0.0f, zero = 0.0f;
        std::memcpy(&scale, kb.data() + 128, 4);
        std::memcpy(&zero, kb.data() + 132, 4);
        std::vector<float> dec(static_cast<std::size_t>(hd));
        for (int d = 0; d < hd; ++d) {
            const int r = d / 32, lane = d % 32;
            const std::uint8_t byte = kb[static_cast<std::size_t>(r * 16 + (lane >> 1))];
            const int nib = (lane & 1) ? (byte >> 4) : (byte & 0xF);
            dec[static_cast<std::size_t>(d)] = std::fmaf(float(nib), scale, zero);
        }
        // Reference block-diagonal H128 rotation of x (double precision).
        std::vector<double> y(x.begin(), x.end());
        for (int block = 0; block < hd; block += 128) {
            for (int stride = 1; stride <= 16; stride <<= 1) {
                std::vector<double> old(y.begin() + block, y.begin() + block + 128);
                for (int lane = 0; lane < 32; ++lane) {
                    for (int r = 0; r < 4; ++r) {
                        const int idx = lane + 32 * r;
                        const double own = old[static_cast<std::size_t>(idx)];
                        const double peer =
                            old[static_cast<std::size_t>((lane ^ stride) + 32 * r)];
                        y[static_cast<std::size_t>(block + idx)] =
                            ((lane & stride) == 0) ? (own + peer) : (peer - own);
                    }
                }
            }
            for (int span = 1; span < 4; span <<= 1) {
                for (int base = 0; base < 4; base += 2 * span) {
                    for (int off = 0; off < span; ++off) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int lo = lane + 32 * (base + off);
                            const int hi = lane + 32 * (base + off + span);
                            const double a = y[static_cast<std::size_t>(block + lo)];
                            const double b = y[static_cast<std::size_t>(block + hi)];
                            y[static_cast<std::size_t>(block + lo)] = a + b;
                            y[static_cast<std::size_t>(block + hi)] = a - b;
                        }
                    }
                }
            }
            for (int i = 0; i < 128; ++i)
                y[static_cast<std::size_t>(block + i)] *= 0.08838834764831845;
        }
        double max_err = 0.0, mag = 0.0;
        for (int d = 0; d < hd; ++d) {
            max_err = std::max(max_err, std::fabs(double(dec[static_cast<std::size_t>(d)]) -
                                                  y[static_cast<std::size_t>(d)]));
            mag = std::max(mag, std::fabs(y[static_cast<std::size_t>(d)]));
        }
        if (!(scale > 0.0f) || !(max_err <= 0.05 + 0.05 * mag)) {
            std::fprintf(stderr, "saw-int4 decode oracle mismatch err=%.6g mag=%.6g\n",
                         max_err, mag);
            ok = false;
        } else {
            std::printf("saw-int4 decode oracle max_err=%.4g mag=%.4g PASS\n", max_err, mag);
        }
    }
    // QJL K residual sketch: attention vs BF16 and an estimator unbiasedness test.
    {
        const int hd = 256, qh = 16, kvh = 2, tokens = 16, maxctx = 16;
        std::mt19937 rng(9911);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "qjl_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "qjl_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "qjl_v");
        DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "qjl_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "qjl_vb");
        const std::size_t krb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 64);
        const std::size_t vrb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 16);
        DeviceBuffer kr = DeviceBuffer::allocate(krb, "qjl_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(vrb, "qjl_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "qjl_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 4, "qjl_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_rot(64, 16, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0);
        ops::ggml::attention_gqa_rot_f32(64, 16, qd.as<float>(), kr.as<std::uint8_t>(),
                                         vr.as<std::uint8_t>(), tokens, 0, maxctx, qh, kvh,
                                         hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_r, q.size(), stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        if (!(max_abs <= 0.10 + 0.10 * mag)) {
            std::fprintf(stderr, "kv nvfp4-qjl attention mismatch max_abs=%.6g mag=%.6g\n",
                         max_abs, mag);
            ok = false;
        } else {
            std::printf("kv nvfp4-qjl attention max_abs=%.4g mag=%.4g PASS\n", max_abs,
                        mag);
        }
        // Estimator check over 32 tokens x 8 KV heads with random queries.
        const int ut = 32, uh = 8, umax = 32;
        std::vector<float> uk(std::size_t(ut) * uh * hd),
            uv(std::size_t(ut) * uh * hd);
        for (auto& x : uk) x = dist(rng);
        for (auto& x : uv) x = dist(rng);
        DeviceBuffer ukd = DeviceBuffer::allocate(uk.size() * 4, "qjlu_k");
        DeviceBuffer uvd = DeviceBuffer::allocate(uv.size() * 4, "qjlu_v");
        const std::size_t ukb = ops::ggml::kv_rot_bytes(umax, uh, hd, 64);
        const std::size_t uvb = ops::ggml::kv_rot_bytes(umax, uh, hd, 16);
        DeviceBuffer ukc = DeviceBuffer::allocate(ukb, "qjlu_kc");
        DeviceBuffer uvc = DeviceBuffer::allocate(uvb, "qjlu_vc");
        h2d(ukd, uk, stream);
        h2d(uvd, uv, stream);
        ops::ggml::kv_store_rot(64, 16, ukc.as<std::uint8_t>(), uvc.as<std::uint8_t>(),
                                ukd.as<float>(), uvd.as<float>(), ut, 0, uh, hd, umax, h,
                                0);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto ucache = d2h<std::uint8_t>(ukc, ukb, stream);
        auto e2m1 = [](int code) {
            static const float mags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            const float m = mags[code & 7];
            return (code & 8) ? -m : m;
        };
        const std::size_t u_data = (std::size_t(umax) * uh * hd / 2 + 3) & ~std::size_t(3);
        const std::size_t u_he = std::size_t(umax) * uh;
        const std::size_t u_R = hd / 32;
        const std::size_t u_scales = u_he * u_R * 2;
        const std::size_t u_signs_off = (u_data + u_scales + 3) & ~std::size_t(3);
        const std::size_t u_signs = u_he * u_R * 4;
        const std::size_t u_norms_off = (u_signs_off + u_signs + 3) & ~std::size_t(3);
        auto qsign = [](int d, int hh) {
            std::uint32_t x = (std::uint32_t(d) + 1u) * 0x9E3779B1u ^
                              (std::uint32_t(hh) + 1u) * 0x85EBCA6Bu;
            x ^= x >> 16;
            x *= 0x7FEB352Du;
            x ^= x >> 15;
            x *= 0x846CA68Bu;
            x ^= x >> 16;
            return (x & 1u) ? -1.0f : 1.0f;
        };
        double sum_err = 0.0, sum_abs_qjl = 0.0, sum_abs_base = 0.0, sum_true2 = 0.0;
        int samples = 0;
        for (int t = 0; t < ut; ++t) {
            for (int hh = 0; hh < uh; ++hh) {
                const std::size_t head_index = std::size_t(t) * uh + hh;
                const std::uint8_t* data = ucache.data() + head_index * 128;
                const std::uint8_t* sc = ucache.data() + u_data + head_index * 16;
                const std::uint32_t* sw =
                    reinterpret_cast<const std::uint32_t*>(ucache.data() + u_signs_off) +
                    head_index * 8;
                float norm = 0.0f;
                std::memcpy(&norm, ucache.data() + u_norms_off + head_index * 4, 4);
                std::vector<float> krot(hd), kmse(hd), qv(hd), qrot(hd), sq(hd);
                for (int d = 0; d < hd; ++d)
                    krot[d] = uk[(std::size_t(t) * uh + hh) * hd + d];
                hadamard_d256(krot);
                for (int d = 0; d < hd; ++d) {
                    const int r = d / 32, lane = d % 32;
                    const int code_byte = data[r * 16 + (lane >> 1)];
                    const int nib = (lane & 1) ? (code_byte >> 4) : (code_byte & 0xF);
                    const int g = d / 16;
                    const float s = sc[g] == 0 ? 0.0f : decode_e4m3_pos(sc[g]);
                    kmse[d] = e2m1(nib) * s;
                }
                for (int d = 0; d < hd; ++d) qv[d] = dist(rng);
                qrot = qv;
                hadamard_d256(qrot);
                for (int d = 0; d < hd; ++d) sq[d] = qrot[d] * qsign(d, hh);
                hadamard_d256(sq);
                double base = 0.0, corr = 0.0, truth = 0.0;
                const double factor =
                    std::sqrt(3.14159265358979323846 / (2.0 * hd));
                for (int d = 0; d < hd; ++d) {
                    base += double(qrot[d]) * double(kmse[d]);
                    truth += double(qrot[d]) * double(krot[d]);
                    const int r = d / 32, lane = d % 32;
                    const float sgn = ((sw[r] >> lane) & 1u) ? 1.0f : -1.0f;
                    corr += double(sq[d]) * double(sgn);
                }
                const double est = base + factor * double(norm) * corr;
                sum_err += est - truth;
                sum_abs_qjl += std::fabs(est - truth);
                sum_abs_base += std::fabs(base - truth);
                sum_true2 += truth * truth;
                ++samples;
            }
        }
        const double mean_err = sum_err / samples;
        const double rms_true = std::sqrt(sum_true2 / samples);
        if (!(std::fabs(mean_err) <= 0.05 * rms_true + 1e-3)) {
            std::fprintf(stderr, "qjl estimator biased: mean_err=%.6g rms_true=%.6g\n",
                         mean_err, rms_true);
            ok = false;
        } else {
            std::printf("qjl estimator unbiased mean_err=%.4g rms_true=%.4g "
                        "mean_abs base=%.4g qjl=%.4g PASS\n",
                        mean_err, rms_true, sum_abs_base / samples,
                        sum_abs_qjl / samples);
        }
    }
    // Edge-case rotated vector (ties, saturation, zero groups, subnormal scales).
    {
        const int hd = 256, kvh = 1, maxctx = 1;
        std::vector<float> rotated(hd, 0.0f);
        const float table[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6,
                                 -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
        const float ties[16] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5, 6,
                                -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5, -6};
        for (int i = 0; i < 16; ++i) {
            rotated[i] = table[i];
            rotated[16 + i] = ties[i];
            rotated[32 + i] = table[i] * std::ldexp(1.0f, -9);
        }
        // group 5 (80..95) left all zero
        rotated[6 * 16] = 6.375f;      // raw scale 1.0625: E4M3 tie 0x38/0x39
        rotated[6 * 16 + 1] = -3.1875f;
        rotated[7 * 16] = 3072.0f;     // clamp to 448, E2M1 saturation
        rotated[7 * 16 + 1] = -3072.0f;
        for (int i = 2; i < 16; ++i) rotated[7 * 16 + i] = (i & 1 ? -1.0f : 1.0f) * float(i);
        // Public input = H256(rotated) rounded to BF16; device re-rotates it.
        std::vector<float> public_input = rotated;
        hadamard_d256(public_input);
        for (float& x : public_input) x = from_bf16_bits(to_bf16_bits(x));
        std::vector<float> expected_rot = public_input;
        hadamard_d256(expected_rot);
        std::vector<std::uint8_t> exp_codes, exp_scales;
        encode_row(expected_rot, exp_codes, exp_scales);

        DeviceBuffer kd = DeviceBuffer::allocate(std::size_t(hd) * 4, "nv4_k");
        DeviceBuffer vd = DeviceBuffer::allocate(std::size_t(hd) * 4, "nv4_v");
        h2d(kd, public_input, stream);
        h2d(vd, public_input, stream);
        const std::size_t bytes = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 16);
        DeviceBuffer kc = DeviceBuffer::allocate(bytes, "nv4_kc");
        DeviceBuffer vc = DeviceBuffer::allocate(bytes, "nv4_vc");
        ops::ggml::kv_store_rot(16, 16, kc.as<std::uint8_t>(), vc.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), 1, 0, kvh, hd, maxctx, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto kb = d2h<std::uint8_t>(kc, bytes, stream);
        auto vb = d2h<std::uint8_t>(vc, bytes, stream);
        const std::size_t data_bytes = 128;
        bool match = true;
        for (int i = 0; i < 128; ++i)
            if (kb[static_cast<std::size_t>(i)] != exp_codes[static_cast<std::size_t>(i)] ||
                vb[static_cast<std::size_t>(i)] != exp_codes[static_cast<std::size_t>(i)])
                match = false;
        for (int i = 0; i < 16; ++i)
            if (kb[data_bytes + i] != exp_scales[static_cast<std::size_t>(i)] ||
                vb[data_bytes + i] != exp_scales[static_cast<std::size_t>(i)])
                match = false;
        if (!match) {
            std::fprintf(stderr, "nvfp4 codec bytes mismatch vs upstream reference\n");
            ok = false;
        } else {
            std::printf("nvfp4 codec matches upstream byte-exact reference PASS\n");
        }
    }
    // Fixed NVFP4, MSE FlagRot and query-weighted FlagRot attention vs BF16.
    for (int mode : {16, 32, 96}) {
        const int hd = 256, qh = 16, kvh = 2, tokens = 16, maxctx = 16;
        std::mt19937 rng(4401 + mode);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "nv4a_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "nv4a_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "nv4a_v");
        DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "nv4a_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2,
                                                 "nv4a_vb");
        const std::size_t rb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, mode);
        DeviceBuffer kr = DeviceBuffer::allocate(rb, "nv4a_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(rb, "nv4a_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "nv4a_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 4, "nv4a_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_rot(mode, 16, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0, qd.as<float>(), qh);
        ops::ggml::attention_gqa_rot_f32(mode, 16, qd.as<float>(), kr.as<std::uint8_t>(),
                                         vr.as<std::uint8_t>(), tokens, 0, maxctx, qh, kvh,
                                         hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_r, q.size(), stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        const double tol =
            (mode == 32 || mode == 96) ? (0.08 + 0.08 * mag) : (0.10 + 0.10 * mag);
        const char* name = mode == 96 ? "flagrot-qw" : (mode == 32 ? "flagrot" : "nvfp4");
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "kv %s attention mismatch max_abs=%.6g mag=%.6g\n", name,
                         max_abs, mag);
            ok = false;
        } else {
            std::printf("kv %s attention max_abs=%.4g mag=%.4g PASS\n", name, max_abs, mag);
        }
    }
    // KVLinC 2-bit cache: completed 128-token group (channel-wise K, H-rotated token-wise V)
    // plus FP16 residual tail; attention vs BF16 and independent quantizer oracle.
    {
        const int hd = 256, qh = 16, kvh = 2, tokens = 160, maxctx = 256;
        const int R = 8, words = 16, ncg = 2;
        std::mt19937 rng(12801);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kvl_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kvl_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kvl_v");
        const std::size_t flat_bytes = std::size_t(maxctx) * kvh * hd * 2;
        DeviceBuffer kb = DeviceBuffer::allocate(flat_bytes, "kvl_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(flat_bytes, "kvl_vb");
        const std::size_t rb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 128);
        DeviceBuffer kr = DeviceBuffer::allocate(rb, "kvl_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(rb, "kvl_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "kvl_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 4, "kvl_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_rot(128, 128, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0);
        ops::ggml::attention_gqa_rot_f32(128, 128, qd.as<float>(), kr.as<std::uint8_t>(),
                                         vr.as<std::uint8_t>(), tokens, 0, maxctx, qh, kvh,
                                         hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_r, q.size(), stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        const double tol = 0.05 + 0.60 * mag;
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "kv kvlinc attention mismatch max_abs=%.6g mag=%.6g\n",
                         max_abs, mag);
            ok = false;
        } else {
            std::printf("kv kvlinc attention max_abs=%.4g mag=%.4g PASS\n", max_abs, mag);
        }
        auto kbuf = d2h<std::uint8_t>(kr, rb, stream);
        auto vbuf = d2h<std::uint8_t>(vr, rb, stream);
        const std::size_t data_bytes = std::size_t(maxctx) * kvh * (hd / 4);
        const std::size_t scales_off = (data_bytes + 3u) & ~std::size_t(3u);
        const std::size_t k_scales_bytes = 2u * kvh * hd * 4u;
        const std::size_t v_scales_bytes = std::size_t(maxctx) * kvh * ncg * 4u;
        const std::size_t sm = std::max(k_scales_bytes, v_scales_bytes);
        const std::size_t tail_off = (scales_off + sm + 3u) & ~std::size_t(3u);
        const bool layout_ok =
            rb == tail_off + std::size_t(128) * kvh * hd * 2 && tail_off == 36864;
        auto f16 = [](std::uint16_t bits) -> float {
            return __half2float(*reinterpret_cast<const __half*>(&bits));
        };
        auto fwht32 = [](std::vector<float>& x) {
            for (int stride = 1; stride <= 16; stride <<= 1) {
                for (int base = 0; base < 32; base += 2 * stride) {
                    for (int off = 0; off < stride; ++off) {
                        const int lo = base + off;
                        const int hi = lo + stride;
                        const float aa = x[static_cast<std::size_t>(lo)];
                        const float bb = x[static_cast<std::size_t>(hi)];
                        x[static_cast<std::size_t>(lo)] = aa + bb;
                        x[static_cast<std::size_t>(hi)] = aa - bb;
                    }
                }
            }
            for (float& y : x) y *= 0.1767766952966369f;
        };
        auto fwht256 = [&](std::vector<float>& values) {
            for (int block = 0; block < 8; ++block) {
                const int bb = block * 32;
                for (int stride = 1; stride <= 16; stride <<= 1) {
                    for (int base = 0; base < 32; base += 2 * stride) {
                        for (int off = 0; off < stride; ++off) {
                            const int lo = bb + base + off;
                            const int hi = lo + stride;
                            const float aa = values[static_cast<std::size_t>(lo)];
                            const float bv = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = aa + bv;
                            values[static_cast<std::size_t>(hi)] = aa - bv;
                        }
                    }
                }
            }
            for (int span = 1; span < 8; span <<= 1) {
                for (int base = 0; base < 8; base += 2 * span) {
                    for (int off = 0; off < span; ++off) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int lo = lane + 32 * (base + off);
                            const int hi = lane + 32 * (base + off + span);
                            const float aa = values[static_cast<std::size_t>(lo)];
                            const float bv = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = aa + bv;
                            values[static_cast<std::size_t>(hi)] = aa - bv;
                        }
                    }
                }
            }
            for (float& y : values) y *= 0.0625f;
        };
        double k_ratio = 0.0, v_ratio = 0.0;
        double k_max_abs = 0.0, v_max_abs = 0.0;
        for (int t = 0; t < 128; ++t) {
            for (int kh = 0; kh < kvh; ++kh) {
                const std::size_t head_index = std::size_t(t) * kvh + kh;
                std::vector<float> vrot(static_cast<std::size_t>(hd));
                for (int d = 0; d < hd; ++d)
                    vrot[static_cast<std::size_t>(d)] =
                        v[(std::size_t(t) * kvh + kh) * hd + d];
                fwht256(vrot);
                for (int d = 0; d < hd; ++d) {
                    const int r = d / 32;
                    const int lane = d % 32;
                    const std::size_t woff =
                        (head_index * words + std::size_t(2 * r + (lane >> 4))) * 4u;
                    std::uint32_t kw = 0, vw = 0;
                    std::memcpy(&kw, kbuf.data() + woff, 4);
                    std::memcpy(&vw, vbuf.data() + woff, 4);
                    const unsigned kc = (kw >> (2 * (lane & 15))) & 3u;
                    const unsigned vc = (vw >> (2 * (lane & 15))) & 3u;
                    const std::size_t ksidx =
                        scales_off + ((std::size_t(kh) * hd + std::size_t(d)) * 4u);
                    std::uint16_t ksb = 0, kzb = 0;
                    std::memcpy(&ksb, kbuf.data() + ksidx, 2);
                    std::memcpy(&kzb, kbuf.data() + ksidx + 2, 2);
                    const float ks = f16(ksb), kz = f16(kzb);
                    const float kdec = float(kc) * ks + kz;
                    const float korig = k[(std::size_t(t) * kvh + kh) * hd + d];
                    const double kerr = std::fabs(double(kdec - korig));
                    k_max_abs = std::max(k_max_abs, kerr);
                    if (ks > 0.0f) k_ratio = std::max(k_ratio, kerr / double(ks));
                    const std::size_t vsidx =
                        scales_off +
                        ((std::size_t(t) * kvh + kh) * ncg + std::size_t(r / 4)) * 4u;
                    std::uint16_t vsb = 0, vzb = 0;
                    std::memcpy(&vsb, vbuf.data() + vsidx, 2);
                    std::memcpy(&vzb, vbuf.data() + vsidx + 2, 2);
                    const float vs = f16(vsb), vz = f16(vzb);
                    const float vdec = float(vc) * vs + vz;
                    const float vorig = vrot[static_cast<std::size_t>(d)];
                    const double verr = std::fabs(double(vdec - vorig));
                    v_max_abs = std::max(v_max_abs, verr);
                    if (vs > 0.0f) v_ratio = std::max(v_ratio, verr / double(vs));
                }
            }
        }
        // Tail tokens 128..159 must be FP16 originals in slots 0..31.
        bool tail_ok = true;
        for (int t = 128; t < tokens; ++t) {
            const int slot = t % 128;
            for (int kh = 0; kh < kvh; ++kh) {
                std::vector<float> vrot(static_cast<std::size_t>(hd));
                for (int d = 0; d < hd; ++d)
                    vrot[static_cast<std::size_t>(d)] =
                        v[(std::size_t(t) * kvh + kh) * hd + d];
                fwht256(vrot);
                for (int d = 0; d < hd; ++d) {
                    std::uint16_t kb16 = 0, vb16 = 0;
                    const std::size_t idx =
                        tail_off +
                        ((std::size_t(slot) * kvh + kh) * hd + std::size_t(d)) * 2u;
                    std::memcpy(&kb16, kbuf.data() + idx, 2);
                    std::memcpy(&vb16, vbuf.data() + idx, 2);
                    const float korig = k[(std::size_t(t) * kvh + kh) * hd + d];
                    const __half khalf = __float2half_rn(korig);
                    std::uint16_t kexp = 0;
                    std::memcpy(&kexp, &khalf, 2);
                    if (kb16 != kexp) tail_ok = false;
                    const __half vhalf =
                        __float2half_rn(vrot[static_cast<std::size_t>(d)]);
                    std::uint16_t vexp = 0;
                    std::memcpy(&vexp, &vhalf, 2);
                    if (vb16 != vexp) tail_ok = false;
                }
            }
        }
        // Single-token decode oracle: causal attention at token 0 has weight 1 on position 0,
        // so its output must equal the dequantized V of (token 0, kv_head 0) in plain domain.
        std::vector<float> v0_dec(static_cast<std::size_t>(hd));
        for (int d = 0; d < hd; ++d) {
            const int r = d / 32;
            const int lane = d % 32;
            std::uint32_t vw = 0;
            std::memcpy(&vw,
                        vbuf.data() +
                            (std::size_t(2 * r + (lane >> 4))) * 4u,
                        4);
            const unsigned vc = (vw >> (2 * (lane & 15))) & 3u;
            const std::size_t vsidx =
                scales_off + (std::size_t(r / 4) * 4u);
            std::uint16_t vsb = 0, vzb = 0;
            std::memcpy(&vsb, vbuf.data() + vsidx, 2);
            std::memcpy(&vzb, vbuf.data() + vsidx + 2, 2);
            v0_dec[static_cast<std::size_t>(d)] =
                float(vc) * f16(vsb) + f16(vzb);
        }
        std::vector<float> v0_plain = v0_dec;
        fwht256(v0_plain);
        double v0_diff = 0.0, v0_mag = 0.0;
        for (int d = 0; d < hd; ++d) {
            const float got = b[static_cast<std::size_t>(d)];
            v0_diff = std::max(v0_diff,
                               std::fabs(double(got) - double(v0_plain[d])));
            v0_mag = std::max(v0_mag, std::fabs(double(v0_plain[d])));
        }
        auto decode_k_plain = [&](int tt, int kh) {
            std::vector<float> kp(static_cast<std::size_t>(hd));
            for (int d = 0; d < hd; ++d) {
                const int r = d / 32, lane = d % 32;
                const std::size_t woff =
                    ((std::size_t(tt) * kvh + kh) * words +
                     std::size_t(2 * r + (lane >> 4))) * 4u;
                std::uint32_t kw = 0;
                std::memcpy(&kw, kbuf.data() + woff, 4);
                const unsigned kc = (kw >> (2 * (lane & 15))) & 3u;
                const std::size_t ksidx =
                    scales_off + ((std::size_t(tt) / 128 * kvh + kh) * hd +
                                  std::size_t(d)) * 4u;
                std::uint16_t ksb = 0, kzb = 0;
                std::memcpy(&ksb, kbuf.data() + ksidx, 2);
                std::memcpy(&kzb, kbuf.data() + ksidx + 2, 2);
                kp[static_cast<std::size_t>(d)] = float(kc) * f16(ksb) + f16(kzb);
            }
            return kp;
        };
        auto decode_v_plain = [&](int tt, int kh) {
            std::vector<float> vr(static_cast<std::size_t>(hd));
            if (tt < 128) {
                for (int d = 0; d < hd; ++d) {
                    const int r = d / 32, lane = d % 32;
                    const std::size_t woff =
                        ((std::size_t(tt) * kvh + kh) * words +
                         std::size_t(2 * r + (lane >> 4))) * 4u;
                    std::uint32_t vw = 0;
                    std::memcpy(&vw, vbuf.data() + woff, 4);
                    const unsigned vc = (vw >> (2 * (lane & 15))) & 3u;
                    const std::size_t vsidx =
                        scales_off +
                        ((std::size_t(tt) * kvh + kh) * ncg + std::size_t(r / 4)) * 4u;
                    std::uint16_t vsb = 0, vzb = 0;
                    std::memcpy(&vsb, vbuf.data() + vsidx, 2);
                    std::memcpy(&vzb, vbuf.data() + vsidx + 2, 2);
                    vr[static_cast<std::size_t>(d)] =
                        float(vc) * f16(vsb) + f16(vzb);
                }
            } else {
                const int slot = tt % 128;
                for (int d = 0; d < hd; ++d) {
                    const std::size_t idx =
                        tail_off +
                        ((std::size_t(slot) * kvh + kh) * hd + std::size_t(d)) * 2u;
                    std::uint16_t vb = 0;
                    std::memcpy(&vb, vbuf.data() + idx, 2);
                    vr[static_cast<std::size_t>(d)] = f16(vb);
                }
            }
            fwht256(vr);
            return vr;
        };
        const auto k0 = decode_k_plain(0, 0);
        const auto k1 = decode_k_plain(1, 0);
        const auto vp0 = decode_v_plain(0, 0);
        const auto vp1 = decode_v_plain(1, 0);
        const float* q1 = q.data() + std::size_t(1) * qh * hd;
        float s0 = 0.0f, s1 = 0.0f;
        for (int d = 0; d < hd; ++d) {
            s0 += q1[d] * k0[static_cast<std::size_t>(d)];
            s1 += q1[d] * k1[static_cast<std::size_t>(d)];
        }
        s0 *= 0.0625f;
        s1 *= 0.0625f;
        const float mx = std::max(s0, s1);
        const float w0 = std::exp(s0 - mx), w1e = std::exp(s1 - mx);
        const float invw = 1.0f / (w0 + w1e);
        double t1_diff = 0.0;
        for (int d = 0; d < hd; ++d) {
            const float got = b[std::size_t(1) * qh * hd + d];
            const float expv =
                (w0 * vp0[static_cast<std::size_t>(d)] +
                 w1e * vp1[static_cast<std::size_t>(d)]) *
                invw;
            t1_diff = std::max(t1_diff, std::fabs(double(got) - double(expv)));
        }
        if (!layout_ok || !tail_ok || !(k_ratio <= 0.65) || !(v_ratio <= 0.65) ||
            v0_diff > 1e-5 || t1_diff > 1e-4) {
            std::fprintf(stderr,
                         "kv kvlinc oracle mismatch layout=%d tail=%d k_ratio=%.4g "
                         "v_ratio=%.4g k_abs=%.4g v_abs=%.4g token0=%.4g token1=%.4g\n",
                         int(layout_ok), int(tail_ok), k_ratio, v_ratio, k_max_abs,
                         v_max_abs, v0_diff, t1_diff);
            ok = false;
        } else {
            std::printf("kv kvlinc oracle k_err_ratio=%.4g v_err_ratio=%.4g layout=%zu "
                        "token0_diff=%.3g token1_diff=%.3g PASS\n",
                        k_ratio, v_ratio, rb, v0_diff, t1_diff);
        }
    }
    // KVLinC-QJL training-free residual correction: sketch stored at finalize from the
    // residual between FP16 tail K and channel-wise quantized Kq, applied to quantized scores.
    {
        const int hd = 256, qh = 16, kvh = 2, tokens = 160, maxctx = 256;
        const int R = 8, words = 16, ncg = 2;
        std::mt19937 rng(12901);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "kqj_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "kqj_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "kqj_v");
        const std::size_t flat_bytes = std::size_t(maxctx) * kvh * hd * 2;
        DeviceBuffer kb = DeviceBuffer::allocate(flat_bytes, "kqj_kb");
        DeviceBuffer vb = DeviceBuffer::allocate(flat_bytes, "kqj_vb");
        const std::size_t krb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 129);
        const std::size_t vrb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 128);
        DeviceBuffer kr = DeviceBuffer::allocate(krb, "kqj_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(vrb, "kqj_vr");
        DeviceBuffer out_b = DeviceBuffer::allocate(q.size() * 4, "kqj_ob");
        DeviceBuffer out_r = DeviceBuffer::allocate(q.size() * 4, "kqj_or");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
                                 kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                 h);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kb.as<std::uint16_t>(),
                                     vb.as<std::uint16_t>(), tokens, 0, maxctx, qh, kvh, hd,
                                     out_b.as<float>(), h);
        ops::ggml::kv_store_rot(129, 128, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0);
        ops::ggml::attention_gqa_rot_f32(129, 128, qd.as<float>(), kr.as<std::uint8_t>(),
                                         vr.as<std::uint8_t>(), tokens, 0, maxctx, qh, kvh,
                                         hd, out_r.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto a = d2h<float>(out_b, q.size(), stream);
        auto b = d2h<float>(out_r, q.size(), stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - double(b[i])));
            mag = std::max(mag, std::fabs(double(a[i])));
        }
        if (!(max_abs <= 0.05 + 0.60 * mag)) {
            std::fprintf(stderr, "kv kvlinc-qjl attention mismatch max_abs=%.6g mag=%.6g\n",
                         max_abs, mag);
            ok = false;
        } else {
            std::printf("kv kvlinc-qjl attention max_abs=%.4g mag=%.4g PASS\n", max_abs,
                        mag);
        }
        auto kbuf = d2h<std::uint8_t>(kr, krb, stream);
        auto vbuf = d2h<std::uint8_t>(vr, vrb, stream);
        const std::size_t data_bytes = std::size_t(maxctx) * kvh * (hd / 4);
        const std::size_t scales_off = (data_bytes + 3u) & ~std::size_t(3u);
        const std::size_t base_total = 167936u;
        const std::size_t sketch_off = base_total;
        const std::size_t norms_off =
            sketch_off + std::size_t(maxctx) * kvh * R * 4u;
        const bool layout_ok = krb == base_total + std::size_t(maxctx) * kvh * (R * 4 + 4) &&
                               vrb == base_total && sketch_off == 167936u;
        auto f16 = [](std::uint16_t bits) -> float {
            return __half2float(*reinterpret_cast<const __half*>(&bits));
        };
        auto fwht32 = [](std::vector<float>& x) {
            for (int stride = 1; stride <= 16; stride <<= 1)
                for (int base = 0; base < 32; base += 2 * stride)
                    for (int off = 0; off < stride; ++off) {
                        const int lo = base + off, hi = lo + stride;
                        const float aa = x[static_cast<std::size_t>(lo)];
                        const float bb = x[static_cast<std::size_t>(hi)];
                        x[static_cast<std::size_t>(lo)] = aa + bb;
                        x[static_cast<std::size_t>(hi)] = aa - bb;
                    }
            for (float& y : x) y *= 0.1767766952966369f;
        };
        auto fwht256 = [&](std::vector<float>& values) {
            for (int block = 0; block < 8; ++block) {
                const int bb = block * 32;
                for (int stride = 1; stride <= 16; stride <<= 1)
                    for (int base = 0; base < 32; base += 2 * stride)
                        for (int off = 0; off < stride; ++off) {
                            const int lo = bb + base + off, hi = lo + stride;
                            const float aa = values[static_cast<std::size_t>(lo)];
                            const float bv = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = aa + bv;
                            values[static_cast<std::size_t>(hi)] = aa - bv;
                        }
            }
            for (int span = 1; span < 8; span <<= 1)
                for (int base = 0; base < 8; base += 2 * span)
                    for (int off = 0; off < span; ++off)
                        for (int lane = 0; lane < 32; ++lane) {
                            const int lo = lane + 32 * (base + off);
                            const int hi = lane + 32 * (base + off + span);
                            const float aa = values[static_cast<std::size_t>(lo)];
                            const float bv = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = aa + bv;
                            values[static_cast<std::size_t>(hi)] = aa - bv;
                        }
            for (float& y : values) y *= 0.0625f;
        };
        auto qsign = [](int d, int h) -> float {
            std::uint32_t x = (std::uint32_t(d) + 1u) * 0x9E3779B1u ^
                              (std::uint32_t(h) + 1u) * 0x85EBCA6Bu;
            x ^= x >> 16;
            x *= 0x7FEB352Du;
            x ^= x >> 15;
            x *= 0x846CA68Bu;
            x ^= x >> 16;
            return (x & 1u) ? -1.0f : 1.0f;
        };
        auto decode_kq = [&](int tt, int kh) {
            std::vector<float> kp(static_cast<std::size_t>(hd));
            for (int d = 0; d < hd; ++d) {
                const int r = d / 32, lane = d % 32;
                const std::size_t woff =
                    ((std::size_t(tt) * kvh + kh) * words +
                     std::size_t(2 * r + (lane >> 4))) * 4u;
                std::uint32_t kw = 0;
                std::memcpy(&kw, kbuf.data() + woff, 4);
                const unsigned kc = (kw >> (2 * (lane & 15))) & 3u;
                const std::size_t ksidx =
                    scales_off +
                    ((std::size_t(tt) / 128 * kvh + kh) * hd + std::size_t(d)) * 4u;
                std::uint16_t ksb = 0, kzb = 0;
                std::memcpy(&ksb, kbuf.data() + ksidx, 2);
                std::memcpy(&kzb, kbuf.data() + ksidx + 2, 2);
                kp[static_cast<std::size_t>(d)] = float(kc) * f16(ksb) + f16(kzb);
            }
            return kp;
        };
        double norm_rel = 0.0, sign_mismatch = 0.0;
        int sign_checked = 0;
        for (int tt : {0, 1, 17, 127}) {
            const auto kq = decode_kq(tt, 0);
            std::vector<float> e(static_cast<std::size_t>(hd));
            double norm2 = 0.0;
            for (int d = 0; d < hd; ++d) {
                const float orig = k[(std::size_t(tt) * kvh) * hd + d];
                const __half kh = __float2half_rn(orig);
                const float orig16 = f16([&] {
                    std::uint16_t u = 0;
                    std::memcpy(&u, &kh, 2);
                    return u;
                }());
                e[static_cast<std::size_t>(d)] = orig16 - kq[static_cast<std::size_t>(d)];
                norm2 += double(e[static_cast<std::size_t>(d)]) *
                         double(e[static_cast<std::size_t>(d)]);
            }
            float norm_stored = 0.0f;
            std::memcpy(&norm_stored,
                        kbuf.data() + norms_off +
                            (std::size_t(tt) * kvh) * 4u,
                        4);
            norm_rel = std::max(norm_rel,
                                std::fabs(double(norm_stored) - std::sqrt(norm2)) /
                                    std::max(1e-6, std::sqrt(norm2)));
            for (int d = 0; d < hd; ++d)
                e[static_cast<std::size_t>(d)] *= qsign(d, 0);
            fwht256(e);
            for (int r = 0; r < R; ++r) {
                std::uint32_t mask = 0;
                std::memcpy(&mask,
                            kbuf.data() + sketch_off +
                                ((std::size_t(tt) * kvh) * R + std::size_t(r)) * 4u,
                            4);
                for (int lane = 0; lane < 32; ++lane) {
                    const int d = 32 * r + lane;
                    const bool want = e[static_cast<std::size_t>(d)] >= 0.0f;
                    const bool got = ((mask >> lane) & 1u) != 0;
                    if (want != got) ++sign_mismatch;
                    ++sign_checked;
                }
            }
        }
        // Attention oracle for token 1 / qhead 0: exact QJL-corrected score then softmax.
        auto decode_vp = [&](int tt) {
            std::vector<float> vr(static_cast<std::size_t>(hd));
            if (tt < 128) {
                for (int d = 0; d < hd; ++d) {
                    const int r = d / 32, lane = d % 32;
                    const std::size_t woff =
                        ((std::size_t(tt) * kvh) * words +
                         std::size_t(2 * r + (lane >> 4))) * 4u;
                    std::uint32_t vw = 0;
                    std::memcpy(&vw, vbuf.data() + woff, 4);
                    const unsigned vc = (vw >> (2 * (lane & 15))) & 3u;
                    const std::size_t vsidx =
                        scales_off + (std::size_t(tt) * kvh * ncg + std::size_t(r / 4)) * 4u;
                    std::uint16_t vsb = 0, vzb = 0;
                    std::memcpy(&vsb, vbuf.data() + vsidx, 2);
                    std::memcpy(&vzb, vbuf.data() + vsidx + 2, 2);
                    vr[static_cast<std::size_t>(d)] =
                        float(vc) * f16(vsb) + f16(vzb);
                }
            } else {
                const int slot = tt % 128;
                for (int d = 0; d < hd; ++d) {
                    const std::size_t idx =
                        36864 +
                        ((std::size_t(slot) * kvh) * hd + std::size_t(d)) * 2u;
                    std::uint16_t vb16 = 0;
                    std::memcpy(&vb16, vbuf.data() + idx, 2);
                    vr[static_cast<std::size_t>(d)] = f16(vb16);
                }
            }
            fwht256(vr);
            return vr;
        };
        const auto kq0 = decode_kq(0, 0);
        const auto kq1 = decode_kq(1, 0);
        const auto vp0 = decode_vp(0);
        const auto vp1 = decode_vp(1);
        const float* q1 = q.data() + std::size_t(1) * qh * hd;
        std::vector<float> q1sq(static_cast<std::size_t>(hd));
        for (int d = 0; d < hd; ++d)
            q1sq[static_cast<std::size_t>(d)] =
                q1[d] * qsign(d, 0);
        fwht256(q1sq);
        auto qjl_score = [&](int tt, const std::vector<float>& kq) {
            double base = 0.0, corr = 0.0;
            for (int d = 0; d < hd; ++d)
                base += double(q1[d]) * double(kq[static_cast<std::size_t>(d)]);
            for (int r = 0; r < R; ++r) {
                std::uint32_t mask = 0;
                std::memcpy(&mask,
                            kbuf.data() + sketch_off +
                                (std::size_t(tt) * kvh * R + std::size_t(r)) * 4u,
                            4);
                for (int lane = 0; lane < 32; ++lane) {
                    const int d = 32 * r + lane;
                    const float sgn = ((mask >> lane) & 1u) ? 1.0f : -1.0f;
                    corr += double(q1sq[static_cast<std::size_t>(d)]) * double(sgn);
                }
            }
            float norm = 0.0f;
            std::memcpy(&norm,
                        kbuf.data() + norms_off + std::size_t(tt) * kvh * 4u,
                        4);
            const double factor = std::sqrt(3.14159265358979323846 / (2.0 * hd));
            return (base + factor * double(norm) * corr) * 0.0625;
        };
        const double s0 = qjl_score(0, kq0);
        const double s1 = qjl_score(1, kq1);
        const double mx = std::max(s0, s1);
        const double w0 = std::exp(s0 - mx), w1e = std::exp(s1 - mx);
        const double invw = 1.0 / (w0 + w1e);
        double t1_diff = 0.0;
        for (int d = 0; d < hd; ++d) {
            const double expv =
                (w0 * double(vp0[static_cast<std::size_t>(d)]) +
                 w1e * double(vp1[static_cast<std::size_t>(d)])) *
                invw;
            const double got = double(b[std::size_t(1) * qh * hd + std::size_t(d)]);
            t1_diff = std::max(t1_diff, std::fabs(got - expv));
        }
        const double sign_rate = sign_checked > 0
                                     ? sign_mismatch / double(sign_checked)
                                     : 1.0;
        if (!layout_ok || !(norm_rel <= 2e-3) || !(sign_rate <= 0.01) ||
            !(t1_diff <= 1e-4)) {
            std::fprintf(stderr,
                         "kv kvlinc-qjl oracle mismatch layout=%d norm_rel=%.4g "
                         "sign_mismatch_rate=%.4g token1=%.4g\n",
                         int(layout_ok), norm_rel, sign_rate, t1_diff);
            ok = false;
        } else {
            std::printf("kv kvlinc-qjl oracle norm_rel=%.4g sign_rate=%.4g token1=%.4g "
                        "layout=%zu PASS\n",
                        norm_rel, sign_rate, t1_diff, krb);
        }
    }
    // Query-moment weighted FlagRot oracle. The stored K flags/codes must minimize the
    // same-token GQA query-moment objective e^T M e compared with unweighted-MSE flags,
    // while V bytes stay identical.
    {
        const int hd = 256, qh = 16, kvh = 2, R = 8, tokens = 8, maxctx = 8;
        const int group = qh / kvh;
        std::mt19937 rng(7731);
        std::normal_distribution<float> dist(0.0f, 0.8f);
        std::vector<float> q(std::size_t(tokens) * qh * hd),
            k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "fqw_q");
        DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "fqw_k");
        DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "fqw_v");
        const std::size_t rb = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 32);
        const std::size_t rb_qw = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, 96);
        DeviceBuffer km = DeviceBuffer::allocate(rb, "fqw_km");
        DeviceBuffer vm = DeviceBuffer::allocate(rb, "fqw_vm");
        DeviceBuffer kq = DeviceBuffer::allocate(rb_qw, "fqw_kq");
        DeviceBuffer vq = DeviceBuffer::allocate(rb_qw, "fqw_vq");
        h2d(qd, q, stream);
        h2d(kd, k, stream);
        h2d(vd, v, stream);
        ops::ggml::kv_store_rot(32, 16, km.as<std::uint8_t>(), vm.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0);
        ops::ggml::kv_store_rot(96, 16, kq.as<std::uint8_t>(), vq.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0, qd.as<float>(), qh);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto mb = d2h<std::uint8_t>(km, rb, stream);
        auto vb = d2h<std::uint8_t>(vm, rb, stream);
        auto qb = d2h<std::uint8_t>(kq, rb_qw, stream);
        auto vqb = d2h<std::uint8_t>(vq, rb_qw, stream);
        auto fwht32 = [](std::vector<float>& x) {
            for (int stride = 1; stride <= 16; stride <<= 1) {
                for (int base = 0; base < 32; base += 2 * stride) {
                    for (int off = 0; off < stride; ++off) {
                        const int lo = base + off;
                        const int hi = lo + stride;
                        const float a = x[static_cast<std::size_t>(lo)];
                        const float b = x[static_cast<std::size_t>(hi)];
                        x[static_cast<std::size_t>(lo)] = a + b;
                        x[static_cast<std::size_t>(hi)] = a - b;
                    }
                }
            }
            for (float& y : x) y *= 0.1767766952966369f; // 1/sqrt(32)
        };
        auto fwht256 = [&](std::vector<float>& values) {
            for (int block = 0; block < 8; ++block) {
                const int bb = block * 32;
                for (int stride = 1; stride <= 16; stride <<= 1) {
                    for (int base = 0; base < 32; base += 2 * stride) {
                        for (int off = 0; off < stride; ++off) {
                            const int lo = bb + base + off;
                            const int hi = lo + stride;
                            const float a = values[static_cast<std::size_t>(lo)];
                            const float b = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = a + b;
                            values[static_cast<std::size_t>(hi)] = a - b;
                        }
                    }
                }
            }
            for (int span = 1; span < 8; span <<= 1) {
                for (int base = 0; base < 8; base += 2 * span) {
                    for (int off = 0; off < span; ++off) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int lo = lane + 32 * (base + off);
                            const int hi = lane + 32 * (base + off + span);
                            const float a = values[static_cast<std::size_t>(lo)];
                            const float b = values[static_cast<std::size_t>(hi)];
                            values[static_cast<std::size_t>(lo)] = a + b;
                            values[static_cast<std::size_t>(hi)] = a - b;
                        }
                    }
                }
            }
            for (float& y : values) y *= 0.0625f;
        };
        const std::size_t data_bytes =
            (std::size_t(maxctx) * std::size_t(kvh) * std::size_t(R * 16) + 3u) &
            ~std::size_t(3u);
        auto selection_objective = [&](const std::vector<std::uint8_t>& buf, int t,
                                       int kh) -> double {
            const std::size_t head_index = std::size_t(t) * std::size_t(kvh) + kh;
            const std::uint8_t* data = buf.data() + head_index * std::size_t(R * 16);
            const std::uint8_t* scales =
                buf.data() + data_bytes + head_index * std::size_t(R * 2);
            const bool whole = (scales[2 * R - 1] & 0x80u) != 0;
            double err = 0.0;
            if (whole) {
                std::vector<float> kw(256), kdeq(256);
                for (int d = 0; d < hd; ++d)
                    kw[static_cast<std::size_t>(d)] =
                        k[(head_index * std::size_t(hd)) + std::size_t(d)];
                fwht256(kw);
                for (int d = 0; d < hd; ++d) {
                    const int r = d / 32;
                    const int lane = d % 32;
                    const std::uint8_t byte =
                        data[static_cast<std::size_t>(r * 16 + (lane >> 1))];
                    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4)
                                                    : (unsigned(byte) & 0xFu);
                    const unsigned sc =
                        scales[static_cast<std::size_t>(2 * r + (lane >> 4))] & 0x7Fu;
                    kdeq[static_cast<std::size_t>(d)] =
                        e2m1_table(nib) * ue4m3_table(sc);
                }
                for (int g = 0; g < group; ++g) {
                    const std::size_t qh_off =
                        (std::size_t(t) * qh + std::size_t(kh * group + g)) * hd;
                    std::vector<float> qw(256);
                    for (int d = 0; d < hd; ++d)
                        qw[static_cast<std::size_t>(d)] = q[qh_off + std::size_t(d)];
                    fwht256(qw);
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d)
                        dot += double(qw[static_cast<std::size_t>(d)]) *
                               double(kw[static_cast<std::size_t>(d)] -
                                      kdeq[static_cast<std::size_t>(d)]);
                    err += dot * dot;
                }
            } else {
                for (int r = 0; r < R; ++r) {
                    const bool pf = (scales[2 * r] & 0x80u) != 0;
                    std::vector<float> kp(32), kdeq(32), e(32);
                    for (int lane = 0; lane < 32; ++lane)
                        kp[static_cast<std::size_t>(lane)] =
                            k[head_index * std::size_t(hd) +
                              std::size_t(32 * r + lane)];
                    if (pf) fwht32(kp);
                    for (int lane = 0; lane < 32; ++lane) {
                        const std::uint8_t byte =
                            data[static_cast<std::size_t>(r * 16 + (lane >> 1))];
                        const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4)
                                                        : (unsigned(byte) & 0xFu);
                        const unsigned sc =
                            scales[static_cast<std::size_t>(2 * r + (lane >> 4))] & 0x7Fu;
                        kdeq[static_cast<std::size_t>(lane)] =
                            e2m1_table(nib) * ue4m3_table(sc);
                        e[static_cast<std::size_t>(lane)] =
                            kp[static_cast<std::size_t>(lane)] -
                            kdeq[static_cast<std::size_t>(lane)];
                    }
                    for (int g = 0; g < group; ++g) {
                        const std::size_t qh_off =
                            (std::size_t(t) * qh + std::size_t(kh * group + g)) * hd;
                        std::vector<float> qp(32);
                        for (int lane = 0; lane < 32; ++lane)
                            qp[static_cast<std::size_t>(lane)] =
                                q[qh_off + std::size_t(32 * r + lane)];
                        if (pf) fwht32(qp);
                        double dot = 0.0;
                        for (int lane = 0; lane < 32; ++lane)
                            dot += double(qp[static_cast<std::size_t>(lane)]) *
                                   double(e[static_cast<std::size_t>(lane)]);
                        err += dot * dot;
                    }
                }
            }
            return err;
        };
        double obj_mse = 0.0, obj_qw = 0.0;
        int flag_diff = 0;
        for (int t = 0; t < tokens; ++t) {
            for (int kh = 0; kh < kvh; ++kh) {
                obj_mse += selection_objective(mb, t, kh);
                obj_qw += selection_objective(qb, t, kh);
                const std::size_t hi = std::size_t(t) * std::size_t(kvh) + kh;
                for (int r = 0; r < R; ++r) {
                    const std::uint8_t fm =
                        mb[data_bytes + hi * std::size_t(R * 2) + std::size_t(2 * r)] &
                        0x80u;
                    const std::uint8_t fq =
                        qb[data_bytes + hi * std::size_t(R * 2) + std::size_t(2 * r)] &
                        0x80u;
                    if (fm != fq) ++flag_diff;
                }
                if (((mb[data_bytes + hi * std::size_t(R * 2) + std::size_t(2 * R - 1)] ^
                      qb[data_bytes + hi * std::size_t(R * 2) + std::size_t(2 * R - 1)]) &
                     0x80u) != 0)
                    ++flag_diff;
            }
        }
        const bool v_same = vb == vqb;
        if (rb != rb_qw || !v_same || flag_diff == 0 ||
            !(obj_qw <= obj_mse * 1.0001 + 1e-6) || !(obj_qw < obj_mse)) {
            std::fprintf(stderr,
                         "flagrot-qw selection oracle mismatch rb=%zu/%zu v_same=%d "
                         "flag_diff=%d obj_mse=%.6g obj_qw=%.6g\n",
                         rb, rb_qw, int(v_same), flag_diff, obj_mse, obj_qw);
            ok = false;
        } else {
            std::printf("flagrot-qw selection oracle flag_diff=%d obj_mse=%.4g obj_qw=%.4g "
                        "PASS\n",
                        flag_diff, obj_mse, obj_qw);
        }
    }
    return ok;
}

bool test_laguna_ops(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    std::mt19937 rng(9091);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    bool ok = true;

    // Sigmoid routing with selection bias, unbiased top-k weights, normalization and scale.
    {
        const int tokens = 2, E = 256, topk = 10;
        const float scale = 2.5f;
        std::vector<float> logits(tokens * E), bias(E);
        for (auto& x : logits) x = nd(rng) * 2.0f;
        for (auto& x : bias) x = nd(rng) * 0.1f;
        DeviceBuffer ld = DeviceBuffer::allocate(logits.size() * 4, "lg_logits");
        DeviceBuffer bd = DeviceBuffer::allocate(bias.size() * 4, "lg_bias");
        DeviceBuffer idsd = DeviceBuffer::allocate(tokens * topk * 4, "lg_ids");
        DeviceBuffer wd = DeviceBuffer::allocate(tokens * topk * 4, "lg_w");
        h2d(ld, logits, stream);
        h2d(bd, bias, stream);
        ops::ggml::route_sigmoid_topk_f32(ld.as<float>(), bd.as<float>(), tokens, E, topk, true,
                                          scale, idsd.as<std::int32_t>(), wd.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto ids = d2h<std::int32_t>(idsd, tokens * topk, stream);
        auto w = d2h<float>(wd, tokens * topk, stream);
        double max_w = 0.0;
        for (int t = 0; t < tokens; ++t) {
            std::vector<float> score(E);
            std::vector<int> order(E);
            for (int e = 0; e < E; ++e) {
                score[e] = 1.0f / (1.0f + std::exp(-logits[t * E + e]));
                order[e] = e;
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const float sa = score[a] + bias[a], sb = score[b] + bias[b];
                if (sa != sb) return sa > sb;
                return a < b;
            });
            float sum = 0.0f;
            for (int k = 0; k < topk; ++k) sum += score[order[k]];
            for (int k = 0; k < topk; ++k) {
                if (ids[t * topk + k] != order[k]) ok = false;
                const float ref = score[order[k]] / sum * scale;
                max_w = std::max(max_w, std::fabs(double(w[t * topk + k] - ref)));
            }
        }
        if (max_w > 1e-5) ok = false;
        std::printf("laguna route_sigmoid_topk max_w=%.3g %s\n", max_w, max_w <= 1e-5 ? "PASS" : "FAIL");
    }

    // Softplus per-head attention output gate.
    {
        const int tokens = 3, heads = 5, head_dim = 128;
        std::vector<float> out(tokens * heads * head_dim), gate(tokens * heads);
        for (auto& x : out) x = nd(rng);
        for (auto& x : gate) x = nd(rng) * 3.0f;
        DeviceBuffer od = DeviceBuffer::allocate(out.size() * 4, "lg_attn");
        DeviceBuffer gd = DeviceBuffer::allocate(gate.size() * 4, "lg_gate");
        h2d(od, out, stream);
        h2d(gd, gate, stream);
        ops::ggml::attn_gate_softplus_mul_f32(od.as<float>(), gd.as<float>(), tokens, heads,
                                              head_dim, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(od, out.size(), stream);
        double max_e = 0.0;
        for (int th = 0; th < tokens * heads; ++th) {
            const float g = gate[std::size_t(th)];
            const float sp = g > 20.0f ? g : std::log1p(std::exp(g));
            for (int d = 0; d < head_dim; ++d)
                max_e = std::max(max_e, std::fabs(double(got[std::size_t(th) * head_dim + d] -
                                                         out[std::size_t(th) * head_dim + d] * sp)));
        }
        if (max_e > 1e-5) ok = false;
        std::printf("laguna attn_gate_softplus max_abs=%.3g %s\n", max_e,
                    max_e <= 1e-5 ? "PASS" : "FAIL");
    }

    // Partial NEOX RoPE with YaRN magnitude scale.
    {
        const int tokens = 2, heads = 3, head_dim = 128, rope_dim = 64, pos0 = 5;
        const float rope_scale = 1.34657359f;
        std::vector<float> x(tokens * heads * head_dim);
        for (auto& v : x) v = nd(rng);
        std::vector<float> inv(rope_dim / 2);
        for (int p = 0; p < rope_dim / 2; ++p)
            inv[std::size_t(p)] = static_cast<float>(1.0 / std::pow(500000.0, 2.0 * p / double(rope_dim)));
        DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "lg_rope_x");
        DeviceBuffer fd = DeviceBuffer::allocate(inv.size() * 4, "lg_rope_f");
        h2d(xd, x, stream);
        h2d(fd, inv, stream);
        ops::ggml::rope_pos_f32(xd.as<float>(), pos0, tokens, heads, head_dim, 0, rope_dim,
                                fd.as<float>(), false, h, 0, 0, rope_scale);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(xd, x.size(), stream);
        auto ref = x;
        for (int t = 0; t < tokens; ++t) {
            for (int hh = 0; hh < heads; ++hh) {
                float* r = ref.data() + (std::size_t(t) * heads + hh) * head_dim;
                for (int p = 0; p < rope_dim / 2; ++p) {
                    const float angle = float(pos0 + t) * inv[std::size_t(p)];
                    const float c = std::cos(angle) * rope_scale;
                    const float s = std::sin(angle) * rope_scale;
                    const float x0 = r[p], x1 = r[p + rope_dim / 2];
                    r[p] = x0 * c - x1 * s;
                    r[p + rope_dim / 2] = x0 * s + x1 * c;
                }
            }
        }
        double max_e = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
            max_e = std::max(max_e, std::fabs(double(got[i] - ref[i])));
        if (max_e > 1e-5) ok = false;
        std::printf("laguna rope_partial_scale max_abs=%.3g %s\n", max_e,
                    max_e <= 1e-5 ? "PASS" : "FAIL");
    }
    // Per-row host positions RoPE vs per-row rope_pos calls.
    {
        const int rows = 5, heads = 3, head_dim = 128, rope_dim = 64;
        const float rope_scale = 1.34657359f;
        const int positions[5] = {5, 17, 2, 9, 31};
        std::vector<float> x(std::size_t(rows) * heads * head_dim);
        for (auto& v : x) v = nd(rng);
        std::vector<float> inv(rope_dim / 2);
        for (int p = 0; p < rope_dim / 2; ++p)
            inv[std::size_t(p)] =
                static_cast<float>(1.0 / std::pow(500000.0, 2.0 * p / double(rope_dim)));
        DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "lg_ropes_x");
        DeviceBuffer xb = DeviceBuffer::allocate(x.size() * 4, "lg_ropes_b");
        DeviceBuffer fd = DeviceBuffer::allocate(inv.size() * 4, "lg_ropes_f");
        h2d(xd, x, stream);
        h2d(xb, x, stream);
        h2d(fd, inv, stream);
        for (int r = 0; r < rows; ++r)
            ops::ggml::rope_pos_f32(xb.as<float>() + std::size_t(r) * heads * head_dim,
                                    positions[r], 1, heads, head_dim, 0, rope_dim,
                                    fd.as<float>(), false, h, 0, 0, rope_scale);
        ops::ggml::rope_rows_f32(xd.as<float>(), positions, rows, heads, head_dim, 0, rope_dim,
                                 fd.as<float>(), false, h, 0, 0, rope_scale);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(xd, x.size(), stream);
        auto ref = d2h<float>(xb, x.size(), stream);
        double max_e = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
            max_e = std::max(max_e, std::fabs(double(got[i] - ref[i])));
        if (max_e > 1e-6) ok = false;
        std::printf("rope_rows vs rope_pos max_abs=%.3g %s\n", max_e,
                    max_e <= 1e-6 ? "PASS" : "FAIL");
    }

    // Sliding-window attention over a wrapped ring KV cache.
    {
        const int kv_heads = 2, q_heads = 4, head_dim = 64;
        const int ring_rows = 16, max_context = 32, window = 4;
        const int total_pos = 24;
        const int kv_width = kv_heads * head_dim;
        std::vector<float> kall(total_pos * kv_width), vall(total_pos * kv_width);
        for (auto& v : kall) v = nd(rng) * 0.3f;
        for (auto& v : vall) v = nd(rng) * 0.3f;
        std::vector<float> q(q_heads * head_dim);
        for (auto& v : q) v = nd(rng);
        DeviceBuffer kd = DeviceBuffer::allocate(ring_rows * kv_width * 2, "lg_kring");
        DeviceBuffer vd = DeviceBuffer::allocate(ring_rows * kv_width * 2, "lg_vring");
        DeviceBuffer kd_in = DeviceBuffer::allocate(16 * kv_width * 4, "lg_k16");
        DeviceBuffer vd_in = DeviceBuffer::allocate(16 * kv_width * 4, "lg_v16");
        DeviceBuffer kd_in2 = DeviceBuffer::allocate(8 * kv_width * 4, "lg_k8");
        DeviceBuffer vd_in2 = DeviceBuffer::allocate(8 * kv_width * 4, "lg_v8");
        std::vector<float> k16(kall.begin(), kall.begin() + 16 * kv_width);
        std::vector<float> v16(vall.begin(), vall.begin() + 16 * kv_width);
        std::vector<float> k8(kall.begin() + 16 * kv_width, kall.end());
        std::vector<float> v8(vall.begin() + 16 * kv_width, vall.end());
        h2d(kd_in, k16, stream);
        h2d(vd_in, v16, stream);
        h2d(kd_in2, k8, stream);
        h2d(vd_in2, v8, stream);
        ops::ggml::kv_store_bf16(kd.as<std::uint16_t>(), vd.as<std::uint16_t>(), kd_in.as<float>(),
                                 vd_in.as<float>(), 16, 0, kv_heads, head_dim, max_context, h,
                                 ring_rows);
        ops::ggml::kv_store_bf16(kd.as<std::uint16_t>(), vd.as<std::uint16_t>(),
                                 kd_in2.as<float>(), vd_in2.as<float>(), 8, 16, kv_heads,
                                 head_dim, max_context, h, ring_rows);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "lg_q");
        DeviceBuffer od = DeviceBuffer::allocate(q.size() * 4, "lg_o");
        h2d(qd, q, stream);
        ops::ggml::attention_gqa_f32(qd.as<float>(), kd.as<std::uint16_t>(),
                                     vd.as<std::uint16_t>(), 1, total_pos - 1, max_context, q_heads,
                                     kv_heads, head_dim, od.as<float>(), h, 0.0f, window,
                                     ring_rows);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        auto got = d2h<float>(od, q.size(), stream);
        double max_e = 0.0;
        const int qpos = total_pos - 1;
        const int ratio = q_heads / kv_heads;
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / ratio;
            float scores[16];
            int n = 0;
            for (int s = std::max(0, qpos - window + 1); s <= qpos; ++s, ++n) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                    dot += q[qh * head_dim + d] * host_bf16(kall[s * kv_width + kvh * head_dim + d]);
                scores[n] = dot / std::sqrt(float(head_dim));
            }
            float mx = scores[0];
            for (int i = 1; i < n; ++i) mx = std::max(mx, scores[i]);
            float sum = 0.0f;
            for (int i = 0; i < n; ++i) sum += std::exp(scores[i] - mx);
            for (int d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const int s = std::max(0, qpos - window + 1) + i;
                    const float w = std::exp(scores[i] - mx) / sum;
                    acc += w * host_bf16(vall[s * kv_width + kvh * head_dim + d]);
                }
                max_e = std::max(max_e, std::fabs(double(got[qh * head_dim + d] - acc)));
            }
        }
        if (max_e > 2e-4) ok = false;
        std::printf("laguna attention_swa_ring max_abs=%.3g %s\n", max_e,
                    max_e <= 2e-4 ? "PASS" : "FAIL");
    }
    return ok;
}

} // namespace

// Sparse QSA quantized attention: selected 4-token blocks + own tail. Every flat
// ops::ggml::kv_store_rot codec (ROT 2/4/8 hybrid, NVFP4/FlagRot, QJL, SAW-INT4,
// KVLinC + QJL) is compared exactly against the dense kernel on full selection and a
// contiguous suffix, and against the BF16 sparse oracle under quantization tolerance.
bool test_qsa_sparse_quantized(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    const int qh = 16, kvh = 2, hd = 256, maxctx = 32;
    const float scale = 1.0f / std::sqrt(float(hd));
    bool ok = true;

    auto evaluate = [&](const char* label, const std::vector<float>& expected,
                        DeviceBuffer& got, std::size_t n, double abs_tol,
                        double mag_tol) -> bool {
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto g = d2h<float>(got, n, stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::fabs(double(expected[i]) - double(g[i])));
            mag = std::max(mag, std::fabs(double(expected[i])));
        }
        const double tol = abs_tol + mag_tol * mag;
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "qsa_sparse_quantized %s mismatch max_abs=%.6g mag=%.6g tol=%.6g\n",
                         label, max_abs, mag, tol);
            return false;
        }
        std::printf("qsa_sparse_quantized %s max_abs=%.4g mag=%.4g PASS\n", label, max_abs, mag);
        return true;
    };

    auto sparse_q = [&](int kb, int vb, const float* qp, const std::uint8_t* kc,
                        const std::uint8_t* vc, const int* sel, const int* cnt, int nt,
                        int p0, int mc, int budget, float* out, int cache_rows) {
        if (kb == 16 && vb == 16)
            ops::qwen4::qsa_sparse_attention_nvfp4_f32(
                qp, kc, vc, sel, cnt, nt, p0, mc, qh, kvh, hd, budget, out, h, scale,
                cache_rows, false);
        else if ((kb == 32 || kb == 96) && vb == 16)
            ops::qwen4::qsa_sparse_attention_nvfp4_f32(
                qp, kc, vc, sel, cnt, nt, p0, mc, qh, kvh, hd, budget, out, h, scale,
                cache_rows, true);
        else if (kb == 64 && vb == 16)
            ops::qwen4::qsa_sparse_attention_nvfp4_qjl_f32(
                qp, kc, vc, sel, cnt, nt, p0, mc, qh, kvh, hd, budget, out, h, scale,
                cache_rows);
        else if (kb == 48 && vb == 48)
            ops::qwen4::qsa_sparse_attention_saw_f32(
                qp, kc, vc, sel, cnt, nt, p0, mc, qh, kvh, hd, budget, out, h, scale,
                cache_rows);
        else if ((kb == 128 || kb == 129) && vb == 128)
            ops::qwen4::qsa_sparse_attention_kvlinc_f32(
                qp, kc, vc, sel, cnt, nt, p0, mc, qh, kvh, hd, budget, out, h, scale,
                kb == 129);
        else
            ops::qwen4::qsa_sparse_attention_rot_f32(kb, vb, qp, kc, vc, sel, cnt, nt, p0,
                                                      mc, qh, kvh, hd, budget, out, h, scale,
                                                      cache_rows);
    };
    auto dense_q = [&](int kb, int vb, const float* qp, const std::uint8_t* kc,
                       const std::uint8_t* vc, int nt, int p0, int mc, float* out,
                       int window) {
        ops::ggml::attention_gqa_rot_f32(kb, vb, qp, kc, vc, nt, p0, mc, qh, kvh, hd, out,
                                         h, scale, window);
    };

    const int tokens = 24;
    const int budget = 4, budget_full = 8;
    std::mt19937 rng(88421);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> q(std::size_t(tokens) * qh * hd),
        k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    std::vector<int> sel_host(std::size_t(tokens) * budget, 0), cnt_host(tokens, 0);
    std::vector<int> sel_full(std::size_t(tokens) * budget_full, 0), cnt_full(tokens, 0);
    for (int t = 0; t < tokens; ++t) {
        const int visible = (t + 1) / 4;
        const int cnt = std::min(visible, budget);
        cnt_host[static_cast<std::size_t>(t)] = cnt;
        for (int j = 0; j < cnt; ++j) {
            const int b = (cnt <= 1) ? 0 : (j * (visible - 1)) / (cnt - 1);
            sel_host[static_cast<std::size_t>(t) * budget + j] = b;
        }
        cnt_full[static_cast<std::size_t>(t)] = visible;
        for (int j = 0; j < visible; ++j)
            sel_full[static_cast<std::size_t>(t) * budget_full + j] = j;
    }
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "qsa_sq_q");
    DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "qsa_sq_k");
    DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "qsa_sq_v");
    DeviceBuffer seld = DeviceBuffer::allocate(sel_host.size() * 4, "qsa_sq_sel");
    DeviceBuffer cntd = DeviceBuffer::allocate(cnt_host.size() * 4, "qsa_sq_cnt");
    DeviceBuffer selfd = DeviceBuffer::allocate(sel_full.size() * 4, "qsa_sq_self");
    DeviceBuffer cntfd = DeviceBuffer::allocate(cnt_full.size() * 4, "qsa_sq_cntf");
    h2d(qd, q, stream);
    h2d(kd, k, stream);
    h2d(vd, v, stream);
    h2d(seld, sel_host, stream);
    h2d(cntd, cnt_host, stream);
    h2d(selfd, sel_full, stream);
    h2d(cntfd, cnt_full, stream);

    const std::size_t out_elems = std::size_t(tokens) * qh * hd;
    DeviceBuffer kb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "qsa_sq_kb");
    DeviceBuffer vb = DeviceBuffer::allocate(std::size_t(maxctx) * kvh * hd * 2, "qsa_sq_vb");
    DeviceBuffer out_b = DeviceBuffer::allocate(out_elems * 4, "qsa_sq_out_b");
    ops::ggml::kv_store_bf16(kb.as<std::uint16_t>(), vb.as<std::uint16_t>(), kd.as<float>(),
                             vd.as<float>(), tokens, 0, kvh, hd, maxctx, h);
    ops::qwen4::qsa_sparse_attention_bf16_f32(
        qd.as<float>(), kb.as<std::uint16_t>(), vb.as<std::uint16_t>(),
        seld.as<int>(), cntd.as<int>(), tokens, 0, maxctx, qh, kvh, hd, budget,
        out_b.as<float>(), h, scale, 0);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    const auto ref = d2h<float>(out_b, out_elems, stream);

    struct QMode {
        int kb, vb;
        const char* name;
        double abs_tol, mag_tol;
    };
    const QMode modes[] = {
        {2, 2, "rot2", 0.35, 0.35},
        {4, 4, "rot4", 0.08, 0.08},
        {4, 8, "k4v8", 0.08, 0.08},
        {8, 4, "k8v4", 0.08, 0.08},
        {8, 8, "rot8", 0.08, 0.08},
        {16, 16, "nvfp4", 0.10, 0.10},
        {32, 16, "flagrot", 0.08, 0.08},
        {96, 16, "flagrot-qw", 0.08, 0.08},
        {64, 16, "qjl", 0.10, 0.10},
        {48, 48, "saw", 0.10, 0.10},
        {128, 128, "kvlinc", 0.05, 0.60},
        {129, 128, "kvlinc-qjl", 0.05, 0.60},
    };
    for (const auto& m : modes) {
        const std::size_t kbytes = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, m.kb);
        const std::size_t vbytes = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, m.vb);
        DeviceBuffer kr = DeviceBuffer::allocate(kbytes, "qsa_sq_kr");
        DeviceBuffer vr = DeviceBuffer::allocate(vbytes, "qsa_sq_vr");
        DeviceBuffer out_p = DeviceBuffer::allocate(out_elems * 4, "qsa_sq_out_p");
        DeviceBuffer out_f = DeviceBuffer::allocate(out_elems * 4, "qsa_sq_out_f");
        DeviceBuffer out_d = DeviceBuffer::allocate(out_elems * 4, "qsa_sq_out_d");
        ops::ggml::kv_store_rot(m.kb, m.vb, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, 0, kvh, hd, maxctx,
                                h, 0, qd.as<float>(), qh);
        // Partial selection vs BF16 sparse oracle (quantization tolerance).
        sparse_q(m.kb, m.vb, qd.as<float>(), kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                 seld.as<int>(), cntd.as<int>(), tokens, 0, maxctx, budget,
                 out_p.as<float>(), 0);
        {
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            const auto got_p = d2h<float>(out_p, out_elems, stream);
            double max_abs = 0.0, mag = 0.0;
            for (std::size_t i = 0; i < out_elems; ++i) {
                max_abs = std::max(max_abs, std::fabs(double(ref[i]) - double(got_p[i])));
                mag = std::max(mag, std::fabs(double(ref[i])));
            }
            const double tol = m.abs_tol + m.mag_tol * mag;
            const std::string label = std::string("sparse_") + m.name;
            if (!(max_abs <= tol)) {
                std::fprintf(stderr,
                             "qsa_sparse_quantized %s mismatch max_abs=%.6g mag=%.6g tol=%.6g\n",
                             label.c_str(), max_abs, mag, tol);
                ok = false;
            } else {
                std::printf("qsa_sparse_quantized %s max_abs=%.4g mag=%.4g PASS\n",
                            label.c_str(), max_abs, mag);
            }
        }
        // Full selection must match the dense quantized kernel exactly.
        sparse_q(m.kb, m.vb, qd.as<float>(), kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                 selfd.as<int>(), cntfd.as<int>(), tokens, 0, maxctx, budget_full,
                 out_f.as<float>(), 0);
        dense_q(m.kb, m.vb, qd.as<float>(), kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                tokens, 0, maxctx, out_d.as<float>(), 0);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto dense_ref = d2h<float>(out_d, out_elems, stream);
        ok = evaluate((std::string("full_") + m.name).c_str(), dense_ref, out_f, out_elems,
                      1e-4, 1e-4) && ok;
        // Contiguous suffix selection (blocks 1..3 + tail at pos 18 = positions 4..18)
        // must match the dense kernel with window 15.
        std::vector<int> sel_single = {1, 2, 3, 0};
        std::vector<int> cnt_single = {3};
        DeviceBuffer sel1 = DeviceBuffer::allocate(sel_single.size() * 4, "qsa_sq_sel1");
        DeviceBuffer cnt1 = DeviceBuffer::allocate(4, "qsa_sq_cnt1");
        h2d(sel1, sel_single, stream);
        h2d(cnt1, cnt_single, stream);
        const std::size_t single_elems = std::size_t(qh) * hd;
        DeviceBuffer out_s1 = DeviceBuffer::allocate(single_elems * 4, "qsa_sq_out_s1");
        DeviceBuffer out_d1 = DeviceBuffer::allocate(single_elems * 4, "qsa_sq_out_d1");
        const float* q18 = qd.as<float>() + std::size_t(18) * qh * hd;
        sparse_q(m.kb, m.vb, q18, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                 sel1.as<int>(), cnt1.as<int>(), 1, 18, maxctx, 4, out_s1.as<float>(), 0);
        dense_q(m.kb, m.vb, q18, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(), 1, 18,
                maxctx, out_d1.as<float>(), 15);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto dense1 = d2h<float>(out_d1, single_elems, stream);
        ok = evaluate((std::string("suffix_") + m.name).c_str(), dense1, out_s1,
                      single_elems, 1e-4, 1e-4) && ok;
    }
    {
        const std::size_t data_bytes =
            (std::size_t(maxctx) * kvh * hd + 3u) & ~std::size_t(3u);
        const std::size_t i8_bytes = data_bytes + std::size_t(maxctx) * kvh * 4u;
        DeviceBuffer ki = DeviceBuffer::allocate(i8_bytes, "qsa_sq_ki");
        DeviceBuffer vi = DeviceBuffer::allocate(i8_bytes, "qsa_sq_vi");
        DeviceBuffer out_i = DeviceBuffer::allocate(out_elems * 4, "qsa_sq_out_i");
        ops::ggml::kv_store_int8(ki.as<std::uint8_t>(), vi.as<std::uint8_t>(), kd.as<float>(),
                                 vd.as<float>(), tokens, 0, kvh, hd, maxctx, h);
        ops::qwen4::qsa_sparse_attention_int8_f32(
            qd.as<float>(), ki.as<std::uint8_t>(), vi.as<std::uint8_t>(), seld.as<int>(),
            cntd.as<int>(), tokens, 0, maxctx, qh, kvh, hd, budget, out_i.as<float>(), h,
            scale, 0);
        {
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            const auto got_i = d2h<float>(out_i, out_elems, stream);
            double max_abs = 0.0, mag = 0.0;
            for (std::size_t i = 0; i < out_elems; ++i) {
                max_abs = std::max(max_abs, std::fabs(double(ref[i]) - double(got_i[i])));
                mag = std::max(mag, std::fabs(double(ref[i])));
            }
            if (!(max_abs <= 0.08 + 0.08 * mag)) {
                std::fprintf(stderr, "qsa_sparse_quantized sparse_int8 mismatch max_abs=%.6g mag=%.6g\n",
                             max_abs, mag);
                ok = false;
            } else {
                std::printf("qsa_sparse_quantized sparse_int8 max_abs=%.4g mag=%.4g PASS\n",
                            max_abs, mag);
            }
        }
        DeviceBuffer out_t = DeviceBuffer::allocate(std::size_t(qh) * hd * 4, "qsa_sq_out_it");
        ops::qwen4::qsa_sparse_attention_int8_f32(
            qd.as<float>() + std::size_t(18) * qh * hd, ki.as<std::uint8_t>(),
            vi.as<std::uint8_t>(), seld.as<int>() + std::size_t(18) * budget,
            cntd.as<int>() + 18, 1, 18, maxctx, qh, kvh, hd, budget, out_t.as<float>(), h,
            scale, 0);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto got_t = d2h<float>(out_t, std::size_t(qh) * hd, stream);
        double max_abs = 0.0, mag = 0.0;
        const std::size_t ref_off = std::size_t(18) * qh * hd;
        for (std::size_t i = 0; i < got_t.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(ref[ref_off + i]) - double(got_t[i])));
            mag = std::max(mag, std::fabs(double(ref[ref_off + i])));
        }
        if (!(max_abs <= 0.05 + 0.08 * mag)) {
            std::fprintf(stderr, "qsa_sparse_quantized int8 tail mismatch max_abs=%.6g mag=%.6g\n",
                         max_abs, mag);
            ok = false;
        } else {
            std::printf("qsa_sparse_quantized int8 tail max_abs=%.4g mag=%.4g PASS\n", max_abs,
                        mag);
        }
    }
    // KVLinC completed 128-token group + FP16 residual tail: queries at pos 128..151 see
    // quantized rows [0,128) and tail rows [128,152). Compare full and suffix selections
    // against the dense kernel exactly.
    {
        const int maxctx2 = 192, store_tokens = 160, qtokens = 24, qpos0 = 128;
        std::vector<float> k2(std::size_t(store_tokens) * kvh * hd),
            v2(std::size_t(store_tokens) * kvh * hd),
            q2(std::size_t(qtokens) * qh * hd);
        for (auto& x : k2) x = dist(rng);
        for (auto& x : v2) x = dist(rng);
        for (auto& x : q2) x = dist(rng);
        DeviceBuffer k2d = DeviceBuffer::allocate(k2.size() * 4, "qsa_sq_k2");
        DeviceBuffer v2d = DeviceBuffer::allocate(v2.size() * 4, "qsa_sq_v2");
        DeviceBuffer q2d = DeviceBuffer::allocate(q2.size() * 4, "qsa_sq_q2");
        h2d(k2d, k2, stream);
        h2d(v2d, v2, stream);
        h2d(q2d, q2, stream);
        const int budget2 = 40;
        const std::size_t q_elems2 = std::size_t(qtokens) * qh * hd;
        for (int kb : {128, 129}) {
            const char* label = kb == 128 ? "kvlinc_q128" : "kvlinc_q129";
            const std::size_t kbytes = ops::ggml::kv_rot_bytes(maxctx2, kvh, hd, kb);
            const std::size_t vbytes = ops::ggml::kv_rot_bytes(maxctx2, kvh, hd, 128);
            DeviceBuffer kr = DeviceBuffer::allocate(kbytes, "qsa_sq_k2c");
            DeviceBuffer vr = DeviceBuffer::allocate(vbytes, "qsa_sq_v2c");
            DeviceBuffer out_f = DeviceBuffer::allocate(q_elems2 * 4, "qsa_sq_out_qf");
            DeviceBuffer out_d = DeviceBuffer::allocate(q_elems2 * 4, "qsa_sq_out_qd");
            ops::ggml::kv_store_rot(kb, 128, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                                    k2d.as<float>(), v2d.as<float>(), store_tokens, 0, kvh,
                                    hd, maxctx2, h, 0, nullptr, 0);
            std::vector<int> sel2(std::size_t(qtokens) * budget2, 0), cnt2(qtokens, 0);
            for (int t = 0; t < qtokens; ++t) {
                const int qpos = qpos0 + t;
                const int vt = (qpos + 1) / 4;
                cnt2[static_cast<std::size_t>(t)] = vt;
                for (int j = 0; j < vt; ++j)
                    sel2[static_cast<std::size_t>(t) * budget2 + j] = j;
            }
            DeviceBuffer sel2d = DeviceBuffer::allocate(sel2.size() * 4, "qsa_sq_sel2");
            DeviceBuffer cnt2d = DeviceBuffer::allocate(cnt2.size() * 4, "qsa_sq_cnt2");
            h2d(sel2d, sel2, stream);
            h2d(cnt2d, cnt2, stream);
            sparse_q(kb, 128, q2d.as<float>(), kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                     sel2d.as<int>(), cnt2d.as<int>(), qtokens, qpos0, maxctx2, budget2,
                     out_f.as<float>(), 0);
            dense_q(kb, 128, q2d.as<float>(), kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                    qtokens, qpos0, maxctx2, out_d.as<float>(), 0);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            const auto dense_ref = d2h<float>(out_d, q_elems2, stream);
            ok = evaluate(label, dense_ref, out_f, q_elems2, 1e-4, 1e-4) && ok;
            // Suffix of 40 positions 112..151 spans quantized rows and the tail.
            std::vector<int> sel_s(10), cnt_s(1, 10);
            for (int j = 0; j < 10; ++j) sel_s[static_cast<std::size_t>(j)] = 28 + j;
            DeviceBuffer sel_sd = DeviceBuffer::allocate(sel_s.size() * 4, "qsa_sq_sels");
            DeviceBuffer cnt_sd = DeviceBuffer::allocate(4, "qsa_sq_cnts");
            h2d(sel_sd, sel_s, stream);
            h2d(cnt_sd, cnt_s, stream);
            const std::size_t one_elems = std::size_t(qh) * hd;
            DeviceBuffer out_s = DeviceBuffer::allocate(one_elems * 4, "qsa_sq_out_s");
            DeviceBuffer out_sd = DeviceBuffer::allocate(one_elems * 4, "qsa_sq_out_sd");
            const float* qlast = q2d.as<float>() + std::size_t(qtokens - 1) * qh * hd;
            sparse_q(kb, 128, qlast, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(),
                     sel_sd.as<int>(), cnt_sd.as<int>(), 1, qpos0 + qtokens - 1, maxctx2,
                     10, out_s.as<float>(), 0);
            dense_q(kb, 128, qlast, kr.as<std::uint8_t>(), vr.as<std::uint8_t>(), 1,
                    qpos0 + qtokens - 1, maxctx2, out_sd.as<float>(), 40);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            const auto dense_s = d2h<float>(out_sd, one_elems, stream);
            ok = evaluate((std::string(label) + "_suffix").c_str(), dense_s, out_s,
                          one_elems, 1e-4, 1e-4) && ok;
        }
    }
    return ok;
}

// Paged ROT KV: 4 KiB pages with `tpp` packed token slots (K/V data + scales). Dense and
// sparse-QSA paged ROT attention must match the flat ROT kernels exactly for both
// 16-page slab tables and per-page (host-pool) tables across every ROT bit pair.
bool test_qwen4_paged_rot_kv(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    const int qh = 16, kvh = 2, hd = 256, R = hd / 32;
    const int tokens = 24, pos0 = 0, maxctx = 64, budget = 4;
    const float scale = 1.0f / std::sqrt(float(hd));
    std::mt19937 rng(9917);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> q(std::size_t(tokens) * qh * hd),
        k(std::size_t(tokens) * kvh * hd), v(std::size_t(tokens) * kvh * hd);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    std::vector<int> sel_host(std::size_t(tokens) * budget, 0), cnt_host(tokens, 0);
    for (int t = 0; t < tokens; ++t) {
        const int visible = (t + 1) / 4;
        const int cnt = std::min(visible, budget);
        cnt_host[static_cast<std::size_t>(t)] = cnt;
        for (int j = 0; j < cnt; ++j) {
            const int b = (cnt <= 1) ? 0 : (j * (visible - 1)) / (cnt - 1);
            sel_host[static_cast<std::size_t>(t) * budget + j] = b;
        }
    }
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "qpr_q");
    DeviceBuffer kd = DeviceBuffer::allocate(k.size() * 4, "qpr_k");
    DeviceBuffer vd = DeviceBuffer::allocate(v.size() * 4, "qpr_v");
    DeviceBuffer seld = DeviceBuffer::allocate(sel_host.size() * 4, "qpr_sel");
    DeviceBuffer cntd = DeviceBuffer::allocate(cnt_host.size() * 4, "qpr_cnt");
    h2d(qd, q, stream);
    h2d(kd, k, stream);
    h2d(vd, v, stream);
    h2d(seld, sel_host, stream);
    h2d(cntd, cnt_host, stream);
    const std::size_t out_elems = std::size_t(tokens) * qh * hd;
    auto slot_bytes_of = [&](int kb, int vb) -> std::size_t {
        const std::size_t kd_b = std::size_t(kvh) * std::size_t(R) * std::size_t(kb * 4);
        const std::size_t vd_b = std::size_t(kvh) * std::size_t(R) * std::size_t(vb * 4);
        const std::size_t ks_b =
            std::size_t(kvh) * std::size_t(R) * (kb <= 4 ? std::size_t(2) : std::size_t(4));
        const std::size_t vs_b =
            std::size_t(kvh) * std::size_t(R) * (vb <= 4 ? std::size_t(2) : std::size_t(4));
        const std::size_t off_kscale = kd_b + vd_b;
        const std::size_t off_vscale = (off_kscale + ks_b + 3u) & ~std::size_t(3u);
        return (off_vscale + vs_b + 3u) & ~std::size_t(3u);
    };
    auto compare = [&](const char* label, DeviceBuffer& got, const std::vector<float>& ref,
                       std::size_t n, double tol) -> bool {
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto g = d2h<float>(got, n, stream);
        double max_abs = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::fabs(double(ref[i]) - double(g[i])));
            mag = std::max(mag, std::fabs(double(ref[i])));
        }
        if (!(max_abs <= tol)) {
            std::fprintf(stderr, "qwen4_paged_rot %s mismatch max_abs=%.6g mag=%.6g\n", label,
                         max_abs, mag);
            return false;
        }
        std::printf("qwen4_paged_rot %s max_abs=%.4g mag=%.4g PASS\n", label, max_abs, mag);
        return true;
    };
    struct Mode {
        int kb, vb;
        const char* name;
    };
    const Mode modes[] = {
        {2, 2, "rot2"}, {4, 4, "rot4"}, {4, 8, "k4v8"}, {8, 4, "k8v4"}, {8, 8, "rot8"},
    };
    bool ok = true;
    for (const auto& m : modes) {
        const std::size_t slot = slot_bytes_of(m.kb, m.vb);
        if (slot == 0 || slot > 4096) {
            std::fprintf(stderr, "qwen4_paged_rot %s invalid slot=%zu\n", m.name, slot);
            ok = false;
            continue;
        }
        const int tpp = std::max(1, static_cast<int>(4096 / slot));
        const int pages = (maxctx + tpp - 1) / tpp;
        const int segments = (pages + 15) / 16;
        const std::size_t kbytes = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, m.kb);
        const std::size_t vbytes = ops::ggml::kv_rot_bytes(maxctx, kvh, hd, m.vb);
        DeviceBuffer kf = DeviceBuffer::allocate(kbytes, "qpr_kf");
        DeviceBuffer vf = DeviceBuffer::allocate(vbytes, "qpr_vf");
        DeviceBuffer out_dflat = DeviceBuffer::allocate(out_elems * 4, "qpr_df");
        DeviceBuffer out_sflat = DeviceBuffer::allocate(out_elems * 4, "qpr_sf");
        ops::ggml::kv_store_rot(m.kb, m.vb, kf.as<std::uint8_t>(), vf.as<std::uint8_t>(),
                                kd.as<float>(), vd.as<float>(), tokens, pos0, kvh, hd, maxctx,
                                h, 0, nullptr, 0);
        ops::ggml::attention_gqa_rot_f32(m.kb, m.vb, qd.as<float>(),
                                         kf.as<std::uint8_t>(), vf.as<std::uint8_t>(), tokens,
                                         pos0, maxctx, qh, kvh, hd, out_dflat.as<float>(), h,
                                         scale);
        ops::qwen4::qsa_sparse_attention_rot_f32(
            m.kb, m.vb, qd.as<float>(), kf.as<std::uint8_t>(), vf.as<std::uint8_t>(),
            seld.as<int>(), cntd.as<int>(), tokens, pos0, maxctx, qh, kvh, hd, budget,
            out_sflat.as<float>(), h, scale, 0);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto ref_d = d2h<float>(out_dflat, out_elems, stream);
        const auto ref_s = d2h<float>(out_sflat, out_elems, stream);
        for (int per_page : {0, 1}) {
            DeviceBuffer backing, table;
            std::vector<std::uint64_t> table_host;
            if (per_page) {
                const std::size_t raw_bytes = std::size_t(pages) * 4096 + 4096;
                backing = DeviceBuffer::allocate(raw_bytes, "qpr_pages");
                const std::uint64_t raw =
                    static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(backing.data()));
                const std::uint64_t base = (raw + 4095) & ~std::uint64_t(4095);
                table_host.resize(static_cast<std::size_t>(pages));
                for (int p = 0; p < pages; ++p)
                    table_host[static_cast<std::size_t>(p)] = base + std::uint64_t(p) * 4096;
                table = DeviceBuffer::allocate(table_host.size() * 8, "qpr_table");
                h2d(table, table_host, stream);
            } else {
                backing = DeviceBuffer::allocate(
                    std::size_t(segments) * 16 * 4096, "qpr_slabs");
                const auto* slab_base = static_cast<const std::uint8_t*>(backing.data());
                table_host.resize(static_cast<std::size_t>(segments));
                for (int s = 0; s < segments; ++s)
                    table_host[static_cast<std::size_t>(s)] =
                        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
                            slab_base + std::size_t(s) * 16 * 4096));
                table = DeviceBuffer::allocate(table_host.size() * 8, "qpr_table");
                h2d(table, table_host, stream);
            }
            DeviceBuffer out_dp = DeviceBuffer::allocate(out_elems * 4, "qpr_dp");
            DeviceBuffer out_sp = DeviceBuffer::allocate(out_elems * 4, "qpr_sp");
            ops::qwen4::kv_store_paged_rot_f32(
                m.kb, m.vb, per_page, table.as<std::uint64_t>(), kd.as<float>(),
                vd.as<float>(), tokens, pos0, kvh, hd, tpp, maxctx, 0, h);
            ops::qwen4::attention_gqa_paged_rot_f32(
                m.kb, m.vb, per_page, qd.as<float>(), table.as<std::uint64_t>(), tokens,
                pos0, maxctx, qh, kvh, hd, tpp, out_dp.as<float>(), h, scale, 0, 0);
            ops::qwen4::qsa_sparse_attention_paged_rot_f32(
                m.kb, m.vb, per_page, qd.as<float>(), table.as<std::uint64_t>(),
                seld.as<int>(), cntd.as<int>(), tokens, pos0, maxctx, qh, kvh, hd, tpp,
                budget, out_sp.as<float>(), h, scale, 0);
            const std::string tag =
                std::string(m.name) + (per_page ? "_page" : "_slab");
            ok = compare((tag + "_dense").c_str(), out_dp, ref_d, out_elems, 1e-5) && ok;
            ok = compare((tag + "_sparse").c_str(), out_sp, ref_s, out_elems, 1e-5) && ok;
        }
    }
    return ok;
}

// Inkling2 quantized ROT KV (full attention + sliding ring wrap) vs the FP16 path.
bool test_inkling2_rot_kv(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    const int qh = 24, kvh = 8, D = 128, rel = 16, extent = 1024;
    bool ok = true;
    for (int tc = 0; tc < 2; ++tc) {
        const bool sliding = tc == 1;
        const int tokens = 8, pos0 = sliding ? 12 : 0;
        const int ring = sliding ? 16 : 32;
        const int window = sliding ? 8 : 1024;
        const int store_tokens = sliding ? 20 : 8;
        std::mt19937 rng(77331 + tc);
        std::normal_distribution<float> dist(0.0f, 0.35f);
        std::vector<float> q(std::size_t(tokens) * qh * D),
            r(std::size_t(tokens) * qh * rel),
            table(std::size_t(extent) * rel),
            sinks(std::size_t(tokens) * qh),
            gate(std::size_t(tokens) * qh * D),
            kc(std::size_t(store_tokens) * kvh * D),
            vc(std::size_t(store_tokens) * kvh * D);
        for (auto& x : q) x = dist(rng);
        for (auto& x : r) x = dist(rng) * 0.5f;
        for (auto& x : table) x = dist(rng) * 0.25f;
        for (auto& x : sinks) x = dist(rng) * 0.25f;
        for (auto& x : gate) x = dist(rng);
        for (auto& x : kc) x = dist(rng);
        for (auto& x : vc) x = dist(rng);
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "ink_q");
        DeviceBuffer rd = DeviceBuffer::allocate(r.size() * 4, "ink_r");
        DeviceBuffer td = DeviceBuffer::allocate(table.size() * 4, "ink_table");
        DeviceBuffer sd = DeviceBuffer::allocate(sinks.size() * 4, "ink_sinks");
        DeviceBuffer gd = DeviceBuffer::allocate(gate.size() * 4, "ink_gate");
        DeviceBuffer kd = DeviceBuffer::allocate(kc.size() * 4, "ink_kconv");
        DeviceBuffer vd = DeviceBuffer::allocate(vc.size() * 4, "ink_vconv");
        h2d(qd, q, stream);
        h2d(rd, r, stream);
        h2d(td, table, stream);
        h2d(sd, sinks, stream);
        h2d(gd, gate, stream);
        h2d(kd, kc, stream);
        h2d(vd, vc, stream);
        const std::size_t out_elems = std::size_t(tokens) * qh * D;
        const float scale = 1.0f / std::sqrt(float(D));
        const std::size_t fbytes = std::size_t(ring) * kvh * D * 2;
        DeviceBuffer kf = DeviceBuffer::allocate(fbytes, "ink_kf");
        DeviceBuffer vf = DeviceBuffer::allocate(fbytes, "ink_vf");
        DeviceBuffer outf = DeviceBuffer::allocate(out_elems * 4, "ink_outf");
        // A ring row may only be overwritten by a later launch, never by another token in
        // the same launch (real runtime appends <= chunk tokens while ring = window + chunk).
        for (int t = 0; t < store_tokens; t += (store_tokens > ring ? 1 : store_tokens)) {
            const int n = (store_tokens > ring) ? 1 : store_tokens;
            ops::inkling2::kv_finalize_f16(
                kd.as<float>() + std::size_t(t) * kvh * D,
                vd.as<float>() + std::size_t(t) * kvh * D, n, kvh, D, 22.6274166f, 1e-6f,
                kf.as<std::uint16_t>(), vf.as<std::uint16_t>(), ring, t, h);
        }
        ops::inkling2::attention_f32(qd.as<float>(), rd.as<float>(), td.as<float>(),
                                     sd.as<float>(), kf.as<std::uint16_t>(),
                                     vf.as<std::uint16_t>(), gd.as<float>(),
                                     outf.as<float>(), tokens, qh, kvh, D, rel, extent, window,
                                     ring, pos0, sliding, scale, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto ref = d2h<float>(outf, out_elems, stream);
        const int modes[4][2] = {{4, 4}, {4, 8}, {8, 4}, {8, 8}};
        for (const auto& m : modes) {
            const int kb = m[0], vb = m[1];
            const std::size_t kbytes = ops::ggml::kv_rot_bytes(ring, kvh, D, kb);
            const std::size_t vbytes = ops::ggml::kv_rot_bytes(ring, kvh, D, vb);
            DeviceBuffer kr = DeviceBuffer::allocate(kbytes, "ink_kr");
            DeviceBuffer vr = DeviceBuffer::allocate(vbytes, "ink_vr");
            DeviceBuffer outr = DeviceBuffer::allocate(out_elems * 4, "ink_outr");
            for (int t = 0; t < store_tokens; t += (store_tokens > ring ? 1 : store_tokens)) {
                const int n = (store_tokens > ring) ? 1 : store_tokens;
                ops::inkling2::kv_finalize_rot(
                    kd.as<float>() + std::size_t(t) * kvh * D,
                    vd.as<float>() + std::size_t(t) * kvh * D, n, kvh, D, 22.6274166f, 1e-6f,
                    kr.as<std::uint8_t>(), vr.as<std::uint8_t>(), ring, t, kb, vb, h);
            }
            ops::inkling2::attention_rot_f32(
                kb, vb, qd.as<float>(), rd.as<float>(), td.as<float>(), sd.as<float>(),
                kr.as<std::uint8_t>(), vr.as<std::uint8_t>(), gd.as<float>(),
                outr.as<float>(), tokens, qh, kvh, D, rel, extent, window, ring, pos0,
                sliding, scale, h);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            const auto got = d2h<float>(outr, out_elems, stream);
            double max_abs = 0.0, mag = 0.0;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(double(ref[i]) - double(got[i])));
                mag = std::max(mag, std::fabs(double(ref[i])));
            }
            const double tol = (kb == 4 || vb == 4) ? (0.20 + 0.20 * mag)
                                                    : (0.10 + 0.10 * mag);
            if (!(max_abs <= tol)) {
                std::fprintf(stderr,
                             "inkling2_rot_kv %s k%dv%d mismatch max_abs=%.6g mag=%.6g\n",
                             sliding ? "sliding" : "full", kb, vb, max_abs, mag);
                ok = false;
            } else {
                std::printf("inkling2_rot_kv %s k%dv%d max_abs=%.4g mag=%.4g PASS\n",
                            sliding ? "sliding" : "full", kb, vb, max_abs, mag);
            }
        }
    }
    return ok;
}

// DSpark drafter kernels: candidate selection against a host top-k oracle, and F16 KV
// store/rotate/uniform attention against a host attention oracle (full and wrapped sliding ring).
bool test_inkling2_dspark_ops(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    bool ok = true;
    std::mt19937 rng(44107);
    // Candidates: every element strictly above the count-th BF16 key, plus `count - above` ties.
    {
        const int vocab = 600, rows = 2, count = 128;
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> base(std::size_t(rows) * vocab);
        for (auto& x : base) x = dist(rng);
        DeviceBuffer bd = DeviceBuffer::allocate(base.size() * 4, "ds_base");
        DeviceBuffer id = DeviceBuffer::allocate(std::size_t(rows) * count * 4, "ds_ids");
        DeviceBuffer vd = DeviceBuffer::allocate(std::size_t(rows) * count * 4, "ds_vals");
        h2d(bd, base, stream);
        ops::inkling2::ds_candidates_f32(bd.as<float>(), rows, vocab, count, id.as<std::int32_t>(),
                                         vd.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto ids = d2h<std::int32_t>(id, std::size_t(rows) * count, stream);
        const auto vals = d2h<float>(vd, std::size_t(rows) * count, stream);
        auto key_of = [](float v) {
            unsigned u;
            std::memcpy(&u, &v, 4);
            u ^= (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
            return u >> 16;
        };
        for (int r = 0; r < rows; ++r) {
            const float* row = base.data() + std::size_t(r) * vocab;
            std::vector<unsigned> keys(vocab);
            for (int v = 0; v < vocab; ++v) keys[std::size_t(v)] = key_of(row[v]);
            std::vector<unsigned> sorted = keys;
            std::nth_element(sorted.begin(), sorted.begin() + (count - 1), sorted.end(),
                             std::greater<unsigned>());
            const unsigned thresh = sorted[std::size_t(count - 1)];
            int above = 0, equal = 0, got_above = 0, got_equal = 0;
            for (unsigned k : keys) {
                if (k > thresh) ++above;
                if (k == thresh) ++equal;
            }
            std::vector<char> seen(vocab, 0);
            for (int i = 0; i < count; ++i) {
                const int v = ids[std::size_t(r) * count + std::size_t(i)];
                if (v < 0 || v >= vocab || seen[std::size_t(v)]) {
                    ok = false;
                    break;
                }
                seen[std::size_t(v)] = 1;
                const unsigned k = keys[std::size_t(v)];
                if (k > thresh) ++got_above;
                else if (k == thresh) ++got_equal;
                else ok = false;
                if (vals[std::size_t(r) * count + std::size_t(i)] != row[v]) ok = false;
            }
            if (got_above != above || above + got_equal != count || count - above > equal) ok = false;
        }
        std::printf("inkling2_dspark_candidates rows=%d vocab=%d count=%d %s\n", rows, vocab,
                    count, ok ? "PASS" : "FAIL");
    }
    // Rotate + store + uniform attention: full cache and wrapped sliding ring.
    {
        const int qh = 6, kvh = 2, D = 128, rows = 4, N = 10;
        const int kvd = kvh * D;
        const int group = qh / kvh;
        std::normal_distribution<float> dist(0.0f, 0.4f);
        std::vector<float> kn(D), qn(D), kv(std::size_t(N) * 2 * kvd), q(std::size_t(rows) * qh * D);
        for (auto& x : kn) x = 0.8f + 0.2f * std::fabs(dist(rng));
        for (auto& x : qn) x = 0.8f + 0.2f * std::fabs(dist(rng));
        for (auto& x : kv) x = dist(rng);
        for (auto& x : q) x = dist(rng);
        const float eps = 1e-6f, theta = 1e6f;
        const float scale = 1.0f / std::sqrt(float(D));
        for (int tc = 0; tc < 2; ++tc) {
            const bool full = tc == 0;
            const int slots = full ? N : 8;
            const int ring = full ? 0 : 8;
            const int pos0 = 6;
            const int hi = pos0 + rows - 1;
            const int window = full ? 0 : 8;
            const int lo = window > 0 ? std::max(0, hi - window + 1) : 0;
            DeviceBuffer kvd_dev = DeviceBuffer::allocate(kv.size() * 4, "ds_kv");
            DeviceBuffer q_dev = DeviceBuffer::allocate(q.size() * 4, "ds_q");
            DeviceBuffer kn_dev = DeviceBuffer::allocate(D * 4, "ds_kn");
            DeviceBuffer qn_dev = DeviceBuffer::allocate(D * 4, "ds_qn");
            const std::size_t cache_elems = std::size_t(slots) * kvh * D;
            DeviceBuffer kc = DeviceBuffer::allocate(cache_elems * 2, "ds_kc");
            DeviceBuffer vc = DeviceBuffer::allocate(cache_elems * 2, "ds_vc");
            h2d(kvd_dev, kv, stream);
            h2d(q_dev, q, stream);
            h2d(kn_dev, kn, stream);
            h2d(qn_dev, qn, stream);
            ops::inkling2::ds_store_kv_f32(kvd_dev.as<float>(), kn_dev.as<float>(), N, kvh, D,
                                           2 * kvd, 0, eps, theta, 0, N, kc.as<std::uint16_t>(),
                                           vc.as<std::uint16_t>(), slots, ring, h);
            ops::inkling2::ds_rotate_q_f32(q_dev.as<float>(), qn_dev.as<float>(), rows, qh, D,
                                           pos0, eps, theta, h);
            const std::size_t out_elems = std::size_t(rows) * qh * D;
            const int max_splits = 8;
            DeviceBuffer part = DeviceBuffer::allocate(std::size_t(rows) * qh * max_splits *
                                                           (D + 2) * 4,
                                                       "ds_partial");
            DeviceBuffer out = DeviceBuffer::allocate(out_elems * 4, "ds_out");
            ops::inkling2::ds_attention_f32(q_dev.as<float>(), kc.as<std::uint16_t>(),
                                            vc.as<std::uint16_t>(), out.as<float>(),
                                            part.as<float>(), max_splits, rows, qh, kvh, D,
                                            slots, ring, pos0, window, scale, h);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            const auto qr = d2h<float>(q_dev, out_elems, stream);
            const auto kf = d2h<std::uint16_t>(kc, cache_elems, stream);
            const auto vf = d2h<std::uint16_t>(vc, cache_elems, stream);
            const auto got = d2h<float>(out, out_elems, stream);
            std::vector<float> ref(out_elems, 0.0f);
            for (int t = 0; t < rows; ++t) {
                for (int hd = 0; hd < qh; ++hd) {
                    const int kh = hd / group;
                    std::vector<float> sc;
                    float mx = -INFINITY;
                    for (int p = lo; p <= hi; ++p) {
                        const int slot = ring > 0 ? p % ring : p;
                        const std::uint16_t* kk = kf.data() + std::size_t(kh * slots + slot) * D;
                        const float* qq = qr.data() + (std::size_t(t) * qh + hd) * D;
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            float kvf;
                            __half hh;
                            std::memcpy(&hh, &kk[d], 2);
                            kvf = __half2float(hh);
                            dot += qq[d] * kvf * scale;
                        }
                        sc.push_back(dot);
                        mx = std::max(mx, dot);
                    }
                    float sum = 0.0f;
                    for (float& v : sc) {
                        v = std::exp(v - mx);
                        sum += v;
                    }
                    float* dst = ref.data() + (std::size_t(t) * qh + hd) * D;
                    for (std::size_t i = 0; i < sc.size(); ++i) {
                        const int p = lo + int(i);
                        const int slot = ring > 0 ? p % ring : p;
                        const std::uint16_t* vv = vf.data() + std::size_t(kh * slots + slot) * D;
                        const float w = sc[i] / sum;
                        for (int d = 0; d < D; ++d) {
                            __half hh;
                            std::memcpy(&hh, &vv[d], 2);
                            dst[d] += w * __half2float(hh);
                        }
                    }
                }
            }
            double max_abs = 0.0, mag = 0.0;
            for (std::size_t i = 0; i < out_elems; ++i) {
                max_abs = std::max(max_abs, std::fabs(double(ref[i]) - double(got[i])));
                mag = std::max(mag, std::fabs(double(ref[i])));
            }
            if (max_abs > 1e-3 + 1e-3 * mag) {
                std::fprintf(stderr, "inkling2_dspark_attention %s max_abs=%.6g mag=%.6g FAIL\n",
                             full ? "full" : "sliding", max_abs, mag);
                ok = false;
            } else {
                std::printf("inkling2_dspark_attention %s max_abs=%.4g mag=%.4g PASS\n",
                            full ? "full" : "sliding", max_abs, mag);
            }
        }
    }
    return ok;
}

// DFlash2 drafter kernels: dynamic grouped convolution, top-16 candidates, selector step over
// Q4_K codebook rows, and symmetric-window attention over a context ring plus a block.
bool test_dflash2_ops(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    bool ok = true;
    std::mt19937 rng(51223);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    // conv2: side 0 prepare and side 1 residual add.
    {
        const int rows = 5, hidden = 64, groups = hidden / 16;
        std::vector<float> x(std::size_t(rows) * hidden), coeff(std::size_t(rows) * 4 * groups),
            base(std::size_t(4) * hidden);
        for (auto& v : x) v = dist(rng);
        for (auto& v : coeff) v = dist(rng) * 0.25f;
        for (auto& v : base) v = dist(rng) * 0.5f;
        DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "df2t_x");
        DeviceBuffer cd = DeviceBuffer::allocate(coeff.size() * 4, "df2t_c");
        DeviceBuffer bd = DeviceBuffer::allocate(base.size() * 4, "df2t_b");
        DeviceBuffer od = DeviceBuffer::allocate(x.size() * 4, "df2t_o");
        DeviceBuffer rd = DeviceBuffer::allocate(x.size() * 4, "df2t_r");
        h2d(xd, x, stream);
        h2d(cd, coeff, stream);
        h2d(bd, base, stream);
        h2d(rd, x, stream);
        ops::dflash2::conv2_f32(xd.as<float>(), cd.as<float>(), bd.as<float>(), rows, hidden,
                                groups, 0, od.as<float>(), h);
        ops::dflash2::conv2_f32(xd.as<float>(), cd.as<float>(), bd.as<float>(), rows, hidden,
                                groups, 1, rd.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto got0 = d2h<float>(od, x.size(), stream);
        const auto got1 = d2h<float>(rd, x.size(), stream);
        std::vector<float> ref0(x.size()), ref1(x);
        for (int t = 0; t < rows; ++t)
            for (int ch = 0; ch < hidden; ++ch) {
                const int g = ch / 16;
                const std::size_t i = std::size_t(t) * hidden + ch;
                const std::size_t prev = std::size_t(t - 1) * hidden + ch;
                const std::size_t c00 = std::size_t(t) * 4 * groups + g;
                const std::size_t c01 = c00 + groups;
                const std::size_t c10 = c00 + 2 * groups;
                const std::size_t c11 = c00 + 3 * groups;
                float y0 = (base[ch] + coeff[c00]) * x[i];
                float y1 = (base[2 * hidden + ch] + coeff[c10]) * x[i];
                if (t > 0) {
                    y0 += (base[hidden + ch] + coeff[c01]) * x[prev];
                    y1 += (base[3 * hidden + ch] + coeff[c11]) * x[prev];
                }
                ref0[i] = y0;
                ref1[i] += y1;
            }
        double e0 = 0, e1 = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            e0 = std::max(e0, std::fabs(double(got0[i]) - double(ref0[i])));
            e1 = std::max(e1, std::fabs(double(got1[i]) - double(ref1[i])));
        }
        if (e0 > 1e-5 || e1 > 1e-5) {
            std::fprintf(stderr, "dflash2_conv2 mismatch e0=%.6g e1=%.6g\n", e0, e1);
            ok = false;
        } else {
            std::printf("dflash2_conv2 e0=%.3g e1=%.3g PASS\n", e0, e1);
        }
    }
    // top-k 16 exact descending score, lower id on ties.
    {
        const int rows = 2, vocab = 512, valid = 500, k = 16;
        std::vector<float> logits(std::size_t(rows) * vocab);
        std::uniform_int_distribution<int> idist(0, 40);
        for (auto& v : logits) v = float(idist(rng)) * 0.1f;
        std::vector<float> orig = logits;
        DeviceBuffer ld = DeviceBuffer::allocate(logits.size() * 4, "df2t_logits");
        DeviceBuffer ids = DeviceBuffer::allocate(std::size_t(rows) * k * 4, "df2t_ids");
        DeviceBuffer sc = DeviceBuffer::allocate(std::size_t(rows) * k * 4, "df2t_sc");
        h2d(ld, logits, stream);
        ops::dflash2::topk_f32(ld.as<float>(), rows, vocab, valid, k, ids.as<std::int32_t>(),
                               sc.as<float>(), h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto gid = d2h<std::int32_t>(ids, std::size_t(rows) * k, stream);
        const auto gsc = d2h<float>(sc, std::size_t(rows) * k, stream);
        for (int r = 0; r < rows; ++r) {
            std::vector<int> ord(valid);
            for (int i = 0; i < valid; ++i) ord[std::size_t(i)] = i;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                const float va = orig[std::size_t(r) * vocab + std::size_t(a)];
                const float vb = orig[std::size_t(r) * vocab + std::size_t(b)];
                return va != vb ? va > vb : a < b;
            });
            for (int i = 0; i < k; ++i) {
                const int e = ord[std::size_t(i)];
                const float ev = orig[std::size_t(r) * vocab + std::size_t(e)];
                if (gid[std::size_t(r) * k + std::size_t(i)] != e ||
                    gsc[std::size_t(r) * k + std::size_t(i)] != ev) {
                    if (ok)
                        std::fprintf(stderr, "top16 mismatch r=%d i=%d got=%d(%.6g) expect=%d(%.6g)\n",
                                     r, i, gid[std::size_t(r) * k + std::size_t(i)],
                                     double(gsc[std::size_t(r) * k + std::size_t(i)]), e,
                                     double(ev));
                    ok = false;
                }
            }
        }
        std::printf("dflash2_top16 %s\n", ok ? "PASS" : "FAIL");
    }
    // Selector step over Q4_K rows vs the contract's edge formula.
    {
        const int vocab = 32, rank = 256;
        std::vector<std::uint8_t> pred(std::size_t(vocab) * 144),
            succ(std::size_t(vocab) * 144);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto& b : pred) b = static_cast<std::uint8_t>(bd(rng));
        for (auto& b : succ) b = static_cast<std::uint8_t>(bd(rng));
        for (int r = 0; r < vocab; ++r) {
            for (auto* cb : {&pred, &succ}) {
                std::uint8_t* blk = cb->data() + std::size_t(r) * 144;
                blk[0] = 0x00; blk[1] = 0x3C; // d = 1.0
                blk[2] = 0x00; blk[3] = 0x38; // dmin = 0.5
            }
        }
        auto dec = [](const std::uint8_t* blk, float* out) {
            auto f16 = [](std::uint16_t bits) {
                __half hh;
                std::memcpy(&hh, &bits, 2);
                return __half2float(hh);
            };
            std::uint32_t d2w = 0, w0 = 0, w1 = 0, w2 = 0;
            std::memcpy(&d2w, blk, 4);
            std::memcpy(&w0, blk + 4, 4);
            std::memcpy(&w1, blk + 8, 4);
            std::memcpy(&w2, blk + 12, 4);
            const float dall = f16(std::uint16_t(d2w & 0xFFFFu));
            const float dmin = f16(std::uint16_t(d2w >> 16));
            for (int idx = 0; idx < 256; ++idx) {
                const int il = idx >> 6, off = idx - il * 64;
                const int sh = (il & 1) * 16;
                const std::uint32_t psc = (w0 >> sh) & 0xFFFFu;
                const std::uint32_t pmn = (w1 >> sh) & 0xFFFFu;
                const std::uint32_t phi = (w2 >> sh) & 0xFFFFu;
                const int b0 = int(psc & 0xFFu), b1 = int(psc >> 8);
                const int m0 = int(pmn & 0xFFu), m1 = int(pmn >> 8);
                const int h0 = int(phi & 0xFFu), h1 = int(phi >> 8);
                const bool hi = il >= 2;
                const int sc0 = hi ? ((h0 & 15) | ((b0 >> 6) << 4)) : (b0 & 63);
                const int mn0 = hi ? ((h0 >> 4) | ((m0 >> 6) << 4)) : (m0 & 63);
                const int sc1 = hi ? ((h1 & 15) | ((b1 >> 6) << 4)) : (b1 & 63);
                const int mn1 = hi ? ((h1 >> 4) | ((m1 >> 6) << 4)) : (m1 & 63);
                const std::uint8_t* qb = blk + 16 + 32 * il;
                int nib;
                float ds, dm;
                if (off < 32) {
                    nib = qb[off] & 15;
                    ds = dall * float(sc0);
                    dm = dmin * float(mn0);
                } else {
                    nib = qb[off - 32] >> 4;
                    ds = dall * float(sc1);
                    dm = dmin * float(mn1);
                }
                out[idx] = ds * float(nib) - dm;
            }
        };
        std::vector<float> g(rank);
        for (auto& v : g) v = dist(rng);
        std::vector<std::int32_t> cands(16);
        std::vector<float> unary(16);
        std::vector<int> picks;
        for (int i = 0; i < 16; ++i) picks.push_back((i * 4 + 3) % vocab);
        for (int i = 0; i < 16; ++i) cands[std::size_t(i)] = picks[std::size_t(i)];
        for (auto& v : unary) v = dist(rng);
        DeviceBuffer pd = DeviceBuffer::allocate(pred.size(), "df2t_pred");
        DeviceBuffer sd = DeviceBuffer::allocate(succ.size(), "df2t_succ");
        DeviceBuffer gd = DeviceBuffer::allocate(g.size() * 4, "df2t_g");
        DeviceBuffer cid = DeviceBuffer::allocate(16 * 4, "df2t_cid");
        DeviceBuffer cs = DeviceBuffer::allocate(16 * 4, "df2t_cs");
        DeviceBuffer prev = DeviceBuffer::allocate(4, "df2t_prev");
        DeviceBuffer draft = DeviceBuffer::allocate(4, "df2t_draft");
        h2d(pd, pred, stream);
        h2d(sd, succ, stream);
        h2d(gd, g, stream);
        h2d(cid, cands, stream);
        h2d(cs, unary, stream);
        const std::int32_t anchor = 7;
        NINFER_HIP_CHECK(hipMemcpyAsync(prev.data(), &anchor, 4, hipMemcpyHostToDevice, h));
        ops::dflash2::selector_step_q4k_f32(pd.as<std::uint8_t>(), sd.as<std::uint8_t>(),
                                            gd.as<float>(), cid.as<std::int32_t>(),
                                            cs.as<float>(), prev.as<std::int32_t>(),
                                            draft.as<std::int32_t>(), rank, 16, 0.0f, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto got_draft = d2h<std::int32_t>(draft, 1, stream);
        const auto got_prev = d2h<std::int32_t>(prev, 1, stream);
        std::vector<float> pv(256), prod(256);
        dec(pred.data() + std::size_t(anchor) * 144, pv.data());
        for (int r = 0; r < 256; ++r) prod[std::size_t(r)] = pv[std::size_t(r)] * g[std::size_t(r)];
        float best = -INFINITY;
        int bc = 0;
        for (int c = 0; c < 16; ++c) {
            std::vector<float> sv(256);
            dec(succ.data() + std::size_t(cands[std::size_t(c)]) * 144, sv.data());
            float dot = 0.0f;
            for (int r = 0; r < 256; ++r) dot += prod[std::size_t(r)] * sv[std::size_t(r)];
            const float e = unary[std::size_t(c)] + dot;
            if (e > best) {
                best = e;
                bc = c;
            }
        }
        const int expect = cands[std::size_t(bc)];
        if (got_draft[0] != expect || got_prev[0] != expect) {
            std::fprintf(stderr, "dflash2_selector mismatch got=%d/%d expect=%d\n", got_draft[0],
                         got_prev[0], expect);
            ok = false;
        } else {
            std::printf("dflash2_selector id=%d edge=%.5f PASS\n", expect, best);
        }
    }
    // Selector step over Q2_0 (type 42) codebook rows: 4 x 64-value blocks x 18 B = 72 B.
    {
        const int vocab = 32, rank = 256;
        const std::size_t row_bytes = 72;
        std::vector<std::uint8_t> pred(std::size_t(vocab) * row_bytes),
            succ(std::size_t(vocab) * row_bytes);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto& b : pred) b = static_cast<std::uint8_t>(bd(rng));
        for (auto& b : succ) b = static_cast<std::uint8_t>(bd(rng));
        const __half half_scale = __float2half_rn(0.5f);
        std::uint16_t half_bits = 0;
        std::memcpy(&half_bits, &half_scale, 2);
        for (int r = 0; r < vocab; ++r) {
            for (auto* cb : {&pred, &succ}) {
                for (int blk_i = 0; blk_i < 4; ++blk_i) {
                    std::uint8_t* blk = cb->data() + std::size_t(r) * row_bytes + blk_i * 18;
                    blk[0] = static_cast<std::uint8_t>(half_bits & 0xFFu);
                    blk[1] = static_cast<std::uint8_t>(half_bits >> 8);
                }
            }
        }
        auto dec = [](const std::uint8_t* row, float* out) {
            auto f16 = [](std::uint16_t bits) {
                __half hh;
                std::memcpy(&hh, &bits, 2);
                return __half2float(hh);
            };
            for (int idx = 0; idx < 256; ++idx) {
                const int bi = idx >> 6;
                const int off = idx & 63;
                const std::uint8_t* blk = row + bi * 18;
                const float d = f16(std::uint16_t(blk[0]) | (std::uint16_t(blk[1]) << 8));
                const int code = (int(blk[2 + (off >> 2)]) >> (2 * (off & 3))) & 3;
                out[idx] = float(code - 1) * d;
            }
        };
        std::vector<float> g(rank);
        for (auto& v : g) v = dist(rng);
        std::vector<std::int32_t> cands(16);
        std::vector<float> unary(16);
        for (int i = 0; i < 16; ++i) cands[std::size_t(i)] = (i * 4 + 3) % vocab;
        for (auto& v : unary) v = dist(rng);
        DeviceBuffer pd = DeviceBuffer::allocate(pred.size(), "df2q2_pred");
        DeviceBuffer sd = DeviceBuffer::allocate(succ.size(), "df2q2_succ");
        DeviceBuffer gd = DeviceBuffer::allocate(g.size() * 4, "df2q2_g");
        DeviceBuffer cid = DeviceBuffer::allocate(16 * 4, "df2q2_cid");
        DeviceBuffer cs = DeviceBuffer::allocate(16 * 4, "df2q2_cs");
        DeviceBuffer prev = DeviceBuffer::allocate(4, "df2q2_prev");
        DeviceBuffer draft = DeviceBuffer::allocate(4, "df2q2_draft");
        h2d(pd, pred, stream);
        h2d(sd, succ, stream);
        h2d(gd, g, stream);
        h2d(cid, cands, stream);
        h2d(cs, unary, stream);
        const std::int32_t anchor = 5;
        NINFER_HIP_CHECK(hipMemcpyAsync(prev.data(), &anchor, 4, hipMemcpyHostToDevice, h));
        ops::dflash2::selector_step_q2_0_f32(
            pd.as<std::uint8_t>(), sd.as<std::uint8_t>(), gd.as<float>(),
            cid.as<std::int32_t>(), cs.as<float>(), prev.as<std::int32_t>(),
            draft.as<std::int32_t>(), rank, 16, 0.0f, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto got_draft = d2h<std::int32_t>(draft, 1, stream);
        const auto got_prev = d2h<std::int32_t>(prev, 1, stream);
        std::vector<float> pv(256), prod(256);
        dec(pred.data() + std::size_t(anchor) * row_bytes, pv.data());
        for (int r = 0; r < 256; ++r) prod[std::size_t(r)] = pv[std::size_t(r)] * g[std::size_t(r)];
        float best = -INFINITY;
        int bc = 0;
        for (int c = 0; c < 16; ++c) {
            std::vector<float> sv(256);
            dec(succ.data() + std::size_t(cands[std::size_t(c)]) * row_bytes, sv.data());
            float dot = 0.0f;
            for (int r = 0; r < 256; ++r) dot += prod[std::size_t(r)] * sv[std::size_t(r)];
            const float e = unary[std::size_t(c)] + dot;
            if (e > best) {
                best = e;
                bc = c;
            }
        }
        const int expect = cands[std::size_t(bc)];
        if (got_draft[0] != expect || got_prev[0] != expect) {
            std::fprintf(stderr, "dflash2_selector_q2_0 mismatch got=%d/%d expect=%d\n",
                         got_draft[0], got_prev[0], expect);
            ok = false;
        } else {
            std::printf("dflash2_selector_q2_0 id=%d edge=%.5f PASS\n", expect, best);
        }
    }
    // Symmetric-window attention over a ring and the block vs host oracle.
    {
        const int rows = 4, qh = 8, kvh = 2, D = 128, slots = 8;
        const int frontier = 10, window = 8; // context visible positions 10+t-7 .. 9
        const int group = qh / kvh;
        std::vector<std::uint16_t> ctxk(std::size_t(slots) * kvh * D),
            ctxv(std::size_t(slots) * kvh * D), blkk(std::size_t(kvh) * rows * D),
            blkv(std::size_t(kvh) * rows * D);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        auto f16 = [](float v) {
            __half hh = __float2half_rn(v);
            std::uint16_t b;
            std::memcpy(&b, &hh, 2);
            return b;
        };
        for (auto& v : ctxk) v = f16(ud(rng));
        for (auto& v : ctxv) v = f16(ud(rng));
        for (auto& v : blkk) v = f16(ud(rng));
        for (auto& v : blkv) v = f16(ud(rng));
        std::vector<float> q(std::size_t(rows) * qh * D);
        for (auto& v : q) v = ud(rng);
        DeviceBuffer ckd = DeviceBuffer::allocate(ctxk.size() * 2, "df2t_ck");
        DeviceBuffer cvd = DeviceBuffer::allocate(ctxv.size() * 2, "df2t_cv");
        DeviceBuffer bkd = DeviceBuffer::allocate(blkk.size() * 2, "df2t_bk");
        DeviceBuffer bvd = DeviceBuffer::allocate(blkv.size() * 2, "df2t_bv");
        DeviceBuffer qd = DeviceBuffer::allocate(q.size() * 4, "df2t_q");
        DeviceBuffer od = DeviceBuffer::allocate(q.size() * 4, "df2t_attno");
        h2d(ckd, ctxk, stream);
        h2d(cvd, ctxv, stream);
        h2d(bkd, blkk, stream);
        h2d(bvd, blkv, stream);
        h2d(qd, q, stream);
        const float scale = 1.0f / std::sqrt(float(D));
        ops::dflash2::attention_f32(
            qd.as<float>(), ckd.as<std::uint16_t>(), cvd.as<std::uint16_t>(), slots,
            bkd.as<std::uint16_t>(), bvd.as<std::uint16_t>(), od.as<float>(), rows, qh, kvh, D,
            frontier, window, scale, h);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const auto got = d2h<float>(od, q.size(), stream);
        auto hf = [](std::uint16_t bits) {
            __half hh;
            std::memcpy(&hh, &bits, 2);
            return __half2float(hh);
        };
        double max_abs = 0.0, mag = 0.0;
        for (int t = 0; t < rows; ++t)
            for (int hd = 0; hd < qh; ++hd) {
                const int kh = hd / group;
                const int pos = frontier + t;
                int lo = std::max(0, pos - window + 1);
                std::vector<float> sc;
                float mx = -INFINITY;
                for (int p = lo; p < frontier; ++p) {
                    const int slot = p % slots;
                    const std::size_t kb = (std::size_t(kh) * slots + slot) * D;
                    const float* qr = q.data() + (std::size_t(t) * qh + hd) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d)
                        dot += qr[d] * hf(ctxk[kb + d]) * scale;
                    sc.push_back(dot);
                    mx = std::max(mx, dot);
                }
                for (int j = 0; j < rows; ++j) {
                    const std::size_t kb = (std::size_t(kh) * rows + j) * D;
                    const float* qr = q.data() + (std::size_t(t) * qh + hd) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qr[d] * hf(blkk[kb + d]) * scale;
                    sc.push_back(dot);
                    mx = std::max(mx, dot);
                }
                float sum = 0.0f;
                for (float& v : sc) {
                    v = std::exp(v - mx);
                    sum += v;
                }
                float* ref = new float[D]();
                for (std::size_t i = 0; i < sc.size(); ++i) {
                    const float w = sc[i] / sum;
                    const std::size_t kb = i < std::size_t(frontier - lo)
                                               ? (std::size_t(kh) * slots + (lo + int(i)) % slots) * D
                                               : (std::size_t(kh) * rows +
                                                  (int(i) - (frontier - lo))) * D;
                    const std::uint16_t* vv = i < std::size_t(frontier - lo) ? ctxv.data() + kb
                                                                             : blkv.data() + kb;
                    for (int d = 0; d < D; ++d) ref[d] += w * hf(vv[d]);
                }
                const float* gp = got.data() + (std::size_t(t) * qh + hd) * D;
                for (int d = 0; d < D; ++d) {
                    max_abs = std::max(max_abs, std::fabs(double(ref[d]) - double(gp[d])));
                    mag = std::max(mag, std::fabs(double(ref[d])));
                }
                delete[] ref;
            }
        if (max_abs > 1e-3 + 1e-3 * mag) {
            std::fprintf(stderr, "dflash2_attention mismatch max_abs=%.6g mag=%.6g\n", max_abs,
                         mag);
            ok = false;
        } else {
            std::printf("dflash2_attention max_abs=%.4g mag=%.4g PASS\n", max_abs, mag);
        }
    }
    return ok;
}

bool test_ds4_mtp_ops(Device& device, Stream& stream) {
    (void)device;
    const auto h = stream.handle();
    std::mt19937 rng(41209);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const int tokens = 5, streams = 4, hidden = 64;
    const std::size_t total = std::size_t(tokens) * streams * hidden;
    std::vector<float> x(total), e(std::size_t(tokens) * hidden), ref;
    for (auto& v : x) v = dist(rng);
    for (auto& v : e) v = dist(rng);
    ref = x;
    for (int t = 0; t < tokens; ++t)
        for (int s = 0; s < streams; ++s)
            for (int d = 0; d < hidden; ++d)
                ref[(std::size_t(t) * streams + s) * hidden + d] +=
                    e[std::size_t(t) * hidden + d];
    DeviceBuffer xd = DeviceBuffer::allocate(total * 4, "ds4m_x");
    DeviceBuffer ed = DeviceBuffer::allocate(e.size() * 4, "ds4m_e");
    h2d(xd, x, stream);
    h2d(ed, e, stream);
    ops::ds4_mtp::add_stream_broadcast_f32(xd.as<float>(), ed.as<float>(), tokens, streams,
                                           hidden, h);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    const auto got = d2h<float>(xd, total, stream);
    double max_abs = 0.0;
    bool exact = true;
    for (std::size_t i = 0; i < total; ++i) {
        max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(ref[i])));
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) exact = false;
    }
    const bool pass = exact;
    std::printf("ds4_mtp_add_stream max_abs=%.3g exact=%d %s\n", max_abs, int(exact),
                pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    try {
        Device device;
        auto stream = device.create_stream();
        const bool ok = test_nvfp4(device, *stream) && test_mxfp4(device, *stream) &&
                        test_q2_0_codecs(device, *stream) &&
                        test_rocmfpx_codecs(device, *stream) &&
                        test_tq_codecs(device, *stream) &&
                        test_q8_multi(device, *stream) && test_q8_i8_dense(device, *stream) &&
                        test_qwen4_state_ops(device, *stream) &&
                        test_kv_int8_attention(device, *stream) &&
                        test_kv_paged_attention(device, *stream) &&
    test_kv_paged_page_attention(device, *stream) &&
    test_kv_rot4_attention(device, *stream) &&
    test_qsa_sparse_quantized(device, *stream) &&
    test_qwen4_paged_rot_kv(device, *stream) &&
    test_inkling2_rot_kv(device, *stream) &&
    test_inkling2_dspark_ops(device, *stream) &&
    test_dflash2_ops(device, *stream) &&
    test_ds4_mtp_ops(device, *stream) &&
    test_kv_nvfp4_codec(device, *stream) &&
    test_dense_kv_rot4(device, *stream) &&
                        test_argmax_prob(device, *stream) &&
                        test_attention_grouped_oracle(device, *stream) &&
                        test_short_decode_oracles(device, *stream) &&
                        test_matmul_multi_types(device, *stream) && test_gdn_fused(device, *stream) &&
                        test_fused_moe(device, *stream) && test_grouped_moe(device, *stream) &&
                        test_laguna_ops(device, *stream) && test_ds41_select();
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
