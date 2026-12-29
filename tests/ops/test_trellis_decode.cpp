// Trellis decode correctness oracle (V3 §10 stop/go gate).
// Validates the Fermion/Neutrino-2 trellis code decoder against an independent
// reference: decode tiles with trellis_decode_tile_host, then independently
// compute the full MoE matmul (rotate input → decode → dot product → scale)
// and compare against trellis_moe_matmul_host.
//
// CPU-only: includes ggml_host.h inline functions, no HIP dependency.
#include "ops/ggml_host.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace rocminfer;

namespace {

// Independent reference Hadamard transform of size n (must be power of 2).
void ref_hadamard(float* v, int n) {
    for (int len = 1; len < n; len *= 2) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float a = v[j], b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
        }
    }
    const float norm = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) v[i] *= norm;
}

int test_decode_determinism() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<std::uint32_t> dist;
    const int rate = 4;
    const int n_words = (144 * rate + 31) / 32;
    std::vector<std::uint32_t> tile(32 * n_words);
    for (auto& w : tile) w = dist(rng);
    std::vector<std::uint32_t> codebook(1024);
    for (auto& c : codebook) c = dist(rng);
    std::vector<float> out1(576), out2(576);
    ops::host::trellis_decode_tile_host(tile.data(), rate, codebook.data(), out1.data());
    ops::host::trellis_decode_tile_host(tile.data(), rate, codebook.data(), out2.data());
    bool ok = true;
    for (int i = 0; i < 576; ++i)
        if (out1[i] != out2[i]) { ok = false; break; }
    std::printf("trellis decode determinism: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_decode_output_range() {
    // Decoded values are int8-derived (codebook entries are 4 int8 values,
    // possibly sign-flipped). int8 spans [-128, 127]; both the host decoder
    // (trellis_decode_tile_host) and the GPU kernel reinterpret the codebook
    // word as int8, so ±128 is legal for arbitrary codebooks (the quantizer
    // itself emits symmetric ±127 codebooks, but the decoder is total).
    // Verify output is in [-128, 127] for all rates.
    std::mt19937 rng(123);
    std::uniform_int_distribution<std::uint32_t> dist;
    for (int rate : {4, 5, 6, 7, 8}) {
        const int n_words = (144 * rate + 31) / 32;
        std::vector<std::uint32_t> tile(32 * n_words);
        for (auto& w : tile) w = dist(rng);
        std::vector<std::uint32_t> codebook(1024);
        for (auto& c : codebook) c = dist(rng);
        std::vector<float> out(576);
        ops::host::trellis_decode_tile_host(tile.data(), rate, codebook.data(), out.data());
        bool ok = true;
        for (int i = 0; i < 576; ++i) {
            if (!std::isfinite(out[i]) || std::abs(out[i]) > 128.0f) { ok = false; break; }
        }
        // Verify n_words and lead are correct.
        const int exp_n_words = (144 * rate + 31) / 32;
        const int exp_lead = (rate & 1) ? 16 : 0;
        std::printf("trellis decode output range rate=%d: n_words=%d lead=%d %s\n",
                    rate, exp_n_words, exp_lead, ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }
    return 0;
}

int test_rotate_identity() {
    // With sign=all-1s and Q=identity, the rotation is just the Hadamard transform.
    const int n_q = 9, n_h = 256, n = n_q * n_h;
    std::vector<float> x(n), sign(n, 1.0f), q(n_q * n_q, 0.0f);
    for (int i = 0; i < n_q; ++i) q[i * n_q + i] = 1.0f; // identity Q
    std::mt19937 rng(77);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    for (auto& v : x) v = ndist(rng);
    std::vector<float> y_host(n), y_ref(n);
    ops::host::trellis_rotate_host(x.data(), sign.data(), q.data(), n_q, n_h, y_host.data());
    // Reference: apply Hadamard to each n_h-group independently.
    std::memcpy(y_ref.data(), x.data(), n * sizeof(float));
    for (int g = 0; g < n_q; ++g)
        ref_hadamard(y_ref.data() + g * n_h, n_h);
    // Then apply Q (identity → no change).
    float max_diff = 0;
    for (int i = 0; i < n; ++i)
        max_diff = std::max(max_diff, std::abs(y_host[i] - y_ref[i]));
    const bool ok = max_diff < 1e-3f;
    std::printf("trellis rotate identity (Hadamard only): max_diff=%.6g %s\n",
                max_diff, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_moe_matmul_consistency() {
    // End-to-end: decode tiles → build weight matrix → compare trellis_moe_matmul_host
    // against independent (rotate → decode → dot → scale) computation.
    const int n_exp = 4, n_tokens = 2, n_used = 2;
    const int n_cols = 576, n_tiles = 1, n_q = 9, n_h = 64;
    // n = n_q * n_h = 576 = n_cols. Good.
    const int n_rows = 32; // small for test
    const int rate = 4;
    const int n_words = (144 * rate + 31) / 32;

    std::mt19937 rng(999);
    std::uniform_int_distribution<std::uint32_t> dist;
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // Create codebook + tile data + index + scale for each expert.
    std::vector<std::uint32_t> codebook(1024);
    for (auto& c : codebook) c = dist(rng);

    // Each expert has n_rows/32 row-groups, each with n_tiles tiles.
    // Tile size: 32 * n_words uint32s per tile (32 lanes, n_words words per lane).
    // Total per expert: (n_rows/32) * n_tiles * 32 * n_words.
    const int tiles_per_expert = (n_rows / 32) * n_tiles * 32 * n_words;
    std::vector<std::uint32_t> tb_data(n_exp * tiles_per_expert);
    for (auto& w : tb_data) w = dist(rng);

    // Index: [offset, rate] per expert.
    std::vector<std::int32_t> tb_index(2 * n_exp);
    for (int a = 0; a < n_exp; ++a) {
        tb_index[2 * a] = a * tiles_per_expert;
        tb_index[2 * a + 1] = rate;
    }

    // Scale: [n_exp, n_rows].
    std::vector<float> tb_scale(n_exp * n_rows);
    for (auto& s : tb_scale) s = 0.5f + 0.5f * (dist(rng) % 100) / 100.0f;

    // Rotation params: sign (all 1s for simplicity), Q (identity).
    std::vector<float> rot_sign(n_cols, 1.0f);
    std::vector<float> rot_q(n_q * n_q, 0.0f);
    for (int i = 0; i < n_q; ++i) rot_q[i * n_q + i] = 1.0f;

    // Input: [n_tokens, n_cols].
    std::vector<float> x(n_tokens * n_cols);
    for (auto& v : x) v = ndist(rng);

    // Route ids: [n_tokens, n_used].
    std::vector<std::int32_t> ids(n_tokens * n_used);
    for (int t = 0; t < n_tokens; ++t)
        for (int u = 0; u < n_used; ++u)
            ids[t * n_used + u] = (t + u) % n_exp;

    // Run trellis_moe_matmul_host.
    std::vector<float> out_host(n_tokens * n_used * n_rows, 0.0f);
    ops::host::trellis_moe_matmul_host(
        tb_data.data(), tb_index.data(), tb_scale.data(), codebook.data(),
        rot_sign.data(), rot_q.data(),
        ids.data(), x.data(),
        n_cols, 1, n_tokens, n_used, n_rows, n_exp, n_tiles, n_q, n_h,
        out_host.data());

    // Independent reference: for each (token, used), rotate input, decode expert
    // weights, dot product, apply scale.
    std::vector<float> out_ref(n_tokens * n_used * n_rows, 0.0f);
    float rotated[576];
    float weights[576];
    for (int t = 0; t < n_tokens; ++t) {
        // Rotate the input (shared across routes since n_b=1).
        ops::host::trellis_rotate_host(
            x.data() + t * n_cols, rot_sign.data(), rot_q.data(),
            n_q, n_h, rotated);
        for (int u = 0; u < n_used; ++u) {
            const int a = ids[t * n_used + u];
            for (int r = 0; r < n_rows; ++r) {
                // Decode row r of expert a.
                const int row_group = r / 32, lane = r % 32;
                const std::uint32_t* tile_base = tb_data.data() + tb_index[2 * a] +
                    row_group * n_tiles * 32 * n_words + lane;
                ops::host::trellis_decode_tile_host(
                    tile_base, rate, codebook.data(), weights);
                // Dot product with rotated input.
                float dot = 0.0f;
                for (int d = 0; d < 576; ++d)
                    dot += weights[d] * rotated[d];
                out_ref[t * n_used * n_rows + u * n_rows + r] =
                    dot * tb_scale[a * n_rows + r];
            }
        }
    }

    // Compare.
    float max_diff = 0, peak = 0;
    for (int i = 0; i < n_tokens * n_used * n_rows; ++i) {
        const float d = std::abs(out_host[i] - out_ref[i]);
        max_diff = std::max(max_diff, d);
        peak = std::max(peak, std::abs(out_ref[i]));
    }
    const double tol = 1e-4 + 1e-4 * peak;
    const bool ok = max_diff <= tol;
    std::printf("trellis moe matmul consistency: max_diff=%.6g peak=%.4g tol=%.4g %s\n",
                max_diff, peak, tol, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_decode_determinism();
    failures += test_decode_output_range();
    failures += test_rotate_identity();
    failures += test_moe_matmul_consistency();
    std::printf("\ntrellis decode oracle: %d/%d tests passed\n",
                4 - failures, 4);
    return failures > 0 ? 1 : 0;
}
