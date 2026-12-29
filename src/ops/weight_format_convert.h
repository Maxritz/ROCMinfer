// Weight format conversion for low-bit kernels (ExaGEMM / CascadeLUT / BITCOS).
//
// Converts standard quantized weights (Q4_0, Q8_0, BF16) into the packed
// formats expected by the specialized GEMV kernels:
//
//   - 2-bit packed (type 200): 16 weights per uint32_t, each 2 bits.
//     Values map {0,1,2,3} → {-1.5, -0.5, +0.5, +1.5} × per-row scale.
//     Used by bitpacked_gemv_2bit_kernel (ExaGEMM, arXiv:2607.14622).
//
//   - Ternary packed (type 201): 4 ternary weights per byte, each 2 bits.
//     Values map {0,1,2} → {0, +1, -1}. Code 3 unused.
//     Used by ternary_lut_gemv_kernel (CascadeLUT/BITCOS, arXiv:2608.00720).
//
// The conversion is a one-time cost at model load time. The converted weights
// are stored alongside the original GGUF tensors and selected by the dispatch
// when the corresponding env var is set.
//
// Behind ROCMINFER_RDNA2_EXAGEMM=1 / ROCMINFER_RDNA2_CASCADE_LUT=1.

#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace rocminfer::ops::ggml {

// Type codes for custom packed formats (above the standard GGUF range).
constexpr std::uint32_t kBitpacked2 = 200;  // 2-bit packed: 16 weights per uint32
constexpr std::uint32_t kTernary    = 201;  // Ternary packed: 4 weights per byte

// ── 2-bit packed format ──────────────────────────────────────────────
// Layout: [rows][k/16] uint32_t values + [rows] float scales.
// Each uint32_t holds 16 weights for one row at one K position group.
// Weight code: {0,1,2,3} → {-1.5, -0.5, +0.5, +1.5} × scale[row].
//
// Storage: scales array followed by packed weights.
// Total bytes: rows * sizeof(float) + rows * (k/16) * sizeof(uint32_t).

inline std::vector<std::uint8_t> convert_to_bitpacked2(
    const float* weights, int rows, int k) {
    if (weights == nullptr || rows <= 0 || k <= 0)
        throw std::invalid_argument("convert_to_bitpacked2: invalid dimensions");
    if (k % 16 != 0)
        throw std::invalid_argument("convert_to_bitpacked2: k must be divisible by 16");
    if (rows % 16 != 0)
        throw std::invalid_argument("convert_to_bitpacked2: rows must be divisible by 16");

    const std::size_t scale_bytes = static_cast<std::size_t>(rows) * sizeof(float);
    const std::size_t packed_bytes = static_cast<std::size_t>(rows) *
                                     static_cast<std::size_t>(k / 16) * sizeof(std::uint32_t);
    std::vector<std::uint8_t> result(scale_bytes + packed_bytes, 0);

    // Scales array
    float* scales = reinterpret_cast<float*>(result.data());
    // Packed weights
    std::uint32_t* packed = reinterpret_cast<std::uint32_t*>(result.data() + scale_bytes);

    for (int r = 0; r < rows; ++r) {
        const float* wrow = weights + static_cast<std::size_t>(r) * k;
        // Find the max absolute value for this row → scale
        float max_abs = 0.0f;
        for (int i = 0; i < k; ++i)
            max_abs = std::max(max_abs, std::abs(wrow[i]));
        // Scale so that max_abs maps to code 3 (= +1.5 × scale)
        // scale = max_abs / 1.5
        float scale = max_abs > 0.0f ? max_abs / 1.5f : 1.0f;
        scales[r] = scale;

        // Pack 16 weights per uint32
        for (int ki = 0; ki < k; ki += 16) {
            std::uint32_t packed_val = 0;
            for (int s = 0; s < 16; ++s) {
                float normalized = wrow[ki + s] / (scale + 1e-8f);
                // Map to {0,1,2,3}: round to nearest of {-1.5, -0.5, +0.5, +1.5}
                // code = round(normalized + 1.5)
                int code = static_cast<int>(std::round(normalized + 1.5f));
                code = std::clamp(code, 0, 3);
                packed_val |= (static_cast<std::uint32_t>(code) << (s * 2));
            }
            packed[static_cast<std::size_t>(r) * (k / 16) + ki / 16] = packed_val;
        }
    }

    return result;
}

// Get the scale array pointer from a packed buffer.
inline const float* bitpacked2_scales(const std::uint8_t* packed) {
    return reinterpret_cast<const float*>(packed);
}

// Get the weight array pointer from a packed buffer.
inline const std::uint32_t* bitpacked2_weights(const std::uint8_t* packed, int rows) {
    return reinterpret_cast<const std::uint32_t*>(packed + static_cast<std::size_t>(rows) * sizeof(float));
}

// Total bytes for a bitpacked2 tensor.
inline std::size_t bitpacked2_bytes(int rows, int k) {
    return static_cast<std::size_t>(rows) * sizeof(float) +
           static_cast<std::size_t>(rows) * static_cast<std::size_t>(k / 16) * sizeof(std::uint32_t);
}

// ── Ternary packed format ────────────────────────────────────────────
// Layout: [rows][k/4] bytes, each holding 4 ternary weights.
// Weight code: {0,1,2} → {0, +1, -1}. Code 3 is unused (treated as 0).
//
// Ternarization: round(weight / scale) → {-1, 0, +1}
// scale = threshold for rounding to nonzero.
//
// Total bytes: rows * (k/4).

inline std::vector<std::uint8_t> convert_to_ternary(
    const float* weights, int rows, int k) {
    if (weights == nullptr || rows <= 0 || k <= 0)
        throw std::invalid_argument("convert_to_ternary: invalid dimensions");
    if (k % 4 != 0)
        throw std::invalid_argument("convert_to_ternary: k must be divisible by 4");

    const std::size_t packed_bytes = static_cast<std::size_t>(rows) *
                                     static_cast<std::size_t>(k / 4);
    std::vector<std::uint8_t> result(packed_bytes, 0);

    // Ternarization threshold: per-row adaptive
    for (int r = 0; r < rows; ++r) {
        const float* wrow = weights + static_cast<std::size_t>(r) * k;
        // Compute per-row threshold: mean absolute value × 0.4
        float sum_abs = 0.0f;
        for (int i = 0; i < k; ++i) sum_abs += std::abs(wrow[i]);
        float threshold = (sum_abs / k) * 0.4f;

        // Pack 4 ternary weights per byte
        for (int ki = 0; ki < k; ki += 4) {
            std::uint8_t packed_val = 0;
            for (int s = 0; s < 4; ++s) {
                float w = wrow[ki + s];
                int code;
                if (w > threshold) code = 1;       // +1
                else if (w < -threshold) code = 2;  // -1
                else code = 0;                      // 0
                packed_val |= (static_cast<std::uint8_t>(code) << (s * 2));
            }
            result[static_cast<std::size_t>(r) * (k / 4) + ki / 4] = packed_val;
        }
    }

    return result;
}

// Total bytes for a ternary tensor.
inline std::size_t ternary_bytes(int rows, int k) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(k / 4);
}

// ── Batch conversion: convert all expert weight tensors ──────────────
// Given a set of expert weights (as float arrays), convert them all to the
// target format. Returns a vector of converted buffers, one per expert.
inline std::vector<std::vector<std::uint8_t>> convert_experts_to_bitpacked2(
    const std::vector<const float*>& expert_weights,
    int rows, int k) {
    std::vector<std::vector<std::uint8_t>> result;
    result.reserve(expert_weights.size());
    for (const float* w : expert_weights) {
        if (w) result.push_back(convert_to_bitpacked2(w, rows, k));
        else result.push_back({});
    }
    return result;
}

inline std::vector<std::vector<std::uint8_t>> convert_experts_to_ternary(
    const std::vector<const float*>& expert_weights,
    int rows, int k) {
    std::vector<std::vector<std::uint8_t>> result;
    result.reserve(expert_weights.size());
    for (const float* w : expert_weights) {
        if (w) result.push_back(convert_to_ternary(w, rows, k));
        else result.push_back({});
    }
    return result;
}

} // namespace rocminfer::ops::ggml
