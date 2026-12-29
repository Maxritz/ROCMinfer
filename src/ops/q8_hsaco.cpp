#include "core/hip_check.h"
#include "core/trace.h"
#include "ops/q8_kernels.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace rocminfer::ops::ggml {
namespace {

constexpr const char* kHsacoName = "rocminfer_q8_gfx1031.hsaco";

enum PrepackKernel : std::size_t { kPrepack4x4, kPrepack8x4, kPrepack8x2, kPrepack16x1, kPrepack16x2 };
enum DecodeKernel : std::size_t { kDecode1, kDecode2, kDecode4, kDecode8 };

std::filesystem::path executable_directory() {
#if defined(_WIN32)
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, path.data(),
                                            static_cast<DWORD>(path.size()));
    if (length > 0 && length < path.size()) {
        path.resize(length);
        return std::filesystem::path(path).parent_path();
    }
#else
    std::array<char, 4096> path{};
    const ssize_t length = readlink("/proc/self/exe", path.data(), path.size() - 1);
    if (length > 0) return std::filesystem::path(std::string(path.data(), length)).parent_path();
#endif
    return std::filesystem::current_path();
}

struct Q8Module {
    std::mutex mutex;
    bool attempted = false;
    bool ready = false;
    hipModule_t module = nullptr;
    std::array<hipFunction_t, 5> prepack{};
    std::array<hipFunction_t, 4> decode{};
    hipFunction_t gate_up_silu = nullptr;
    hipFunction_t gate_up_silu_128 = nullptr;
    hipFunction_t gate_up_silu_t128 = nullptr;

    bool ensure_loaded() {
        std::lock_guard<std::mutex> lock(mutex);
        if (attempted) return ready;
        attempted = true;
        const char* enabled = std::getenv("ROCMINFER_RDNA2_Q8_HSACO");
        if (enabled != nullptr && std::string(enabled) == "0") return false;

        std::filesystem::path path;
        const char* override_path = std::getenv("ROCMINFER_Q8_HSACO_PATH");
        if (override_path != nullptr && *override_path != '\0')
            path = override_path;
        else
            path = executable_directory() / kHsacoName;

        const hipError_t load_status = hipModuleLoad(&module, path.string().c_str());
        if (load_status != hipSuccess) {
            if (std::getenv("ROCMINFER_RDNA2_Q8_HSACO_DEBUG") != nullptr)
                std::fprintf(stderr, "[q8-hsaco] load failed (%s): %s\n", path.string().c_str(),
                             hipGetErrorString(load_status));
            module = nullptr;
            return false;
        }

        constexpr std::array<const char*, 5> prepack_names = {
            "rocminfer_q8_prepack_4x4", "rocminfer_q8_prepack_8x4",
            "rocminfer_q8_prepack_8x2", "rocminfer_q8_prepack_16x1",
            "rocminfer_q8_prepack_16x2"};
        constexpr std::array<const char*, 4> decode_names = {
            "rocminfer_q8_decode_1", "rocminfer_q8_decode_2",
            "rocminfer_q8_decode_4", "rocminfer_q8_decode_8"};
        for (std::size_t i = 0; i < prepack.size(); ++i) {
            const hipError_t status = hipModuleGetFunction(&prepack[i], module, prepack_names[i]);
            if (status != hipSuccess) return fail_function(prepack_names[i], status);
        }
        for (std::size_t i = 0; i < decode.size(); ++i) {
            const hipError_t status = hipModuleGetFunction(&decode[i], module, decode_names[i]);
            if (status != hipSuccess) return fail_function(decode_names[i], status);
        }
        const hipError_t gate_up_status = hipModuleGetFunction(
            &gate_up_silu, module, "rocminfer_q8_gate_up_silu_64x64");
        if (gate_up_status != hipSuccess)
            return fail_function("rocminfer_q8_gate_up_silu_64x64", gate_up_status);
        const hipError_t gate_up_128_status = hipModuleGetFunction(
            &gate_up_silu_128, module, "rocminfer_q8_gate_up_silu_128x64");
        if (gate_up_128_status != hipSuccess)
            return fail_function("rocminfer_q8_gate_up_silu_128x64", gate_up_128_status);
        const hipError_t gate_up_t128_status = hipModuleGetFunction(
            &gate_up_silu_t128, module, "rocminfer_q8_gate_up_silu_64x128");
        if (gate_up_t128_status != hipSuccess)
            return fail_function("rocminfer_q8_gate_up_silu_64x128", gate_up_t128_status);
        ready = true;
        return true;
    }

    bool fail_function(const char* name, hipError_t status) {
        if (std::getenv("ROCMINFER_RDNA2_Q8_HSACO_DEBUG") != nullptr)
            std::fprintf(stderr, "[q8-hsaco] function %s unavailable: %s\n", name,
                         hipGetErrorString(status));
        if (module != nullptr) (void)hipModuleUnload(module);
        module = nullptr;
        return false;
    }
};

Q8Module& q8_module() {
    static Q8Module state;
    return state;
}

} // namespace

bool matmul_q8_hsaco_prepacked_dense_f32(const void* qs_dev, const void* d_dev, int rows, int k,
                                         const std::int8_t* xq, const float* sx, int tokens,
                                         int out_stride, float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 8 || (k & 31) != 0) return false;
    auto& state = q8_module();
    if (!state.ensure_loaded()) return false;

    const char* spec = std::getenv("ROCMINFER_RDNA2_Q8_PREPACK_SPEC");
    PrepackKernel schedule;
    int nt;
    int nrow;
    if (spec != nullptr && std::string(spec) == "4x4") {
        schedule = kPrepack4x4; nt = 4; nrow = 4;
    } else if (spec != nullptr && std::string(spec) == "8x2") {
        schedule = kPrepack8x2; nt = 8; nrow = 2;
    } else if (spec != nullptr && std::string(spec) == "8x4") {
        schedule = kPrepack8x4; nt = 8; nrow = 4;
    } else if (spec != nullptr && std::string(spec) == "16x1") {
        schedule = kPrepack16x1; nt = 16; nrow = 1;
    } else if (spec != nullptr && std::string(spec) == "16x2") {
        schedule = kPrepack16x2; nt = 16; nrow = 2;
    } else {
        return false; // v2 schedules stay on their existing native HIP implementation.
    }

    const int tx = (tokens + nt - 1) / nt;
    const int ry = (rows + 8 * nrow - 1) / (8 * nrow);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    const auto trace = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_hsaco_prepacked_kernel", static_cast<unsigned>(tx), static_cast<unsigned>(ry),
        1, 256, 1, 1, 0, wbytes * std::uint64_t(tx), out_bytes);
    const auto* qs_arg = static_cast<const std::uint8_t*>(qs_dev);
    const auto* d_arg = static_cast<const float*>(d_dev);
    int rows_arg = rows, k_arg = k, tokens_arg = tokens, stride_arg = out_stride;
    auto* xq_arg = const_cast<std::int8_t*>(xq);
    auto* sx_arg = const_cast<float*>(sx);
    void* out_arg = out;
    void* slot_arg = trace.slot;
    void* end_arg = trace.block_end;
    void* args[] = {&qs_arg, &d_arg, &rows_arg, &k_arg, &xq_arg, &sx_arg, &tokens_arg,
                    &stride_arg, &out_arg, &slot_arg, &end_arg};
    const hipError_t status = hipModuleLaunchKernel(state.prepack[schedule],
        static_cast<unsigned>(tx), static_cast<unsigned>(ry), 1, 256, 1, 1, 0, stream, args, nullptr);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(status);
    return true;
}

bool matmul_q8_hsaco_decode_f32(const void* w_dev, const std::int8_t* xq, const float* sx,
                                int rows, int k, int tokens, int out_stride, float* out,
                                hipStream_t stream) {
    if (rows < 1024 || k <= 0 || tokens <= 0 || tokens > 8 || (k & 31) != 0) return false;
    auto& state = q8_module();
    if (!state.ensure_loaded()) return false;
    const auto* w_arg = static_cast<const std::uint8_t*>(w_dev);
    auto* xq_arg = const_cast<std::int8_t*>(xq);
    auto* sx_arg = const_cast<float*>(sx);
    auto* out_arg = out;
    const int out_bytes_per_token = rows * 4;
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    const std::uint64_t blocks = std::uint64_t(k >> 5);
    int token0 = 0;
    while (token0 < tokens) {
        const int remaining = tokens - token0;
        const int nt = remaining <= 1 ? 1 : remaining <= 2 ? 2 : remaining <= 4 ? 4 : 8;
        const DecodeKernel schedule = nt == 1 ? kDecode1 : nt == 2 ? kDecode2 :
                                      nt == 4 ? kDecode4 : kDecode8;
        const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
        const std::uint64_t xbytes = std::uint64_t(nt) *
            (std::uint64_t(k) + blocks * sizeof(float));
        const std::uint64_t out_bytes = std::uint64_t(nt) * std::uint64_t(out_bytes_per_token);
        const auto trace = ::rocminfer::detail::trace_begin_kernel(
            "matmul_q8_hsaco_decode_kernel", grid, 1, 1, 256, 1, 1, 0,
            wbytes + xbytes, out_bytes);
        int rows_arg = rows, k_arg = k, tokens_arg = tokens, token0_arg = token0;
        int stride_arg = out_stride;
        void* slot_arg = trace.slot;
        void* end_arg = trace.block_end;
        void* args[] = {&w_arg, &rows_arg, &k_arg, &xq_arg, &sx_arg, &tokens_arg,
                        &token0_arg, &stride_arg, &out_arg, &slot_arg, &end_arg};
        const hipError_t status = hipModuleLaunchKernel(state.decode[schedule], grid, 1, 1,
                                                         256, 1, 1, 0, stream, args, nullptr);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(status);
        token0 += nt;
    }
    return true;
}

bool q8_hsaco_gate_up_silu_64x64_f32(const void* gate_w, const void* up_w, int rows, int k,
                                     const std::int8_t* xq, const float* sx, int tokens,
                                     int out_stride, float* out, hipStream_t stream) {
    const char* enabled = std::getenv("ROCMINFER_RDNA2_Q8_FUSED_GATE_UP");
    if ((enabled != nullptr && std::string(enabled) == "0") || rows <= 0 || k <= 0 ||
        tokens < 64 || (k & 31) != 0)
        return false;
    auto& state = q8_module();
    if (!state.ensure_loaded()) return false;

    const char* row_spec = std::getenv("ROCMINFER_RDNA2_Q8_FUSED_GATE_UP_ROWS");
    const bool rows128 = row_spec != nullptr && std::string(row_spec) == "128";
    const char* token_spec = std::getenv("ROCMINFER_RDNA2_Q8_FUSED_GATE_UP_TOKENS");
    const bool tokens128 = token_spec != nullptr && std::string(token_spec) == "128";
    if (rows128 && tokens128)
        return false;
    const unsigned token_tile = tokens128 ? 128u : 64u;
    const unsigned row_tile = rows128 ? 128u : 64u;
    const unsigned gx = static_cast<unsigned>((tokens + token_tile - 1) / token_tile);
    const unsigned gy = static_cast<unsigned>((rows + row_tile - 1) / row_tile);
    const std::uint64_t weight_bytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    const std::uint64_t activation_bytes = std::uint64_t(tokens) * std::uint64_t(k) +
        std::uint64_t(tokens) * std::uint64_t(k >> 5) * sizeof(float);
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * sizeof(float);
    const auto trace = ::rocminfer::detail::trace_begin_kernel(
        rows128 ? "q8_hsaco_gate_up_silu_128x64" :
        tokens128 ? "q8_hsaco_gate_up_silu_64x128" :
        "q8_hsaco_gate_up_silu_64x64",
        gx, gy, 1, 256, 1, 1, 0,
        2 * weight_bytes * gx + activation_bytes * gy, out_bytes);
    const auto* gate_arg = static_cast<const std::uint8_t*>(gate_w);
    const auto* up_arg = static_cast<const std::uint8_t*>(up_w);
    auto* xq_arg = const_cast<std::int8_t*>(xq);
    auto* sx_arg = const_cast<float*>(sx);
    int rows_arg = rows, k_arg = k, tokens_arg = tokens, stride_arg = out_stride;
    void* out_arg = out;
    void* slot_arg = trace.slot;
    void* end_arg = trace.block_end;
    void* args[] = {&gate_arg, &up_arg, &rows_arg, &k_arg, &xq_arg, &sx_arg,
                    &tokens_arg, &stride_arg, &out_arg, &slot_arg, &end_arg};
    const hipError_t status = hipModuleLaunchKernel(
        rows128 ? state.gate_up_silu_128 :
            tokens128 ? state.gate_up_silu_t128 : state.gate_up_silu,
        gx, gy, 1, 256, 1, 1, 0, stream, args, nullptr);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(status);
    return true;
}

} // namespace rocminfer::ops::ggml
