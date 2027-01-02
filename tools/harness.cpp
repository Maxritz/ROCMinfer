// ROCmInfer unified verification / benchmark harness.
//
// Implements the normative CLI from the Moksha Master Harness Spec (Rev 0.3,
// docs/HARNESS_GAP_MAP.md):
//
//   rocminfer_harness list   [--stage A-E] [--component name] [--impl name]
//   rocminfer_harness show   --case <case_id>
//   rocminfer_harness run    --case <case_id> --impl <name> [--threads N]
//                              [--affinity list] [--cache cold|warm] [--runs N]
//                              [--warmup N] [--out dir] [--mode quick|full|nightly|ci]
//   rocminfer_harness compare --case <case_id> --baseline <impl> --candidate <impl>
//                              [--threads N] [--runs N] [--warmup N] [--out dir]
//                              [--threshold-pct N] [--mode ...]
//   rocminfer_harness pipeline --model <path|id> --swap <stage.component=impl>[,...]
//                              --baseline <impl|default> [--threads N] [--out dir]
//   rocminfer_harness report --in <run_dir|report.json> [--md <file>]
//   rocminfer_harness coverage [--in <artifacts_dir>] [--out file]
//   rocminfer_harness divergence --model <path> --baseline <impl> [--candidate <impl>]
//                              [--prompt-tokens N] [--gen-tokens N] [--atol N]
//                              [--rtol N] [--decode-only] [--out dir]
//   rocminfer_harness capture  --case <case_id> --impl <name> [--reference-impl <name>]
//                              [--runs N] [--warmup N] [--out capsule_dir]
//   rocminfer_harness capture  --model <path> [--impl <name>] [--reference-impl <name>]
//                              [--prompt-tokens N] [--gen-tokens N] [--out capsule_dir]
//   rocminfer_harness replay   --capsule <dir> [--impl <name>]
//                              [--reference stored|oracle] [--exact] [--model <path>]
//                              [--out dir]
//   rocminfer_harness mutate   [--case <case_id>] [--impl <name>] [--out dir]
//   rocminfer_harness fault    <list|run> [--case <case_id>] [--impl <name>] [--out dir]
//   rocminfer_harness adapter  list [--adapters-dir dir]
//   rocminfer_harness adapter  validate <name> [--adapters-dir dir]
//   rocminfer_harness adapter  conformance <name> [--adapters-dir dir] [--out dir]
//                              [--case <id>]...
//   rocminfer_harness adapter  run --name <name> --case <case_id>
//                              [--adapters-dir dir] [--out dir] [--repeat N]
//                              [--allow-unconformed] [--release-gate]
//   rocminfer_harness baseline save  --in <run_dir> --name <baseline_name>
//   rocminfer_harness baseline check --in <run_dir> --against <baseline_name>
//                                       [--threshold-pct N]
//
// Verdicts and exit codes follow the spec: PASS/IMPROVEMENT_CONFIRMED/INCONCLUSIVE_NOISE=0,
// FAIL=1, PERF_REGRESSION=2, BUILD_FAIL=3, LOAD_FAIL=4, UNSUPPORTED=5, TIMEOUT=6,
// NONDETERMINISTIC=7, OOM=8, UNVERIFIED_REFERENCE=9, ENVIRONMENT_MISMATCH=10,
// UNVERIFIED_COVERAGE=11, STALE_BASELINE=12.
//
// The harness owns the verdict: implementations never grade themselves. The O0
// reference decodes stored GGUF blocks on the host (ops::host::dequant_block_host)
// and accumulates the dot products in double precision.

#include "core/device.h"
#include "core/hip_check.h"
#include "engine/engine.h"
#include "ops/ggml_host.h"
#include "ops/ggml_kernels.h"
#include "ops/types.h"

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;
namespace og = rocminfer::ops::ggml;
namespace oh = rocminfer::ops::host;

namespace {

constexpr const char* kSchemaVersion = "0.2";
constexpr const char* kImplVersion = "rocminfer-harness-0.2";
constexpr double kDefaultThresholdPct = 5.0;

// ---------------------------------------------------------------------------
// Verdicts and exit codes (HARNESS_SPEC "Exit codes")
// ---------------------------------------------------------------------------
enum class Verdict {
    PASS,
    FAIL,
    IMPROVEMENT_CONFIRMED,
    PERF_REGRESSION,
    INCONCLUSIVE_NOISE,
    UNSUPPORTED,
    TIMEOUT,
    OOM,
    NONDETERMINISTIC,
    UNVERIFIED_REFERENCE,
    ENVIRONMENT_MISMATCH,
    UNVERIFIED_COVERAGE,
    STALE_BASELINE,
    BUILD_FAIL,
    LOAD_FAIL,
};

const char* verdict_name(Verdict v) {
    switch (v) {
    case Verdict::PASS: return "PASS";
    case Verdict::FAIL: return "FAIL";
    case Verdict::IMPROVEMENT_CONFIRMED: return "IMPROVEMENT_CONFIRMED";
    case Verdict::PERF_REGRESSION: return "PERF_REGRESSION";
    case Verdict::INCONCLUSIVE_NOISE: return "INCONCLUSIVE_NOISE";
    case Verdict::UNSUPPORTED: return "UNSUPPORTED";
    case Verdict::TIMEOUT: return "TIMEOUT";
    case Verdict::OOM: return "OOM";
    case Verdict::NONDETERMINISTIC: return "NONDETERMINISTIC";
    case Verdict::UNVERIFIED_REFERENCE: return "UNVERIFIED_REFERENCE";
    case Verdict::ENVIRONMENT_MISMATCH: return "ENVIRONMENT_MISMATCH";
    case Verdict::UNVERIFIED_COVERAGE: return "UNVERIFIED_COVERAGE";
    case Verdict::STALE_BASELINE: return "STALE_BASELINE";
    case Verdict::BUILD_FAIL: return "BUILD_FAIL";
    case Verdict::LOAD_FAIL: return "LOAD_FAIL";
    }
    return "FAIL";
}

int verdict_exit(Verdict v) {
    switch (v) {
    case Verdict::PASS:
    case Verdict::IMPROVEMENT_CONFIRMED:
    case Verdict::INCONCLUSIVE_NOISE: return 0;
    case Verdict::FAIL: return 1;
    case Verdict::PERF_REGRESSION: return 2;
    case Verdict::BUILD_FAIL: return 3;
    case Verdict::LOAD_FAIL: return 4;
    case Verdict::UNSUPPORTED: return 5;
    case Verdict::TIMEOUT: return 6;
    case Verdict::OOM: return 8;
    case Verdict::NONDETERMINISTIC: return 7;
    case Verdict::UNVERIFIED_REFERENCE: return 9;
    case Verdict::ENVIRONMENT_MISMATCH: return 10;
    case Verdict::UNVERIFIED_COVERAGE: return 11;
    case Verdict::STALE_BASELINE: return 12;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// SHA-256 (canonical output checksums + machine_id)
// ---------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
        bitlen_ = 0;
        datalen_ = 0;
    }
    void update(const void* data, std::size_t len) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < len; ++i) {
            data_[datalen_++] = p[i];
            if (datalen_ == 64) transform();
        }
        bitlen_ += std::uint64_t(len) * 8u;
    }
    std::string hex() {
        const std::uint64_t total_bits = bitlen_;
        std::size_t dl = datalen_;
        data_[dl++] = 0x80u;
        if (dl > 56) {
            while (dl < 64) data_[dl++] = 0u;
            transform_manual();
            dl = 0;
        }
        while (dl < 56) data_[dl++] = 0u;
        for (int i = 7; i >= 0; --i) data_[dl++] = std::uint8_t(total_bits >> (8 * i));
        transform_manual();
        static const char* kHex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int sh = 28; sh >= 0; sh -= 4) out.push_back(kHex[(state_[i] >> sh) & 0xfu]);
        }
        return out;
    }

private:
    std::uint32_t state_[8]{};
    std::uint8_t data_[64]{};
    std::uint64_t bitlen_ = 0;
    std::size_t datalen_ = 0;

    static std::uint32_t rotr(std::uint32_t x, std::uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform_manual() {
        static const std::uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
            0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
            0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
            0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
            0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
            0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
            0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
            0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
            0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        std::uint32_t m[64];
        for (int i = 0, j = 0; i < 16; ++i, j += 4) {
            m[i] = (std::uint32_t(data_[j]) << 24) | (std::uint32_t(data_[j + 1]) << 16) |
                   (std::uint32_t(data_[j + 2]) << 8) | std::uint32_t(data_[j + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            const std::uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = h + S1 + ch + k[i] + m[i];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
        datalen_ = 0;
    }
    void transform() {
        transform_manual();
    }
};

std::string sha256_hex(const void* data, std::size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.hex();
}

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------
std::string timestamp_utc() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::string timestamp_compact() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &tm);
    return buf;
}

std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void write_file(const fs::path& p, const std::string& contents) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + p.string());
    f << contents;
}

json load_json(const fs::path& p) { return json::parse(read_file(p)); }

fs::path resolve_report_path(const fs::path& in) {
    if (fs::is_directory(in)) return in / "report.json";
    return in;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double percentile_sorted(const std::vector<double>& sorted, double pct) {
    if (sorted.empty()) return 0.0;
    const double idx = (pct / 100.0) * double(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - double(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

double mad_of(const std::vector<double>& v, double med) {
    std::vector<double> dev;
    dev.reserve(v.size());
    for (double x : v) dev.push_back(std::fabs(x - med));
    return median_of(dev);
}

struct BootstrapCI {
    double low = 0;
    double high = 0;
};

BootstrapCI bootstrap_ci_median(const std::vector<double>& samples, int iters = 2000) {
    BootstrapCI ci;
    if (samples.empty()) return ci;
    if (samples.size() == 1) { ci.low = ci.high = samples[0]; return ci; }
    std::mt19937_64 rng(0x9E3779B97F4A7C15ull);
    std::uniform_int_distribution<std::size_t> dist(0, samples.size() - 1);
    std::vector<double> meds;
    meds.reserve(static_cast<std::size_t>(iters));
    std::vector<double> buf(samples.size());
    for (int it = 0; it < iters; ++it) {
        for (std::size_t i = 0; i < samples.size(); ++i) buf[i] = samples[dist(rng)];
        meds.push_back(median_of(buf));
    }
    std::sort(meds.begin(), meds.end());
    ci.low = percentile_sorted(meds, 2.5);
    ci.high = percentile_sorted(meds, 97.5);
    return ci;
}

// ---------------------------------------------------------------------------
// Hardware calibration (measured, persisted to calibration.json)
// ---------------------------------------------------------------------------
template <int CHAINS>
__global__ void rh_calib_sdot4_kernel(std::uint32_t a, std::uint32_t b, int iters, int* out) {
    int acc[CHAINS];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) acc[i] = int(threadIdx.x) + i;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < CHAINS; ++i)
            acc[i] = __builtin_amdgcn_sdot4(a + std::uint32_t(it) + std::uint32_t(i),
                                              b + std::uint32_t(i), acc[i], false);
    }
    int s = 0;
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) s += acc[i];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

template <int CHAINS>
__global__ void rh_calib_sdot8_kernel(std::uint32_t a, std::uint32_t b, int iters, int* out) {
    int acc[CHAINS];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) acc[i] = int(threadIdx.x) + i;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < CHAINS; ++i)
            acc[i] = __builtin_amdgcn_sdot8(a + std::uint32_t(it) + std::uint32_t(i),
                                              b + std::uint32_t(i), acc[i], false);
    }
    int s = 0;
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) s += acc[i];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

template <int CHAINS>
__global__ void rh_calib_fma_kernel(float a, float b, int iters, float* out) {
    float acc[CHAINS];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) acc[i] = float(threadIdx.x + i);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < CHAINS; ++i)
            acc[i] = fmaf(a + float(it), b, acc[i]);
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) s += acc[i];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

__global__ void rh_calib_copy_kernel(const float4* src, float4* dst, int n4) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n4) dst[i] = src[i];
}

struct Calibration {
    double sdot4_tops = 0;
    double sdot8_tops = 0;
    double fma_tflops = 0;
    double d2d_copy_gbs = 0;
    double peak_bw_gbs = 0;
    double peak_int8_tops = 0;
    double peak_fp16_tflops = 0;
    double peak_fp32_tflops = 0;
    int blocks = 0;
    int threads = 0;
    int iters = 0;
    int chains = 0;
};

double time_hip_launches(const std::function<void()>& fn, int warmup, int reps, hipStream_t stream) {
    for (int i = 0; i < warmup; ++i) fn();
    ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t s, e;
    ROCMINFER_HIP_CHECK(hipEventCreate(&s));
    ROCMINFER_HIP_CHECK(hipEventCreate(&e));
    ROCMINFER_HIP_CHECK(hipEventRecord(s, stream));
    for (int i = 0; i < reps; ++i) fn();
    ROCMINFER_HIP_CHECK(hipEventRecord(e, stream));
    ROCMINFER_HIP_CHECK(hipEventSynchronize(e));
    float ms = 0.0f;
    ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, s, e));
    ROCMINFER_HIP_CHECK(hipEventDestroy(s));
    ROCMINFER_HIP_CHECK(hipEventDestroy(e));
    return double(ms) / double(reps);
}

Calibration measure_calibration(const rocminfer::DeviceFacts& f, hipStream_t stream) {
    Calibration c;
    const int blocks = std::max(1, f.compute_units * 16);
    const int threads = 256;
    const int iters = 4096;
    constexpr int kChains = 32;
    c.blocks = blocks;
    c.threads = threads;
    c.iters = iters;
    c.chains = kChains;

    int* d_int = nullptr;
    float* d_f32 = nullptr;
    if (hipMalloc(&d_int, sizeof(int) * std::size_t(blocks) * std::size_t(threads)) !=
        hipSuccess)
        return c;
    if (hipMalloc(&d_f32, sizeof(float) * std::size_t(blocks) * std::size_t(threads)) !=
        hipSuccess) {
        (void)hipFree(d_int);
        return c;
    }

    const double lane_ops =
        double(blocks) * double(threads) * double(iters) * double(kChains);

    const double ms4 = time_hip_launches([&] {
        rh_calib_sdot4_kernel<kChains><<<blocks, threads, 0, stream>>>(
            0x01020304u, 0x01010101u, iters, d_int);
    }, 1, 5, stream);
    if (ms4 > 0) c.sdot4_tops = lane_ops * 8.0 / (ms4 * 1e9);

    const double ms8 = time_hip_launches([&] {
        rh_calib_sdot8_kernel<kChains><<<blocks, threads, 0, stream>>>(
            0x01020304u, 0x11111111u, iters, d_int);
    }, 1, 5, stream);
    if (ms8 > 0) c.sdot8_tops = lane_ops * 16.0 / (ms8 * 1e9);

    const double msf = time_hip_launches([&] {
        rh_calib_fma_kernel<kChains><<<blocks, threads, 0, stream>>>(
            1.0001f, 1.0002f, iters, d_f32);
    }, 1, 5, stream);
    if (msf > 0) c.fma_tflops = lane_ops * 2.0 / (msf * 1e9);

    // Device-to-device streaming copy (read+write traffic).
    const std::size_t copy_bytes = 256ull << 20;
    const int n4 = int(copy_bytes / 16ull);
    float4 *src = nullptr, *dst = nullptr;
    if (hipMalloc(&src, copy_bytes) == hipSuccess && hipMalloc(&dst, copy_bytes) == hipSuccess) {
        const int grid = (n4 + 255) / 256;
        const double msc = time_hip_launches([&] {
            rh_calib_copy_kernel<<<grid, 256, 0, stream>>>(src, dst, n4);
        }, 2, 10, stream);
        if (msc > 0) c.d2d_copy_gbs = 2.0 * double(copy_bytes) / (msc * 1e6);
    }
    if (src) (void)hipFree(src);
    if (dst) (void)hipFree(dst);
    (void)hipFree(d_int);
    (void)hipFree(d_f32);

    // Derived architectural peaks from reported device capabilities.
    const double cus = double(f.compute_units) * 2.0;  // HIP reports WGPs on gfx1031
    const double ghz = double(f.clock_khz) / 1e6;
    c.peak_int8_tops = cus * 64.0 * 8.0 * ghz / 1e3;
    c.peak_fp16_tflops = cus * 64.0 * 4.0 * ghz / 1e3;
    c.peak_fp32_tflops = cus * 64.0 * 2.0 * ghz / 1e3;
    if (f.mem_clock_khz > 0 && f.bus_width_bits > 0) {
        const double hz = double(f.mem_clock_khz) * 1000.0 * 16.0;
        c.peak_bw_gbs = hz * (double(f.bus_width_bits) / 8.0) / 1e9;
    }
    return c;
}

json calibration_to_json(const Calibration& c, const std::string& machine_id) {
    json j;
    j["schema_version"] = kSchemaVersion;
    j["machine_id"] = machine_id;
    j["timestamp"] = timestamp_utc();
    j["measured"] = {
        {"sdot4_tops", c.sdot4_tops},
        {"sdot8_tops", c.sdot8_tops},
        {"fma_tflops", c.fma_tflops},
        {"d2d_copy_gbs", c.d2d_copy_gbs},
    };
    j["derived"] = {
        {"peak_bw_gbs", c.peak_bw_gbs},
        {"peak_int8_tops", c.peak_int8_tops},
        {"peak_fp16_tflops", c.peak_fp16_tflops},
        {"peak_fp32_tflops", c.peak_fp32_tflops},
    };
    j["inputs"] = {
        {"blocks", c.blocks},
        {"threads", c.threads},
        {"iters", c.iters},
        {"chains", c.chains},
    };
    return j;
}

// ---------------------------------------------------------------------------
// Machine identity + environment capture
// ---------------------------------------------------------------------------
std::string cpu_identifier() {
    const char* cpu = std::getenv("PROCESSOR_IDENTIFIER");
    return cpu ? std::string(cpu) : std::string("unknown");
}

std::string machine_id(const rocminfer::DeviceFacts& f) {
    std::string key;
    key += "cpu=" + cpu_identifier();
    key += "|cores=" + std::to_string(std::thread::hardware_concurrency());
    key += "|gpu=" + f.name;
    key += "|gfx=" + f.gfx;
    key += "|vram=" + std::to_string(f.vram_total);
    key += "|hip_rt=" + std::to_string(f.hip_runtime_version);
    key += "|hip_drv=" + std::to_string(f.hip_driver_version);
    return "m-" + sha256_hex(key.data(), key.size()).substr(0, 16);
}

json env_to_json(const rocminfer::DeviceFacts& f, const std::string& mid,
                  const std::string& calibration_file) {
    json j;
    j["schema_version"] = kSchemaVersion;
    j["machine_id"] = mid;
    j["timestamp"] = timestamp_utc();
    j["os"] = "windows";
    j["cpu_identifier"] = cpu_identifier();
    j["logical_cores"] = int(std::thread::hardware_concurrency());
    j["gpu"] = {
        {"name", f.name},
        {"gfx", f.gfx},
        {"vram_total_bytes", f.vram_total},
        {"vram_free_bytes", f.vram_free},
        {"clock_khz", f.clock_khz},
        {"mem_clock_khz", f.mem_clock_khz},
        {"bus_width_bits", f.bus_width_bits},
        {"l2_bytes", f.l2_bytes},
        {"shared_block_bytes", f.shared_block_bytes},
        {"warp_size", f.warp_size},
        {"wgp_reported", f.compute_units},
    };
    j["hip_runtime_version"] = f.hip_runtime_version;
    j["hip_driver_version"] = f.hip_driver_version;
    j["compiler"] = __VERSION__;
    j["fp_flags"] = "-O3 -fno-fast-math -ffp-contract=on";
    j["calibration_file"] = calibration_file;
    j["build_commit"] = "working-tree";
    return j;
}

Calibration load_or_measure_calibration(const rocminfer::DeviceFacts& f,
                                         const std::string& mid, hipStream_t stream,
                                         const fs::path& state_dir) {
    fs::create_directories(state_dir);
    const fs::path cal_path = state_dir / "calibration.json";
    if (fs::exists(cal_path)) {
        try {
            const json j = load_json(cal_path);
            if (j.value("machine_id", "") == mid && j.contains("measured")) {
                Calibration c;
                c.sdot4_tops = j["measured"].value("sdot4_tops", 0.0);
                c.sdot8_tops = j["measured"].value("sdot8_tops", 0.0);
                c.fma_tflops = j["measured"].value("fma_tflops", 0.0);
                c.d2d_copy_gbs = j["measured"].value("d2d_copy_gbs", 0.0);
                c.peak_bw_gbs = j["derived"].value("peak_bw_gbs", 0.0);
                c.peak_int8_tops = j["derived"].value("peak_int8_tops", 0.0);
                c.peak_fp16_tflops = j["derived"].value("peak_fp16_tflops", 0.0);
                c.peak_fp32_tflops = j["derived"].value("peak_fp32_tflops", 0.0);
                return c;
            }
        } catch (...) {
            // rewrite below
        }
    }
    const Calibration c = measure_calibration(f, stream);
    write_file(cal_path, calibration_to_json(c, mid).dump(2) + "\n");
    return c;
}

// ---------------------------------------------------------------------------
// Case registry
// ---------------------------------------------------------------------------
struct CaseDef {
    std::string id;
    char stage = 'C';
    std::string component;
    std::string quant;
    std::uint32_t type = 0;
    int rows = 0;    // m (output rows)
    int tokens = 0;  // n (attention/activation rows)
    int k = 0;
    int threads = 1;
    int seed = 12345;
    std::string cache_mode = "warm";
    std::string layout = "contiguous";
    std::string reference = "cpu_host_dequant_f64";
    double atol = 1e-5;
    double rtol = 1e-5;
    std::vector<std::string> impls;
};

struct QuantSpec {
    std::uint32_t type;
    const char* token;
    double atol;
    double rtol;
};

// Per-quant tolerance table. Values mirror the established matmul oracle bound
// (tests/ops/test_matmul_oracles.cpp: tol = 1e-5 + 1e-5 * peak). The measured
// max_abs/peak ratio on this GPU is < 2e-7 for every stored type, so each entry
// keeps a ~50x margin; entries are explicit so a type can be tightened or
// documented individually without touching the harness.
const std::vector<QuantSpec>& quant_specs() {
    static const std::vector<QuantSpec> specs = {
        {0, "f32", 1e-5, 1e-5},   {1, "f16", 1e-5, 1e-5},
        {30, "bf16", 1e-5, 1e-5}, {2, "q4_0", 1e-5, 1e-5},
        {3, "q4_1", 1e-5, 1e-5},  {6, "q5_0", 1e-5, 1e-5},
        {7, "q5_1", 1e-5, 1e-5},  {8, "q8_0", 1e-5, 1e-5},
        {10, "q2_k", 1e-5, 1e-5}, {11, "q3_k", 1e-5, 1e-5},
        {12, "q4_k", 1e-5, 1e-5}, {13, "q5_k", 1e-5, 1e-5},
        {14, "q6_k", 1e-5, 1e-5}, {16, "iq2_xxs", 1e-5, 1e-5},
        {17, "iq2_xs", 1e-5, 1e-5}, {18, "iq3_xxs", 1e-5, 1e-5},
        {19, "iq1_s", 1e-5, 1e-5}, {20, "iq4_nl", 1e-5, 1e-5},
        {21, "iq3_s", 1e-5, 1e-5}, {22, "iq2_s", 1e-5, 1e-5},
        {23, "iq4_xs", 1e-5, 1e-5}, {29, "iq1_m", 1e-5, 1e-5},
        {34, "tq1_0", 1e-5, 1e-5}, {35, "tq2_0", 1e-5, 1e-5},
        {39, "mxfp4", 1e-5, 1e-5}, {40, "nvfp4", 1e-5, 1e-5},
        {42, "q2_0", 1e-5, 1e-5},  {142, "pq2_0", 1e-5, 1e-5},
        {143, "ptq1_0", 1e-5, 1e-5},
    };
    return specs;
}

const QuantSpec* find_quant_spec(std::uint32_t type) {
    for (const auto& q : quant_specs())
        if (q.type == type) return &q;
    return nullptr;
}

const QuantSpec* find_quant_spec_by_token(const std::string& token) {
    for (const auto& q : quant_specs())
        if (token == q.token) return &q;
    return nullptr;
}

std::vector<CaseDef> build_registry() {
    struct Shape {
        int rows;
        int tokens;
        int k;
    };
    static const Shape shapes[] = {
        {64, 32, 256},    // small prefill
        {256, 128, 256},  // larger prefill
        {1024, 1, 256},   // decode
    };
    std::vector<CaseDef> cases;
    for (const auto& q : quant_specs()) {
        for (const auto& sh : shapes) {
            CaseDef c;
            c.stage = 'C';
            c.component = "matmul";
            c.quant = q.token;
            c.type = q.type;
            c.rows = sh.rows;
            c.tokens = sh.tokens;
            c.k = sh.k;
            c.threads = 1;
            c.seed = 12345;
            c.cache_mode = "warm";
            c.atol = q.atol;
            c.rtol = q.rtol;
            c.id = std::string("C.matmul.") + q.token + ".m" + std::to_string(sh.rows) +
                   "n" + std::to_string(sh.tokens) + "k" + std::to_string(sh.k) +
                   ".warm.t1";
            c.impls.push_back("a16");
            if (og::ggml_i8_dense_type_supported(q.type, sh.tokens, sh.k))
                c.impls.push_back("a8");
            cases.push_back(std::move(c));
        }
    }
    return cases;
}

const CaseDef* find_case(const std::vector<CaseDef>& cases, const std::string& id) {
    for (const auto& c : cases)
        if (c.id == id) return &c;
    return nullptr;
}

json case_to_json(const CaseDef& c, int warmup, int runs) {
    json j;
    j["schema_version"] = kSchemaVersion;
    j["id"] = c.id;
    j["stage"] = std::string(1, c.stage);
    j["component"] = c.component;
    j["quant"] = c.quant;
    j["shape"] = {{"m", c.rows}, {"n", c.tokens}, {"k", c.k}};
    j["threads"] = c.threads;
    j["seed"] = c.seed;
    j["cache_mode"] = c.cache_mode;
    j["layout"] = c.layout;
    j["reference"] = c.reference;
    j["tolerance"] = {{"mode", "abs_rel"}, {"atol", c.atol}, {"rtol", c.rtol}};
    j["runs"] = {{"warmup", warmup}, {"measure", runs}};
    j["supported_impls"] = c.impls;
    return j;
}

// ---------------------------------------------------------------------------
// Deterministic case inputs (weights + activations)
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> make_weights(std::uint32_t type, int rows, int k) {
    const auto* info = rocminfer::ops::type_info(type);
    if (!info) throw std::runtime_error("unknown ggml type");
    const int be = int(info->block_elems);
    const int bb = int(info->block_bytes);
    const std::size_t bpr = std::size_t(k) / std::size_t(be);
    const std::size_t wbytes = std::size_t(rows) * bpr * std::size_t(bb);

    std::mt19937 rng(uint32_t(0x9E3779B9u) ^ (type * 2654435761u) ^
                      (uint32_t(rows) * 131u) ^ (uint32_t(k) * 7u));
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<std::uint8_t> w(wbytes);
    for (auto& b : w) b = static_cast<std::uint8_t>(rng() & 0xFFu);

    // Dense float formats need valid finite encodings.
    if (type == 0 || type == 1 || type == 30) {
        const std::size_t n = wbytes / std::size_t(bb);
        for (std::size_t i = 0; i < n; ++i) {
            const float f = fdist(rng) * 0.25f;
            std::uint8_t* p = w.data() + i * std::size_t(bb);
            if (type == 0) {
                std::memcpy(p, &f, 4);
            } else if (type == 30) {
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                const std::uint16_t h = static_cast<std::uint16_t>(u >> 16);
                std::memcpy(p, &h, 2);
            } else {
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                const std::uint32_t sign = (u >> 16) & 0x8000u;
                const int exp = int((u >> 23) & 0xffu) - 127;
                const std::uint32_t man = (u >> 13) & 0x3ffu;
                std::uint16_t h;
                if (exp < -14) h = static_cast<std::uint16_t>(sign);
                else if (exp > 15) h = static_cast<std::uint16_t>(sign | 0x7c00u);
                else h = static_cast<std::uint16_t>(sign | (std::uint32_t(exp + 15) << 10) | man);
                std::memcpy(p, &h, 2);
            }
        }
    }

    const std::uint16_t one = 0x3c00u;   // fp16 1.0
    const std::uint16_t small = 0x3400u; // fp16 0.25
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < bpr; ++b) {
            std::uint8_t* blk = w.data() + (std::size_t(r) * bpr + b) * std::size_t(bb);
            if (type == 2 || type == 6 || type == 8 || type == 20) {
                std::memcpy(blk, &one, 2);
            } else if (type == 3 || type == 7) {
                std::memcpy(blk, &one, 2);
                std::memcpy(blk + 2, &small, 2);
            } else if (type == 39) {
                blk[0] = static_cast<std::uint8_t>(120 + int((r + int(b)) % 5));
            } else if (type == 12 || type == 13) {
                std::memcpy(blk, &one, 2);
                std::memcpy(blk + 2, &small, 2);
            } else if (type == 14) {
                std::memcpy(blk + 208, &one, 2);
            } else if (type == 10) {
                std::memcpy(blk + 80, &one, 2);
                std::memcpy(blk + 82, &small, 2);
            } else if (type == 11) {
                std::memcpy(blk + 108, &one, 2);
            } else if (type == 16 || type == 17 || type == 18 || type == 21 ||
                       type == 22 || type == 23 || type == 19) {
                std::memcpy(blk, &one, 2);
            } else if (type == 29) {
                for (int i = 0; i < 4; ++i) std::memcpy(blk + 48 + 2 * i, &one, 2);
            } else if (type == 34) {
                std::memcpy(blk + 52, &one, 2);
            } else if (type == 35) {
                std::memcpy(blk + 64, &one, 2);
            } else if (type == 42 || type == 142) {
                std::memcpy(blk, &one, 2);
            } else if (type == 143) {
                std::memcpy(blk + 26, &one, 2);
            } else if (type == 40) {
                for (int i = 0; i < 4; ++i) blk[i] = 0x38u;
            }
        }
    }
    return w;
}

struct ActivationSet {
    std::vector<float> x;      // a16 input [tokens][k]
    std::vector<std::int8_t> xq;  // a8 quantized input [tokens][k]
    std::vector<float> sx;     // a8 per-32-block scale [tokens][k/32]
    std::vector<std::int32_t> sumq;  // a8 per-32-block sum [tokens][k/32]
};

ActivationSet make_activations(std::uint32_t type, int rows, int tokens, int k) {
    ActivationSet a;
    std::mt19937 rng(0x1234u + type * 17u + uint32_t(tokens) * 31u + uint32_t(k));
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    a.x.resize(std::size_t(tokens) * std::size_t(k));
    for (auto& v : a.x) v = fdist(rng);

    const int blocks32 = k / 32;
    a.xq.resize(std::size_t(tokens) * std::size_t(k));
    a.sx.resize(std::size_t(tokens) * std::size_t(blocks32));
    a.sumq.resize(std::size_t(tokens) * std::size_t(blocks32));
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (auto& v : a.xq) v = static_cast<std::int8_t>(qdist(rng));
    for (int t = 0; t < tokens; ++t) {
        for (int b = 0; b < blocks32; ++b) {
            a.sx[std::size_t(t) * blocks32 + b] = 0.002f + 0.0001f * float((t + b) % 11);
            std::int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += a.xq[std::size_t(t) * k + b * 32 + j];
            a.sumq[std::size_t(t) * blocks32 + b] = s;
        }
    }
    (void)rows;
    return a;
}

// O0 double-precision dequant-then-matmul reference on the host.
std::vector<double> reference_matmul(const CaseDef& c, const std::vector<std::uint8_t>& w,
                                      const ActivationSet& act, const std::string& impl) {
    const auto* info = rocminfer::ops::type_info(c.type);
    const int be = int(info->block_elems);
    const int bb = int(info->block_bytes);
    const int bpr = c.k / be;
    const bool a8 = (impl == "a8");
    std::vector<double> ref(std::size_t(c.tokens) * std::size_t(c.rows), 0.0);
    std::vector<float> blk(static_cast<std::size_t>(be));
    const int blocks32 = c.k / 32;

    for (int r = 0; r < c.rows; ++r) {
        const std::uint8_t* rp = w.data() + std::size_t(r) * std::size_t(bpr) * std::size_t(bb);
        for (int b = 0; b < bpr; ++b) {
            const int n = oh::dequant_block_host(c.type, rp + std::size_t(b) * std::size_t(bb),
                                                   blk.data());
            if (n <= 0)
                throw std::runtime_error("O0 reference: unsupported stored type " +
                                          std::to_string(c.type));
            for (int j = 0; j < n; ++j) {
                const int d = b * be + j;
                const double wv = double(blk[std::size_t(j)]);
                if (wv == 0.0) continue;
                for (int t = 0; t < c.tokens; ++t) {
                    double xv;
                    if (a8) {
                        xv = double(act.xq[std::size_t(t) * c.k + d]) *
                             double(act.sx[std::size_t(t) * blocks32 + d / 32]);
                    } else {
                        xv = double(act.x[std::size_t(t) * c.k + d]);
                    }
                    ref[std::size_t(t) * c.rows + r] += wv * xv;
                }
            }
        }
    }
    return ref;
}

// ---------------------------------------------------------------------------
// Run statistics
// ---------------------------------------------------------------------------
struct PerfStats {
    double median_ns = 0;
    double min_ns = 0;
    double p95_ns = 0;
    double mean_ns = 0;
    double stddev_ns = 0;
    double mad_ns = 0;
    double cv_pct = 0;
    BootstrapCI ci95;
    std::vector<double> samples_ns;
};

PerfStats compute_stats(std::vector<double> samples_ns) {
    PerfStats s;
    s.samples_ns = samples_ns;
    if (samples_ns.empty()) return s;
    std::vector<double> sorted = samples_ns;
    std::sort(sorted.begin(), sorted.end());
    s.min_ns = sorted.front();
    s.median_ns = median_of(sorted);
    s.mad_ns = mad_of(sorted, s.median_ns);
    s.p95_ns = percentile_sorted(sorted, 95.0);
    double sum = 0;
    for (double v : sorted) sum += v;
    s.mean_ns = sum / double(sorted.size());
    double var = 0;
    for (double v : sorted) var += (v - s.mean_ns) * (v - s.mean_ns);
    var /= double(sorted.size());
    s.stddev_ns = std::sqrt(var);
    s.cv_pct = s.mean_ns > 0 ? (s.stddev_ns / s.mean_ns) * 100.0 : 0.0;
    s.ci95 = bootstrap_ci_median(sorted);
    return s;
}

// ---------------------------------------------------------------------------
// Matmul execution (stage C)
// ---------------------------------------------------------------------------
struct MatmulBuffers {
    rocminfer::DeviceBuffer wd, xd, xqd, sxd, sumd, od;
    std::vector<std::uint8_t> w;
    ActivationSet act;
};

MatmulBuffers upload_buffers(const CaseDef& c, std::vector<std::uint8_t> w, ActivationSet act,
                               rocminfer::Stream& stream) {
    MatmulBuffers b;
    b.w = std::move(w);
    b.act = std::move(act);
    const std::size_t xb = std::size_t(c.tokens) * std::size_t(c.k);
    const std::size_t sx_count = b.act.sx.size();
    const std::size_t ob = std::size_t(c.tokens) * std::size_t(c.rows);
    b.wd = rocminfer::DeviceBuffer::allocate(b.w.size(), "harness_w");
    b.xd = rocminfer::DeviceBuffer::allocate(xb * sizeof(float), "harness_x");
    b.xqd = rocminfer::DeviceBuffer::allocate(xb, "harness_xq");
    b.sxd = rocminfer::DeviceBuffer::allocate(sx_count * sizeof(float), "harness_sx");
    b.sumd = rocminfer::DeviceBuffer::allocate(sx_count * sizeof(std::int32_t), "harness_sumq");
    b.od = rocminfer::DeviceBuffer::allocate(ob * sizeof(float), "harness_o");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(b.wd.data(), b.w.data(), b.w.size(),
                                        hipMemcpyHostToDevice, stream.handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(b.xd.data(), b.act.x.data(), xb * sizeof(float),
                                        hipMemcpyHostToDevice, stream.handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(b.xqd.data(), b.act.xq.data(), xb,
                                        hipMemcpyHostToDevice, stream.handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(b.sxd.data(), b.act.sx.data(),
                                        sx_count * sizeof(float), hipMemcpyHostToDevice,
                                        stream.handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(b.sumd.data(), b.act.sumq.data(),
                                        sx_count * sizeof(std::int32_t), hipMemcpyHostToDevice,
                                        stream.handle()));
    stream.synchronize();
    return b;
}

MatmulBuffers upload_case(const CaseDef& c, rocminfer::Stream& stream) {
    return upload_buffers(c, make_weights(c.type, c.rows, c.k),
                           make_activations(c.type, c.rows, c.tokens, c.k), stream);
}

bool impl_supported(const CaseDef& c, const std::string& impl) {
    for (const auto& s : c.impls)
        if (s == impl) return true;
    return false;
}

bool launch_matmul(const CaseDef& c, const std::string& impl, const MatmulBuffers& b,
                     rocminfer::Stream& stream) {
    if (impl == "a16") {
        og::matmul_f32(c.type, b.wd.data(), c.rows, c.k, b.xd.as<float>(), c.tokens, c.rows,
                        b.od.as<float>(), stream.handle(), nullptr, nullptr, 0, nullptr);
        return true;
    }
    if (impl == "a8") {
        return og::matmul_i8_dense_f32(
            c.type, b.wd.data(), c.rows, c.k, b.xqd.as<std::int8_t>(), nullptr,
            b.sxd.as<float>(), nullptr, b.sumd.as<std::int32_t>(), nullptr, c.tokens, c.rows,
            b.od.as<float>(), stream.handle());
    }
    return false;
}

struct VerifyOutcome {
    bool pass = false;
    double max_diff = 0;
    double peak = 0;
    double tolerance = 0;
    std::string checksum;
    std::vector<float> out;
};

std::string output_checksum(const std::vector<float>& out) {
    return "sha256:" + sha256_hex(out.data(), out.size() * sizeof(float));
}

VerifyOutcome verify_matmul(const CaseDef& c, const std::string& impl,
                              const MatmulBuffers& b, rocminfer::Stream& stream) {
    VerifyOutcome v;
    const std::size_t n = std::size_t(c.tokens) * std::size_t(c.rows);
    std::vector<float> first(n, 0.0f);
    std::vector<float> second(n, 0.0f);

    // Run twice: identical results prove determinism for the exact-mode check.
    if (!launch_matmul(c, impl, b, stream)) {
        v.pass = false;
        return v;
    }
    stream.synchronize();
    ROCMINFER_HIP_CHECK(hipMemcpy(first.data(), b.od.data(), n * sizeof(float),
                                   hipMemcpyDeviceToHost));
    if (!launch_matmul(c, impl, b, stream)) {
        v.pass = false;
        return v;
    }
    stream.synchronize();
    ROCMINFER_HIP_CHECK(hipMemcpy(second.data(), b.od.data(), n * sizeof(float),
                                   hipMemcpyDeviceToHost));

    const bool deterministic = std::memcmp(first.data(), second.data(), n * sizeof(float)) == 0;
    v.out = first;
    v.checksum = output_checksum(first);
    const std::vector<double> ref = reference_matmul(c, b.w, b.act, impl);

    int bad = 0;
    double max_diff = 0;
    double peak = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(first[i])) ++bad;
        peak = std::max(peak, std::fabs(ref[i]));
        max_diff = std::max(max_diff, std::fabs(double(first[i]) - ref[i]));
    }
    v.max_diff = max_diff;
    v.peak = peak;
    v.tolerance = c.atol + c.rtol * peak;
    v.pass = deterministic && bad == 0 && std::isfinite(max_diff) &&
              max_diff <= v.tolerance;
    return v;
}

std::vector<float> run_matmul_to_host(const CaseDef& c, const std::string& impl,
                                       const MatmulBuffers& b, rocminfer::Stream& stream) {
    if (!launch_matmul(c, impl, b, stream))
        throw std::runtime_error("matmul impl '" + impl + "' is not supported for " + c.id);
    stream.synchronize();
    const std::size_t n = std::size_t(c.tokens) * std::size_t(c.rows);
    std::vector<float> out(n);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(out.data(), b.od.data(), n * sizeof(float),
                                        hipMemcpyDeviceToHost, stream.handle()));
    stream.synchronize();
    return out;
}

std::string bytes_of(const void* data, std::size_t bytes) {
    return std::string(static_cast<const char*>(data), bytes);
}

std::vector<float> parse_f32(const std::string& s) {
    std::vector<float> v(s.size() / sizeof(float));
    if (!v.empty()) std::memcpy(v.data(), s.data(), v.size() * sizeof(float));
    return v;
}

std::vector<std::int32_t> parse_i32(const std::string& s) {
    std::vector<std::int32_t> v(s.size() / sizeof(std::int32_t));
    if (!v.empty()) std::memcpy(v.data(), s.data(), v.size() * sizeof(std::int32_t));
    return v;
}

std::vector<std::int8_t> parse_i8(const std::string& s) {
    return std::vector<std::int8_t>(s.begin(), s.end());
}

std::uint64_t monotonic_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::uint64_t current_thread_id() {
    return static_cast<std::uint64_t>(
        std::hash<std::thread::id>{}(std::this_thread::get_id()));
}

struct TimedRun {
    PerfStats stats;
    bool ok = true;
    double tops = 0;
    double gbps = 0;
    std::uint64_t bytes_in = 0;
    std::uint64_t bytes_out = 0;
    int reps = 1;
    // R13 timing envelope (host monotonic ns) and total device exclusive time.
    std::uint64_t enqueue_ts_ns = 0;
    std::uint64_t exec_start_ns = 0;
    std::uint64_t exec_end_ns = 0;
    std::uint64_t completion_ns = 0;
    double exclusive_ns = 0.0;
};

// Warm up `launch` and pick a repetition count so one timed sample lasts at
// least 50 ms (HARNESS_SPEC R8: tiny kernels use auto-batched repetitions).
int auto_batch_reps(const std::function<bool()>& launch, rocminfer::Stream& stream) {
    for (int i = 0; i < 2; ++i) (void)launch();
    stream.synchronize();
    hipEvent_t s = nullptr, e = nullptr;
    ROCMINFER_HIP_CHECK(hipEventCreate(&s));
    ROCMINFER_HIP_CHECK(hipEventCreate(&e));
    ROCMINFER_HIP_CHECK(hipEventRecord(s, stream.handle()));
    for (int i = 0; i < 4; ++i) (void)launch();
    ROCMINFER_HIP_CHECK(hipEventRecord(e, stream.handle()));
    ROCMINFER_HIP_CHECK(hipEventSynchronize(e));
    float ms = 0.0f;
    ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, s, e));
    ROCMINFER_HIP_CHECK(hipEventDestroy(s));
    ROCMINFER_HIP_CHECK(hipEventDestroy(e));
    const double one_ns = double(ms) * 1e6 / 4.0;
    if (one_ns <= 0) return 1;
    const double target_ns = 50.0e6;  // 50 ms per timed sample
    int reps = static_cast<int>(std::ceil(target_ns / one_ns));
    return std::max(1, std::min(reps, 200000));
}

TimedRun benchmark_matmul(const CaseDef& c, const std::string& impl, const MatmulBuffers& b,
                            rocminfer::Stream& stream, int warmup, int runs) {
    TimedRun tr;
    const auto* info = rocminfer::ops::type_info(c.type);
    const std::size_t wbytes = b.w.size();
    const std::size_t xb = std::size_t(c.tokens) * std::size_t(c.k);
    const std::size_t ob = std::size_t(c.tokens) * std::size_t(c.rows);
    if (impl == "a8") {
        const std::size_t sx_count = b.act.sx.size();
        tr.bytes_in = wbytes + xb + sx_count * (sizeof(float) + sizeof(std::int32_t));
    } else {
        tr.bytes_in = wbytes + xb * sizeof(float);
    }
    tr.bytes_out = ob * sizeof(float);
    (void)info;
    tr.enqueue_ts_ns = monotonic_ns();

    for (int i = 0; i < warmup; ++i)
        if (!launch_matmul(c, impl, b, stream)) { tr.ok = false; return tr; }
    stream.synchronize();

    auto launch = [&]() { return launch_matmul(c, impl, b, stream); };
    const int reps = auto_batch_reps(launch, stream);

    hipEvent_t start = nullptr, stop = nullptr;
    ROCMINFER_HIP_CHECK(hipEventCreate(&start));
    ROCMINFER_HIP_CHECK(hipEventCreate(&stop));
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(runs));
    tr.exec_start_ns = monotonic_ns();
    for (int i = 0; i < runs; ++i) {
        ROCMINFER_HIP_CHECK(hipEventRecord(start, stream.handle()));
        bool ok = true;
        for (int k = 0; k < reps; ++k)
            if (!launch()) { ok = false; break; }
        if (!ok) { tr.ok = false; break; }
        ROCMINFER_HIP_CHECK(hipEventRecord(stop, stream.handle()));
        ROCMINFER_HIP_CHECK(hipEventSynchronize(stop));
        float ms = 0.0f;
        ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        samples.push_back(double(ms) * 1e6 / double(reps));
    }
    tr.exec_end_ns = monotonic_ns();
    tr.completion_ns = tr.exec_end_ns;
    double total_device_ns = 0.0;
    for (double s : samples) total_device_ns += s * double(reps);
    tr.exclusive_ns = total_device_ns;
    ROCMINFER_HIP_CHECK(hipEventDestroy(start));
    ROCMINFER_HIP_CHECK(hipEventDestroy(stop));
    tr.stats = compute_stats(samples);
    tr.reps = reps;
    if (tr.stats.median_ns > 0) {
        const double flops = 2.0 * double(c.rows) * double(c.k) * double(c.tokens);
        tr.tops = flops / (tr.stats.median_ns * 1e-9) / 1e12;
        tr.gbps = double(tr.bytes_in + tr.bytes_out) / (tr.stats.median_ns * 1e-9) / 1e9;
    }
    return tr;
}

// ---------------------------------------------------------------------------
// Artifact writers
// ---------------------------------------------------------------------------
json verify_to_json(const VerifyOutcome& v, const CaseDef& c) {
    json j;
    j["pass"] = v.pass;
    j["max_diff"] = v.max_diff;
    j["peak"] = v.peak;
    j["tolerance"] = {{"mode", "abs_rel"},
                       {"atol", c.atol},
                       {"rtol", c.rtol},
                       {"max", v.tolerance}};
    j["reference"] = c.reference;
    j["checksum"] = v.checksum;
    return j;
}

json perf_to_json(const TimedRun& tr, int runs, int warmup, int threads,
                    const std::string& cache_mode) {
    json j;
    j["median_ns"] = tr.stats.median_ns;
    j["min_ns"] = tr.stats.min_ns;
    j["p95_ns"] = tr.stats.p95_ns;
    j["mean_ns"] = tr.stats.mean_ns;
    j["stddev_ns"] = tr.stats.stddev_ns;
    j["mad_ns"] = tr.stats.mad_ns;
    j["cv_pct"] = tr.stats.cv_pct;
    j["ci95_ns"] = {tr.stats.ci95.low, tr.stats.ci95.high};
    j["runs"] = runs;
    j["warmup"] = warmup;
    j["throughput"] = {{"tops", tr.tops}, {"gbps", tr.gbps}};
    j["bytes"] = tr.bytes_in + tr.bytes_out;
    j["bytes_in"] = tr.bytes_in;
    j["bytes_out"] = tr.bytes_out;
    j["calls"] = runs;
    j["threads"] = threads;
    j["cache_mode"] = cache_mode;
    j["samples_ns"] = tr.stats.samples_ns;
    return j;
}

std::string jtag_event_id(int index) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "evt-%06d", index);
    return std::string(buf);
}

// Fill the R13 event fields and the attribution breakdown on one JTAG record.
// Callers may pre-populate timestamps / exclusive_ns (for example from the HIP
// event benchmark envelope); missing fields are derived so every record is
// self-consistent and the attribution sum can be checked against elapsed time.
void fill_jtag_r13(json& r) {
    if (!r.contains("parent_event_id")) r["parent_event_id"] = "";
    if (!r.contains("dependency_ids")) r["dependency_ids"] = json::array();
    if (!r.contains("queue_id")) r["queue_id"] = 0;
    if (!r.contains("stream_id")) r["stream_id"] = 0;
    if (!r.contains("thread_id")) r["thread_id"] = current_thread_id();
    if (!r.contains("device_id")) r["device_id"] = 0;
    if (!r.contains("clock_domain")) r["clock_domain"] = "host_monotonic_ns";
    if (!r.contains("run_index")) r["run_index"] = 0;
    const double ns = r.value("ns", 0.0);
    std::uint64_t enqueue = r.value("enqueue_ts", std::uint64_t(0));
    std::uint64_t exec_start = r.value("exec_start", std::uint64_t(0));
    std::uint64_t exec_end = r.value("exec_end", std::uint64_t(0));
    std::uint64_t completion = r.value("completion_ts", std::uint64_t(0));
    if (exec_start == 0) {
        exec_start = monotonic_ns();
        enqueue = exec_start;
        exec_end = exec_start + static_cast<std::uint64_t>(std::max(0.0, ns));
        completion = exec_end;
    } else {
        if (enqueue == 0) enqueue = exec_start;
        if (exec_end == 0) exec_end = exec_start + static_cast<std::uint64_t>(std::max(0.0, ns));
        if (completion == 0) completion = exec_end;
    }
    if (exec_start < enqueue) enqueue = exec_start;
    if (exec_end < exec_start) exec_end = exec_start;
    if (completion < exec_end) completion = exec_end;
    r["enqueue_ts"] = enqueue;
    r["exec_start"] = exec_start;
    r["exec_end"] = exec_end;
    r["completion_ts"] = completion;

    const double exclusive = r.value("exclusive_ns", ns);
    const double queue_wait = double(exec_start - enqueue);
    const double idle_gap = r.value("idle_gap_ns", 0.0);
    const double scheduling_gap = r.value("scheduling_gap_ns", 0.0);
    const double sync_delay = double(completion - exec_end);
    const double elapsed = double(completion - enqueue);
    const double accounted = exclusive + queue_wait + idle_gap + scheduling_gap + sync_delay;
    const double unattributed = std::max(0.0, elapsed - accounted);
    const bool within_2pct =
        elapsed <= 0.0 || std::fabs(elapsed - accounted) <= 0.02 * elapsed;
    r["exclusive_ns"] = exclusive;
    r["inclusive_ns"] = double(exec_end - exec_start);
    r["overlap_ns"] = r.value("overlap_ns", 0.0);
    r["queue_wait_ns"] = queue_wait;
    r["idle_gap_ns"] = idle_gap;
    r["scheduling_gap_ns"] = scheduling_gap;
    r["sync_delay_ns"] = sync_delay;
    r["unattributed_ns"] = unattributed;
    if (!r.contains("critical_path")) r["critical_path"] = true;
    r["attribution"] = {
        {"elapsed_ns", elapsed},
        {"exclusive_ns", exclusive},
        {"gaps_ns", queue_wait + idle_gap + scheduling_gap + sync_delay},
        {"unattributed_ns", unattributed},
        {"within_2pct", within_2pct},
        {"status", within_2pct ? "OK" : "ATTRIBUTION_ERROR"},
    };
}

void write_jtag(const fs::path& path, const std::vector<json>& records) {
    std::ostringstream ss;
    ss << json({{"schema_version", kSchemaVersion}, {"type", "header"}}).dump() << "\n";
    for (std::size_t i = 0; i < records.size(); ++i) {
        json r = records[i];
        if (!r.contains("event_id")) r["event_id"] = jtag_event_id(static_cast<int>(i));
        fill_jtag_r13(r);
        ss << r.dump() << "\n";
    }
    write_file(path, ss.str());
}

json jtag_matmul_record(const CaseDef& c, const std::string& impl,
                          const VerifyOutcome& v, const TimedRun& tr) {
    json j;
    j["schema_version"] = kSchemaVersion;
    j["name"] = "J-MATMUL";
    j["stage"] = std::string(1, c.stage);
    j["component"] = c.component;
    j["impl"] = impl;
    j["case"] = c.id;
    j["bytes_in"] = tr.bytes_in;
    j["bytes_out"] = tr.bytes_out;
    j["calls"] = tr.stats.samples_ns.size();
    j["ns"] = tr.stats.median_ns;
    j["checksum"] = v.checksum;
    if (tr.enqueue_ts_ns != 0) {
        j["enqueue_ts"] = tr.enqueue_ts_ns;
        j["exec_start"] = tr.exec_start_ns;
        j["exec_end"] = tr.exec_end_ns;
        j["completion_ts"] = tr.completion_ns;
        j["exclusive_ns"] = tr.exclusive_ns;
    }
    j["aux"] = {
        {"quant", c.quant},
        {"m", c.rows},
        {"n", c.tokens},
        {"k", c.k},
        {"threads", c.threads},
        {"cache_mode", c.cache_mode},
        {"reps", tr.reps},
        {"min_ns", tr.stats.min_ns},
        {"p95_ns", tr.stats.p95_ns},
        {"mean_ns", tr.stats.mean_ns},
        {"stddev_ns", tr.stats.stddev_ns},
        {"cv_pct", tr.stats.cv_pct},
        {"tops", tr.tops},
        {"gbps", tr.gbps},
        {"verify_pass", v.pass},
        {"max_diff", v.max_diff},
    };
    return j;
}

std::string render_report_md(const json& r) {
    std::ostringstream os;
    os << "# ROCmInfer Harness Report\n\n";
    os << "| Field | Value |\n|---|---|\n";
    os << "| case_id | `" << r.value("case_id", std::string()) << "` |\n";
    os << "| impl | `" << r.value("impl", std::string()) << "` |\n";
    os << "| verdict | **" << r.value("verdict", std::string()) << "** |\n";
    os << "| machine_id | `" << r.value("machine_id", std::string()) << "` |\n";
    os << "| timestamp | " << r.value("timestamp", std::string()) << " |\n";
    if (r.contains("verify")) {
        const auto& v = r["verify"];
        os << "| verify.pass | " << (v.value("pass", false) ? "true" : "false") << " |\n";
        os << "| verify.max_diff | " << v.value("max_diff", 0.0) << " |\n";
        os << "| verify.tolerance.max | " << v.value("tolerance", json::object()).value("max", 0.0) << " |\n";
        os << "| verify.reference | " << v.value("reference", std::string()) << " |\n";
        os << "| verify.checksum | `" << v.value("checksum", std::string()) << "` |\n";
    }
    if (r.contains("perf")) {
        const auto& p = r["perf"];
        os << "| perf.median_ns | " << p.value("median_ns", 0.0) << " |\n";
        os << "| perf.min_ns | " << p.value("min_ns", 0.0) << " |\n";
        os << "| perf.p95_ns | " << p.value("p95_ns", 0.0) << " |\n";
        os << "| perf.mean_ns | " << p.value("mean_ns", 0.0) << " |\n";
        os << "| perf.stddev_ns | " << p.value("stddev_ns", 0.0) << " |\n";
        os << "| perf.cv_pct | " << p.value("cv_pct", 0.0) << " |\n";
        os << "| perf.runs | " << p.value("runs", 0) << " |\n";
        os << "| perf.warmup | " << p.value("warmup", 0) << " |\n";
        os << "| perf.bytes | " << p.value("bytes", std::uint64_t(0)) << " |\n";
        if (p.contains("throughput")) {
            os << "| perf.throughput.tops | " << p["throughput"].value("tops", 0.0) << " |\n";
            os << "| perf.throughput.gbps | " << p["throughput"].value("gbps", 0.0) << " |\n";
        }
    }
    if (r.contains("compare")) {
        const auto& cmp = r["compare"];
        os << "\n## Compare\n\n| Field | Value |\n|---|---|\n";
        os << "| baseline | `" << cmp.value("baseline_impl", std::string()) << "` |\n";
        os << "| candidate | `" << cmp.value("candidate_impl", std::string()) << "` |\n";
        os << "| baseline_median_ns | " << cmp.value("baseline_median_ns", 0.0) << " |\n";
        os << "| candidate_median_ns | " << cmp.value("candidate_median_ns", 0.0) << " |\n";
        os << "| median_improvement_pct | " << cmp.value("median_improvement_pct", 0.0) << " |\n";
        os << "| ci95_low_pct | " << cmp.value("ci95_low_pct", 0.0) << " |\n";
        os << "| ci95_high_pct | " << cmp.value("ci95_high_pct", 0.0) << " |\n";
        os << "| noise_floor_pct | " << cmp.value("noise_floor_pct", 0.0) << " |\n";
        os << "| threshold_pct | " << cmp.value("threshold_pct", 0.0) << " |\n";
        os << "| effective_threshold_pct | " << cmp.value("effective_threshold_pct", 0.0) << " |\n";
    }
    if (r.contains("divergence")) {
        const auto& d = r["divergence"];
        os << "\n## Divergence (R15)\n\n| Field | Value |\n|---|---|\n";
        os << "| model | `" << d.value("model", std::string()) << "` |\n";
        os << "| baseline_impl | `" << d.value("baseline_impl", std::string()) << "` |\n";
        os << "| candidate_impl | `" << d.value("candidate_impl", std::string()) << "` |\n";
        os << "| prompt_tokens | " << d.value("prompt_tokens", 0) << " |\n";
        os << "| gen_tokens | " << d.value("gen_tokens", 0) << " |\n";
        os << "| tokens_match | " << (d.value("tokens_match", false) ? "true" : "false") << " |\n";
        os << "| checkpoints_compared | " << d.value("checkpoints_compared", 0) << " |\n";
        os << "| baseline_prefill_tps | " << d.value("baseline_prefill_tps", 0.0) << " |\n";
        os << "| baseline_decode_tps | " << d.value("baseline_decode_tps", 0.0) << " |\n";
        os << "| candidate_prefill_tps | " << d.value("candidate_prefill_tps", 0.0) << " |\n";
        os << "| candidate_decode_tps | " << d.value("candidate_decode_tps", 0.0) << " |\n";
        const auto& f = d["first_divergence"];
        if (f.is_object() && f.value("found", false)) {
            os << "\n### First divergence\n\n| Field | Value |\n|---|---|\n";
            os << "| checkpoint | `" << f.value("checkpoint", std::string()) << "` |\n";
            os << "| layer | " << f.value("layer", -1) << " |\n";
            os << "| step | " << f.value("step", -1) << " |\n";
            os << "| position | " << f.value("position", -1) << " |\n";
            os << "| index | " << f.value("index", -1) << " |\n";
            os << "| baseline_value | " << f.value("baseline_value", 0.0) << " |\n";
            os << "| candidate_value | " << f.value("candidate_value", 0.0) << " |\n";
            os << "| abs_diff | " << f.value("abs_diff", 0.0) << " |\n";
            os << "| tolerance | " << f.value("tolerance", 0.0) << " |\n";
            os << "| reason | " << f.value("reason", std::string()) << " |\n";
            os << "| replay_command | `" << f.value("replay_command", std::string()) << "` |\n";
            os << "\nAll checkpoints after the first FAIL are marked DOWNSTREAM_INVALID.\n";
        } else {
            os << "| first_divergence | none |\n";
        }
    }
    if (r.contains("adapter")) {
        const auto& ad = r["adapter"];
        os << "\n## Adapter (R25/R26)\n\n| Field | Value |\n|---|---|\n";
        os << "| name | `" << ad.value("name", std::string()) << "` |\n";
        os << "| version | `" << ad.value("version", std::string()) << "` |\n";
        os << "| kind | `" << ad.value("kind", std::string()) << "` |\n";
        os << "| impl | `" << ad.value("impl", std::string()) << "` |\n";
        os << "| thread_safety | `" << ad.value("thread_safety", std::string()) << "` |\n";
        os << "| manifest | `" << ad.value("manifest", std::string()) << "` |\n";
        os << "| manifest_sha256 | `" << ad.value("manifest_sha256", std::string()) << "` |\n";
        if (ad.contains("conformed"))
            os << "| conformed | " << (ad.value("conformed", false) ? "true" : "false") << " |\n";
        if (ad.contains("cleanup_ok"))
            os << "| cleanup_ok | " << (ad.value("cleanup_ok", false) ? "true" : "false") << " |\n";
        if (ad.contains("deterministic"))
            os << "| deterministic | " << (ad.value("deterministic", false) ? "true" : "false") << " |\n";
        if (ad.contains("release_gate_eligible"))
            os << "| release_gate_eligible | "
               << (ad.value("release_gate_eligible", false) ? "true" : "false") << " |\n";
        if (ad.contains("reason") && !ad.value("reason", std::string()).empty())
            os << "| reason | " << ad.value("reason", std::string()) << " |\n";
        if (ad.contains("sandbox") && ad["sandbox"].is_object()) {
            const auto& sb = ad["sandbox"];
            os << "| sandbox.enforcement | " << sb.value("enforcement", std::string()) << " |\n";
            os << "| sandbox.job_object | " << (sb.value("job_object", false) ? "true" : "false")
               << " |\n";
            os << "| sandbox.network_requested | "
               << (sb.value("network_requested", false) ? "true" : "false") << " |\n";
            os << "| sandbox.network_enforced | "
               << (sb.value("network_enforced", false) ? "true" : "false") << " |\n";
        }
    }
    if (r.contains("conformance")) {
        const auto& cf = r["conformance"];
        os << "\n## Conformance\n\n| Field | Value |\n|---|---|\n";
        os << "| pass | " << (cf.value("pass", false) ? "true" : "false") << " |\n";
        os << "| cases_total | " << cf.value("cases_total", 0) << " |\n";
        os << "| cases_passed | " << cf.value("cases_passed", 0) << " |\n\n";
        os << "| Case | Declared | Expected | Observed | Pass | Reason |\n";
        os << "|---|---|---|---|---|---|\n";
        for (const auto& row : cf.value("cases", json::array())) {
            os << "| `" << row.value("case_id", std::string()) << "` | "
               << (row.value("declared_supported", false) ? "true" : "false") << " | "
               << row.value("expected_verdict", std::string()) << " | "
               << row.value("verdict", std::string()) << " | "
               << (row.value("pass", false) ? "true" : "false") << " | "
               << row.value("reason", std::string()) << " |\n";
        }
    }
    if (r.contains("mutation")) {
        const auto& m = r["mutation"];
        os << "\n## Mutation testing (R22)\n\n| Field | Value |\n|---|---|\n";
        os << "| total | " << m.value("total", 0) << " |\n";
        os << "| killed | " << m.value("killed", 0) << " |\n";
        os << "| survived | " << m.value("survived", 0) << " |\n";
        os << "| kill_rate_pct | " << m.value("kill_rate_pct", 0.0) << " |\n";
        os << "| all_mutants_killed | "
           << (m.value("all_mutants_killed", false) ? "true" : "false") << " |\n\n";
        os << "| Mutant | Expected | Observed | Killed | max_diff | tolerance | Changed |\n";
        os << "|---|---|---|---|---|---|---|\n";
        for (const auto& row : m.value("mutants", json::array())) {
            os << "| `" << row.value("name", std::string()) << "` | "
               << row.value("expected_verdict", std::string()) << " | "
               << row.value("observed_verdict", std::string()) << " | "
               << (row.value("killed", false) ? "true" : "false") << " | "
               << row.value("max_diff", 0.0) << " | "
               << row.value("tolerance", 0.0) << " | "
               << row.value("changed_elements", 0) << " |\n";
        }
    }
    if (r.contains("fault_injection")) {
        const auto& f = r["fault_injection"];
        os << "\n## Fault injection (R22)\n\n| Field | Value |\n|---|---|\n";
        os << "| total | " << f.value("total", 0) << " |\n";
        os << "| passed | " << f.value("passed", 0) << " |\n";
        os << "| failed | " << f.value("failed", 0) << " |\n";
        os << "| skipped | " << f.value("skipped", 0) << " |\n\n";
        os << "| Scenario | Result | Expected | Observed |\n|---|---|---|---|\n";
        for (const auto& row : f.value("scenarios", json::array())) {
            const bool skip = row.value("skipped", false);
            os << "| `" << row.value("name", std::string()) << "` | "
               << (skip ? "SKIPPED" : (row.value("pass", false) ? "PASS" : "FAIL"))
               << " | " << row.value("expected", std::string()) << " | "
               << row.value("observed", std::string()) << " |\n";
        }
    }
    if (r.contains("next_actions")) {
        os << "\n## Next actions\n\n";
        for (const auto& a : r["next_actions"]) os << "- " << a.get<std::string>() << "\n";
    }
    return os.str();
}

// ---------------------------------------------------------------------------
// CLI parsing helpers
// ---------------------------------------------------------------------------
struct Args {
    std::vector<std::string> positional;
    std::map<std::string, std::vector<std::string>> options;
    bool has(const std::string& k) const { return options.find(k) != options.end(); }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = options.find(k);
        if (it == options.end() || it->second.empty()) return def;
        return it->second.back();
    }
    std::vector<std::string> all(const std::string& k) const {
        auto it = options.find(k);
        return it == options.end() ? std::vector<std::string>{} : it->second;
    }
    int get_int(const std::string& k, int def) const {
        auto v = get(k);
        return v.empty() ? def : std::atoi(v.c_str());
    }
    double get_double(const std::string& k, double def) const {
        auto v = get(k);
        return v.empty() ? def : std::atof(v.c_str());
    }
};

Args parse_args(int argc, char** argv, int start) {
    Args a;
    static const std::vector<std::string> kValueOpts = {
        "--stage", "--component", "--impl", "--case", "--threads", "--affinity",
        "--cache", "--runs", "--warmup", "--out", "--mode", "--baseline",
        "--candidate", "--threshold-pct", "--model", "--swap", "--in", "--name",
        "--against", "--md", "--prompt-tokens", "--gen-tokens", "--allow-env-mismatch",
        "--atol", "--rtol", "--reference", "--reference-impl", "--capsule",
        "--adapters-dir", "--repeat"};
    for (int i = start; i < argc; ++i) {
        const std::string s = argv[i];
        if (!s.empty() && s[0] == '-') {
            std::string key = s;
            std::string val;
            const auto eq = s.find('=');
            if (eq != std::string::npos) {
                key = s.substr(0, eq);
                val = s.substr(eq + 1);
            } else {
                bool takes = false;
                for (const auto& v : kValueOpts)
                    if (v == key) { takes = true; break; }
                if (takes && i + 1 < argc) {
                    val = argv[++i];
                } else {
                    val = "1";
                }
            }
            a.options[key].push_back(val);
        } else {
            a.positional.push_back(s);
        }
    }
    return a;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        if (ch == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------
struct HarnessState {
    rocminfer::Device device;
    std::unique_ptr<rocminfer::Stream> stream;
    std::vector<CaseDef> cases;
    std::string machine_id;
    fs::path state_dir = "harness_runs";
    std::vector<std::string> lines;  // stdout log
    std::vector<std::string> err_lines;
    bool quiet = false;

    void out(const std::string& s) {
        if (!quiet) std::cout << s << "\n";
        lines.push_back(s);
    }
    void err(const std::string& s) {
        if (!quiet) std::cerr << s << "\n";
        err_lines.push_back(s);
    }
};

void write_logs(const fs::path& dir, const HarnessState& hs) {
    std::ostringstream o, e;
    for (const auto& l : hs.lines) o << l << "\n";
    for (const auto& l : hs.err_lines) e << l << "\n";
    write_file(dir / "stdout.log", o.str());
    write_file(dir / "stderr.log", e.str());
}

int cmd_list(HarnessState& hs, const Args& a) {
    const std::string stage = a.get("--stage");
    const std::string component = a.get("--component");
    const std::string impl = a.get("--impl");
    const std::string mode = a.get("--mode");
    hs.out("stage,component,quant,shape,cache,threads,impls,case_id");
    for (const auto& c : hs.cases) {
        if (!stage.empty() && stage != std::string(1, c.stage)) continue;
        if (!component.empty() && component != c.component) continue;
        if (!impl.empty() && !impl_supported(c, impl)) continue;
        if (mode == "quick" && c.quant != "ptq1_0" && c.quant != "q4_k" &&
            c.quant != "q8_0" && c.quant != "f32")
            continue;
        std::string impls;
        for (const auto& s : c.impls) {
            if (!impls.empty()) impls += "|";
            impls += s;
        }
        hs.out(std::string(1, c.stage) + "," + c.component + "," + c.quant + ",m" +
               std::to_string(c.rows) + "n" + std::to_string(c.tokens) + "k" +
               std::to_string(c.k) + "," + c.cache_mode + "," + std::to_string(c.threads) +
               "," + impls + "," + c.id);
    }
    return 0;
}

int cmd_show(HarnessState& hs, const Args& a) {
    const std::string id = a.get("--case");
    if (id.empty()) {
        hs.err("error: --case required");
        return 4;
    }
    const CaseDef* c = find_case(hs.cases, id);
    if (!c) {
        hs.err("error: unknown case " + id);
        return 4;
    }
    const int warmup = a.get_int("--warmup", 2);
    const int runs = a.get_int("--runs", 10);
    hs.out(case_to_json(*c, warmup, runs).dump(2));
    return 0;
}

int cmd_run(HarnessState& hs, const Args& a) {
    const std::string id = a.get("--case");
    const std::string impl = a.get("--impl", "a16");
    if (id.empty()) {
        hs.err("error: --case required");
        return 4;
    }
    const CaseDef* c = find_case(hs.cases, id);
    if (!c) {
        hs.err("error: unknown case " + id);
        return 4;
    }
    int warmup = a.get_int("--warmup", 2);
    int runs = a.get_int("--runs", 10);
    const std::string mode = a.get("--mode");
    if (a.has("--mode")) {
        if (mode == "quick") { warmup = a.get_int("--warmup", 1); runs = a.get_int("--runs", 3); }
        else if (mode == "ci") { warmup = a.get_int("--warmup", 1); runs = a.get_int("--runs", 5); }
        else if (mode == "full" || mode == "nightly") {
            warmup = a.get_int("--warmup", 2);
            runs = a.get_int("--runs", 10);
        }
    }
    const int threads = a.get_int("--threads", c->threads);
    const std::string cache_mode = a.get("--cache", c->cache_mode);
    const std::string affinity = a.get("--affinity");

    fs::create_directories(hs.state_dir);
    const fs::path out_dir = a.has("--out")
        ? fs::path(a.get("--out"))
        : hs.state_dir / (timestamp_compact() + "_" + c->id);
    fs::create_directories(out_dir);

    // Persist machine environment + calibration.
    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                      cal_path.generic_string()).dump(2) + "\n");
    write_file(out_dir / "case.json", case_to_json(*c, warmup, runs).dump(2) + "\n");

    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = c->id;
    report["impl"] = impl;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["env_file"] = env_path.generic_string();
    report["calibration_file"] = cal_path.generic_string();
    report["threads"] = threads;
    report["affinity"] = affinity;
    report["next_actions"] = json::array();

    if (!impl_supported(*c, impl)) {
        report["verdict"] = verdict_name(Verdict::UNSUPPORTED);
        report["failure"] = {{"kind", "UNSUPPORTED"},
                              {"reason", "impl '" + impl + "' is not supported for this case"}};
        report["verify"] = json::object();
        report["perf"] = json::object();
        write_file(out_dir / "report.json", report.dump(2) + "\n");
        write_file(out_dir / "report.md", render_report_md(report));
        write_jtag(out_dir / "jtag.jsonl", {});
        hs.out("[harness] run case=" + c->id + " impl=" + impl +
               " verdict=UNSUPPORTED exit=" + std::to_string(verdict_exit(Verdict::UNSUPPORTED)));
        hs.out("artifacts: " + out_dir.generic_string());
        write_logs(out_dir, hs);
        return verdict_exit(Verdict::UNSUPPORTED);
    }

    MatmulBuffers b = upload_case(*c, *hs.stream);
    const VerifyOutcome v = verify_matmul(*c, impl, b, *hs.stream);

    if (!v.pass) {
        report["verify"] = verify_to_json(v, *c);
        report["perf"] = json::object();
        report["verdict"] = verdict_name(Verdict::FAIL);
        report["failure"] = {{"kind", "VERIFY_FAIL"},
                              {"reason", "max_diff exceeded tolerance"}};
        write_file(out_dir / "report.json", report.dump(2) + "\n");
        write_file(out_dir / "report.md", render_report_md(report));
        write_jtag(out_dir / "jtag.jsonl",
                    {jtag_matmul_record(*c, impl, v, TimedRun{})});
        hs.out("[harness] run case=" + c->id + " impl=" + impl +
               " verdict=FAIL exit=" + std::to_string(verdict_exit(Verdict::FAIL)));
        hs.out("verify: max_diff=" + std::to_string(v.max_diff) +
               " tolerance=" + std::to_string(v.tolerance));
        hs.out("artifacts: " + out_dir.generic_string());
        write_logs(out_dir, hs);
        return verdict_exit(Verdict::FAIL);
    }

    const TimedRun tr = benchmark_matmul(*c, impl, b, *hs.stream, warmup, runs);
    if (!tr.ok) {
        report["verify"] = verify_to_json(v, *c);
        report["perf"] = json::object();
        report["verdict"] = verdict_name(Verdict::FAIL);
        report["failure"] = {{"kind", "FAIL"}, {"reason", "matmul launch failed"}};
        write_file(out_dir / "report.json", report.dump(2) + "\n");
        write_file(out_dir / "report.md", render_report_md(report));
        write_jtag(out_dir / "jtag.jsonl", {});
        hs.out("[harness] run case=" + c->id + " impl=" + impl + " verdict=FAIL");
        write_logs(out_dir, hs);
        return verdict_exit(Verdict::FAIL);
    }

    report["verify"] = verify_to_json(v, *c);
    report["perf"] = perf_to_json(tr, runs, warmup, threads, cache_mode);
    report["verdict"] = verdict_name(Verdict::PASS);
    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));
    write_jtag(out_dir / "jtag.jsonl", {jtag_matmul_record(*c, impl, v, tr)});

    hs.out("[harness] run case=" + c->id + " impl=" + impl +
           " verdict=" + verdict_name(Verdict::PASS) +
           " exit=" + std::to_string(verdict_exit(Verdict::PASS)));
    hs.out("verify: pass=1 max_diff=" + std::to_string(v.max_diff) +
           " tolerance=" + std::to_string(v.tolerance) +
           " reference=" + c->reference);
    hs.out("perf: median_ns=" + std::to_string(tr.stats.median_ns) +
           " min_ns=" + std::to_string(tr.stats.min_ns) +
           " p95_ns=" + std::to_string(tr.stats.p95_ns) +
           " cv_pct=" + std::to_string(tr.stats.cv_pct) +
           " tops=" + std::to_string(tr.tops) +
           " gbps=" + std::to_string(tr.gbps));
    hs.out("calibration: sdot4_tops=" + std::to_string(cal.sdot4_tops) +
           " sdot8_tops=" + std::to_string(cal.sdot8_tops) +
           " fma_tflops=" + std::to_string(cal.fma_tflops) +
           " peak_bw_gbs=" + std::to_string(cal.peak_bw_gbs));
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(Verdict::PASS);
}

// Paired interleaved compare (A,B,A,B,...) with bootstrap CI of the paired
// relative delta and a baseline-vs-baseline noise floor.
int cmd_compare(HarnessState& hs, const Args& a) {
    const std::string id = a.get("--case");
    const std::string baseline = a.get("--baseline", "a16");
    const std::string candidate = a.get("--candidate", "a8");
    if (id.empty()) {
        hs.err("error: --case required");
        return 4;
    }
    const CaseDef* c = find_case(hs.cases, id);
    if (!c) {
        hs.err("error: unknown case " + id);
        return 4;
    }
    int warmup = a.get_int("--warmup", 2);
    int runs = a.get_int("--runs", 10);
    const std::string mode = a.get("--mode");
    if (a.has("--mode")) {
        if (mode == "quick") { warmup = a.get_int("--warmup", 1); runs = a.get_int("--runs", 5); }
        else if (mode == "ci") { warmup = a.get_int("--warmup", 1); runs = a.get_int("--runs", 5); }
    }
    const double threshold_pct = a.get_double("--threshold-pct", kDefaultThresholdPct);
    const int threads = a.get_int("--threads", c->threads);
    const std::string cache_mode = a.get("--cache", c->cache_mode);

    fs::create_directories(hs.state_dir);
    const fs::path out_dir = a.has("--out")
        ? fs::path(a.get("--out"))
        : hs.state_dir / (timestamp_compact() + "_compare_" + c->id);
    fs::create_directories(out_dir);
    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                      cal_path.generic_string()).dump(2) + "\n");
    write_file(out_dir / "case.json", case_to_json(*c, warmup, runs).dump(2) + "\n");

    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = c->id;
    report["impl"] = candidate;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["env_file"] = env_path.generic_string();
    report["calibration_file"] = cal_path.generic_string();
    report["threads"] = threads;
    report["next_actions"] = json::array();

    if (!impl_supported(*c, baseline) || !impl_supported(*c, candidate)) {
        const std::string bad = !impl_supported(*c, baseline) ? baseline : candidate;
        report["verdict"] = verdict_name(Verdict::UNSUPPORTED);
        report["failure"] = {{"kind", "UNSUPPORTED"},
                              {"reason", "impl '" + bad + "' is not supported for this case"}};
        report["verify"] = json::object();
        report["perf"] = json::object();
        write_file(out_dir / "report.json", report.dump(2) + "\n");
        write_file(out_dir / "report.md", render_report_md(report));
        write_jtag(out_dir / "jtag.jsonl", {});
        hs.out("[harness] compare case=" + c->id + " baseline=" + baseline +
               " candidate=" + candidate + " verdict=UNSUPPORTED exit=" +
               std::to_string(verdict_exit(Verdict::UNSUPPORTED)));
        write_logs(out_dir, hs);
        return verdict_exit(Verdict::UNSUPPORTED);
    }

    MatmulBuffers b = upload_case(*c, *hs.stream);
    const VerifyOutcome vb = verify_matmul(*c, baseline, b, *hs.stream);
    const VerifyOutcome vc = verify_matmul(*c, candidate, b, *hs.stream);
    if (!vb.pass || !vc.pass) {
        report["verify"] = vb.pass ? verify_to_json(vc, *c) : verify_to_json(vb, *c);
        report["perf"] = json::object();
        report["verdict"] = verdict_name(Verdict::FAIL);
        report["failure"] = {{"kind", "VERIFY_FAIL"},
                              {"reason", !vb.pass ? "baseline verify failed" : "candidate verify failed"}};
        write_file(out_dir / "report.json", report.dump(2) + "\n");
        write_file(out_dir / "report.md", render_report_md(report));
        write_jtag(out_dir / "jtag.jsonl", {});
        hs.out("[harness] compare case=" + c->id + " verdict=FAIL exit=1");
        write_logs(out_dir, hs);
        return verdict_exit(Verdict::FAIL);
    }

    // Warmup both impls.
    const std::uint64_t compare_enqueue_ns = monotonic_ns();
    for (int i = 0; i < warmup; ++i) {
        (void)launch_matmul(*c, baseline, b, *hs.stream);
        (void)launch_matmul(*c, candidate, b, *hs.stream);
    }
    hs.stream->synchronize();

    double compare_device_ns = 0.0;
    auto time_one = [&](const std::string& impl, int reps) -> double {
        hipEvent_t s = nullptr, e = nullptr;
        ROCMINFER_HIP_CHECK(hipEventCreate(&s));
        ROCMINFER_HIP_CHECK(hipEventCreate(&e));
        ROCMINFER_HIP_CHECK(hipEventRecord(s, hs.stream->handle()));
        for (int k = 0; k < reps; ++k) (void)launch_matmul(*c, impl, b, *hs.stream);
        ROCMINFER_HIP_CHECK(hipEventRecord(e, hs.stream->handle()));
        ROCMINFER_HIP_CHECK(hipEventSynchronize(e));
        float ms = 0.0f;
        ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, s, e));
        ROCMINFER_HIP_CHECK(hipEventDestroy(s));
        ROCMINFER_HIP_CHECK(hipEventDestroy(e));
        compare_device_ns += double(ms) * 1e6;
        return double(ms) * 1e6 / double(reps);
    };

    // Auto-batch each timed sample to >= 50 ms so small kernels are measurable.
    const int base_reps = auto_batch_reps(
        [&]() { return launch_matmul(*c, baseline, b, *hs.stream); }, *hs.stream);
    const int cand_reps = auto_batch_reps(
        [&]() { return launch_matmul(*c, candidate, b, *hs.stream); }, *hs.stream);

    const std::uint64_t compare_start_ns = monotonic_ns();
    std::vector<double> base_samples, cand_samples, pct_samples;
    for (int i = 0; i < runs; ++i) {
        double t_base = 0.0, t_cand = 0.0;
        if (i % 2 == 0) {
            t_base = time_one(baseline, base_reps);
            t_cand = time_one(candidate, cand_reps);
        } else {
            t_cand = time_one(candidate, cand_reps);
            t_base = time_one(baseline, base_reps);
        }
        base_samples.push_back(t_base);
        cand_samples.push_back(t_cand);
        pct_samples.push_back(t_base > 0 ? (t_base - t_cand) / t_base * 100.0 : 0.0);
    }
    const PerfStats base_stats = compute_stats(base_samples);
    const PerfStats cand_stats = compute_stats(cand_samples);

    BootstrapCI pair_ci;
    {
        std::mt19937_64 rng(0xD1B54A32D192ED03ull);
        std::uniform_int_distribution<std::size_t> dist(0, pct_samples.size() - 1);
        std::vector<double> meds;
        const int iters = 2000;
        std::vector<double> buf(pct_samples.size());
        for (int it = 0; it < iters; ++it) {
            for (std::size_t i = 0; i < pct_samples.size(); ++i) buf[i] = pct_samples[dist(rng)];
            meds.push_back(median_of(buf));
        }
        std::sort(meds.begin(), meds.end());
        pair_ci.low = percentile_sorted(meds, 2.5);
        pair_ci.high = percentile_sorted(meds, 97.5);
    }
    const double median_improvement_pct = median_of(pct_samples);

    // Noise floor: baseline vs baseline, interleaved, same number of pairs.
    std::vector<double> noise_pcts;
    for (int i = 0; i < runs; ++i) {
        const double t0 = time_one(baseline, base_reps);
        const double t1 = time_one(baseline, base_reps);
        noise_pcts.push_back(t0 > 0 ? (t0 - t1) / t0 * 100.0 : 0.0);
    }
    double noise_floor_pct = 0.0;
    {
        std::mt19937_64 rng(0xA0761D6478BD642Full);
        std::uniform_int_distribution<std::size_t> dist(0, noise_pcts.size() - 1);
        std::vector<double> meds;
        const int iters = 2000;
        std::vector<double> buf(noise_pcts.size());
        for (int it = 0; it < iters; ++it) {
            for (std::size_t i = 0; i < noise_pcts.size(); ++i) buf[i] = noise_pcts[dist(rng)];
            meds.push_back(median_of(buf));
        }
        std::sort(meds.begin(), meds.end());
        noise_floor_pct = std::max(std::fabs(percentile_sorted(meds, 2.5)),
                                    std::fabs(percentile_sorted(meds, 97.5)));
    }
    const std::uint64_t compare_end_ns = monotonic_ns();
    const double effective_threshold = std::max(threshold_pct, noise_floor_pct);

    Verdict verdict = Verdict::INCONCLUSIVE_NOISE;
    if (pair_ci.low > 0.0 && median_improvement_pct > effective_threshold)
        verdict = Verdict::IMPROVEMENT_CONFIRMED;
    else if (pair_ci.high < 0.0 && -median_improvement_pct > effective_threshold)
        verdict = Verdict::PERF_REGRESSION;

    report["verify"] = verify_to_json(vc, *c);
    report["perf"] = perf_to_json(TimedRun{cand_stats,
                                            true,
                                            2.0 * double(c->rows) * double(c->k) * double(c->tokens) /
                                                (cand_stats.median_ns * 1e-9) / 1e12,
                                            0.0,
                                            0,
                                            0},
                                    runs, warmup, threads, cache_mode);
    report["perf"]["throughput"]["gbps"] =
        (b.w.size() + std::size_t(c->tokens) * std::size_t(c->k) * 4u +
         std::size_t(c->tokens) * std::size_t(c->rows) * 4u) /
        (cand_stats.median_ns * 1e-9) / 1e9;
    report["compare"] = {
        {"baseline_impl", baseline},
        {"candidate_impl", candidate},
        {"baseline_median_ns", base_stats.median_ns},
        {"candidate_median_ns", cand_stats.median_ns},
        {"baseline_samples_ns", base_stats.samples_ns},
        {"candidate_samples_ns", cand_stats.samples_ns},
        {"paired_improvement_pct", pct_samples},
        {"median_improvement_pct", median_improvement_pct},
        {"ci95_low_pct", pair_ci.low},
        {"ci95_high_pct", pair_ci.high},
        {"noise_floor_pct", noise_floor_pct},
        {"threshold_pct", threshold_pct},
        {"effective_threshold_pct", effective_threshold},
    };
    report["verdict"] = verdict_name(verdict);
    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));
    {
        TimedRun tr;
        tr.stats = cand_stats;
        tr.bytes_in = b.w.size() + std::size_t(c->tokens) * std::size_t(c->k);
        tr.bytes_out = std::size_t(c->tokens) * std::size_t(c->rows) * 4u;
        tr.reps = cand_reps;
        tr.enqueue_ts_ns = compare_enqueue_ns;
        tr.exec_start_ns = compare_start_ns;
        tr.exec_end_ns = compare_end_ns;
        tr.completion_ns = compare_end_ns;
        tr.exclusive_ns = compare_device_ns;
        write_jtag(out_dir / "jtag.jsonl", {jtag_matmul_record(*c, candidate, vc, tr)});
    }

    hs.out("[harness] compare case=" + c->id + " baseline=" + baseline +
           " candidate=" + candidate + " verdict=" + verdict_name(verdict) +
           " exit=" + std::to_string(verdict_exit(verdict)));
    hs.out("compare: base_median_ns=" + std::to_string(base_stats.median_ns) +
           " cand_median_ns=" + std::to_string(cand_stats.median_ns) +
           " improvement_pct=" + std::to_string(median_improvement_pct) +
           " ci95=[" + std::to_string(pair_ci.low) + "," +
           std::to_string(pair_ci.high) + "]" +
           " noise_floor_pct=" + std::to_string(noise_floor_pct) +
           " threshold_pct=" + std::to_string(effective_threshold));
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(verdict);
}

// Stage E model pipeline: baseline vs swapped linear policy.
int cmd_pipeline(HarnessState& hs, const Args& a) {
    const std::string model = a.get("--model");
    const std::string baseline = a.get("--baseline", "default");
    const std::string swaps = a.get("--swap");
    if (model.empty()) {
        hs.err("error: --model required");
        return 4;
    }
    fs::path model_path(model);
    if (!fs::exists(model_path)) {
        hs.err("error: model not found: " + model);
        return 4;
    }
    // Swaps drive EngineOptions for this engine: C.matmul=a8|a16|default.
    std::string candidate = baseline;
    for (const auto& sw : split_csv(swaps)) {
        const auto eq = sw.find('=');
        if (eq == std::string::npos) continue;
        const std::string comp = sw.substr(0, eq);
        const std::string impl = sw.substr(eq + 1);
        if (comp == "C.matmul") candidate = impl;
    }
    auto policy_for = [](const std::string& impl) {
        if (impl == "a8") return rocminfer::LinearPolicy::AllowA8;
        return rocminfer::LinearPolicy::A16Only;
    };
    if (candidate != "a8" && candidate != "a16" && candidate != "default") {
        hs.err("error: unsupported swap impl '" + candidate + "' (expected a8|a16|default)");
        return 5;
    }
    if (baseline != "a8" && baseline != "a16" && baseline != "default") {
        hs.err("error: unsupported baseline impl '" + baseline + "' (expected a8|a16|default)");
        return 5;
    }

    const int prompt_tokens = a.get_int("--prompt-tokens", 64);
    const int gen_tokens = a.get_int("--gen-tokens", 4);
    fs::create_directories(hs.state_dir);
    const fs::path out_dir = a.has("--out")
        ? fs::path(a.get("--out"))
        : hs.state_dir / (timestamp_compact() + "_pipeline_model");
    fs::create_directories(out_dir);

    auto run_model = [&](const std::string& impl) {
        rocminfer::EngineOptions opts;
        opts.model_path = model_path;
        opts.linear_policy = policy_for(impl);
        opts.max_context = std::max(512, prompt_tokens + gen_tokens + 16);
        opts.prefill_chunk = std::min(128, opts.max_context);
        rocminfer::Rdna2Engine engine(opts);
        std::vector<int> ids;
        for (int i = 0; i < prompt_tokens; ++i) ids.push_back(1 + (i % 64));
        rocminfer::GenerationOptions go;
        go.max_new_tokens = gen_tokens;
        go.skip_text_decode = true;
        const auto res = engine.generate_tokens(ids, go);
        return res;
    };

    const auto base_res = run_model(baseline);
    const auto cand_res = run_model(candidate);
    const bool tokens_match = base_res.output_token_ids == cand_res.output_token_ids;

    std::string case_id = "E.model." + model_path.stem().string() + ".p" +
                            std::to_string(prompt_tokens) + "g" +
                            std::to_string(gen_tokens) + ".warm.t1";
    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = case_id;
    report["impl"] = candidate;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["next_actions"] = json::array();
    report["verify"] = {
        {"pass", tokens_match},
        {"max_diff", tokens_match ? 0.0 : 1.0},
        {"tolerance", {{"mode", "token_equal"}}},
        {"reference", "baseline_token_ids"},
        {"baseline_token_ids", base_res.output_token_ids},
        {"candidate_token_ids", cand_res.output_token_ids},
    };
    auto tok_s = [](double tokens, double secs) { return secs > 0 ? tokens / secs : 0.0; };
    const double base_prefill_tps = tok_s(double(base_res.prefill_tokens), base_res.prefill_seconds);
    const double base_decode_tps =
        tok_s(double(base_res.decode_generated_tokens), base_res.decode_seconds);
    const double cand_prefill_tps =
        tok_s(double(cand_res.prefill_tokens), cand_res.prefill_seconds);
    const double cand_decode_tps =
        tok_s(double(cand_res.decode_generated_tokens), cand_res.decode_seconds);
    report["perf"] = {
        {"median_ns", cand_res.prefill_seconds * 1e9 / std::max(1, cand_res.prefill_tokens)},
        {"min_ns", cand_res.prefill_seconds * 1e9 / std::max(1, cand_res.prefill_tokens)},
        {"p95_ns", cand_res.prefill_seconds * 1e9 / std::max(1, cand_res.prefill_tokens)},
        {"mean_ns", cand_res.prefill_seconds * 1e9 / std::max(1, cand_res.prefill_tokens)},
        {"stddev_ns", 0.0},
        {"cv_pct", 0.0},
        {"runs", 1},
        {"warmup", 0},
        {"throughput", {{"prefill_tps", cand_prefill_tps},
                         {"decode_tps", cand_decode_tps}}},
        {"bytes", 0},
        {"calls", 1},
        {"threads", 1},
        {"cache_mode", "warm"},
    };
    report["pipeline"] = {
        {"model", model_path.generic_string()},
        {"baseline_impl", baseline},
        {"candidate_impl", candidate},
        {"baseline_prefill_tps", base_prefill_tps},
        {"baseline_decode_tps", base_decode_tps},
        {"candidate_prefill_tps", cand_prefill_tps},
        {"candidate_decode_tps", cand_decode_tps},
        {"tokens_match", tokens_match},
    };
    Verdict verdict = tokens_match ? Verdict::PASS : Verdict::FAIL;
    report["verdict"] = verdict_name(verdict);
    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));
    {
        json jrec;
        jrec["schema_version"] = kSchemaVersion;
        jrec["name"] = "J-PIPELINE";
        jrec["stage"] = "E";
        jrec["component"] = "model";
        jrec["impl"] = candidate;
        jrec["case"] = case_id;
        jrec["bytes_in"] = 0;
        jrec["bytes_out"] = 0;
        jrec["calls"] = 1;
        jrec["ns"] = (cand_res.prefill_seconds + cand_res.decode_seconds) * 1e9;
        jrec["checksum"] = "";
        jrec["aux"] = {
            {"baseline_impl", baseline},
            {"candidate_impl", candidate},
            {"tokens_match", tokens_match},
            {"baseline_prefill_tps", base_prefill_tps},
            {"baseline_decode_tps", base_decode_tps},
            {"candidate_prefill_tps", cand_prefill_tps},
            {"candidate_decode_tps", cand_decode_tps},
        };
        write_jtag(out_dir / "jtag.jsonl", {jrec});
    }
    hs.out("[harness] pipeline model=" + model_path.filename().string() +
           " baseline=" + baseline + " candidate=" + candidate +
           " verdict=" + verdict_name(verdict) +
           " exit=" + std::to_string(verdict_exit(verdict)));
    hs.out("pipeline: baseline_prefill_tps=" + std::to_string(base_prefill_tps) +
           " candidate_prefill_tps=" + std::to_string(cand_prefill_tps) +
           " baseline_decode_tps=" + std::to_string(base_decode_tps) +
           " candidate_decode_tps=" + std::to_string(cand_decode_tps) +
           " tokens_match=" + (tokens_match ? "1" : "0"));
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(verdict);
}

// Stage E first-divergence (HARNESS_SPEC R15): run the same prompt and greedy
// decode on baseline and candidate engines, capture per-checkpoint activations
// (RMSNorm, Q, K, V, RoPE, KV store, attention, O projection, FFN, logits, plus
// GDN checkpoints for hybrid layers), compare in layer order with one tolerance
// model, and stop at the first FAIL. Everything after the first FAIL is reported
// as DOWNSTREAM_INVALID, and the failing op's inputs + replay command are saved.
int cmd_divergence(HarnessState& hs, const Args& a) {
    const std::string model = a.get("--model");
    if (model.empty()) {
        hs.err("error: --model required");
        return 4;
    }
    const fs::path model_path(model);
    if (!fs::exists(model_path)) {
        hs.err("error: model not found: " + model);
        return 4;
    }
    const std::string baseline = a.get("--baseline", "default");
    std::string candidate = a.get("--candidate", baseline);
    for (const auto& sw : split_csv(a.get("--swap"))) {
        const auto eq = sw.find('=');
        if (eq == std::string::npos) continue;
        if (sw.substr(0, eq) == "C.matmul") candidate = sw.substr(eq + 1);
    }
    auto valid_impl = [](const std::string& s) {
        return s == "a8" || s == "a16" || s == "default";
    };
    if (!valid_impl(baseline)) {
        hs.err("error: unsupported baseline impl '" + baseline + "' (expected a8|a16|default)");
        return 5;
    }
    if (!valid_impl(candidate)) {
        hs.err("error: unsupported swap impl '" + candidate + "' (expected a8|a16|default)");
        return 5;
    }
    const int prompt_tokens = std::max(1, a.get_int("--prompt-tokens", 16));
    const int gen_tokens = std::max(1, a.get_int("--gen-tokens", 4));
    const double atol = a.get_double("--atol", 1e-5);
    const double rtol = a.get_double("--rtol", 1e-5);
    const bool decode_only = a.has("--decode-only");

    fs::create_directories(hs.state_dir);
    const fs::path out_dir = a.has("--out")
        ? fs::path(a.get("--out"))
        : hs.state_dir / (timestamp_compact() + "_divergence_" + model_path.stem().string());
    fs::create_directories(out_dir);
    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                      cal_path.generic_string()).dump(2) + "\n");

    auto policy_for = [](const std::string& impl) {
        if (impl == "a8") return rocminfer::LinearPolicy::AllowA8;
        return rocminfer::LinearPolicy::A16Only;
    };

    std::vector<int> prompt_ids;
    for (int i = 0; i < prompt_tokens; ++i) prompt_ids.push_back(1 + (i % 64));

    struct ModelRun {
        std::vector<int> output_ids;
        std::vector<rocminfer::CheckpointSample> samples;
        int public_tokens = 0;
        int prefill_tokens = 0;
        int decode_tokens = 0;
        int decode_generated_tokens = 0;
        double prefill_seconds = 0.0;
        double decode_seconds = 0.0;
        double total_seconds = 0.0;
        bool hit_stop = false;
    };
    auto run_model = [&](const std::string& impl) -> ModelRun {
        ModelRun r;
        rocminfer::EngineOptions opts;
        opts.model_path = model_path;
        opts.linear_policy = policy_for(impl);
        opts.max_context = std::max(512, prompt_tokens + gen_tokens + 16);
        opts.prefill_chunk = std::min(128, opts.max_context);
        // Deterministic single-token decode: no speculative drafting.
        opts.lookup_draft_tokens = 0;
        opts.mtp_draft_tokens = 0;
        opts.on_checkpoint = [&r](const rocminfer::CheckpointSample& s) {
            r.samples.push_back(s);
        };
        rocminfer::Rdna2Engine engine(opts);
        r.public_tokens = static_cast<int>(engine.public_token_count());
        rocminfer::GenerationOptions go;
        go.max_new_tokens = gen_tokens;
        go.skip_text_decode = true;
        const auto res = engine.generate_tokens(prompt_ids, go);
        r.output_ids = res.output_token_ids;
        r.prefill_tokens = res.prefill_tokens;
        r.decode_tokens = res.decode_tokens;
        r.decode_generated_tokens = res.decode_generated_tokens;
        r.prefill_seconds = res.prefill_seconds;
        r.decode_seconds = res.decode_seconds;
        r.total_seconds = res.total_seconds;
        r.hit_stop = res.hit_stop;
        return r;
    };

    const ModelRun base = run_model(baseline);
    const ModelRun cand = run_model(candidate);
    const bool tokens_match = base.output_ids == cand.output_ids;

    // Align candidate checkpoints by (position, layer, name).
    auto sample_key = [](const rocminfer::CheckpointSample& s) {
        return std::to_string(s.position) + "|" + std::to_string(s.layer) + "|" + s.name;
    };
    std::map<std::string, const rocminfer::CheckpointSample*> cand_map;
    for (const auto& s : cand.samples) cand_map[sample_key(s)] = &s;

    json checkpoint_rows = json::array();
    bool found = false;
    json first = nullptr;
    const rocminfer::CheckpointSample* fail_base = nullptr;
    const rocminfer::CheckpointSample* fail_cand = nullptr;
    int fail_index = -1;
    int compared = 0;
    double overall_max_diff = 0.0;
    double overall_max_tol = 0.0;
    double overall_peak = 0.0;

    for (const auto& bs : base.samples) {
        const bool is_logits = bs.name == "logits";
        // Keep layer checkpoints from decode forwards and logits from both the
        // prefill head (position P-1, predicts token 0) and decode forwards.
        // Keep checkpoints from the prefill's last token (position P-1, whose
        // logits predict token 0) and every decode forward position >= P.
        // --decode-only skips the prefill boundary and compares decode forwards only.
        const int first_position = decode_only ? prompt_tokens : prompt_tokens - 1;
        if (bs.position < first_position) continue;
        const auto it = cand_map.find(sample_key(bs));
        const rocminfer::CheckpointSample* cs =
            it == cand_map.end() ? nullptr : it->second;
        const int n = (is_logits && base.public_tokens > 0)
                          ? std::min(bs.width, base.public_tokens)
                          : bs.width;
        bool width_mismatch = (cs == nullptr || cs->width != bs.width);
        double peak = 0.0, max_abs = 0.0, max_rel = 0.0;
        int first_bad = -1;
        if (!width_mismatch) {
            for (int i = 0; i < n; ++i) {
                const double bv = double(bs.values[static_cast<std::size_t>(i)]);
                const double cv = double(cs->values[static_cast<std::size_t>(i)]);
                peak = std::max(peak, std::fabs(bv));
                const double d = std::fabs(bv - cv);
                max_abs = std::max(max_abs, d);
                const double denom = std::max(std::fabs(bv), 1e-12);
                max_rel = std::max(max_rel, d / denom);
            }
        }
        const double tol = atol + rtol * peak;
        bool fail = width_mismatch || !(max_abs <= tol);
        if (fail && !width_mismatch) {
            for (int i = 0; i < n; ++i) {
                const double bv = double(bs.values[static_cast<std::size_t>(i)]);
                const double cv = double(cs->values[static_cast<std::size_t>(i)]);
                if (!std::isfinite(bv) || !std::isfinite(cv) ||
                    std::fabs(bv - cv) > tol) {
                    first_bad = i;
                    break;
                }
            }
            if (first_bad < 0) first_bad = 0;
        } else if (fail) {
            first_bad = 0;
        }

        json rec;
        rec["name"] = bs.name;
        rec["layer"] = bs.layer;
        rec["position"] = bs.position;
        rec["step"] = bs.position - prompt_tokens + 1;
        rec["width"] = n;
        rec["max_abs"] = max_abs;
        rec["max_rel"] = max_rel;
        rec["peak"] = peak;
        rec["tolerance"] = tol;
        const bool is_downstream = found;
        std::string status;
        if (found) {
            status = "DOWNSTREAM_INVALID";
        } else if (fail) {
            status = "FAIL";
            found = true;
            fail_base = &bs;
            fail_cand = cs;
            fail_index = first_bad;
            double bv = 0.0, cv = 0.0;
            if (!width_mismatch && first_bad >= 0 && first_bad < n) {
                bv = double(bs.values[static_cast<std::size_t>(first_bad)]);
                cv = double(cs->values[static_cast<std::size_t>(first_bad)]);
            }
            first = {
                {"found", true},
                {"checkpoint", bs.name},
                {"tensor", bs.name},
                {"layer", bs.layer},
                {"step", bs.position - prompt_tokens + 1},
                {"position", bs.position},
                {"index", first_bad},
                {"width", n},
                {"baseline_value", bv},
                {"candidate_value", cv},
                {"abs_diff", std::fabs(bv - cv)},
                {"max_abs", max_abs},
                {"max_rel", max_rel},
                {"peak", peak},
                {"tolerance", tol},
                {"reason", width_mismatch ? "width_or_missing_checkpoint"
                                           : "value_exceeded_tolerance"},
            };
        } else {
            status = "PASS";
        }
        rec["status"] = status;
        if (fail) rec["first_diff_index"] = first_bad;
        checkpoint_rows.push_back(rec);
        ++compared;
        if (!is_downstream) {
            overall_max_diff = std::max(overall_max_diff, max_abs);
            overall_max_tol = std::max(overall_max_tol, tol);
            overall_peak = std::max(overall_peak, peak);
        }
    }

    // A token mismatch with all checkpoints inside tolerance (near-tie argmax)
    // is still a divergence: the token checkpoint fails.
    if (!found && !tokens_match) {
        int s = 0;
        const int m = static_cast<int>(std::min(base.output_ids.size(),
                                                 cand.output_ids.size()));
        while (s < m && base.output_ids[static_cast<std::size_t>(s)] ==
                             cand.output_ids[static_cast<std::size_t>(s)])
            ++s;
        const int bv = s < static_cast<int>(base.output_ids.size())
                            ? base.output_ids[static_cast<std::size_t>(s)]
                            : -1;
        const int cv = s < static_cast<int>(cand.output_ids.size())
                            ? cand.output_ids[static_cast<std::size_t>(s)]
                            : -1;
        found = true;
        first = {
            {"found", true},
            {"checkpoint", "token"},
            {"tensor", "output_token_ids"},
            {"layer", -1},
            {"step", s},
            {"position", prompt_tokens - 1 + s},
            {"index", s},
            {"width", std::max(base.output_ids.size(), cand.output_ids.size())},
            {"baseline_value", bv},
            {"candidate_value", cv},
            {"abs_diff", std::abs(bv - cv)},
            {"max_abs", std::abs(bv - cv)},
            {"max_rel", 0.0},
            {"peak", std::fabs(double(bv))},
            {"tolerance", 0.0},
            {"reason", "token_mismatch"},
        };
    }

    const std::string stem = model_path.stem().string();
    const std::string case_id = "E.model." + stem + ".p" + std::to_string(prompt_tokens) +
                                 "g" + std::to_string(gen_tokens) + ".warm.t1";
    const std::string replay_cmd =
        "rocminfer_harness divergence --model \"" + model_path.generic_string() +
        "\" --baseline " + baseline + " --candidate " + candidate + " --prompt-tokens " +
        std::to_string(prompt_tokens) + " --gen-tokens " + std::to_string(gen_tokens) +
        " --atol " + std::to_string(atol) + " --rtol " + std::to_string(rtol) +
        (decode_only ? " --decode-only" : "") +
        " --out \"" + out_dir.generic_string() + "\"";

    // Capture failing-op inputs and emit a replay command (R15 steps 4 and 6).
    if (found && fail_base != nullptr) {
        std::vector<int> prefix;
        const int step = fail_base->position - prompt_tokens + 1;
        for (int i = 0; i < std::min(step, static_cast<int>(base.output_ids.size())); ++i)
            prefix.push_back(base.output_ids[static_cast<std::size_t>(i)]);
        json inputs = {
            {"schema_version", kSchemaVersion},
            {"model", model_path.generic_string()},
            {"baseline_impl", baseline},
            {"candidate_impl", candidate},
            {"prompt_token_ids", prompt_ids},
            {"generated_prefix_token_ids", prefix},
            {"baseline_token_ids", base.output_ids},
            {"candidate_token_ids", cand.output_ids},
            {"checkpoint", fail_base->name},
            {"layer", fail_base->layer},
            {"position", fail_base->position},
            {"step", step},
            {"width", fail_base->width},
            {"first_diff_index", fail_index},
            {"tolerance", {{"mode", "abs_rel"}, {"atol", atol}, {"rtol", rtol}}},
            {"replay_command", replay_cmd},
        };
        if (fail_cand != nullptr && fail_cand->width == fail_base->width) {
            auto write_f32 = [&](const fs::path& path, const std::vector<float>& vals) {
                write_file(path, std::string(reinterpret_cast<const char*>(vals.data()),
                                              vals.size() * sizeof(float)));
            };
            write_f32(out_dir / "checkpoint_baseline.f32", fail_base->values);
            write_f32(out_dir / "checkpoint_candidate.f32", fail_cand->values);
            inputs["checkpoint_baseline_file"] = "checkpoint_baseline.f32";
            inputs["checkpoint_candidate_file"] = "checkpoint_candidate.f32";
        }
        write_file(out_dir / "inputs.json", inputs.dump(2) + "\n");
        write_file(out_dir / "replay.cmd", replay_cmd + "\r\n");
        write_file(out_dir / "replay.sh",
                   "#!/bin/sh\n" + replay_cmd + "\n");
        if (!first.is_null()) first["replay_command"] = replay_cmd;
    }

    const Verdict verdict = found ? Verdict::FAIL : Verdict::PASS;
    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = case_id;
    report["impl"] = candidate;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["env_file"] = env_path.generic_string();
    report["calibration_file"] = cal_path.generic_string();
    report["verdict"] = verdict_name(verdict);
    report["next_actions"] = json::array();

    const double base_prefill_tps = base.prefill_seconds > 0
        ? double(base.prefill_tokens) / base.prefill_seconds : 0.0;
    const double cand_prefill_tps = cand.prefill_seconds > 0
        ? double(cand.prefill_tokens) / cand.prefill_seconds : 0.0;
    const double base_decode_tps = base.decode_seconds > 0
        ? double(base.decode_generated_tokens) / base.decode_seconds : 0.0;
    const double cand_decode_tps = cand.decode_seconds > 0
        ? double(cand.decode_generated_tokens) / cand.decode_seconds : 0.0;
    report["verify"] = {
        {"pass", !found},
        {"max_diff", overall_max_diff},
        {"peak", overall_peak},
        {"tolerance", {{"mode", "abs_rel"}, {"atol", atol}, {"rtol", rtol},
                        {"max", overall_max_tol}}},
        {"reference", "baseline_checkpoints_f64"},
        {"checksum", [&]() {
             std::string ids_bytes;
             if (!base.output_ids.empty())
                 ids_bytes.assign(reinterpret_cast<const char*>(base.output_ids.data()),
                                   base.output_ids.size() * sizeof(int));
             return sha256_hex(ids_bytes.data(), ids_bytes.size());
         }()},
    };
    report["perf"] = {
        {"median_ns", base.prefill_seconds * 1e9 / std::max(1, base.prefill_tokens)},
        {"min_ns", base.prefill_seconds * 1e9 / std::max(1, base.prefill_tokens)},
        {"p95_ns", base.prefill_seconds * 1e9 / std::max(1, base.prefill_tokens)},
        {"mean_ns", base.prefill_seconds * 1e9 / std::max(1, base.prefill_tokens)},
        {"mad_ns", 0.0},
        {"stddev_ns", 0.0},
        {"cv_pct", 0.0},
        {"ci95_ns", {base.prefill_seconds * 1e9 / std::max(1, base.prefill_tokens),
                      base.prefill_seconds * 1e9 / std::max(1, base.prefill_tokens)}},
        {"runs", 1},
        {"warmup", 0},
        {"throughput", {{"prefill_tps", cand_prefill_tps},
                         {"decode_tps", cand_decode_tps},
                         {"tops", 0.0},
                         {"gbps", 0.0}}},
        {"bytes", 0},
        {"bytes_in", 0},
        {"bytes_out", 0},
        {"calls", 1},
        {"threads", 1},
        {"cache_mode", "warm"},
        {"samples_ns", json::array()},
    };
    report["divergence"] = {
        {"model", model_path.generic_string()},
        {"baseline_impl", baseline},
        {"candidate_impl", candidate},
        {"prompt_tokens", prompt_tokens},
        {"gen_tokens", gen_tokens},
        {"decode_only", decode_only},
        {"prompt_token_ids", prompt_ids},
        {"baseline_token_ids", base.output_ids},
        {"candidate_token_ids", cand.output_ids},
        {"tokens_match", tokens_match},
        {"public_token_count", base.public_tokens},
        {"checkpoints_compared", compared},
        {"checkpoints_total_baseline", base.samples.size()},
        {"checkpoints_total_candidate", cand.samples.size()},
        {"tolerance", {{"mode", "abs_rel"}, {"atol", atol}, {"rtol", rtol}}},
        {"first_divergence", first},
        {"baseline_prefill_tps", base_prefill_tps},
        {"baseline_decode_tps", base_decode_tps},
        {"candidate_prefill_tps", cand_prefill_tps},
        {"candidate_decode_tps", cand_decode_tps},
        {"checkpoints", checkpoint_rows},
    };

    write_file(out_dir / "case.json",
               (json{{"schema_version", kSchemaVersion},
                     {"id", case_id},
                     {"stage", "E"},
                     {"component", "model"},
                     {"model", model_path.generic_string()},
                     {"prompt_tokens", prompt_tokens},
                     {"gen_tokens", gen_tokens},
                     {"baseline_impl", baseline},
                     {"candidate_impl", candidate},
                     {"tolerance", {{"mode", "abs_rel"}, {"atol", atol}, {"rtol", rtol}}},
                     {"checkpoints_required",
                      {"rmsnorm", "q", "k", "v", "rope_q", "rope_k", "kv_store_k",
                       "kv_store_v", "attention", "o_proj", "ffn_norm", "ffn", "logits"}}})
                    .dump(2) + "\n");

    json jrec;
    jrec["schema_version"] = kSchemaVersion;
    jrec["name"] = "J-DIVERGENCE";
    jrec["stage"] = "E";
    jrec["component"] = "model";
    jrec["impl"] = candidate;
    jrec["case"] = case_id;
    jrec["bytes_in"] = 0;
    jrec["bytes_out"] = 0;
    jrec["calls"] = compared;
    jrec["ns"] = base.prefill_seconds * 1e9;
    jrec["checksum"] = report["verify"]["checksum"];
    jrec["aux"] = {
        {"baseline_impl", baseline},
        {"candidate_impl", candidate},
        {"tokens_match", tokens_match},
        {"checkpoints_compared", compared},
        {"first_divergence", first},
    };
    write_jtag(out_dir / "jtag.jsonl", {jrec});

    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));

    hs.out("[harness] divergence model=" + model_path.filename().string() +
           " baseline=" + baseline + " candidate=" + candidate +
           " verdict=" + verdict_name(verdict) +
           " exit=" + std::to_string(verdict_exit(verdict)));
    if (found && !first.is_null()) {
        hs.out("divergence: checkpoints_compared=" + std::to_string(compared) +
               " first step=" + std::to_string(first.value("step", -1)) +
               " position=" + std::to_string(first.value("position", -1)) +
               " checkpoint=" + first.value("checkpoint", std::string()) +
               " layer=" + std::to_string(first.value("layer", -1)) +
               " index=" + std::to_string(first.value("index", -1)) +
               " baseline=" + std::to_string(first.value("baseline_value", 0.0)) +
               " candidate=" + std::to_string(first.value("candidate_value", 0.0)) +
               " abs_diff=" + std::to_string(first.value("abs_diff", 0.0)) +
               " tolerance=" + std::to_string(first.value("tolerance", 0.0)) +
               " downstream=DOWNSTREAM_INVALID");
        hs.out("replay: " + replay_cmd);
    } else {
        hs.out("divergence: checkpoints_compared=" + std::to_string(compared) +
               " tokens_match=1 first=none max_diff=" +
               std::to_string(overall_max_diff));
    }
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(verdict);
}

struct HostCompareResult {
    bool pass = false;
    bool bit_exact = false;
    double max_diff = 0.0;
    double peak = 0.0;
    double tolerance = 0.0;
};

HostCompareResult compare_host_outputs(const std::vector<float>& ref,
                                        const std::vector<float>& got, double atol,
                                        double rtol, bool exact) {
    HostCompareResult r;
    if (ref.size() != got.size()) return r;
    double max_abs = 0.0, peak = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        peak = std::max(peak, std::fabs(double(ref[i])));
        max_abs = std::max(max_abs, std::fabs(double(ref[i]) - double(got[i])));
    }
    r.max_diff = max_abs;
    r.peak = peak;
    r.tolerance = atol + rtol * peak;
    r.bit_exact = ref.empty() ||
                   std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
    r.pass = exact ? r.bit_exact : (std::isfinite(max_abs) && max_abs <= r.tolerance);
    return r;
}

void write_binary(const fs::path& path, const std::string& bytes) {
    write_file(path, bytes);
}

std::string load_capsule_input(const fs::path& capsule, const json& manifest,
                                const std::string& rel) {
    const fs::path p = capsule / rel;
    if (!fs::exists(p)) throw std::runtime_error("capsule input missing: " + p.generic_string());
    const std::string bytes = read_file(p);
    if (manifest.contains("files") && manifest["files"].is_object() &&
        manifest["files"].contains(rel)) {
        const json& f = manifest["files"][rel];
        const std::string want = f.value("sha256", std::string());
        const std::string got = sha256_hex(bytes.data(), bytes.size());
        if (!want.empty() && got != want)
            throw std::runtime_error("capsule file hash mismatch: " + rel);
    }
    return bytes;
}

// Replay capsule capture (HARNESS_SPEC R16): saves exact stage-C input buffers,
// reference and candidate outputs, descriptors and a replay command.
std::string sha256_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    Sha256 h;
    std::vector<char> buf(1u << 20);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = f.gcount();
        if (n > 0) h.update(buf.data(), static_cast<std::size_t>(n));
    }
    return h.hex();
}

std::string token_ids_checksum(const std::vector<int>& ids) {
    std::string bytes;
    if (!ids.empty())
        bytes.assign(reinterpret_cast<const char*>(ids.data()),
                     ids.size() * sizeof(int));
    return sha256_hex(bytes.data(), bytes.size());
}

struct ModelRunCapture {
    std::vector<int> output_ids;
    int public_tokens = 0;
    int prefill_tokens = 0;
    int decode_tokens = 0;
    int decode_generated_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    double total_seconds = 0.0;
    bool hit_stop = false;
    int logits_width = 0;
    std::vector<int> logits_positions;
    std::vector<float> logits_values;  // [logits_positions.size()][logits_width]
};

// Model-level replay capsule helpers -------------------------------------------------
struct ModelCapsuleRun {
    ModelRunCapture cap;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
};

ModelCapsuleRun run_model_capsule_impl(const fs::path& model_path, const std::string& impl,
                                        const std::vector<int>& prompt_ids, int gen_tokens) {
    ModelCapsuleRun out;
    rocminfer::EngineOptions opts;
    opts.model_path = model_path;
    opts.linear_policy =
        impl == "a8" ? rocminfer::LinearPolicy::AllowA8 : rocminfer::LinearPolicy::A16Only;
    opts.max_context = std::max(512, static_cast<int>(prompt_ids.size()) + gen_tokens + 16);
    opts.prefill_chunk = std::min(128, opts.max_context);
    opts.lookup_draft_tokens = 0;
    opts.mtp_draft_tokens = 0;
    opts.on_checkpoint = [&out](const rocminfer::CheckpointSample& s) {
        if (s.name != "logits") return;
        int width = s.width;
        if (out.cap.public_tokens > 0) width = std::min(width, out.cap.public_tokens);
        if (width <= 0 || static_cast<int>(s.values.size()) < width) return;
        if (out.cap.logits_width == 0) out.cap.logits_width = width;
        if (width != out.cap.logits_width) return;
        out.cap.logits_positions.push_back(s.position);
        out.cap.logits_values.insert(out.cap.logits_values.end(), s.values.begin(),
                                      s.values.begin() + width);
    };
    rocminfer::Rdna2Engine engine(opts);
    out.cap.public_tokens = static_cast<int>(engine.public_token_count());
    rocminfer::GenerationOptions go;
    go.max_new_tokens = gen_tokens;
    go.skip_text_decode = true;
    const auto res = engine.generate_tokens(prompt_ids, go);
    out.cap.output_ids = res.output_token_ids;
    out.cap.prefill_tokens = res.prefill_tokens;
    out.cap.decode_tokens = res.decode_tokens;
    out.cap.decode_generated_tokens = res.decode_generated_tokens;
    out.cap.prefill_seconds = res.prefill_seconds;
    out.cap.decode_seconds = res.decode_seconds;
    out.cap.total_seconds = res.total_seconds;
    out.cap.hit_stop = res.hit_stop;
    out.prefill_tps = res.prefill_seconds > 0
                           ? double(res.prefill_tokens) / res.prefill_seconds
                           : 0.0;
    out.decode_tps = res.decode_seconds > 0
                          ? double(res.decode_generated_tokens) / res.decode_seconds
                          : 0.0;
    return out;
}

int cmd_capture_model(HarnessState& hs, const Args& a) {
    const std::string model = a.get("--model");
    const fs::path model_path(model);
    if (!fs::exists(model_path)) {
        hs.err("error: model not found: " + model);
        return 4;
    }
    std::string impl = a.get("--impl", "a16");
    for (const auto& sw : split_csv(a.get("--swap"))) {
        const auto eq = sw.find('=');
        if (eq == std::string::npos) continue;
        if (sw.substr(0, eq) == "C.matmul") impl = sw.substr(eq + 1);
    }
    const std::string ref_impl = a.get("--reference-impl", a.get("--baseline", impl));
    auto valid_impl = [](const std::string& s) {
        return s == "a8" || s == "a16" || s == "default";
    };
    if (!valid_impl(impl)) {
        hs.err("error: unsupported impl '" + impl + "' (expected a8|a16|default)");
        return 5;
    }
    if (!valid_impl(ref_impl)) {
        hs.err("error: unsupported reference impl '" + ref_impl + "' (expected a8|a16|default)");
        return 5;
    }
    const int prompt_tokens = std::max(1, a.get_int("--prompt-tokens", 16));
    const int gen_tokens = std::max(1, a.get_int("--gen-tokens", 4));
    fs::create_directories(hs.state_dir);
    const fs::path capsule = a.has("--out")
        ? fs::path(a.get("--out"))
        : hs.state_dir /
              (timestamp_compact() + "_capsule_" + model_path.stem().string());
    fs::create_directories(capsule / "inputs");
    fs::create_directories(capsule / "initial_state");
    fs::create_directories(capsule / "reference_outputs");
    fs::create_directories(capsule / "candidate_outputs");

    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    const json env_base = env_to_json(hs.device.facts(), hs.machine_id,
                                       cal_path.generic_string());
    write_file(env_path, env_base.dump(2) + "\n");

    std::vector<int> prompt_ids;
    for (int i = 0; i < prompt_tokens; ++i) prompt_ids.push_back(1 + (i % 64));
    const std::string model_sha = sha256_file(model_path);
    const ModelCapsuleRun ref =
        run_model_capsule_impl(model_path, ref_impl, prompt_ids, gen_tokens);
    const ModelCapsuleRun cand =
        run_model_capsule_impl(model_path, impl, prompt_ids, gen_tokens);
    const bool tokens_match = ref.cap.output_ids == cand.cap.output_ids;
    const std::string original_verdict =
        verdict_name(tokens_match ? Verdict::PASS : Verdict::FAIL);

    int logits_compared = 0;
    double logits_max_diff = 0.0;
    double logits_peak = 0.0;
    bool logits_positions_match =
        ref.cap.logits_positions == cand.cap.logits_positions;
    bool logits_bit_exact = logits_positions_match &&
                              ref.cap.logits_width == cand.cap.logits_width;
    const int lwidth = std::min(ref.cap.logits_width, cand.cap.logits_width);
    if (logits_positions_match && ref.cap.logits_width == cand.cap.logits_width &&
        lwidth > 0) {
        const std::size_t steps = ref.cap.logits_positions.size();
        for (std::size_t p = 0; p < steps; ++p) {
            const float* rb = ref.cap.logits_values.data() + p * std::size_t(lwidth);
            const float* cb = cand.cap.logits_values.data() + p * std::size_t(lwidth);
            if (std::memcmp(rb, cb, std::size_t(lwidth) * sizeof(float)) != 0)
                logits_bit_exact = false;
            for (int j = 0; j < lwidth; ++j) {
                logits_peak = std::max(logits_peak, std::fabs(double(rb[j])));
                logits_max_diff =
                    std::max(logits_max_diff, std::fabs(double(rb[j]) - double(cb[j])));
            }
            ++logits_compared;
        }
    } else {
        logits_bit_exact = false;
    }

    const std::string stem = model_path.stem().string();
    const std::string case_id = "E.model." + stem + ".p" + std::to_string(prompt_tokens) +
                                 "g" + std::to_string(gen_tokens) + ".warm.t1";
    json files = json::object();
    auto put = [&](const std::string& rel, const std::string& bytes) {
        write_file(capsule / rel, bytes);
        files[rel] = {{"bytes", bytes.size()},
                       {"sha256", sha256_hex(bytes.data(), bytes.size())}};
    };
    auto ids_json = [](const std::vector<int>& ids) {
        return json({{"schema_version", kSchemaVersion}, {"output_token_ids", ids}})
                   .dump(2) +
               "\n";
    };
    put("inputs/prompt_token_ids.json",
        json({{"schema_version", kSchemaVersion},
              {"prompt_token_ids", prompt_ids},
              {"gen_tokens", gen_tokens}})
                .dump(2) +
            "\n");
    put("reference_outputs/output_token_ids.json", ids_json(ref.cap.output_ids));
    put("candidate_outputs/output_token_ids.json", ids_json(cand.cap.output_ids));
    auto logits_meta = [&](const ModelRunCapture& cap) {
        return json({{"schema_version", kSchemaVersion},
                      {"positions", cap.logits_positions},
                      {"width", cap.logits_width},
                      {"steps", cap.logits_positions.size()},
                      {"file", "logits.f32"}})
                   .dump(2) +
               "\n";
    };
    put("reference_outputs/logits.json", logits_meta(ref.cap));
    put("reference_outputs/logits.f32",
        ref.cap.logits_values.empty()
            ? std::string()
            : bytes_of(ref.cap.logits_values.data(),
                        ref.cap.logits_values.size() * sizeof(float)));
    put("candidate_outputs/logits.json", logits_meta(cand.cap));
    put("candidate_outputs/logits.f32",
        cand.cap.logits_values.empty()
            ? std::string()
            : bytes_of(cand.cap.logits_values.data(),
                        cand.cap.logits_values.size() * sizeof(float)));

    json case_j;
    case_j["schema_version"] = kSchemaVersion;
    case_j["id"] = case_id;
    case_j["stage"] = "E";
    case_j["component"] = "model";
    case_j["model_sha256"] = model_sha;
    case_j["prompt_tokens"] = prompt_tokens;
    case_j["gen_tokens"] = gen_tokens;
    case_j["threads"] = 1;
    case_j["seed"] = 12345;
    case_j["cache_mode"] = "warm";
    case_j["layout"] = "contiguous";
    case_j["reference"] = "baseline_token_ids";
    case_j["tolerance"] = {{"mode", "token_equal"}};
    case_j["runs"] = {{"warmup", 0}, {"measure", 1}};
    case_j["prompt_token_ids_file"] = "inputs/prompt_token_ids.json";
    put("case.json", case_j.dump(2) + "\n");

    json env_capsule = env_base;
    env_capsule["model_path"] = model_path.generic_string();
    put("environment.json", env_capsule.dump(2) + "\n");
    put("initial_state/state.json",
        json({{"schema_version", kSchemaVersion},
              {"kv_state", "reset_state() before prefill; no KV carried in"},
              {"rng_state", "greedy temperature=0; deterministic"},
              {"reset_before_run", true}})
                .dump(2) +
            "\n");

    json desc;
    desc["schema_version"] = kSchemaVersion;
    desc["case_id"] = case_id;
    desc["model_sha256"] = model_sha;
    desc["tensors"] = {
        {{"name", "input.prompt_token_ids"},
         {"file", "inputs/prompt_token_ids.json"},
         {"dtype", "int32"},
         {"shape", {prompt_tokens}}},
        {{"name", "reference_outputs.output_token_ids"},
         {"file", "reference_outputs/output_token_ids.json"},
         {"dtype", "int32"},
         {"shape", {static_cast<int>(ref.cap.output_ids.size())}}},
        {{"name", "reference_outputs.logits"},
         {"file", "reference_outputs/logits.f32"},
         {"dtype", "f32"},
         {"shape", {static_cast<int>(ref.cap.logits_positions.size()),
                     ref.cap.logits_width}}},
        {{"name", "candidate_outputs.output_token_ids"},
         {"file", "candidate_outputs/output_token_ids.json"},
         {"dtype", "int32"},
         {"shape", {static_cast<int>(cand.cap.output_ids.size())}}},
        {{"name", "candidate_outputs.logits"},
         {"file", "candidate_outputs/logits.f32"},
         {"dtype", "f32"},
         {"shape", {static_cast<int>(cand.cap.logits_positions.size()),
                     cand.cap.logits_width}}},
    };
    put("tensor_descriptors.json", desc.dump(2) + "\n");

    json graph;
    graph["schema_version"] = kSchemaVersion;
    graph["case_id"] = case_id;
    graph["nodes"] = {
        {{"id", "input.prompt"}, {"kind", "input"}, {"shape", {prompt_tokens}}},
        {{"id", "stage.load"}, {"kind", "stage"}, {"stage", "A"}, {"component", "load_plan_bind"}},
        {{"id", "stage.quant"}, {"kind", "stage"}, {"stage", "B"}, {"component", "quant_dequant"}},
        {{"id", "stage.compute"}, {"kind", "stage"}, {"stage", "C"}, {"component", "matmul"}},
        {{"id", "stage.runtime"}, {"kind", "stage"}, {"stage", "D"}, {"component", "engine"}},
        {{"id", "op.prefill"}, {"kind", "op"}, {"component", "prefill"}, {"impl", impl}},
        {{"id", "op.decode"}, {"kind", "op"}, {"component", "decode"}, {"impl", impl}},
        {{"id", "output.token_ids"}, {"kind", "output"}, {"shape", {gen_tokens}}},
    };
    graph["edges"] = {
        {{"from", "input.prompt"}, {"to", "stage.load"}},
        {{"from", "stage.load"}, {"to", "stage.quant"}},
        {{"from", "stage.quant"}, {"to", "stage.compute"}},
        {{"from", "stage.compute"}, {"to", "stage.runtime"}},
        {{"from", "stage.runtime"}, {"to", "op.prefill"}},
        {{"from", "op.prefill"}, {"to", "op.decode"}},
        {{"from", "op.decode"}, {"to", "output.token_ids"}},
    };
    graph["checkpoint_order"] = {"rmsnorm", "q", "k", "v", "rope_q", "rope_k",
                                  "kv_store_k", "kv_store_v", "gdn_qkv", "gdn",
                                  "attention", "o_proj", "ffn_norm", "ffn", "logits"};
    put("execution_graph.json", graph.dump(2) + "\n");

    put("resolved_config.json",
        json({{"schema_version", kSchemaVersion},
              {"case_id", case_id},
              {"impl", impl},
              {"reference_impl", ref_impl},
              {"linear_policy", impl == "a8" ? "AllowA8" : "A16Only"},
              {"max_context", std::max(512, prompt_tokens + gen_tokens + 16)},
              {"prefill_chunk", std::min(128, std::max(512, prompt_tokens + gen_tokens + 16))},
              {"temperature", 0.0},
              {"lookup_draft_tokens", 0},
              {"mtp_draft_tokens", 0},
              {"threads", 1},
              {"tolerance", {{"mode", "token_equal"}}}})
                .dump(2) +
            "\n");

    {
        json tr;
        tr["schema_version"] = kSchemaVersion;
        tr["name"] = "J-CAPTURE";
        tr["stage"] = "E";
        tr["component"] = "model";
        tr["impl"] = impl;
        tr["case"] = case_id;
        tr["bytes_in"] = 0;
        tr["bytes_out"] = 0;
        tr["calls"] = 1;
        tr["ns"] = (ref.cap.prefill_seconds + ref.cap.decode_seconds) * 1e9;
        tr["checksum"] = "sha256:" + token_ids_checksum(cand.cap.output_ids);
        tr["aux"] = {{"capsule_kind", "model"},
                      {"model_sha256", model_sha},
                      {"reference_impl", ref_impl},
                      {"prompt_tokens", prompt_tokens},
                      {"gen_tokens", gen_tokens},
                      {"tokens_match", tokens_match},
                      {"logits_compared", logits_compared},
                      {"logits_bit_exact", logits_bit_exact},
                      {"reference_prefill_tps", ref.prefill_tps},
                      {"reference_decode_tps", ref.decode_tps},
                      {"candidate_prefill_tps", cand.prefill_tps},
                      {"candidate_decode_tps", cand.decode_tps}};
        write_jtag(capsule / "trace.jsonl", {tr});
        const std::string tb = read_file(capsule / "trace.jsonl");
        files["trace.jsonl"] = {{"bytes", tb.size()},
                                 {"sha256", sha256_hex(tb.data(), tb.size())}};
    }

    const std::string replay_cmd =
        "rocminfer_harness replay --capsule \"" + capsule.generic_string() +
        "\" --impl " + impl + " --reference stored";
    put("reproduce.cmd", replay_cmd + "\r\n");
    put("reproduce.sh", "#!/bin/sh\n" + replay_cmd + "\n");
    json manifest;
    manifest["schema_version"] = kSchemaVersion;
    manifest["type"] = "replay_capsule";
    manifest["capsule_kind"] = "model";
    manifest["capsule_version"] = "1";
    manifest["created_utc"] = timestamp_utc();
    manifest["machine_id"] = hs.machine_id;
    manifest["case_id"] = case_id;
    manifest["model_sha256"] = model_sha;
    manifest["impl"] = impl;
    manifest["reference_impl"] = ref_impl;
    manifest["original_verdict"] = original_verdict;
    manifest["tokens_match"] = tokens_match;
    manifest["logits_compared"] = logits_compared;
    manifest["logits_bit_exact"] = logits_bit_exact;
    manifest["checkpoint_order"] = {"rmsnorm", "q", "k", "v", "rope_q", "rope_k",
                                     "kv_store_k", "kv_store_v", "gdn_qkv", "gdn",
                                     "attention", "o_proj", "ffn_norm", "ffn", "logits"};
    manifest["replay_command"] = replay_cmd;
    manifest["files"] = files;
    write_file(capsule / "manifest.json", manifest.dump(2) + "\n");

    const Verdict verdict = tokens_match ? Verdict::PASS : Verdict::FAIL;
    hs.out("[harness] capture case=" + case_id + " kind=model impl=" + impl +
           " reference_impl=" + ref_impl + " verdict=" + verdict_name(verdict) +
           " exit=" + std::to_string(verdict_exit(verdict)));
    hs.out("capture: model_sha256=" + model_sha +
           " prompt_tokens=" + std::to_string(prompt_tokens) +
           " gen_tokens=" + std::to_string(gen_tokens) +
           " tokens_match=" + (tokens_match ? "1" : "0") +
           " logits_compared=" + std::to_string(logits_compared) +
           " logits_bit_exact=" + (logits_bit_exact ? "1" : "0"));
    hs.out("capture_tps: reference_prefill=" + std::to_string(ref.prefill_tps) +
           " reference_decode=" + std::to_string(ref.decode_tps) +
           " candidate_prefill=" + std::to_string(cand.prefill_tps) +
           " candidate_decode=" + std::to_string(cand.decode_tps));
    hs.out("replay: " + replay_cmd);
    hs.out("capsule: " + capsule.generic_string());
    return verdict_exit(verdict);
}

int replay_model_capsule(HarnessState& hs, const Args& a, const fs::path& capsule,
                          const json& manifest) {
    std::string impl = a.get("--impl", manifest.value("impl", std::string("a16")));
    const std::string ref_impl =
        manifest.value("reference_impl", manifest.value("impl", std::string("a16")));
    auto valid_impl = [](const std::string& s) {
        return s == "a8" || s == "a16" || s == "default";
    };
    if (!valid_impl(impl)) {
        hs.err("error: unsupported impl '" + impl + "' (expected a8|a16|default)");
        return 5;
    }
    const std::string reference_mode = a.get("--reference", "stored");
    if (reference_mode != "stored" && reference_mode != "oracle") {
        hs.err("error: --reference must be stored or oracle");
        return 2;
    }
    const bool exact = a.has("--exact");
    std::string model = a.get("--model");
    if (model.empty() && fs::exists(capsule / "environment.json")) {
        try {
            model = load_json(capsule / "environment.json").value("model_path", std::string());
        } catch (...) {
        }
    }
    if (model.empty()) {
        hs.err("error: model path not recorded in capsule; pass --model <path>");
        return verdict_exit(Verdict::LOAD_FAIL);
    }
    const fs::path model_path(model);
    if (!fs::exists(model_path)) {
        hs.err("error: model not found: " + model);
        return verdict_exit(Verdict::LOAD_FAIL);
    }
    const std::string model_sha = sha256_file(model_path);
    const std::string expected_sha = manifest.value("model_sha256", std::string());
    if (!expected_sha.empty() && model_sha != expected_sha) {
        hs.err("error: model_sha256 mismatch: expected " + expected_sha + " got " +
               model_sha);
        return verdict_exit(Verdict::ENVIRONMENT_MISMATCH);
    }
    json prompt_j;
    try {
        prompt_j = load_json(capsule / "inputs" / "prompt_token_ids.json");
    } catch (const std::exception& e) {
        hs.err(std::string("error: cannot read capsule prompt: ") + e.what());
        return verdict_exit(Verdict::LOAD_FAIL);
    }
    std::vector<int> prompt_ids;
    if (prompt_j.contains("prompt_token_ids") && prompt_j["prompt_token_ids"].is_array())
        for (const auto& v : prompt_j["prompt_token_ids"]) prompt_ids.push_back(v.get<int>());
    const int gen_tokens = prompt_j.value("gen_tokens", manifest.value("gen_tokens", 4));
    if (prompt_ids.empty()) {
        hs.err("error: capsule prompt_token_ids is empty");
        return verdict_exit(Verdict::LOAD_FAIL);
    }
    const std::string original_verdict = manifest.value("original_verdict", std::string());
    const fs::path out_dir = a.has("--out")
        ? fs::path(a.get("--out"))
        : capsule / ("replay_" + impl + (exact ? "_exact" : ""));
    fs::create_directories(out_dir);
    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                      cal_path.generic_string()).dump(2) + "\n");

    std::vector<int> expected_ids;
    int expected_width = 0;
    std::vector<int> expected_positions;
    std::vector<float> expected_logits;
    if (reference_mode == "stored") {
        try {
            const json ids_j = load_json(capsule / "reference_outputs" / "output_token_ids.json");
            for (const auto& v : ids_j.value("output_token_ids", json::array()))
                expected_ids.push_back(v.get<int>());
            if (fs::exists(capsule / "reference_outputs" / "logits.json") &&
                fs::exists(capsule / "reference_outputs" / "logits.f32")) {
                const json lm = load_json(capsule / "reference_outputs" / "logits.json");
                expected_width = lm.value("width", 0);
                for (const auto& v : lm.value("positions", json::array()))
                    expected_positions.push_back(v.get<int>());
                expected_logits =
                    parse_f32(read_file(capsule / "reference_outputs" / "logits.f32"));
            }
        } catch (const std::exception& e) {
            hs.err(std::string("error: cannot read stored reference outputs: ") + e.what());
            return verdict_exit(Verdict::LOAD_FAIL);
        }
    } else {
        const ModelCapsuleRun ref =
            run_model_capsule_impl(model_path, ref_impl, prompt_ids, gen_tokens);
        expected_ids = ref.cap.output_ids;
        expected_width = ref.cap.logits_width;
        expected_positions = ref.cap.logits_positions;
        expected_logits = ref.cap.logits_values;
    }

    const ModelCapsuleRun cand =
        run_model_capsule_impl(model_path, impl, prompt_ids, gen_tokens);
    const bool tokens_match = cand.cap.output_ids == expected_ids;
    bool bit_exact = tokens_match;
    int logits_compared = 0;
    double max_diff = 0.0, peak = 0.0, tolerance = 0.0;
    bool logits_positions_match = expected_positions == cand.cap.logits_positions;
    const int lwidth = std::min(expected_width, cand.cap.logits_width);
    if (!expected_logits.empty() && !cand.cap.logits_values.empty() &&
        logits_positions_match && lwidth > 0 &&
        expected_logits.size() ==
            expected_positions.size() * static_cast<std::size_t>(expected_width) &&
        cand.cap.logits_values.size() ==
            cand.cap.logits_positions.size() * static_cast<std::size_t>(cand.cap.logits_width)) {
        for (std::size_t p = 0; p < expected_positions.size(); ++p) {
            const float* rb = expected_logits.data() + p * std::size_t(expected_width);
            const float* cb = cand.cap.logits_values.data() +
                               p * std::size_t(cand.cap.logits_width);
            if (std::memcmp(rb, cb, std::size_t(lwidth) * sizeof(float)) != 0)
                bit_exact = false;
            for (int j = 0; j < lwidth; ++j) {
                peak = std::max(peak, std::fabs(double(rb[j])));
                max_diff = std::max(max_diff, std::fabs(double(rb[j]) - double(cb[j])));
            }
            ++logits_compared;
        }
        tolerance = 1e-5 + 1e-5 * peak;
    } else {
        bit_exact = false;
    }
    bool pass = tokens_match;
    if (exact) pass = bit_exact;
    const Verdict base_verdict = pass ? Verdict::PASS : Verdict::FAIL;
    const bool reproduced =
        original_verdict.empty() || verdict_name(base_verdict) == original_verdict;
    const bool same_impl = impl == manifest.value("impl", std::string());
    Verdict final_verdict = base_verdict;
    if (!reproduced && reference_mode == "stored" && same_impl)
        final_verdict = Verdict::NONDETERMINISTIC;

    const std::string case_id = manifest.value("case_id", std::string());
    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = case_id;
    report["impl"] = impl;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["env_file"] = env_path.generic_string();
    report["calibration_file"] = cal_path.generic_string();
    report["verdict"] = verdict_name(final_verdict);
    report["next_actions"] = json::array();
    report["verify"] = {
        {"pass", pass},
        {"max_diff", max_diff},
        {"peak", peak},
        {"tolerance", {{"mode", exact ? "exact" : "token_equal"},
                        {"max", tolerance}}},
        {"reference",
         reference_mode == "stored" ? "stored_reference_token_ids" : "oracle_model_output"},
        {"checksum", "sha256:" + token_ids_checksum(cand.cap.output_ids)},
    };
    report["perf"] = {
        {"median_ns", cand.cap.prefill_seconds * 1e9 /
                           std::max(1, cand.cap.prefill_tokens)},
        {"min_ns", cand.cap.prefill_seconds * 1e9 / std::max(1, cand.cap.prefill_tokens)},
        {"p95_ns", cand.cap.prefill_seconds * 1e9 / std::max(1, cand.cap.prefill_tokens)},
        {"mean_ns", cand.cap.prefill_seconds * 1e9 / std::max(1, cand.cap.prefill_tokens)},
        {"mad_ns", 0.0},
        {"stddev_ns", 0.0},
        {"cv_pct", 0.0},
        {"ci95_ns", {cand.cap.prefill_seconds * 1e9 / std::max(1, cand.cap.prefill_tokens),
                      cand.cap.prefill_seconds * 1e9 / std::max(1, cand.cap.prefill_tokens)}},
        {"runs", 1},
        {"warmup", 0},
        {"throughput",
         {{"prefill_tps", cand.cap.prefill_seconds > 0
                               ? double(cand.cap.prefill_tokens) / cand.cap.prefill_seconds
                               : 0.0},
          {"decode_tps", cand.cap.decode_seconds > 0
                              ? double(cand.cap.decode_generated_tokens) /
                                    cand.cap.decode_seconds
                              : 0.0},
          {"tops", 0.0},
          {"gbps", 0.0}}},
        {"bytes", 0},
        {"bytes_in", 0},
        {"bytes_out", 0},
        {"calls", 1},
        {"threads", 1},
        {"cache_mode", "warm"},
        {"samples_ns", json::array()},
    };
    report["replay"] = {
        {"capsule", capsule.generic_string()},
        {"capsule_kind", "model"},
        {"impl", impl},
        {"reference_mode", reference_mode},
        {"reference_impl", ref_impl},
        {"exact", exact},
        {"bit_exact", bit_exact},
        {"original_verdict", original_verdict},
        {"reproduced_original_verdict", reproduced},
        {"model", model_path.generic_string()},
        {"model_sha256", model_sha},
        {"tokens_match", tokens_match},
        {"expected_token_ids", expected_ids},
        {"candidate_token_ids", cand.cap.output_ids},
        {"logits_compared", logits_compared},
        {"logits_max_diff", max_diff},
        {"checkpoint_order", {"rmsnorm", "q", "k", "v", "rope_q", "rope_k",
                               "kv_store_k", "kv_store_v", "gdn_qkv", "gdn",
                               "attention", "o_proj", "ffn_norm", "ffn", "logits"}},
    };
    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));
    {
        json jr;
        jr["schema_version"] = kSchemaVersion;
        jr["name"] = "J-REPLAY";
        jr["stage"] = "E";
        jr["component"] = "model";
        jr["impl"] = impl;
        jr["case"] = case_id;
        jr["bytes_in"] = 0;
        jr["bytes_out"] = 0;
        jr["calls"] = 1;
        jr["ns"] = (cand.cap.prefill_seconds + cand.cap.decode_seconds) * 1e9;
        jr["checksum"] = token_ids_checksum(cand.cap.output_ids);
        jr["aux"] = {{"capsule_kind", "model"},
                      {"reference_mode", reference_mode},
                      {"exact", exact},
                      {"bit_exact", bit_exact},
                      {"original_verdict", original_verdict},
                      {"reproduced_original_verdict", reproduced},
                      {"tokens_match", tokens_match},
                      {"logits_compared", logits_compared},
                      {"logits_max_diff", max_diff}};
        write_jtag(out_dir / "jtag.jsonl", {jr});
    }
    hs.out("[harness] replay capsule=" + capsule.filename().string() +
           " kind=model impl=" + impl + " reference=" + reference_mode +
           (exact ? " exact=1" : "") + " verdict=" + verdict_name(final_verdict) +
           " exit=" + std::to_string(verdict_exit(final_verdict)));
    hs.out("replay: pass=" + std::to_string(pass ? 1 : 0) +
           " tokens_match=" + std::to_string(tokens_match ? 1 : 0) +
           " bit_exact=" + std::to_string(bit_exact ? 1 : 0) +
           " max_diff=" + std::to_string(max_diff) +
           " logits_compared=" + std::to_string(logits_compared) +
           " reproduced_original=" + std::to_string(reproduced ? 1 : 0));
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(final_verdict);
}

int cmd_capture(HarnessState& hs, const Args& a) {
    if (a.has("--model")) return cmd_capture_model(hs, a);
    const std::string id = a.get("--case");
    const std::string impl = a.get("--impl", "a16");
    const std::string ref_impl = a.get("--reference-impl", impl);
    if (id.empty()) {
        hs.err("error: --case required");
        return 4;
    }
    const CaseDef* c = find_case(hs.cases, id);
    if (!c) {
        hs.err("error: unknown case " + id);
        return 4;
    }
    if (!impl_supported(*c, impl) || !impl_supported(*c, ref_impl)) {
        hs.err("error: impl '" + (!impl_supported(*c, impl) ? impl : ref_impl) +
               "' is not supported for this case");
        return verdict_exit(Verdict::UNSUPPORTED);
    }
    const int warmup = a.get_int("--warmup", 2);
    const int runs = a.get_int("--runs", 10);
    fs::create_directories(hs.state_dir);
    const fs::path capsule = a.has("--out")
        ? fs::path(a.get("--out"))
        : hs.state_dir / (timestamp_compact() + "_capsule_" + c->id);
    fs::create_directories(capsule / "inputs");
    fs::create_directories(capsule / "initial_state");
    fs::create_directories(capsule / "reference_outputs");
    fs::create_directories(capsule / "candidate_outputs");

    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                      cal_path.generic_string()).dump(2) + "\n");

    MatmulBuffers b = upload_case(*c, *hs.stream);
    const VerifyOutcome vref = verify_matmul(*c, ref_impl, b, *hs.stream);
    if (!vref.pass) {
        hs.err("error: reference impl '" + ref_impl + "' failed O0 verification");
        return verdict_exit(Verdict::UNVERIFIED_REFERENCE);
    }
    const VerifyOutcome vcand = verify_matmul(*c, impl, b, *hs.stream);
    const std::vector<float> ref_out = run_matmul_to_host(*c, ref_impl, b, *hs.stream);
    const std::vector<float> cand_out = run_matmul_to_host(*c, impl, b, *hs.stream);
    const HostCompareResult stored =
        compare_host_outputs(ref_out, cand_out, c->atol, c->rtol, false);
    const bool original_pass = stored.pass;
    const std::string original_verdict =
        verdict_name(original_pass ? Verdict::PASS : Verdict::FAIL);

    json files = json::object();
    auto put = [&](const std::string& rel, const std::string& bytes) {
        write_file(capsule / rel, bytes);
        files[rel] = {{"bytes", bytes.size()},
                       {"sha256", sha256_hex(bytes.data(), bytes.size())}};
    };
    put("inputs/weights.bin", bytes_of(b.w.data(), b.w.size()));
    put("inputs/activations.f32", bytes_of(b.act.x.data(), b.act.x.size() * sizeof(float)));
    put("inputs/a8_xq.bin", bytes_of(b.act.xq.data(), b.act.xq.size()));
    put("inputs/a8_sx.f32", bytes_of(b.act.sx.data(), b.act.sx.size() * sizeof(float)));
    put("inputs/a8_sumq.i32",
        bytes_of(b.act.sumq.data(), b.act.sumq.size() * sizeof(std::int32_t)));
    put("reference_outputs/output.f32",
        bytes_of(ref_out.data(), ref_out.size() * sizeof(float)));
    put("candidate_outputs/output.f32",
        bytes_of(cand_out.data(), cand_out.size() * sizeof(float)));
    put("case.json", case_to_json(*c, warmup, runs).dump(2) + "\n");
    put("environment.json", env_to_json(hs.device.facts(), hs.machine_id,
                                         cal_path.generic_string()).dump(2) + "\n");
    put("initial_state/state.json",
        json({{"schema_version", kSchemaVersion},
              {"kv_state", "not applicable (stateless stage C matmul)"},
              {"rng_state", "not applicable (deterministic input buffers)"}})
                .dump(2) + "\n");

    const auto* info = rocminfer::ops::type_info(c->type);
    json descriptors;
    descriptors["schema_version"] = kSchemaVersion;
    descriptors["case_id"] = c->id;
    descriptors["quant"] = c->quant;
    descriptors["type_id"] = c->type;
    descriptors["block_elems"] = info ? info->block_elems : 0;
    descriptors["block_bytes"] = info ? info->block_bytes : 0;
    descriptors["shape"] = {{"m", c->rows}, {"n", c->tokens}, {"k", c->k}};
    descriptors["output"] = {{"dtype", "f32"},
                              {"elements", std::size_t(c->rows) * std::size_t(c->tokens)},
                              {"bytes", std::size_t(c->rows) * std::size_t(c->tokens) * 4u}};
    descriptors["tensors"] = {
        {{"name", "input.weights"},
         {"file", "inputs/weights.bin"},
         {"dtype", "ggml_block"},
         {"type_id", c->type},
         {"bytes", b.w.size()}},
        {{"name", "input.activations"},
         {"file", "inputs/activations.f32"},
         {"dtype", "f32"},
         {"shape", {c->tokens, c->k}},
         {"bytes", b.act.x.size() * sizeof(float)}},
        {{"name", "input.a8_xq"},
         {"file", "inputs/a8_xq.bin"},
         {"dtype", "i8"},
         {"shape", {c->tokens, c->k}},
         {"bytes", b.act.xq.size()}},
        {{"name", "input.a8_sx"},
         {"file", "inputs/a8_sx.f32"},
         {"dtype", "f32"},
         {"shape", {c->tokens, c->k / 32}},
         {"bytes", b.act.sx.size() * sizeof(float)}},
        {{"name", "input.a8_sumq"},
         {"file", "inputs/a8_sumq.i32"},
         {"dtype", "i32"},
         {"shape", {c->tokens, c->k / 32}},
         {"bytes", b.act.sumq.size() * sizeof(std::int32_t)}},
        {{"name", "reference_outputs.output"},
         {"file", "reference_outputs/output.f32"},
         {"dtype", "f32"},
         {"shape", {c->tokens, c->rows}},
         {"bytes", ref_out.size() * sizeof(float)}},
        {{"name", "candidate_outputs.output"},
         {"file", "candidate_outputs/output.f32"},
         {"dtype", "f32"},
         {"shape", {c->tokens, c->rows}},
         {"bytes", cand_out.size() * sizeof(float)}},
    };
    put("tensor_descriptors.json", descriptors.dump(2) + "\n");

    json graph;
    graph["schema_version"] = kSchemaVersion;
    graph["case_id"] = c->id;
    graph["nodes"] = {
        {{"id", "input.weights"}, {"kind", "input"}, {"shape", {c->rows, c->k}}},
        {{"id", "input.activations"},
         {"kind", "input"},
         {"shape", {c->tokens, c->k}}},
        {{"id", "op.matmul"},
         {"kind", "op"},
         {"stage", "C"},
         {"component", "matmul"},
         {"impl", impl},
         {"reference_impl", ref_impl}},
        {{"id", "output.result"}, {"kind", "output"}, {"shape", {c->tokens, c->rows}}},
    };
    graph["edges"] = {{{"from", "input.weights"}, {"to", "op.matmul"}},
                       {{"from", "input.activations"}, {"to", "op.matmul"}},
                       {{"from", "op.matmul"}, {"to", "output.result"}}};
    put("execution_graph.json", graph.dump(2) + "\n");

    json resolved;
    resolved["schema_version"] = kSchemaVersion;
    resolved["case_id"] = c->id;
    resolved["impl"] = impl;
    resolved["reference_impl"] = ref_impl;
    resolved["linear_policy"] = impl == "a8" ? "AllowA8" : "A16Only";
    resolved["threads"] = 1;
    resolved["tolerance"] = {{"mode", "abs_rel"}, {"atol", c->atol}, {"rtol", c->rtol}};
    resolved["seed"] = c->seed;
    resolved["runs"] = {{"warmup", warmup}, {"measure", runs}};
    put("resolved_config.json", resolved.dump(2) + "\n");

    {
        json trace_rec;
        trace_rec["schema_version"] = kSchemaVersion;
        trace_rec["name"] = "J-CAPTURE";
        trace_rec["stage"] = "C";
        trace_rec["component"] = "matmul";
        trace_rec["impl"] = impl;
        trace_rec["case"] = c->id;
        trace_rec["bytes_in"] = b.w.size() +
                                  b.act.x.size() * sizeof(float) + b.act.xq.size() +
                                  b.act.sx.size() * sizeof(float) +
                                  b.act.sumq.size() * sizeof(std::int32_t);
        trace_rec["bytes_out"] = cand_out.size() * sizeof(float);
        trace_rec["calls"] = 1;
        trace_rec["ns"] = 0.0;
        trace_rec["checksum"] = vcand.checksum;
        trace_rec["aux"] = {{"reference_impl", ref_impl},
                             {"verify_pass", vcand.pass},
                             {"stored_reference_pass", stored.pass},
                             {"max_diff", stored.max_diff},
                             {"tolerance", stored.tolerance}};
        write_file(capsule / "trace.jsonl", "");
        write_jtag(capsule / "trace.jsonl", {trace_rec});
        const std::string trace_bytes = read_file(capsule / "trace.jsonl");
        files["trace.jsonl"] = {{"bytes", trace_bytes.size()},
                                 {"sha256", sha256_hex(trace_bytes.data(), trace_bytes.size())}};
    }

    const std::string replay_cmd =
        "rocminfer_harness replay --capsule \"" + capsule.generic_string() +
        "\" --impl " + impl + " --reference stored";
    json manifest;
    manifest["schema_version"] = kSchemaVersion;
    manifest["type"] = "replay_capsule";
    manifest["capsule_version"] = "1";
    manifest["created_utc"] = timestamp_utc();
    manifest["machine_id"] = hs.machine_id;
    manifest["case_id"] = c->id;
    manifest["impl"] = impl;
    manifest["reference_impl"] = ref_impl;
    manifest["original_verdict"] = original_verdict;
    manifest["verify_vs_o0"] = vcand.pass;
    manifest["stored_reference_max_diff"] = stored.max_diff;
    manifest["stored_reference_tolerance"] = stored.tolerance;
    manifest["replay_command"] = replay_cmd;
    manifest["files"] = files;
    put("reproduce.cmd", replay_cmd + "\r\n");
    put("reproduce.sh", "#!/bin/sh\n" + replay_cmd + "\n");
    put("manifest.json", manifest.dump(2) + "\n");

    hs.out("[harness] capture case=" + c->id + " impl=" + impl +
           " reference_impl=" + ref_impl + " verdict=" + original_verdict +
           " exit=" + std::to_string(verdict_exit(original_pass ? Verdict::PASS
                                                                 : Verdict::FAIL)));
    hs.out("capture: verify_pass=" + std::to_string(vcand.pass ? 1 : 0) +
           " max_diff=" + std::to_string(stored.max_diff) +
           " tolerance=" + std::to_string(stored.tolerance) +
           " files=" + std::to_string(files.size()));
    hs.out("replay: " + replay_cmd);
    hs.out("capsule: " + capsule.generic_string());
    return verdict_exit(original_pass ? Verdict::PASS : Verdict::FAIL);
}

// Replay a saved capsule (HARNESS_SPEC R16). Default mode compares the replayed
// candidate against the stored reference output with the capsule's tolerance;
// --reference oracle recomputes the O0 float64 reference; --exact requires
// bit-identical output.
int cmd_replay(HarnessState& hs, const Args& a) {
    const std::string capsule_arg = a.get("--capsule");
    if (capsule_arg.empty()) {
        hs.err("error: --capsule required");
        return 4;
    }
    const fs::path capsule(capsule_arg);
    const fs::path manifest_path = capsule / "manifest.json";
    if (!fs::exists(manifest_path)) {
        hs.err("error: capsule manifest not found: " + manifest_path.generic_string());
        return 4;
    }
    json manifest;
    try {
        manifest = load_json(manifest_path);
    } catch (const std::exception& e) {
        hs.err(std::string("error: invalid capsule manifest: ") + e.what());
        return 4;
    }
    if (manifest.value("capsule_kind", std::string("matmul")) == "model")
        return replay_model_capsule(hs, a, capsule, manifest);
    const std::string case_id = manifest.value("case_id", std::string());
    const CaseDef* c = find_case(hs.cases, case_id);
    if (!c) {
        hs.err("error: capsule case_id not in registry: " + case_id);
        return 4;
    }
    const std::string impl = a.get("--impl", manifest.value("impl", std::string("a16")));
    if (!impl_supported(*c, impl)) {
        hs.err("error: impl '" + impl + "' is not supported for this case");
        return verdict_exit(Verdict::UNSUPPORTED);
    }
    const std::string reference_mode = a.get("--reference", "stored");
    if (reference_mode != "stored" && reference_mode != "oracle") {
        hs.err("error: --reference must be stored or oracle");
        return 2;
    }
    const bool exact = a.has("--exact");
    const std::string original_verdict = manifest.value("original_verdict", std::string());

    const fs::path out_dir = a.has("--out")
        ? fs::path(a.get("--out"))
        : capsule / ("replay_" + impl + (exact ? "_exact" : ""));
    fs::create_directories(out_dir);
    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                      cal_path.generic_string()).dump(2) + "\n");

    std::vector<std::uint8_t> w;
    ActivationSet act;
    std::vector<float> ref_out;
    try {
        const std::string wb = load_capsule_input(capsule, manifest, "inputs/weights.bin");
        w.assign(wb.begin(), wb.end());
        act.x = parse_f32(load_capsule_input(capsule, manifest, "inputs/activations.f32"));
        act.xq = parse_i8(load_capsule_input(capsule, manifest, "inputs/a8_xq.bin"));
        act.sx = parse_f32(load_capsule_input(capsule, manifest, "inputs/a8_sx.f32"));
        act.sumq = parse_i32(load_capsule_input(capsule, manifest, "inputs/a8_sumq.i32"));
        ref_out =
            parse_f32(load_capsule_input(capsule, manifest, "reference_outputs/output.f32"));
    } catch (const std::exception& e) {
        hs.err(std::string("error: ") + e.what());
        return verdict_exit(Verdict::LOAD_FAIL);
    }
    const std::size_t xb = std::size_t(c->tokens) * std::size_t(c->k);
    const std::size_t sx_count = std::size_t(c->tokens) * std::size_t(c->k / 32);
    const std::size_t ob = std::size_t(c->tokens) * std::size_t(c->rows);
    if (act.x.size() != xb || act.xq.size() != xb || act.sx.size() != sx_count ||
        act.sumq.size() != sx_count || ref_out.size() != ob) {
        hs.err("error: capsule tensor sizes do not match case " + case_id);
        return verdict_exit(Verdict::LOAD_FAIL);
    }
    MatmulBuffers b = upload_buffers(*c, std::move(w), std::move(act), *hs.stream);
    if (b.w.size() != make_weights(c->type, c->rows, c->k).size()) {
        hs.err("error: capsule weights size does not match case " + case_id);
        return verdict_exit(Verdict::LOAD_FAIL);
    }

    bool pass = false;
    bool bit_exact = false;
    double max_diff = 0.0, peak = 0.0, tolerance = 0.0;
    std::string reference_label;
    std::vector<float> cand_out;
    if (reference_mode == "oracle") {
        const VerifyOutcome v = verify_matmul(*c, impl, b, *hs.stream);
        pass = v.pass;
        max_diff = v.max_diff;
        peak = v.peak;
        tolerance = v.tolerance;
        reference_label = "oracle_f64";
        cand_out = run_matmul_to_host(*c, impl, b, *hs.stream);
        bit_exact = cand_out.size() == ref_out.size() &&
                     std::memcmp(cand_out.data(), ref_out.data(),
                                  cand_out.size() * sizeof(float)) == 0;
    } else {
        cand_out = run_matmul_to_host(*c, impl, b, *hs.stream);
        const HostCompareResult r =
            compare_host_outputs(ref_out, cand_out, c->atol, c->rtol, exact);
        pass = r.pass;
        bit_exact = r.bit_exact;
        max_diff = r.max_diff;
        peak = r.peak;
        tolerance = r.tolerance;
        reference_label = "stored_reference";
    }

    const TimedRun tr = benchmark_matmul(*c, impl, b, *hs.stream, 1, 3);
    const Verdict verdict = pass ? Verdict::PASS : Verdict::FAIL;
    const std::string verdict_str = verdict_name(verdict);
    const bool reproduced = original_verdict.empty() || verdict_str == original_verdict;
    const bool same_impl = impl == manifest.value("impl", std::string());
    Verdict final_verdict = verdict;
    if (!reproduced && reference_mode == "stored" && same_impl)
        final_verdict = Verdict::NONDETERMINISTIC;

    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = c->id;
    report["impl"] = impl;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["env_file"] = env_path.generic_string();
    report["calibration_file"] = cal_path.generic_string();
    report["verdict"] = verdict_name(final_verdict);
    report["next_actions"] = json::array();
    report["verify"] = {
        {"pass", pass},
        {"max_diff", max_diff},
        {"peak", peak},
        {"tolerance", {{"mode", exact ? "exact" : "abs_rel"},
                        {"atol", c->atol},
                        {"rtol", c->rtol},
                        {"max", tolerance}}},
        {"reference", reference_label},
        {"checksum", "sha256:" + sha256_hex(cand_out.data(),
                                              cand_out.size() * sizeof(float))},
    };
    report["perf"] = perf_to_json(tr, 3, 1, 1, "warm");
    report["replay"] = {
        {"capsule", capsule.generic_string()},
        {"impl", impl},
        {"reference_mode", reference_mode},
        {"reference_label", reference_label},
        {"exact", exact},
        {"bit_exact", bit_exact},
        {"original_verdict", original_verdict},
        {"reproduced_original_verdict", reproduced},
        {"manifest_machine_id", manifest.value("machine_id", std::string())},
        {"capsule_impl", manifest.value("impl", std::string())},
        {"capsule_reference_impl", manifest.value("reference_impl", std::string())},
    };
    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));
    {
        json j = jtag_matmul_record(*c, impl, VerifyOutcome{pass, max_diff, peak, tolerance, ""},
                                     tr);
        j["name"] = "J-REPLAY";
        j["aux"]["capsule"] = capsule.generic_string();
        j["aux"]["reference_mode"] = reference_mode;
        j["aux"]["exact"] = exact;
        j["aux"]["bit_exact"] = bit_exact;
        j["aux"]["original_verdict"] = original_verdict;
        j["aux"]["reproduced_original_verdict"] = reproduced;
        write_jtag(out_dir / "jtag.jsonl", {j});
    }
    hs.out("[harness] replay capsule=" + capsule.filename().string() + " impl=" + impl +
           " reference=" + reference_mode + (exact ? " exact=1" : "") +
           " verdict=" + verdict_name(final_verdict) +
           " exit=" + std::to_string(verdict_exit(final_verdict)));
    hs.out("replay: pass=" + std::to_string(pass ? 1 : 0) +
           " max_diff=" + std::to_string(max_diff) +
           " tolerance=" + std::to_string(tolerance) +
           " bit_exact=" + std::to_string(bit_exact ? 1 : 0) +
           " reproduced_original=" + std::to_string(reproduced ? 1 : 0));
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(final_verdict);
}

// ---------------------------------------------------------------------------
// R22: mutation testing and fault injection
// ---------------------------------------------------------------------------
struct MutantDef {
    const char* name;
    const char* description;
};

const std::vector<MutantDef>& mandatory_mutants() {
    static const std::vector<MutantDef> mutants = {
        {"wrong_accumulator",
         "output rounded through a bf16-truncated accumulator (8 mantissa bits)"},
        {"incorrect_stride",
         "output row consumed with a one-element stride offset (column shift)"},
        {"swapped_dimensions",
         "output copied with rows/tokens transposed (halves rotated for 1xN/square)"},
        {"off_by_one_tail",
         "last k element dropped from each dot product (tail loop off by one)"},
        {"dropped_bias",
         "per-row output bias term omitted (candidate offset by 0.1% of output peak)"},
        {"wrong_dtype_cast",
         "output truncated through int32 and cast back to float"},
        {"skipped_cleanup",
         "stale tail left in the output buffer from a previous launch (cleanup skipped)"},
    };
    return mutants;
}

bool apply_mutant(const std::string& name, const CaseDef& c, const MatmulBuffers& b,
                   const std::string& impl, const std::vector<float>& base,
                   std::vector<float>& out) {
    const std::size_t n = base.size();
    out = base;
    const int rows = c.rows;
    const int tokens = c.tokens;
    if (n != std::size_t(rows) * std::size_t(tokens)) return false;
    if (name == "wrong_accumulator") {
        for (std::size_t i = 0; i < n; ++i) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &out[i], sizeof(bits));
            bits &= 0xFFFF0000u;
            std::memcpy(&out[i], &bits, sizeof(out[i]));
        }
        return true;
    }
    if (name == "incorrect_stride") {
        if (rows <= 1) return false;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < rows; ++r) {
                out[std::size_t(t) * rows + r] =
                    base[std::size_t(t) * rows + ((r + 1) % rows)];
            }
        }
        return true;
    }
    if (name == "swapped_dimensions") {
        if (rows > 1 && tokens > 1 && rows != tokens) {
            for (int t = 0; t < tokens; ++t) {
                for (int r = 0; r < rows; ++r) {
                    out[std::size_t(t) * rows + r] =
                        base[std::size_t(r) * tokens + t];
                }
            }
        } else {
            // Transpose is the identity for 1xN / Nx1 / already-square layouts;
            // use a half-vector rotation so the mutant is non-equivalent.
            const std::size_t half = n / 2;
            for (std::size_t i = 0; i < n; ++i)
                out[i] = base[(i + half) % n];
        }
        return true;
    }
    if (name == "off_by_one_tail") {
        const auto* info = rocminfer::ops::type_info(c.type);
        if (!info) return false;
        const int be = int(info->block_elems);
        const int bb = int(info->block_bytes);
        const int bpr = c.k / be;
        const int d = c.k - 1;
        const int b_idx = d / be;
        const int j = d % be;
        const int blocks32 = c.k / 32;
        std::vector<float> blk(static_cast<std::size_t>(be));
        for (int r = 0; r < rows; ++r) {
            const std::uint8_t* blkptr =
                b.w.data() + (std::size_t(r) * std::size_t(bpr) + std::size_t(b_idx)) *
                                  std::size_t(bb);
            if (oh::dequant_block_host(c.type, blkptr, blk.data()) <= 0) return false;
            const double wv = double(blk[std::size_t(j)]);
            for (int t = 0; t < tokens; ++t) {
                double xv = 0.0;
                if (impl == "a8") {
                    xv = double(b.act.xq[std::size_t(t) * c.k + d]) *
                         double(b.act.sx[std::size_t(t) * blocks32 + d / 32]);
                } else {
                    xv = double(b.act.x[std::size_t(t) * c.k + d]);
                }
                const std::size_t idx = std::size_t(t) * rows + r;
                out[idx] = float(double(out[idx]) - wv * xv);
            }
        }
        return true;
    }
    if (name == "dropped_bias") {
        double scale = 1.0;
        for (float v : base) scale = std::max(scale, std::fabs(double(v)));
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < rows; ++r) {
                const float bias =
                    static_cast<float>(0.001 * scale * (1.0 + double(r % 7) / 7.0));
                const std::size_t idx = std::size_t(t) * rows + r;
                out[idx] = base[idx] - bias;
            }
        }
        return true;
    }
    if (name == "wrong_dtype_cast") {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = static_cast<float>(static_cast<std::int32_t>(base[i]));
        return true;
    }
    if (name == "skipped_cleanup") {
        double scale = 1.0;
        for (float v : base) scale = std::max(scale, std::fabs(double(v)));
        const int tail = std::max(1, rows / 8);
        for (int t = 0; t < tokens; ++t) {
            for (int r = rows - tail; r < rows; ++r) {
                const std::size_t idx = std::size_t(t) * rows + r;
                out[idx] = base[idx] + static_cast<float>(
                                              0.25 * scale * (1 + ((t + r) % 5)));
            }
        }
        return true;
    }
    return false;
}

int cmd_mutate(HarnessState& hs, const Args& a) {
    const std::string case_id =
        a.get("--case", "C.matmul.ptq1_0.m64n32k256.warm.t1");
    const std::string impl = a.get("--impl", "a16");
    const CaseDef* c = find_case(hs.cases, case_id);
    if (!c) {
        hs.err("error: unknown case " + case_id);
        return 4;
    }
    if (!impl_supported(*c, impl)) {
        hs.err("error: impl '" + impl + "' is not supported for this case");
        return verdict_exit(Verdict::UNSUPPORTED);
    }
    fs::create_directories(hs.state_dir);
    const fs::path out_dir =
        a.has("--out") ? fs::path(a.get("--out")) : hs.state_dir / "mutation";
    fs::create_directories(out_dir);

    const fs::path env_path = hs.state_dir / "env.json";
    const fs::path cal_path = hs.state_dir / "calibration.json";
    const Calibration cal = load_or_measure_calibration(hs.device.facts(), hs.machine_id,
                                                        hs.stream->handle(), hs.state_dir);
    write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                      cal_path.generic_string()).dump(2) + "\n");

    MatmulBuffers b = upload_case(*c, *hs.stream);
    const VerifyOutcome base_verify = verify_matmul(*c, impl, b, *hs.stream);
    if (!base_verify.pass) {
        hs.err("error: baseline verify failed before mutation testing; mutant results invalid");
        return verdict_exit(Verdict::FAIL);
    }
    const std::vector<float> base_out = run_matmul_to_host(*c, impl, b, *hs.stream);
    const std::vector<double> ref = reference_matmul(*c, b.w, b.act, impl);

    json rows = json::array();
    std::vector<json> jtag_records;
    int killed = 0;
    int total = 0;
    double worst_diff = 0.0;
    double worst_tol = 0.0;
    for (const auto& m : mandatory_mutants()) {
        std::vector<float> mutated;
        const bool applied = apply_mutant(m.name, *c, b, impl, base_out, mutated);
        int changed = 0;
        int first_idx = -1;
        double max_abs = 0.0, peak = 0.0;
        if (applied) {
            for (std::size_t i = 0; i < mutated.size(); ++i) {
                if (mutated[i] != base_out[i]) ++changed;
                peak = std::max(peak, std::fabs(ref[i]));
                const double diff = std::fabs(double(mutated[i]) - ref[i]);
                if (diff > max_abs) {
                    max_abs = diff;
                    if (first_idx < 0) first_idx = static_cast<int>(i);
                }
            }
        }
        const double tol = c->atol + c->rtol * peak;
        const bool killed_this =
            applied && changed > 0 && (!std::isfinite(max_abs) || max_abs > tol);
        ++total;
        if (killed_this) ++killed;
        worst_diff = std::max(worst_diff, max_abs);
        worst_tol = std::max(worst_tol, tol);
        json row;
        row["name"] = m.name;
        row["description"] = m.description;
        row["applied"] = applied;
        row["expected_verdict"] = "FAIL";
        row["observed_verdict"] = killed_this ? "FAIL" : "PASS";
        row["killed"] = killed_this;
        row["max_diff"] = max_abs;
        row["peak"] = peak;
        row["tolerance"] = tol;
        row["first_diff_index"] = first_idx;
        row["changed_elements"] = changed;
        rows.push_back(row);

        json jr;
        jr["schema_version"] = kSchemaVersion;
        jr["name"] = "J-MUTATION";
        jr["stage"] = std::string(1, c->stage);
        jr["component"] = c->component;
        jr["impl"] = impl;
        jr["case"] = c->id;
        jr["bytes_in"] = b.w.size() + b.act.x.size() * sizeof(float);
        jr["bytes_out"] = base_out.size() * sizeof(float);
        jr["calls"] = 1;
        jr["ns"] = 0.0;
        jr["checksum"] = output_checksum(mutated);
        jr["aux"] = {{"mutant", m.name},
                      {"description", m.description},
                      {"killed", killed_this},
                      {"max_diff", max_abs},
                      {"tolerance", tol},
                      {"changed_elements", changed}};
        jtag_records.push_back(jr);
    }
    const bool all_killed = killed == total;
    const double kill_rate = total > 0 ? 100.0 * double(killed) / double(total) : 0.0;

    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = c->id;
    report["impl"] = impl;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["env_file"] = env_path.generic_string();
    report["calibration_file"] = cal_path.generic_string();
    report["verdict"] = verdict_name(all_killed ? Verdict::PASS : Verdict::FAIL);
    report["next_actions"] = json::array();
    report["verify"] = {
        {"pass", all_killed},
        {"max_diff", worst_diff},
        {"tolerance", {{"mode", "abs_rel"},
                        {"atol", c->atol},
                        {"rtol", c->rtol},
                        {"max", worst_tol}}},
        {"reference", "o0_f64"},
        {"checksum", output_checksum(base_out)},
    };
    report["perf"] = perf_to_json(TimedRun{}, 0, 0, 1, "warm");
    report["mutation"] = {
        {"mandatory_mutants", {"wrong_accumulator", "incorrect_stride",
                                "swapped_dimensions", "off_by_one_tail",
                                "dropped_bias", "wrong_dtype_cast", "skipped_cleanup"}},
        {"total", total},
        {"killed", killed},
        {"survived", total - killed},
        {"kill_rate_pct", kill_rate},
        {"all_mutants_killed", all_killed},
        {"baseline_verify_pass", base_verify.pass},
        {"mutants", rows},
    };

    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "mutation.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));
    write_jtag(out_dir / "jtag.jsonl", jtag_records);

    hs.out("[harness] mutate case=" + c->id + " impl=" + impl + " killed=" +
           std::to_string(killed) + "/" + std::to_string(total) + " kill_rate_pct=" +
           std::to_string(kill_rate) + " verdict=" +
           verdict_name(all_killed ? Verdict::PASS : Verdict::FAIL) +
           " exit=" + std::to_string(verdict_exit(all_killed ? Verdict::PASS : Verdict::FAIL)));
    for (const auto& row : report["mutation"]["mutants"]) {
        hs.out(std::string("mutant ") + row["name"].get<std::string>() + ": " +
               (row["killed"].get<bool>() ? "KILLED" : "SURVIVED") +
               " max_diff=" + std::to_string(row["max_diff"].get<double>()) +
               " tolerance=" + std::to_string(row["tolerance"].get<double>()) +
               " changed=" + std::to_string(row["changed_elements"].get<int>()));
    }
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(all_killed ? Verdict::PASS : Verdict::FAIL);
}

struct FaultDef {
    const char* name;
    const char* expected;
    const char* description;
    bool runnable;
    const char* skip_reason;
};

const std::vector<FaultDef>& r22_faults() {
    static const std::vector<FaultDef> f = {
        {"capsule_corrupt_weights",
         "LOAD_FAIL exit 4 (capsule hash rejected)",
         "interrupted/corrupt input read: one byte flipped in saved weights", true, ""},
        {"capsule_truncated_weights",
         "LOAD_FAIL exit 4 (weights size rejected)",
         "truncated quant block: saved weights truncated by one byte", true, ""},
        {"capsule_missing_activations",
         "LOAD_FAIL exit 4 (missing input rejected)",
         "interrupted file read: saved activations file removed", true, ""},
        {"capsule_invalid_manifest",
         "LOAD_FAIL exit 4 (bad manifest rejected)",
         "corrupt capsule metadata: invalid JSON manifest", true, ""},
        {"capsule_unknown_case",
         "LOAD_FAIL exit 4 (unknown case rejected)",
         "invalid tensor/case binding: unknown case_id in manifest", true, ""},
        {"capsule_tensor_size_mismatch",
         "LOAD_FAIL exit 4 (tensor size rejected)",
         "truncated tensor: activations truncated and manifest hash updated", true, ""},
        {"corrupt_gguf_header",
         "explicit load error before allocation",
         "corrupt GGUF metadata/header: 16-byte GGUF stub", true, ""},
        {"insufficient_vram", "controlled fallback or explicit OOM",
         "driver-level VRAM exhaustion", false,
         "requires driver-level VRAM pressure injection; not available in-process"},
        {"gpu_device_loss", "safe termination or recovery",
         "device removal / reset", false, "requires GPU device-loss injection"},
        {"slow_storage", "no corruption; starvation reported",
         "artificial storage latency", false, "requires an external storage fault layer"},
        {"failed_expert_load", "invalid expert data never used",
         "expert load failure", false, "requires an expert-store fault hook"},
        {"thread_cancellation", "no deadlock",
         "thread cancellation", false, "harness runs serially; no cancellation API"},
        {"adapter_timeout", "terminate and clean up",
         "external adapter timeout", false, "external adapter ABI not yet implemented"},
        {"incorrect_simd_feature_detection", "unsupported instruction never executed",
         "SIMD feature probe fault", false, "requires guarded feature-probe child process"},
        {"incorrect_kv_position", "first divergence detected",
         "KV position fault", false, "requires an engine KV-position fault hook"},
        {"corrupted_cached_expert", "invalidated and reloaded",
         "cached expert corruption", false, "requires an expert cache fault hook"},
        {"failed_layout_conversion", "affected execution stops",
         "layout conversion failure", false, "requires a layout-conversion fault hook"},
    };
    return f;
}

void copy_dir_clean(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    if (fs::exists(dst, ec)) fs::remove_all(dst, ec);
    fs::create_directories(dst.parent_path());
    fs::copy(src, dst, fs::copy_options::recursive, ec);
    if (ec) throw std::runtime_error("copy_dir_clean failed: " + ec.message());
}

void update_manifest_hash(const fs::path& capsule, const std::string& rel,
                           const std::string& bytes) {
    json m = load_json(capsule / "manifest.json");
    m["files"][rel] = {{"bytes", bytes.size()},
                        {"sha256", sha256_hex(bytes.data(), bytes.size())}};
    write_file(capsule / "manifest.json", m.dump(2) + "\n");
}

int invoke_quiet(HarnessState& hs, const std::function<int()>& fn, std::string& out_text,
                  std::string& err_text) {
    const bool old_quiet = hs.quiet;
    const auto saved_lines = hs.lines;
    const auto saved_err = hs.err_lines;
    hs.lines.clear();
    hs.err_lines.clear();
    hs.quiet = true;
    int rc = 1;
    try {
        rc = fn();
    } catch (const std::exception& e) {
        hs.err_lines.push_back(std::string("error: ") + e.what());
        rc = 1;
    }
    hs.quiet = old_quiet;
    out_text.clear();
    for (const auto& l : hs.lines) {
        if (!out_text.empty()) out_text += "\n";
        out_text += l;
    }
    err_text.clear();
    for (const auto& l : hs.err_lines) {
        if (!err_text.empty()) err_text += "\n";
        err_text += l;
    }
    hs.lines = saved_lines;
    hs.err_lines = saved_err;
    return rc;
}

int cmd_fault(HarnessState& hs, const Args& a) {
    const std::string sub = a.positional.empty() ? "list" : a.positional[0];
    if (sub == "list") {
        hs.out("name,expected,runnable,description");
        for (const auto& f : r22_faults()) {
            hs.out(std::string(f.name) + "," + f.expected + "," +
                   (f.runnable ? "yes" : "no") + "," +
                   (f.runnable ? std::string(f.description)
                                : std::string(f.description) + " (" + f.skip_reason + ")"));
        }
        return 0;
    }
    if (sub != "run") {
        hs.err("usage: rocminfer_harness fault <list|run> [--case <id>] [--impl <impl>] [--out dir]");
        return 2;
    }
    const std::string case_id =
        a.get("--case", "C.matmul.ptq1_0.m64n32k256.warm.t1");
    const std::string impl = a.get("--impl", "a16");
    const CaseDef* c = find_case(hs.cases, case_id);
    if (!c) {
        hs.err("error: unknown case " + case_id);
        return 4;
    }
    if (!impl_supported(*c, impl)) {
        hs.err("error: impl '" + impl + "' is not supported for this case");
        return verdict_exit(Verdict::UNSUPPORTED);
    }
    fs::create_directories(hs.state_dir);
    const fs::path out_dir =
        a.has("--out") ? fs::path(a.get("--out")) : hs.state_dir / "faults";
    fs::create_directories(out_dir);
    const fs::path base_capsule = out_dir / "base_capsule";

    {
        Args cap;
        cap.options["--case"] = {c->id};
        cap.options["--impl"] = {impl};
        cap.options["--reference-impl"] = {impl};
        cap.options["--out"] = {base_capsule.generic_string()};
        std::string o, e;
        const int rc = invoke_quiet(hs, [&]() { return cmd_capture(hs, cap); }, o, e);
        if (rc != 0) {
            hs.err("error: fault suite could not capture base capsule (exit " +
                   std::to_string(rc) + "): " + e);
            return rc;
        }
    }

    json results = json::array();
    std::vector<json> jtag_records;
    int passed = 0, failed = 0, skipped = 0;
    for (const auto& f : r22_faults()) {
        json row;
        row["name"] = f.name;
        row["expected"] = f.expected;
        row["description"] = f.description;
        if (!f.runnable) {
            row["skipped"] = true;
            row["pass"] = false;
            row["reason"] = f.skip_reason;
            row["observed"] = "SKIPPED";
            row["exit_code"] = -1;
            row["detail"] = f.skip_reason;
            results.push_back(row);
            ++skipped;
            continue;
        }
        row["skipped"] = false;
        const fs::path dir = out_dir / f.name;
        const fs::path capsule = dir / "capsule";
        const fs::path replay_out = dir / "replay";
        copy_dir_clean(base_capsule, capsule);
        std::string expected_detail;
        const std::string name = f.name;
        if (name == "capsule_corrupt_weights") {
            const fs::path p = capsule / "inputs" / "weights.bin";
            std::string bytes = read_file(p);
            if (!bytes.empty()) bytes[0] = static_cast<char>(bytes[0] ^ 0xFF);
            write_file(p, bytes);
            expected_detail = "hash mismatch";
        } else if (name == "capsule_truncated_weights") {
            const fs::path p = capsule / "inputs" / "weights.bin";
            std::string bytes = read_file(p);
            if (!bytes.empty()) bytes.pop_back();
            write_file(p, bytes);
            update_manifest_hash(capsule, "inputs/weights.bin", bytes);
            expected_detail = "weights size does not match";
        } else if (name == "capsule_missing_activations") {
            std::error_code ec;
            fs::remove(capsule / "inputs" / "activations.f32", ec);
            expected_detail = "capsule input missing";
        } else if (name == "capsule_invalid_manifest") {
            write_file(capsule / "manifest.json", "{not valid json\n");
            expected_detail = "invalid capsule manifest";
        } else if (name == "capsule_unknown_case") {
            json m = load_json(capsule / "manifest.json");
            m["case_id"] = "C.matmul.unknown.m1n1k1.warm.t1";
            write_file(capsule / "manifest.json", m.dump(2) + "\n");
            expected_detail = "not in registry";
        } else if (name == "capsule_tensor_size_mismatch") {
            const fs::path p = capsule / "inputs" / "activations.f32";
            std::string bytes = read_file(p);
            if (bytes.size() >= 4) bytes.resize(bytes.size() - 4);
            write_file(p, bytes);
            update_manifest_hash(capsule, "inputs/activations.f32", bytes);
            expected_detail = "tensor sizes do not match";
        } else if (name == "corrupt_gguf_header") {
            const fs::path bad = dir / "bad.gguf";
            const unsigned char stub[16] = {0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0,
                                             0,    0,    0,    0,    0, 0, 0, 0};
            write_file(bad, std::string(reinterpret_cast<const char*>(stub), sizeof(stub)));
            bool threw = false;
            std::string detail;
            try {
                rocminfer::EngineOptions opts;
                opts.model_path = bad;
                rocminfer::Rdna2Engine engine(opts);
                (void)engine;
            } catch (const std::exception& e) {
                threw = true;
                detail = e.what();
            }
            const bool pass = threw;
            row["pass"] = pass;
            row["observed"] = threw ? "explicit load error" : "loaded unexpectedly";
            row["exit_code"] = threw ? 4 : 0;
            row["detail"] = detail;
            if (pass) ++passed; else ++failed;
            results.push_back(row);
            json jr;
            jr["schema_version"] = kSchemaVersion;
            jr["name"] = "J-FAULT";
            jr["stage"] = std::string(1, c->stage);
            jr["component"] = c->component;
            jr["impl"] = impl;
            jr["case"] = c->id;
            jr["bytes_in"] = 0;
            jr["bytes_out"] = 0;
            jr["calls"] = 1;
            jr["ns"] = 0.0;
            jr["checksum"] = "";
            jr["aux"] = {{"fault", f.name},
                          {"expected", f.expected},
                          {"pass", pass},
                          {"detail", detail}};
            jtag_records.push_back(jr);
            continue;
        }

        int rc = -1;
        std::string o, e;
        {
            Args rp;
            rp.options["--capsule"] = {capsule.generic_string()};
            rp.options["--impl"] = {impl};
            rp.options["--reference"] = {"stored"};
            rp.options["--out"] = {replay_out.generic_string()};
            rc = invoke_quiet(hs, [&]() { return cmd_replay(hs, rp); }, o, e);
        }
        const std::string detail = e + (e.empty() ? "" : "\n") + o;
        const bool detail_ok =
            expected_detail.empty() || detail.find(expected_detail) != std::string::npos;
        const bool pass = (rc == verdict_exit(Verdict::LOAD_FAIL)) && detail_ok;
        row["pass"] = pass;
        row["observed"] = "exit " + std::to_string(rc) +
                           (detail_ok ? " (expected error matched)" : " (unexpected error text)");
        row["exit_code"] = rc;
        row["detail"] = detail;
        if (pass) ++passed; else ++failed;
        results.push_back(row);

        json jr;
        jr["schema_version"] = kSchemaVersion;
        jr["name"] = "J-FAULT";
        jr["stage"] = std::string(1, c->stage);
        jr["component"] = c->component;
        jr["impl"] = impl;
        jr["case"] = c->id;
        jr["bytes_in"] = 0;
        jr["bytes_out"] = 0;
        jr["calls"] = 1;
        jr["ns"] = 0.0;
        jr["checksum"] = "";
        jr["aux"] = {{"fault", f.name},
                      {"expected", f.expected},
                      {"pass", pass},
                      {"exit_code", rc},
                      {"detail", detail}};
        jtag_records.push_back(jr);
    }

    const Verdict verdict = failed == 0 ? Verdict::PASS : Verdict::FAIL;
    json report;
    report["schema_version"] = kSchemaVersion;
    report["case_id"] = c->id;
    report["impl"] = impl;
    report["machine_id"] = hs.machine_id;
    report["jtag_file"] = "jtag.jsonl";
    report["timestamp"] = timestamp_utc();
    report["verdict"] = verdict_name(verdict);
    report["next_actions"] = json::array();
    report["fault_injection"] = {
        {"total", static_cast<int>(r22_faults().size())},
        {"passed", passed},
        {"failed", failed},
        {"skipped", skipped},
        {"scenarios", results},
    };
    write_file(out_dir / "report.json", report.dump(2) + "\n");
    write_file(out_dir / "fault_report.json", report.dump(2) + "\n");
    write_file(out_dir / "report.md", render_report_md(report));
    write_jtag(out_dir / "jtag.jsonl", jtag_records);

    for (const auto& row : results) {
        const std::string nm = row["name"].get<std::string>();
        if (row.value("skipped", false)) {
            hs.out("fault " + nm + ": SKIPPED reason=" + row.value("reason", std::string()));
        } else {
            hs.out("fault " + nm + ": " + (row.value("pass", false) ? "PASS" : "FAIL") +
                   " expected=" + row.value("expected", std::string()) +
                   " observed=" + row.value("observed", std::string()) +
                   " detail=" + row.value("detail", std::string()));
        }
    }
    hs.out("[harness] fault passed=" + std::to_string(passed) +
           " failed=" + std::to_string(failed) + " skipped=" + std::to_string(skipped) +
           " verdict=" + verdict_name(verdict) +
           " exit=" + std::to_string(verdict_exit(verdict)));
    hs.out("artifacts: " + out_dir.generic_string());
    write_logs(out_dir, hs);
    return verdict_exit(verdict);
}

// ---------------------------------------------------------------------------
// R25/R26: external adapter ABI, manifests, conformance and sandbox
// ---------------------------------------------------------------------------
bool glob_match(const std::string& pattern, const std::string& text) {
    std::size_t p = 0, t = 0, star = std::string::npos, mark = 0;
    while (t < text.size()) {
        if (p < pattern.size() && pattern[p] == text[t]) {
            ++p;
            ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            mark = t;
        } else if (star != std::string::npos) {
            p = star + 1;
            t = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

std::vector<std::string> split_command_string(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    bool in_quote = false;
    for (char ch : s) {
        if (ch == '"') {
            in_quote = !in_quote;
            continue;
        }
        if (!in_quote && (ch == ' ' || ch == '\t')) {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
            continue;
        }
        cur.push_back(ch);
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

struct AdapterManifest {
    fs::path manifest_path;
    fs::path base_dir;
    std::string schema_version;
    std::string harness_version;
    std::string name;
    std::string version;
    std::string kind;
    std::string impl = "a16";
    std::string thread_safety = "serialized";
    std::vector<std::string> supports;
    std::map<std::string, std::string> env;
    bool network = false;
    int max_rss_mb = 0;
    int max_cpu_s = 0;
    double timeout_s = 30.0;
    double prepare_timeout_s = 0.0;
    double run_timeout_s = 0.0;
    json raw;
};

std::vector<std::string> adapter_command_args(const AdapterManifest& m) {
    std::vector<std::string> args;
    if (m.raw.contains("command")) {
        if (m.raw["command"].is_array()) {
            for (const auto& v : m.raw["command"])
                if (v.is_string()) args.push_back(v.get<std::string>());
        } else if (m.raw["command"].is_string()) {
            args = split_command_string(m.raw["command"].get<std::string>());
        }
    }
    if (args.empty() && m.raw.contains("entry") && m.raw["entry"].is_string())
        args = split_command_string(m.raw["entry"].get<std::string>());
    if (!args.empty()) {
        const fs::path exe(args[0]);
        if (exe.is_relative() && exe.has_parent_path()) {
            const fs::path cand = m.base_dir / exe;
            std::error_code ec;
            if (fs::exists(cand, ec))
                args[0] = fs::absolute(cand, ec).lexically_normal().generic_string();
        }
    }
    return args;
}

bool load_adapter_manifest(const fs::path& path, AdapterManifest& m,
                            std::vector<std::string>& errors) {
    errors.clear();
    m = AdapterManifest{};
    m.manifest_path = path;
    m.base_dir = path.parent_path();
    json j;
    try {
        j = load_json(path);
    } catch (const std::exception& e) {
        errors.push_back(std::string("invalid manifest JSON: ") + e.what());
        return false;
    }
    if (!j.is_object()) {
        errors.push_back("manifest must be a JSON object");
        return false;
    }
    m.raw = j;
    m.schema_version = j.value("schema_version", std::string());
    if (m.schema_version != kSchemaVersion)
        errors.push_back("incompatible schema_version '" + m.schema_version + "' (expected " +
                          kSchemaVersion + ")");
    m.harness_version = j.value("harness_version", std::string());
    if (!m.harness_version.empty() && m.harness_version != "0.2")
        errors.push_back("incompatible harness_version '" + m.harness_version +
                          "' (harness is 0.2)");
    m.name = j.value("name", std::string());
    if (m.name.empty()) errors.push_back("missing or empty 'name'");
    m.version = j.value("version", std::string());
    if (m.version.empty()) errors.push_back("missing or empty 'version'");
    m.kind = j.value("kind", std::string());
    if (m.kind != "cpu" && m.kind != "gpu" && m.kind != "accelerator" &&
        m.kind != "external")
        errors.push_back("invalid 'kind' (expected cpu|gpu|accelerator|external)");
    m.impl = j.value("impl", std::string("a16"));
    if (m.impl.empty()) m.impl = "a16";
    m.thread_safety = j.value("thread_safety", std::string("serialized"));
    if (m.thread_safety != "serialized" && m.thread_safety != "thread_safe")
        errors.push_back("invalid 'thread_safety' (expected serialized|thread_safe)");
    if (!j.contains("command") && !j.contains("entry")) {
        errors.push_back("manifest must declare 'command' or 'entry'");
    } else {
        AdapterManifest probe = m;
        if (adapter_command_args(probe).empty())
            errors.push_back("'command'/'entry' resolved to an empty command line");
    }
    if (j.contains("supports")) {
        if (!j["supports"].is_array() || j["supports"].empty()) {
            errors.push_back("'supports' must be a non-empty array of patterns");
        } else {
            for (const auto& s : j["supports"]) {
                if (!s.is_string() || s.get<std::string>().empty())
                    errors.push_back("'supports' entries must be non-empty strings");
                else
                    m.supports.push_back(s.get<std::string>());
            }
        }
    } else {
        errors.push_back("missing 'supports' array");
    }
    if (j.contains("env")) {
        if (!j["env"].is_object()) {
            errors.push_back("'env' must be an object of string values");
        } else {
            for (auto it = j["env"].begin(); it != j["env"].end(); ++it) {
                if (!it.value().is_string()) {
                    errors.push_back("'env' value for '" + it.key() + "' must be a string");
                } else {
                    m.env[it.key()] = it.value().get<std::string>();
                }
            }
        }
    }
    if (j.contains("network")) {
        if (!j["network"].is_boolean())
            errors.push_back("'network' must be a boolean");
        else
            m.network = j["network"].get<bool>();
    }
    if (j.contains("limits")) {
        const auto& lim = j["limits"];
        if (!lim.is_object()) {
            errors.push_back("'limits' must be an object");
        } else {
            auto get_num = [&](const char* key, double def, double& dst) {
                if (!lim.contains(key)) {
                    dst = def;
                    return;
                }
                if (!lim[key].is_number()) {
                    errors.push_back(std::string("'limits.") + key + "' must be a number");
                    dst = def;
                    return;
                }
                dst = lim[key].get<double>();
            };
            double v = 0;
            get_num("max_rss_mb", 0, v);
            if (v < 0) errors.push_back("'limits.max_rss_mb' must be >= 0");
            m.max_rss_mb = static_cast<int>(v);
            get_num("max_cpu_s", 0, v);
            if (v < 0) errors.push_back("'limits.max_cpu_s' must be >= 0");
            m.max_cpu_s = static_cast<int>(v);
            get_num("timeout_s", 30.0, m.timeout_s);
            if (m.timeout_s <= 0) errors.push_back("'limits.timeout_s' must be > 0");
            get_num("prepare_timeout_s", 0, m.prepare_timeout_s);
            if (m.prepare_timeout_s < 0)
                errors.push_back("'limits.prepare_timeout_s' must be >= 0");
            get_num("run_timeout_s", 0, m.run_timeout_s);
            if (m.run_timeout_s < 0)
                errors.push_back("'limits.run_timeout_s' must be >= 0");
        }
    }
    return errors.empty();
}

struct AdapterScan {
    std::vector<AdapterManifest> adapters;
    std::vector<std::string> errors;
};

AdapterScan scan_adapters(const fs::path& dir) {
    AdapterScan out;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return out;
    std::vector<fs::path> manifests;
    for (auto it = fs::directory_iterator(dir, ec);
         it != fs::directory_iterator(); it.increment(ec)) {
        if (ec) break;
        std::error_code ec2;
        if (it->is_directory(ec2)) {
            const fs::path mp = it->path() / "adapter.json";
            if (fs::exists(mp, ec2)) manifests.push_back(mp);
        }
    }
    std::error_code ec3;
    if (fs::exists(dir / "adapter.json", ec3)) manifests.push_back(dir / "adapter.json");
    std::sort(manifests.begin(), manifests.end());
    for (const auto& mp : manifests) {
        AdapterManifest m;
        std::vector<std::string> errs;
        load_adapter_manifest(mp, m, errs);
        for (const auto& e : errs)
            out.errors.push_back(mp.generic_string() + ": " + e);
        if (!m.name.empty()) out.adapters.push_back(std::move(m));
    }
    for (std::size_t i = 0; i < out.adapters.size(); ++i) {
        for (std::size_t j = i + 1; j < out.adapters.size(); ++j) {
            if (out.adapters[i].name == out.adapters[j].name) {
                out.errors.push_back("adapter name collision: '" + out.adapters[i].name +
                                      "' in " +
                                      out.adapters[i].manifest_path.generic_string() +
                                      " and " +
                                      out.adapters[j].manifest_path.generic_string());
            }
        }
    }
    return out;
}

const AdapterManifest* find_adapter(const AdapterScan& scan, const std::string& name,
                                     std::string& error) {
    const AdapterManifest* found = nullptr;
    int count = 0;
    for (const auto& m : scan.adapters) {
        if (m.name == name) {
            ++count;
            found = &m;
        }
    }
    if (count == 0) {
        error = "adapter not found: " + name;
        return nullptr;
    }
    if (count > 1) {
        error = "adapter name collision for: " + name;
        return nullptr;
    }
    for (const auto& e : scan.errors) {
        if (e.find("'" + name + "'") != std::string::npos &&
            e.find("collision") != std::string::npos) {
            error = e;
            return nullptr;
        }
    }
    return found;
}

bool manifest_supports(const AdapterManifest& m, const CaseDef& c) {
    for (const auto& p : m.supports)
        if (glob_match(p, c.id)) return true;
    return false;
}

void set_file_readonly(const fs::path& p) {
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs != INVALID_FILE_ATTRIBUTES)
        (void)SetFileAttributesW(p.c_str(), attrs | FILE_ATTRIBUTE_READONLY);
#else
    (void)chmod(p.c_str(), 0444);
#endif
}

void write_adapter_inputs(const CaseDef& c, const fs::path& work_dir,
                           std::vector<std::uint8_t>& w, ActivationSet& act) {
    const fs::path in_dir = work_dir / "input";
    fs::create_directories(in_dir);
    fs::create_directories(work_dir / "output");
    w = make_weights(c.type, c.rows, c.k);
    act = make_activations(c.type, c.rows, c.tokens, c.k);
    write_file(work_dir / "case.json", case_to_json(c, 2, 10).dump(2) + "\n");
    write_file(in_dir / "weights.bin", bytes_of(w.data(), w.size()));
    write_file(in_dir / "activations.f32",
               bytes_of(act.x.data(), act.x.size() * sizeof(float)));
    write_file(in_dir / "a8_xq.bin", bytes_of(act.xq.data(), act.xq.size()));
    write_file(in_dir / "a8_sx.f32",
               bytes_of(act.sx.data(), act.sx.size() * sizeof(float)));
    write_file(in_dir / "a8_sumq.i32",
               bytes_of(act.sumq.data(), act.sumq.size() * sizeof(std::int32_t)));
    const auto* info = rocminfer::ops::type_info(c.type);
    json desc;
    desc["schema_version"] = kSchemaVersion;
    desc["case_id"] = c.id;
    desc["quant"] = c.quant;
    desc["type_id"] = c.type;
    desc["block_elems"] = info ? info->block_elems : 0;
    desc["block_bytes"] = info ? info->block_bytes : 0;
    desc["shape"] = {{"m", c.rows}, {"n", c.tokens}, {"k", c.k}};
    desc["files"] = {
        {{"name", "weights"}, {"file", "weights.bin"}, {"dtype", "ggml_block"},
         {"bytes", w.size()}},
        {{"name", "activations"}, {"file", "activations.f32"}, {"dtype", "f32"},
         {"shape", {c.tokens, c.k}}, {"bytes", act.x.size() * sizeof(float)}},
        {{"name", "a8_xq"}, {"file", "a8_xq.bin"}, {"dtype", "i8"},
         {"shape", {c.tokens, c.k}}, {"bytes", act.xq.size()}},
        {{"name", "a8_sx"}, {"file", "a8_sx.f32"}, {"dtype", "f32"},
         {"shape", {c.tokens, c.k / 32}}, {"bytes", act.sx.size() * sizeof(float)}},
        {{"name", "a8_sumq"}, {"file", "a8_sumq.i32"}, {"dtype", "i32"},
         {"shape", {c.tokens, c.k / 32}},
         {"bytes", act.sumq.size() * sizeof(std::int32_t)}},
    };
    write_file(in_dir / "tensor_descriptors.json", desc.dump(2) + "\n");
    for (const auto& entry : fs::directory_iterator(in_dir))
        if (entry.is_regular_file()) set_file_readonly(entry.path());
}

std::map<std::string, std::string> snapshot_work_files(const fs::path& work_dir) {
    std::map<std::string, std::string> out;
    std::error_code ec;
    if (!fs::exists(work_dir, ec)) return out;
    for (auto it = fs::recursive_directory_iterator(work_dir, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        std::error_code ec2;
        if (!it->is_regular_file(ec2)) continue;
        const std::string rel =
            fs::relative(it->path(), work_dir, ec2).generic_string();
        if (rel == "output" || rel.rfind("output/", 0) == 0) continue;
        const std::string bytes = read_file(it->path());
        out[rel] = sha256_hex(bytes.data(), bytes.size());
    }
    return out;
}

std::vector<std::string> check_write_confinement(
    const fs::path& work_dir, const std::map<std::string, std::string>& before) {
    std::vector<std::string> violations;
    std::map<std::string, std::string> after;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(work_dir, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        std::error_code ec2;
        if (!it->is_regular_file(ec2)) continue;
        const std::string rel =
            fs::relative(it->path(), work_dir, ec2).generic_string();
        if (rel == "output" || rel.rfind("output/", 0) == 0) continue;
        const std::string bytes = read_file(it->path());
        after[rel] = sha256_hex(bytes.data(), bytes.size());
    }
    for (const auto& kv : before) {
        const auto it = after.find(kv.first);
        if (it == after.end())
            violations.push_back("deleted outside output dir: " + kv.first);
        else if (it->second != kv.second)
            violations.push_back("modified outside output dir: " + kv.first);
    }
    for (const auto& kv : after) {
        if (before.find(kv.first) == before.end())
            violations.push_back("created outside output dir: " + kv.first);
    }
    return violations;
}

struct SubprocessResult {
    bool started = false;
    bool timed_out = false;
    int exit_code = -1;
    std::uint64_t wall_ns = 0;
    std::string stdout_text;
    std::string stderr_text;
    std::string error;
    bool job_object = false;
    bool mem_limit_enforced = false;
    bool cpu_limit_enforced = false;
    bool timeout_enforced = true;
    bool env_allowlist = true;
    bool stdout_captured = true;
    bool stderr_captured = true;
};

#ifdef _WIN32
std::string win_quote_arg(const std::string& arg) {
    if (arg.empty()) return "\"\"";
    if (arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
    std::string out = "\"";
    for (auto it = arg.begin();;) {
        int backslashes = 0;
        while (it != arg.end() && *it == '\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            out.append(static_cast<std::size_t>(backslashes) * 2, '\\');
            break;
        }
        if (*it == '"') {
            out.append(static_cast<std::size_t>(backslashes) * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(static_cast<std::size_t>(backslashes), '\\');
            out.push_back(*it);
        }
        ++it;
    }
    out.push_back('"');
    return out;
}

std::wstring widen_utf8(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()),
                                       nullptr, 0);
    std::wstring w(static_cast<std::size_t>(std::max(0, n)), L'\0');
    if (n > 0)
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

SubprocessResult run_sandboxed(const std::vector<std::string>& args, const fs::path& cwd,
                                const std::map<std::string, std::string>& env,
                                const AdapterManifest& m, const fs::path& log_dir,
                                const std::string& tag) {
    SubprocessResult res;
    const auto t0 = monotonic_ns();
    fs::create_directories(log_dir);
    const fs::path stdout_path = log_dir / ("_adapter_stdout_" + tag + ".log");
    const fs::path stderr_path = log_dir / ("_adapter_stderr_" + tag + ".log");
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE out_h = CreateFileW(widen_utf8(stdout_path.generic_string()).c_str(),
                                GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, nullptr);
    HANDLE err_h = CreateFileW(widen_utf8(stderr_path.generic_string()).c_str(),
                                GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, nullptr);
    HANDLE nul_h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                OPEN_EXISTING, 0, nullptr);
    if (out_h == INVALID_HANDLE_VALUE || err_h == INVALID_HANDLE_VALUE) {
        res.error = "failed to create adapter log files";
        if (out_h != INVALID_HANDLE_VALUE) CloseHandle(out_h);
        if (err_h != INVALID_HANDLE_VALUE) CloseHandle(err_h);
        if (nul_h != INVALID_HANDLE_VALUE) CloseHandle(nul_h);
        return res;
    }

    std::string cmdline;
    for (const auto& arg : args) {
        if (!cmdline.empty()) cmdline.push_back(' ');
        cmdline += win_quote_arg(arg);
    }
    std::wstring wcmd = widen_utf8(cmdline);
    std::vector<wchar_t> cmd_buf(wcmd.begin(), wcmd.end());
    cmd_buf.push_back(L'\0');

    std::wstring env_block;
    for (const auto& kv : env) {
        env_block += widen_utf8(kv.first + "=" + kv.second);
        env_block.push_back(L'\0');
    }
    if (env_block.empty()) env_block.push_back(L'\0');
    env_block.push_back(L'\0');

    const std::wstring wcwd = widen_utf8(cwd.generic_string());
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul_h;
    si.hStdOutput = out_h;
    si.hStdError = err_h;
    PROCESS_INFORMATION pi{};
    const DWORD flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT;
    const BOOL ok = CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, TRUE, flags,
                                    env_block.data(), wcwd.c_str(), &si, &pi);
    if (!ok) {
        res.error = "CreateProcessW failed: " + std::to_string(GetLastError());
        CloseHandle(out_h);
        CloseHandle(err_h);
        if (nul_h != INVALID_HANDLE_VALUE) CloseHandle(nul_h);
        return res;
    }
    res.started = true;

    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION eli{};
        eli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (m.max_rss_mb > 0) {
            eli.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            eli.ProcessMemoryLimit =
                static_cast<SIZE_T>(m.max_rss_mb) * 1024ull * 1024ull;
        }
        if (m.max_cpu_s > 0) {
            eli.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_TIME;
            eli.BasicLimitInformation.PerJobUserTimeLimit.QuadPart =
                10000000LL * static_cast<LONGLONG>(m.max_cpu_s);
        }
        if (SetInformationJobObject(job, JobObjectExtendedLimitInformation, &eli,
                                     sizeof(eli)) &&
            AssignProcessToJobObject(job, pi.hProcess)) {
            res.job_object = true;
            res.mem_limit_enforced = m.max_rss_mb > 0;
            res.cpu_limit_enforced = m.max_cpu_s > 0;
        }
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);

    const DWORD timeout_ms = static_cast<DWORD>(
        std::max(1.0, std::ceil((m.run_timeout_s > 0 ? m.run_timeout_s : m.timeout_s) *
                                  1000.0)));
    const DWORD wr = WaitForSingleObject(pi.hProcess, timeout_ms);
    if (wr == WAIT_TIMEOUT) {
        res.timed_out = true;
        if (job) (void)TerminateJobObject(job, 124);
        else (void)TerminateProcess(pi.hProcess, 124);
        (void)WaitForSingleObject(pi.hProcess, 5000);
    }
    DWORD ec = 0;
    if (GetExitCodeProcess(pi.hProcess, &ec)) res.exit_code = static_cast<int>(ec);
    CloseHandle(pi.hProcess);
    if (job) CloseHandle(job);
    CloseHandle(out_h);
    CloseHandle(err_h);
    if (nul_h != INVALID_HANDLE_VALUE) CloseHandle(nul_h);

    res.wall_ns = monotonic_ns() - t0;
    std::error_code ec2;
    if (fs::exists(stdout_path, ec2)) res.stdout_text = read_file(stdout_path);
    if (fs::exists(stderr_path, ec2)) res.stderr_text = read_file(stderr_path);
    fs::remove(stdout_path, ec2);
    fs::remove(stderr_path, ec2);
    return res;
}
#else
SubprocessResult run_sandboxed(const std::vector<std::string>& args, const fs::path& cwd,
                                const std::map<std::string, std::string>& env,
                                const AdapterManifest& m, const fs::path& log_dir,
                                const std::string& tag) {
    SubprocessResult res;
    const auto t0 = monotonic_ns();
    fs::create_directories(log_dir);
    const fs::path stdout_path = log_dir / ("_adapter_stdout_" + tag + ".log");
    const fs::path stderr_path = log_dir / ("_adapter_stderr_" + tag + ".log");
    if (args.empty()) {
        res.error = "empty adapter command";
        return res;
    }
    std::vector<std::string> env_strings;
    for (const auto& kv : env) env_strings.push_back(kv.first + "=" + kv.second);
    std::vector<char*> envp;
    for (auto& s : env_strings) envp.push_back(s.data());
    envp.push_back(nullptr);
    std::vector<char*> argv;
    std::vector<std::string> args_copy = args;
    for (auto& s : args_copy) argv.push_back(s.data());
    argv.push_back(nullptr);
    const int out_fd =
        open(stdout_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    const int err_fd =
        open(stderr_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0 || err_fd < 0) {
        res.error = "failed to create adapter log files";
        if (out_fd >= 0) close(out_fd);
        if (err_fd >= 0) close(err_fd);
        return res;
    }
    const pid_t pid = fork();
    if (pid < 0) {
        res.error = "fork failed";
        close(out_fd);
        close(err_fd);
        return res;
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        if (chdir(cwd.c_str()) != 0) _exit(126);
        if (m.max_rss_mb > 0) {
            struct rlimit rl;
            rl.rlim_cur = rl.rlim_max =
                static_cast<rlim_t>(m.max_rss_mb) * 1024ull * 1024ull;
            (void)setrlimit(RLIMIT_AS, &rl);
        }
        if (m.max_cpu_s > 0) {
            struct rlimit rl;
            rl.rlim_cur = rl.rlim_max = static_cast<rlim_t>(m.max_cpu_s);
            (void)setrlimit(RLIMIT_CPU, &rl);
        }
        dup2(out_fd, STDOUT_FILENO);
        dup2(err_fd, STDERR_FILENO);
        close(out_fd);
        close(err_fd);
        execve(argv[0], argv.data(), envp.data());
        _exit(127);
    }
    res.started = true;
    res.job_object = true;
    res.mem_limit_enforced = m.max_rss_mb > 0;
    res.cpu_limit_enforced = m.max_cpu_s > 0;
    const double timeout_s = m.run_timeout_s > 0 ? m.run_timeout_s : m.timeout_s;
    bool done = false;
    int status = 0;
    while (!done) {
        const pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            done = true;
            break;
        }
        if (monotonic_ns() - t0 >= static_cast<std::uint64_t>(timeout_s * 1e9)) {
            res.timed_out = true;
            kill(-pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            done = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
    close(out_fd);
    close(err_fd);
    res.wall_ns = monotonic_ns() - t0;
    std::error_code ec;
    if (fs::exists(stdout_path, ec)) res.stdout_text = read_file(stdout_path);
    if (fs::exists(stderr_path, ec)) res.stderr_text = read_file(stderr_path);
    fs::remove(stdout_path, ec);
    fs::remove(stderr_path, ec);
    return res;
}
#endif

struct AdapterResult {
    bool present = false;
    bool valid = false;
    bool cleanup_ok = false;
    bool has_allocated = false;
    bool has_freed = false;
    std::uint64_t allocated_bytes = 0;
    std::uint64_t freed_bytes = 0;
    std::string status;
    std::string error_code;
    std::string detail;
    std::string parse_error;
    json raw;
};

AdapterResult read_adapter_result(const fs::path& output_dir) {
    AdapterResult r;
    const fs::path p = output_dir / "result.json";
    std::error_code ec;
    if (!fs::exists(p, ec)) return r;
    r.present = true;
    try {
        r.raw = load_json(p);
    } catch (const std::exception& e) {
        r.parse_error = e.what();
        return r;
    }
    if (!r.raw.is_object() || !r.raw.contains("status") ||
        !r.raw["status"].is_string()) {
        r.parse_error = "result.json missing string 'status'";
        return r;
    }
    r.status = r.raw["status"].get<std::string>();
    r.error_code = r.raw.value("error_code", std::string());
    r.detail = r.raw.value("detail", std::string());
    if (r.raw.contains("allocated_bytes") && r.raw["allocated_bytes"].is_number()) {
        r.has_allocated = true;
        r.allocated_bytes = r.raw["allocated_bytes"].get<std::uint64_t>();
    } else if (r.raw.contains("prepare") && r.raw["prepare"].is_object() &&
               r.raw["prepare"].contains("allocated_bytes") &&
               r.raw["prepare"]["allocated_bytes"].is_number()) {
        r.has_allocated = true;
        r.allocated_bytes = r.raw["prepare"]["allocated_bytes"].get<std::uint64_t>();
    }
    if (r.raw.contains("freed_bytes") && r.raw["freed_bytes"].is_number()) {
        r.has_freed = true;
        r.freed_bytes = r.raw["freed_bytes"].get<std::uint64_t>();
    } else if (r.raw.contains("cleanup") && r.raw["cleanup"].is_object() &&
               r.raw["cleanup"].contains("freed_bytes") &&
               r.raw["cleanup"]["freed_bytes"].is_number()) {
        r.has_freed = true;
        r.freed_bytes = r.raw["cleanup"]["freed_bytes"].get<std::uint64_t>();
    }
    r.cleanup_ok = r.has_allocated && r.has_freed && r.allocated_bytes == r.freed_bytes;
    r.valid = true;
    return r;
}

bool validate_adapter_jtag(const fs::path& path, int& records, std::string& error) {
    records = 0;
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        error = "adapter jtag.jsonl missing";
        return false;
    }
    const std::string text = read_file(path);
    std::istringstream is(text);
    std::string line;
    bool first = true;
    while (std::getline(is, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        json j;
        try {
            j = json::parse(line);
        } catch (const std::exception& e) {
            error = std::string("adapter jtag parse error: ") + e.what();
            return false;
        }
        if (first) {
            if (j.value("schema_version", std::string()) != kSchemaVersion) {
                error = "adapter jtag header schema_version mismatch";
                return false;
            }
            if (j.value("type", std::string()) != "header") {
                error = "adapter jtag first line is not a header";
                return false;
            }
            first = false;
        } else {
            if (!j.is_object() || !j.contains("name")) {
                error = "adapter jtag record missing 'name'";
                return false;
            }
            ++records;
        }
    }
    if (first) {
        error = "adapter jtag.jsonl has no header";
        return false;
    }
    return true;
}

struct AdapterCaseOutcome {
    Verdict verdict = Verdict::FAIL;
    int exit_code = 1;
    bool passed = false;
    bool unsupported = false;
    std::string reason;
    double max_diff = 0.0;
    double peak = 0.0;
    double tolerance = 0.0;
    bool deterministic = true;
    bool cleanup_ok = false;
    int repeat = 1;
    std::uint64_t wall_ns = 0;
    std::string stdout_text;
    std::string stderr_text;
    std::string adapter_stdout;
    std::string adapter_stderr;
    std::vector<std::string> write_violations;
    json sandbox;
    json adapter_result;
    bool adapter_jtag_valid = false;
    int adapter_jtag_records = 0;
    std::string adapter_jtag_error;
    std::vector<float> output;
    std::string output_sha256;
};

Verdict adapter_error_verdict(const std::string& code, int& exit_code) {
    if (code == "UNSUPPORTED") {
        exit_code = 5;
        return Verdict::UNSUPPORTED;
    }
    if (code == "BUILD_FAIL") {
        exit_code = 3;
        return Verdict::BUILD_FAIL;
    }
    if (code == "LOAD_FAIL") {
        exit_code = 4;
        return Verdict::LOAD_FAIL;
    }
    if (code == "TIMEOUT") {
        exit_code = 6;
        return Verdict::TIMEOUT;
    }
    if (code == "OOM") {
        exit_code = 8;
        return Verdict::OOM;
    }
    exit_code = 1;
    return Verdict::FAIL;
}

AdapterCaseOutcome run_adapter_case(HarnessState& hs, const AdapterManifest& m,
                                     const CaseDef& c, const fs::path& work_dir,
                                     int repeat) {
    AdapterCaseOutcome out;
    out.repeat = std::max(1, repeat);
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    fs::create_directories(work_dir);
    std::vector<std::uint8_t> w;
    ActivationSet act;
    write_adapter_inputs(c, work_dir, w, act);
    const auto before = snapshot_work_files(work_dir);

    std::vector<float> first_output;
    bool first_output_valid = false;
    bool protocol_ok = true;
    bool timed_out_any = false;
    bool started_failed = false;
    AdapterResult last_result;
    SubprocessResult last_sub;

    for (int r = 0; r < out.repeat; ++r) {
        fs::remove_all(work_dir / "output", ec);
        fs::create_directories(work_dir / "output");
        std::vector<std::string> args = adapter_command_args(m);
        std::error_code abs_ec;
        const fs::path abs_work = fs::absolute(work_dir, abs_ec).lexically_normal();
        args.push_back("--case");
        args.push_back((abs_work / "case.json").generic_string());
        args.push_back("--input");
        args.push_back((abs_work / "input").generic_string());
        args.push_back("--output");
        args.push_back((abs_work / "output").generic_string());
        SubprocessResult sub =
            run_sandboxed(args, work_dir, m.env, m, work_dir.parent_path(),
                           std::to_string(r));
        last_sub = sub;
        out.wall_ns += sub.wall_ns;
        if (!out.stdout_text.empty()) out.stdout_text += "\n";
        out.stdout_text += sub.stdout_text;
        if (!out.stderr_text.empty()) out.stderr_text += "\n";
        out.stderr_text += sub.stderr_text;
        out.adapter_stdout = sub.stdout_text;
        out.adapter_stderr = sub.stderr_text;
        json allow_keys = json::array();
        for (const auto& kv : m.env) allow_keys.push_back(kv.first);
        out.sandbox = {
            {"platform",
#ifdef _WIN32
             "windows_job_object"
#else
             "posix_rlimit"
#endif
            },
            {"job_object", sub.job_object},
            {"env_allowlist_count", m.env.size()},
            {"env_allowlist_keys", allow_keys},
            {"env_allowlist_enforced", sub.env_allowlist},
            {"cwd", work_dir.generic_string()},
            {"input_read_only", "readonly_attribute_plus_post_hoc_hash"},
            {"write_confinement", "post_hoc_output_dir_only"},
            {"network_requested", m.network},
            {"network_enforced", false},
            {"limits",
             {{"max_rss_mb", m.max_rss_mb},
              {"max_cpu_s", m.max_cpu_s},
              {"timeout_s", m.timeout_s},
              {"prepare_timeout_s", m.prepare_timeout_s},
              {"run_timeout_s", m.run_timeout_s}}},
            {"memory_limit_enforced", sub.mem_limit_enforced},
            {"cpu_limit_enforced", sub.cpu_limit_enforced},
            {"timeout_enforced", sub.timeout_enforced},
            {"stdout_captured", sub.stdout_captured},
            {"stderr_captured", sub.stderr_captured},
            {"enforcement", "partial"},
            {"enforced",
             {"env_allowlist", "working_directory", "output_redirection",
              "stdout_stderr_capture", "timeout_process_tree_kill",
              "memory_limit_if_requested", "cpu_limit_if_requested",
              "input_hash_postcheck", "write_confinement_postcheck"}},
            {"not_enforced",
             {"network_block",
              "kernel_level_read_only_acl"}},
            {"release_gate_eligible", false},
        };
        if (sub.timed_out) {
            timed_out_any = true;
            out.verdict = Verdict::TIMEOUT;
            out.exit_code = 6;
            out.reason = "adapter process timed out and the process tree was killed";
            protocol_ok = false;
            break;
        }
        if (!sub.started) {
            started_failed = true;
            out.verdict = Verdict::LOAD_FAIL;
            out.exit_code = 4;
            out.reason = "adapter could not start: " + sub.error;
            protocol_ok = false;
            break;
        }
        AdapterResult res = read_adapter_result(work_dir / "output");
        last_result = res;
        out.adapter_result = res.raw;
        if (!res.present || !res.valid) {
            out.verdict = Verdict::FAIL;
            out.exit_code = 1;
            out.reason = "adapter did not write a valid result.json" +
                          (res.parse_error.empty() ? "" : ": " + res.parse_error);
            protocol_ok = false;
            break;
        }
        if (res.status != "ok") {
            out.verdict = adapter_error_verdict(res.error_code, out.exit_code);
            out.unsupported = (res.error_code == "UNSUPPORTED");
            out.reason = "adapter result status=" + res.status +
                          " error_code=" + res.error_code +
                          (res.detail.empty() ? "" : " detail=" + res.detail);
            protocol_ok = false;
            break;
        }
        if (sub.exit_code != 0) {
            out.verdict = Verdict::FAIL;
            out.exit_code = 1;
            out.reason = "adapter exited with code " +
                          std::to_string(sub.exit_code) +
                          " while reporting status=ok";
            protocol_ok = false;
            break;
        }
        if (!res.has_allocated || !res.has_freed) {
            out.verdict = Verdict::FAIL;
            out.exit_code = 1;
            out.reason = "result.json missing allocated_bytes/freed_bytes cleanup fields";
            protocol_ok = false;
            break;
        }
        if (!res.cleanup_ok) {
            out.verdict = Verdict::FAIL;
            out.exit_code = 1;
            out.reason = "cleanup freed_bytes (" +
                          std::to_string(res.freed_bytes) +
                          ") != allocated_bytes (" +
                          std::to_string(res.allocated_bytes) + ")";
            protocol_ok = false;
            break;
        }
        out.cleanup_ok = true;
        const fs::path out_file = work_dir / "output" / "outputs" / "output.f32";
        if (!fs::exists(out_file, ec)) {
            out.verdict = Verdict::FAIL;
            out.exit_code = 1;
            out.reason = "adapter did not write outputs/output.f32";
            protocol_ok = false;
            break;
        }
        const std::string obytes = read_file(out_file);
        if (obytes.size() != std::size_t(c.tokens) * std::size_t(c.rows) * sizeof(float)) {
            out.verdict = Verdict::FAIL;
            out.exit_code = 1;
            out.reason = "adapter output size " + std::to_string(obytes.size()) +
                          " != expected " +
                          std::to_string(std::size_t(c.tokens) * std::size_t(c.rows) *
                                          sizeof(float));
            protocol_ok = false;
            break;
        }
        out.output = parse_f32(obytes);
        out.output_sha256 = sha256_hex(obytes.data(), obytes.size());
        if (r == 0) {
            first_output = out.output;
            first_output_valid = true;
        } else if (obytes != bytes_of(first_output.data(),
                                      first_output.size() * sizeof(float))) {
            out.deterministic = false;
            out.verdict = Verdict::NONDETERMINISTIC;
            out.exit_code = 7;
            out.reason = "adapter output differs across identical runs";
            protocol_ok = false;
            break;
        }
    }

    if (protocol_ok && first_output_valid) {
        std::string jtag_err;
        out.adapter_jtag_valid =
            validate_adapter_jtag(work_dir / "output" / "jtag.jsonl",
                                   out.adapter_jtag_records, jtag_err);
        out.adapter_jtag_error = jtag_err;
        if (!out.adapter_jtag_valid) {
            out.verdict = Verdict::FAIL;
            out.exit_code = 1;
            out.reason = jtag_err;
        } else {
            const std::vector<double> ref = reference_matmul(c, w, act, m.impl);
            double peak = 0.0, max_abs = 0.0;
            for (std::size_t i = 0; i < first_output.size(); ++i) {
                peak = std::max(peak, std::fabs(ref[i]));
                max_abs = std::max(max_abs, std::fabs(double(first_output[i]) - ref[i]));
            }
            out.peak = peak;
            out.tolerance = c.atol + c.rtol * peak;
            out.max_diff = max_abs;
            out.passed = std::isfinite(max_abs) && max_abs <= out.tolerance;
            out.verdict = out.passed ? Verdict::PASS : Verdict::FAIL;
            out.exit_code = out.passed ? 0 : 1;
            if (!out.passed)
                out.reason = "adapter output max_diff " + std::to_string(max_abs) +
                              " > tolerance " + std::to_string(out.tolerance);
        }
    }
    if (protocol_ok && !first_output_valid) {
        out.verdict = Verdict::FAIL;
        out.exit_code = 1;
        out.reason = "adapter produced no output";
    }
    out.write_violations = check_write_confinement(work_dir, before);
    if (!out.write_violations.empty()) {
        out.verdict = Verdict::FAIL;
        out.exit_code = 1;
        out.reason = "sandbox write confinement violation: " + out.write_violations[0];
    }
    (void)timed_out_any;
    (void)started_failed;
    return out;
}

std::string adapter_manifest_sha256(const AdapterManifest& m) {
    const std::string bytes = read_file(m.manifest_path);
    return sha256_hex(bytes.data(), bytes.size());
}

int cmd_adapter(HarnessState& hs, const Args& a) {
    const std::string sub = a.positional.empty() ? "list" : a.positional[0];
    const fs::path adapters_dir = a.get("--adapters-dir", "adapters");
    const AdapterScan scan = scan_adapters(adapters_dir);
    if (sub == "list") {
        hs.out("name,version,kind,impl,thread_safety,network,supports,manifest");
        for (const auto& m : scan.adapters) {
            std::string sup;
            for (const auto& s : m.supports) {
                if (!sup.empty()) sup += "|";
                sup += s;
            }
            hs.out(m.name + "," + m.version + "," + m.kind + "," + m.impl + "," +
                   m.thread_safety + "," + (m.network ? "true" : "false") + "," + sup +
                   "," + m.manifest_path.generic_string());
        }
        for (const auto& e : scan.errors) hs.out("manifest_error: " + e);
        return 0;
    }
    if (sub == "validate") {
        const std::string name = a.positional.size() > 1 ? a.positional[1]
                                                          : a.get("--name");
        if (name.empty()) {
            hs.err("usage: rocminfer_harness adapter validate <name> [--adapters-dir dir]");
            return 2;
        }
        std::string err;
        const AdapterManifest* m = find_adapter(scan, name, err);
        if (!m) {
            hs.err("error: " + err);
            return verdict_exit(Verdict::LOAD_FAIL);
        }
        AdapterManifest tmp;
        std::vector<std::string> errs;
        load_adapter_manifest(m->manifest_path, tmp, errs);
        if (!errs.empty()) {
            hs.out("adapter " + name + ": INVALID");
            for (const auto& e : errs) hs.out("  " + e);
            return 1;
        }
        hs.out("adapter " + name + ": VALID schema_version=" + tmp.schema_version +
               " version=" + tmp.version + " kind=" + tmp.kind +
               " thread_safety=" + tmp.thread_safety +
               " manifest=" + tmp.manifest_path.generic_string());
        return 0;
    }
    if (sub == "conformance") {
        const std::string name = a.positional.size() > 1 ? a.positional[1]
                                                          : a.get("--name");
        if (name.empty()) {
            hs.err("usage: rocminfer_harness adapter conformance <name> [--adapters-dir dir]");
            return 2;
        }
        std::string err;
        const AdapterManifest* m = find_adapter(scan, name, err);
        if (!m) {
            hs.err("error: " + err);
            return verdict_exit(Verdict::LOAD_FAIL);
        }
        std::vector<std::string> errs;
        AdapterManifest tmp;
        load_adapter_manifest(m->manifest_path, tmp, errs);
        if (!errs.empty()) {
            hs.out("adapter conformance " + name + ": INVALID");
            for (const auto& e : errs) hs.out("  " + e);
            return 1;
        }
        fs::create_directories(hs.state_dir);
        const fs::path marker_dir = hs.state_dir / "adapter_conformance";
        fs::create_directories(marker_dir);
        const fs::path marker_path = marker_dir / (name + ".json");
        const fs::path out_dir = a.has("--out")
            ? fs::path(a.get("--out"))
            : marker_dir / name;
        fs::create_directories(out_dir);

        std::vector<std::string> case_ids = a.all("--case");
        if (case_ids.empty()) {
            case_ids = {"C.matmul.f32.m64n32k256.warm.t1",
                         "C.matmul.ptq1_0.m64n32k256.warm.t1"};
        }
        std::string negative_case;
        for (const auto& c : hs.cases) {
            if (!manifest_supports(*m, c)) {
                negative_case = c.id;
                break;
            }
        }
        json case_rows = json::array();
        bool all_ok = true;
        std::vector<json> jtag_records;
        int idx = 0;
        for (const auto& cid : case_ids) {
            const CaseDef* c = find_case(hs.cases, cid);
            if (!c) {
                hs.err("error: unknown conformance case " + cid);
                return 4;
            }
            const bool declared = manifest_supports(*m, *c);
            const fs::path work = out_dir / "cases" / cid;
            AdapterCaseOutcome oc = run_adapter_case(hs, *m, *c, work, 2);
            json row;
            row["case_id"] = cid;
            row["declared_supported"] = declared;
            row["verdict"] = verdict_name(oc.verdict);
            row["expected_verdict"] = declared ? "PASS" : "UNSUPPORTED";
            row["max_diff"] = oc.max_diff;
            row["tolerance"] = oc.tolerance;
            row["cleanup_ok"] = oc.cleanup_ok;
            row["deterministic"] = oc.deterministic;
            row["adapter_jtag_valid"] = oc.adapter_jtag_valid;
            row["adapter_jtag_records"] = oc.adapter_jtag_records;
            row["sandbox"] = oc.sandbox;
            row["reason"] = oc.reason;
            bool ok = declared ? (oc.verdict == Verdict::PASS)
                                : (oc.verdict == Verdict::UNSUPPORTED);
            if (declared && !oc.cleanup_ok) ok = false;
            row["pass"] = ok;
            if (!ok) all_ok = false;
            case_rows.push_back(row);

            json jr;
            jr["schema_version"] = kSchemaVersion;
            jr["name"] = "J-CONFORMANCE";
            jr["stage"] = std::string(1, c->stage);
            jr["component"] = c->component;
            jr["impl"] = name;
            jr["case"] = c->id;
            jr["bytes_in"] = 0;
            jr["bytes_out"] = 0;
            jr["calls"] = 2;
            jr["ns"] = static_cast<double>(oc.wall_ns);
            jr["checksum"] = oc.output_sha256;
            jr["aux"] = {{"adapter", name},
                          {"version", m->version},
                          {"declared_supported", declared},
                          {"expected_verdict", declared ? "PASS" : "UNSUPPORTED"},
                          {"observed_verdict", verdict_name(oc.verdict)},
                          {"pass", ok},
                          {"reason", oc.reason}};
            jtag_records.push_back(jr);

            hs.out("conformance " + cid + ": " +
                   (ok ? "PASS" : "FAIL") + " declared_supported=" +
                   (declared ? "1" : "0") + " expected=" +
                   (declared ? "PASS" : "UNSUPPORTED") + " observed=" +
                   verdict_name(oc.verdict) +
                   (oc.reason.empty() ? "" : " reason=" + oc.reason));
            ++idx;
        }
        // Negative cross-check: an undeclared case must be rejected as UNSUPPORTED.
        if (!negative_case.empty()) {
            const CaseDef* c = find_case(hs.cases, negative_case);
            const fs::path work = out_dir / "cases" / negative_case;
            AdapterCaseOutcome oc = run_adapter_case(hs, *m, *c, work, 1);
            json row;
            row["case_id"] = negative_case;
            row["declared_supported"] = false;
            row["verdict"] = verdict_name(oc.verdict);
            row["expected_verdict"] = "UNSUPPORTED";
            row["max_diff"] = oc.max_diff;
            row["tolerance"] = oc.tolerance;
            row["cleanup_ok"] = oc.cleanup_ok;
            row["deterministic"] = oc.deterministic;
            row["adapter_jtag_valid"] = oc.adapter_jtag_valid;
            row["adapter_jtag_records"] = oc.adapter_jtag_records;
            row["sandbox"] = oc.sandbox;
            row["reason"] = oc.reason;
            const bool ok = oc.verdict == Verdict::UNSUPPORTED;
            row["pass"] = ok;
            if (!ok) all_ok = false;
            case_rows.push_back(row);
            json jr;
            jr["schema_version"] = kSchemaVersion;
            jr["name"] = "J-CONFORMANCE";
            jr["stage"] = std::string(1, c->stage);
            jr["component"] = c->component;
            jr["impl"] = name;
            jr["case"] = c->id;
            jr["bytes_in"] = 0;
            jr["bytes_out"] = 0;
            jr["calls"] = 1;
            jr["ns"] = static_cast<double>(oc.wall_ns);
            jr["checksum"] = oc.output_sha256;
            jr["aux"] = {{"adapter", name},
                          {"version", m->version},
                          {"declared_supported", false},
                          {"expected_verdict", "UNSUPPORTED"},
                          {"observed_verdict", verdict_name(oc.verdict)},
                          {"pass", ok},
                          {"reason", oc.reason}};
            jtag_records.push_back(jr);
            hs.out("conformance " + negative_case + ": " + (ok ? "PASS" : "FAIL") +
                   " declared_supported=0 expected=UNSUPPORTED observed=" +
                   verdict_name(oc.verdict) +
                   (oc.reason.empty() ? "" : " reason=" + oc.reason));
        }
        const Verdict verdict = all_ok ? Verdict::PASS : Verdict::FAIL;
        json report;
        report["schema_version"] = kSchemaVersion;
        report["case_id"] = "A.adapter." + name + ".conformance";
        report["impl"] = name;
        report["machine_id"] = hs.machine_id;
        report["jtag_file"] = "jtag.jsonl";
        report["timestamp"] = timestamp_utc();
        report["verdict"] = verdict_name(verdict);
        report["next_actions"] = json::array();
        report["verify"] = {
            {"pass", all_ok},
            {"max_diff", 0.0},
            {"tolerance", {{"mode", "adapter_conformance"}}},
            {"reference", "o0_f64"},
            {"checksum", ""},
        };
        report["perf"] = perf_to_json(TimedRun{}, 0, 0, 1, "warm");
        report["adapter"] = {
            {"name", name},
            {"version", m->version},
            {"kind", m->kind},
            {"impl", m->impl},
            {"thread_safety", m->thread_safety},
            {"network", m->network},
            {"manifest", m->manifest_path.generic_string()},
            {"manifest_sha256", adapter_manifest_sha256(*m)},
            {"sandbox", case_rows.empty() ? json::object() : case_rows[0]["sandbox"]},
            {"release_gate_eligible", false},
        };
        report["conformance"] = {
            {"pass", all_ok},
            {"cases_total", static_cast<int>(case_rows.size())},
            {"cases_passed",
             [&]() {
                 int n = 0;
                 for (const auto& row : case_rows)
                     if (row.value("pass", false)) ++n;
                 return n;
             }()},
            {"cases", case_rows},
        };
        write_file(out_dir / "report.json", report.dump(2) + "\n");
        write_file(out_dir / "report.md", render_report_md(report));
        write_jtag(out_dir / "jtag.jsonl", jtag_records);
        if (all_ok) {
            json marker = report;
            marker["conformance_marker"] = true;
            write_file(marker_path, marker.dump(2) + "\n");
        } else {
            std::error_code ec;
            fs::remove(marker_path, ec);
        }
        hs.out("[harness] adapter conformance name=" + name + " verdict=" +
               verdict_name(verdict) + " exit=" +
               std::to_string(verdict_exit(verdict)));
        hs.out("artifacts: " + out_dir.generic_string());
        write_logs(out_dir, hs);
        return verdict_exit(verdict);
    }
    if (sub == "run") {
        const std::string name = a.positional.size() > 1 ? a.positional[1]
                                                          : a.get("--name");
        const std::string case_id = a.get("--case");
        if (name.empty()) {
            hs.err("error: --name required");
            return 2;
        }
        if (case_id.empty()) {
            hs.err("error: --case required");
            return 4;
        }
        const CaseDef* c = find_case(hs.cases, case_id);
        if (!c) {
            hs.err("error: unknown case " + case_id);
            return 4;
        }
        std::string err;
        const AdapterManifest* m = find_adapter(scan, name, err);
        if (!m) {
            hs.err("error: " + err);
            return verdict_exit(Verdict::LOAD_FAIL);
        }
        std::vector<std::string> errs;
        AdapterManifest tmp;
        load_adapter_manifest(m->manifest_path, tmp, errs);
        if (!errs.empty()) {
            hs.err("error: invalid adapter manifest: " + errs.front());
            return verdict_exit(Verdict::LOAD_FAIL);
        }
        fs::create_directories(hs.state_dir);
        const fs::path out_dir = a.has("--out")
            ? fs::path(a.get("--out"))
            : hs.state_dir /
                  (timestamp_compact() + "_adapter_" + name + "_" + c->id);
        fs::create_directories(out_dir);
        const fs::path env_path = hs.state_dir / "env.json";
        const fs::path cal_path = hs.state_dir / "calibration.json";
        const Calibration cal = load_or_measure_calibration(
            hs.device.facts(), hs.machine_id, hs.stream->handle(), hs.state_dir);
        write_file(env_path, env_to_json(hs.device.facts(), hs.machine_id,
                                          cal_path.generic_string()).dump(2) + "\n");

        auto write_adapter_failure_report = [&](Verdict v, const std::string& reason) {
            json report;
            report["schema_version"] = kSchemaVersion;
            report["case_id"] = c->id;
            report["impl"] = name;
            report["machine_id"] = hs.machine_id;
            report["jtag_file"] = "jtag.jsonl";
            report["timestamp"] = timestamp_utc();
            report["verdict"] = verdict_name(v);
            report["next_actions"] = json::array();
            report["verify"] = json::object();
            report["perf"] = json::object();
            report["failure"] = {{"kind", verdict_name(v)}, {"reason", reason}};
            report["adapter"] = {
                {"name", name},
                {"version", m->version},
                {"kind", m->kind},
                {"impl", m->impl},
                {"thread_safety", m->thread_safety},
                {"manifest", m->manifest_path.generic_string()},
                {"manifest_sha256", adapter_manifest_sha256(*m)},
            };
            write_file(out_dir / "report.json", report.dump(2) + "\n");
            write_file(out_dir / "report.md", render_report_md(report));
            write_jtag(out_dir / "jtag.jsonl", {});
        };

        const bool declared = manifest_supports(*m, *c);
        {
            // Log the supports() selection in env.json (R25).
            json env = load_json(env_path);
            env["adapter_selection"] = {{"name", name},
                                          {"case_id", c->id},
                                          {"declared_supported", declared},
                                          {"reason",
                                           declared ? ""
                                                    : "supports() returned false"}};
            write_file(env_path, env.dump(2) + "\n");
        }
        if (!declared) {
            write_adapter_failure_report(
                Verdict::UNSUPPORTED,
                "adapter '" + name + "' supports() returned false for " + c->id);
            hs.out("[harness] adapter run name=" + name + " case=" + c->id +
                   " verdict=UNSUPPORTED exit=5");
            hs.out("artifacts: " + out_dir.generic_string());
            return verdict_exit(Verdict::UNSUPPORTED);
        }
        const fs::path marker_path =
            hs.state_dir / "adapter_conformance" / (name + ".json");
        bool conformed = false;
        if (fs::exists(marker_path)) {
            try {
                json marker = load_json(marker_path);
                conformed = marker.value("verdict", std::string()) == "PASS" &&
                            marker.value("adapter", json::object())
                                    .value("manifest_sha256", std::string()) ==
                                adapter_manifest_sha256(*m);
            } catch (...) {
                conformed = false;
            }
        }
        if (!conformed && !a.has("--allow-unconformed")) {
            write_adapter_failure_report(
                Verdict::UNSUPPORTED,
                "adapter '" + name +
                    "' has no valid conformance record (run: rocminfer_harness adapter "
                    "conformance " + name + ")");
            hs.out("[harness] adapter run name=" + name + " case=" + c->id +
                   " verdict=UNSUPPORTED exit=5");
            hs.out("artifacts: " + out_dir.generic_string());
            return verdict_exit(Verdict::UNSUPPORTED);
        }

        const int repeat = std::max(1, a.get_int("--repeat", 2));
        const fs::path work_dir = out_dir / "work";
        AdapterCaseOutcome oc = run_adapter_case(hs, *m, *c, work_dir, repeat);
        Verdict verdict = oc.verdict;
        bool release_gate_eligible =
            oc.sandbox.value("enforcement", std::string()) == "full";
        if (a.has("--release-gate") && !release_gate_eligible) {
            verdict = Verdict::UNVERIFIED_COVERAGE;
        }
        json report;
        report["schema_version"] = kSchemaVersion;
        report["case_id"] = c->id;
        report["impl"] = name;
        report["machine_id"] = hs.machine_id;
        report["jtag_file"] = "jtag.jsonl";
        report["timestamp"] = timestamp_utc();
        report["env_file"] = env_path.generic_string();
        report["calibration_file"] = cal_path.generic_string();
        report["verdict"] = verdict_name(verdict);
        report["next_actions"] = json::array();
        report["verify"] = {
            {"pass", oc.passed},
            {"max_diff", oc.max_diff},
            {"peak", oc.peak},
            {"tolerance", {{"mode", "abs_rel"},
                            {"atol", c->atol},
                            {"rtol", c->rtol},
                            {"max", oc.tolerance}}},
            {"reference", "o0_f64"},
            {"checksum", oc.output_sha256},
        };
        report["perf"] = {
            {"median_ns", static_cast<double>(oc.wall_ns) / std::max(1, repeat)},
            {"min_ns", static_cast<double>(oc.wall_ns) / std::max(1, repeat)},
            {"p95_ns", static_cast<double>(oc.wall_ns) / std::max(1, repeat)},
            {"mean_ns", static_cast<double>(oc.wall_ns) / std::max(1, repeat)},
            {"stddev_ns", 0.0},
            {"mad_ns", 0.0},
            {"cv_pct", 0.0},
            {"ci95_ns", {static_cast<double>(oc.wall_ns) / std::max(1, repeat),
                          static_cast<double>(oc.wall_ns) / std::max(1, repeat)}},
            {"runs", repeat},
            {"warmup", 0},
            {"throughput", {{"tops", 0.0}, {"gbps", 0.0}}},
            {"bytes", 0},
            {"bytes_in", 0},
            {"bytes_out", 0},
            {"calls", repeat},
            {"threads", 1},
            {"cache_mode", "warm"},
            {"samples_ns", json::array()},
        };
        report["adapter"] = {
            {"name", name},
            {"version", m->version},
            {"kind", m->kind},
            {"impl", m->impl},
            {"thread_safety", m->thread_safety},
            {"network", m->network},
            {"manifest", m->manifest_path.generic_string()},
            {"manifest_sha256", adapter_manifest_sha256(*m)},
            {"conformed", conformed},
            {"sandbox", oc.sandbox},
            {"release_gate_eligible", release_gate_eligible},
            {"cleanup_ok", oc.cleanup_ok},
            {"deterministic", oc.deterministic},
            {"repeat", repeat},
            {"adapter_jtag_valid", oc.adapter_jtag_valid},
            {"adapter_jtag_records", oc.adapter_jtag_records},
            {"adapter_jtag_error", oc.adapter_jtag_error},
            {"adapter_result", oc.adapter_result},
            {"reason", oc.reason},
            {"write_violations", oc.write_violations},
        };
        write_file(out_dir / "report.json", report.dump(2) + "\n");
        write_file(out_dir / "report.md", render_report_md(report));
        write_file(out_dir / "adapter_stdout.log", oc.adapter_stdout);
        write_file(out_dir / "adapter_stderr.log", oc.adapter_stderr);
        const fs::path adapter_jtag = work_dir / "output" / "jtag.jsonl";
        if (fs::exists(adapter_jtag))
            write_file(out_dir / "adapter_jtag.jsonl", read_file(adapter_jtag));
        {
            json jr;
            jr["schema_version"] = kSchemaVersion;
            jr["name"] = "J-ADAPTER";
            jr["stage"] = std::string(1, c->stage);
            jr["component"] = c->component;
            jr["impl"] = name;
            jr["case"] = c->id;
            jr["bytes_in"] = 0;
            jr["bytes_out"] =
                std::size_t(c->tokens) * std::size_t(c->rows) * sizeof(float);
            jr["calls"] = repeat;
            jr["ns"] = static_cast<double>(oc.wall_ns);
            jr["checksum"] = oc.output_sha256;
            jr["aux"] = {{"adapter", name},
                          {"version", m->version},
                          {"kind", m->kind},
                          {"thread_safety", m->thread_safety},
                          {"sandbox_enforcement",
                           oc.sandbox.value("enforcement", std::string())},
                          {"release_gate_eligible", release_gate_eligible},
                          {"cleanup_ok", oc.cleanup_ok},
                          {"deterministic", oc.deterministic},
                          {"adapter_jtag_records", oc.adapter_jtag_records},
                          {"reason", oc.reason}};
            write_jtag(out_dir / "jtag.jsonl", {jr});
        }
        hs.out("[harness] adapter run name=" + name + " case=" + c->id +
               " verdict=" + verdict_name(verdict) + " exit=" +
               std::to_string(verdict_exit(verdict)));
        hs.out("adapter: name=" + name + " version=" + m->version +
               " kind=" + m->kind + " impl=" + m->impl +
               " thread_safety=" + m->thread_safety +
               " manifest=" + m->manifest_path.generic_string());
        hs.out("adapter_sandbox: enforcement=" +
               oc.sandbox.value("enforcement", std::string()) +
               " job_object=" +
               std::to_string(oc.sandbox.value("job_object", false) ? 1 : 0) +
               " env_allowlist=" +
               std::to_string(oc.sandbox.value("env_allowlist_count", 0)) +
               " release_gate_eligible=" +
               std::to_string(release_gate_eligible ? 1 : 0));
        hs.out("adapter_result: cleanup_ok=" +
               std::to_string(oc.cleanup_ok ? 1 : 0) +
               " deterministic=" + std::to_string(oc.deterministic ? 1 : 0) +
               " adapter_jtag_valid=" +
               std::to_string(oc.adapter_jtag_valid ? 1 : 0) +
               " adapter_jtag_records=" + std::to_string(oc.adapter_jtag_records) +
               " reason=" + oc.reason);
        hs.out("perf: wall_ns=" + std::to_string(oc.wall_ns) +
               " max_diff=" + std::to_string(oc.max_diff) +
               " tolerance=" + std::to_string(oc.tolerance));
        hs.out("artifacts: " + out_dir.generic_string());
        write_logs(out_dir, hs);
        return verdict_exit(verdict);
    }
    hs.err("usage: rocminfer_harness adapter <list|validate|conformance|run> ...");
    return 2;
}

int cmd_coverage(HarnessState& hs, const Args& a) {
    const std::string in = a.get("--in", "");
    std::map<std::string, std::vector<std::string>> cells;  // case_id -> impls
    std::vector<std::string> order;
    std::map<std::string, std::string> quant_of;
    int registry_impl_cells = 0;
    for (const auto& c : hs.cases) {
        order.push_back(c.id);
        quant_of[c.id] = c.quant;
        for (const auto& impl : c.impls) {
            ++registry_impl_cells;
            (void)impl;
        }
        cells[c.id] = {};
    }

    int observed_impl_cells = 0;
    std::vector<std::string> observed_files;
    if (!in.empty()) {
        std::error_code ec;
        if (!fs::exists(in, ec)) {
            hs.err("error: coverage input not found: " + in);
            return 4;
        }
        std::vector<fs::path> reports;
        if (fs::is_regular_file(in, ec)) {
            reports.push_back(in);
        } else {
            for (auto it = fs::recursive_directory_iterator(in, ec);
                 it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) break;
                if (it->is_regular_file(ec) && it->path().filename() == "report.json")
                    reports.push_back(it->path());
            }
        }
        std::sort(reports.begin(), reports.end());
        for (const auto& rp : reports) {
            json r;
            try {
                r = load_json(rp);
            } catch (...) {
                continue;
            }
            const std::string case_id = r.value("case_id", std::string());
            const std::string impl = r.value("impl", std::string());
            if (case_id.empty() || impl.empty()) continue;
            auto it = cells.find(case_id);
            if (it == cells.end()) continue;
            if (std::find(it->second.begin(), it->second.end(), impl) == it->second.end()) {
                it->second.push_back(impl);
                ++observed_impl_cells;
            }
            observed_files.push_back(rp.generic_string());
        }
    }

    std::vector<std::string> missing_cases;
    std::vector<std::string> missing_cells;
    int covered_cases = 0;
    for (const auto& c : hs.cases) {
        const auto& obs = cells[c.id];
        if (!obs.empty()) ++covered_cases;
        else missing_cases.push_back(c.id);
        for (const auto& impl : c.impls) {
            if (std::find(obs.begin(), obs.end(), impl) == obs.end())
                missing_cells.push_back(c.id + "|" + impl);
        }
    }
    const double pct = registry_impl_cells > 0
                            ? 100.0 * double(observed_impl_cells) / double(registry_impl_cells)
                            : 0.0;
    json j;
    j["schema_version"] = kSchemaVersion;
    j["command"] = "coverage";
    j["machine_id"] = hs.machine_id;
    j["dimensions"] = {{"quant", quant_specs().size()},
                        {"shape", 3},
                        {"threads", 1},
                        {"cache_modes", 1}};
    j["registry_cases"] = hs.cases.size();
    j["registry_impl_cells"] = registry_impl_cells;
    j["observed_impl_cells"] = observed_impl_cells;
    j["covered_cases"] = covered_cases;
    j["covered_pct"] = pct;
    j["missing_cases"] = missing_cases;
    j["missing_cells"] = missing_cells;
    j["observed_files"] = observed_files;
    if (a.has("--out")) {
        write_file(fs::path(a.get("--out")), j.dump(2) + "\n");
        hs.out("wrote " + a.get("--out"));
    }
    hs.out("coverage: registry_cases=" + std::to_string(hs.cases.size()) +
           " registry_impl_cells=" + std::to_string(registry_impl_cells) +
           " observed_impl_cells=" + std::to_string(observed_impl_cells) +
           " covered_cases=" + std::to_string(covered_cases) +
           " covered_pct=" + std::to_string(pct));
    hs.out("dimensions: quant=" + std::to_string(quant_specs().size()) +
           " shape=3 threads=1 cache=1 (warm)");
    if (in.empty()) {
        hs.out("note: pass --in <dir> to measure executed coverage from report.json files");
    } else {
        if (!missing_cells.empty()) {
            hs.out("missing_impl_cells (" + std::to_string(missing_cells.size()) + "):");
            for (const auto& m : missing_cells) hs.out("  " + m);
        }
        if (missing_cells.empty())
            hs.out("all registry impl cells observed: " + std::to_string(registry_impl_cells));
    }
    return 0;
}

int cmd_report(HarnessState& hs, const Args& a) {
    const std::string in = a.get("--in");
    if (in.empty()) {
        hs.err("error: --in required");
        return 2;
    }
    const fs::path p = resolve_report_path(fs::path(in));
    if (!fs::exists(p)) {
        hs.err("error: report not found: " + p.string());
        return 4;
    }
    const json r = load_json(p);
    const std::string md = render_report_md(r);
    if (a.has("--md")) {
        write_file(fs::path(a.get("--md")), md);
        hs.out("wrote " + a.get("--md"));
    } else {
        std::cout << md;
    }
    return 0;
}

int cmd_baseline(HarnessState& hs, const Args& a) {
    const std::string sub = a.positional.empty() ? "" : a.positional[0];
    if (sub != "save" && sub != "check") {
        hs.err("usage: rocminfer_harness baseline <save|check> --in <run_dir> --name/--against <name>");
        return 2;
    }
    const std::string in = a.get("--in");
    if (in.empty()) {
        hs.err("error: --in required");
        return 2;
    }
    const fs::path rp = resolve_report_path(fs::path(in));
    if (!fs::exists(rp)) {
        hs.err("error: report not found: " + rp.string());
        return 4;
    }
    const json r = load_json(rp);
    fs::create_directories("harness_baselines");

    if (sub == "save") {
        const std::string name = a.get("--name");
        if (name.empty()) {
            hs.err("error: --name required");
            return 2;
        }
        json b = r;
        b["baseline_name"] = name;
        b["machine_id"] = r.value("machine_id", hs.machine_id);
        b["build_commit"] = "working-tree";
        b["impl_version"] = kImplVersion;
        const fs::path out = fs::path("harness_baselines") / (name + ".json");
        write_file(out, b.dump(2) + "\n");
        hs.out("saved baseline " + name + " -> " + out.generic_string() +
               " case=" + b.value("case_id", std::string()) +
               " impl=" + b.value("impl", std::string()));
        return 0;
    }

    // check
    const std::string against = a.get("--against");
    if (against.empty()) {
        hs.err("error: --against required");
        return 2;
    }
    const fs::path bp = fs::path("harness_baselines") / (against + ".json");
    if (!fs::exists(bp)) {
        hs.err("error: baseline not found: " + bp.string());
        return 12;
    }
    const json b = load_json(bp);
    const std::string base_case = b.value("case_id", std::string());
    const std::string cand_case = r.value("case_id", std::string());
    const std::string base_mid = b.value("machine_id", std::string());
    const std::string cand_mid = r.value("machine_id", std::string());
    const double threshold_pct = a.get_double("--threshold-pct", kDefaultThresholdPct);

    Verdict verdict = Verdict::PASS;
    std::string reason;
    if (base_case != cand_case) {
        verdict = Verdict::STALE_BASELINE;
        reason = "case_id changed: baseline=" + base_case + " candidate=" + cand_case;
    } else if (base_mid != cand_mid && !a.has("--allow-env-mismatch")) {
        verdict = Verdict::ENVIRONMENT_MISMATCH;
        reason = "machine_id changed: baseline=" + base_mid + " candidate=" + cand_mid;
    } else if (!r.contains("verify") || !r["verify"].value("pass", false)) {
        verdict = Verdict::FAIL;
        reason = "candidate verify failed";
    } else {
        const double base_ns = b.value("perf", json::object()).value("median_ns", 0.0);
        const double cand_ns = r.value("perf", json::object()).value("median_ns", 0.0);
        const double slowdown_pct = base_ns > 0 ? (cand_ns - base_ns) / base_ns * 100.0 : 0.0;
        if (slowdown_pct > threshold_pct) {
            verdict = Verdict::PERF_REGRESSION;
            reason = "slower by " + std::to_string(slowdown_pct) + "% > threshold " +
                     std::to_string(threshold_pct) + "%";
        } else if (-slowdown_pct > threshold_pct) {
            verdict = Verdict::IMPROVEMENT_CONFIRMED;
            reason = "faster by " + std::to_string(-slowdown_pct) + "%";
        } else {
            verdict = Verdict::INCONCLUSIVE_NOISE;
            reason = "change " + std::to_string(slowdown_pct) +
                     "% within threshold " + std::to_string(threshold_pct) + "%";
        }
        hs.out("baseline check: baseline_median_ns=" + std::to_string(base_ns) +
               " candidate_median_ns=" + std::to_string(cand_ns) +
               " slowdown_pct=" + std::to_string(slowdown_pct));
    }
    hs.out("[harness] baseline check against=" + against +
           " verdict=" + verdict_name(verdict) + " exit=" +
           std::to_string(verdict_exit(verdict)));
    if (!reason.empty()) hs.out("reason: " + reason);
    return verdict_exit(verdict);
}

int cmd_selftest(HarnessState& hs, const Args&) {
    const std::string h = sha256_hex("abc", 3);
    const std::string expect =
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    hs.out(std::string("sha256 selftest: ") + (h == expect ? "PASS" : "FAIL") + " (" + h + ")");
    // R13 JTAG event-field and attribution selftest (both OK and ATTRIBUTION_ERROR).
    bool r13_ok = true;
    json rec = {{"schema_version", kSchemaVersion},
                 {"name", "J-SELFTEST"},
                 {"stage", "C"},
                 {"component", "selftest"},
                 {"impl", "selftest"},
                 {"case", "selftest"},
                 {"bytes_in", 0},
                 {"bytes_out", 0},
                 {"calls", 1},
                 {"ns", 100.0},
                 {"checksum", ""},
                 {"aux", json::object()},
                 {"event_id", jtag_event_id(0)},
                 {"enqueue_ts", std::uint64_t(1000)},
                 {"exec_start", std::uint64_t(1000)},
                 {"exec_end", std::uint64_t(1100)},
                 {"completion_ts", std::uint64_t(1100)},
                 {"exclusive_ns", 100.0}};
    fill_jtag_r13(rec);
    const char* r13_fields[] = {
        "event_id",       "parent_event_id", "dependency_ids", "queue_id",
        "stream_id",      "thread_id",       "device_id",      "clock_domain",
        "enqueue_ts",     "exec_start",      "exec_end",       "completion_ts",
        "run_index",      "exclusive_ns",    "inclusive_ns",   "overlap_ns",
        "queue_wait_ns",  "idle_gap_ns",     "scheduling_gap_ns", "sync_delay_ns",
        "unattributed_ns"};
    for (const char* f : r13_fields)
        if (!rec.contains(f)) r13_ok = false;
    if (rec["attribution"].value("status", std::string()) != "OK") r13_ok = false;
    if (!rec["attribution"].value("within_2pct", false)) r13_ok = false;
    json bad = rec;
    bad["exclusive_ns"] = 50.0;
    fill_jtag_r13(bad);
    if (bad["attribution"].value("status", std::string()) != "ATTRIBUTION_ERROR")
        r13_ok = false;
    hs.out(std::string("jtag R13 selftest: ") + (r13_ok ? "PASS" : "FAIL") +
           " (13 event fields, attribution OK, ATTRIBUTION_ERROR)");
    return (h == expect && r13_ok) ? 0 : 1;
}

void print_usage() {
    std::fprintf(stderr,
        "usage: rocminfer_harness <command> [options]\n"
        "  list   [--stage A-E] [--component name] [--impl name] [--mode M]\n"
        "  show   --case <case_id>\n"
        "  run    --case <case_id> --impl <name> [--threads N] [--affinity list]\n"
        "         [--cache cold|warm] [--runs N] [--warmup N] [--out dir] [--mode M]\n"
        "  compare --case <case_id> --baseline <impl> --candidate <impl>\n"
        "         [--threads N] [--runs N] [--warmup N] [--threshold-pct N] [--out dir]\n"
        "  pipeline --model <path|id> --swap <stage.component=impl>[,...] --baseline <impl|default>\n"
        "         [--threads N] [--out dir] [--prompt-tokens N] [--gen-tokens N]\n"
        "  report --in <run_dir|report.json> [--md <file>]\n"
        "  coverage [--in <artifacts_dir>] [--out file]\n"
        "  divergence --model <path> --baseline <impl> [--candidate <impl>]\n"
        "         [--prompt-tokens N] [--gen-tokens N] [--atol N] [--rtol N]\n"
        "         [--decode-only] [--out dir]\n"
        "  capture  --case <case_id> --impl <name> [--reference-impl <name>]\n"
        "         [--runs N] [--warmup N] [--out capsule_dir]\n"
        "  capture  --model <path> [--impl <name>] [--reference-impl <name>]\n"
        "         [--prompt-tokens N] [--gen-tokens N] [--out capsule_dir]\n"
        "  replay   --capsule <dir> [--impl <name>] [--reference stored|oracle]\n"
        "         [--exact] [--model <path>] [--out dir]\n"
        "  mutate   [--case <case_id>] [--impl <name>] [--out dir]\n"
        "  fault    <list|run> [--case <case_id>] [--impl <name>] [--out dir]\n"
        "  adapter  list [--adapters-dir dir]\n"
        "  adapter  validate <name> [--adapters-dir dir]\n"
        "  adapter  conformance <name> [--adapters-dir dir] [--out dir] [--case <id>]...\n"
        "  adapter  run --name <name> --case <case_id> [--adapters-dir dir]\n"
        "         [--out dir] [--repeat N] [--allow-unconformed] [--release-gate]\n"
        "  baseline save  --in <run_dir> --name <baseline_name>\n"
        "  baseline check --in <run_dir> --against <baseline_name> [--threshold-pct N]\n"
        "  selftest\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
    }

    try {
        Args a = parse_args(argc, argv, 2);
        // `baseline save|check ...` keeps the subcommand in positional[0].
        HarnessState hs;
        hs.cases = build_registry();
        hs.machine_id = machine_id(hs.device.facts());
        hs.stream = hs.device.create_stream();

        if (cmd == "list") return cmd_list(hs, a);
        if (cmd == "show") return cmd_show(hs, a);
        if (cmd == "run") return cmd_run(hs, a);
        if (cmd == "compare") return cmd_compare(hs, a);
        if (cmd == "pipeline") return cmd_pipeline(hs, a);
        if (cmd == "report") return cmd_report(hs, a);
        if (cmd == "coverage") return cmd_coverage(hs, a);
        if (cmd == "divergence") return cmd_divergence(hs, a);
        if (cmd == "capture") return cmd_capture(hs, a);
        if (cmd == "replay") return cmd_replay(hs, a);
        if (cmd == "mutate") return cmd_mutate(hs, a);
        if (cmd == "fault") return cmd_fault(hs, a);
        if (cmd == "adapter") return cmd_adapter(hs, a);
        if (cmd == "baseline") return cmd_baseline(hs, a);
        if (cmd == "selftest") return cmd_selftest(hs, a);
        print_usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
