// Test external adapter for the ROCmInfer harness R25/R26 adapter ABI.
//
// Protocol (HARNESS_SPEC "External adapter protocol"):
//   rocminfer_test_adapter [--mode ok|unsupported|crash|timeout|mismatch|leak|escape]
//       --case <case.json> --input <dir> --output <dir>
//
// Writes output/outputs/output.f32, output/jtag.jsonl and output/result.json.
// The adapter computes the same O0-style double-precision dequant-then-matmul as
// the harness so it can pass conformance; --mode injects adapter lifecycle faults.

#include "ops/ggml_host.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;
namespace oh = rocminfer::ops::host;

namespace {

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

void write_result(const fs::path& output_dir, const std::string& status,
                   const std::string& error_code, const std::string& detail,
                   std::uint64_t allocated_bytes, std::uint64_t freed_bytes) {
    json r;
    r["schema_version"] = "0.2";
    r["status"] = status;
    r["error_code"] = error_code;
    r["detail"] = detail;
    r["allocated_bytes"] = allocated_bytes;
    r["freed_bytes"] = freed_bytes;
    r["prepare"] = {{"allocated_bytes", allocated_bytes}};
    r["cleanup"] = {{"freed_bytes", freed_bytes}};
    r["cwd"] = fs::current_path().generic_string();
    const char* allowed = std::getenv("ROCMINFER_TEST_ALLOWED");
    r["env_allowed"] = allowed ? std::string(allowed) : std::string();
    r["secret_seen"] = std::getenv("ROCMINFER_TEST_SECRET") != nullptr;
    write_file(output_dir / "result.json", r.dump(2) + "\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "ok";
    std::string case_path;
    std::string input_dir;
    std::string output_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--case" && i + 1 < argc) case_path = argv[++i];
        else if (a == "--input" && i + 1 < argc) input_dir = argv[++i];
        else if (a == "--output" && i + 1 < argc) output_dir = argv[++i];
    }
    if (case_path.empty() || input_dir.empty() || output_dir.empty()) {
        std::cerr << "usage: rocminfer_test_adapter [--mode M] --case file "
                     "--input dir --output dir\n";
        return 2;
    }
    const fs::path out(output_dir);
    fs::create_directories(out / "outputs");

    if (mode == "timeout") {
        std::this_thread::sleep_for(std::chrono::seconds(60));
        return 0;
    }

    json case_j;
    try {
        case_j = json::parse(read_file(case_path));
    } catch (const std::exception& e) {
        write_result(out, "error", "LOAD_FAIL", std::string("case.json: ") + e.what(), 0, 0);
        return 4;
    }
    if (mode == "crash") {
        write_result(out, "error", "CRASH", "simulated adapter crash", 0, 0);
        return 101;
    }
    const std::string quant = case_j.value("quant", std::string());
    if (mode == "unsupported" || (quant != "f32" && quant != "ptq1_0")) {
        write_result(out, "error", "UNSUPPORTED",
                      "test adapter supports f32 and ptq1_0 only", 0, 0);
        return 5;
    }

    try {
        const json desc = json::parse(read_file(fs::path(input_dir) / "tensor_descriptors.json"));
        const std::uint32_t type_id = desc.value("type_id", 0u);
        const int be = desc.value("block_elems", 0);
        const int bb = desc.value("block_bytes", 0);
        const int rows = case_j["shape"]["m"].get<int>();
        const int tokens = case_j["shape"]["n"].get<int>();
        const int k = case_j["shape"]["k"].get<int>();
        if (be <= 0 || bb <= 0 || rows <= 0 || tokens <= 0 || k <= 0) {
            write_result(out, "error", "LOAD_FAIL", "invalid tensor geometry", 0, 0);
            return 4;
        }
        const std::string wbytes = read_file(fs::path(input_dir) / "weights.bin");
        const std::string xbytes = read_file(fs::path(input_dir) / "activations.f32");
        if (xbytes.size() != std::size_t(tokens) * std::size_t(k) * sizeof(float)) {
            write_result(out, "error", "LOAD_FAIL", "activations size mismatch", 0, 0);
            return 4;
        }
        std::vector<float> x(xbytes.size() / sizeof(float));
        std::memcpy(x.data(), xbytes.data(), xbytes.size());
        const auto* w = reinterpret_cast<const std::uint8_t*>(wbytes.data());
        const int bpr = k / be;
        if (wbytes.size() < std::size_t(rows) * std::size_t(bpr) * std::size_t(bb)) {
            write_result(out, "error", "LOAD_FAIL", "weights size mismatch", 0, 0);
            return 4;
        }
        std::vector<double> acc(std::size_t(tokens) * std::size_t(rows), 0.0);
        std::vector<float> blk(static_cast<std::size_t>(be));
        for (int r = 0; r < rows; ++r) {
            const std::uint8_t* rp =
                w + std::size_t(r) * std::size_t(bpr) * std::size_t(bb);
            for (int b = 0; b < bpr; ++b) {
                const int n =
                    oh::dequant_block_host(type_id, rp + std::size_t(b) * std::size_t(bb),
                                            blk.data());
                if (n <= 0) {
                    write_result(out, "error", "LOAD_FAIL", "unsupported stored type", 0, 0);
                    return 4;
                }
                for (int j = 0; j < n; ++j) {
                    const int d = b * be + j;
                    const double wv = double(blk[std::size_t(j)]);
                    for (int t = 0; t < tokens; ++t)
                        acc[std::size_t(t) * std::size_t(rows) + std::size_t(r)] +=
                            wv * double(x[std::size_t(t) * std::size_t(k) + std::size_t(d)]);
                }
            }
        }
        std::vector<float> outv(acc.size());
        for (std::size_t i = 0; i < acc.size(); ++i)
            outv[i] = mode == "mismatch" ? 0.0f : static_cast<float>(acc[i]);
        write_file(out / "outputs" / "output.f32",
                   std::string(reinterpret_cast<const char*>(outv.data()),
                               outv.size() * sizeof(float)));

        std::ostringstream jt;
        jt << json({{"schema_version", "0.2"}, {"type", "header"}}).dump() << "\n";
        json rec;
        rec["schema_version"] = "0.2";
        rec["name"] = "J-ADAPTER";
        rec["stage"] = "C";
        rec["component"] = "matmul";
        rec["impl"] = "test_adapter";
        rec["case"] = case_j.value("id", std::string());
        rec["bytes_in"] = wbytes.size() + xbytes.size();
        rec["bytes_out"] = outv.size() * sizeof(float);
        rec["calls"] = 1;
        rec["ns"] = 0.0;
        rec["checksum"] = "";
        rec["aux"] = {{"mode", mode}};
        jt << rec.dump() << "\n";
        write_file(out / "jtag.jsonl", jt.str());

        std::uint64_t freed = 4096;
        if (mode == "leak") freed = 0;
        if (mode == "escape") {
            write_file(fs::current_path() / "escape.txt", "written outside output dir\n");
        }
        write_result(out, "ok", "", "", 4096, freed);
        std::cout << "test_adapter ok mode=" << mode << " rows=" << rows
                  << " tokens=" << tokens << " k=" << k << "\n";
        std::cerr << "test_adapter stderr mode=" << mode << "\n";
        return 0;
    } catch (const std::exception& e) {
        write_result(out, "error", "LOAD_FAIL", e.what(), 0, 0);
        return 4;
    }
}
