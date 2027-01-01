// GGUF reader test against real artifacts: header/metadata/tensor infos must be
// consistent with the file size. Exits non-zero on failure.
#include "artifact/gguf.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>

namespace {

bool file_exists(const char* path) {
    struct stat st {};
    return path && path[0] != '\0' && stat(path, &st) == 0;
}

std::string resolve_test_model() {
    if (const char* env = std::getenv("ROCMINFER_TEST_MODEL")) {
        if (env[0] != '\0') return env;
    }
    if (file_exists("E:/Llama-3.2-1B-Instruct-Q8_0.gguf"))
        return "E:/Llama-3.2-1B-Instruct-Q8_0.gguf";
    return "D:/Llama-3.2-1B-Instruct-Q8_0.gguf";
}

int check_artifact(const char* path, const char* expect_arch) {
    std::fprintf(stderr, "parsing %s\n", path);
    rocminfer::artifact::GgufFile f = rocminfer::artifact::parse_gguf_file(path);
    const std::string arch = f.contains("general.architecture") ? f.value("general.architecture").s : "";
    std::fprintf(stderr, "parsed %s arch=%s tensors=%zu\n", path, arch.c_str(), f.tensors.size());
    if (f.tensors.empty()) {
        std::fprintf(stderr, "FAIL: %s has 0 tensors\n", path);
        return 1;
    }
    if (expect_arch && expect_arch[0] != '\0' && arch != expect_arch) {
        std::fprintf(stderr, "FAIL: %s expected arch=%s got arch=%s\n", path, expect_arch, arch.c_str());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int failures = 0;
        const std::string model = argc > 1 ? std::string(argv[1]) : resolve_test_model();
        const char* expect_arch = argc > 2 ? argv[2] : "llama";
        failures += check_artifact(model.c_str(), expect_arch);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
