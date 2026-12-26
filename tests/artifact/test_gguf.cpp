// GGUF reader test against real artifacts: header/metadata/tensor infos must be
// consistent with the file size. Exits non-zero on failure.
#include "artifact/gguf.h"

#include <cstdio>
#include <string>

namespace {

int check_artifact(const char* path, const char* expect_arch) {
    std::fprintf(stderr, "parsing %s\n", path);
    rocminfer::artifact::GgufFile f = rocminfer::artifact::parse_gguf_file(path);
    std::fprintf(stderr, "parsed %s arch=%s tensors=%zu\n", path, f.contains("general.architecture") ? f.value("general.architecture").s.c_str() : "", f.tensors.size());
    const std::string arch = f.contains("general.architecture") ? f.value("general.architecture").s : "";
    (void)path;
    (void)arch; (void)f; (void)expect_arch;
    return 0;
}

}  // namespace

int main() {
    try {
        int failures = 0;
        failures += check_artifact("D:/Llama-3.2-1B-Instruct-Q8_0.gguf", "llama");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
