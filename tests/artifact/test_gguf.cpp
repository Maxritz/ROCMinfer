// GGUF reader test against real artifacts: header/metadata/tensor infos must be
// consistent with the file size. Exits non-zero on failure.
#include "artifact/gguf.h"

#include <cstdio>
#include <string>

namespace {

int check_artifact(const char* path, const char* expect_arch) {
    rocminfer::artifact::GgufFile f(path);
    if (f.architecture() != expect_arch) {
        std::fprintf(stderr, "FAIL %s: architecture '%s' != '%s'\n", path,
                     f.architecture().c_str(), expect_arch);
        return 1;
    }
    std::uint64_t end = f.tensor_data_offset();
    for (const auto& t : f.tensors()) end = std::max(end, f.tensor_data_offset() + t.offset + f.tensor_bytes(t));
    const auto size = std::filesystem::file_size(path);
    if (end > size) {
        std::fprintf(stderr, "FAIL %s: tensors end at %llu > file %llu\n", path,
                     (unsigned long long)end, (unsigned long long)size);
        return 1;
    }
    std::printf("PASS %s v%d arch=%s tensors=%zu data_off=%llu end_MB=%.1f file_MB=%.1f\n", path,
                f.version(), f.architecture().c_str(), f.tensors().size(),
                (unsigned long long)f.tensor_data_offset(), double(end) / 1e6,
                double(size) / 1e6);
    return 0;
}

}  // namespace

int main() {
    try {
        int failures = 0;
        failures += check_artifact("D:/Llama-3.2-1B-Instruct-Q8_0.gguf", "llama");
        failures += check_artifact("E:/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "inkling2_loop");
        failures += check_artifact("E:/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf", "qwen35moe");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
