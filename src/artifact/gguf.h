#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// GGUF container reader (versions 2 and 3): metadata key/values and tensor
// infos. This layer owns framing only - it never interprets a key.
namespace rocminfer::artifact {

enum class GgufType : std::uint32_t {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
};

struct GgufError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GgufValue {
    GgufType type = GgufType::U32;
    std::uint64_t u64 = 0;
    std::int64_t i64 = 0;
    double f64 = 0.0;
    bool boolean = false;
    std::string str;
    GgufType element_type = GgufType::U32;
    std::vector<GgufValue> array;
};

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;  // ggml order: dims[0] is the fastest axis
    std::uint32_t type = 0;           // ggml tensor type
    std::uint64_t offset = 0;         // relative to the tensor data section
};

class GgufFile {
public:
    explicit GgufFile(const std::filesystem::path& path);

    [[nodiscard]] int version() const noexcept { return version_; }
    [[nodiscard]] const std::string& architecture() const noexcept { return architecture_; }
    [[nodiscard]] const std::map<std::string, GgufValue>& metadata() const noexcept {
        return metadata_;
    }
    [[nodiscard]] bool contains(const std::string& key) const;
    [[nodiscard]] const GgufValue& value(const std::string& key) const;
    [[nodiscard]] std::uint64_t u64(const std::string& key, std::uint64_t fallback) const;

    [[nodiscard]] const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] bool has_tensor(const std::string& name) const;
    [[nodiscard]] const TensorInfo& tensor(const std::string& name) const;

    // Absolute file offset where the tensor data section starts.
    [[nodiscard]] std::uint64_t tensor_data_offset() const noexcept { return data_offset_; }
    [[nodiscard]] std::uint64_t alignment() const noexcept { return alignment_; }
    // Byte size of one tensor from its ggml type and dimensions.
    [[nodiscard]] std::uint64_t tensor_bytes(const TensorInfo& info) const;

private:
    std::ifstream in_;
    int version_ = 0;
    std::uint64_t tensor_count_ = 0;
    std::map<std::string, GgufValue> metadata_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, std::size_t> tensor_index_;
    std::uint64_t alignment_ = 32;
    std::uint64_t data_offset_ = 0;
    std::string architecture_;
};

}  // namespace rocminfer::artifact
