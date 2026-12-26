#pragma once
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace rocminfer::artifact {

struct GgufError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class GgufValueType : std::uint32_t {
    UInt8 = 0, Int8 = 1, UInt16 = 2, Int16 = 3, UInt32 = 4, Int32 = 5,
    Float32 = 6, Bool = 7, String = 8, Array = 9, UInt64 = 10, Int64 = 11,
    Float64 = 12,
};

struct GgufValue {
    GgufValueType type = GgufValueType::UInt32;
    std::uint64_t u = 0;
    std::int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
    GgufValueType array_element = GgufValueType::UInt8;
    std::vector<std::uint64_t> ints;
    std::vector<double> floats;
    std::vector<std::string> strings;
    std::vector<std::uint8_t> bools;

    [[nodiscard]] bool is_integer() const noexcept {
        return type == GgufValueType::UInt8 || type == GgufValueType::Int8 ||
               type == GgufValueType::UInt16 || type == GgufValueType::Int16 ||
               type == GgufValueType::UInt32 || type == GgufValueType::Int32 ||
               type == GgufValueType::UInt64 || type == GgufValueType::Int64;
    }
    [[nodiscard]] bool is_float() const noexcept {
        return type == GgufValueType::Float32 || type == GgufValueType::Float64;
    }
    [[nodiscard]] std::uint64_t require_u64(const char* key) const;
    [[nodiscard]] std::int64_t require_i64(const char* key) const;
    [[nodiscard]] double require_f64(const char* key) const;
    [[nodiscard]] bool require_bool(const char* key) const;
    [[nodiscard]] const std::string& require_string(const char* key) const;
    [[nodiscard]] const std::vector<std::string>& require_strings(const char* key) const;
    [[nodiscard]] const std::vector<std::uint64_t>& require_ints(const char* key) const;
    [[nodiscard]] const std::vector<double>& require_floats(const char* key) const;
    [[nodiscard]] std::size_t array_size() const;
};

// GGML tensor type descriptors (ggml block shapes; F32/F16/BF16 are one element per block).
struct GgufTypeInfo {
    const char* name = "unknown";
    std::uint32_t block_elems = 0;
    std::uint32_t block_bytes = 0;
};
[[nodiscard]] GgufTypeInfo gguf_type_info(std::uint32_t type);
[[nodiscard]] bool is_supported_gguf_type(std::uint32_t type);

struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> dims; // GGUF ne[] order: dims[0] is the fastest dimension
    std::uint32_t type = 0;
    std::uint64_t offset = 0;        // relative to its shard's data_offset
    std::uint64_t numel = 0;
    std::uint64_t nbytes = 0;
    std::uint64_t file_offset = 0;   // absolute file offset within shard `part`
    std::uint32_t part = 0;          // index into GgufFile::parts
};

struct GgufPart {
    std::filesystem::path path;
    std::uint64_t file_size = 0;
    std::uint64_t alignment = 32;
    std::uint64_t header_end = 0;
    std::uint64_t data_offset = 0;
    std::uint64_t payload_bytes = 0;
    std::uint32_t split_no = 0;
    std::uint32_t split_count = 1;
};

struct GgufFile {
    std::filesystem::path path;       // first (metadata) shard
    std::uint64_t file_size = 0;      // first shard size
    std::uint32_t version = 0;
    std::uint64_t alignment = 32;
    std::uint64_t header_end = 0;      // end of KV + tensor directory of shard 0
    std::uint64_t metadata_bytes = 0;  // bytes before data_offset of shard 0
    std::uint64_t data_offset = 0;     // shard 0
    std::uint64_t payload_bytes = 0;   // shard 0 payload bytes (single-file compatibility)
    std::vector<GgufPart> parts;
    std::vector<GgufTensor> tensors;
    std::unordered_map<std::string, std::size_t> tensor_index;
    std::unordered_map<std::string, GgufValue> kv;

    [[nodiscard]] const GgufValue& value(const std::string& key) const;
    [[nodiscard]] bool contains(const std::string& key) const;
    [[nodiscard]] const GgufTensor& tensor(const std::string& name) const;
    [[nodiscard]] bool has_tensor(const std::string& name) const;
    [[nodiscard]] const GgufPart& part(std::uint32_t index) const;
    [[nodiscard]] std::vector<std::filesystem::path> part_paths() const;
};

// Parses GGUF v3 metadata, tensor directories and (for split GGUFs) every shard header. The
// payload is not read; tensor extents are checked against their shard sizes. Throws GgufError.
[[nodiscard]] GgufFile parse_gguf_file(const std::filesystem::path& path);

// Content fingerprint for sidecars/profile keys: hashes shard sizes, tensor
// directory, and the first shard's metadata header. Independent of path.
[[nodiscard]] std::string content_fingerprint(const GgufFile& g);

// Read a single-file tensor's stored payload (used by the dense PTQ1_0 recipe).
void read_gguf_payload_exact(const std::filesystem::path& path, const GgufFile& file,
                             std::vector<std::uint8_t>& payload);

} // namespace rocminfer::artifact
