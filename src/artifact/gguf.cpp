#include "artifact/gguf.h"

#include <cstring>

namespace rocminfer::artifact {
namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747u;  // "GGUF" little-endian

// ggml block geometry for the tensor types GGUFs carry: elements and stored
// bytes per block. Unknown types are rejected explicitly, never guessed.
struct BlockShape {
    std::uint32_t type;
    std::uint64_t elems;
    std::uint64_t bytes;
};

constexpr BlockShape kBlockShapes[] = {
    {0, 1, 4},     // F32
    {1, 1, 2},     // F16
    {2, 32, 18},   // Q4_0
    {3, 32, 20},   // Q4_1
    {6, 32, 22},   // Q5_0
    {7, 32, 24},   // Q5_1
    {8, 32, 34},   // Q8_0
    {10, 256, 84}, // Q2_K
    {11, 256, 110},// Q3_K
    {12, 256, 144},// Q4_K
    {13, 256, 176},// Q5_K
    {14, 256, 210},// Q6_K
    {16, 256, 66}, // IQ2_XXS
    {17, 256, 74}, // IQ2_XS
    {18, 256, 98}, // IQ3_XXS
    {19, 256, 50}, // IQ1_S
    {20, 32, 18},  // IQ4_NL
    {21, 256, 110},// IQ3_S
    {22, 256, 82}, // IQ2_S
    {23, 256, 136},// IQ4_XS
    {29, 256, 56}, // IQ1_M
    {30, 1, 2},    // BF16
    {34, 256, 54}, // TQ1_0
    {35, 256, 66}, // TQ2_0
    {39, 32, 17},  // MXFP4
    {42, 64, 18},  // Q2_0
};

std::uint64_t block_bytes_for(std::uint32_t type, std::uint64_t& elems) {
    for (const BlockShape& s : kBlockShapes) {
        if (s.type == type) {
            elems = s.elems;
            return s.bytes;
        }
    }
    throw GgufError("GGUF tensor type " + std::to_string(type) + " is not known");
}

}  // namespace

GgufFile::GgufFile(const std::filesystem::path& path) : in_(path, std::ios::binary) {
    if (!in_) throw GgufError("cannot open GGUF file: " + path.string());
    auto read_raw = [&](void* dst, std::size_t bytes) {
        in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (static_cast<std::size_t>(in_.gcount()) != bytes)
            throw GgufError("GGUF file truncated: " + path.string());
    };
    auto read_u32 = [&]() {
        std::uint32_t v = 0;
        read_raw(&v, sizeof(v));
        return v;
    };
    auto read_u64 = [&]() {
        std::uint64_t v = 0;
        read_raw(&v, sizeof(v));
        return v;
    };
    auto read_string = [&]() {
        const std::uint64_t len = read_u64();
        if (len > (64ull << 20)) throw GgufError("GGUF string too long");
        std::string s(static_cast<std::size_t>(len), '\0');
        if (len) read_raw(s.data(), static_cast<std::size_t>(len));
        return s;
    };
    auto read_value = [&](GgufType type, auto&& self) -> GgufValue {
        GgufValue v;
        v.type = type;
        switch (type) {
            case GgufType::U8: { std::uint8_t x; read_raw(&x, 1); v.u64 = x; break; }
            case GgufType::I8: { std::int8_t x; read_raw(&x, 1); v.i64 = x; break; }
            case GgufType::U16: { std::uint16_t x; read_raw(&x, 2); v.u64 = x; break; }
            case GgufType::I16: { std::int16_t x; read_raw(&x, 2); v.i64 = x; break; }
            case GgufType::U32: { v.u64 = read_u32(); break; }
            case GgufType::I32: { std::int32_t x; read_raw(&x, 4); v.i64 = x; break; }
            case GgufType::F32: { float x; read_raw(&x, 4); v.f64 = x; break; }
            case GgufType::Bool: { std::uint8_t x; read_raw(&x, 1); v.boolean = x != 0; break; }
            case GgufType::String: { v.str = read_string(); break; }
            case GgufType::U64: { v.u64 = read_u64(); break; }
            case GgufType::I64: { std::int64_t x; read_raw(&x, 8); v.i64 = x; break; }
            case GgufType::F64: { double x; read_raw(&x, 8); v.f64 = x; break; }
            case GgufType::Array: {
                v.element_type = static_cast<GgufType>(read_u32());
                const std::uint64_t n = read_u64();
                if (n > (1ull << 28)) throw GgufError("GGUF array too long");
                v.array.reserve(static_cast<std::size_t>(n));
                for (std::uint64_t i = 0; i < n; ++i)
                    v.array.push_back(self(v.element_type, self));
                break;
            }
            default:
                throw GgufError("GGUF value type " +
                                std::to_string(static_cast<std::uint32_t>(type)) +
                                " is not supported");
        }
        return v;
    };

    if (read_u32() != kGgufMagic) throw GgufError("not a GGUF file: " + path.string());
    version_ = static_cast<int>(read_u32());
    if (version_ < 2 || version_ > 3)
        throw GgufError("unsupported GGUF version " + std::to_string(version_));
    tensor_count_ = read_u64();
    const std::uint64_t kv_count = read_u64();
    for (std::uint64_t i = 0; i < kv_count; ++i) {
        std::string key = read_string();
        const auto type = static_cast<GgufType>(read_u32());
        metadata_[std::move(key)] = read_value(type, read_value);
    }
    if (metadata_.count("general.architecture"))
        architecture_ = metadata_.at("general.architecture").str;
    if (metadata_.count("general.alignment"))
        alignment_ = metadata_.at("general.alignment").u64;
    if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0)
        throw GgufError("GGUF alignment is not a power of two");
    tensors_.reserve(static_cast<std::size_t>(tensor_count_));
    for (std::uint64_t i = 0; i < tensor_count_; ++i) {
        TensorInfo t;
        t.name = read_string();
        const std::uint32_t n_dims = read_u32();
        if (n_dims == 0 || n_dims > 8) throw GgufError("GGUF tensor rank out of range");
        t.dims.resize(n_dims);
        for (std::uint32_t d = 0; d < n_dims; ++d) t.dims[d] = read_u64();
        t.type = read_u32();
        t.offset = read_u64();
        tensor_index_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
    const std::uint64_t pos = static_cast<std::uint64_t>(in_.tellg());
    data_offset_ = (pos + alignment_ - 1) / alignment_ * alignment_;
}

bool GgufFile::contains(const std::string& key) const { return metadata_.count(key) != 0; }

const GgufValue& GgufFile::value(const std::string& key) const {
    const auto it = metadata_.find(key);
    if (it == metadata_.end()) throw GgufError("GGUF metadata key missing: " + key);
    return it->second;
}

std::uint64_t GgufFile::u64(const std::string& key, std::uint64_t fallback) const {
    const auto it = metadata_.find(key);
    return it == metadata_.end() ? fallback : it->second.u64;
}

bool GgufFile::has_tensor(const std::string& name) const {
    return tensor_index_.count(name) != 0;
}

const TensorInfo& GgufFile::tensor(const std::string& name) const {
    const auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) throw GgufError("GGUF tensor missing: " + name);
    return tensors_[it->second];
}

std::uint64_t GgufFile::tensor_bytes(const TensorInfo& info) const {
    std::uint64_t elems_per_block = 1;
    const std::uint64_t block_bytes = block_bytes_for(info.type, elems_per_block);
    std::uint64_t total = 1;
    for (const std::uint64_t d : info.dims) total *= d;
    if (elems_per_block == 0 || total % elems_per_block != 0)
        throw GgufError("GGUF tensor '" + info.name + "' size is not block-aligned");
    return total / elems_per_block * block_bytes;
}

}  // namespace rocminfer::artifact
