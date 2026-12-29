#include "artifact/gguf.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace rocminfer::artifact {
namespace {

class Reader {
public:
    Reader(const std::filesystem::path& path, std::uint64_t file_size)
        : file_(path, std::ios::binary), size_(file_size) {
        if (!file_) throw GgufError("cannot open GGUF file: " + path.string());
    }
    void read(void* dst, std::size_t n) {
        if (n > size_ - pos_)
            throw GgufError("GGUF truncated at byte " + std::to_string(pos_) +
                            " (need " + std::to_string(n) + ")");
        file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (!file_) throw GgufError("GGUF read failure at byte " + std::to_string(pos_));
        pos_ += n;
    }
    template <class T> T pod() {
        T v{};
        read(&v, sizeof(T));
        return v;
    }
    std::string str() {
        const std::uint64_t n = pod<std::uint64_t>();
        if (n > (1u << 28)) throw GgufError("GGUF string length out of bounds");
        std::string s(static_cast<std::size_t>(n), '\0');
        if (n) read(s.data(), static_cast<std::size_t>(n));
        return s;
    }
    [[nodiscard]] std::uint64_t pos() const noexcept { return pos_; }
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
    void seek(std::uint64_t p) {
        if (p > size_) throw GgufError("GGUF seek out of bounds");
        file_.seekg(static_cast<std::streamoff>(p), std::ios::beg);
        if (!file_) throw GgufError("GGUF seek failed");
        pos_ = p;
    }
private:
    std::ifstream file_;
    std::uint64_t size_ = 0;
    std::uint64_t pos_ = 0;
};

const char* type_name(GgufValueType t) {
    switch (t) {
    case GgufValueType::UInt8: return "u8";
    case GgufValueType::Int8: return "i8";
    case GgufValueType::UInt16: return "u16";
    case GgufValueType::Int16: return "i16";
    case GgufValueType::UInt32: return "u32";
    case GgufValueType::Int32: return "i32";
    case GgufValueType::Float32: return "f32";
    case GgufValueType::Bool: return "bool";
    case GgufValueType::String: return "string";
    case GgufValueType::Array: return "array";
    case GgufValueType::UInt64: return "u64";
    case GgufValueType::Int64: return "i64";
    case GgufValueType::Float64: return "f64";
    }
    return "unknown";
}

GgufValue read_value(Reader& r, GgufValueType type, int depth = 0) {
    if (depth > 4) throw GgufError("GGUF nested array depth exceeds limit");
    GgufValue v;
    v.type = type;
    switch (type) {
    case GgufValueType::UInt8: v.u = r.pod<std::uint8_t>(); break;
    case GgufValueType::Int8: v.i = r.pod<std::int8_t>(); v.u = static_cast<std::uint64_t>(v.i); break;
    case GgufValueType::UInt16: v.u = r.pod<std::uint16_t>(); break;
    case GgufValueType::Int16: v.i = r.pod<std::int16_t>(); v.u = static_cast<std::uint64_t>(v.i); break;
    case GgufValueType::UInt32: v.u = r.pod<std::uint32_t>(); break;
    case GgufValueType::Int32: v.i = r.pod<std::int32_t>(); v.u = static_cast<std::uint64_t>(v.i); break;
    case GgufValueType::Float32: v.f = r.pod<float>(); break;
    case GgufValueType::Bool: {
        const std::uint8_t b = r.pod<std::uint8_t>();
        if (b > 1) throw GgufError("GGUF boolean value is not 0/1");
        v.b = b != 0;
        break;
    }
    case GgufValueType::String: v.s = r.str(); break;
    case GgufValueType::UInt64: v.u = r.pod<std::uint64_t>(); break;
    case GgufValueType::Int64: v.i = r.pod<std::int64_t>(); v.u = static_cast<std::uint64_t>(v.i); break;
    case GgufValueType::Float64: v.f = r.pod<double>(); break;
    case GgufValueType::Array: {
        const auto et = static_cast<GgufValueType>(r.pod<std::uint32_t>());
        const std::uint64_t count = r.pod<std::uint64_t>();
        if (count > (1ULL << 28)) throw GgufError("GGUF array count out of bounds");
        v.array_element = et;
        if (et == GgufValueType::String) {
            v.strings.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) v.strings.push_back(r.str());
        } else if (et == GgufValueType::Array) {
            throw GgufError("GGUF nested arrays are not supported");
        } else {
            const bool is_float = et == GgufValueType::Float32 || et == GgufValueType::Float64;
            const bool is_bool = et == GgufValueType::Bool;
            if (is_float) v.floats.reserve(static_cast<std::size_t>(count));
            else if (is_bool) v.bools.reserve(static_cast<std::size_t>(count));
            else v.ints.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                GgufValue e = read_value(r, et, depth + 1);
                if (is_float) v.floats.push_back(e.type == GgufValueType::Float32 ?
                                                 static_cast<double>(static_cast<float>(e.f)) : e.f);
                else if (is_bool) v.bools.push_back(e.b ? 1 : 0);
                else v.ints.push_back(e.u);
            }
        }
        break;
    }
    default: throw GgufError("unknown GGUF value type");
    }
    return v;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) {
    if (a == 0 || (a & (a - 1)) != 0) throw GgufError("GGUF alignment must be a power of two");
    return (v + a - 1) & ~(a - 1);
}

void require_type(const GgufValue& v, const char* key, GgufValueType t) {
    if (v.type != t)
        throw GgufError(std::string("GGUF key '") + key + "' has type " + type_name(v.type) +
                        ", expected " + type_name(t));
}

struct ParsedShard {
    GgufPart part;
    std::uint32_t version = 0;
    std::unordered_map<std::string, GgufValue> kv;
    std::vector<GgufTensor> tensors;
};

std::uint32_t kv_u32(const std::unordered_map<std::string, GgufValue>& kv, const char* key,
                     std::uint32_t fallback) {
    const auto it = kv.find(key);
    if (it == kv.end()) return fallback;
    const auto v = it->second.require_u64(key);
    if (v > std::numeric_limits<std::uint32_t>::max())
        throw GgufError(std::string("GGUF key '") + key + "' exceeds u32");
    return static_cast<std::uint32_t>(v);
}

ParsedShard parse_shard(const std::filesystem::path& path, bool keep_kv) {
    std::error_code ec;
    const std::uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) throw GgufError("cannot stat GGUF file: " + path.string());
    if (file_size < 32) throw GgufError("GGUF file is too small: " + path.string());
    Reader r(path, file_size);
    char magic[4];
    r.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw GgufError("bad GGUF magic");
    ParsedShard out;
    out.version = r.pod<std::uint32_t>();
    if (out.version != 3)
        throw GgufError("only GGUF v3 is supported; got v" + std::to_string(out.version));
    const std::uint64_t tensor_count = r.pod<std::uint64_t>();
    const std::uint64_t kv_count = r.pod<std::uint64_t>();
    if (tensor_count > (1ULL << 20) || kv_count > (1ULL << 20))
        throw GgufError("GGUF header counts out of bounds");

    std::unordered_map<std::string, GgufValue> kv;
    for (std::uint64_t k = 0; k < kv_count; ++k) {
        std::string key = r.str();
        if (key.empty()) throw GgufError("empty GGUF metadata key");
        const auto type = static_cast<GgufValueType>(r.pod<std::uint32_t>());
        GgufValue value = read_value(r, type);
        if (!kv.emplace(std::move(key), std::move(value)).second)
            throw GgufError("duplicate GGUF metadata key in '" + path.string() + "'");
    }

    std::uint64_t alignment = 32;
    if (const auto it = kv.find("general.alignment"); it != kv.end()) {
        alignment = it->second.require_u64("general.alignment");
        if (alignment < 4 || alignment > (1ULL << 20))
            throw GgufError("GGUF alignment out of range");
    }
    out.part.path = path;
    out.part.file_size = file_size;
    out.part.alignment = alignment;
    out.part.split_no = kv_u32(kv, "split.no", 0);
    // Some converters write split.count 0 for a single-file export (observed in
    // ISTA-DASLab's GSQ-RCO GGUFs); a count below one can only mean one shard.
    out.part.split_count = std::max(1u, kv_u32(kv, "split.count", 1));

    out.tensors.reserve(static_cast<std::size_t>(tensor_count));
    std::unordered_set<std::string> names;
    for (std::uint64_t t = 0; t < tensor_count; ++t) {
        GgufTensor ti;
        ti.name = r.str();
        if (ti.name.empty() || !names.insert(ti.name).second)
            throw GgufError("empty or duplicate GGUF tensor name in '" + path.string() + "'");
        const std::uint32_t ndim = r.pod<std::uint32_t>();
        if (ndim < 1 || ndim > 4) throw GgufError("GGUF tensor rank out of bounds");
        ti.dims.resize(ndim);
        std::uint64_t numel = 1;
        for (std::uint32_t d = 0; d < ndim; ++d) {
            ti.dims[d] = r.pod<std::uint64_t>();
            if (ti.dims[d] == 0 || ti.dims[d] > (1ULL << 40))
                throw GgufError("invalid GGUF tensor dimension");
            if (numel > std::numeric_limits<std::uint64_t>::max() / ti.dims[d])
                throw GgufError("GGUF tensor element count overflow");
            numel *= ti.dims[d];
        }
        ti.numel = numel;
        // Some converters emit padded shapes with trailing unit dimensions
        // (observed in ISTA-DASLab's GSQ-RCO GGUFs: [hidden, vocab, 1, 1]); they are
        // mathematically the same tensor, so normalize them away for every consumer.
        while (ti.dims.size() > 1 && ti.dims.back() == 1) ti.dims.pop_back();
        ti.type = r.pod<std::uint32_t>();
        ti.offset = r.pod<std::uint64_t>();
        const GgufTypeInfo info = gguf_type_info(ti.type);
        if (info.block_elems == 0)
            throw GgufError("unsupported GGUF tensor type " + std::to_string(ti.type) +
                            " for '" + ti.name + "'");
        if (ti.dims[0] % info.block_elems != 0)
            throw GgufError("GGUF tensor '" + ti.name + "' row width " +
                            std::to_string(ti.dims[0]) + " is not a multiple of " +
                            info.name + " block size " + std::to_string(info.block_elems));
        if (numel / info.block_elems >
            std::numeric_limits<std::uint64_t>::max() / info.block_bytes)
            throw GgufError("GGUF tensor '" + ti.name + "' byte size overflow");
        ti.nbytes = (numel / info.block_elems) * info.block_bytes;
        out.tensors.push_back(std::move(ti));
    }
    out.part.header_end = r.pos();
    out.part.data_offset = align_up(out.part.header_end, alignment);
    if (out.part.data_offset > file_size)
        throw GgufError("GGUF data offset exceeds file size of '" + path.string() + "'");

    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    ranges.reserve(out.tensors.size());
    for (auto& ti : out.tensors) {
        if (ti.offset % alignment != 0)
            throw GgufError("GGUF tensor '" + ti.name + "' offset is not aligned");
        if (ti.offset > file_size - out.part.data_offset ||
            ti.nbytes > file_size - out.part.data_offset - ti.offset)
            throw GgufError("GGUF tensor '" + ti.name + "' extends past EOF");
        ti.file_offset = out.part.data_offset + ti.offset;
        ti.part = out.part.split_no;
        ranges.emplace_back(ti.offset, ti.offset + ti.nbytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second)
            throw GgufError("GGUF tensor extents overlap in '" + path.string() + "'");
    }
    out.part.payload_bytes = ranges.empty() ? 0 : ranges.back().second;
    if (out.part.payload_bytes > file_size - out.part.data_offset)
        throw GgufError("GGUF payload extends past EOF");
    if (keep_kv) out.kv = std::move(kv);
    return out;
}

std::filesystem::path split_part_path(const std::filesystem::path& first, std::uint32_t no,
                                      std::uint32_t count) {
    std::string name = first.filename().string();
    // Replace the last "-NNNNN-of-MMMMM" marker with the requested shard index.
    const std::string suffix = "-of-";
    const std::size_t of = name.rfind(suffix);
    if (of != std::string::npos && of >= 6) {
        const std::size_t dash = of - 6;
        if (name[dash] == '-') {
            bool digits = true;
            for (std::size_t i = dash + 1; i < dash + 6; ++i)
                if (name[i] < '0' || name[i] > '9') digits = false;
            if (digits) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "%05u", no + 1);
                name.replace(dash + 1, 5, buf);
                return first.parent_path() / name;
            }
        }
    }
    // Generic fallback: look for a five-digit run before "-of-".
    for (std::size_t i = 0; i + 5 <= name.size(); ++i) {
        bool digits = true;
        for (std::size_t j = i; j < i + 5; ++j)
            if (name[j] < '0' || name[j] > '9') digits = false;
        if (digits) {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "%05u", no + 1);
            name.replace(i, 5, buf);
            return first.parent_path() / name;
        }
    }
    throw GgufError("cannot derive split shard path from '" + first.string() + "'");
}

} // namespace

GgufTypeInfo gguf_type_info(std::uint32_t type) {
    switch (type) {
    case 0: return {"F32", 1, 4};
    case 1: return {"F16", 1, 2};
    case 2: return {"Q4_0", 32, 18};
    case 3: return {"Q4_1", 32, 20};
    case 6: return {"Q5_0", 32, 22};
    case 7: return {"Q5_1", 32, 24};
    case 8: return {"Q8_0", 32, 34};
    case 10: return {"Q2_K", 256, 84};
    case 11: return {"Q3_K", 256, 110};
    case 12: return {"Q4_K", 256, 144};
    case 13: return {"Q5_K", 256, 176};
    case 14: return {"Q6_K", 256, 210};
    case 16: return {"IQ2_XXS", 256, 66};
    case 17: return {"IQ2_XS", 256, 74};
    case 18: return {"IQ3_XXS", 256, 98};
    case 19: return {"IQ1_S", 256, 50};
    case 20: return {"IQ4_NL", 32, 18};
    case 21: return {"IQ3_S", 256, 110};
    case 22: return {"IQ2_S", 256, 82};
    case 23: return {"IQ4_XS", 256, 136};
    case 29: return {"IQ1_M", 256, 56};
    case 30: return {"BF16", 1, 2};
    case 39: return {"MXFP4", 32, 17};
    case 26: return {"I32", 1, 4};
    case 34: return {"TQ1_0", 256, 54};
    case 35: return {"TQ2_0", 256, 66};
    case 40: return {"NVFP4", 64, 36};
    case 41: return {"Q1_0", 128, 18};
    case 42: return {"Q2_0", 64, 18};
    case 100: return {"Q4_0_ROCMFP4", 32, 18};
    case 101: return {"Q4_0_ROCMFP4_FAST", 32, 17};
    case 102: return {"Q6_0_ROCMFPX", 32, 26};
    case 103: return {"Q8_0_ROCMFPX", 32, 33};
    case 104: return {"Q3_0_ROCMFPX", 32, 14};
    case 107: return {"Q2_0_ROCMFPX", 32, 10};
    case 108: return {"Q4_0_ROCMI4", 32, 17};
    case 116: return {"IQ2_XXS_128", 128, 34};
    case 117: return {"IQ2_XS_128", 128, 38};
    case 142: return {"PQ2_0", 128, 34};
    case 143: return {"PTQ1_0", 128, 28};
    case 144: return {"PQ1_0", 64, 10};
    case 145: return {"PQ2_0M", 128, 36};
    case 150: return {"Q4_K_NATIVE", 256, 148};
    default: return {"unknown", 0, 0};
    }
}

bool is_supported_gguf_type(std::uint32_t type) { return gguf_type_info(type).block_elems != 0; }

std::uint64_t GgufValue::require_u64(const char* key) const {
    if (!is_integer()) throw GgufError(std::string("GGUF key '") + key + "' is not an integer");
    if (type == GgufValueType::Int8 || type == GgufValueType::Int16 ||
        type == GgufValueType::Int32 || type == GgufValueType::Int64) {
        if (i < 0) throw GgufError(std::string("GGUF key '") + key + "' is negative");
        return static_cast<std::uint64_t>(i);
    }
    return u;
}
std::int64_t GgufValue::require_i64(const char* key) const {
    if (!is_integer()) throw GgufError(std::string("GGUF key '") + key + "' is not an integer");
    if (type == GgufValueType::UInt8 || type == GgufValueType::UInt16 ||
        type == GgufValueType::UInt32 || type == GgufValueType::UInt64)
        return static_cast<std::int64_t>(u);
    return i;
}
double GgufValue::require_f64(const char* key) const {
    if (is_float()) return f;
    if (is_integer()) return type == GgufValueType::UInt64 || type == GgufValueType::UInt32 ||
                                  type == GgufValueType::UInt16 || type == GgufValueType::UInt8
                              ? static_cast<double>(u)
                              : static_cast<double>(i);
    throw GgufError(std::string("GGUF key '") + key + "' is not a number");
}
bool GgufValue::require_bool(const char* key) const {
    require_type(*this, key, GgufValueType::Bool);
    return b;
}
const std::string& GgufValue::require_string(const char* key) const {
    require_type(*this, key, GgufValueType::String);
    return s;
}
const std::vector<std::string>& GgufValue::require_strings(const char* key) const {
    require_type(*this, key, GgufValueType::Array);
    if (array_element != GgufValueType::String)
        throw GgufError(std::string("GGUF key '") + key + "' is not a string array");
    return strings;
}
const std::vector<std::uint64_t>& GgufValue::require_ints(const char* key) const {
    require_type(*this, key, GgufValueType::Array);
    if (array_element == GgufValueType::String || array_element == GgufValueType::Float32 ||
        array_element == GgufValueType::Float64 || array_element == GgufValueType::Bool)
        throw GgufError(std::string("GGUF key '") + key + "' is not an integer array");
    return ints;
}
const std::vector<double>& GgufValue::require_floats(const char* key) const {
    require_type(*this, key, GgufValueType::Array);
    if (array_element != GgufValueType::Float32 && array_element != GgufValueType::Float64)
        throw GgufError(std::string("GGUF key '") + key + "' is not a float array");
    return floats;
}
std::size_t GgufValue::array_size() const {
    if (type != GgufValueType::Array) throw GgufError("GGUF value is not an array");
    if (array_element == GgufValueType::String) return strings.size();
    if (array_element == GgufValueType::Float32 || array_element == GgufValueType::Float64)
        return floats.size();
    if (array_element == GgufValueType::Bool) return bools.size();
    return ints.size();
}

const GgufValue& GgufFile::value(const std::string& key) const {
    const auto it = kv.find(key);
    if (it == kv.end()) throw GgufError("missing GGUF metadata key '" + key + "'");
    return it->second;
}
bool GgufFile::contains(const std::string& key) const { return kv.find(key) != kv.end(); }
const GgufTensor& GgufFile::tensor(const std::string& name) const {
    const auto it = tensor_index.find(name);
    if (it == tensor_index.end()) throw GgufError("missing GGUF tensor '" + name + "'");
    return tensors.at(it->second);
}
bool GgufFile::has_tensor(const std::string& name) const {
    return tensor_index.find(name) != tensor_index.end();
}
const GgufPart& GgufFile::part(std::uint32_t index) const {
    if (index >= parts.size()) throw GgufError("GGUF shard index out of range");
    return parts.at(index);
}
std::vector<std::filesystem::path> GgufFile::part_paths() const {
    std::vector<std::filesystem::path> out;
    out.reserve(parts.size());
    for (const auto& p : parts) out.push_back(p.path);
    return out;
}

GgufFile parse_gguf_file(const std::filesystem::path& path) {
    ParsedShard first = parse_shard(path, true);
    GgufFile f;
    f.path = path;
    f.version = first.version;
    f.alignment = first.part.alignment;
    f.header_end = first.part.header_end;
    f.data_offset = first.part.data_offset;
    f.metadata_bytes = first.part.data_offset;
    f.file_size = first.part.file_size;
    f.payload_bytes = first.part.payload_bytes;

    const std::uint32_t count = first.part.split_count;
    const std::uint32_t no = first.part.split_no;
    if (count == 0) throw GgufError("invalid split.count 0");
    if (count == 1 && no == 0) {
        f.kv = std::move(first.kv);
        f.parts.push_back(first.part);
        for (auto& ti : first.tensors) {
            if (ti.part != 0) throw GgufError("single-file GGUF tensor has nonzero part");
            if (!f.tensor_index.emplace(ti.name, f.tensors.size()).second)
                throw GgufError("duplicate GGUF tensor name");
            f.tensors.push_back(std::move(ti));
        }
        // Some split exports (notably Qwen4 shard 1) carry the complete metadata and a copy
        // of the huge PLE/n-gram table while the companion shard 2 holds the canonical table.
        // Prefer shard 2's table so the table is read from the dedicated disk-backed file and
        // shard 1's duplicate table payload is never touched.
        const auto arch_it = f.kv.find("general.architecture");
        const std::string filename = path.filename().string();
        const std::string shard2_suffix = "-00001-of-00002.gguf";
        if (arch_it != f.kv.end() && arch_it->second.s == "qwen4exp" &&
            filename.size() >= shard2_suffix.size() &&
            filename.compare(filename.size() - shard2_suffix.size(), shard2_suffix.size(),
                             shard2_suffix) == 0) {
            std::error_code ec;
            const auto sibling = split_part_path(path, 1, 2);
            if (std::filesystem::exists(sibling, ec) && !ec) {
                ParsedShard sib = parse_shard(sibling, false);
                auto table_it = f.tensor_index.find("per_layer_token_embd.weight");
                const auto sib_it = std::find_if(sib.tensors.begin(), sib.tensors.end(),
                                                 [](const GgufTensor& t) {
                                                     return t.name == "per_layer_token_embd.weight";
                                                 });
                if (table_it != f.tensor_index.end() && sib_it != sib.tensors.end()) {
                    const std::uint32_t new_part = static_cast<std::uint32_t>(f.parts.size());
                    f.parts.push_back(sib.part);
                    GgufTensor& dst = f.tensors[table_it->second];
                    GgufTensor src = *sib_it;
                    src.part = new_part;
                    dst = std::move(src);
                }
            }
        }
        return f;
    }

    // Split model: locate shard 0 (the metadata shard) and parse every shard directory.
    std::filesystem::path first_path = path;
    if (no != 0) first_path = split_part_path(path, 0, count);
    ParsedShard shard0 = (first_path == path) ? std::move(first) : parse_shard(first_path, true);
    f.path = first_path;
    f.version = shard0.version;
    f.alignment = shard0.part.alignment;
    f.header_end = shard0.part.header_end;
    f.data_offset = shard0.part.data_offset;
    f.metadata_bytes = shard0.part.data_offset;
    f.file_size = shard0.part.file_size;
    f.payload_bytes = shard0.part.payload_bytes;
    f.kv = std::move(shard0.kv);

    std::uint64_t expected_tensors = 0;
    if (const auto it = f.kv.find("split.tensors.count"); it != f.kv.end())
        expected_tensors = it->second.require_u64("split.tensors.count");

    f.parts.resize(count);
    for (std::uint32_t p = 0; p < count; ++p) {
        const auto part_path = p == 0 ? first_path : split_part_path(first_path, p, count);
        ParsedShard shard = p == 0 ? std::move(shard0) : parse_shard(part_path, false);
        if (shard.part.split_no != p || shard.part.split_count != count)
            throw GgufError("split shard '" + part_path.string() + "' has inconsistent split index");
        if (shard.version != f.version)
            throw GgufError("split shards have differing GGUF versions");
        f.parts[p] = shard.part;
        for (auto& ti : shard.tensors) {
            ti.part = p;
            if (!f.tensor_index.emplace(ti.name, f.tensors.size()).second)
                throw GgufError("duplicate tensor '" + ti.name + "' across GGUF shards");
            f.tensors.push_back(std::move(ti));
        }
    }
    if (expected_tensors != 0 && f.tensors.size() != expected_tensors)
        throw GgufError("split GGUF tensor count " + std::to_string(f.tensors.size()) +
                        " differs from split.tensors.count " + std::to_string(expected_tensors));
    return f;
}

void read_gguf_payload_exact(const std::filesystem::path& path, const GgufFile& file,
                             std::vector<std::uint8_t>& payload) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw GgufError("cannot reopen GGUF file: " + path.string());
    payload.resize(static_cast<std::size_t>(file.payload_bytes));
    in.seekg(static_cast<std::streamoff>(file.data_offset), std::ios::beg);
    if (!in) throw GgufError("GGUF data seek failed");
    if (!payload.empty()) {
        in.read(reinterpret_cast<char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
        if (!in || static_cast<std::size_t>(in.gcount()) != payload.size())
            throw GgufError("GGUF payload read was truncated");
    }
}


std::string content_fingerprint(const GgufFile& g) {
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&h](std::uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xFFu;
            h *= 1099511628211ull;
        }
    };
    for (const auto& part : g.parts) mix(part.file_size);
    mix(g.version);
    mix(g.alignment);
    mix(g.metadata_bytes);
    mix(g.header_end);
    for (const auto& t : g.tensors) {
        mix(t.type);
        mix(t.numel);
        mix(t.nbytes);
        mix(t.part);
        for (auto d : t.dims) mix(d);
        for (unsigned char c : t.name) {
            h ^= c;
            h *= 1099511628211ull;
        }
    }
    try {
        std::ifstream f(g.parts.empty() ? g.path : g.parts[0].path, std::ios::binary);
        if (f) {
            const std::uint64_t n = std::min<std::uint64_t>(g.header_end, 1ull << 20);
            std::vector<char> buf(static_cast<std::size_t>(n));
            f.read(buf.data(), static_cast<std::streamsize>(n));
            const auto got = static_cast<std::size_t>(f.gcount());
            for (std::size_t i = 0; i < got; ++i) {
                h ^= static_cast<unsigned char>(buf[i]);
                h *= 1099511628211ull;
            }
        }
    } catch (...) {
    }
    char out[32];
    std::snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(h));
    return out;
}

} // namespace rocminfer::artifact
