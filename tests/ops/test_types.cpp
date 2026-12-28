// Type registry contract: geometry per type, block-aligned byte arithmetic and
// explicit rejection of unknown ids. Exits non-zero on failure.
#include "artifact/gguf.h"
#include "ops/types.h"

#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string_view>

using rocminfer::ops::GgmlType;
using rocminfer::ops::row_bytes;
using rocminfer::ops::type_info;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

template <class Fn>
void expect_throw(Fn&& fn, const char* what) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::fprintf(stderr, "FAIL: %s did not throw\n", what);
    ++failures;
}

}  // namespace

int main() {
    // Every registry entry is well formed and agrees with the artifact GGUF type table.
    for (std::uint32_t id = 0; id < 256; ++id) {
        const auto* t = type_info(id);
        if (!t) continue;
        expect(t->block_elems > 0, "block_elems > 0");
        expect(t->block_bytes > 0, "block_bytes > 0");
        expect(t->block_elems == 1 || t->block_elems % 32 == 0,
               "block is dense or a multiple of 32 elements");
        const auto a = rocminfer::artifact::gguf_type_info(id);
        expect(a.block_elems == t->block_elems && a.block_bytes == t->block_bytes,
               "ops and artifact type geometry agree");
        expect(std::string_view(a.name) == t->name, "ops and artifact type name agree");
    }
    // Spot checks against the reference geometry.
    expect(type_info(GgmlType::F32)->block_elems == 1 && type_info(GgmlType::F32)->block_bytes == 4,
           "F32 is 1/4");
    expect(type_info(GgmlType::Q8_0)->block_elems == 32 && type_info(GgmlType::Q8_0)->block_bytes == 34,
           "Q8_0 is 32/34");
    expect(type_info(GgmlType::Q4_K)->block_elems == 256 &&
               type_info(GgmlType::Q4_K)->block_bytes == 144,
           "Q4_K is 256/144");
    expect(type_info(GgmlType::Q2_0)->block_elems == 64 &&
               type_info(GgmlType::Q2_0)->block_bytes == 18,
           "Q2_0 is 64/18");
    expect(type_info(GgmlType::NVFP4)->block_elems == 64 &&
               type_info(GgmlType::NVFP4)->block_bytes == 36,
           "NVFP4 is 64/36");
    expect(type_info(GgmlType::Q4_K_NATIVE)->block_bytes == 148, "Q4_K_NATIVE is 148 bytes");
    expect(type_info(9u) == nullptr, "type 9 is unknown");
    expect(type_info(255u) == nullptr, "type 255 is unknown");

    // Byte arithmetic.
    expect(row_bytes(GgmlType::Q4_K, 2048) == 8ull * 144ull, "Q4_K row of 2048");
    expect(row_bytes(GgmlType::Q8_0, 2048) == 64ull * 34ull, "Q8_0 row of 2048");
    expect(row_bytes(GgmlType::F32, 100) == 400ull, "F32 row of 100");
    expect_throw([] { (void)row_bytes(GgmlType::Q4_K, 100); }, "unaligned element count");
    expect_throw([] { (void)row_bytes(static_cast<GgmlType>(9u), 32); }, "unknown type");

    if (failures == 0) std::printf("type registry PASS\n");
    return failures == 0 ? 0 : 1;
}
