// Tokenizer fast-path correctness test (SieveTok validation).
// Verifies that the whole-token lookup fast path produces bit-exact token IDs
// compared to the full BPE merge loop, across diverse text.
//
// CPU-only: no HIP dependency. Loads a tokenizer either from a real GGUF
// (argv[1], default is the Llama-3.2-1B fixture) — mirroring test_tokenizer.cpp —
// or, when the GGUF is absent, from a self-contained synthetic BPE vocabulary so
// the check always runs. The synthetic case is deliberately adversarial: it
// includes a word whose whole-token ID exists in the vocab but whose greedy
// merge sequence diverges, which must flip the per-token verdict and fall back
// to the merge loop bit-exactly.
#include "artifact/gguf.h"
#include "text/gguf_tokenizer.h"
#include "text/tokenizer.h"
#include "text/tokenizer_patterns.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

using namespace rocminfer::text;

namespace {

// Diverse corpus that exercises the fast path and edge cases.
const std::vector<std::string> kTestTexts = {
    "The quick brown fox jumps over the lazy dog.",
    "Hello, world! This is a test of the tokenizer.",
    "The capital of France is Paris.",
    "Tokenization maps UTF-8 text to token IDs via byte-pair encoding.",
    "The GPU tokenizer achieves 100 GB/s throughput on data-center hardware.",
    "the the the the the the the the the the",
    "1234567890 3.14159 1,000,000 (parentheses) [brackets] {braces}",
    "CamelCase snake_case PascalCase SCREAMING_CASE",
    "helloworld helloworld",
    "Café résumé naïve façade",
    "Pneumonoultramicroscopicsilicovolcanoconiosis",
    "antidisestablishmentarianism",
    "",
    " ",
    "   ",
    "\n\n",
    "int main() { return 0; }",
    "std::vector<int> ids = tokenizer.encode(text);",
};

struct FastPathVerifier {
    // Encode with the fast path enabled (default) and with it disabled
    // (pure merge loop) and require bit-exact agreement.
    static int verify(const Tokenizer& tokenizer, const char* label) {
        int failures = 0;
        for (const auto& text : kTestTexts) {
            const auto ids_fast = tokenizer.encode(text);

            Tokenizer mutable_tok = tokenizer; // copy; toggle the flag
            mutable_tok.set_whole_token_fast_path(false);
            const auto ids_slow = mutable_tok.encode(text);

            bool match = ids_fast.size() == ids_slow.size();
            if (match) {
                for (std::size_t i = 0; i < ids_fast.size(); ++i) {
                    if (ids_fast[i] != ids_slow[i]) { match = false; break; }
                }
            }
            if (!match) {
                ++failures;
                std::printf("FAIL[%s]: \"%.60s\"\n", label, text.c_str());
                std::printf("  fast: %zu ids:", ids_fast.size());
                for (std::size_t i = 0; i < std::min(ids_fast.size(), std::size_t(10)); ++i)
                    std::printf(" %d", ids_fast[i]);
                std::printf("\n  slow: %zu ids:", ids_slow.size());
                for (std::size_t i = 0; i < std::min(ids_slow.size(), std::size_t(10)); ++i)
                    std::printf(" %d", ids_slow[i]);
                std::printf("\n");
            }
        }
        std::printf("fast-path exactness[%s]: %zu/%zu texts match\n",
                    label, kTestTexts.size() - static_cast<std::size_t>(failures),
                    kTestTexts.size());
        return failures;
    }
};

// Synthetic BPE tokenizer built at runtime: vocab covers all 256 byte-level
// symbols (so arbitrary UTF-8 input is encodable) plus a few multi-byte merge
// products, and one deliberately adversarial token: "helloworld" exists in the
// vocab but the merge table never produces it (greedy ranking yields hello+world),
// so the fast path must detect the divergence via its verdict cache and fall
// back to the merge loop bit-exactly.
namespace {

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) { out.push_back(static_cast<char>(cp)); }
    else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string byte_level_char(int byte) {
    const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                         (byte >= 174 && byte <= 255);
    std::uint32_t cp = 0;
    if (visible) {
        cp = static_cast<std::uint32_t>(byte);
    } else {
        // Match build_byte_level_encoder(): non-visible bytes get 256+n in order.
        std::uint32_t next = 256;
        for (int b = 0; b < byte; ++b) {
            const bool v = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            if (!v) ++next;
        }
        cp = next;
    }
    std::string out;
    append_utf8(out, cp);
    return out;
}

std::string json_escape(const std::string& value) {
    std::string out = "\"";
    for (const unsigned char c : value) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    out += '"';
    return out;
}

std::string build_synthetic_tokenizer_json() {
    std::string vocab = "{";
    for (int b = 0; b < 256; ++b) {
        if (b) vocab += ",";
        vocab += json_escape(byte_level_char(b)) + ":" + std::to_string(b);
    }
    const char* extras[] = {"he", "hel", "hell", "hello", "wo", "wor", "worl", "world",
                            "Ġt", "Ġth", "Ġthe", "Ġworld", "helloworld"};
    int id = 256;
    for (const char* extra : extras) {
        vocab += "," + json_escape(extra) + ":" + std::to_string(id++);
    }
    vocab += "}";

    const std::string pattern_json = json_escape(std::string(kQwenSplitPattern));
    std::string out =
        "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,"
        "\"added_tokens\":[],\"normalizer\":null,"
        "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":" + pattern_json +
        "},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}]},"
        "\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},"
        "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},"
        "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,"
        "\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\","
        "\"fuse_unk\":false,\"byte_fallback\":false,\"vocab\":" + vocab +
        ",\"merges\":[\"h e\",\"he l\",\"hel l\",\"hell o\","
        "\"Ġ t\",\"Ġt h\",\"Ġth e\","
        "\"w o\",\"wo r\",\"wor l\",\"worl d\"]}}";
    return out;
}

const char* kSyntheticTokenizerConfigJson =
    R"JSON({"add_bos_token": false, "add_prefix_space": false,
            "pad_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
            "added_tokens_decoder": {}})JSON";

} // namespace

int run_synthetic() {
    const std::string json = build_synthetic_tokenizer_json();
    TokenizerResources resources;
    resources.tokenizer_json = json;
    resources.tokenizer_config_json = kSyntheticTokenizerConfigJson;
    resources.visible_added_tokens = {};
    Tokenizer tok(resources);
    return FastPathVerifier::verify(tok, "synthetic");
}

int run_gguf(const char* model) {
    const auto ids_or = [&]() -> Tokenizer {
        rocminfer::artifact::GgufFile gguf = rocminfer::artifact::parse_gguf_file(model);
        // GgufTokenizer synthesizes a byte-level HF tokenizer.json from the GGUF;
        // re-wrap those exact resources in a Tokenizer we can toggle the flag on.
        GgufTokenizer gguf_tok(gguf);
        TokenizerResources resources;
        resources.tokenizer_json = gguf_tok.tokenizer_json();
        resources.tokenizer_config_json = gguf_tok.tokenizer_config_json();
        resources.visible_added_tokens = {};
        return Tokenizer(resources);
    };
    Tokenizer tok = ids_or();
    return FastPathVerifier::verify(tok, model);
}

} // namespace

int main(int argc, char** argv) {
    const char* model = argc > 1 ? argv[1] : "D:/Llama-3.2-1B-Instruct-Q8_0.gguf";
    std::error_code ec;
    const bool model_present = std::filesystem::is_regular_file(model, ec) && !ec;
    int failures = 0;
    if (model_present) {
        try {
            failures += run_gguf(model);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR loading %s: %s\n", model, e.what());
            failures += 1;
        }
    } else {
        std::printf("model %s not found; running synthetic-vocab check instead\n", model);
        try {
            failures += run_synthetic();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR building synthetic tokenizer: %s\n", e.what());
            failures += 1;
        }
    }
    return failures > 0 ? 1 : 0;
}
