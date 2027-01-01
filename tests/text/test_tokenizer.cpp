// Tokenizer round-trip test over a real GGUF vocabulary: every input must
// decode back to its exact bytes. Exits non-zero on any mismatch.
#include "artifact/gguf.h"
#include "text/gguf_tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <vector>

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

}  // namespace

int main(int argc, char** argv) {
    const std::string model_buf = argc > 1 ? std::string(argv[1]) : resolve_test_model();
    const char* model = model_buf.c_str();
    try {
        rocminfer::artifact::GgufFile gguf = rocminfer::artifact::parse_gguf_file(model);
        rocminfer::text::GgufTokenizer tok(gguf);
        std::printf("model=%s vocab=%zu\n", model, tok.vocab_size());
        const std::vector<std::string> corpus = {
            "",
            "Hello world",
            " The quick brown fox jumps over the lazy dog.",
            "don't we'll it's I've you're",
            "1234567890 3.14159 -42",
            "a  b   c    d",
            "line one\nline two\r\nline three",
            "\ttabbed\t text",
            "punctuation!! ?? ;; :: -- () [] {} <>",
            "mixed123abc456def",
            "unicode: caf\xC3\xA9 na\xC3\xAFve \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",
            "emoji \xF0\x9F\x98\x80\xF0\x9F\x9A\x80 end",
            // Unicode scripts and classes: pre-tokenization is code-point based.
            "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE3\x83\x86\xE3\x82\xAD\xE3\x82\xB9\xE3\x83\x88",  // Japanese
            "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82, \xD0\xBC\xD0\xB8\xD1\x80!",  // Cyrillic
            "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 \xD9\xA1\xD9\xA2\xD9\xA3",  // Arabic + Arabic-Indic digits
            "\xE0\xA5\xAA\xE0\xA5\xAB\xE0\xA5\xAC \xE0\xA4\xB9\xE0\xA4\xBF\xE0\xA4\xA8\xE0\xA5\x8D\xE0\xA4\xA6\xE0\xA5\x80",  // Devanagari
            "mixed \xD0\x96\xD0\x96 abc \xE6\x97\xA5 123 !!! \xF0\x9F\x98\x80",
            "DON'T WE'LL I'M",  // contractions are case-insensitive
            "nbsp\xC2\xA0" "and \xE3\x80\x80 ideographic space",
            "bad \xE9 byte",  // invalid UTF-8 stays byte-exact through BPE
            "a \xFF b",
            std::string("nul\0inside", 10),
            "code: if (x == 1) { return y[0]; }",
            "trailing spaces   ",
            "   leading spaces",
        };
        int failures = 0;
        for (const auto& text : corpus) {
            const auto ids = tok.encode(text);
            const std::string back = tok.decode(ids);
            if (back != text) {
                std::fprintf(stderr, "FAIL round-trip: '%s' -> %zu ids -> '%s'\n", text.c_str(),
                             ids.size(), back.c_str());
                ++failures;
            }
        }
        if (failures == 0) std::printf("tokenizer round-trip PASS (%zu cases)\n", corpus.size());
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
