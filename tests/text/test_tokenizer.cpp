// Tokenizer round-trip test over a real GGUF vocabulary: every input must
// decode back to its exact bytes. Exits non-zero on any mismatch.
#include "artifact/gguf.h"
#include "text/tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const char* model = argc > 1 ? argv[1] : "D:/Llama-3.2-1B-Instruct-Q8_0.gguf";
    try {
        rocminfer::artifact::GgufFile gguf(model);
        rocminfer::text::GgufTokenizer tok(gguf);
        std::printf("model=%s vocab=%zu pre=%s\n", model, tok.vocab_size(), tok.pre().c_str());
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
