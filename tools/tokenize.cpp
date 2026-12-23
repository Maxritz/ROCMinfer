// Tokenizer probe: prints the token ids for each text argument so the result
// can be compared against an independent implementation (llama-tokenize).
#include "artifact/gguf.h"
#include "text/tokenizer.h"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: rocminfer_tokenize <model.gguf> <text> [text...]\n");
        return 2;
    }
    try {
        rocminfer::artifact::GgufFile gguf(argv[1]);
        rocminfer::text::GgufTokenizer tok(gguf);
        for (int i = 2; i < argc; ++i) {
            const std::string text = argv[i];
            const auto ids = tok.encode(text);
            std::printf("ids=");
            for (std::size_t j = 0; j < ids.size(); ++j)
                std::printf("%s%d", j ? "," : "", ids[j]);
            const std::string back = tok.decode(ids);
            std::printf(" roundtrip=%s\n", back == text ? "ok" : "MISMATCH");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
