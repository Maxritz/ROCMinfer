// Tokenizer probe: prints the token ids for each text argument (or for the
// whole of stdin when no text is given) so the result can be compared against
// an independent implementation (llama-tokenize). Stdin is read as raw bytes:
// it is the only lossless way to hand UTF-8 text to a Windows process.
#include "artifact/gguf.h"
#include "text/gguf_tokenizer.h"

#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: rocminfer_tokenize <model.gguf> [text...]  (no text: read stdin)\n");
        return 2;
    }
    try {
        rocminfer::artifact::GgufFile gguf = rocminfer::artifact::parse_gguf_file(argv[1]);
        rocminfer::text::GgufTokenizer tok(gguf);
        std::vector<std::string> inputs;
        for (int i = 2; i < argc; ++i) inputs.emplace_back(argv[i]);
        if (inputs.empty())
            inputs.emplace_back(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
        for (const std::string& text : inputs) {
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
