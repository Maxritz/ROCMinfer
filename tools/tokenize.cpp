// Tokenizer probe: prints the token ids for each text argument (or for the
// whole of stdin when no text is given) so the result can be compared against
// an independent implementation (llama-tokenize). Stdin is read as raw bytes:
// it is the only lossless way to hand UTF-8 text to a Windows process.
#include "artifact/gguf.h"
#include "text/gguf_tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: rocminfer_tokenize <model.gguf> [text...] | --decode-ids CSV | --token-info CSV (no text: read stdin)\n");
        return 2;
    }
    try {
        rocminfer::artifact::GgufFile gguf = rocminfer::artifact::parse_gguf_file(argv[1]);
        rocminfer::text::GgufTokenizer tok(gguf);
        if (argc == 4 && std::string(argv[2]) == "--decode-ids") {
            std::vector<int> ids;
            const std::string list = argv[3];
            std::size_t pos = 0;
            while (pos < list.size()) {
                const std::size_t comma = list.find(',', pos);
                ids.push_back(std::atoi(list.substr(pos, comma - pos).c_str()));
                pos = comma == std::string::npos ? list.size() : comma + 1;
            }
            std::cout << tok.decode(ids, false) << '\n';
            return 0;
        }
        if (argc == 4 && std::string(argv[2]) == "--token-info") {
            const auto& tokens = gguf.value("tokenizer.ggml.tokens").require_strings(
                "tokenizer.ggml.tokens");
            const auto* types = gguf.contains("tokenizer.ggml.token_type")
                ? &gguf.value("tokenizer.ggml.token_type").require_ints(
                      "tokenizer.ggml.token_type")
                : nullptr;
            const std::string list = argv[3];
            std::size_t pos = 0;
            while (pos < list.size()) {
                const std::size_t comma = list.find(',', pos);
                const int id = std::atoi(list.substr(pos, comma - pos).c_str());
                if (id < 0 || static_cast<std::size_t>(id) >= tokens.size()) {
                    std::fprintf(stderr, "token id out of range: %d\n", id);
                    return 2;
                }
                const auto& token = tokens[static_cast<std::size_t>(id)];
                std::printf("id=%d type=%llu bytes=", id,
                            static_cast<unsigned long long>(types ? (*types)[id] : 1));
                for (const unsigned char byte : token) std::printf("%02X", byte);
                std::printf("\n");
                pos = comma == std::string::npos ? list.size() : comma + 1;
            }
            return 0;
        }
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
