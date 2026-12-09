#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int32_t decode(struct llama_context *ctx, llama_token *tokens, int32_t count) {
    auto batch = llama_batch_get_one(tokens, count);
    return llama_decode(ctx, batch);
}

static void dump_topk(std::ofstream &out, const float *logits, int32_t vocab_size,
                      int step, int topk) {
    std::vector<int32_t> ids(static_cast<size_t>(vocab_size));
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + topk, ids.end(),
                      [logits](int32_t a, int32_t b) {
                          return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
                      });
    for (int rank = 0; rank < topk; ++rank) {
        const int32_t id = ids[rank];
        out << "logit\t" << step << '\t' << rank << '\t' << id << '\t'
            << std::scientific << std::setprecision(9) << logits[id] << '\n';
    }
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        fail("usage: inkling_logits_fixture MODEL.gguf OUTPUT.tsv PROMPT [ADAPTER.gguf]");
    }
    const std::string model_path = argv[1];
    const std::string output_path = argv[2];
    const std::string prompt = argv[3];
    const std::string adapter_path = argc == 5 ? argv[4] : "";

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) fail("model load failed");

    auto ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 128;
    ctx_params.n_batch = 16;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;
    struct llama_context *ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) fail("context creation failed");

    if (!adapter_path.empty()) {
        struct llama_adapter_lora *adapter = llama_adapter_lora_init(model, adapter_path.c_str());
        if (!adapter) fail("adapter load failed");
        struct llama_adapter_lora *adapters[] = {adapter};
        float scales[] = {1.0f};
        if (llama_set_adapters_lora(ctx, adapters, 1, scales) != 0) fail("adapter apply failed");
    }

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(512);
    int32_t token_count = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                         tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    if (token_count < 0) fail("prompt tokenization exceeded buffer");
    tokens.resize(static_cast<size_t>(token_count));
    if (tokens.empty()) fail("empty prompt tokenization");

    std::ofstream out(output_path, std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open output");
    out << "format\tinkling-logits-topk-v1\n"
        << "prompt\t" << prompt << '\n'
        << "adapter\t" << (adapter_path.empty() ? "none" : adapter_path) << '\n'
        << "prompt_token_count\t" << tokens.size() << '\n';
    for (size_t i = 0; i < tokens.size(); ++i) out << "prompt_token\t" << i << '\t' << tokens[i] << '\n';

    if (decode(ctx, tokens.data(), static_cast<int32_t>(tokens.size())) != 0) fail("prompt decode failed");
    const int32_t vocab_size = llama_vocab_n_tokens(vocab);
    for (int step = 0; step < 3; ++step) {
        float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) fail("logits unavailable");
        dump_topk(out, logits, vocab_size, step, 16);
        const int32_t next = static_cast<int32_t>(std::max_element(logits, logits + vocab_size) - logits);
        out << "greedy_token\t" << step << '\t' << next << '\n';
        if (llama_vocab_is_eog(vocab, next)) break;
        llama_token token = static_cast<llama_token>(next);
        if (decode(ctx, &token, 1) != 0) fail("decode step failed");
    }
    out.close();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
