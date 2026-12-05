/* Dump Inkling's model-derived input to the final output projection. */
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5)
        fail("usage: inkling_head_activation_fixture MODEL.gguf OUTPUT.tsv PROMPT [OUTPUT_LOGITS.f32]");
    const std::string model_path = argv[1];
    const std::string output_path = argv[2];
    const std::string prompt = argv[3];
    const std::string logits_path = argc == 5 ? argv[4] : "";

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) fail("model load failed");

    const int32_t layer_id = llama_model_n_layer(model);
    const int32_t width = llama_model_n_embd(model);
    if (layer_id <= 0 || width <= 0) fail("model dimensions are invalid");

    auto ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 128;
    ctx_params.n_batch = 16;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;
    struct llama_context *ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) fail("context creation failed");
    // Upstream Inkling stores the final RMS-normalized state as layer input n_layer,
    // immediately before applying output.weight.
    llama_set_embeddings_layer_inp(ctx, static_cast<uint32_t>(layer_id), true);

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(512);
    int32_t token_count = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                         tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    if (token_count <= 0 || token_count > static_cast<int32_t>(ctx_params.n_batch))
        fail("prompt token count is outside the bounded batch");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(ctx, batch) != 0) fail("prompt decode failed");

    float *activation_rows = llama_get_embeddings_layer_inp(ctx, static_cast<uint32_t>(layer_id));
    float *logits = llama_get_logits_ith(ctx, -1);
    if (!activation_rows || !logits) fail("final layer input or logits unavailable");
    const int32_t vocab_size = llama_vocab_n_tokens(vocab);

    std::ofstream out(output_path, std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open output fixture");
    out << "format\tinkling-output-projection-input-v1\n"
        << "prompt\t" << prompt << '\n'
        << "prompt_token_count\t" << token_count << '\n'
        << "last_prompt_token_id\t" << tokens.back() << '\n'
        << "logical_layer_count\t" << layer_id << '\n'
        << "capture_layer_id\t" << layer_id << '\n'
        << "embedding_width\t" << width << '\n'
        << "output_logit_token_id\t0\n"
        << "output_logit_count\t" << vocab_size << '\n'
        << "output_logit_hex\t" << std::hexfloat << logits[0] << '\n'
        << "activation_hex\t";
    const float *last = activation_rows + static_cast<size_t>(token_count - 1) * width;
    for (int32_t i = 0; i < width; ++i) {
        if (i) out << ',';
        out << last[i];
    }
    out << '\n';
    out.close();
    if (!logits_path.empty()) {
        std::ofstream logits_out(logits_path, std::ios::binary | std::ios::trunc);
        if (!logits_out) fail("cannot open full logits output");
        logits_out.write(reinterpret_cast<const char *>(logits),
                         static_cast<std::streamsize>(vocab_size * sizeof(float)));
        if (!logits_out) fail("failed to write full logits output");
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
