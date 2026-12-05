/* Capture one real Q5_K projection input/output through pinned llama.cpp. */
#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct ProjectionCapture {
    std::string target;
    std::string error;
    std::vector<float> input;
    std::vector<float> output;
    uint64_t input_width = 0;
    uint64_t output_width = 0;
    uint64_t token_count = 0;
    uint32_t weight_type = 0;
    bool captured = false;
};

static bool eval_callback(ggml_tensor *node, bool ask, void *user_data) {
    auto &capture = *static_cast<ProjectionCapture *>(user_data);
    if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1] ||
        capture.target != node->src[0]->name) return false;
    if (ask) return true;

    const ggml_tensor *weight = node->src[0];
    const ggml_tensor *input = node->src[1];
    if (weight->type != GGML_TYPE_Q5_K || input->type != GGML_TYPE_F32 ||
        node->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) ||
        !ggml_is_contiguous(node) || input->ne[0] != weight->ne[0] ||
        input->ne[1] <= 0 || node->ne[0] <= 0 || node->ne[1] != input->ne[1]) {
        capture.error = "selected projection has unexpected type, shape, or strides";
        return true;
    }
    capture.input_width = static_cast<uint64_t>(input->ne[0]);
    capture.output_width = static_cast<uint64_t>(node->ne[0]);
    capture.token_count = static_cast<uint64_t>(input->ne[1]);
    capture.weight_type = static_cast<uint32_t>(weight->type);
    capture.input.resize(capture.input_width);
    capture.output.resize(capture.output_width);
    const uint64_t last_token = capture.token_count - 1;
    for (uint64_t i = 0; i < capture.input_width; ++i)
        capture.input[i] = ggml_get_f32_1d(input, static_cast<int64_t>(last_token * capture.input_width + i));
    for (uint64_t i = 0; i < capture.output_width; ++i)
        capture.output[i] = ggml_get_f32_1d(node, static_cast<int64_t>(last_token * capture.output_width + i));
    capture.captured = true;
    return true;
}

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc != 5) fail("usage: inkling_q5_projection_trace MODEL.gguf WEIGHT PROMPT OUTPUT.tsv");
    const std::string model_path = argv[1];
    const std::string prompt = argv[3];
    const std::string output_path = argv[4];
    ProjectionCapture capture;
    capture.target = argv[2];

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
    ctx_params.cb_eval = eval_callback;
    ctx_params.cb_eval_user_data = &capture;
    struct llama_context *ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) fail("context creation failed");

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(512);
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    if (token_count <= 0 || token_count > static_cast<int32_t>(ctx_params.n_batch))
        fail("prompt token count is outside the bounded batch");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(ctx, batch) != 0) fail("prompt decode failed");
    if (!capture.error.empty()) fail(capture.error);
    if (!capture.captured) fail("target Q5_K projection was not observed by callback");

    std::ofstream out(output_path, std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open capture output");
    out << "format\tinkling-q5-projection-trace-v1\n"
        << "prompt\t" << prompt << '\n'
        << "prompt_token_count\t" << token_count << '\n'
        << "last_prompt_token_id\t" << tokens.back() << '\n'
        << "weight_name\t" << capture.target << '\n'
        << "weight_ggml_type_id\t" << capture.weight_type << '\n'
        << "input_width\t" << capture.input_width << '\n'
        << "output_width\t" << capture.output_width << '\n'
        << "captured_token_count\t" << capture.token_count << '\n'
        << "activation_hex\t";
    for (size_t i = 0; i < capture.input.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << capture.input[i];
    }
    out << "\nprojection_hex\t";
    for (size_t i = 0; i < capture.output.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << capture.output[i];
    }
    out << '\n';
    if (!out) fail("failed to write projection capture");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
