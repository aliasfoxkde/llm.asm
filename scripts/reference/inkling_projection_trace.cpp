/* Capture a named MUL_MAT weight, activation, and output from pinned llama.cpp. */
#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Capture {
    std::string target;
    size_t target_occurrence = 0;
    size_t seen_occurrences = 0;
    ggml_tensor *selected_node = nullptr;
    std::string output_name;
    std::string error;
    std::vector<float> weight_f32;
    std::vector<float> activation;
    std::vector<float> projection;
    int64_t weight_ne[4] = {};
    int64_t activation_ne[4] = {};
    int64_t projection_ne[4] = {};
    uint32_t weight_type = 0;
};

static std::vector<float> read_f32(const ggml_tensor *tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32) return {};
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (size_t index = 0; index < result.size(); ++index)
        result[index] = ggml_get_f32_1d(tensor, static_cast<int64_t>(index));
    return result;
}

static bool eval_callback(ggml_tensor *node, bool ask, void *user_data) {
    auto &capture = *static_cast<Capture *>(user_data);
    if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1] ||
        node->src[0]->name != capture.target) return false;
    if (ask) {
        if (capture.seen_occurrences++ != capture.target_occurrence) return false;
        capture.selected_node = node;
        return true;
    }
    if (node != capture.selected_node) return false;
    const ggml_tensor *weight = node->src[0];
    const ggml_tensor *activation = node->src[1];
    if ((weight->type != GGML_TYPE_F32 && weight->type != GGML_TYPE_BF16) ||
        activation->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
        activation->ne[0] != weight->ne[0] || node->ne[0] != weight->ne[1] ||
        node->ne[1] != activation->ne[1] || node->ne[2] != activation->ne[2] ||
        node->ne[3] != activation->ne[3] || weight->ne[2] != 1 || weight->ne[3] != 1) {
        capture.error = "selected MUL_MAT has unexpected type or shape";
        return true;
    }
    capture.weight_type = static_cast<uint32_t>(weight->type);
    capture.output_name = node->name;
    for (int dimension = 0; dimension < 4; ++dimension) {
        capture.weight_ne[dimension] = weight->ne[dimension];
        capture.activation_ne[dimension] = activation->ne[dimension];
        capture.projection_ne[dimension] = node->ne[dimension];
    }
    if (weight->type == GGML_TYPE_F32) capture.weight_f32 = read_f32(weight);
    capture.activation = read_f32(activation);
    capture.projection = read_f32(node);
    if ((weight->type == GGML_TYPE_F32 && capture.weight_f32.empty()) ||
        capture.activation.empty() || capture.projection.empty())
        capture.error = "selected MUL_MAT capture is empty";
    return true;
}

static void write_values(std::ofstream &out, const char *key, const std::vector<float> &values) {
    out << key << '\t';
    for (size_t index = 0; index < values.size(); ++index) {
        if (index) out << ',';
        out << std::hexfloat << values[index];
    }
    out << '\n';
}

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc != 5) fail("usage: inkling_projection_trace MODEL.gguf WEIGHT_NAME OCCURRENCE OUTPUT.tsv");
    Capture capture;
    capture.target = argv[2];
    char *end = nullptr;
    const unsigned long long occurrence = std::strtoull(argv[3], &end, 10);
    if (!end || *end || occurrence > static_cast<unsigned long long>(SIZE_MAX))
        fail("OCCURRENCE must be a valid size_t");
    capture.target_occurrence = static_cast<size_t>(occurrence);

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("model load failed");
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 128;
    context_params.n_batch = 16;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.cb_eval = eval_callback;
    context_params.cb_eval_user_data = &capture;
    struct llama_context *context = llama_init_from_model(model, context_params);
    if (!context) fail("context creation failed");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const std::string prompt = "What is 1 + 1?";
    std::vector<llama_token> tokens(32);
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(),
        static_cast<int32_t>(prompt.size()), tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    if (token_count != 8 || token_count > static_cast<int32_t>(context_params.n_batch))
        fail("prompt token count differs from the pinned eight-token fixture");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    if (!capture.error.empty()) fail(capture.error);
    if (!capture.selected_node || capture.projection.empty())
        fail("selected MUL_MAT occurrence was not captured (" +
             std::to_string(capture.seen_occurrences) + " matching node(s) observed)");

    std::ofstream out(argv[4], std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-mul-mat-trace-v1\n"
        << "prompt\t" << prompt << "\nprompt_token_count\t" << token_count << '\n'
        << "weight_name\t" << capture.target << "\noutput_name\t" << capture.output_name
        << "\nweight_type_id\t" << capture.weight_type << '\n'
        << "requested_occurrence\t" << capture.target_occurrence
        << "\nselected_occurrence\t" << capture.target_occurrence
        << "\nmatching_nodes_observed\t" << capture.seen_occurrences << '\n'
        << "weight_ne\t" << capture.weight_ne[0] << ',' << capture.weight_ne[1] << ','
        << capture.weight_ne[2] << ',' << capture.weight_ne[3] << '\n'
        << "activation_ne\t" << capture.activation_ne[0] << ',' << capture.activation_ne[1] << ','
        << capture.activation_ne[2] << ',' << capture.activation_ne[3] << '\n'
        << "projection_ne\t" << capture.projection_ne[0] << ',' << capture.projection_ne[1] << ','
        << capture.projection_ne[2] << ',' << capture.projection_ne[3] << '\n';
    if (capture.weight_type == GGML_TYPE_F32) write_values(out, "weight_f32_hex", capture.weight_f32);
    write_values(out, "activation_hex", capture.activation);
    write_values(out, "projection_hex", capture.projection);
    if (!out) fail("failed to write projection trace");
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
