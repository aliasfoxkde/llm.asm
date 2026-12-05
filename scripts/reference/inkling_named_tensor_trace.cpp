/* Capture a named intermediate tensor and its immediate inputs from pinned llama.cpp. */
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
    std::string error;
    size_t target_occurrence = 0;
    size_t seen_occurrences = 0;
    size_t selected_occurrence = SIZE_MAX;
    ggml_tensor *selected_node = nullptr;
    std::vector<float> output, input0, input1;
    std::string name;
    uint32_t op = 0;
    int64_t ne[4] = {};
    int64_t input0_ne[4] = {};
    int64_t input1_ne[4] = {};
};

static std::vector<float> read_f32(const ggml_tensor *tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor))
        return {};
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (size_t index = 0; index < result.size(); ++index)
        result[index] = ggml_get_f32_1d(tensor, static_cast<int64_t>(index));
    return result;
}

static bool eval_callback(ggml_tensor *node, bool ask, void *user_data) {
    auto &capture = *static_cast<Capture *>(user_data);
    if (capture.target != node->name) return false;
    if (ask) {
        if (capture.seen_occurrences++ != capture.target_occurrence) return false;
        capture.selected_occurrence = capture.target_occurrence;
        capture.selected_node = node;
        return true;
    }
    if (node != capture.selected_node) return false;
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || !node->src[0] ||
        !node->src[1] || node->src[0]->type != GGML_TYPE_F32 ||
        node->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(node->src[0]) ||
        !ggml_is_contiguous(node->src[1])) {
        capture.error = "selected named tensor or its immediate inputs are not contiguous F32";
        return true;
    }
    capture.name = node->name;
    capture.op = static_cast<uint32_t>(node->op);
    for (int dimension = 0; dimension < 4; ++dimension) {
        capture.ne[dimension] = node->ne[dimension];
        capture.input0_ne[dimension] = node->src[0]->ne[dimension];
        capture.input1_ne[dimension] = node->src[1]->ne[dimension];
    }
    capture.output = read_f32(node);
    capture.input0 = read_f32(node->src[0]);
    capture.input1 = read_f32(node->src[1]);
    if (capture.output.empty() || capture.input0.empty() || capture.input1.empty())
        capture.error = "selected named tensor capture is empty";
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
    if (argc != 5) fail("usage: inkling_named_tensor_trace MODEL.gguf NODE_NAME OCCURRENCE OUTPUT.tsv");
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
        static_cast<int32_t>(prompt.size()), tokens.data(), static_cast<int32_t>(tokens.size()),
        true, false);
    if (token_count != 8 || token_count > static_cast<int32_t>(context_params.n_batch))
        fail("prompt token count differs from the pinned eight-token fixture");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    if (!capture.error.empty()) fail(capture.error);
    if (capture.name != capture.target) {
        fail("selected named tensor occurrence was not captured (" +
             std::to_string(capture.seen_occurrences) + " matching callback node(s) observed)");
    }

    std::ofstream out(argv[4], std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open capture output");
    out << "format\tinkling-named-tensor-trace-v1\n"
        << "prompt\t" << prompt << "\nprompt_token_count\t" << token_count << '\n'
        << "tensor_name\t" << capture.name << "\nrequested_occurrence\t" << capture.target_occurrence
        << "\nselected_occurrence\t" << capture.selected_occurrence
        << "\nmatching_callback_nodes\t" << capture.seen_occurrences
        << "\noperation_id\t" << capture.op << '\n'
        << "tensor_ne\t" << capture.ne[0] << ',' << capture.ne[1] << ',' << capture.ne[2]
        << ',' << capture.ne[3] << '\n'
        << "input0_ne\t" << capture.input0_ne[0] << ',' << capture.input0_ne[1] << ','
        << capture.input0_ne[2] << ',' << capture.input0_ne[3] << '\n'
        << "input1_ne\t" << capture.input1_ne[0] << ',' << capture.input1_ne[1] << ','
        << capture.input1_ne[2] << ',' << capture.input1_ne[3] << '\n';
    write_values(out, "input0_hex", capture.input0);
    write_values(out, "input1_hex", capture.input1);
    write_values(out, "output_hex", capture.output);
    if (!out) fail("failed to write named tensor capture");
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
