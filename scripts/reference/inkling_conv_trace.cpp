/* Capture one real static Inkling convolution through the pinned llama.cpp API. */
#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Capture {
    std::string target = "blk.0.ffn_post_conv.weight";
    size_t target_occurrence = 0;
    size_t seen_occurrences = 0;
    ggml_tensor *selected_node = nullptr;
    std::string error;
    std::string weight_name;
    std::vector<float> history;
    std::vector<float> current;
    std::vector<float> kernel;
    std::vector<float> convolution;
    int64_t channels = 0;
    int64_t kernel_width = 0;
    int64_t history_len = 0;
    int64_t tokens = 0;
};

static bool eval_callback(ggml_tensor *node, bool ask, void *user_data) {
    auto &capture = *static_cast<Capture *>(user_data);
    if (node->op != GGML_OP_SSM_CONV || !node->src[0] || !node->src[1] ||
        capture.target != node->src[1]->name) return false;
    if (ask) {
        if (capture.seen_occurrences++ != capture.target_occurrence) return false;
        capture.selected_node = node;
        return true;
    }
    if (node != capture.selected_node) return false;

    const ggml_tensor *x = node->src[0];
    const ggml_tensor *weight = node->src[1];
    const int64_t width = weight->ne[0];
    const int64_t channels = weight->ne[1];
    const int64_t history_len = width - 1;
    const int64_t tokens = node->ne[1];
    const int64_t x_time = x->ne[0];
    if (weight->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        node->type != GGML_TYPE_F32 || width < 2 || channels <= 0 || tokens <= 0 ||
        x->ne[1] != channels || x->ne[2] != 1 || node->ne[0] != channels ||
        node->ne[2] != 1 || x_time != history_len + tokens) {
        capture.error = "selected SSM_CONV has unexpected type or shape";
        return true;
    }
    if (!capture.weight_name.empty()) {
        capture.error = "selected convolution was evaluated more than once";
        return true;
    }
    capture.weight_name = weight->name;
    capture.channels = channels;
    capture.kernel_width = width;
    capture.history_len = history_len;
    capture.tokens = tokens;
    capture.history.resize(static_cast<size_t>(channels * history_len));
    capture.current.resize(static_cast<size_t>(channels * tokens));
    capture.kernel.resize(static_cast<size_t>(channels * width));
    capture.convolution.resize(static_cast<size_t>(channels * tokens));
    for (int64_t channel = 0; channel < channels; ++channel) {
        for (int64_t time = 0; time < history_len; ++time) {
            capture.history[static_cast<size_t>(channel * history_len + time)] =
                ggml_get_f32_1d(x, channel * x_time + time);
        }
        for (int64_t tap = 0; tap < width; ++tap) {
            capture.kernel[static_cast<size_t>(channel * width + tap)] =
                ggml_get_f32_1d(weight, channel * width + tap);
        }
        for (int64_t token = 0; token < tokens; ++token) {
            capture.current[static_cast<size_t>(token * channels + channel)] =
                ggml_get_f32_1d(x, channel * x_time + history_len + token);
            capture.convolution[static_cast<size_t>(token * channels + channel)] =
                ggml_get_f32_1d(node, token * channels + channel);
        }
    }
    return true;
}

static void write_values(std::ofstream &out, const char *key, const std::vector<float> &values) {
    out << key << '\t';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
    out << '\n';
}

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc != 8 && argc != 9)
        fail("usage: inkling_conv_trace MODEL.gguf TENSOR LAYER PASS SLOT OFFSET OUTPUT.tsv [OCCURRENCE]");
    const std::string prompt = "What is 1 + 1?";
    Capture capture;
    capture.target = argv[2];
    if (argc == 9) {
        char *end = nullptr;
        const unsigned long long occurrence = std::strtoull(argv[8], &end, 10);
        if (!end || *end || occurrence > static_cast<unsigned long long>(SIZE_MAX))
            fail("OCCURRENCE must be a valid size_t");
        capture.target_occurrence = static_cast<size_t>(occurrence);
    }
    const int64_t physical_layer = std::strtoll(argv[3], nullptr, 10);
    const int64_t pass_index = std::strtoll(argv[4], nullptr, 10);
    const int64_t state_slot = std::strtoll(argv[5], nullptr, 10);
    const int64_t channel_offset = std::strtoll(argv[6], nullptr, 10);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], model_params);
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
    std::vector<llama_token> tokens(32);
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(),
        static_cast<int32_t>(prompt.size()), tokens.data(),
        static_cast<int32_t>(tokens.size()), true, false);
    if (token_count <= 0 || token_count > static_cast<int32_t>(ctx_params.n_batch))
        fail("prompt token count is outside the bounded batch");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(ctx, batch) != 0) fail("prompt decode failed");
    if (!capture.error.empty()) fail(capture.error);
    if (capture.weight_name != capture.target) fail("target static convolution was not captured");

    std::ofstream out(argv[7], std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open capture output");
    out << "format\tinkling-static-conv-trace-v1\n"
        << "prompt\t" << prompt << '\n'
        << "prompt_token_count\t" << token_count << '\n'
        << "weight_name\t" << capture.weight_name << '\n'
        << "weight_type\t" << static_cast<uint32_t>(GGML_TYPE_F32) << '\n'
        << "weight_ne\t" << capture.kernel_width << ',' << capture.channels << '\n'
        << "physical_layer\t" << physical_layer << "\npass_index\t" << pass_index
        << "\nstate_slot\t" << state_slot << "\nchannel_offset\t" << channel_offset << '\n'
        << "channels\t" << capture.channels << '\n'
        << "history_len\t" << capture.history_len << '\n'
        << "token_count\t" << capture.tokens << '\n';
    write_values(out, "history_hex", capture.history);
    write_values(out, "current_hex", capture.current);
    write_values(out, "kernel_hex", capture.kernel);
    write_values(out, "convolution_hex", capture.convolution);
    if (!out) fail("failed to write convolution trace");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
