/* Capture one full-attention dynamic K convolution through pinned llama.cpp. */
#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Capture {
    std::string static_name;
    std::string dynamic_name;
    std::string error;
    std::vector<float> history, current, kernel, convolution, dynamic_input, dynamic;
    std::vector<uint8_t> dynamic_weight_bytes;
    bool saw_static = false, saw_dynamic = false;
    int64_t channels = 0, history_len = 0, tokens = 0, heads = 0;
    int64_t channel_offset = 0;
    uint32_t dynamic_weight_type = 0;
    int64_t dynamic_weight_ne[2] = {};
};

static bool eval_callback(ggml_tensor *node, bool ask, void *user_data) {
    auto &capture = *static_cast<Capture *>(user_data);
    const bool static_conv = node->op == GGML_OP_SSM_CONV && node->src[1] &&
        node->src[1]->name == capture.static_name;
    const bool dynamic_projection = node->op == GGML_OP_MUL_MAT && node->src[0] &&
        node->src[0]->name == capture.dynamic_name;
    if (!static_conv && !dynamic_projection) return false;
    if (ask) return true;

    if (static_conv) {
        const ggml_tensor *x = node->src[0];
        const ggml_tensor *weight = node->src[1];
        const int64_t width = weight->ne[0], channels = weight->ne[1];
        const int64_t history_len = width - 1, tokens = node->ne[1], x_time = x->ne[0];
        if (weight->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
            width != 4 || channels != 1024 || tokens <= 0 || x->ne[1] != channels ||
            x->ne[2] != 1 || node->ne[0] != channels || node->ne[2] != 1 ||
            x_time != history_len + tokens || !capture.kernel.empty()) {
            capture.error = "selected dynamic K SSM_CONV has unexpected type, shape, or multiplicity";
            return true;
        }
        capture.channels = channels;
        capture.history_len = history_len;
        capture.tokens = tokens;
        capture.history.resize(static_cast<size_t>(channels * history_len));
        capture.current.resize(static_cast<size_t>(channels * tokens));
        capture.kernel.resize(static_cast<size_t>(channels * width));
        capture.convolution.resize(static_cast<size_t>(channels * tokens));
        capture.saw_static = true;
        for (int64_t channel = 0; channel < channels; ++channel) {
            for (int64_t time = 0; time < history_len; ++time)
                capture.history[static_cast<size_t>(channel * history_len + time)] =
                    ggml_get_f32_1d(x, channel * x_time + time);
            for (int64_t tap = 0; tap < width; ++tap)
                capture.kernel[static_cast<size_t>(channel * width + tap)] =
                    ggml_get_f32_1d(weight, channel * width + tap);
            for (int64_t token = 0; token < tokens; ++token) {
                capture.current[static_cast<size_t>(token * channels + channel)] =
                    ggml_get_f32_1d(x, channel * x_time + history_len + token);
                capture.convolution[static_cast<size_t>(token * channels + channel)] =
                    ggml_get_f32_1d(node, token * channels + channel);
            }
        }
        return true;
    }

    if (dynamic_projection) {
        const ggml_tensor *weight = node->src[0];
        const ggml_tensor *input = node->src[1];
        if (weight->type != GGML_TYPE_BF16 || node->type != GGML_TYPE_F32 ||
            input->type != GGML_TYPE_F32 || weight->ne[0] != 2304 || weight->ne[1] != 32 ||
            node->ne[0] != 32 || node->ne[1] != 8 || node->ne[2] != 1 ||
            input->ne[0] != 2304 || input->ne[1] != 8 || input->ne[2] != 1 ||
            !capture.dynamic.empty()) {
            capture.error = "dynamic K projection has unexpected type, shape, or multiplicity";
            return true;
        }
        capture.dynamic_weight_type = static_cast<uint32_t>(weight->type);
        capture.saw_dynamic = true;
        capture.dynamic_weight_ne[0] = weight->ne[0];
        capture.dynamic_weight_ne[1] = weight->ne[1];
        const size_t bytes = ggml_nbytes(weight);
        capture.dynamic_weight_bytes.resize(bytes);
        std::memcpy(capture.dynamic_weight_bytes.data(), weight->data, bytes);
        capture.dynamic_input.resize(2304 * 8);
        capture.dynamic.resize(32 * 8);
        for (int64_t token = 0; token < 8; ++token) {
            for (int64_t i = 0; i < 2304; ++i)
                capture.dynamic_input[static_cast<size_t>(token * 2304 + i)] =
                    ggml_get_f32_1d(input, token * 2304 + i);
            for (int64_t i = 0; i < 32; ++i)
                capture.dynamic[static_cast<size_t>(token * 32 + i)] =
                    ggml_get_f32_1d(node, token * 32 + i);
        }
        return true;
    }

    return false;
}

static void write_values(std::ofstream &out, const char *key, const std::vector<float> &values) {
    out << key << '\t';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
    out << '\n';
}

static void write_bytes(std::ofstream &out, const char *key, const std::vector<uint8_t> &values) {
    static const char hex[] = "0123456789abcdef";
    out << key << '\t';
    for (uint8_t value : values) out << hex[value >> 4] << hex[value & 15];
    out << '\n';
}

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) fail("usage: inkling_dynamic_conv_trace [K|V] MODEL.gguf OUTPUT.tsv");
    const bool value_path = argc == 4 && std::string(argv[1]) == "V";
    if (argc == 4 && !value_path && std::string(argv[1]) != "K") fail("mode must be K or V");
    const char *model_path = argc == 4 ? argv[2] : argv[1];
    const char *output_path = argc == 4 ? argv[3] : argv[2];
    const std::string prompt = "What is 1 + 1?";
    Capture capture;
    capture.static_name = value_path ? "blk.5.attn_v_conv.weight" : "blk.5.attn_k_conv.weight";
    capture.dynamic_name = value_path ? "blk.5.attn_v_conv_proj.weight" : "blk.5.attn_k_conv_proj.weight";
    capture.channel_offset = value_path ? 1024 : 0;
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, model_params);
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
    const std::string prompt_text = prompt;
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(),
        static_cast<int32_t>(prompt.size()), tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    if (token_count != 8 || token_count > static_cast<int32_t>(ctx_params.n_batch))
        fail("prompt token count differs from the pinned eight-token fixture");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(ctx, batch) != 0) fail("prompt decode failed");
    if (!capture.error.empty()) fail(capture.error);
    if (capture.kernel.empty() || capture.dynamic.empty() || capture.dynamic_weight_bytes.empty()) {
        std::cerr << "capture flags: static=" << capture.saw_static << " dynamic=" << capture.saw_dynamic
                  << " bytes=" << capture.dynamic_weight_bytes.size() << '\n';
        fail("one or more target dynamic convolution nodes were not captured");
    }

    std::ofstream out(output_path, std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open capture output");
    out << "format\tinkling-dynamic-conv-trace-v1\n"
        << "prompt\t" << prompt << "\nprompt_token_count\t" << token_count << '\n'
        << "static_name\t" << capture.static_name << "\nstatic_type\t0\nstatic_ne\t4,1024\n"
        << "dynamic_name\t" << capture.dynamic_name << "\ndynamic_type\t" << capture.dynamic_weight_type
        << "\ndynamic_ne\t" << capture.dynamic_weight_ne[0] << ',' << capture.dynamic_weight_ne[1] << '\n'
        << "physical_layer\t5\npass_index\t0\nstate_slot\t5\nchannel_offset\t"
        << capture.channel_offset << "\nheads\t8\n"
        << "channels\t" << capture.channels << "\nhistory_len\t" << capture.history_len
        << "\ntoken_count\t" << capture.tokens << '\n';
    write_bytes(out, "dynamic_weight_bytes_hex", capture.dynamic_weight_bytes);
    write_values(out, "history_hex", capture.history);
    write_values(out, "current_hex", capture.current);
    write_values(out, "kernel_hex", capture.kernel);
    write_values(out, "convolution_hex", capture.convolution);
    write_values(out, "dynamic_input_hex", capture.dynamic_input);
    write_values(out, "dynamic_hex", capture.dynamic);
    if (!out) fail("failed to write dynamic convolution trace");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
