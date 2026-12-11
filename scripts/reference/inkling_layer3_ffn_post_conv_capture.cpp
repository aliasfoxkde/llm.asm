/* Capture the layer-3 FFN post-convolution and residual output. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

struct Capture {
    ggml_tensor * moe_output = nullptr;
    ggml_tensor * ffn_input = nullptr;
    ggml_tensor * convolution = nullptr;
    ggml_tensor * reshaped = nullptr;
    ggml_tensor * ffn_output = nullptr;
    ggml_tensor * layer_output = nullptr;
    std::ofstream * out = nullptr;
};

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target,
                       std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return false;
    if (node == target) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], target, seen)) return true;
    return false;
}

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target) {
    std::unordered_set<const ggml_tensor *> seen;
    return depends_on(node, target, seen);
}

static bool depends_on(const ggml_tensor * node, const char * name,
                       std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return false;
    if (std::string(node->name) == name) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], name, seen)) return true;
    return false;
}

static void write_tensor(std::ofstream & out, const char * stage, const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32)
        throw std::runtime_error(std::string("expected F32 tensor for ") + stage);
    out << "stage\t" << stage << "\nnode\t" << tensor->name
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        if (i) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(tensor, i);
    }
    out << std::defaultfloat << '\n';
}

static bool eval_callback(ggml_tensor * node, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    if (ask) {
        const std::string name(node->name);
        if (name == "ffn_moe_out-3") capture.moe_output = node;
        if (name == "ffn_inp-3") capture.ffn_input = node;
        std::unordered_set<const ggml_tensor *> ancestry;
        if (!capture.convolution && node->op == GGML_OP_SSM_CONV && capture.moe_output &&
            depends_on(node, capture.moe_output, ancestry)) {
            ancestry.clear();
            if (depends_on(node, "blk.3.ffn_post_conv.weight", ancestry)) capture.convolution = node;
        }
        if (capture.convolution && !capture.reshaped && node->op == GGML_OP_RESHAPE &&
            node->ne[0] == 2304 && node->ne[1] == 8 && depends_on(node, capture.convolution))
            capture.reshaped = node;
        if (name == "ffn_out-3") capture.ffn_output = node;
        if (name == "l_out-3") capture.layer_output = node;
        return node == capture.moe_output || node == capture.ffn_input || node == capture.convolution ||
               node == capture.reshaped || node == capture.ffn_output || node == capture.layer_output;
    }
    try {
        if (node == capture.moe_output) write_tensor(*capture.out, "moe_output", node);
        if (node == capture.ffn_input) write_tensor(*capture.out, "ffn_input", node);
        if (node == capture.convolution) {
            write_tensor(*capture.out, "conv_window", node->src[0]);
            write_tensor(*capture.out, "conv_weights", node->src[1]);
            write_tensor(*capture.out, "conv_raw", node);
        }
        if (node == capture.reshaped) write_tensor(*capture.out, "conv_reshaped", node);
        if (node == capture.ffn_output) {
            write_tensor(*capture.out, "ffn_out", node);
        }
        if (node == capture.layer_output) write_tensor(*capture.out, "l_out", node);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return false;
    }
    return true;
}

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_layer3_ffn_post_conv_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer3-ffn-post-conv-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\n"
        << "position_ids\t0,1,2,3,4,5,6,7\nvisit\t0\nslot\t0\n";
    Capture capture;
    capture.out = &out;
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("model load failed");
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 128;
    context_params.n_batch = 16;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.cb_eval = eval_callback;
    context_params.cb_eval_user_data = &capture;
    auto * context = llama_init_from_model(model, context_params);
    if (!context) fail("context creation failed");
    const auto * vocab = llama_model_get_vocab(model);
    const std::string prompt = "What is 1 + 1?";
    llama_token tokens[32];
    const int32_t count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.moe_output || !capture.ffn_input || !capture.convolution || !capture.reshaped ||
        !capture.ffn_output || !capture.layer_output)
        fail("layer-3 FFN convolution or residual graph mapping was not found");
    float scale = 0.0f;
    std::memcpy(&scale, capture.ffn_output->op_params, sizeof(scale));
    out << "conv_taps\t" << capture.convolution->src[1]->ne[0]
        << "\nconv_channels\t" << capture.convolution->src[1]->ne[1]
        << "\nffn_out_scale_hex\t" << std::hexfloat << scale << std::defaultfloat
        << "\nffn_out_op\t" << ggml_op_name(capture.ffn_output->op)
        << "\nffn_out_src0\t" << capture.ffn_output->src[0]->name
        << "\nffn_out_add_src0\t" << capture.ffn_output->src[0]->src[0]->name
        << "\nffn_out_add_src1\t" << capture.ffn_output->src[0]->src[1]->name
        << "\nconv_weight_name\t" << capture.convolution->src[1]->name << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing FFN post-convolution capture");
    return 0;
}
