/* Capture the layer-4 K/V short-convolution boundary on the CPU path. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

struct Capture {
    ggml_tensor * q_projection = nullptr;
    ggml_tensor * k_projection = nullptr;
    ggml_tensor * v_projection = nullptr;
    ggml_tensor * k_convolution = nullptr;
    ggml_tensor * v_convolution = nullptr;
    ggml_tensor * k_output = nullptr;
    ggml_tensor * v_output = nullptr;
    std::ofstream * out = nullptr;
};

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target,
                       std::unordered_set<const ggml_tensor *> & visited) {
    if (!node || !target) return false;
    if (node == target) return true;
    if (!visited.insert(node).second) return false;
    for (const ggml_tensor * source : node->src) {
        if (depends_on(source, target, visited)) return true;
    }
    return false;
}

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target) {
    std::unordered_set<const ggml_tensor *> visited;
    return depends_on(node, target, visited);
}

static std::string tensor_name(const ggml_tensor * tensor) {
    return tensor ? tensor->name : "";
}

static void write_tensor(std::ofstream & out, const char * stage,
                         const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32)
        throw std::runtime_error(std::string("expected F32 tensor for ") + stage);
    out << "stage\t" << stage << "\nnode\t" << tensor->name
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (int64_t index = 0; index < ggml_nelements(tensor); ++index) {
        if (index) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(tensor, index);
    }
    out << std::defaultfloat << '\n';
}

static bool eval_callback(ggml_tensor * node, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    const std::string source_name = tensor_name(node->src[0]);
    if (ask) {
        if (node->op == GGML_OP_MUL_MAT) {
            if (source_name == "blk.4.attn_q.weight") capture.q_projection = node;
            if (source_name == "blk.4.attn_k.weight") capture.k_projection = node;
            if (source_name == "blk.4.attn_v.weight") capture.v_projection = node;
        }
        if (node->op == GGML_OP_SSM_CONV) {
            const std::string weight_name = tensor_name(node->src[1]);
            if (weight_name == "blk.4.attn_k_conv.weight") capture.k_convolution = node;
            if (weight_name == "blk.4.attn_v_conv.weight") capture.v_convolution = node;
        }
        if (node->op == GGML_OP_SCALE && node->src[0] &&
            node->src[0]->op == GGML_OP_L2_NORM &&
            depends_on(node, capture.k_convolution) &&
            depends_on(node, capture.k_projection)) capture.k_output = node;
        if (node->op == GGML_OP_RMS_NORM &&
            depends_on(node, capture.v_convolution) &&
            depends_on(node, capture.v_projection)) capture.v_output = node;
        return node == capture.q_projection || node == capture.k_projection ||
               node == capture.v_projection || node == capture.k_convolution ||
               node == capture.v_convolution || node == capture.k_output ||
               node == capture.v_output;
    }

    try {
        if (node == capture.k_projection) {
            write_tensor(*capture.out, "layer4_k_projection_input", node->src[1]);
            write_tensor(*capture.out, "layer4_k_projection_output", node);
        }
        if (node == capture.v_projection) {
            write_tensor(*capture.out, "layer4_v_projection_input", node->src[1]);
            write_tensor(*capture.out, "layer4_v_projection_output", node);
        }
        if (node == capture.k_convolution) {
            write_tensor(*capture.out, "layer4_k_conv_window", node->src[0]);
            write_tensor(*capture.out, "layer4_k_conv_weights", node->src[1]);
            write_tensor(*capture.out, "layer4_k_conv_output", node);
        }
        if (node == capture.v_convolution) {
            write_tensor(*capture.out, "layer4_v_conv_window", node->src[0]);
            write_tensor(*capture.out, "layer4_v_conv_weights", node->src[1]);
            write_tensor(*capture.out, "layer4_v_conv_output", node);
        }
        if (node == capture.k_output)
            write_tensor(*capture.out, "layer4_k_output", node);
        if (node == capture.v_output)
            write_tensor(*capture.out, "layer4_v_output", node);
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
    if (argc != 3) fail("usage: inkling_layer4_kv_conv_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer4-kv-conv-v1\n"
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
    const int32_t count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens,
                                          32, true, false);
    if (count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t index = 0; index < count; ++index) {
        const int32_t batch_index = llama_batch_ext_add_token(batch, 0, tokens[index]);
        const llama_pos position = index;
        if (batch_index < 0 || !llama_batch_ext_set_pos(batch, batch_index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
        fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.q_projection || !capture.k_projection || !capture.v_projection ||
        !capture.k_convolution || !capture.v_convolution || !capture.k_output ||
        !capture.v_output)
        fail("layer-4 K/V projection or convolution graph mapping was not found");
    if (capture.k_projection->src[1] != capture.q_projection->src[1] ||
        capture.v_projection->src[1] != capture.q_projection->src[1])
        fail("layer-4 SWA K/V projections do not share the Q-normalized input");
    if (capture.k_convolution->src[1] == nullptr || capture.v_convolution->src[1] == nullptr)
        fail("layer-4 K/V convolution weights are missing");
    const int64_t taps = capture.k_convolution->src[1]->ne[0];
    const int64_t channels = capture.k_convolution->src[1]->ne[1];
    if (taps != 4 || channels != 1024 ||
        capture.v_convolution->src[1]->ne[0] != taps ||
        capture.v_convolution->src[1]->ne[1] != channels ||
        capture.k_projection->ne[0] != channels ||
        capture.v_projection->ne[0] != channels)
        fail("layer-4 K/V convolution dimensions differ from the pinned SWA contract");
    if (!capture.k_output->src[0] || capture.k_output->src[0]->op != GGML_OP_L2_NORM ||
        capture.k_output->op != GGML_OP_SCALE || capture.v_output->op != GGML_OP_RMS_NORM)
        fail("layer-4 K/V clip and norm graph mapping differs from the pinned source");
    float k_clip_epsilon = 0.0f;
    float k_clip_scale = 0.0f;
    float v_rms_epsilon = 0.0f;
    std::memcpy(&k_clip_epsilon, capture.k_output->src[0]->op_params,
                sizeof(k_clip_epsilon));
    std::memcpy(&k_clip_scale, capture.k_output->op_params, sizeof(k_clip_scale));
    std::memcpy(&v_rms_epsilon, capture.v_output->op_params, sizeof(v_rms_epsilon));
    out << "k_v_inputs_share_q_input\ttrue\n"
        << "k_conv_weight_name\t" << capture.k_convolution->src[1]->name
        << "\nv_conv_weight_name\t" << capture.v_convolution->src[1]->name
        << "\nconv_taps\t" << taps << "\nconv_channels\t" << channels
        << "\nk_output_depends_on_layer4_projection_and_convolution\ttrue"
        << "\nv_output_depends_on_layer4_projection_and_convolution\ttrue"
        << "\nk_clip_epsilon_hex\t" << std::hexfloat << k_clip_epsilon
        << "\nk_clip_scale_hex\t" << k_clip_scale
        << "\nv_rms_epsilon_hex\t" << v_rms_epsilon << std::defaultfloat
        << "\nk_output_op\t" << ggml_op_name(capture.k_output->op)
        << "\nk_l2_norm_op\t" << ggml_op_name(capture.k_output->src[0]->op)
        << "\nv_output_op\t" << ggml_op_name(capture.v_output->op) << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing layer-4 K/V convolution capture");
    return 0;
}
