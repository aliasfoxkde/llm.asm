/* Capture the layer-2 attention projection and its stateful post-convolution bridge. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

struct Capture {
    ggml_tensor * table = nullptr;
    ggml_tensor * sub = nullptr;
    ggml_tensor * flash = nullptr;
    ggml_tensor * gate_projection = nullptr;
    ggml_tensor * sigmoid = nullptr;
    ggml_tensor * gated = nullptr;
    ggml_tensor * output_projection = nullptr;
    ggml_tensor * convolution = nullptr;
    ggml_tensor * residual = nullptr;
    ggml_tensor * attention_output = nullptr;
    ggml_tensor * block_input = nullptr;
    ggml_tensor * residual_add = nullptr;
    ggml_tensor * ffn_input = nullptr;
    size_t flash_requests = 0;
    size_t flash_observations = 0;
    size_t attn_out_requests = 0;
    size_t attn_out_observations = 0;
    size_t ffn_input_requests = 0;
    size_t ffn_input_observations = 0;
    bool saw_flash = false;
    bool saw_gate_input = false;
    bool saw_gate_projection = false;
    bool saw_sigmoid = false;
    bool saw_gated = false;
    bool saw_block_input = false;
    std::ofstream * out = nullptr;
};

static bool shape(const ggml_tensor * tensor, int64_t a, int64_t b, int64_t c) {
    return tensor && tensor->ne[0] == a && tensor->ne[1] == b &&
           tensor->ne[2] == c && tensor->ne[3] == 1;
}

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

static bool depends_on(const ggml_tensor * node, const char * name) {
    std::unordered_set<const ggml_tensor *> seen;
    return depends_on(node, name, seen);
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

static bool eval_callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    if (ask) {
        if (!capture.table && node->op == GGML_OP_MUL_MAT && shape(node, 1025, 24, 8) &&
            depends_on(node->src[0], "blk.2.attn_rel_bias.weight"))
            capture.table = node;
        if (capture.table && !capture.sub && node->op == GGML_OP_SUB && node->src[0] == capture.table)
            capture.sub = node;
        if (capture.sub && !capture.flash && node->op == GGML_OP_FLASH_ATTN_EXT && node->src[6] == capture.sub)
            capture.flash = node;
        if (node->op == GGML_OP_FLASH_ATTN_EXT) ++capture.flash_requests;
        if (!capture.gate_projection && node->op == GGML_OP_MUL_MAT && node->src[0] &&
            std::string(node->src[0]->name) == "blk.2.attn_gate.weight")
            capture.gate_projection = node;
        if (capture.gate_projection && !capture.sigmoid && node->op == GGML_OP_UNARY &&
            node->src[0] == capture.gate_projection) {
            int32_t unary = -1;
            std::memcpy(&unary, node->op_params, sizeof(unary));
            if (unary == GGML_UNARY_OP_SIGMOID) capture.sigmoid = node;
        }
        if (capture.flash && capture.sigmoid && !capture.gated && node->op == GGML_OP_MUL &&
            ((depends_on(node->src[0], capture.flash) && depends_on(node->src[1], capture.sigmoid)) ||
             (depends_on(node->src[1], capture.flash) && depends_on(node->src[0], capture.sigmoid))))
            capture.gated = node;
        if (!capture.output_projection && node->op == GGML_OP_MUL_MAT && node->src[0] &&
            std::string(node->src[0]->name) == "blk.2.attn_output.weight")
            capture.output_projection = node;
        std::unordered_set<const ggml_tensor *> ancestry;
        if (!capture.convolution && capture.output_projection && node->op == GGML_OP_SSM_CONV &&
            depends_on(node, capture.output_projection, ancestry)) capture.convolution = node;
        ancestry.clear();
        std::unordered_set<const ggml_tensor *> projection_path;
        if (!capture.residual && capture.convolution && capture.output_projection && node->op == GGML_OP_ADD &&
            depends_on(node, capture.convolution, ancestry) &&
            depends_on(node, capture.output_projection, projection_path)) capture.residual = node;
        ancestry.clear();
        if (!capture.attention_output && capture.residual && node->op == GGML_OP_SCALE &&
            depends_on(node, capture.residual, ancestry)) capture.attention_output = node;
        if (!capture.block_input && std::string(node->name) == "l_out-1")
            capture.block_input = node;
        if (!capture.residual_add && capture.attention_output && node->op == GGML_OP_ADD &&
            (node->src[0] == capture.attention_output || node->src[1] == capture.attention_output)) {
            ggml_tensor * block_input = node->src[0] == capture.attention_output ? node->src[1] : node->src[0];
            if (block_input == capture.block_input) capture.residual_add = node;
        }
        if (capture.residual_add && !capture.ffn_input && node == capture.residual_add)
            capture.ffn_input = node;
        if (node == capture.attention_output) ++capture.attn_out_requests;
        if (node == capture.ffn_input) ++capture.ffn_input_requests;
        return node->op == GGML_OP_FLASH_ATTN_EXT || node == capture.gate_projection ||
               node == capture.sigmoid || node == capture.gated || node == capture.output_projection ||
               node == capture.convolution || node == capture.residual || node == capture.attention_output ||
               node == capture.block_input || node == capture.residual_add || node == capture.ffn_input;
    }
    if (node->op == GGML_OP_FLASH_ATTN_EXT) ++capture.flash_observations;
    if (node == capture.attention_output) ++capture.attn_out_observations;
    if (node == capture.ffn_input) ++capture.ffn_input_observations;
    try {
        if (node == capture.flash) {
            write_tensor(*capture.out, "flash", node);
            capture.saw_flash = true;
        }
        if (node == capture.gate_projection) {
            write_tensor(*capture.out, "gate_input", node->src[1]);
            capture.saw_gate_input = true;
            write_tensor(*capture.out, "gate_preact", node);
            capture.saw_gate_projection = true;
        }
        if (node == capture.sigmoid) {
            write_tensor(*capture.out, "gate_sigmoid", node);
            capture.saw_sigmoid = true;
        }
        if (node == capture.gated) {
            write_tensor(*capture.out, "gated_attention", node);
            capture.saw_gated = true;
        }
        if (node == capture.output_projection) {
            write_tensor(*capture.out, "projection_input", node->src[1]);
            write_tensor(*capture.out, "projection_output", node);
        }
        if (node == capture.convolution) {
            write_tensor(*capture.out, "conv_window", node->src[0]);
            write_tensor(*capture.out, "conv_weights", node->src[1]);
            write_tensor(*capture.out, "conv_raw", node);
        }
        if (node == capture.residual) {
            write_tensor(*capture.out, "conv_reshaped", node->src[0] == capture.output_projection ? node->src[1] : node->src[0]);
            write_tensor(*capture.out, "conv_residual", node);
        }
        if (node == capture.attention_output) write_tensor(*capture.out, "attn_out", node);
        if (node == capture.block_input) {
            write_tensor(*capture.out, "block_input", node);
            capture.saw_block_input = true;
        }
        if (node == capture.residual_add) {
            write_tensor(*capture.out, "ffn_inp", node);
        }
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
    if (argc != 3) fail("usage: inkling_layer2_post_conv_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer2-ffn-input-join-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nposition_ids\t0,1,2,3,4,5,6,7\nvisit\t0\nslot\t0\n";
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
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (token_count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t i = 0; i < token_count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.table || !capture.sub || !capture.flash || !capture.gate_projection ||
        !capture.sigmoid || !capture.gated || !capture.output_projection || capture.flash_requests != 48 ||
        capture.flash_observations != capture.flash_requests || !capture.saw_flash ||
        !capture.saw_gate_input || !capture.saw_gate_projection || !capture.saw_sigmoid || !capture.saw_gated)
        fail("layer-2 flash/gate/product graph mapping or callback coverage differs");
    if (!capture.convolution || !capture.residual || !capture.attention_output ||
        !capture.block_input || !capture.saw_block_input || !capture.residual_add || !capture.ffn_input ||
        capture.attn_out_requests == 0 ||
        capture.attn_out_observations != capture.attn_out_requests || capture.ffn_input_requests == 0 ||
        capture.ffn_input_observations != capture.ffn_input_requests)
        fail("layer-2 post-attention residual/ffn_inp graph chain or callback coverage differs");
    float attention_output_scale = 0.0f;
    std::memcpy(&attention_output_scale, capture.attention_output->op_params, sizeof(attention_output_scale));
    ggml_tensor * residual_block_input = capture.residual_add->src[0] == capture.attention_output
        ? capture.residual_add->src[1] : capture.residual_add->src[0];
    if (residual_block_input != capture.block_input)
        fail("layer-2 residual input is not the captured layer-0 l_out tensor");
    out << "flash_callback_requests\t" << capture.flash_requests
        << "\nflash_callback_observations\t" << capture.flash_observations
        << "\ngate_weight_name\t" << capture.gate_projection->src[0]->name
        << "\ngate_input_node\t" << capture.gate_projection->src[1]->name
        << "\nflash_node\t" << capture.flash->name
        << "\nflash_bias_source\t" << capture.flash->src[6]->name
        << "\ngate_projection_node\t" << capture.gate_projection->name
        << "\nsigmoid_node\t" << capture.sigmoid->name
        << "\ngated_node\t" << capture.gated->name << '\n';
    out << "output_weight_name\t" << capture.output_projection->src[0]->name
        << "\noutput_weight_type\t" << ggml_type_name(capture.output_projection->src[0]->type)
        << "\noutput_weight_shape\t" << capture.output_projection->src[0]->ne[0] << ','
        << capture.output_projection->src[0]->ne[1] << ',' << capture.output_projection->src[0]->ne[2]
        << ',' << capture.output_projection->src[0]->ne[3]
        << "\noutput_projection_node\t" << capture.output_projection->name
        << "\nconvolution_node\t" << capture.convolution->name
        << "\nconvolution_weight_name\t" << capture.convolution->src[1]->name
        << "\nconvolution_weight_shape\t" << capture.convolution->src[1]->ne[0] << ','
        << capture.convolution->src[1]->ne[1] << ',' << capture.convolution->src[1]->ne[2] << ','
        << capture.convolution->src[1]->ne[3]
        << "\nconvolution_window_shape\t" << capture.convolution->src[0]->ne[0] << ','
        << capture.convolution->src[0]->ne[1] << ',' << capture.convolution->src[0]->ne[2] << ','
        << capture.convolution->src[0]->ne[3]
        << "\nconvolution_raw_shape\t" << capture.convolution->ne[0] << ',' << capture.convolution->ne[1] << ','
        << capture.convolution->ne[2] << ',' << capture.convolution->ne[3]
        << "\nresidual_node\t" << capture.residual->name
        << "\nattn_out_node\t" << capture.attention_output->name
        << "\nattn_out_scale_hex\t" << std::hexfloat << attention_output_scale << std::defaultfloat
        << "\nresidual_add_node\t" << capture.residual_add->name
        << "\nblock_input_node\t" << capture.block_input->name
        << "\nffn_inp_node\t" << capture.ffn_input->name
        << "\nattn_out_callback_requests\t" << capture.attn_out_requests
        << "\nattn_out_callback_observations\t" << capture.attn_out_observations
        << "\nffn_inp_callback_requests\t" << capture.ffn_input_requests
        << "\nffn_inp_callback_observations\t" << capture.ffn_input_observations << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing gate capture");
    return 0;
}
