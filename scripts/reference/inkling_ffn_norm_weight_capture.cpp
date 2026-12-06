/* Capture the learned FFN norm-weight multiply at layer-11 core visits. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * norm[3] = {};
    ggml_tensor * weighted[3] = {};
    ggml_tensor * weight[3] = {};
    size_t norm_asked[3] = {};
    bool seen[3] = {};
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node, const char * prefix) {
    if (!node->name) return -1;
    for (int i = 0; i < 3; ++i) {
        if (std::string(node->name) == std::string(prefix) + "-" + SLOTS[i]) return i;
    }
    return -1;
}

static bool norm_shape(const ggml_tensor * node) {
    return node->type == GGML_TYPE_F32 && node->ne[0] == 2304 && node->ne[1] == 8 &&
           node->ne[2] == 1 && node->ne[3] == 1;
}

static void emit(std::ofstream & out, const char * role, const ggml_tensor * node,
                 const std::vector<float> & values) {
    out << "role\t" << role << "\nnode_name\t" << (node->name ? node->name : "")
        << "\nop\t" << ggml_op_name(node->op) << "\ntype\t" << ggml_type_name(node->type)
        << "\nshape\t" << node->ne[0] << ',' << node->ne[1] << ',' << node->ne[2] << ',' << node->ne[3]
        << "\nvalues_hex\t";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
    out << std::defaultfloat << '\n';
}

static std::vector<float> values(const ggml_tensor * node) {
    if (!node || node->type != GGML_TYPE_F32 || !node->data) fail("norm-weight tensor is not materialized F32");
    std::vector<float> result(static_cast<size_t>(ggml_nelements(node)));
    for (int64_t i = 0; i < ggml_nelements(node); ++i)
        result[static_cast<size_t>(i)] = ggml_get_f32_1d(node, i);
    return result;
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int norm_slot = slot_index(node, "norm");
    if (ask && norm_slot >= 0) {
        ++capture.norm_asked[norm_slot];
        if (capture.norm_asked[norm_slot] == 4) {
            if (node->op != GGML_OP_RMS_NORM || !norm_shape(node)) fail("expected FFN RMS norm callback");
            capture.norm[norm_slot] = node;
        }
        return true;
    }
    for (int slot = 0; slot < 3; ++slot) {
        if (ask && capture.norm[slot] && node->op == GGML_OP_MUL && node->src[0] == capture.norm[slot]) {
            ggml_tensor * weight = node->src[1];
            if (!norm_shape(node) || !weight || weight->type != GGML_TYPE_F32 ||
                weight->ne[0] != 2304 || weight->ne[1] != 1 || weight->ne[2] != 1 || weight->ne[3] != 1)
                fail("FFN norm-weight MUL contract differs");
            capture.weighted[slot] = node;
            capture.weight[slot] = weight;
            return true;
        }
    }
    if (!ask && norm_slot >= 0) return true;
    if (ask) return false;
    for (int slot = 0; slot < 3; ++slot) {
        if (node == capture.weighted[slot]) {
            if (capture.seen[slot]) fail("duplicate FFN norm-weight capture");
            const std::vector<float> weight_values = values(capture.weight[slot]);
            const std::vector<float> weighted_values = values(node);
            *capture.out << "visit\t" << SLOTS[slot] << "\nnorm_node\t" << capture.norm[slot]->name
                         << "\nweight_name\t" << (capture.weight[slot]->name ? capture.weight[slot]->name : "") << '\n';
            emit(*capture.out, "norm_weight", capture.weight[slot], weight_values);
            emit(*capture.out, "weighted_output", node, weighted_values);
            *capture.out << "visit_end\n";
            capture.seen[slot] = true;
            return true;
        }
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_norm_weight_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open norm-weight capture output");
    out << "format\tinkling-ffn-norm-weight-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t11,29,41\n";
    Capture capture;
    capture.out = &out;
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("model load failed");
    auto params = llama_context_default_params();
    params.n_ctx = 128;
    params.n_batch = 16;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.cb_eval = callback;
    params.cb_eval_user_data = &capture;
    auto * context = llama_init_from_model(model, params);
    if (!context) fail("context creation failed");
    auto * vocab = llama_model_get_vocab(model);
    llama_token tokens[32];
    const std::string prompt = "What is 1 + 1?";
    const int count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("prompt token count differs");
    auto batch = llama_batch_get_one(tokens, count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    for (int i = 0; i < 3; ++i) {
        if (capture.norm_asked[i] != 4) fail("norm callback count differs at slot " + std::string(SLOTS[i]) + ": " + std::to_string(capture.norm_asked[i]));
        if (!capture.norm[i]) fail("norm callback pointer missing at slot " + std::string(SLOTS[i]));
        if (!capture.weighted[i] || !capture.seen[i]) fail("weighted multiply callback missing at slot " + std::string(SLOTS[i]));
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("norm-weight capture write failed");
    return 0;
}
