/* Capture sigmoid probabilities, expert selection bias and biased scores. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * probabilities[3] = {};
    ggml_tensor * biased[3] = {};
    ggml_tensor * bias[3] = {};
    bool probabilities_seen[3] = {};
    bool biased_seen[3] = {};
    std::unordered_map<const ggml_tensor *, std::vector<float>> snapshots;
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

static std::vector<float> values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data) fail("router-bias tensor is not materialized F32");
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
        result[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return result;
}

static void emit(std::ofstream & out, const char * role, const ggml_tensor * tensor,
                 const std::vector<float> & data) {
    out << "role\t" << role << "\nnode_name\t" << (tensor->name ? tensor->name : "")
        << "\nop\t" << ggml_op_name(tensor->op) << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nunary_op\t" << (tensor->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(tensor)) : "none")
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
        << "\nvalues_hex\t";
    for (size_t i = 0; i < data.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << data[i];
    }
    out << std::defaultfloat << '\n';
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int probs_slot = slot_index(node, "ffn_moe_probs");
    const int biased_slot = slot_index(node, "ffn_moe_probs_biased");
    if (ask) {
        if (probs_slot >= 0) {
            if (node->type != GGML_TYPE_F32 || node->ne[0] != 128 || node->ne[1] != 8 ||
                node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID)
                fail("router sigmoid contract differs");
            capture.probabilities[probs_slot] = node;
            return true;
        }
        if (biased_slot >= 0) {
            if (node->op != GGML_OP_ADD || node->type != GGML_TYPE_F32 || node->ne[0] != 128 || node->ne[1] != 8 ||
                node->src[0] != capture.probabilities[biased_slot] || !node->src[1])
                fail("router selection-bias ADD contract differs");
            capture.biased[biased_slot] = node;
            capture.bias[biased_slot] = node->src[1];
            if (capture.bias[biased_slot]->type != GGML_TYPE_F32 || capture.bias[biased_slot]->ne[0] != 128 ||
                capture.bias[biased_slot]->ne[1] != 1 || capture.bias[biased_slot]->ne[2] != 1 ||
                capture.bias[biased_slot]->ne[3] != 1 || !capture.bias[biased_slot]->name ||
                std::string(capture.bias[biased_slot]->name) != "blk.11.exp_probs_b.bias")
                fail("router expert-selection bias tensor contract differs: name=" +
                     std::string(capture.bias[biased_slot]->name ? capture.bias[biased_slot]->name : "") +
                     " type=" + ggml_type_name(capture.bias[biased_slot]->type) + " shape=" +
                     std::to_string(capture.bias[biased_slot]->ne[0]) + "," +
                     std::to_string(capture.bias[biased_slot]->ne[1]) + "," +
                     std::to_string(capture.bias[biased_slot]->ne[2]) + "," +
                     std::to_string(capture.bias[biased_slot]->ne[3]));
            return true;
        }
        return false;
    }
    if (probs_slot >= 0 && node == capture.probabilities[probs_slot]) {
        capture.snapshots[node] = values(node);
        capture.probabilities_seen[probs_slot] = true;
        return true;
    }
    if (biased_slot >= 0 && node == capture.biased[biased_slot]) {
        if (capture.biased_seen[biased_slot]) fail("duplicate biased probability capture");
        auto found = capture.snapshots.find(capture.probabilities[biased_slot]);
        if (found == capture.snapshots.end()) fail("sigmoid probability snapshot missing");
        *capture.out << "visit\t" << SLOTS[biased_slot] << "\nprobabilities_node\t" << capture.probabilities[biased_slot]->name
                     << "\nbiased_node\t" << node->name << '\n';
        emit(*capture.out, "probabilities", capture.probabilities[biased_slot], found->second);
        emit(*capture.out, "selection_bias", capture.bias[biased_slot], values(capture.bias[biased_slot]));
        emit(*capture.out, "biased_scores", node, values(node));
        *capture.out << "visit_end\n";
        capture.biased_seen[biased_slot] = true;
        return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_router_bias_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open router-bias capture output");
    out << "format\tinkling-ffn-router-bias-capture-v1\n"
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
        if (!capture.probabilities_seen[i] || !capture.biased[i] || !capture.biased_seen[i])
            fail("router selection-bias capture incomplete");
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("router-bias capture write failed");
    return 0;
}
