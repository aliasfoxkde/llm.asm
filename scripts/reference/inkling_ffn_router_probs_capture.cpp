/* Capture router sigmoid probabilities at layer-11 core visits. */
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
    ggml_tensor * logits[3] = {};
    ggml_tensor * probabilities[3] = {};
    bool logits_seen[3] = {};
    bool probabilities_seen[3] = {};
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
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data) fail("router tensor is not materialized F32");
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
    const int logits_slot = slot_index(node, "ffn_moe_logits");
    const int probs_slot = slot_index(node, "ffn_moe_probs");
    if (ask) {
        if (logits_slot >= 0) {
            if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->ne[0] != 128 || node->ne[1] != 8)
                fail("router logits contract differs");
            capture.logits[logits_slot] = node;
            return true;
        }
        if (probs_slot >= 0) {
            if (node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID ||
                node->type != GGML_TYPE_F32 || node->ne[0] != 128 ||
                node->ne[1] != 8 || node->src[0] != capture.logits[probs_slot])
                fail("router probabilities are not sigmoid(logits)");
            capture.probabilities[probs_slot] = node;
            return true;
        }
        return false;
    }
    if (logits_slot >= 0 && node == capture.logits[logits_slot]) {
        if (capture.logits_seen[logits_slot]) fail("duplicate router logits snapshot");
        capture.snapshots[node] = values(node);
        capture.logits_seen[logits_slot] = true;
        return true;
    }
    if (probs_slot >= 0 && node == capture.probabilities[probs_slot]) {
        if (capture.probabilities_seen[probs_slot]) fail("duplicate router probability capture");
        const auto found = capture.snapshots.find(capture.logits[probs_slot]);
        if (found == capture.snapshots.end()) fail("router logits snapshot missing");
        *capture.out << "visit\t" << SLOTS[probs_slot] << "\nlogits_node\t" << capture.logits[probs_slot]->name
                     << "\nprobabilities_node\t" << node->name << '\n';
        emit(*capture.out, "router_logits", capture.logits[probs_slot], found->second);
        emit(*capture.out, "router_probabilities", node, values(node));
        *capture.out << "visit_end\n";
        capture.probabilities_seen[probs_slot] = true;
        return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_router_probs_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open router probability capture output");
    out << "format\tinkling-ffn-router-probs-capture-v1\n"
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
        if (!capture.logits_seen[i] || !capture.probabilities_seen[i]) fail("router probability capture incomplete");
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("router probability capture write failed");
    return 0;
}
