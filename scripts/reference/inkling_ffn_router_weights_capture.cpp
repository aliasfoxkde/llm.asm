/* Capture router probabilities, selected expert IDs and gathered router weights. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * probabilities[3] = {};
    ggml_tensor * selected[3] = {};
    ggml_tensor * weights[3] = {};
    std::vector<float> probability_values[3];
    std::vector<int32_t> selected_values[3];
    bool probabilities_seen[3] = {};
    bool selected_seen[3] = {};
    bool weights_seen[3] = {};
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node, const char * prefix) {
    if (!node->name) return -1;
    for (int i = 0; i < 3; ++i)
        if (std::string(node->name) == std::string(prefix) + "-" + SLOTS[i]) return i;
    return -1;
}

static std::vector<float> float_values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data) fail("router tensor is not materialized F32");
    std::vector<float> values(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) values[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return values;
}

static std::vector<int32_t> int_values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_I32 || !tensor->data) fail("expert IDs are not materialized I32");
    std::vector<int32_t> values(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) values[static_cast<size_t>(i)] = ggml_get_i32_1d(tensor, i);
    return values;
}

static void emit_f32(std::ofstream & out, const char * role, const ggml_tensor * node, const std::vector<float> & values) {
    out << "role\t" << role << "\nnode_name\t" << node->name << "\nop\t" << ggml_op_name(node->op)
        << "\ntype\t" << ggml_type_name(node->type) << "\nshape\t" << node->ne[0] << ',' << node->ne[1]
        << ',' << node->ne[2] << ',' << node->ne[3] << "\nvalues_hex\t";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
    out << std::defaultfloat << '\n';
}

static void emit_i32(std::ofstream & out, const char * role, const ggml_tensor * node, const std::vector<int32_t> & values) {
    out << "role\t" << role << "\nnode_name\t" << node->name << "\nop\t" << ggml_op_name(node->op)
        << "\ntype\t" << ggml_type_name(node->type) << "\nshape\t" << node->ne[0] << ',' << node->ne[1]
        << ',' << node->ne[2] << ',' << node->ne[3] << "\nvalues_i32\t";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << '\n';
}

static bool has_probability_ancestor(ggml_tensor * node, ggml_tensor * expected) {
    for (int depth = 0; node && depth < 5; ++depth) {
        if (node == expected) return true;
        if (node->op != GGML_OP_RESHAPE && node->op != GGML_OP_VIEW && node->op != GGML_OP_CONT) return false;
        node = node->src[0];
    }
    return false;
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int probs_slot = slot_index(node, "ffn_moe_probs");
    const int selected_slot = slot_index(node, "ffn_moe_topk");
    const int weights_slot = slot_index(node, "ffn_moe_weights");
    if (ask) {
        if (probs_slot >= 0) {
            if (node->type != GGML_TYPE_F32 || node->ne[0] != 128 || node->ne[1] != 8 || node->op != GGML_OP_UNARY)
                fail("router probability contract differs");
            capture.probabilities[probs_slot] = node;
            return true;
        }
        if (selected_slot >= 0) {
            if (node->type != GGML_TYPE_I32 || node->ne[0] != 8 || node->ne[1] != 8)
                fail("selected expert ID contract differs");
            capture.selected[selected_slot] = node;
            return true;
        }
        if (weights_slot >= 0) {
            if (node->op != GGML_OP_GET_ROWS || node->type != GGML_TYPE_F32 || node->ne[0] != 1 ||
                node->ne[1] != 8 || node->ne[2] != 8 || node->src[1] != capture.selected[weights_slot] ||
                !has_probability_ancestor(node->src[0], capture.probabilities[weights_slot]))
                fail("router weights GET_ROWS ancestry/contract differs");
            capture.weights[weights_slot] = node;
            return true;
        }
        return false;
    }
    if (probs_slot >= 0 && node == capture.probabilities[probs_slot]) {
        if (capture.probabilities_seen[probs_slot]) fail("duplicate probability capture");
        capture.probability_values[probs_slot] = float_values(node);
        capture.probabilities_seen[probs_slot] = true;
        return true;
    }
    if (selected_slot >= 0 && node == capture.selected[selected_slot]) {
        if (capture.selected_seen[selected_slot]) fail("duplicate selected-ID capture");
        capture.selected_values[selected_slot] = int_values(node);
        capture.selected_seen[selected_slot] = true;
        return true;
    }
    if (weights_slot >= 0 && node == capture.weights[weights_slot]) {
        if (capture.weights_seen[weights_slot] || !capture.probabilities_seen[weights_slot] || !capture.selected_seen[weights_slot])
            fail("router-weight inputs were not captured before output");
        *capture.out << "visit\t" << SLOTS[weights_slot] << '\n';
        emit_f32(*capture.out, "router_probabilities", capture.probabilities[weights_slot], capture.probability_values[weights_slot]);
        emit_i32(*capture.out, "selected_experts", capture.selected[weights_slot], capture.selected_values[weights_slot]);
        emit_f32(*capture.out, "gathered_weights", node, float_values(node));
        *capture.out << "visit_end\n";
        capture.weights_seen[weights_slot] = true;
        return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_router_weights_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open router-weight capture output");
    out << "format\tinkling-ffn-router-weights-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t11,29,41\n"
        << "expert_count\t128\ntop_k\t8\n";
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
    for (int i = 0; i < 3; ++i)
        if (!capture.probabilities_seen[i] || !capture.selected_seen[i] || !capture.weights[i] || !capture.weights_seen[i])
            fail("router-weight capture incomplete");
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("router-weight capture write failed");
    return 0;
}
