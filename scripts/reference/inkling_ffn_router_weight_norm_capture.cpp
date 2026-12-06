/* Capture selected router weights, denominator construction and normalized output. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * weights[3] = {};
    ggml_tensor * sums[3] = {};
    ggml_tensor * denominators[3] = {};
    ggml_tensor * normalized[3] = {};
    std::vector<float> weights_values[3];
    std::vector<float> sum_values[3];
    std::vector<float> denominator_values[3];
    bool weights_seen[3] = {};
    bool sums_seen[3] = {};
    bool denominators_seen[3] = {};
    bool normalized_seen[3] = {};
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

static std::vector<float> values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data) fail("normalization tensor is not materialized F32");
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) result[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return result;
}

static ggml_tensor * find_base(ggml_tensor * tensor) {
    for (int depth = 0; tensor && depth < 6; ++depth) {
        if (tensor->op != GGML_OP_RESHAPE && tensor->op != GGML_OP_VIEW && tensor->op != GGML_OP_CONT && tensor->op != GGML_OP_PERMUTE)
            return tensor;
        tensor = tensor->src[0];
    }
    return nullptr;
}

static void emit(std::ofstream & out, const char * role, const ggml_tensor * tensor, const std::vector<float> & data) {
    out << "role\t" << role << "\nnode_name\t" << tensor->name << "\nop\t" << ggml_op_name(tensor->op)
        << "\ntype\t" << ggml_type_name(tensor->type) << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1]
        << ',' << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (size_t i = 0; i < data.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << data[i];
    }
    out << std::defaultfloat << '\n';
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int weights_slot = slot_index(node, "ffn_moe_weights");
    const int sum_slot = slot_index(node, "ffn_moe_weights_sum");
    const int denominator_slot = slot_index(node, "ffn_moe_weights_sum_clamped");
    const int normalized_slot = slot_index(node, "ffn_moe_weights_norm");
    if (ask) {
        if (weights_slot >= 0) {
            if (node->op != GGML_OP_GET_ROWS || node->type != GGML_TYPE_F32 || node->ne[0] != 1 || node->ne[1] != 8 || node->ne[2] != 8)
                fail("selected router weight contract differs");
            capture.weights[weights_slot] = node;
            return true;
        }
        if (sum_slot >= 0) {
            if (node->op != GGML_OP_SUM_ROWS || node->type != GGML_TYPE_F32 || node->ne[0] != 1 || node->ne[1] != 8 ||
                find_base(node->src[0]) != capture.weights[sum_slot])
                fail("router weight row-sum contract or ancestry differs");
            capture.sums[sum_slot] = node;
            return true;
        }
        if (denominator_slot >= 0) {
            if (node->type != GGML_TYPE_F32 || node->ne[0] != 1 || node->ne[1] != 8 || node->src[0] != capture.sums[denominator_slot])
                fail("router weight denominator contract differs");
            capture.denominators[denominator_slot] = node;
            return true;
        }
        if (normalized_slot >= 0) {
            if (node->op != GGML_OP_DIV || node->type != GGML_TYPE_F32 || node->ne[0] != 8 || node->ne[1] != 8 ||
                find_base(node->src[0]) != capture.weights[normalized_slot] || node->src[1] != capture.denominators[normalized_slot])
                fail("normalized router weight DIV ancestry/contract differs");
            capture.normalized[normalized_slot] = node;
            return true;
        }
        return false;
    }
    if (weights_slot >= 0 && node == capture.weights[weights_slot]) {
        if (capture.weights_seen[weights_slot]) fail("duplicate selected-weight capture");
        capture.weights_values[weights_slot] = values(node);
        capture.weights_seen[weights_slot] = true;
        return true;
    }
    if (sum_slot >= 0 && node == capture.sums[sum_slot]) {
        if (!capture.weights_seen[sum_slot]) fail("selected weights missing before sum capture");
        capture.sum_values[sum_slot] = values(node);
        capture.sums_seen[sum_slot] = true;
        return true;
    }
    if (denominator_slot >= 0 && node == capture.denominators[denominator_slot]) {
        if (!capture.sums_seen[denominator_slot]) fail("weight sum missing before denominator capture");
        capture.denominator_values[denominator_slot] = values(node);
        capture.denominators_seen[denominator_slot] = true;
        return true;
    }
    if (normalized_slot >= 0 && node == capture.normalized[normalized_slot]) {
        if (!capture.denominators_seen[normalized_slot]) fail("weight denominator missing before normalized output");
        *capture.out << "visit\t" << SLOTS[normalized_slot] << "\nepsilon\t1e-20\n";
        emit(*capture.out, "selected_weights", capture.weights[normalized_slot], capture.weights_values[normalized_slot]);
        emit(*capture.out, "weight_sum", capture.sums[normalized_slot], capture.sum_values[normalized_slot]);
        emit(*capture.out, "weight_denominator", capture.denominators[normalized_slot], capture.denominator_values[normalized_slot]);
        emit(*capture.out, "normalized_weights", node, values(node));
        *capture.out << "visit_end\n";
        capture.normalized_seen[normalized_slot] = true;
        return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_router_weight_norm_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open router-weight normalization output");
    out << "format\tinkling-ffn-router-weight-norm-capture-v1\n"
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
        if (!capture.weights_seen[i] || !capture.sums[i] || !capture.denominators[i] || !capture.normalized_seen[i])
            fail("router-weight normalization capture incomplete");
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("router-weight normalization output write failed");
    return 0;
}
