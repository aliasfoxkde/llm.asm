/* Capture biased router scores and selected experts at graph callback visits. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * biased[3] = {};
    ggml_tensor * selected[3] = {};
    bool biased_seen[3] = {};
    bool selected_seen[3] = {};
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

static void emit_scores(std::ofstream & out, const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 128 || tensor->ne[1] != 8 || !tensor->data)
        fail("biased router scores are not materialized F32 [128,8]");
    out << "role\tbiased_scores\nnode_name\t" << tensor->name << "\nop\t" << ggml_op_name(tensor->op)
        << "\ntype\t" << ggml_type_name(tensor->type) << "\nshape\t" << tensor->ne[0] << ','
        << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        if (i) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(tensor, i);
    }
    out << std::defaultfloat << '\n';
}

static void emit_selected(std::ofstream & out, const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_I32 || tensor->ne[0] != 8 || tensor->ne[1] != 8 || !tensor->data)
        fail("selected experts are not materialized I32 [8,8]");
    out << "node_name\t" << tensor->name << "\nop\t" << ggml_op_name(tensor->op)
        << "\ntype\t" << ggml_type_name(tensor->type) << "\nshape\t" << tensor->ne[0] << ','
        << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_i32\t";
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        if (i) out << ',';
        out << ggml_get_i32_1d(tensor, i);
    }
    out << '\n';
}

static ggml_tensor * find_argsort(ggml_tensor * tensor) {
    for (int depth = 0; tensor && depth < 4; ++depth) {
        if (tensor->op == GGML_OP_ARGSORT) return tensor;
        if (tensor->op != GGML_OP_VIEW && tensor->op != GGML_OP_RESHAPE && tensor->op != GGML_OP_PERMUTE)
            return nullptr;
        tensor = tensor->src[0];
    }
    return nullptr;
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int biased_slot = slot_index(node, "ffn_moe_probs_biased");
    const int selected_slot = slot_index(node, "ffn_moe_topk");
    if (ask) {
        if (biased_slot >= 0) {
            if (node->op != GGML_OP_ADD || node->type != GGML_TYPE_F32 || node->ne[0] != 128 || node->ne[1] != 8)
                fail("biased-score input contract differs");
            capture.biased[biased_slot] = node;
            return true;
        }
        if (selected_slot >= 0) {
            if (node->type != GGML_TYPE_I32 || node->ne[0] != 8 || node->ne[1] != 8)
                fail("top-k result contract differs: type=" + std::string(ggml_type_name(node->type)) +
                     " shape=" + std::to_string(node->ne[0]) + "," + std::to_string(node->ne[1]));
            auto * argsort = find_argsort(node);
            if (!argsort || argsort->src[0] != capture.biased[selected_slot])
                fail("selected top-k is not argsort of the captured biased scores");
            capture.selected[selected_slot] = node;
            return true;
        }
        return false;
    }
    if (biased_slot >= 0 && node == capture.biased[biased_slot]) {
        if (capture.biased_seen[biased_slot]) fail("duplicate biased-score capture");
        *capture.out << "visit\t" << SLOTS[biased_slot] << '\n';
        emit_scores(*capture.out, node);
        capture.biased_seen[biased_slot] = true;
        return true;
    }
    if (selected_slot >= 0 && node == capture.selected[selected_slot]) {
        if (capture.selected_seen[selected_slot]) fail("duplicate top-k capture");
        if (!capture.biased_seen[selected_slot]) fail("biased-score snapshot missing before top-k");
        auto * argsort = find_argsort(node);
        *capture.out << "role\tselected_experts\nargsort_node\t" << argsort->name << "\nargsort_input_node\t"
                     << argsort->src[0]->name << "\nargsort_order\tDESC\n";
        emit_selected(*capture.out, node);
        *capture.out << "visit_end\n";
        capture.selected_seen[selected_slot] = true;
        return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_router_topk_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open top-k capture output");
    out << "format\tinkling-ffn-router-topk-capture-v1\n"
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
        if (!capture.biased_seen[i] || !capture.selected[i] || !capture.selected_seen[i]) fail("top-k capture incomplete");
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("top-k capture write failed");
    return 0;
}
