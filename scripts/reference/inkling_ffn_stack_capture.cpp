/* Capture raw block states and normalized concat feeding the layer-11 FFN mix. */
#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

struct Capture {
    ggml_tensor * norm_callback = nullptr;
    ggml_tensor * stack = nullptr;
    ggml_tensor * state_norms[3] = {};
    ggml_tensor * state_inputs[3] = {};
    bool seen[7] = {};
    size_t norm_asked = 0;
    std::ofstream * out = nullptr;
    std::unordered_map<const ggml_tensor *, std::vector<float>> snapshots;
};
static const char * ROLES[7] = {
    "state_0_input", "state_0_normalized", "state_1_input", "state_1_normalized",
    "state_2_input", "state_2_normalized", "normalized_state_stack"
};
static void fail(const std::string & message) { std::cerr << message << '\n'; std::exit(2); }
static void collect_state_norms(ggml_tensor * node, std::vector<ggml_tensor *> & norms) {
    if (!node) fail("state stack contains a null source");
    if (node->op == GGML_OP_CONCAT) {
        if (!node->src[0] || !node->src[1]) fail("state concat source is missing");
        collect_state_norms(node->src[0], norms);
        collect_state_norms(node->src[1], norms);
        return;
    }
    if (node->op == GGML_OP_RMS_NORM && node->ne[0] == 2304 && node->ne[2] == 8) {
        norms.push_back(node);
        return;
    }
    fail("unexpected leaf in normalized state stack");
}
static void set_targets(Capture & capture, ggml_tensor * norm_callback) {
    ggml_tensor * root = norm_callback->src[0];
    if (!root || root->op != GGML_OP_RESHAPE || !root->src[0] || root->src[0]->op != GGML_OP_MUL_MAT)
        fail("expected raw layer-11 mix reshape");
    ggml_tensor * probabilities = root->src[0]->src[0];
    if (!probabilities || probabilities->op != GGML_OP_SOFT_MAX || !probabilities->src[0] ||
        probabilities->src[0]->op != GGML_OP_MUL_MAT) fail("expected mix score path");
    capture.stack = probabilities->src[0]->src[0];
    if (!capture.stack || capture.stack->op != GGML_OP_CONCAT || capture.stack->ne[0] != 2304 ||
        capture.stack->ne[1] != 3 || capture.stack->ne[2] != 8) fail("state stack shape differs");
    std::vector<ggml_tensor *> norms;
    collect_state_norms(capture.stack, norms);
    if (norms.size() != 3) fail("expected three ordered RMS-normalized block states");
    for (size_t i = 0; i < norms.size(); ++i) {
        ggml_tensor * reshape = norms[i]->src[0];
        if (!reshape || reshape->op != GGML_OP_RESHAPE || !reshape->src[0]) fail("RMS source is not a reshaped block state");
        capture.state_norms[i] = norms[i];
        capture.state_inputs[i] = reshape->src[0];
    }
    capture.norm_callback = norm_callback;
}
static void emit_tensor(std::ofstream & out, const char * role, const ggml_tensor * tensor) {
    out << "role\t" << role << "\nnode_name\t" << (tensor->name ? tensor->name : "")
        << "\nop\t" << ggml_op_name(tensor->op) << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
        << "\nvalues_hex\t";
    const int64_t count = ggml_nelements(tensor);
    for (int64_t i = 0; i < count; ++i) {
        if (i) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(tensor, i);
    }
    out << std::defaultfloat << '\n';
}
static void capture_tensor(Capture & capture, size_t role, const ggml_tensor * tensor) {
    if (capture.seen[role]) fail(std::string("duplicate capture: ") + ROLES[role]);
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data) fail(std::string("state tensor is not materialized F32: ") + ROLES[role]);
    auto saved = capture.snapshots.find(tensor);
    if (saved == capture.snapshots.end()) fail(std::string("missing execution-time snapshot: ") + ROLES[role]);
    ggml_tensor copy = *tensor;
    copy.data = saved->second.data();
    emit_tensor(*capture.out, ROLES[role], &copy);
    capture.seen[role] = true;
}
static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const bool candidate = node->type == GGML_TYPE_F32 &&
        ((node->ne[0] == 2304 && node->ne[1] == 8 && node->ne[2] == 1) ||
         (node->ne[0] == 2304 && node->ne[1] == 1 && node->ne[2] == 8) ||
         (node->ne[0] == 2304 && node->ne[1] == 3 && node->ne[2] == 8));
    if (!ask && candidate) {
        std::vector<float> values(static_cast<size_t>(ggml_nelements(node)));
        for (int64_t i = 0; i < ggml_nelements(node); ++i) values[static_cast<size_t>(i)] = ggml_get_f32_1d(node, i);
        capture.snapshots[node] = std::move(values);
    }
    const std::string name = node->name ? node->name : "";
    if (name != "norm-11") return candidate;
    if (ask) {
        ++capture.norm_asked;
            if (capture.norm_asked != 4) return candidate;
        set_targets(capture, node);
        return true;
    }
    if (node != capture.norm_callback) return candidate;
    for (size_t i = 0; i < 3; ++i) {
        capture_tensor(capture, 2*i, capture.state_inputs[i]);
        capture_tensor(capture, 2*i + 1, capture.state_norms[i]);
    }
    capture_tensor(capture, 6, capture.stack);
    return true;
}
int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_stack_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open stack capture output");
    out << "format\tinkling-ffn-stack-capture-v1\nsource_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\ngraph_index\t11\nstate_slot\t11\n"
        << "state_count\t3\nrms_epsilon\t0.000001\n";
    Capture capture; capture.out = &out; llama_backend_init();
    auto model_params = llama_model_default_params(); model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params); if (!model) fail("model load failed");
    auto params = llama_context_default_params(); params.n_ctx = 128; params.n_batch = 16;
    params.n_threads = 1; params.n_threads_batch = 1; params.cb_eval = callback; params.cb_eval_user_data = &capture;
    auto * context = llama_init_from_model(model, params); if (!context) fail("context creation failed");
    auto * vocab = llama_model_get_vocab(model); llama_token tokens[32];
    const std::string prompt = "What is 1 + 1?";
    const int count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("prompt token count differs");
    auto batch = llama_batch_get_one(tokens, count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    if (!capture.norm_callback || capture.norm_asked != 4) fail("did not identify the fourth layer-11 norm callback");
    for (bool seen : capture.seen) if (!seen) fail("state capture incomplete");
    llama_free(context); llama_model_free(model); llama_backend_free();
    if (!out) fail("stack capture write failed");
    return 0;
}
