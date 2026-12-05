/* Capture the raw layer-11 FFN mix tensors for an independent arithmetic check. */
#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

struct Capture {
    ggml_tensor * norm = nullptr;
    ggml_tensor * targets[5] = {};
    bool seen[5] = {};
    size_t norm_asked = 0;
    const char * roles[5] = {"normalized_state_stack", "query", "score_node_buffer_after_softmax", "probabilities", "mix_output"};
    std::ofstream * out = nullptr;
};
static void fail(const std::string & message) { std::cerr << message << '\n'; std::exit(2); }
static void set_targets(Capture & capture, ggml_tensor * norm) {
    ggml_tensor * raw = norm->src[0];
    if (!raw || raw->op != GGML_OP_RESHAPE || !raw->src[0]) fail("expected raw layer-11 mix reshape");
    ggml_tensor * mix = raw->src[0];
    if (mix->op != GGML_OP_MUL_MAT || !mix->src[0]) fail("expected weighted-state matmul");
    ggml_tensor * probabilities = mix->src[0];
    if (probabilities->op != GGML_OP_SOFT_MAX || !probabilities->src[0]) fail("expected mix softmax");
    ggml_tensor * score = probabilities->src[0];
    if (score->op != GGML_OP_MUL_MAT || !score->src[0] || !score->src[1]) fail("expected query score matmul");
    ggml_tensor * stack = score->src[0];
    ggml_tensor * repeat = score->src[1];
    if (stack->op != GGML_OP_CONCAT || repeat->op != GGML_OP_REPEAT || !repeat->src[0]) fail("expected state stack and repeated query");
    if (!repeat->src[0]->name || std::string(repeat->src[0]->name) != "blk.11.ffn_res_query.weight") fail("learned query tensor differs");
    capture.targets[0] = stack;
    capture.targets[1] = repeat->src[0];
    capture.targets[2] = score;
    capture.targets[3] = probabilities;
    capture.targets[4] = mix;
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
    if (capture.seen[role]) fail(std::string("duplicate capture: ") + capture.roles[role]);
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data) fail(std::string("selected tensor is not materialized F32: ") + capture.roles[role]);
    emit_tensor(*capture.out, capture.roles[role], tensor);
    capture.seen[role] = true;
}
static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const std::string name = node->name ? node->name : "";
    if (name == "norm-11") {
        if (ask) {
            ++capture.norm_asked;
            if (capture.norm_asked == 4) {
                capture.norm = node;
                set_targets(capture, node);
                return true;
            }
            return false;
        }
        if (node == capture.norm) {
            *capture.out << "score_softmax_data_alias\t"
                         << (capture.targets[2]->data == capture.targets[3]->data ? "true" : "false") << '\n';
            for (size_t i = 0; i < 5; ++i) capture_tensor(capture, i, capture.targets[i]);
            return true;
        }
    }
    return false;
}
int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_mix_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open capture output");
    out << "format\tinkling-ffn-mix-capture-v1\nsource_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\ngraph_index\t11\nstate_slot\t11\n"
        << "query_tensor\tblk.11.ffn_res_query.weight\nscore_scale\t0.020833333333333332\n";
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
    for (size_t i = 0; i < 5; ++i) if (!capture.seen[i]) fail(std::string("did not capture ") + capture.roles[i]);
    llama_free(context); llama_model_free(model); llama_backend_free();
    if (!out) fail("capture write failed");
    return 0;
}
