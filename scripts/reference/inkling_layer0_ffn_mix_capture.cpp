/* Capture the layer-0 residual mixer boundary on the pinned CPU path. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

struct Capture {
    ggml_tensor * scores = nullptr;
    ggml_tensor * mixed = nullptr;
    ggml_tensor * reshaped = nullptr;
    ggml_tensor * norm = nullptr;
    std::ofstream * out = nullptr;
};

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

static bool eval_callback(ggml_tensor * node, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    if (ask) {
        if (!capture.scores && node->op == GGML_OP_MUL_MAT &&
            depends_on(node->src[1], "blk.0.ffn_res_query.weight") &&
            depends_on(node->src[0], "ffn_inp-0")) capture.scores = node;
        if (capture.scores && !capture.mixed && node->op == GGML_OP_MUL_MAT &&
            node->src[0] && depends_on(node->src[0], capture.scores) &&
            node->src[1] && node->src[1]->op == GGML_OP_CONT &&
            depends_on(node->src[1], "ffn_inp-0")) capture.mixed = node;
        if (capture.mixed && !capture.reshaped && node->op == GGML_OP_RESHAPE &&
            depends_on(node, capture.mixed)) capture.reshaped = node;
        if (capture.reshaped && !capture.norm && node->op == GGML_OP_RMS_NORM &&
            depends_on(node, capture.reshaped) && depends_on(node, "blk.0.ffn_norm.weight"))
            capture.norm = node;
        return node == capture.scores || node == capture.mixed || node == capture.reshaped || node == capture.norm;
    }
    try {
        if (node == capture.scores) {
            write_tensor(*capture.out, "mix_scores", node);
            write_tensor(*capture.out, "mix_states", node->src[0]);
            write_tensor(*capture.out, "mix_queries", node->src[1]);
        }
        if (node == capture.mixed) write_tensor(*capture.out, "mix_output", node);
        if (node == capture.reshaped) write_tensor(*capture.out, "mix_reshaped", node);
        if (node == capture.norm) write_tensor(*capture.out, "ffn_norm_output", node);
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
    if (argc != 3) fail("usage: inkling_layer0_ffn_mix_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer0-ffn-mix-v1\n"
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
    const int32_t count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.scores || !capture.mixed || !capture.reshaped || !capture.norm)
        fail("layer-0 FFN mixer, reshape or normalization graph mapping was not found");
    out << "query_weight\tblk.0.ffn_res_query.weight\n"
        << "norm_weight\tblk.0.ffn_norm.weight\n"
        << "scores_node\t" << capture.scores->name << "\nmix_node\t" << capture.mixed->name
        << "\nreshape_node\t" << capture.reshaped->name << "\nnorm_node\t" << capture.norm->name << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing FFN mix capture");
    return 0;
}
