/* Audit FFN cross-layer mix callback selection and the post-mix norm boundary. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

static const char * IDS[3] = {"11", "29", "41"};
struct Audit {
    ggml_tensor * norm[3] = {};
    ggml_tensor * ffn_inp[3] = {};
    size_t norm_asked[3] = {};
    size_t norm_seen[3] = {};
    bool ffn_seen[3] = {};
    size_t norm_depends_on_ffn[3] = {};
    std::ofstream * out = nullptr;
};
static void fail(const std::string & message) { std::cerr << message << '\n'; std::exit(2); }
static int callback_index(const ggml_tensor * node, const char * name) {
    for (int i = 0; i < 3; ++i)
        if (std::string(node->name) == std::string(name) + "-" + IDS[i]) return i;
    return -1;
}
static bool depends_on(const ggml_tensor * node, const ggml_tensor * target, int depth = 0) {
    if (!node || depth > 24) return false;
    if (node == target) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], target, depth + 1)) return true;
    return false;
}
static void emit(std::ofstream & out, const char * prefix, const ggml_tensor * tensor) {
    out << prefix << "_name\t" << tensor->name << "\n" << prefix << "_op\t" << ggml_op_name(tensor->op)
        << "\n" << prefix << "_type\t" << ggml_type_name(tensor->type) << "\n" << prefix << "_shape\t"
        << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3] << '\n';
}
static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & audit = *static_cast<Audit *>(user_data);
    int index = callback_index(node, "ffn_inp");
    if (index >= 0) {
        if (ask) return true;
        audit.ffn_inp[index] = node;
        audit.ffn_seen[index] = true;
        *audit.out << "visit\t" << index << "\nrole\tffn_inp\n";
        emit(*audit.out, "ffn_inp", node);
        return true;
    }
    index = callback_index(node, "norm");
    if (index < 0) return false;
    if (ask) {
        audit.norm[index] = node;
        ++audit.norm_asked[index];
        return true;
    }
    ++audit.norm_seen[index];
    if (!node->src[0]) fail("norm callback has no input");
    const bool depends = audit.ffn_inp[index] && depends_on(node->src[0], audit.ffn_inp[index]);
    audit.norm_depends_on_ffn[index] += depends;
    *audit.out << "visit\t" << index << "\nrole\tnorm_candidate\noccurrence\t" << audit.norm_seen[index]
               << "\ngraph_index\t" << IDS[index] << "\nstate_slot\t" << IDS[index]
               << "\nnorm_input_depends_on_ffn_inp\t" << (depends ? "true" : "false") << '\n';
    emit(*audit.out, "norm", node);
    emit(*audit.out, "mix_input", node->src[0]);
    return true;
}
int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_mix_audit MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open audit output");
    out << "format\tinkling-ffn-mix-audit-v1\nsource_revision\t171527522610996f5f0acf12334e185156ca8f44\nprompt\tWhat is 1 + 1?\nprompt_token_count\t8\n";
    Audit audit; audit.out = &out; llama_backend_init();
    auto model_params = llama_model_default_params(); model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params); if (!model) fail("model load failed");
    auto params = llama_context_default_params(); params.n_ctx = 128; params.n_batch = 16;
    params.n_threads = 1; params.n_threads_batch = 1; params.cb_eval = callback; params.cb_eval_user_data = &audit;
    auto * context = llama_init_from_model(model, params); if (!context) fail("context creation failed");
    auto * vocab = llama_model_get_vocab(model); llama_token tokens[32];
    const std::string prompt = "What is 1 + 1?";
    const int count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("prompt token count differs");
    auto batch = llama_batch_get_one(tokens, count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    for (int i = 0; i < 3; ++i) {
        if (!audit.ffn_seen[i] || audit.norm_asked[i] != 4 || audit.norm_seen[i] != 4 ||
            audit.norm_depends_on_ffn[i] != 1) fail("expected four norm callbacks and one FFN-mix dependency per visit");
    }
    llama_free(context); llama_model_free(model); llama_backend_free();
    if (!out) fail("audit output write failed");
    return 0;
}
