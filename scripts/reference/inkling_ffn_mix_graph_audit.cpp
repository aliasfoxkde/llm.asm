/* Map graph ancestry of the post-mix FFN normalization input. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static const char * IDS[3] = {"11", "29", "41"};
struct Audit {
    ggml_tensor * ffn_inp[3] = {};
    size_t norm_seen[3] = {};
    bool ffn_seen[3] = {};
    std::ofstream * out = nullptr;
};
static void fail(const std::string & message) { std::cerr << message << '\n'; std::exit(2); }
static int callback_index(const ggml_tensor * node, const char * name) {
    for (int i = 0; i < 3; ++i) {
        if (std::string(node->name) == std::string(name) + "-" + IDS[i]) return i;
    }
    return -1;
}
static bool depends_on(const ggml_tensor * node, const ggml_tensor * target, int depth = 0) {
    if (!node || depth > 32) return false;
    if (node == target) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (depends_on(node->src[i], target, depth + 1)) return true;
    }
    return false;
}
static int add_ancestry(const ggml_tensor * node,
                        std::unordered_map<const ggml_tensor *, int> & ids,
                        std::vector<const ggml_tensor *> & nodes) {
    if (!node) return -1;
    const auto found = ids.find(node);
    if (found != ids.end()) return found->second;
    const int id = static_cast<int>(nodes.size());
    ids.emplace(node, id);
    nodes.push_back(node);
    for (int i = 0; i < GGML_MAX_SRC; ++i) add_ancestry(node->src[i], ids, nodes);
    return id;
}
static void emit_graph(std::ofstream & out, int visit, int root_id, const ggml_tensor * norm,
                       const ggml_tensor * ffn_inp,
                       const std::unordered_map<const ggml_tensor *, int> & ids,
                       const std::vector<const ggml_tensor *> & nodes) {
    out << "visit\t" << visit << "\nnorm_node\t" << norm->name
        << "\nnorm_input_op\t" << ggml_op_name(norm->src[0]->op)
        << "\nnorm_input_shape\t" << norm->src[0]->ne[0] << ',' << norm->src[0]->ne[1] << ','
        << norm->src[0]->ne[2] << ',' << norm->src[0]->ne[3]
        << "\nroot_id\t" << root_id << "\nnode_count\t" << nodes.size() << '\n';
    for (size_t id = 0; id < nodes.size(); ++id) {
        const ggml_tensor * node = nodes[id];
        out << "node\t" << id << '\t' << ggml_op_name(node->op) << '\t' << ggml_type_name(node->type)
            << '\t' << node->ne[0] << ',' << node->ne[1] << ',' << node->ne[2] << ',' << node->ne[3]
            << '\t' << (node->name ? node->name : "") << '\t' << (node == ffn_inp ? "ffn_inp" : "-");
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const auto found = ids.find(node->src[i]);
            out << '\t' << (found == ids.end() ? -1 : found->second);
        }
        out << '\n';
    }
}
static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & audit = *static_cast<Audit *>(user_data);
    int index = callback_index(node, "ffn_inp");
    if (index >= 0) {
        if (ask) return true;
        audit.ffn_inp[index] = node;
        audit.ffn_seen[index] = true;
        return true;
    }
    index = callback_index(node, "norm");
    if (index < 0) return false;
    if (ask) return true;
    ++audit.norm_seen[index];
    if (audit.norm_seen[index] != 4 || !audit.ffn_inp[index] || !node->src[0] ||
        !depends_on(node->src[0], audit.ffn_inp[index])) return true;
    std::unordered_map<const ggml_tensor *, int> ids;
    std::vector<const ggml_tensor *> nodes;
    const int root_id = add_ancestry(node->src[0], ids, nodes);
    emit_graph(*audit.out, index, root_id, node, audit.ffn_inp[index], ids, nodes);
    return true;
}
int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_mix_graph_audit MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open graph audit output");
    out << "format\tinkling-ffn-mix-graph-audit-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\n";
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
        if (!audit.ffn_seen[i] || audit.norm_seen[i] != 4) fail("expected four norm callbacks and matching FFN input");
    }
    llama_free(context); llama_model_free(model); llama_backend_free();
    if (!out) fail("graph audit write failed");
    return 0;
}
