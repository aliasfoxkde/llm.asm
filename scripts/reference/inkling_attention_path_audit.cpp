/* Map the dense layer-11 attention score, softmax, and value path. */
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

static const char * TABLE_WEIGHTS[3] = {"node_2010", "node_4598", "node_7703"};

struct Audit {
    std::vector<ggml_tensor *> nodes;
    std::ofstream * out = nullptr;
    size_t requested_observations = 0;
    size_t delivered_observations = 0;
};

static int distance_from(const ggml_tensor * node, const ggml_tensor * target);
static void emit_tensor(std::ofstream & out, int visit, const char * role,
                        const ggml_tensor * node, int distance = -1);

static bool eval_callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & audit = *static_cast<Audit *>(user_data);
    if (ask) {
        audit.nodes.push_back(node);
        const bool observe = node->op == GGML_OP_FLASH_ATTN_EXT;
        if (observe) ++audit.requested_observations;
        return observe;
    }
    ++audit.delivered_observations;
    if (node->op == GGML_OP_FLASH_ATTN_EXT)
        emit_tensor(*audit.out, -1, "evaluated_flash_attention_callback", node);
    return true;
}

static int dependency_distance(const ggml_tensor * node, const ggml_tensor * target,
                              std::unordered_set<const ggml_tensor *> & seen) {
    if (!node) return std::numeric_limits<int>::max();
    if (node == target) return 0;
    if (!seen.insert(node).second) return std::numeric_limits<int>::max();
    int best = std::numeric_limits<int>::max();
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const int parent = dependency_distance(node->src[i], target, seen);
        if (parent < best) best = parent;
    }
    return best == std::numeric_limits<int>::max() ? best : best + 1;
}

static int distance_from(const ggml_tensor * node, const ggml_tensor * target) {
    std::unordered_set<const ggml_tensor *> seen;
    return dependency_distance(node, target, seen);
}

static void emit_tensor(std::ofstream & out, int visit, const char * role,
                        const ggml_tensor * node, int distance) {
    if (!node) {
        out << "node\t" << visit << '\t' << role << "\tnull\t-\t-\t-\t" << distance << "\t-\n";
        return;
    }
    out << "node\t" << visit << '\t' << role << '\t' << ggml_op_name(node->op) << '\t'
        << node->name << '\t' << ggml_type_name(node->type) << '\t'
        << node->ne[0] << ',' << node->ne[1] << ',' << node->ne[2] << ',' << node->ne[3]
        << '\t' << distance << '\t';
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (i) out << ',';
        out << (node->src[i] ? node->src[i]->name : "-");
    }
    out << '\n';
}

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_attention_path_audit MODEL.gguf OUTPUT.tsv");
    Audit audit;
    std::ofstream out(argv[2], std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open output file");
    audit.out = &out;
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
    context_params.cb_eval_user_data = &audit;
    auto * context = llama_init_from_model(model, context_params);
    if (!context) fail("context creation failed");
    const auto * vocab = llama_model_get_vocab(model);
    const std::string prompt = "What is 1 + 1?";
    llama_token tokens[32];
    const int32_t n_tokens = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (n_tokens != 8) fail("prompt token count differs from pinned fixture");
    out << "format\tinkling-attention-path-audit-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt_token_count\t" << n_tokens << '\n';
    auto batch = llama_batch_get_one(tokens, n_tokens);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    out << "callback_requests\t" << audit.requested_observations << '\n'
        << "callback_observations\t" << audit.delivered_observations << '\n';

    for (int visit = 0; visit < 3; ++visit) {
        const ggml_tensor * table = nullptr;
        for (const auto * node : audit.nodes) {
            if (node->op == GGML_OP_MUL_MAT && node->src[0] &&
                std::string(node->src[0]->name) == TABLE_WEIGHTS[visit]) {
                if (table) fail("ambiguous relative table producer for visit " + std::to_string(visit));
                table = node;
            }
        }
        if (!table) fail("relative table producer missing for visit " + std::to_string(visit));
        std::vector<std::pair<const ggml_tensor *, int>> sub_nodes;
        for (const auto * node : audit.nodes) {
            if (node->op == GGML_OP_SUB && node->src[0] == table) {
                sub_nodes.emplace_back(node, distance_from(node, table));
            }
        }
        if (sub_nodes.size() != 1) fail("table subtraction mapping ambiguous for visit " + std::to_string(visit));
        const auto * sub = sub_nodes[0].first;
        emit_tensor(out, visit, "table_matmul", table);
        emit_tensor(out, visit, "table_sink_sub", sub, sub_nodes[0].second);
        emit_tensor(out, visit, "sink_operand", sub->src[1]);

        std::vector<const ggml_tensor *> flash_nodes;
        for (const auto * node : audit.nodes) {
            if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[6] == sub) {
                flash_nodes.push_back(node);
            }
        }
        if (flash_nodes.size() != 1)
            fail("indexed flash-attention node mapping is missing or ambiguous for visit " + std::to_string(visit));
        const auto * flash = flash_nodes[0];
        emit_tensor(out, visit, "indexed_flash_attention", flash);
        emit_tensor(out, visit, "query_operand", flash->src[0]);
        emit_tensor(out, visit, "key_operand", flash->src[1]);
        emit_tensor(out, visit, "value_operand", flash->src[2]);
        emit_tensor(out, visit, "attention_mask", flash->src[3]);
        emit_tensor(out, visit, "zero_sink_operand", flash->src[4]);
        emit_tensor(out, visit, "relative_bias_operand", flash->src[6]);
        emit_tensor(out, visit, "relative_position_indices", flash->src[7]);
    }

    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed to write audit output");
    return 0;
}
