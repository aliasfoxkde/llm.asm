/* Capture the relative-table minus sink broadcast node for one Inkling visit. */
#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static const char * TABLE_WEIGHT_NAMES[3] = {"node_2010", "node_4598", "node_7703"};

struct Capture {
    size_t target_visit = 0;
    ggml_tensor *table_nodes[3] = {};
    ggml_tensor *selected_node = nullptr;
    std::string output_name;
    std::string error;
    size_t matching_sub_nodes[3] = {};
    std::vector<float> table;
    std::vector<float> sink;
    std::vector<float> output;
};

static std::vector<float> read_f32(const ggml_tensor *tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32) return {};
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (size_t i = 0; i < result.size(); ++i)
        result[i] = ggml_get_f32_1d(tensor, static_cast<int64_t>(i));
    return result;
}

static int table_visit(const ggml_tensor *node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0]) return -1;
    for (int i = 0; i < 3; ++i)
        if (std::string(node->src[0]->name) == TABLE_WEIGHT_NAMES[i]) return i;
    return -1;
}

static bool eval_callback(ggml_tensor *node, bool ask, void *user_data) {
    auto &capture = *static_cast<Capture *>(user_data);
    if (ask) {
        const int table_index = table_visit(node);
        if (table_index >= 0) {
            capture.table_nodes[table_index] = node;
            return false;
        }
        if (node->op != GGML_OP_SUB || !node->src[0] || !node->src[1]) return false;
        for (size_t visit = 0; visit < 3; ++visit) {
            if (capture.table_nodes[visit] != node->src[0]) continue;
            ++capture.matching_sub_nodes[visit];
            if (visit != capture.target_visit) return false;
            if (node->type != GGML_TYPE_F32 || node->src[0]->type != GGML_TYPE_F32 ||
                node->src[1]->type != GGML_TYPE_F32 || node->ne[0] != 1025 ||
                node->ne[1] != 24 || node->ne[2] != 8 || node->ne[3] != 1 ||
                node->src[0]->ne[0] != 1025 || node->src[0]->ne[1] != 24 ||
                node->src[0]->ne[2] != 8 || node->src[1]->ne[0] != 1 ||
                node->src[1]->ne[1] != 24 || node->src[1]->ne[2] != 8) {
                capture.error = "selected table-sink SUB has unexpected type or broadcast shape";
                return true;
            }
            capture.selected_node = node;
            return true;
        }
        return false;
    }
    if (node != capture.selected_node) return false;
    capture.table = read_f32(node->src[0]);
    capture.sink = read_f32(node->src[1]);
    capture.output = read_f32(node);
    capture.output_name = node->name;
    if (capture.table.empty() || capture.sink.empty() || capture.output.empty())
        capture.error = "selected table-sink SUB capture is empty";
    return true;
}

static void write_values(std::ofstream &out, const char *key, const std::vector<float> &values) {
    out << key << '\t';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
    out << '\n';
}

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc != 4) fail("usage: inkling_table_sink_sub_trace MODEL.gguf VISIT_INDEX OUTPUT.tsv");
    Capture capture;
    char *end = nullptr;
    const unsigned long long visit = std::strtoull(argv[2], &end, 10);
    if (!end || *end || visit > 2) fail("VISIT_INDEX must be 0, 1, or 2");
    capture.target_visit = static_cast<size_t>(visit);

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("model load failed");
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 128;
    context_params.n_batch = 16;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.cb_eval = eval_callback;
    context_params.cb_eval_user_data = &capture;
    struct llama_context *context = llama_init_from_model(model, context_params);
    if (!context) fail("context creation failed");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const std::string prompt = "What is 1 + 1?";
    std::vector<llama_token> tokens(32);
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(),
        static_cast<int32_t>(prompt.size()), tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    if (token_count != 8 || token_count > static_cast<int32_t>(context_params.n_batch))
        fail("prompt token count differs from pinned eight-token fixture");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    if (!capture.error.empty()) fail(capture.error);
    if (!capture.selected_node || capture.output.empty())
        fail("target table-sink SUB was not captured");
    for (size_t i = 0; i < 3; ++i)
        if (!capture.table_nodes[i] || capture.matching_sub_nodes[i] != 1)
            fail("table node/subtraction mapping is absent or ambiguous");

    std::ofstream out(argv[3], std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-table-sink-sub-trace-v1\n"
        << "prompt\t" << prompt << "\nprompt_token_count\t" << token_count << '\n'
        << "visit_index\t" << capture.target_visit << "\nstate_slot\t"
        << (capture.target_visit == 0 ? 11 : capture.target_visit == 1 ? 29 : 41) << '\n'
        << "table_weight_node\t" << TABLE_WEIGHT_NAMES[capture.target_visit]
        << "\ntable_output_node\t" << capture.table_nodes[capture.target_visit]->name
        << "\noutput_name\t" << capture.output_name << '\n'
        << "matching_sub_nodes_for_visits\t" << capture.matching_sub_nodes[0] << ','
        << capture.matching_sub_nodes[1] << ',' << capture.matching_sub_nodes[2] << '\n'
        << "table_ne\t1025,24,8,1\nsink_ne\t1,24,8,1\noutput_ne\t1025,24,8,1\n";
    write_values(out, "table_input_hex", capture.table);
    write_values(out, "sink_input_hex", capture.sink);
    write_values(out, "output_hex", capture.output);
    if (!out) fail("failed to write subtraction trace");
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
