/* Capture the pinned layer-0 V projection boundary for P1.338. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct Capture {
    ggml_tensor * vcur = nullptr;
    ggml_tensor * v_projection = nullptr;
    ggml_tensor * v_input = nullptr;
    ggml_tensor * v_norm = nullptr;
    std::string v_norm_weight_name;
    std::unordered_map<const ggml_tensor *, std::vector<float>> snapshots;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static bool is_v_projection(const ggml_tensor * node) {
    return node && node->op == GGML_OP_MUL_MAT && node->src[0] &&
           std::string(node->src[0]->name) == "blk.0.attn_v.weight";
}

static ggml_tensor * find_v_projection(ggml_tensor * node,
                                       std::unordered_set<ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (is_v_projection(node)) return node;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (ggml_tensor * found = find_v_projection(node->src[i], seen)) return found;
    return nullptr;
}

static ggml_tensor * find_v_input_norm(ggml_tensor * node,
                                        std::unordered_set<ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    const auto is_norm_weight = [](const ggml_tensor * tensor) {
        if (!tensor) return false;
        const std::string name(tensor->name);
        return name == "blk.0.attn_norm.weight" ||
               name == "blk.0.attn_v_inp_norm.weight";
    };
    const bool learned_weight = is_norm_weight(node->src[0]) || is_norm_weight(node->src[1]);
    if (node->op == GGML_OP_MUL && learned_weight)
        return node;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (ggml_tensor * found = find_v_input_norm(node->src[i], seen)) return found;
    return nullptr;
}

static bool is_capture_candidate(const ggml_tensor * node) {
    if (!node || node->type != GGML_TYPE_F32 || node->ne[1] != 8 || node->ne[3] != 1)
        return false;
    const bool matrix = (node->ne[2] == 1 &&
                         (node->ne[0] == 1024 || node->ne[0] == 2304));
    const bool vcur = node->ne[0] == 128 && node->ne[2] == 8;
    return matrix || vcur;
}

static void identify_targets(Capture & capture, ggml_tensor * node) {
    if (std::string(node->name) != "Vcur-0") return;
    std::unordered_set<ggml_tensor *> seen;
    capture.v_projection = find_v_projection(node, seen);
    if (!capture.v_projection || !capture.v_projection->src[1])
        fail("Vcur-0 ancestry has no layer-0 V projection over blk.0.attn_v.weight");
    capture.vcur = node;
    capture.v_input = capture.v_projection->src[1];
    seen.clear();
    capture.v_norm = find_v_input_norm(capture.v_input, seen);
    if (!capture.v_norm)
        fail("V projection input has no pinned learned attention normalization ancestry");
    const std::string norm_source0 = capture.v_norm->src[0] ? capture.v_norm->src[0]->name : "";
    const std::string norm_source1 = capture.v_norm->src[1] ? capture.v_norm->src[1]->name : "";
    capture.v_norm_weight_name = norm_source0 == "blk.0.attn_norm.weight"
        || norm_source0 == "blk.0.attn_v_inp_norm.weight" ? norm_source0 : norm_source1;
    if (capture.v_norm_weight_name != "blk.0.attn_norm.weight" &&
        capture.v_norm_weight_name != "blk.0.attn_v_inp_norm.weight")
        fail("V input learned norm tensor is outside the pinned SWA/full-attention contract");
    if (capture.v_input->type != GGML_TYPE_F32 || capture.v_input->ne[0] != 2304 ||
        capture.v_input->ne[1] != 8 || capture.v_projection->type != GGML_TYPE_F32 ||
        capture.v_projection->ne[0] != 1024 || capture.v_projection->ne[1] != 8 ||
        capture.vcur->type != GGML_TYPE_F32 || capture.vcur->ne[0] != 128 ||
        capture.vcur->ne[1] != 8 || capture.vcur->ne[2] != 8)
        fail("layer-0 V capture tensor type or dimensions differ from the pinned contract");
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    if (ask && std::string(node->name) == "Vcur-0") identify_targets(capture, node);
    if (!is_capture_candidate(node)) return false;
    if (!ask) {
        std::vector<float> values(static_cast<size_t>(ggml_nelements(node)));
        for (int64_t i = 0; i < ggml_nelements(node); ++i)
            values[static_cast<size_t>(i)] = ggml_get_f32_1d(node, i);
        capture.snapshots[node] = std::move(values);
    }
    return true;
}

static void emit(std::ofstream & out, const char * role, const ggml_tensor * tensor,
                 const Capture & capture) {
    auto found = capture.snapshots.find(tensor);
    if (!tensor || found == capture.snapshots.end() || !tensor->data ||
        found->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
        fail(std::string("missing layer-0 capture snapshot: ") + role);
    out << "role\t" << role << "\nnode_name\t" << tensor->name
        << "\nop\t" << ggml_op_name(tensor->op)
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3]
        << "\nsource0_name\t" << (tensor->src[0] ? tensor->src[0]->name : "")
        << "\nsource1_name\t" << (tensor->src[1] ? tensor->src[1]->name : "")
        << "\nvalues_hex\t";
    for (size_t i = 0; i < found->second.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << found->second[i];
    }
    out << std::defaultfloat << '\n';
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_layer0_v_projection_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open layer-0 V capture output");
    out << "format\tinkling-layer0-v-projection-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\n"
        << "vcur_callback\tVcur-0\n";

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("model load failed");
    Capture capture;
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
    const std::string prompt = "What is 1 + 1?";
    llama_token tokens[32];
    const int count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("pinned prompt token count differs");
    auto batch = llama_batch_get_one(tokens, count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");

    out << "v_input_norm_weight\t" << capture.v_norm_weight_name << '\n'
        << "visit\t0\n";
    emit(out, "v_projection_input", capture.v_input, capture);
    emit(out, "v_projection_output", capture.v_projection, capture);
    emit(out, "vcur_output", capture.vcur, capture);
    out << "visit_end\n";
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("layer-0 V capture write failed");
    return 0;
}
