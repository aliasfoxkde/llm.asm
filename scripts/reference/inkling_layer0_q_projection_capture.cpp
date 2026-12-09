/* Capture the pinned layer-0 Q projection boundary for P1.332. */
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
    ggml_tensor * qcur = nullptr;
    ggml_tensor * q_projection = nullptr;
    ggml_tensor * q_input = nullptr;
    ggml_tensor * attention_rms = nullptr;
    ggml_tensor * layer_input = nullptr;
    std::unordered_map<const ggml_tensor *, std::vector<float>> snapshots;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static bool is_q_projection(const ggml_tensor * node) {
    return node && node->op == GGML_OP_MUL_MAT && node->src[0] &&
           std::string(node->src[0]->name) == "blk.0.attn_q.weight";
}

static ggml_tensor * find_q_projection(ggml_tensor * node,
                                       std::unordered_set<ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (is_q_projection(node)) return node;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (ggml_tensor * found = find_q_projection(node->src[i], seen)) return found;
    }
    return nullptr;
}

static bool is_capture_candidate(const ggml_tensor * node) {
    return node && node->type == GGML_TYPE_F32 && node->ne[1] == 8 &&
           node->ne[2] == 1 && node->ne[3] == 1 &&
           (node->ne[0] == 2304 || node->ne[0] == 3072);
}

static void identify_targets(Capture & capture, ggml_tensor * node) {
    if (std::string(node->name) != "Qcur-0") return;
    std::unordered_set<ggml_tensor *> seen;
    capture.q_projection = find_q_projection(node, seen);
    if (!capture.q_projection || !capture.q_projection->src[1])
        fail("Qcur-0 ancestry has no layer-0 Q projection over blk.0.attn_q.weight");
    capture.qcur = node;
    capture.q_input = capture.q_projection->src[1];

    seen.clear();
    std::vector<ggml_tensor *> pending{capture.q_input};
    while (!pending.empty()) {
        ggml_tensor * current = pending.back();
        pending.pop_back();
        if (!current || !seen.insert(current).second) continue;
        if (current->op == GGML_OP_RMS_NORM && current->src[0]) {
            capture.attention_rms = current;
            capture.layer_input = current->src[0];
            break;
        }
        for (int i = 0; i < GGML_MAX_SRC; ++i)
            if (current->src[i]) pending.push_back(current->src[i]);
    }
    if (!capture.attention_rms || !capture.layer_input)
        fail("Q projection input ancestry has no RMSNorm layer-input edge");
    if (capture.layer_input->type != GGML_TYPE_F32 ||
        capture.layer_input->ne[0] != 2304 || capture.layer_input->ne[1] != 8 ||
        capture.q_input->type != GGML_TYPE_F32 || capture.q_input->ne[0] != 2304 ||
        capture.q_input->ne[1] != 8 || capture.q_projection->type != GGML_TYPE_F32 ||
        capture.q_projection->ne[0] != 3072 || capture.q_projection->ne[1] != 8)
        fail("layer-0 Q capture tensor type or dimensions differ from the pinned fixture");
    if (std::string(capture.q_projection->src[0]->name) != "blk.0.attn_q.weight")
        fail("Q projection weight identity differs");
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    if (ask) {
        if (std::string(node->name) == "Qcur-0") identify_targets(capture, node);
        return is_capture_candidate(node);
    }
    if (is_capture_candidate(node)) {
        std::vector<float> values(static_cast<size_t>(ggml_nelements(node)));
        for (int64_t i = 0; i < ggml_nelements(node); ++i)
            values[static_cast<size_t>(i)] = ggml_get_f32_1d(node, i);
        capture.snapshots[node] = std::move(values);
    }
    return is_capture_candidate(node);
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
    if (argc != 3) fail("usage: inkling_layer0_q_projection_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open layer-0 Q capture output");
    out << "format\tinkling-layer0-q-projection-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\n"
        << "qcur_callback\tQcur-0\n";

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

    out << "visit\t0\n";
    emit(out, "layer_input", capture.layer_input, capture);
    emit(out, "attention_rms_output", capture.attention_rms, capture);
    emit(out, "q_projection_input", capture.q_input, capture);
    emit(out, "q_projection_output", capture.q_projection, capture);
    out << "visit_end\n";

    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("layer-0 Q capture write failed");
    return 0;
}
