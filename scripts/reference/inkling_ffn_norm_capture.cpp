/* Capture post-control FFN RMS inputs and outputs at three core state slots. */
#include "llama.h"
#include "ggml.h"
#include <cstring>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * norm[3] = {};
    ggml_tensor * input[3] = {};
    size_t asked[3] = {};
    bool seen[3] = {};
    float epsilon[3] = {};
    std::ofstream * out = nullptr;
    std::unordered_map<const ggml_tensor *, std::vector<float>> snapshots;
    std::deque<const ggml_tensor *> recent;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node) {
    if (!node->name) return -1;
    for (int i = 0; i < 3; ++i) {
        if (std::string(node->name) == std::string("norm-") + SLOTS[i]) return i;
    }
    return -1;
}

static bool capture_shape(const ggml_tensor * node) {
    return node->type == GGML_TYPE_F32 && node->ne[0] == 2304 && node->ne[1] == 8 &&
           node->ne[2] == 1 && node->ne[3] == 1;
}

static void set_target(Capture & capture, int slot, ggml_tensor * norm) {
    if (norm->op != GGML_OP_RMS_NORM || !norm->src[0] || !capture_shape(norm) ||
        !capture_shape(norm->src[0])) fail("FFN norm callback is not the expected F32 RMS_NORM");
    capture.norm[slot] = norm;
    capture.input[slot] = norm->src[0];
    std::memcpy(&capture.epsilon[slot], norm->op_params, sizeof(float));
}

static void snapshot(Capture & capture, const ggml_tensor * node) {
    for (auto prior = capture.recent.begin(); prior != capture.recent.end(); ++prior) {
        if (*prior == node) {
            capture.recent.erase(prior);
            break;
        }
    }
    std::vector<float> values(static_cast<size_t>(ggml_nelements(node)));
    for (int64_t i = 0; i < ggml_nelements(node); ++i)
        values[static_cast<size_t>(i)] = ggml_get_f32_1d(node, i);
    capture.snapshots[node] = std::move(values);
    capture.recent.push_back(node);
    if (capture.recent.size() > 256) {
        capture.snapshots.erase(capture.recent.front());
        capture.recent.pop_front();
    }
}

static void emit(Capture & capture, int slot, const char * role, const ggml_tensor * node) {
    auto found = capture.snapshots.find(node);
    if (found == capture.snapshots.end()) fail("missing execution-time norm tensor snapshot");
    const auto & values = found->second;
    *capture.out << "role\t" << role << "\nnode_name\t" << (node->name ? node->name : "")
                 << "\nop\t" << ggml_op_name(node->op) << "\ntype\t" << ggml_type_name(node->type)
                 << "\nshape\t" << node->ne[0] << ',' << node->ne[1] << ',' << node->ne[2] << ',' << node->ne[3]
                 << "\nvalues_hex\t";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) *capture.out << ',';
        *capture.out << std::hexfloat << values[i];
    }
    *capture.out << std::defaultfloat << '\n';
    (void)slot;
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int slot = slot_index(node);
    if (ask) {
        if (slot >= 0) {
            ++capture.asked[slot];
            if (capture.asked[slot] == 4) set_target(capture, slot, node);
            return true;
        }
        return capture_shape(node);
    }
    if (slot >= 0 && node == capture.norm[slot]) {
        if (capture.seen[slot]) fail("duplicate FFN norm capture");
        if (!capture.snapshots.count(capture.input[slot])) fail("FFN norm input snapshot missing");
        snapshot(capture, node);
        *capture.out << "visit\t" << SLOTS[slot] << "\nnorm_node\t" << node->name
                     << "\nrms_epsilon\t" << capture.epsilon[slot] << '\n';
        emit(capture, slot, "norm_input", capture.input[slot]);
        emit(capture, slot, "norm_output", node);
        *capture.out << "visit_end\n";
        capture.seen[slot] = true;
        return true;
    }
    if (capture_shape(node)) snapshot(capture, node);
    return slot >= 0 || capture_shape(node);
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_norm_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open FFN norm capture output");
    out << "format\tinkling-ffn-norm-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t11,29,41\n";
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
    for (int i = 0; i < 3; ++i) {
        if (capture.asked[i] != 4 || !capture.seen[i]) fail("expected one fourth norm callback per target slot");
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("FFN norm capture write failed");
    return 0;
}
