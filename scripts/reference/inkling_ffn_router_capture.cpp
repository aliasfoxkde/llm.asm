/* Capture F32 inputs and logits for the layer-11 MoE router projection. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * norm[3] = {};
    ggml_tensor * weighted[3] = {};
    ggml_tensor * logits[3] = {};
    size_t norm_asked[3] = {};
    bool activation_seen[3] = {};
    bool logits_seen[3] = {};
    std::unordered_map<const ggml_tensor *, std::vector<float>> activations;
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node, const char * prefix) {
    if (!node->name) return -1;
    for (int i = 0; i < 3; ++i) {
        if (std::string(node->name) == std::string(prefix) + "-" + SLOTS[i]) return i;
    }
    return -1;
}

static std::vector<float> tensor_values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data)
        fail("router capture tensor is not materialized F32");
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
        result[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return result;
}

static void emit(std::ofstream & out, const char * role, const ggml_tensor * tensor,
                 const std::vector<float> & values) {
    out << "role\t" << role << "\nnode_name\t" << (tensor->name ? tensor->name : "")
        << "\nop\t" << ggml_op_name(tensor->op) << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
        << "\nvalues_hex\t";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
    out << std::defaultfloat << '\n';
}

static void emit_visit(Capture & capture, int slot, ggml_tensor * logits) {
    ggml_tensor * gate = logits->src[0];
    ggml_tensor * activation = logits->src[1];
    if (!gate || !activation || activation != capture.weighted[slot])
        fail("router activation pointer differs from learned norm-weight output");
    if (!gate->name || std::string(gate->name) != "blk.11.ffn_gate_inp.weight")
        fail("router gate weight name differs");
    if (gate->type != GGML_TYPE_F32 || gate->ne[0] != 2304 || gate->ne[1] != 128 ||
        gate->ne[2] != 1 || gate->ne[3] != 1 || activation->type != GGML_TYPE_F32 ||
        activation->ne[0] != 2304 || activation->ne[1] != 8 || activation->ne[2] != 1 || activation->ne[3] != 1 ||
        logits->type != GGML_TYPE_F32 || logits->ne[0] != 128 || logits->ne[1] != 8 ||
        logits->ne[2] != 1 || logits->ne[3] != 1)
        fail("router tensor type/shape contract differs");
    auto found = capture.activations.find(activation);
    if (found == capture.activations.end()) fail("missing execution-time router activation snapshot");
    *capture.out << "visit\t" << SLOTS[slot] << "\nnorm_node\t" << capture.norm[slot]->name
                 << "\nrouter_weight_name\t" << gate->name
                 << "\nactivation_pointer_matches_norm_weight_mul\ttrue\n";
    emit(*capture.out, "router_weight", gate, tensor_values(gate));
    emit(*capture.out, "router_activation", activation, found->second);
    emit(*capture.out, "router_logits", logits, tensor_values(logits));
    *capture.out << "visit_end\n";
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int norm_slot = slot_index(node, "norm");
    if (ask && norm_slot >= 0) {
        ++capture.norm_asked[norm_slot];
        if (capture.norm_asked[norm_slot] == 4) {
            if (node->op != GGML_OP_RMS_NORM || node->type != GGML_TYPE_F32 || node->ne[0] != 2304 || node->ne[1] != 8)
                fail("expected FFN RMS norm callback");
            capture.norm[norm_slot] = node;
        }
        return true;
    }
    if (ask) {
        for (int slot = 0; slot < 3; ++slot) {
            if (capture.norm[slot] && node->op == GGML_OP_MUL && node->src[0] == capture.norm[slot]) {
                capture.weighted[slot] = node;
                return true;
            }
        }
        const int logits_slot = slot_index(node, "ffn_moe_logits");
        if (logits_slot >= 0) {
            if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) fail("router logits are not MUL_MAT");
            capture.logits[logits_slot] = node;
            return true;
        }
        return false;
    }
    for (int slot = 0; slot < 3; ++slot) {
        if (norm_slot == slot) return true;
        if (node == capture.weighted[slot]) {
            if (capture.activation_seen[slot]) fail("duplicate router activation snapshot");
            capture.activations[node] = tensor_values(node);
            capture.activation_seen[slot] = true;
            return true;
        }
        if (node == capture.logits[slot]) {
            if (capture.logits_seen[slot]) fail("duplicate router logits capture");
            emit_visit(capture, slot, node);
            capture.logits_seen[slot] = true;
            return true;
        }
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_router_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open router capture output");
    out << "format\tinkling-ffn-router-capture-v1\n"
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
        if (capture.norm_asked[i] != 4 || !capture.norm[i] || !capture.weighted[i] ||
            !capture.activation_seen[i] || !capture.logits[i] || !capture.logits_seen[i])
            fail("incomplete router capture at slot " + std::string(SLOTS[i]));
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("router capture write failed");
    return 0;
}
