/* Audit the normalized layer-11 FFN activation entering the MoE router. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Audit {
    ggml_tensor * norm[3] = {};
    ggml_tensor * weighted[3] = {};
    ggml_tensor * logits[3] = {};
    size_t norm_asked[3] = {};
    bool seen[3] = {};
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

static bool norm_shape(const ggml_tensor * node) {
    return node->type == GGML_TYPE_F32 && node->ne[0] == 2304 && node->ne[1] == 8 &&
           node->ne[2] == 1 && node->ne[3] == 1;
}

static void emit_visit(Audit & audit, int slot, const ggml_tensor * logits) {
    const ggml_tensor * activation = logits->src[1];
    const ggml_tensor * gate = logits->src[0];
    if (!activation || !gate) fail("MoE router matrix inputs missing");
    if (activation != audit.weighted[slot]) fail("router activation is not the learned norm-weight output");
    if (gate->name == nullptr || std::string(gate->name) != "blk.11.ffn_gate_inp.weight")
        fail("router weight tensor name differs");
    *audit.out << "visit\t" << SLOTS[slot] << "\nnorm_node\t" << audit.norm[slot]->name
               << "\nactivation_node\t" << activation->name
               << "\nactivation_op\t" << ggml_op_name(activation->op)
               << "\nactivation_type\t" << ggml_type_name(activation->type)
               << "\nactivation_shape\t" << activation->ne[0] << ',' << activation->ne[1] << ','
               << activation->ne[2] << ',' << activation->ne[3]
               << "\nrouter_op\t" << ggml_op_name(logits->op)
               << "\nrouter_type\t" << ggml_type_name(logits->type)
               << "\nrouter_shape\t" << logits->ne[0] << ',' << logits->ne[1] << ','
               << logits->ne[2] << ',' << logits->ne[3]
               << "\nrouter_weight_name\t" << gate->name
               << "\nactivation_pointer_matches_norm_weight_mul\ttrue\nvisit_end\n";
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & audit = *static_cast<Audit *>(user_data);
    const int norm_slot = slot_index(node, "norm");
    if (ask && norm_slot >= 0) {
        ++audit.norm_asked[norm_slot];
        if (audit.norm_asked[norm_slot] == 4) {
            if (node->op != GGML_OP_RMS_NORM || !norm_shape(node)) fail("expected FFN RMS norm callback");
            audit.norm[norm_slot] = node;
        }
        return true;
    }
    if (ask) {
        for (int slot = 0; slot < 3; ++slot) {
            if (audit.norm[slot] && node->op == GGML_OP_MUL && node->src[0] == audit.norm[slot]) {
                if (!norm_shape(node) || !node->src[1] || node->src[1]->type != GGML_TYPE_F32 ||
                    node->src[1]->ne[0] != 2304 || node->src[1]->ne[1] != 1 ||
                    node->src[1]->ne[2] != 1 || node->src[1]->ne[3] != 1)
                    fail("FFN norm-weight multiply contract differs");
                audit.weighted[slot] = node;
                return true;
            }
        }
        const int logits_slot = slot_index(node, "ffn_moe_logits");
        if (logits_slot >= 0) {
            if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1])
                fail("MoE router logits are not MUL_MAT");
            audit.logits[logits_slot] = node;
            return true;
        }
        return false;
    }
    for (int slot = 0; slot < 3; ++slot) {
        if (norm_slot == slot) return true;
        if (node == audit.weighted[slot]) return true;
        if (node == audit.logits[slot]) {
            if (audit.seen[slot]) fail("duplicate MoE router capture");
            emit_visit(audit, slot, node);
            audit.seen[slot] = true;
            return true;
        }
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_router_input_audit MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open router audit output");
    out << "format\tinkling-ffn-router-input-audit-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t11,29,41\n";
    Audit audit;
    audit.out = &out;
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
    params.cb_eval_user_data = &audit;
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
        if (audit.norm_asked[i] != 4 || !audit.norm[i] || !audit.weighted[i] || !audit.logits[i] || !audit.seen[i])
            fail("incomplete router path audit at slot " + std::string(SLOTS[i]));
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("router audit write failed");
    return 0;
}
