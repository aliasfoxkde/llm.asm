/* Capture the exact activation consumed by the layer-11 expert gate/up MMID. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * projection[3] = {};
    ggml_tensor * activation[3] = {};
    ggml_tensor * ids[3] = {};
    std::vector<float> activation_values[3];
    std::vector<float> projection_values[3];
    std::vector<int32_t> id_values[3];
    bool seen[3] = {};
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node) {
    if (!node || node->name[0] == '\0') return -1;
    for (int i = 0; i < 3; ++i)
        if (std::string(node->name) == std::string("ffn_moe_gate_up-") + SLOTS[i]) return i;
    return -1;
}

static std::vector<float> f32_values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data)
        fail("gate/up activation or projection is not materialized F32");
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
        result[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return result;
}

static std::vector<int32_t> i32_values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_I32 || !tensor->data)
        fail("gate/up expert IDs are not materialized I32");
    std::vector<int32_t> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
        result[static_cast<size_t>(i)] = ggml_get_i32_1d(tensor, i);
    return result;
}

static void emit_f32(std::ofstream & out, const char * role, const ggml_tensor * tensor,
                     const std::vector<float> & data) {
    out << "role\t" << role << "\nnode_name\t" << tensor->name << "\nop\t" << ggml_op_name(tensor->op)
        << "\ntype\t" << ggml_type_name(tensor->type) << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1]
        << ',' << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (size_t i = 0; i < data.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << data[i];
    }
    out << std::defaultfloat << '\n';
}

static void emit_i32(std::ofstream & out, const char * role, const ggml_tensor * tensor,
                     const std::vector<int32_t> & data) {
    out << "role\t" << role << "\nnode_name\t" << tensor->name << "\nop\t" << ggml_op_name(tensor->op)
        << "\ntype\t" << ggml_type_name(tensor->type) << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1]
        << ',' << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_i32\t";
    for (size_t i = 0; i < data.size(); ++i) {
        if (i) out << ',';
        out << data[i];
    }
    out << '\n';
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int slot = slot_index(node);
    if (slot < 0) return false;
    if (ask) {
        if (node->op != GGML_OP_MUL_MAT_ID || node->type != GGML_TYPE_F32 ||
            node->ne[0] != 2304 || node->ne[1] != 8 || node->ne[2] != 8 ||
            !node->src[0] || std::string(node->src[0]->name) != "blk.11.ffn_gate_up_exps.weight" ||
            !node->src[1] || node->src[1]->type != GGML_TYPE_F32 || node->src[1]->ne[0] != 2304 ||
            node->src[1]->ne[1] != 1 || node->src[1]->ne[2] != 8 || node->src[1]->ne[3] != 1 ||
            !node->src[2] || node->src[2]->type != GGML_TYPE_I32 || node->src[2]->ne[0] != 8 ||
            node->src[2]->ne[1] != 8)
            fail("gate/up indexed projection source contract differs");
        capture.projection[slot] = node;
        capture.activation[slot] = node->src[1];
        capture.ids[slot] = node->src[2];
        return true;
    }
    if (node != capture.projection[slot]) return false;
    if (capture.seen[slot]) fail("duplicate gate/up activation capture");
    capture.activation_values[slot] = f32_values(capture.activation[slot]);
    capture.id_values[slot] = i32_values(capture.ids[slot]);
    capture.projection_values[slot] = f32_values(node);
    *capture.out << "visit\t" << SLOTS[slot] << '\n';
    emit_f32(*capture.out, "gate_up_activation_input", capture.activation[slot], capture.activation_values[slot]);
    emit_i32(*capture.out, "selected_experts", capture.ids[slot], capture.id_values[slot]);
    emit_f32(*capture.out, "gate_up_projection", node, capture.projection_values[slot]);
    *capture.out << "visit_end\n";
    capture.seen[slot] = true;
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_gate_up_input_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open gate/up input capture output");
    out << "format\tinkling-ffn-gate-up-input-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t11,29,41\n"
        << "weight_name\tblk.11.ffn_gate_up_exps.weight\nweight_type\tIQ3_XXS\n"
        << "activation_width\t2304\ntop_k\t8\n";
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
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("batch initialization failed");
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (index < 0) fail("prompt token batch insertion failed");
        const llama_pos position = i;
        if (!llama_batch_ext_set_pos(batch, index, &position)) fail("prompt position assignment failed");
    }
    if (!llama_batch_ext_set_output_logits(batch, count - 1, true)) fail("last-token output assignment failed");
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("prompt decode failed");
    llama_batch_ext_free(batch);
    for (int i = 0; i < 3; ++i)
        if (!capture.seen[i]) fail("gate/up input capture incomplete at slot " + std::string(SLOTS[i]));
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("gate/up input capture write failed");
    return 0;
}
