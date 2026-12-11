/* Capture the model-backed merged expert gate/up and SITU activation chain. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

static const char * SLOTS[3] = {"11", "29", "41"};
struct Capture {
    ggml_tensor * gate_up[3] = {};
    ggml_tensor * gate[3] = {};
    ggml_tensor * up[3] = {};
    ggml_tensor * situ[3] = {};
    ggml_tensor * down[3] = {};
    bool seen[3] = {};
    std::vector<float> gate_up_values[3];
    std::vector<float> gate_values[3];
    std::vector<float> up_values[3];
    std::vector<float> situ_values[3];
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node, const char * prefix) {
    if (!node || node->name[0] == '\0') return -1;
    for (int i = 0; i < 3; ++i)
        if (std::string(node->name) == std::string(prefix) + "-" + SLOTS[i]) return i;
    return -1;
}

static bool graph_depends_on_impl(const ggml_tensor * node, const ggml_tensor * target,
                                  std::unordered_set<const ggml_tensor *> & seen) {
    if (node == target) return true;
    if (!node || !seen.insert(node).second) return false;
    for (const auto * source : node->src)
        if (graph_depends_on_impl(source, target, seen)) return true;
    return false;
}

static bool graph_depends_on(const ggml_tensor * node, const ggml_tensor * target) {
    std::unordered_set<const ggml_tensor *> seen;
    return graph_depends_on_impl(node, target, seen);
}

static std::vector<float> values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data)
        fail("SITU capture tensor is not materialized F32");
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
        result[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return result;
}

static void emit(std::ofstream & out, const char * role, const ggml_tensor * tensor,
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

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const int gate_up_slot = slot_index(node, "ffn_moe_gate_up");
    const int gate_slot = slot_index(node, "ffn_moe_gate");
    const int up_slot = slot_index(node, "ffn_moe_up");
    const int situ_slot = slot_index(node, "ffn_moe_situ");
    const int down_slot = slot_index(node, "ffn_moe_down");
    if (ask) {
        if (gate_up_slot >= 0) {
            if (node->op != GGML_OP_MUL_MAT_ID || node->type != GGML_TYPE_F32 ||
                node->ne[0] != 2304 || node->ne[1] != 8 || node->ne[2] != 8)
                fail("merged gate/up projection contract differs");
            capture.gate_up[gate_up_slot] = node;
            return true;
        }
        if (gate_slot >= 0 || up_slot >= 0) {
            const int slot = gate_slot >= 0 ? gate_slot : up_slot;
            if (node->op != GGML_OP_VIEW || node->type != GGML_TYPE_F32 ||
                node->ne[0] != 1152 || node->ne[1] != 8 || node->ne[2] != 8 ||
                !capture.gate_up[slot] || !graph_depends_on(node, capture.gate_up[slot]))
                fail("gate/up split view contract or merged-projection ancestry differs");
            if (gate_slot >= 0) capture.gate[slot] = node;
            else capture.up[slot] = node;
            return true;
        }
        if (situ_slot >= 0) {
            if (node->op != GGML_OP_MUL || node->type != GGML_TYPE_F32 ||
                node->ne[0] != 1152 || node->ne[1] != 8 || node->ne[2] != 8 ||
                !capture.gate[situ_slot] || !capture.up[situ_slot] ||
                !graph_depends_on(node, capture.gate[situ_slot]) || !graph_depends_on(node, capture.up[situ_slot]))
                fail("SITU output contract or gate/up ancestry differs");
            capture.situ[situ_slot] = node;
            return true;
        }
        if (down_slot >= 0) {
            if (node->op != GGML_OP_MUL_MAT_ID || node->type != GGML_TYPE_F32 ||
                node->ne[0] != 2304 || node->ne[1] != 8 || node->ne[2] != 8 ||
                !capture.situ[down_slot] || !graph_depends_on(node, capture.situ[down_slot]))
                fail("down projection contract or SITU ancestry differs");
            capture.down[down_slot] = node;
            return true;
        }
        return false;
    }
    if (down_slot >= 0 && node == capture.down[down_slot]) {
        if (capture.seen[down_slot]) fail("duplicate SITU chain capture");
        *capture.out << "visit\t" << SLOTS[down_slot] << '\n';
        emit(*capture.out, "merged_gate_up", capture.gate_up[down_slot], capture.gate_up_values[down_slot]);
        emit(*capture.out, "gate_view", capture.gate[down_slot], capture.gate_values[down_slot]);
        emit(*capture.out, "up_view", capture.up[down_slot], capture.up_values[down_slot]);
        emit(*capture.out, "situ_output", capture.situ[down_slot], capture.situ_values[down_slot]);
        emit(*capture.out, "down_projection", node, values(node));
        *capture.out << "visit_end\n";
        capture.seen[down_slot] = true;
        return true;
    }
    if (gate_up_slot >= 0 && node == capture.gate_up[gate_up_slot]) {
        capture.gate_up_values[gate_up_slot] = values(node);
        return true;
    }
    if (gate_slot >= 0 && node == capture.gate[gate_slot]) {
        capture.gate_values[gate_slot] = values(node);
        return true;
    }
    if (up_slot >= 0 && node == capture.up[up_slot]) {
        capture.up_values[up_slot] = values(node);
        return true;
    }
    if (situ_slot >= 0 && node == capture.situ[situ_slot]) {
        capture.situ_values[situ_slot] = values(node);
        return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_situ_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open SITU capture output");
    out << "format\tinkling-ffn-situ-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t11,29,41\n"
        << "embedding_width\t2304\nexpert_ffn_width\t1152\ntop_k\t8\n"
        << "situ_beta\t4.0\nsitu_linear_beta\t25.0\n";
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
        if (!capture.gate_up[i] || !capture.gate[i] || !capture.up[i] || !capture.situ[i] ||
            !capture.down[i] || !capture.seen[i]) {
            std::cerr << "capture flags slot " << SLOTS[i] << ": gate_up=" << (capture.gate_up[i] != nullptr)
                      << " gate=" << (capture.gate[i] != nullptr) << " up=" << (capture.up[i] != nullptr)
                      << " situ=" << (capture.situ[i] != nullptr) << " down=" << (capture.down[i] != nullptr)
                      << " evaluated=" << capture.seen[i] << '\n';
            fail("SITU capture incomplete at state slot " + std::string(SLOTS[i]));
        }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("SITU capture write failed");
    return 0;
}
