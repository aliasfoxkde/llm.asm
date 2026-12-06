/* Capture expert weighting, ordered aggregation and the FFN convolution consumer. */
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
    ggml_tensor * normalized_weights[3] = {};
    ggml_tensor * expert_outputs[3] = {};
    ggml_tensor * weighted[3] = {};
    ggml_tensor * ffn_out[3] = {};
    ggml_tensor * moe_out[3] = {};
    std::vector<float> normalized_values[3];
    std::vector<float> expert_values[3];
    std::vector<float> weighted_values[3];
    std::vector<float> moe_out_values[3];
    std::vector<float> applied_values[3];
    bool normalized_seen[3] = {};
    bool expert_seen[3] = {};
    bool weighted_seen[3] = {};
    bool ffn_out_seen[3] = {};
    bool moe_out_seen[3] = {};
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node, const char * prefix) {
    if (!node->name) return -1;
    for (int i = 0; i < 3; ++i)
        if (std::string(node->name) == std::string(prefix) + "-" + SLOTS[i]) return i;
    return -1;
}

static std::vector<float> values(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data) fail("MoE weighting tensor is not materialized F32");
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) result[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return result;
}

static ggml_tensor * find_base(ggml_tensor * tensor) {
    for (int depth = 0; tensor && depth < 6; ++depth) {
        if (tensor->op != GGML_OP_RESHAPE && tensor->op != GGML_OP_VIEW && tensor->op != GGML_OP_CONT &&
            tensor->op != GGML_OP_PERMUTE && tensor->op != GGML_OP_SCALE) return tensor;
        tensor = tensor->src[0];
    }
    return nullptr;
}

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target, int depth = 0) {
    if (node == target) return true;
    if (!node || depth >= 12) return false;
    return depends_on(node->src[0], target, depth + 1) || depends_on(node->src[1], target, depth + 1);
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

static void emit(std::ofstream & out, const char * role, const ggml_tensor * tensor, const std::vector<float> & data) {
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
    const int norm_slot = slot_index(node, "ffn_moe_weights_norm");
    const int expert_slot = slot_index(node, "ffn_moe_down");
    int weighted_slot = slot_index(node, "ffn_moe_weighted");
    const int ffn_out_slot = slot_index(node, "ffn_out");
    const int moe_out_slot = slot_index(node, "ffn_moe_out");
    if (ask && weighted_slot < 0 && node->op == GGML_OP_MUL && node->type == GGML_TYPE_F32 &&
        node->ne[0] == 2304 && node->ne[1] == 8 && node->ne[2] == 8) {
        for (int i = 0; i < 3; ++i)
            if (capture.normalized_weights[i] && depends_on(node->src[1], capture.normalized_weights[i])) weighted_slot = i;
    }
    if (ask) {
        if (moe_out_slot >= 0) {
            if (node->type != GGML_TYPE_F32 || node->ne[0] != 2304 || node->ne[1] != 8)
                fail("expert aggregation contract differs");
            capture.moe_out[moe_out_slot] = node;
            return true;
        }
        if (ffn_out_slot >= 0) {
            if (node->op != GGML_OP_SCALE || node->type != GGML_TYPE_F32 ||
                node->ne[0] != 2304 || node->ne[1] != 8)
                fail("FFN post-convolution output contract differs");
            capture.ffn_out[ffn_out_slot] = node;
            return true;
        }
        if (norm_slot >= 0) {
            if (node->op != GGML_OP_DIV || node->type != GGML_TYPE_F32 || node->ne[0] != 8 || node->ne[1] != 8)
                fail("normalized router-weight contract differs");
            capture.normalized_weights[norm_slot] = node;
            return true;
        }
        if (expert_slot >= 0) {
            if (node->type != GGML_TYPE_F32 || node->ne[0] != 2304 || node->ne[1] != 8 || node->ne[2] != 8)
                fail("expert down-projection output contract differs");
            capture.expert_outputs[expert_slot] = node;
            return true;
        }
        if (weighted_slot >= 0) {
            if (node->op != GGML_OP_MUL || node->type != GGML_TYPE_F32 || node->ne[0] != 2304 ||
                node->ne[1] != 8 || node->ne[2] != 8 || !node->src[0] || node->src[0]->ne[0] != 2304 ||
                node->src[0]->ne[1] != 8 || node->src[0]->ne[2] != 8 || !node->src[1] ||
                node->src[1]->ne[0] != 1 || node->src[1]->ne[1] != 8 || node->src[1]->ne[2] != 8 ||
                !depends_on(node->src[1], capture.normalized_weights[weighted_slot]) ||
                !depends_on(node->src[0], capture.expert_outputs[weighted_slot]))
                fail("expert-output weighting MUL shape or normalized-weight ancestry differs");
            capture.weighted[weighted_slot] = node;
            return true;
        }
        return false;
    }
    if (weighted_slot < 0)
        for (int i = 0; i < 3; ++i)
            if (node == capture.weighted[i]) weighted_slot = i;
    if (norm_slot >= 0 && node == capture.normalized_weights[norm_slot]) {
        if (capture.normalized_seen[norm_slot]) fail("duplicate normalized-weight capture");
        capture.normalized_values[norm_slot] = values(node);
        capture.normalized_seen[norm_slot] = true;
        return true;
    }
    if (expert_slot >= 0 && node == capture.expert_outputs[expert_slot]) {
        if (capture.expert_seen[expert_slot]) fail("duplicate expert-output capture");
        capture.expert_values[expert_slot] = values(node);
        capture.expert_seen[expert_slot] = true;
        return true;
    }
    if (weighted_slot >= 0 && node == capture.weighted[weighted_slot]) {
        if (capture.weighted_seen[weighted_slot] || !capture.normalized_seen[weighted_slot] || !capture.expert_seen[weighted_slot])
            fail("expert output or normalized weights missing before weighted output");
        capture.weighted_values[weighted_slot] = values(node);
        capture.applied_values[weighted_slot] = values(node->src[1]);
        capture.weighted_seen[weighted_slot] = true;
        return true;
    }
    if (ffn_out_slot >= 0 && node == capture.ffn_out[ffn_out_slot]) {
        if (capture.ffn_out_seen[ffn_out_slot] || !capture.weighted_seen[ffn_out_slot] ||
            !capture.moe_out_seen[ffn_out_slot])
            fail("weighted MoE output missing before FFN post-convolution result");
        if (!graph_depends_on(node, capture.weighted[ffn_out_slot]))
            fail("FFN post-convolution output does not descend from the matching weighted MoE output");
        *capture.out << "visit\t" << SLOTS[ffn_out_slot] << '\n';
        emit(*capture.out, "expert_outputs", capture.expert_outputs[ffn_out_slot], capture.expert_values[ffn_out_slot]);
        emit(*capture.out, "normalized_weights", capture.normalized_weights[ffn_out_slot], capture.normalized_values[ffn_out_slot]);
        emit(*capture.out, "applied_weights", capture.weighted[ffn_out_slot]->src[1], capture.applied_values[ffn_out_slot]);
        emit(*capture.out, "weighted_expert_outputs", capture.weighted[ffn_out_slot], capture.weighted_values[ffn_out_slot]);
        emit(*capture.out, "ffn_moe_aggregated_output", capture.moe_out[ffn_out_slot], capture.moe_out_values[ffn_out_slot]);
        emit(*capture.out, "ffn_post_conv_output", node, values(node));
        *capture.out << "visit_end\n";
        capture.ffn_out_seen[ffn_out_slot] = true;
        return true;
    }
    if (moe_out_slot >= 0 && node == capture.moe_out[moe_out_slot]) {
        if (capture.moe_out_seen[moe_out_slot]) fail("duplicate aggregate expert output capture");
        if (!capture.weighted[moe_out_slot] || !depends_on(node, capture.weighted[moe_out_slot]))
            fail("expert aggregation does not descend from weighted expert outputs");
        capture.moe_out_values[moe_out_slot] = values(node);
        capture.moe_out_seen[moe_out_slot] = true;
        return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_moe_aggregate_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open expert-weighting capture output");
    out << "format\tinkling-ffn-moe-aggregate-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t11,29,41\n"
        << "embedding_width\t2304\nexpert_count\t128\ntop_k\t8\n";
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
    for (int i = 0; i < 3; ++i)
        if (!capture.normalized_seen[i] || !capture.expert_seen[i] || !capture.weighted[i] ||
            !capture.weighted_seen[i] || !capture.moe_out[i] || !capture.moe_out_seen[i] ||
            !capture.ffn_out[i] || !capture.ffn_out_seen[i])
            fail("post-convolution capture incomplete at state slot " + std::string(SLOTS[i]));
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("expert-weighting capture write failed");
    return 0;
}
