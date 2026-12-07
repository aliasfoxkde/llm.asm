/* Capture the layer-1 output through layer-2 attention Q input on the CPU path. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

struct Capture {
    ggml_tensor * layer1_output = nullptr;
    ggml_tensor * mix_output = nullptr;
    ggml_tensor * mix_states = nullptr;
    ggml_tensor * mix_scores = nullptr;
    ggml_tensor * mix_probabilities = nullptr;
    ggml_tensor * mix_queries = nullptr;
    ggml_tensor * current_state_norm = nullptr;
    ggml_tensor * projections[3] = {};
    ggml_tensor * norms[3] = {};
    std::ofstream * out = nullptr;
};

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target,
                       std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return false;
    if (node == target) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], target, seen)) return true;
    return false;
}

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target) {
    std::unordered_set<const ggml_tensor *> seen;
    return depends_on(node, target, seen);
}

static bool depends_on(const ggml_tensor * node, const char * name,
                       std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return false;
    if (std::string(node->name) == name) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], name, seen)) return true;
    return false;
}

static bool depends_on(const ggml_tensor * node, const char * name) {
    std::unordered_set<const ggml_tensor *> seen;
    return depends_on(node, name, seen);
}

static ggml_tensor * find_rms_norm(ggml_tensor * node,
                                   std::unordered_set<ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (node->op == GGML_OP_RMS_NORM && node->ne[0] == 2304) return node;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (auto * found = find_rms_norm(node->src[i], seen)) return found;
    }
    return nullptr;
}

static ggml_tensor * find_weighted_norm_input(ggml_tensor * node,
                                              ggml_tensor * norm,
                                              std::unordered_set<ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (node->op == GGML_OP_MUL && node->src[0] == norm) return node->src[1];
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (auto * found = find_weighted_norm_input(node->src[i], norm, seen)) return found;
    }
    return nullptr;
}

static void write_tensor(std::ofstream & out, const char * stage, const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32)
        throw std::runtime_error(std::string("expected F32 tensor for ") + stage);
    out << "stage\t" << stage << "\nnode\t" << tensor->name
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        if (i) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(tensor, i);
    }
    out << std::defaultfloat << '\n';
}

static bool eval_callback(ggml_tensor * node, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    if (ask) {
        if (std::string(node->name) == "l_out-1") capture.layer1_output = node;
        if (!capture.mix_states && capture.layer1_output && node->op == GGML_OP_CONCAT &&
            node->ne[0] == 2304 && node->ne[1] >= 2 && node->ne[2] == 8 &&
            depends_on(node, capture.layer1_output)) capture.mix_states = node;
        if (!capture.current_state_norm && node->op == GGML_OP_RMS_NORM && node->ne[0] == 2304 &&
            node->ne[2] == 8 && depends_on(node->src[0], capture.layer1_output))
            capture.current_state_norm = node;
        if (!capture.mix_queries && node->op == GGML_OP_REPEAT && node->ne[0] == 2304 &&
            node->ne[2] == 8 && depends_on(node, "blk.2.attn_res_query.weight"))
            capture.mix_queries = node;
        if (!capture.mix_scores && capture.mix_states && capture.mix_queries &&
            node->op == GGML_OP_MUL_MAT && node->src[0] == capture.mix_states &&
            node->src[1] == capture.mix_queries) capture.mix_scores = node;
        if (!capture.mix_probabilities && capture.mix_scores && node->op == GGML_OP_SOFT_MAX &&
            node->src[0] == capture.mix_scores) capture.mix_probabilities = node;
        std::unordered_set<const ggml_tensor *> query_path;
        if (!capture.mix_output && capture.layer1_output && node->op == GGML_OP_MUL_MAT &&
            node->src[0] && node->src[0]->op == GGML_OP_SOFT_MAX &&
            depends_on(node, "blk.2.attn_res_query.weight", query_path) &&
            depends_on(node, capture.layer1_output) && node->src[0] == capture.mix_probabilities) {
            capture.mix_output = node;
        }
        const char * projection_weights[] = {"blk.2.attn_q.weight", "blk.2.attn_k.weight",
                                             "blk.2.attn_v.weight"};
        for (size_t i = 0; i < 3; ++i) {
            if (capture.mix_output && node->op == GGML_OP_MUL_MAT && node->src[0] &&
                std::string(node->src[0]->name) == projection_weights[i] &&
                depends_on(node->src[1], capture.mix_output)) {
                capture.projections[i] = node;
                std::unordered_set<ggml_tensor *> seen;
                capture.norms[i] = find_rms_norm(node->src[1], seen);
            }
        }
        return node == capture.layer1_output || node == capture.mix_output ||
               node == capture.mix_states || node == capture.mix_scores ||
               node == capture.mix_probabilities || node == capture.mix_queries ||
               node == capture.current_state_norm || node == capture.projections[0] ||
               node == capture.projections[1] || node == capture.projections[2];
    }
    try {
        if (node == capture.layer1_output) write_tensor(*capture.out, "layer1_l_out", node);
        if (node == capture.mix_states) write_tensor(*capture.out, "layer2_mix_states", node);
        if (node == capture.mix_scores) write_tensor(*capture.out, "layer2_mix_scores", node);
        if (node == capture.mix_probabilities) write_tensor(*capture.out, "layer2_mix_probabilities", node);
        if (node == capture.mix_queries) write_tensor(*capture.out, "layer2_mix_queries", node);
        if (node == capture.mix_output) write_tensor(*capture.out, "layer2_mix_output", node);
        if (node == capture.current_state_norm)
            write_tensor(*capture.out, "layer2_current_state_raw", node->src[0]);
        const char * projection_names[] = {"q", "k", "v"};
        for (size_t i = 0; i < 3; ++i) {
            if (node == capture.projections[i]) {
                std::unordered_set<ggml_tensor *> seen;
                auto * weight = find_weighted_norm_input(node->src[1], capture.norms[i], seen);
                if (!weight) throw std::runtime_error("cannot find Q/K/V norm weight tensor");
                const std::string weight_stage = std::string("layer2_") + projection_names[i] + "_norm_weight";
                const std::string input_stage = std::string("layer2_") + projection_names[i] + "_projection_input";
                write_tensor(*capture.out, weight_stage.c_str(), weight);
                write_tensor(*capture.out, input_stage.c_str(), node->src[1]);
            }
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return false;
    }
    return true;
}

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_layer2_attention_bridge_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer2-attention-bridge-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\n"
        << "position_ids\t0,1,2,3,4,5,6,7\nvisit\t0\nslot\t0\n";
    Capture capture;
    capture.out = &out;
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
    context_params.cb_eval_user_data = &capture;
    auto * context = llama_init_from_model(model, context_params);
    if (!context) fail("context creation failed");
    const auto * vocab = llama_model_get_vocab(model);
    const std::string prompt = "What is 1 + 1?";
    llama_token tokens[32];
    const int32_t count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.layer1_output || !capture.mix_output || !capture.mix_states || !capture.mix_scores ||
        !capture.mix_probabilities || !capture.mix_queries || !capture.current_state_norm ||
        !capture.projections[0] || !capture.projections[1] || !capture.projections[2] ||
        !capture.norms[0] || !capture.norms[1] || !capture.norms[2])
        fail("layer-1/layer-2 attention bridge graph mapping was not found");
    float score_scale = 0.0f;
    float score_max_bias = 0.0f;
    ggml_tensor * norm_weights[3];
    for (size_t i = 0; i < 3; ++i) {
        std::unordered_set<ggml_tensor *> seen;
        norm_weights[i] = find_weighted_norm_input(capture.projections[i]->src[1], capture.norms[i], seen);
        if (!norm_weights[i]) fail("Q/K/V norm weight graph mapping was not found");
    }
    std::memcpy(&score_scale, capture.mix_probabilities->op_params, sizeof(score_scale));
    std::memcpy(&score_max_bias, capture.mix_probabilities->op_params + sizeof(score_scale), sizeof(score_max_bias));
    out << "mix_query_count\t" << capture.mix_queries->ne[1]
        << "\nmix_state_count\t" << capture.mix_states->ne[1]
        << "\nmix_score_scale_hex\t" << std::hexfloat << score_scale << std::defaultfloat
        << "\nmix_score_max_bias\t" << score_max_bias
        << "\nlayer2_mix_weight_name\tblk.2.attn_res_query.weight\n";
    const char * projection_names[] = {"q", "k", "v"};
    for (size_t i = 0; i < 3; ++i) {
        float norm_eps = 0.0f;
        std::memcpy(&norm_eps, capture.norms[i]->op_params, sizeof(norm_eps));
        if (capture.norms[i]->op != GGML_OP_RMS_NORM)
            fail("Q/K/V normalization is not RMSNorm");
        out << "layer2_" << projection_names[i] << "_weight_name\t"
            << capture.projections[i]->src[0]->name << "\nlayer2_" << projection_names[i]
            << "_norm_weight_name\t" << norm_weights[i]->name << "\nlayer2_" << projection_names[i]
            << "_norm_op\tRMS_NORM\nlayer2_" << projection_names[i]
            << "_norm_eps_hex\t" << std::hexfloat << norm_eps << std::defaultfloat << '\n';
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing layer-1 attention bridge capture");
    return 0;
}
