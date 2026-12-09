/* Capture the layer-3 residual mixer boundary on the pinned CPU path. */
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

struct Capture {
    ggml_tensor * scores = nullptr;
    ggml_tensor * probabilities = nullptr;
    ggml_tensor * mixed = nullptr;
    ggml_tensor * reshaped = nullptr;
    ggml_tensor * norm = nullptr;
    ggml_tensor * norm_weight = nullptr;
    ggml_tensor * norm_scaled = nullptr;
    std::vector<ggml_tensor *> state_norms;
    ggml_tensor * ffn_input = nullptr;
    size_t score_requests = 0;
    size_t probability_requests = 0;
    size_t mix_requests = 0;
    size_t reshape_requests = 0;
    size_t norm_requests = 0;
    size_t norm_scaled_requests = 0;
    size_t score_observations = 0;
    size_t probability_observations = 0;
    size_t mix_observations = 0;
    size_t reshape_observations = 0;
    size_t norm_observations = 0;
    size_t norm_scaled_observations = 0;
    size_t state_norm_requests = 0;
    size_t state_norm_observations = 0;
    std::ofstream * out = nullptr;
};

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

static void write_tensor(std::ofstream & out, const char * stage, const ggml_tensor * tensor) {
    if (!tensor || (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 &&
                    tensor->type != GGML_TYPE_BF16))
        throw std::runtime_error(std::string("unsupported tensor type for ") + stage);
    out << "stage\t" << stage << "\nnode\t" << tensor->name
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        if (i) out << ',';
        float value;
        if (tensor->type == GGML_TYPE_F32) value = ggml_get_f32_1d(tensor, i);
        else if (tensor->type == GGML_TYPE_F16)
            value = ggml_fp16_to_fp32(static_cast<const ggml_fp16_t *>(tensor->data)[i]);
        else value = ggml_bf16_to_fp32(static_cast<const ggml_bf16_t *>(tensor->data)[i]);
        out << std::hexfloat << value;
    }
    out << std::defaultfloat << '\n';
}

static bool eval_callback(ggml_tensor * node, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    if (ask) {
        if (!capture.ffn_input && std::string(node->name) == "ffn_inp-3")
            capture.ffn_input = node;
        if (node->op == GGML_OP_RMS_NORM && node->ne[0] == 2304 && node->ne[2] == 8 &&
            node->src[0] &&
            (std::string(node->src[0]->name) == "node_12 (reshaped)" ||
             std::string(node->src[0]->name) == "ffn_inp-3 (reshaped)") &&
            std::find(capture.state_norms.begin(), capture.state_norms.end(), node) == capture.state_norms.end())
            capture.state_norms.push_back(node);
        if (!capture.scores && node->op == GGML_OP_MUL_MAT &&
            depends_on(node->src[1], "blk.3.ffn_res_query.weight") &&
            depends_on(node->src[0], "ffn_inp-3")) {
            capture.scores = node;
        }
        if (capture.scores && !capture.probabilities && node->op == GGML_OP_SOFT_MAX &&
            node->src[0] == capture.scores) capture.probabilities = node;
        if (capture.probabilities && !capture.mixed && node->op == GGML_OP_MUL_MAT &&
            node->src[0] == capture.probabilities &&
            node->src[1] && node->src[1]->op == GGML_OP_CONT &&
            depends_on(node->src[1], "ffn_inp-3")) capture.mixed = node;
        if (capture.mixed && !capture.reshaped && node->op == GGML_OP_RESHAPE &&
            depends_on(node, capture.mixed)) capture.reshaped = node;
        if (capture.reshaped && !capture.norm && node->op == GGML_OP_RMS_NORM &&
            depends_on(node, capture.reshaped))
            capture.norm = node;
        if (capture.norm && !capture.norm_scaled && node->op == GGML_OP_MUL &&
            ((node->src[0] == capture.norm && depends_on(node->src[1], "blk.3.ffn_norm.weight")) ||
             (node->src[1] == capture.norm && depends_on(node->src[0], "blk.3.ffn_norm.weight")))) {
            capture.norm_scaled = node;
            capture.norm_weight = node->src[0] == capture.norm ? node->src[1] : node->src[0];
        }
        if (node == capture.scores) ++capture.score_requests;
        if (node == capture.probabilities) ++capture.probability_requests;
        if (node == capture.mixed) ++capture.mix_requests;
        if (node == capture.reshaped) ++capture.reshape_requests;
        if (node == capture.norm) ++capture.norm_requests;
        if (node == capture.norm_scaled) ++capture.norm_scaled_requests;
        const bool is_state_norm = std::find(capture.state_norms.begin(), capture.state_norms.end(), node) !=
                                   capture.state_norms.end();
        if (is_state_norm) ++capture.state_norm_requests;
        return is_state_norm || node == capture.ffn_input || node == capture.scores ||
               node == capture.probabilities || node == capture.mixed || node == capture.reshaped ||
               node == capture.norm || node == capture.norm_scaled;
    }
    try {
        if (node == capture.ffn_input) write_tensor(*capture.out, "ffn_input", node);
        for (size_t i = 0; i < capture.state_norms.size(); ++i) {
            if (node == capture.state_norms[i]) {
                ++capture.state_norm_observations;
                const std::string raw_name = "mix_state_raw_" + std::to_string(i);
                write_tensor(*capture.out, raw_name.c_str(), node->src[0]);
            }
        }
        if (node == capture.scores) ++capture.score_observations;
        if (node == capture.probabilities) ++capture.probability_observations;
        if (node == capture.mixed) ++capture.mix_observations;
        if (node == capture.reshaped) ++capture.reshape_observations;
        if (node == capture.norm) ++capture.norm_observations;
        if (node == capture.norm_scaled) ++capture.norm_scaled_observations;
        if (node == capture.scores) {
            write_tensor(*capture.out, "mix_scores", node);
            write_tensor(*capture.out, "mix_states", node->src[0]);
            write_tensor(*capture.out, "mix_queries", node->src[1]);
        }
        if (node == capture.probabilities)
            write_tensor(*capture.out, "mix_probabilities", node);
        if (node == capture.mixed) write_tensor(*capture.out, "mix_output", node);
        if (node == capture.reshaped) write_tensor(*capture.out, "mix_reshaped", node);
        if (node == capture.norm) {
            write_tensor(*capture.out, "ffn_norm_input", node->src[0]);
            write_tensor(*capture.out, "ffn_norm_output", node);
        }
        if (node == capture.norm_scaled) {
            write_tensor(*capture.out, "ffn_norm_weight", capture.norm_weight);
            write_tensor(*capture.out, "ffn_norm_scaled_output", node);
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
    if (argc != 3) fail("usage: inkling_layer3_ffn_mix_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer3-ffn-mix-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nposition_ids\t0,1,2,3,4,5,6,7\nvisit\t0\nslot\t0\n";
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
    if (!capture.ffn_input || !capture.scores ||
        !capture.probabilities || !capture.mixed || !capture.reshaped || !capture.norm ||
        !capture.norm_weight || !capture.norm_scaled ||
        capture.state_norms.size() != 2 ||
        capture.score_requests == 0 || capture.score_requests != capture.score_observations ||
        capture.probability_requests == 0 ||
        capture.probability_requests != capture.probability_observations ||
        capture.mix_requests == 0 || capture.mix_requests != capture.mix_observations ||
        capture.reshape_requests == 0 || capture.reshape_requests != capture.reshape_observations ||
        capture.norm_requests == 0 || capture.norm_requests != capture.norm_observations ||
        capture.norm_scaled_requests == 0 ||
        capture.norm_scaled_requests != capture.norm_scaled_observations ||
        capture.state_norm_requests != 2 || capture.state_norm_observations != 2)
        fail("layer-3 FFN mixer, reshape or normalization graph mapping was not found");
    out << "query_weight\tblk.3.ffn_res_query.weight\n"
        << "norm_weight\tblk.3.ffn_norm.weight\n"
        << "mix_state_prior_source_node\t" << capture.state_norms[0]->src[0]->name
        << "\nmix_state_current_source_node\t" << capture.state_norms[1]->src[0]->name << '\n'
        << "scores_node\t" << capture.scores->name << "\nmix_node\t" << capture.mixed->name
        << "\nprobabilities_node\t" << capture.probabilities->name
        << "\nreshape_node\t" << capture.reshaped->name << "\nnorm_node\t" << capture.norm->name
        << "\nscore_callback_requests\t" << capture.score_requests
        << "\nscore_callback_observations\t" << capture.score_observations
        << "\nprobability_callback_requests\t" << capture.probability_requests
        << "\nprobability_callback_observations\t" << capture.probability_observations
        << "\nmix_callback_requests\t" << capture.mix_requests
        << "\nmix_callback_observations\t" << capture.mix_observations
        << "\nreshape_callback_requests\t" << capture.reshape_requests
        << "\nreshape_callback_observations\t" << capture.reshape_observations
        << "\nnorm_callback_requests\t" << capture.norm_requests
        << "\nnorm_callback_observations\t" << capture.norm_observations
        << "\nnorm_scaled_callback_requests\t" << capture.norm_scaled_requests
        << "\nnorm_scaled_callback_observations\t" << capture.norm_scaled_observations
        << "\nstate_norm_callback_requests\t" << capture.state_norm_requests
        << "\nstate_norm_callback_observations\t" << capture.state_norm_observations
        << "\nnorm_scaled_node\t" << capture.norm_scaled->name << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing FFN mix capture");
    return 0;
}
