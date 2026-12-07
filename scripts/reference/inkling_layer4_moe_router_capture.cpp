/* Capture layer-4 MoE routing before the selected expert matrix operations. */
#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <unordered_set>

struct Capture {
    ggml_tensor * logits = nullptr;
    ggml_tensor * probabilities = nullptr;
    ggml_tensor * selection_scores = nullptr;
    ggml_tensor * experts = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * norm_scaled = nullptr;
    ggml_tensor * router_weight = nullptr;
    size_t requests[6] = {};
    size_t observations[6] = {};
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

static void write_tensor(std::ofstream & out, const char * stage, const ggml_tensor * tensor) {
    if (!tensor) throw std::runtime_error(std::string("missing tensor for ") + stage);
    out << "stage\t" << stage << "\nnode\t" << tensor->name
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3] << '\n';
    if (tensor->type == GGML_TYPE_F32) {
        out << "values_hex\t";
        for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
            if (i) out << ',';
            out << std::hexfloat << ggml_get_f32_1d(tensor, i);
        }
        out << std::defaultfloat << '\n';
    } else if (tensor->type == GGML_TYPE_I32) {
        out << "values_int\t";
        for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
            if (i) out << ',';
            out << ggml_get_i32_1d(tensor, static_cast<int>(i));
        }
        out << '\n';
    } else {
        throw std::runtime_error(std::string("unsupported tensor type for ") + stage);
    }
}

static bool eval_callback(ggml_tensor * node, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    if (ask) {
        if (!capture.norm_scaled && node->op == GGML_OP_MUL && node->src[0] && node->src[1] &&
            std::string(node->src[0]->name) == "norm-4" &&
            depends_on(node->src[1], "blk.4.ffn_norm.weight"))
            capture.norm_scaled = node;
        if (std::string(node->name) == "ffn_moe_logits-4") {
            capture.logits = node;
            capture.router_weight = node->src[0];
        }
        if (std::string(node->name) == "ffn_moe_probs-4") capture.probabilities = node;
        if (std::string(node->name) == "ffn_moe_probs_biased-4") capture.selection_scores = node;
        if (std::string(node->name) == "ffn_moe_topk-4") capture.experts = node;
        if (std::string(node->name) == "ffn_moe_weights-4") capture.weights = node;
        ggml_tensor * updated[] = {capture.logits, capture.probabilities, capture.selection_scores,
                                   capture.experts, capture.weights};
        for (size_t i = 0; i < 5; ++i) if (node == updated[i]) ++capture.requests[i];
        if (node == capture.norm_scaled) ++capture.requests[5];
        return node == updated[0] || node == updated[1] || node == updated[2] ||
               node == updated[3] || node == updated[4] || node == capture.norm_scaled;
    }
    try {
        if (node == capture.logits) {
            ++capture.observations[0];
            if (node->src[1] != capture.norm_scaled)
                throw std::runtime_error("router input is not the captured layer-4 FFN norm output");
            write_tensor(*capture.out, "router_logits", node);
        }
        if (node == capture.norm_scaled) {
            ++capture.observations[5];
            write_tensor(*capture.out, "router_input", node);
        }
        if (node == capture.probabilities) {
            ++capture.observations[1];
            write_tensor(*capture.out, "router_probabilities", node);
        }
        if (node == capture.selection_scores) {
            ++capture.observations[2];
            write_tensor(*capture.out, "router_selection_scores", node);
        }
        if (node == capture.experts) {
            ++capture.observations[3];
            write_tensor(*capture.out, "selected_experts", node);
        }
        if (node == capture.weights) {
            ++capture.observations[4];
            write_tensor(*capture.out, "selected_weights", node);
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
    if (argc != 4) fail("usage: inkling_layer4_moe_router_capture MODEL.gguf OUTPUT.tsv ROUTER_WEIGHT.bin");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer4-moe-router-v1\n"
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
    if (!capture.norm_scaled || !capture.router_weight || !capture.logits || !capture.probabilities ||
        !capture.selection_scores || !capture.experts || !capture.weights)
        fail("layer-4 router logits/probability/top-k/weight graph mapping was not found");
    for (size_t i = 0; i < 6; ++i)
        if (capture.requests[i] == 0 || capture.requests[i] != capture.observations[i])
            fail("layer-4 router callback request/observation counts differ");
    std::ofstream weight_out(argv[3], std::ios::binary | std::ios::trunc);
    if (!weight_out || capture.router_weight->type != GGML_TYPE_F32 ||
        !capture.router_weight->data ||
        !weight_out.write(static_cast<const char *>(capture.router_weight->data),
                          static_cast<std::streamsize>(ggml_nbytes(capture.router_weight))))
        fail("failed exporting active F32 router weight");
    weight_out.close();
    if (!weight_out) fail("failed closing F32 router weight payload");
    out << "router_weight\tblk.4.ffn_gate_inp.weight\n"
        << "router_weight_type\t" << ggml_type_name(capture.router_weight->type)
        << "\nrouter_weight_type_id\t" << capture.router_weight->type
        << "\nrouter_weight_shape\t" << capture.router_weight->ne[0] << ','
        << capture.router_weight->ne[1] << ',' << capture.router_weight->ne[2] << ','
        << capture.router_weight->ne[3]
        << "\nrouter_weight_bytes\t" << ggml_nbytes(capture.router_weight) << '\n'
        << "router_input_node\t" << capture.norm_scaled->name << '\n'
        << "router_logits_node\t" << capture.logits->name << '\n'
        << "selection_scores_stage\t"
        << (capture.selection_scores ? "router_selection_scores" : "router_probabilities") << '\n'
        << "expert_count\t" << capture.logits->ne[0]
        << "\ntoken_count\t" << capture.logits->ne[1]
        << "\nselected_expert_count\t" << capture.experts->ne[0] << '\n';
    for (size_t i = 0; i < 6; ++i)
        out << "callback_" << i << "_requests\t" << capture.requests[i]
            << "\ncallback_" << i << "_observations\t" << capture.observations[i] << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing MoE router capture");
    return 0;
}
