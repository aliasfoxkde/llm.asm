/* Capture layer-0 MoE routing before the selected expert matrix operations. */
#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

struct Capture {
    ggml_tensor * logits = nullptr;
    ggml_tensor * probabilities = nullptr;
    ggml_tensor * selection_scores = nullptr;
    ggml_tensor * experts = nullptr;
    ggml_tensor * weights = nullptr;
    std::ofstream * out = nullptr;
};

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
        if (std::string(node->name) == "ffn_moe_logits-0") capture.logits = node;
        if (std::string(node->name) == "ffn_moe_probs-0") capture.probabilities = node;
        if (std::string(node->name) == "ffn_moe_probs_biased-0") capture.selection_scores = node;
        if (std::string(node->name) == "ffn_moe_topk-0") capture.experts = node;
        if (std::string(node->name) == "ffn_moe_weights-0") capture.weights = node;
        return node == capture.logits || node == capture.probabilities || node == capture.selection_scores ||
               node == capture.experts || node == capture.weights;
    }
    try {
        if (node == capture.logits) {
            write_tensor(*capture.out, "router_input", node->src[1]);
            write_tensor(*capture.out, "router_logits", node);
        }
        if (node == capture.probabilities) write_tensor(*capture.out, "router_probabilities", node);
        if (node == capture.selection_scores) write_tensor(*capture.out, "router_selection_scores", node);
        if (node == capture.experts) write_tensor(*capture.out, "selected_experts", node);
        if (node == capture.weights) write_tensor(*capture.out, "selected_weights", node);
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
    if (argc != 3) fail("usage: inkling_layer0_moe_router_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer0-moe-router-v1\n"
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
    if (!capture.logits || !capture.probabilities || !capture.experts || !capture.weights)
        fail("layer-0 router logits/probability/top-k/weight graph mapping was not found");
    out << "router_weight\tblk.0.ffn_gate_inp.weight\n"
        << "selection_scores_stage\t"
        << (capture.selection_scores ? "router_selection_scores" : "router_probabilities") << '\n'
        << "expert_count\t" << capture.logits->ne[0]
        << "\ntoken_count\t" << capture.logits->ne[1]
        << "\nselected_expert_count\t" << capture.experts->ne[0] << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing MoE router capture");
    return 0;
}
