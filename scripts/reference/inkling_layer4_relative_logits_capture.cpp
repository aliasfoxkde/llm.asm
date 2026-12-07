/* Capture layer-4 Q/R transforms and relative-logit construction on CPU. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

struct Capture {
    ggml_tensor * q_projection = nullptr;
    ggml_tensor * r_projection = nullptr;
    ggml_tensor * q_output = nullptr;
    ggml_tensor * r_output = nullptr;
    ggml_tensor * table = nullptr;
    ggml_tensor * sink_projection = nullptr;
    ggml_tensor * table_sink = nullptr;
    ggml_tensor * q_clip_weight = nullptr;
    ggml_tensor * r_clip_weight = nullptr;
    ggml_tensor * q_l2_norm = nullptr;
    ggml_tensor * r_l2_norm = nullptr;
    ggml_tensor * relative_bias_weight = nullptr;
    std::ofstream * out = nullptr;
};

static std::string name(const ggml_tensor * tensor) {
    return tensor ? tensor->name : "";
}

static bool depends_on(const ggml_tensor * node, const char * tensor_name,
                       std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return false;
    if (name(node) == tensor_name) return true;
    for (int index = 0; index < GGML_MAX_SRC; ++index) {
        if (depends_on(node->src[index], tensor_name, seen)) return true;
    }
    return false;
}

static bool depends_on(const ggml_tensor * node, const char * tensor_name) {
    std::unordered_set<const ggml_tensor *> seen;
    return depends_on(node, tensor_name, seen);
}

static ggml_tensor * find_named(ggml_tensor * node, const char * target,
                                std::unordered_set<ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (name(node) == target) return node;
    for (int index = 0; index < GGML_MAX_SRC; ++index) {
        if (auto * found = find_named(node->src[index], target, seen)) return found;
    }
    return nullptr;
}

static ggml_tensor * find_op(ggml_tensor * node, ggml_op op,
                             std::unordered_set<ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (node->op == op) return node;
    for (int index = 0; index < GGML_MAX_SRC; ++index) {
        if (auto * found = find_op(node->src[index], op, seen)) return found;
    }
    return nullptr;
}

static void write_tensor(std::ofstream & out, const char * stage,
                         const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32)
        throw std::runtime_error(std::string("expected F32 tensor for ") + stage);
    out << "stage\t" << stage << "\nnode\t" << tensor->name
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (int64_t index = 0; index < ggml_nelements(tensor); ++index) {
        if (index) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(tensor, index);
    }
    out << std::defaultfloat << '\n';
}

static float parameter(const ggml_tensor * tensor) {
    float value = 0.0f;
    std::memcpy(&value, tensor->op_params, sizeof(value));
    return value;
}

static bool eval_callback(ggml_tensor * node, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    if (ask) {
        if (node->op == GGML_OP_MUL_MAT) {
            if (name(node->src[0]) == "blk.4.attn_q.weight") capture.q_projection = node;
            if (name(node->src[0]) == "blk.4.attn_rel.weight") capture.r_projection = node;
            if (name(node->src[0]) == "blk.4.attn_sink_proj.weight")
                capture.sink_projection = node;
            if (node->src[0] && node->src[0]->op == GGML_OP_PAD &&
                depends_on(node->src[0], "blk.4.attn_rel_bias.weight") &&
                depends_on(node->src[1], "blk.4.attn_rel.weight")) capture.table = node;
        }
        if (std::string(node->name) == "Qcur-4" &&
            node->op == GGML_OP_SCALE && node->src[0] &&
            node->src[0]->op == GGML_OP_L2_NORM &&
            depends_on(node, "blk.4.attn_q.weight") &&
            depends_on(node, "blk.4.attn_q_clip.weight")) {
            capture.q_output = node;
            std::unordered_set<ggml_tensor *> seen;
            capture.q_clip_weight = find_named(node, "blk.4.attn_q_clip.weight", seen);
            seen.clear();
            capture.q_l2_norm = find_op(node, GGML_OP_L2_NORM, seen);
        }
        if (std::string(node->name) == "Rcur-4" &&
            node->op == GGML_OP_SCALE && node->src[0] &&
            node->src[0]->op == GGML_OP_L2_NORM &&
            depends_on(node, "blk.4.attn_rel.weight") &&
            depends_on(node, "blk.4.attn_rel_clip.weight")) {
            capture.r_output = node;
            std::unordered_set<ggml_tensor *> seen;
            capture.r_clip_weight = find_named(node, "blk.4.attn_rel_clip.weight", seen);
            seen.clear();
            capture.r_l2_norm = find_op(node, GGML_OP_L2_NORM, seen);
        }
        if (capture.table && !capture.table_sink && node->op == GGML_OP_SUB &&
            node->src[0] == capture.table && node->src[1] &&
            depends_on(node->src[1], "blk.4.attn_sink_proj.weight"))
            capture.table_sink = node;
        return node == capture.q_projection || node == capture.r_projection ||
               node == capture.q_output || node == capture.r_output ||
               node == capture.table || node == capture.sink_projection ||
               node == capture.table_sink;
    }

    try {
        if (node == capture.q_projection) {
            write_tensor(*capture.out, "layer4_q_projection_input", node->src[1]);
            write_tensor(*capture.out, "layer4_q_projection_output", node);
        }
        if (node == capture.q_output) {
            write_tensor(*capture.out, "layer4_q_clip_weight", capture.q_clip_weight);
            write_tensor(*capture.out, "layer4_qcur", node);
        }
        if (node == capture.r_projection) {
            write_tensor(*capture.out, "layer4_r_projection_input", node->src[1]);
            write_tensor(*capture.out, "layer4_r_projection_output", node);
        }
        if (node == capture.r_output) {
            write_tensor(*capture.out, "layer4_r_clip_weight", capture.r_clip_weight);
            write_tensor(*capture.out, "layer4_rcur", node);
        }
        if (node == capture.table) {
            std::unordered_set<ggml_tensor *> seen;
            capture.relative_bias_weight = find_named(
                node->src[0], "blk.4.attn_rel_bias.weight", seen);
            write_tensor(*capture.out, "layer4_relative_bias_weight",
                         capture.relative_bias_weight);
            write_tensor(*capture.out, "layer4_relative_table", node);
        }
        if (node == capture.sink_projection) {
            write_tensor(*capture.out, "layer4_sink_projection_input", node->src[1]);
            write_tensor(*capture.out, "layer4_sink_projection_output", node);
        }
        if (node == capture.table_sink)
            write_tensor(*capture.out, "layer4_table_minus_sink", node);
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
    if (argc != 4)
        fail("usage: inkling_layer4_relative_logits_capture MODEL.gguf OUTPUT.tsv WEIGHT_DIR");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer4-relative-logits-v1\n"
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
    const int32_t count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens,
                                          32, true, false);
    if (count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t index = 0; index < count; ++index) {
        const int32_t batch_index = llama_batch_ext_add_token(batch, 0, tokens[index]);
        const llama_pos position = index;
        if (batch_index < 0 || !llama_batch_ext_set_pos(batch, batch_index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
        fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.q_projection || !capture.q_output || !capture.r_projection ||
        !capture.r_output || !capture.q_l2_norm || !capture.r_l2_norm ||
        !capture.q_clip_weight || !capture.r_clip_weight || !capture.table ||
        !capture.relative_bias_weight || !capture.sink_projection ||
        !capture.table_sink)
        fail("layer-4 Q/R or relative-logit graph mapping was not found");
    if (!capture.q_projection->src[1] || !capture.r_projection->src[1] ||
        capture.q_projection->src[1] != capture.r_projection->src[1] ||
        capture.q_projection->src[1] != capture.sink_projection->src[1])
        fail("layer-4 Q/R/sink projections do not share the normalized SWA input");
    const ggml_tensor * weights[] = {
        capture.q_projection->src[0], capture.r_projection->src[0],
        capture.sink_projection->src[0], capture.relative_bias_weight,
    };
    const char * weight_keys[] = {"q", "r", "sink", "relative_bias"};
    for (size_t index = 0; index < 4; ++index) {
        const auto * weight = weights[index];
        if (!weight || !weight->data) fail("layer-4 relative-logit weight is unloaded");
        out << weight_keys[index] << "_weight_type_id\t" << weight->type
            << "\n" << weight_keys[index] << "_weight_type\t"
            << ggml_type_name(weight->type) << "\n" << weight_keys[index]
            << "_weight_shape\t" << weight->ne[0] << ',' << weight->ne[1]
            << ',' << weight->ne[2] << ',' << weight->ne[3] << "\n"
            << weight_keys[index] << "_weight_bytes\t" << ggml_nbytes(weight)
            << '\n';
    }
    std::filesystem::create_directories(argv[3]);
    for (size_t index = 1; index <= 2; ++index) {
        const std::string payload_path = std::string(argv[3]) + "/" +
                                         weight_keys[index] + ".bin";
        std::ofstream payload(payload_path, std::ios::binary | std::ios::trunc);
        if (!payload) fail("cannot open BF16 projection payload output");
        payload.write(static_cast<const char *>(weights[index]->data),
                      static_cast<std::streamsize>(ggml_nbytes(weights[index])));
        if (!payload) fail("failed writing BF16 projection payload");
        out << weight_keys[index] << "_weight_payload_file\t"
            << weight_keys[index] << ".bin\n";
    }
    out << "q_weight_name\t" << capture.q_projection->src[0]->name
        << "\nr_weight_name\t" << capture.r_projection->src[0]->name
        << "\nsink_weight_name\t" << capture.sink_projection->src[0]->name
        << "\nq_clip_weight_name\t" << capture.q_clip_weight->name
        << "\nr_clip_weight_name\t" << capture.r_clip_weight->name
        << "\nrelative_bias_weight_name\t" << capture.relative_bias_weight->name
        << "\nprojection_inputs_shared\ttrue"
        << "\nq_clip_op\t" << ggml_op_name(capture.q_output->op)
        << "\nr_clip_op\t" << ggml_op_name(capture.r_output->op)
        << "\nq_l2_norm_epsilon_hex\t" << std::hexfloat
        << parameter(capture.q_l2_norm)
        << "\nq_clip_scale_hex\t" << parameter(capture.q_output)
        << "\nr_l2_norm_epsilon_hex\t" << parameter(capture.r_l2_norm)
        << "\nr_clip_scale_hex\t" << parameter(capture.r_output)
        << std::defaultfloat << "\ntable_op\t" << ggml_op_name(capture.table->op)
        << "\ntable_sink_op\t" << ggml_op_name(capture.table_sink->op) << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing layer-4 relative-logit capture");
    return 0;
}
