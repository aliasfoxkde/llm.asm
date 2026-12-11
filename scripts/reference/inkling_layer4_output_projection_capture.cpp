/* Capture layer-4 attention output projection from one positioned CPU decode. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

struct Capture {
    ggml_tensor * table = nullptr;
    ggml_tensor * sub = nullptr;
    ggml_tensor * flash = nullptr;
    ggml_tensor * gate_projection = nullptr;
    ggml_tensor * sigmoid = nullptr;
    ggml_tensor * gated = nullptr;
    ggml_tensor * output_projection = nullptr;
    size_t flash_requests = 0;
    size_t flash_observations = 0;
    bool saw_flash = false;
    bool saw_gate_input = false;
    bool saw_gate_projection = false;
    bool saw_sigmoid = false;
    bool saw_gated = false;
    bool saw_output_projection = false;
    std::ofstream * out = nullptr;
};

static bool shape(const ggml_tensor * tensor, int64_t a, int64_t b, int64_t c) {
    return tensor && tensor->ne[0] == a && tensor->ne[1] == b &&
           tensor->ne[2] == c && tensor->ne[3] == 1;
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

static bool eval_callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    if (ask) {
        if (!capture.table && node->op == GGML_OP_MUL_MAT && shape(node, 1025, 24, 8) &&
            depends_on(node->src[0], "blk.4.attn_rel_bias.weight"))
            capture.table = node;
        if (capture.table && !capture.sub && node->op == GGML_OP_SUB && node->src[0] == capture.table)
            capture.sub = node;
        if (capture.sub && !capture.flash && node->op == GGML_OP_FLASH_ATTN_EXT && node->src[6] == capture.sub)
            capture.flash = node;
        if (node->op == GGML_OP_FLASH_ATTN_EXT) ++capture.flash_requests;
        if (!capture.gate_projection && node->op == GGML_OP_MUL_MAT && node->src[0] &&
            std::string(node->src[0]->name) == "blk.4.attn_gate.weight")
            capture.gate_projection = node;
        if (capture.gate_projection && !capture.sigmoid && node->op == GGML_OP_UNARY &&
            node->src[0] == capture.gate_projection) {
            int32_t unary = -1;
            std::memcpy(&unary, node->op_params, sizeof(unary));
            if (unary == GGML_UNARY_OP_SIGMOID) capture.sigmoid = node;
        }
        if (capture.flash && capture.sigmoid && !capture.gated && node->op == GGML_OP_MUL &&
            ((depends_on(node->src[0], capture.flash) && depends_on(node->src[1], capture.sigmoid)) ||
             (depends_on(node->src[1], capture.flash) && depends_on(node->src[0], capture.sigmoid))))
            capture.gated = node;
        if (!capture.output_projection && node->op == GGML_OP_MUL_MAT && node->src[0] &&
            std::string(node->src[0]->name) == "blk.4.attn_output.weight")
            capture.output_projection = node;
        return node->op == GGML_OP_FLASH_ATTN_EXT || node == capture.gate_projection ||
               node == capture.sigmoid || node == capture.gated || node == capture.output_projection;
    }
    if (node->op == GGML_OP_FLASH_ATTN_EXT) ++capture.flash_observations;
    try {
        if (node == capture.flash) {
            write_tensor(*capture.out, "flash", node);
            capture.saw_flash = true;
        }
        if (node == capture.gate_projection) {
            write_tensor(*capture.out, "gate_input", node->src[1]);
            capture.saw_gate_input = true;
            write_tensor(*capture.out, "gate_preact", node);
            capture.saw_gate_projection = true;
        }
        if (node == capture.sigmoid) {
            write_tensor(*capture.out, "gate_sigmoid", node);
            capture.saw_sigmoid = true;
        }
        if (node == capture.gated) {
            write_tensor(*capture.out, "gated_attention", node);
            capture.saw_gated = true;
        }
        if (node == capture.output_projection) {
            write_tensor(*capture.out, "projection_input", node->src[1]);
            write_tensor(*capture.out, "projection_output", node);
            capture.saw_output_projection = true;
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
    if (argc != 4) fail("usage: inkling_layer4_output_projection_capture MODEL.gguf OUTPUT.tsv WEIGHT.bin");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer4-output-projection-v1\n"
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
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (token_count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t i = 0; i < token_count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.table || !capture.sub || !capture.flash || !capture.gate_projection ||
        !capture.sigmoid || !capture.gated || !capture.output_projection || capture.flash_requests != 48 ||
        capture.flash_observations != capture.flash_requests || !capture.saw_flash ||
        !capture.saw_gate_input || !capture.saw_gate_projection || !capture.saw_sigmoid ||
        !capture.saw_gated || !capture.saw_output_projection)
        fail("layer-4 flash/gate/projection graph mapping or callback coverage differs");
    {
        std::ofstream weight(argv[3], std::ios::binary | std::ios::trunc);
        const auto * tensor = capture.output_projection->src[0];
        if (!weight || (tensor->type != GGML_TYPE_Q4_K && tensor->type != GGML_TYPE_Q5_K && tensor->type != GGML_TYPE_Q6_K) || !tensor->data)
            fail("cannot extract active quantized output weight");
        weight.write(static_cast<const char *>(tensor->data), static_cast<std::streamsize>(ggml_nbytes(tensor)));
        if (!weight) fail("failed writing active quantized output weight");
    }
    out << "flash_callback_requests\t" << capture.flash_requests
        << "\nflash_callback_observations\t" << capture.flash_observations
        << "\ngate_weight_name\t" << capture.gate_projection->src[0]->name
        << "\nflash_node\t" << capture.flash->name
        << "\nflash_bias_source\t" << capture.flash->src[6]->name
        << "\ngate_projection_node\t" << capture.gate_projection->name
        << "\nsigmoid_node\t" << capture.sigmoid->name
        << "\ngated_node\t" << capture.gated->name << '\n';
    out << "output_weight_name\t" << capture.output_projection->src[0]->name
        << "\noutput_weight_type_id\t" << capture.output_projection->src[0]->type
        << "\noutput_weight_type\t" << ggml_type_name(capture.output_projection->src[0]->type)
        << "\noutput_weight_bytes\t" << ggml_nbytes(capture.output_projection->src[0])
        << "\noutput_weight_shape\t" << capture.output_projection->src[0]->ne[0] << ','
        << capture.output_projection->src[0]->ne[1] << ',' << capture.output_projection->src[0]->ne[2]
        << ',' << capture.output_projection->src[0]->ne[3]
        << "\noutput_projection_node\t" << capture.output_projection->name << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing gate capture");
    return 0;
}
