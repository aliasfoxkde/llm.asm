/* Capture raw layer-2 operands and output for the pinned dense attention oracle. */
#include "llama.h"
#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

struct Capture {
    ggml_tensor * table = nullptr;
    ggml_tensor * sub = nullptr;
    ggml_tensor * flash = nullptr;
    size_t requests = 0;
    size_t observations = 0;
    bool captured = false;
    std::ofstream * out = nullptr;
    std::vector<float> table_values;
    std::vector<float> learned_sink_values;
    std::vector<float> relative_bias_values;
    std::vector<float> query_values;
    std::vector<float> key_values;
    std::vector<float> value_values;
    std::vector<float> mask_values;
    std::vector<float> sink_values;
    std::vector<int32_t> index_values;
    std::vector<float> output_values;
    float scale = 0.0f;
    float max_bias = 0.0f;
    float softcap = 0.0f;
    int flash_precision = 0;
    int32_t n_kv_max = 0;
};

static bool shape(const ggml_tensor * tensor, int64_t a, int64_t b, int64_t c) {
    return tensor && tensor->ne[0] == a && tensor->ne[1] == b &&
           tensor->ne[2] == c && tensor->ne[3] == 1;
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

static std::vector<float> read_float(const ggml_tensor * tensor) {
    if (!tensor || (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16))
        throw std::runtime_error("unexpected floating tensor type during callback snapshot");
    std::vector<float> values(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
        values[static_cast<size_t>(i)] = ggml_get_f32_1d(tensor, i);
    return values;
}

static std::vector<int32_t> read_i32(const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_I32)
        throw std::runtime_error("unexpected index tensor type during callback snapshot");
    std::vector<int32_t> values(static_cast<size_t>(ggml_nelements(tensor)));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
        values[static_cast<size_t>(i)] = ggml_get_i32_1d(tensor, i);
    return values;
}

static void write_header(std::ofstream & out, const char * name, const ggml_tensor * tensor) {
    if (!tensor) throw std::runtime_error(std::string("missing tensor: ") + name);
    out << "tensor\t" << name << '\t' << ggml_type_name(tensor->type) << '\t'
        << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
        << '\t' << ggml_nelements(tensor) << '\t';
}

static void write_float_values(std::ofstream & out, const char * name, const ggml_tensor * tensor,
                               const std::vector<float> & values) {
    if (!tensor || values.size() != static_cast<size_t>(ggml_nelements(tensor)))
        throw std::runtime_error(std::string("missing or malformed snapshot: ") + name);
    write_header(out, name, tensor);
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
    out << std::defaultfloat << '\n';
}

static void write_i32_values(std::ofstream & out, const char * name, const ggml_tensor * tensor,
                             const std::vector<int32_t> & values) {
    if (!tensor || values.size() != static_cast<size_t>(ggml_nelements(tensor)))
        throw std::runtime_error(std::string("missing or malformed index snapshot: ") + name);
    write_header(out, name, tensor);
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << '\n';
}

static bool eval_callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    if (ask) {
        if (!capture.table && node->op == GGML_OP_MUL_MAT && shape(node, 1025, 24, 8) &&
            depends_on(node->src[0], "blk.3.attn_rel_bias.weight"))
            capture.table = node;
        if (capture.table && !capture.sub && node->op == GGML_OP_SUB && node->src[0] == capture.table)
            capture.sub = node;
        if (capture.sub && !capture.flash && node->op == GGML_OP_FLASH_ATTN_EXT && node->src[6] == capture.sub)
            capture.flash = node;
        if (node->op == GGML_OP_FLASH_ATTN_EXT) ++capture.requests;
        return node == capture.table || node == capture.sub || node->op == GGML_OP_FLASH_ATTN_EXT;
    }
    try {
        if (node == capture.table) capture.table_values = read_float(node);
        if (node == capture.sub) {
            capture.learned_sink_values = read_float(node->src[1]);
            capture.relative_bias_values = read_float(node);
        }
    } catch (const std::exception & exception) {
        std::cerr << exception.what() << '\n';
        return false;
    }
    if (node->op != GGML_OP_FLASH_ATTN_EXT) return true;
    ++capture.observations;
    if (node != capture.flash) return true;
    if (capture.captured || !capture.out || !capture.table || !capture.sub) return false;
    try {
        capture.query_values = read_float(node->src[0]);
        capture.key_values = read_float(node->src[1]);
        capture.value_values = read_float(node->src[2]);
        capture.mask_values = read_float(node->src[3]);
        capture.sink_values = read_float(node->src[4]);
        capture.index_values = read_i32(node->src[7]);
        capture.output_values = read_float(node);
        float params[3];
        std::memcpy(params, node->op_params, sizeof(params));
        capture.scale = params[0];
        capture.max_bias = params[1];
        capture.softcap = params[2];
        capture.flash_precision = static_cast<int>(ggml_flash_attn_ext_get_prec(node));
        capture.n_kv_max = node->op_params[4];
    } catch (const std::exception & exception) {
        std::cerr << exception.what() << '\n';
        return false;
    }
    capture.captured = true;
    return true;
}

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_layer3_flash_attn_capture MODEL.gguf OUTPUT.tsv");
    Capture capture;
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output capture");
    capture.out = &out;
    out << "format\tinkling-layer3-flash-attn-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nposition_ids\t0,1,2,3,4,5,6,7\n";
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
    if (count != 8) fail("fixed prompt token count differs from the pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position))
            fail("failed to append a fixed-prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
        fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!capture.table || !capture.sub || !capture.flash || !capture.captured || capture.requests != 48 ||
        capture.observations != capture.requests)
        fail("layer-2 fused-attention mapping or callback coverage differs");
    out << "visit_index\t0\nstate_slot\t0\nflash_node\t" << capture.flash->name << '\n'
        << "scale_hex\t" << std::hexfloat << capture.scale
        << "\nmax_bias_hex\t" << capture.max_bias
        << "\nlogit_softcap_hex\t" << capture.softcap
        << std::defaultfloat << "\nflash_precision\t" << capture.flash_precision
        << "\nn_kv_max\t" << capture.n_kv_max << '\n';
    try {
        write_float_values(out, "relative_table", capture.table, capture.table_values);
        write_float_values(out, "learned_sink", capture.sub->src[1], capture.learned_sink_values);
        write_float_values(out, "relative_bias", capture.sub, capture.relative_bias_values);
        write_float_values(out, "query", capture.flash->src[0], capture.query_values);
        write_float_values(out, "key", capture.flash->src[1], capture.key_values);
        write_float_values(out, "value", capture.flash->src[2], capture.value_values);
        write_float_values(out, "mask", capture.flash->src[3], capture.mask_values);
        write_float_values(out, "sink", capture.flash->src[4], capture.sink_values);
        write_i32_values(out, "relative_indices", capture.flash->src[7], capture.index_values);
        write_float_values(out, "output", capture.flash, capture.output_values);
    } catch (const std::exception & exception) {
        fail(exception.what());
    }
    out << "callback_requests\t" << capture.requests
        << "\ncallback_observations\t" << capture.observations << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing the raw attention trace");
    return 0;
}
