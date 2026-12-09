/* Capture model-backed inputs and outputs for selected Inkling fused attention nodes. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static const char * TABLE_WEIGHTS[3] = {"node_2010", "node_4598", "node_7703"};

struct Audit {
    ggml_tensor * tables[3] = {};
    ggml_tensor * subtractions[3] = {};
    ggml_tensor * selected[3] = {};
    size_t mapped[3] = {};
    size_t flash_mapped[3] = {};
    bool observed[3] = {};
    std::ofstream * out = nullptr;
    std::string error;
};

static void write_tensor_header(std::ofstream & out, const char * name, const ggml_tensor * tensor) {
    out << "tensor\t" << name << '\t' << ggml_type_name(tensor->type) << '\t'
        << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
        << '\t' << ggml_nelements(tensor) << '\t';
}

static void write_float_tensor(std::ofstream & out, const char * name, const ggml_tensor * tensor) {
    if (!tensor || (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16)) {
        throw std::runtime_error(std::string("unexpected float tensor type: ") + name);
    }
    write_tensor_header(out, name, tensor);
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        if (i) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(tensor, i);
    }
    out << '\n';
}

static void write_i32_tensor(std::ofstream & out, const char * name, const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_I32) throw std::runtime_error("expected I32 tensor");
    write_tensor_header(out, name, tensor);
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        if (i) out << ',';
        out << ggml_get_i32_1d(tensor, i);
    }
    out << '\n';
}

static int table_visit(const ggml_tensor * node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0]) return -1;
    for (int i = 0; i < 3; ++i)
        if (std::string(node->src[0]->name) == TABLE_WEIGHTS[i]) return i;
    return -1;
}

static bool eval_callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & audit = *static_cast<Audit *>(user_data);
    if (ask) {
        const int index = table_visit(node);
        if (index >= 0) {
            audit.tables[index] = node;
            return false;
        }
        if (node->op == GGML_OP_SUB) {
            for (size_t i = 0; i < 3; ++i) {
                if (audit.tables[i] != node->src[0]) continue;
                if (++audit.mapped[i] != 1) audit.error = "ambiguous table subtraction";
                audit.subtractions[i] = node;
                return false;
            }
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            for (size_t i = 0; i < 3; ++i) {
                if (!audit.subtractions[i] || node->src[6] != audit.subtractions[i]) continue;
                if (++audit.flash_mapped[i] != 1) audit.error = "ambiguous indexed flash-attention binding";
                audit.selected[i] = node;
                return true;
            }
        }
        return false;
    }

    for (size_t i = 0; i < 3; ++i) {
        if (node != audit.selected[i]) continue;
        try {
            audit.observed[i] = true;
            const int slot = i == 0 ? 11 : i == 1 ? 29 : 41;
            *audit.out << "visit_index\t" << i << "\nstate_slot\t" << slot
                       << "\nflash_node\t" << node->name << '\n';
            float flash_params[3];
            std::memcpy(flash_params, node->op_params, sizeof(flash_params));
            *audit.out << "scale_hex\t" << std::hexfloat << flash_params[0]
                       << "\nmax_bias_hex\t" << std::hexfloat << flash_params[1]
                       << "\nlogit_softcap_hex\t" << std::hexfloat << flash_params[2]
                       << "\nflash_precision\t" << static_cast<int>(ggml_flash_attn_ext_get_prec(node))
                       << "\nn_kv_max\t" << node->op_params[4] << '\n';
            write_float_tensor(*audit.out, "query", node->src[0]);
            write_float_tensor(*audit.out, "key", node->src[1]);
            write_float_tensor(*audit.out, "value", node->src[2]);
            write_float_tensor(*audit.out, "mask", node->src[3]);
            write_float_tensor(*audit.out, "sink", node->src[4]);
            write_float_tensor(*audit.out, "relative_bias", node->src[6]);
            write_i32_tensor(*audit.out, "relative_indices", node->src[7]);
            write_float_tensor(*audit.out, "output", node);
        } catch (const std::exception & exception) {
            audit.error = exception.what();
            return false;
        }
        return true;
    }
    return true;
}

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_flash_attn_capture MODEL.gguf OUTPUT.tsv");
    Audit audit;
    std::ofstream out(argv[2], std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open output trace");
    audit.out = &out;
    out << "format\tinkling-flash-attn-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\n";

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
    context_params.cb_eval_user_data = &audit;
    auto * context = llama_init_from_model(model, context_params);
    if (!context) fail("context creation failed");
    const auto * vocab = llama_model_get_vocab(model);
    llama_token tokens[32];
    const std::string prompt = "What is 1 + 1?";
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (token_count != 8) fail("prompt token count differs from pinned fixture");
    auto batch = llama_batch_get_one(tokens, token_count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    if (!audit.error.empty()) fail(audit.error);
    for (size_t i = 0; i < 3; ++i)
        if (!audit.tables[i] || audit.mapped[i] != 1 || audit.flash_mapped[i] != 1 || !audit.observed[i])
            fail("table/sub/flash mapping missing or ambiguous");
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed to write attention capture");
    return 0;
}
