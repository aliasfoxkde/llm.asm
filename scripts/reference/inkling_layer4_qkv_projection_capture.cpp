/* Capture layer-4 Q/K/V projection inputs, outputs, and active GGUF weights. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

struct Projection {
    ggml_tensor * node = nullptr;
    const char * short_name = nullptr;
    const char * weight_name = nullptr;
    size_t requests = 0;
    size_t observations = 0;
};

struct Capture {
    Projection projections[3] = {
        {nullptr, "q", "blk.4.attn_q.weight"},
        {nullptr, "k", "blk.4.attn_k.weight"},
        {nullptr, "v", "blk.4.attn_v.weight"},
    };
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static void write_tensor(std::ofstream & out, const std::string & stage,
                         const ggml_tensor * tensor) {
    if (!tensor || tensor->type != GGML_TYPE_F32)
        throw std::runtime_error("expected F32 tensor for " + stage);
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
        if (node->op == GGML_OP_MUL_MAT && node->src[0]) {
            for (auto & projection : capture.projections) {
                if (std::string(node->src[0]->name) == projection.weight_name) {
                    if (projection.node && projection.node != node)
                        fail(std::string("multiple layer-4 ") + projection.short_name +
                             " projection nodes found");
                    projection.node = node;
                    ++projection.requests;
                }
            }
        }
        for (const auto & projection : capture.projections)
            if (node == projection.node) return true;
        return false;
    }

    try {
        for (auto & projection : capture.projections) {
            if (node != projection.node) continue;
            ++projection.observations;
            write_tensor(*capture.out,
                         std::string("layer4_") + projection.short_name +
                             "_projection_input",
                         node->src[1]);
            write_tensor(*capture.out,
                         std::string("layer4_") + projection.short_name +
                             "_projection_output",
                         node);
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 4)
        fail("usage: inkling_layer4_qkv_projection_capture MODEL.gguf OUTPUT.tsv WEIGHT_DIR");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open Q/K/V projection trace");
    out << "format\tinkling-layer4-qkv-projection-v1\n"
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
    const int32_t count = llama_tokenize(vocab, prompt.c_str(), prompt.size(),
                                         tokens, 32, true, false);
    if (count != 8) fail("fixed prompt token count differs from pinned fixture");
    auto * batch = llama_batch_ext_init(context);
    if (!batch) fail("extended prompt batch allocation failed");
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position))
            fail("failed to append prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
        fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);

    std::filesystem::create_directories(argv[3]);
    for (const auto & projection : capture.projections) {
        if (!projection.node || projection.requests != 1 || projection.observations != 1)
            fail(std::string("layer-4 ") + projection.short_name +
                 " projection callback coverage differs");
        const ggml_tensor * weight = projection.node->src[0];
        if (!weight->data) fail("layer-4 projection weight has no loaded payload");
        const std::string payload_path = std::string(argv[3]) + "/" +
                                         projection.short_name + ".bin";
        std::ofstream payload(payload_path, std::ios::binary | std::ios::trunc);
        if (!payload) fail("cannot open active projection weight payload");
        payload.write(static_cast<const char *>(weight->data),
                      static_cast<std::streamsize>(ggml_nbytes(weight)));
        if (!payload) fail("failed writing active projection weight payload");
        out << "projection_" << projection.short_name << "_node\t"
            << projection.node->name << "\nprojection_" << projection.short_name
            << "_callback_requests\t" << projection.requests << "\nprojection_"
            << projection.short_name << "_callback_observations\t"
            << projection.observations << "\nprojection_" << projection.short_name
            << "_weight_name\t" << weight->name << "\nprojection_"
            << projection.short_name << "_weight_type_id\t" << weight->type
            << "\nprojection_" << projection.short_name << "_weight_type\t"
            << ggml_type_name(weight->type) << "\nprojection_" << projection.short_name
            << "_weight_shape\t" << weight->ne[0] << ',' << weight->ne[1] << ','
            << weight->ne[2] << ',' << weight->ne[3] << "\nprojection_"
            << projection.short_name << "_weight_bytes\t" << ggml_nbytes(weight)
            << "\nprojection_" << projection.short_name << "_payload_file\t"
            << projection.short_name << ".bin\n";
    }

    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing Q/K/V projection capture");
    return 0;
}
