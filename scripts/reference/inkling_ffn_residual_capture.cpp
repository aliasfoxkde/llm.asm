/* Capture layer-11 residual operands and FFN-input results. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

static const char * NAMES[3] = {"11", "29", "41"};
struct Audit {
    ggml_tensor * prior_out[3] = {};
    ggml_tensor * attn_out[3] = {};
    ggml_tensor * ffn_inp[3] = {};
    bool saw_prior[3] = {};
    bool saw_attn[3] = {};
    bool saw_ffn[3] = {};
    bool attn_is_source[3] = {};
    std::ofstream * out = nullptr;
};

static void fail(const std::string & message);

static int selected(const ggml_tensor * node, const char * prefix) {
    static const char * prior_names[3] = {"10", "28", "40"};
    for (int i = 0; i < 3; ++i) {
        const char * suffix = std::string(prefix) == "l_out" ? prior_names[i] : NAMES[i];
        if (std::string(node->name) == std::string(prefix) + "-" + suffix) return i;
    }
    return -1;
}

static void emit_tensor(std::ofstream & out, int visit, const char * role, const ggml_tensor * node) {
    out << "visit\t" << visit << "\nrole\t" << role << "\nnode\t" << node->name
        << "\nop\t" << ggml_op_name(node->op) << "\ntype\t" << ggml_type_name(node->type) << '\n';
}

static void emit_values(std::ofstream & out, const ggml_tensor * node) {
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) fail("residual capture expected contiguous F32");
    out << "shape\t" << node->ne[0] << ',' << node->ne[1] << ',' << node->ne[2] << ',' << node->ne[3] << "\nvalues_hex\t";
    for (int64_t j = 0; j < ggml_nelements(node); ++j) {
        if (j) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(node, j);
    }
    out << '\n';
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & a = *static_cast<Audit *>(user_data);
    int i = selected(node, "l_out");
    if (i < 0) i = selected(node, "attn_out");
    if (i < 0) i = selected(node, "ffn_inp");
    if (i < 0) return false;
    if (ask) return true;
    if (selected(node, "l_out") >= 0) {
        i = selected(node, "l_out");
        a.prior_out[i] = node;
        a.saw_prior[i] = true;
        *a.out << "visit\t" << i << "\nslot\t" << NAMES[i] << "\nrole\tprior_l_out\nnode\t" << node->name << '\n';
        emit_values(*a.out, node);
        return true;
    }
    if (selected(node, "attn_out") >= 0) {
        i = selected(node, "attn_out");
        a.attn_out[i] = node;
        a.saw_attn[i] = true;
        emit_tensor(*a.out, i, "attn_out", node);
        emit_values(*a.out, node);
        return true;
    }
    i = selected(node, "ffn_inp");
    a.ffn_inp[i] = node;
    a.saw_ffn[i] = true;
    if (node->op != GGML_OP_ADD) fail("ffn_inp is not the expected residual ADD");
    emit_tensor(*a.out, i, "ffn_inp", node);
    emit_values(*a.out, node);
    for (int src = 0; src < GGML_MAX_SRC; ++src) {
        if (!node->src[src]) continue;
        *a.out << "source" << src << "_name\t" << node->src[src]->name
               << "\nsource" << src << "_op\t" << ggml_op_name(node->src[src]->op)
               << "\nsource" << src << "_shape\t" << node->src[src]->ne[0] << ','
               << node->src[src]->ne[1] << ',' << node->src[src]->ne[2] << ',' << node->src[src]->ne[3] << '\n';
        if (node->src[src] == a.attn_out[i]) {
            a.attn_is_source[i] = true;
            *a.out << "attn_out_is_add_source\ttrue\n";
        }
    }
    return true;
}

static void fail(const std::string & message) { std::cerr << message << '\n'; std::exit(2); }

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_ffn_residual_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open audit output");
    out << "format\tinkling-ffn-residual-capture-v1\nsource_revision\t171527522610996f5f0acf12334e185156ca8f44\nprompt\tWhat is 1 + 1?\nprompt_token_count\t8\nattn_res_block_size\t6\n";
    Audit audit; audit.out = &out;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp); if (!model) fail("model load failed");
    auto cp = llama_context_default_params(); cp.n_ctx = 128; cp.n_batch = 16; cp.n_threads = 1; cp.n_threads_batch = 1;
    cp.cb_eval = callback; cp.cb_eval_user_data = &audit;
    auto * ctx = llama_init_from_model(model, cp); if (!ctx) fail("context creation failed");
    auto * vocab = llama_model_get_vocab(model); llama_token tokens[32];
    std::string prompt = "What is 1 + 1?";
    int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (n != 8) fail("prompt token count differs");
    auto batch = llama_batch_get_one(tokens, n);
    if (llama_decode(ctx, batch) != 0) fail("prompt decode failed");
    for (int i = 0; i < 3; ++i)
        if (!audit.saw_prior[i] || !audit.saw_attn[i] || !audit.saw_ffn[i] || !audit.attn_is_source[i] ||
            audit.ffn_inp[i]->src[0] != audit.prior_out[i]) fail("callback visit or residual operand binding missing");
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    if (!out) fail("audit write failed");
    return 0;
}
