/* Capture layer-11 gated attention and output projection in one CPU context. */
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

static const char * TABLE_WEIGHTS[3] = {"node_2010", "node_4598", "node_7703"};
static const char * SLOTS[3] = {"11", "29", "41"};

struct Trace {
    ggml_tensor * table[3] = {};
    ggml_tensor * sub[3] = {};
    ggml_tensor * flash[3] = {};
    ggml_tensor * gate_mm[3] = {};
    ggml_tensor * sigmoid[3] = {};
    ggml_tensor * gated[3] = {};
    ggml_tensor * projection[3] = {};
    size_t sub_count[3] = {};
    size_t flash_count[3] = {};
    size_t gate_map_count = 0;
    size_t gate_observed_count = 0;
    bool observed_flash[3] = {};
    bool observed_gate[3] = {};
    bool observed_sigmoid[3] = {};
    bool observed_gated[3] = {};
    bool observed_projection[3] = {};
    std::ofstream * out = nullptr;
    std::string error;
};

static void write_tensor(std::ofstream & out, size_t visit, const char * stage, const ggml_tensor * t) {
    if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
        throw std::runtime_error(std::string("expected contiguous F32 tensor for ") + stage);
    out << "visit\t" << visit << "\nslot\t" << SLOTS[visit] << "\nstage\t" << stage
        << "\nnode\t" << t->name << "\nshape\t" << t->ne[0] << ',' << t->ne[1] << ',' << t->ne[2] << ',' << t->ne[3]
        << "\nvalues_hex\t";
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        if (i) out << ',';
        out << std::hexfloat << ggml_get_f32_1d(t, i);
    }
    out << '\n';
}

static int table_index(const ggml_tensor * node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0]) return -1;
    for (int i = 0; i < 3; ++i) if (std::string(node->src[0]->name) == TABLE_WEIGHTS[i]) return i;
    return -1;
}

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target, int depth = 0) {
    if (!node || depth > 12) return false;
    if (node == target) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], target, depth + 1)) return true;
    return false;
}

static bool eval_callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & t = *static_cast<Trace *>(user_data);
    if (ask) {
        int ti = table_index(node);
        if (ti >= 0) { t.table[ti] = node; return false; }
        if (node->op == GGML_OP_SUB) {
            for (int i = 0; i < 3; ++i) if (t.table[i] == node->src[0]) {
                t.sub[i] = node;
                if (++t.sub_count[i] != 1) t.error = "ambiguous table subtraction";
                return false;
            }
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            for (int i = 0; i < 3; ++i) if (t.sub[i] && node->src[6] == t.sub[i]) {
                t.flash[i] = node;
                if (++t.flash_count[i] != 1) t.error = "ambiguous flash node";
                return true;
            }
        }
        if (node->op == GGML_OP_MUL_MAT && node->src[0] &&
            std::string(node->src[0]->name) == "blk.11.attn_gate.weight") {
            if (t.gate_map_count >= 3) { t.error = "too many layer-11 gate projections"; return false; }
            t.gate_mm[t.gate_map_count++] = node;
            return true;
        }
        for (int i = 0; i < 3; ++i) {
            if (t.gate_mm[i] && node->op == GGML_OP_UNARY && node->src[0] == t.gate_mm[i]) {
                int32_t unary_op = -1;
                std::memcpy(&unary_op, node->op_params, sizeof(unary_op));
                if (unary_op != GGML_UNARY_OP_SIGMOID) continue;
                t.sigmoid[i] = node;
                return true;
            }
            if (t.flash[i] && t.sigmoid[i] && node->op == GGML_OP_MUL &&
                ((depends_on(node->src[0], t.flash[i]) && depends_on(node->src[1], t.sigmoid[i])) ||
                 (depends_on(node->src[1], t.flash[i]) && depends_on(node->src[0], t.sigmoid[i])))) {
                t.gated[i] = node;
                return true;
            }
            if (t.gated[i] && node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                std::string(node->src[0]->name) == "blk.11.attn_output.weight" &&
                depends_on(node->src[1], t.gated[i])) {
                t.projection[i] = node;
                return true;
            }
        }
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        try {
            if (node == t.flash[i]) { t.observed_flash[i] = true; write_tensor(*t.out, i, "flash", node); }
            if (node == t.gate_mm[i]) { ++t.gate_observed_count; write_tensor(*t.out, i, "gate_preact", node); }
            if (node == t.sigmoid[i]) { t.observed_sigmoid[i] = true; write_tensor(*t.out, i, "gate_sigmoid", node); }
            if (node == t.gated[i]) { t.observed_gated[i] = true; write_tensor(*t.out, i, "gated_attention", node); }
            if (node == t.projection[i]) {
                t.observed_projection[i] = true;
                write_tensor(*t.out, i, "projection_input", node->src[1]);
                write_tensor(*t.out, i, "projection_output", node);
            }
        } catch (const std::exception & e) { t.error = e.what(); return false; }
    }
    return true;
}

static void fail(const std::string & message) { std::cerr << message << '\n'; std::exit(2); }

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_attn_output_projection_capture MODEL.gguf OUTPUT.tsv");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open trace output");
    out << "format\tinkling-attn-output-projection-v1\nsource_revision\t171527522610996f5f0acf12334e185156ca8f44\nprompt\tWhat is 1 + 1?\nprompt_token_count\t8\n";
    Trace trace; trace.out = &out;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp); if (!model) fail("model load failed");
    auto cp = llama_context_default_params(); cp.n_ctx = 128; cp.n_batch = 16; cp.n_threads = 1; cp.n_threads_batch = 1;
    cp.cb_eval = eval_callback; cp.cb_eval_user_data = &trace;
    auto * ctx = llama_init_from_model(model, cp); if (!ctx) fail("context creation failed");
    auto * vocab = llama_model_get_vocab(model); llama_token tokens[32];
    std::string prompt = "What is 1 + 1?";
    int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (n != 8) fail("prompt token count differs");
    auto batch = llama_batch_get_one(tokens, n);
    if (llama_decode(ctx, batch) != 0) fail("prompt decode failed");
    if (!trace.error.empty()) fail(trace.error);
    for (int i = 0; i < 3; ++i) {
        if (!trace.flash[i] || !trace.gate_mm[i] || !trace.sigmoid[i] || !trace.gated[i] ||
            trace.sub_count[i] != 1 || trace.flash_count[i] != 1 || !trace.observed_flash[i] ||
            !trace.observed_sigmoid[i] || !trace.observed_gated[i] || !trace.projection[i] ||
            !trace.observed_projection[i]) {
            std::cerr << "visit " << i << " flash=" << (trace.flash[i] ? trace.flash[i]->name : "missing")
                      << " gate_mm=" << (trace.gate_mm[i] ? trace.gate_mm[i]->name : "missing")
                      << " sigmoid=" << (trace.sigmoid[i] ? trace.sigmoid[i]->name : "missing")
                      << " gated=" << (trace.gated[i] ? trace.gated[i]->name : "missing")
                      << " projection=" << (trace.projection[i] ? trace.projection[i]->name : "missing")
                      << " sub_count=" << trace.sub_count[i] << " flash_count=" << trace.flash_count[i]
                      << " observed=" << trace.observed_flash[i] << trace.observed_sigmoid[i] << trace.observed_gated[i] << '\n';
            fail("selected attention-gate chain missing/ambiguous");
        }
    }
    if (trace.gate_map_count != 3 || trace.gate_observed_count != 3) fail("expected three observed gate projections");
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    if (!out) fail("failed writing trace");
    return 0;
}
