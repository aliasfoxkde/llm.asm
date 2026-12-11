/* Capture the first physical layer's indexed attention join on the pinned CPU path. */
#include "llama.h"
#include "ggml.h"

#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

struct Capture {
    std::vector<ggml_tensor *> nodes;
    ggml_tensor * table = nullptr;
    ggml_tensor * sub = nullptr;
    ggml_tensor * flash = nullptr;
    ggml_tensor * zero_sink = nullptr;
    ggml_tensor * gated_attention = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * sink_projection = nullptr;
    ggml_tensor * attn_out = nullptr;
    std::vector<ggml_tensor *> flash_observed;
    std::vector<ggml_tensor *> requested;
    std::ofstream * out = nullptr;
};

static bool depends_on(const ggml_tensor * node, const char * weight,
                       std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return false;
    if (std::string(node->name) == weight) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], weight, seen)) return true;
    return false;
}

static bool depends_on(const ggml_tensor * node, const char * weight) {
    std::unordered_set<const ggml_tensor *> seen;
    return depends_on(node, weight, seen);
}

static const ggml_tensor * find_named(const ggml_tensor * node, const char * name,
                                      std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (std::string(node->name) == name) return node;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (const auto * found = find_named(node->src[i], name, seen)) return found;
    return nullptr;
}

static const ggml_tensor * find_named(const ggml_tensor * node, const char * name) {
    std::unordered_set<const ggml_tensor *> seen;
    return find_named(node, name, seen);
}

static const ggml_tensor * find_projection(const ggml_tensor * node, const char * weight,
                                           std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return nullptr;
    if (node->op == GGML_OP_MUL_MAT && node->src[0] && std::string(node->src[0]->name) == weight)
        return node;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (const auto * found = find_projection(node->src[i], weight, seen)) return found;
    return nullptr;
}

static const ggml_tensor * find_projection(const ggml_tensor * node, const char * weight) {
    std::unordered_set<const ggml_tensor *> seen;
    return find_projection(node, weight, seen);
}

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target,
                       std::unordered_set<const ggml_tensor *> & seen) {
    if (!node || !seen.insert(node).second) return false;
    if (node == target) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i)
        if (depends_on(node->src[i], target, seen)) return true;
    return false;
}

static bool shape(const ggml_tensor * t, int64_t a, int64_t b, int64_t c) {
    return t && t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1;
}

static bool eval_callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & c = *static_cast<Capture *>(user_data);
    if (ask) {
        c.nodes.push_back(node);
        if (!c.table && node->op == GGML_OP_MUL_MAT && shape(node, 1025, 24, 8) &&
            node->src[0] && node->src[0]->op == GGML_OP_PAD)
            c.table = node;
        if (c.table && !c.sub && node->op == GGML_OP_SUB && node->src[0] == c.table)
            c.sub = node;
        if (c.sub && !c.flash && node->op == GGML_OP_FLASH_ATTN_EXT && node->src[6] == c.sub)
            c.flash = node;
        if (!c.zero_sink && node->op == GGML_OP_FILL && shape(node, 24, 1, 1))
            c.zero_sink = node;
        if (!c.gate && node->op == GGML_OP_UNARY && node->op_params[0] == GGML_UNARY_OP_SIGMOID &&
            depends_on(node, "blk.0.attn_gate.weight")) c.gate = node;
        std::unordered_set<const ggml_tensor *> ancestry;
        if (!c.attn_out && c.flash && node->op == GGML_OP_SSM_CONV &&
            depends_on(node, c.flash, ancestry) && depends_on(node, "blk.0.attn_output.weight"))
            c.attn_out = node;
        ancestry.clear();
        std::unordered_set<const ggml_tensor *> gate_ancestry;
        if (!c.gated_attention && c.flash && c.gate && node->op == GGML_OP_MUL &&
            depends_on(node, c.flash, ancestry) && depends_on(node, c.gate, gate_ancestry))
            c.gated_attention = node;
        const bool is_sink_projection = node->op == GGML_OP_MUL_MAT &&
            depends_on(node, "blk.0.attn_sink_proj.weight");
        if (!c.sink_projection && is_sink_projection) c.sink_projection = node;
        const bool important_projection = node->op == GGML_OP_MUL_MAT &&
            (depends_on(node, "blk.0.attn_gate.weight") || depends_on(node, "blk.0.attn_output.weight"));
        const bool target = node == c.table || node == c.sub || node == c.flash || node == c.zero_sink ||
            node->op == GGML_OP_FLASH_ATTN_EXT || node == c.sink_projection || node == c.gate ||
            node == c.attn_out || node == c.gated_attention || important_projection || std::string(node->name) == "Rcur-0" ||
            std::string(node->name) == "Qcur-0" || std::string(node->name) == "Kcur-0" ||
            std::string(node->name) == "Vcur-0";
        if (target) c.requested.push_back(node);
        return target;
    }
    c.requested.erase(std::remove(c.requested.begin(), c.requested.end(), node), c.requested.end());
    if (node->op == GGML_OP_FLASH_ATTN_EXT) c.flash_observed.push_back(node);
    if (c.out && (node == c.table || node == c.sub || node == c.flash || node == c.zero_sink ||
                  node == c.gate || node == c.gated_attention ||
                  node == c.attn_out || node == c.sink_projection ||
                  (node->op == GGML_OP_MUL_MAT && (depends_on(node, "blk.0.attn_gate.weight") ||
                   depends_on(node, "blk.0.attn_output.weight"))) ||
                  std::string(node->name) == "Rcur-0" || std::string(node->name) == "Qcur-0" ||
                  std::string(node->name) == "Kcur-0" || std::string(node->name) == "Vcur-0")) {
        double max_abs = 0.0;
        size_t finite = 0;
        if (node->type == GGML_TYPE_F32) {
            for (int64_t i = 0; i < ggml_nelements(node); ++i) {
                const float value = ggml_get_f32_1d(node, i);
                if (std::isfinite(value)) { ++finite; max_abs = std::max(max_abs, std::abs(static_cast<double>(value))); }
            }
        }
        *c.out << "observed\t" << ggml_op_name(node->op) << '\t' << node->name << '\t'
               << ggml_type_name(node->type) << '\t' << node->ne[0] << ',' << node->ne[1] << ','
               << node->ne[2] << ',' << node->ne[3] << '\t' << finite << '\t' << max_abs << '\n';
    }
    return true;
}

static void fail(const std::string & message) { std::cerr << message << '\n'; std::exit(2); }

static void emit(std::ofstream & out, const char * role, const ggml_tensor * t) {
    if (!t) fail(std::string("missing selected node: ") + role);
    out << "node\t" << role << '\t' << ggml_op_name(t->op) << '\t' << t->name << '\t'
        << ggml_type_name(t->type) << '\t' << t->ne[0] << ',' << t->ne[1] << ',' << t->ne[2] << ',' << t->ne[3];
    for (int i = 0; i < GGML_MAX_SRC; ++i) out << '\t' << (t->src[i] ? t->src[i]->name : "-");
    out << '\n';
}

int main(int argc, char ** argv) {
    if (argc != 3) fail("usage: inkling_layer0_attention_capture MODEL.gguf OUTPUT.tsv");
    Capture c;
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    c.out = &out;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) fail("model load failed");
    auto cp = llama_context_default_params(); cp.n_ctx = 128; cp.n_batch = 16;
    cp.n_threads = 1; cp.n_threads_batch = 1; cp.cb_eval = eval_callback; cp.cb_eval_user_data = &c;
    auto * context = llama_init_from_model(model, cp);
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
            fail("failed to append a fixed-prompt token with its position");
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
        fail("CPU prompt decode failed");
    llama_batch_ext_free(batch);
    if (!c.table || !c.sub || !c.flash || !c.zero_sink || !c.sink_projection || !c.gate ||
        !c.gated_attention || !c.attn_out) {
        std::cerr << "capture pointers table=" << c.table << " sub=" << c.sub << " flash=" << c.flash
                  << " sink=" << c.sink_projection << " zero=" << c.zero_sink << " gate=" << c.gate
                  << " gated=" << c.gated_attention << " attn_out=" << c.attn_out << '\n';
        for (const auto * node : c.nodes) {
            if ((node->op == GGML_OP_MUL_MAT && shape(node, 1025, 24, 8)) ||
                depends_on(node, "blk.0.attn_sink_proj.weight") ||
                depends_on(node, "blk.0.attn_gate.weight") ||
                std::string(node->name).find("attn_out") != std::string::npos)
                std::cerr << ggml_op_name(node->op) << ' ' << node->name << ' ' << node->ne[0] << ','
                          << node->ne[1] << ',' << node->ne[2] << " src0="
                          << (node->src[0] ? node->src[0]->name : "-") << '\n';
        }
        fail("layer-0 table/SUB/fused attention/gate/attn_out join was not uniquely formed");
    }
    if (!c.requested.empty()) fail("one or more requested callback observations were not delivered");
    out << "format\tinkling-layer0-attention-capture-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt_token_count\t" << count << "\nposition_ids\t0,1,2,3,4,5,6,7\nthread_count\t1\n"
        << "flash_callback_observations\t" << c.flash_observed.size() << '\n';
    emit(out, "relative_table", c.table);
    emit(out, "padded_relative_bias", c.table->src[0]);
    emit(out, "relative_bias_weight", find_named(c.table->src[0], "blk.0.attn_rel_bias.weight"));
    emit(out, "relative_context", c.table->src[1]);
    emit(out, "table_sink_sub", c.sub);
    emit(out, "sink_projection", c.sink_projection);
    emit(out, "learned_sink", c.sub->src[1]);
    emit(out, "fused_attention", c.flash);
    emit(out, "zero_sink", c.zero_sink);
    emit(out, "gated_attention", c.gated_attention);
    emit(out, "attention_gate", c.gate);
    emit(out, "attention_gate_projection", c.gate->src[0]);
    emit(out, "attention_projection", find_projection(c.attn_out, "blk.0.attn_output.weight"));
    emit(out, "attention_output", c.attn_out);
    emit(out, "query", c.flash->src[0]); emit(out, "key", c.flash->src[1]);
    emit(out, "value", c.flash->src[2]); emit(out, "mask", c.flash->src[3]);
    emit(out, "zero_sink_operand", c.flash->src[4]); emit(out, "relative_bias", c.flash->src[6]);
    emit(out, "relative_indices", c.flash->src[7]);
    out.flush();
    if (!out) fail("failed writing trace");
    llama_free(context); llama_model_free(model); llama_backend_free();
    return 0;
}
