/* Capture layer-4 selected-expert FFN stages on the pinned CPU path. */
#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <stdexcept>
#include <unordered_set>
#include <vector>

struct Capture {
    ggml_tensor * gate_up = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * up = nullptr;
    ggml_tensor * situ = nullptr;
    ggml_tensor * topk = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * normalized_weights = nullptr;
    ggml_tensor * scaled_weights = nullptr;
    ggml_tensor * down = nullptr;
    ggml_tensor * weighted = nullptr;
    ggml_tensor * moe_out = nullptr;
    size_t requests[11] = {};
    size_t observations[11] = {};
    std::vector<int32_t> selected_expert_ids;
    std::ofstream * out = nullptr;
    std::ofstream * gate_up_input_out = nullptr;
    bool gate_up_input_exported = false;
};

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
        const std::string name(node->name);
        if (name == "ffn_moe_gate_up-4") capture.gate_up = node;
        if (name == "ffn_moe_gate-4") capture.gate = node;
        if (name == "ffn_moe_up-4") capture.up = node;
        if (name == "ffn_moe_situ-4") capture.situ = node;
        if (name == "ffn_moe_topk-4") capture.topk = node;
        if (name == "ffn_moe_weights-4") capture.weights = node;
        if (name == "ffn_moe_weights_norm-4") capture.normalized_weights = node;
        if (name == "ffn_moe_weights_scaled-4") capture.scaled_weights = node;
        if (name == "ffn_moe_down-4") capture.down = node;
        if (name == "ffn_moe_weighted-4") capture.weighted = node;
        if (name == "ffn_moe_out-4") capture.moe_out = node;
        ggml_tensor * targets[] = {capture.gate_up, capture.gate, capture.up, capture.situ,
                                   capture.topk, capture.weights, capture.normalized_weights,
                                   capture.scaled_weights, capture.down, capture.weighted,
                                   capture.moe_out};
        bool requested = false;
        for (size_t i = 0; i < 11; ++i) {
            if (node == targets[i]) {
                ++capture.requests[i];
                requested = true;
            }
        }
        return requested;
    }
    try {
        ggml_tensor * targets[] = {capture.gate_up, capture.gate, capture.up, capture.situ,
                                   capture.topk, capture.weights, capture.normalized_weights,
                                   capture.scaled_weights, capture.down, capture.weighted,
                                   capture.moe_out};
        const char * stage_names[] = {"gate_up", "gate", "up", "situ", "selected_experts",
                                      "selected_weights", "normalized_weights", "scaled_weights",
                                      "down", "weighted_experts", "moe_output"};
        for (size_t i = 0; i < 11; ++i) {
            if (node == targets[i]) {
                ++capture.observations[i];
                if (node == capture.gate_up && !depends_on(node, capture.topk))
                    throw std::runtime_error("gate/up projection does not depend on captured expert IDs");
                write_tensor(*capture.out, stage_names[i], node);
                if (node == capture.gate_up && !capture.gate_up_input_exported) {
                    const ggml_tensor * input = node->src[1];
                    if (!input || input->type != GGML_TYPE_F32 || input->ne[0] != 2304 ||
                        input->ne[1] != 1 || input->ne[2] != 8 || input->ne[3] != 1 ||
                        ggml_nelements(input) != 18432 || !capture.gate_up_input_out)
                        throw std::runtime_error("layer-4 gate/up input layout differs from contract: type=" +
                            std::string(input ? ggml_type_name(input->type) : "null") +
                            " shape=" + (input ? std::to_string(input->ne[0]) + "," +
                            std::to_string(input->ne[1]) + "," + std::to_string(input->ne[2]) + "," +
                            std::to_string(input->ne[3]) : "null"));
                    for (int64_t j = 0; j < ggml_nelements(input); ++j) {
                        const float value = ggml_get_f32_1d(input, static_cast<int>(j));
                        if (!std::isfinite(value)) throw std::runtime_error("non-finite gate/up input");
                        capture.gate_up_input_out->write(reinterpret_cast<const char *>(&value), sizeof(value));
                    }
                    capture.gate_up_input_exported = true;
                }
                if (node == capture.topk) {
                    capture.selected_expert_ids.clear();
                    for (int64_t j = 0; j < ggml_nelements(node); ++j)
                        capture.selected_expert_ids.push_back(ggml_get_i32_1d(node, static_cast<int>(j)));
                }
            }
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return false;
    }
    return true;
}

static std::string metadata_value(const llama_model * model, const char * key) {
    char buffer[128] = {};
    const int32_t size = llama_model_meta_val_str(model, key, buffer, sizeof(buffer));
    if (size <= 0 || static_cast<size_t>(size) >= sizeof(buffer))
        throw std::runtime_error(std::string("missing or oversized GGUF metadata: ") + key);
    return buffer;
}

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char ** argv) {
    if (argc != 6) fail("usage: inkling_layer4_moe_ffn_capture MODEL.gguf OUTPUT.tsv IQ4_NL_WEIGHTS.bin GATE_UP_INPUT.f32 IQ2_XXS_WEIGHTS.bin");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open output trace");
    out << "format\tinkling-layer4-moe-ffn-v1\n"
        << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\n"
        << "position_ids\t0,1,2,3,4,5,6,7\nvisit\t0\nslot\t0\n";
    Capture capture;
    capture.out = &out;
    std::ofstream gate_up_input(argv[4], std::ios::binary | std::ios::trunc);
    if (!gate_up_input) fail("cannot open gate/up input export");
    capture.gate_up_input_out = &gate_up_input;
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("model load failed");
    std::string beta;
    std::string linear_beta;
    std::string expert_weights_scale;
    try {
        beta = metadata_value(model, "inkling2_loop.activation.situ_beta");
        linear_beta = metadata_value(model, "inkling2_loop.activation.situ_linear_beta");
        expert_weights_scale = metadata_value(model, "inkling2_loop.expert_weights_scale");
    } catch (const std::exception & error) {
        fail(error.what());
    }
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
    if (!capture.gate_up || !capture.gate || !capture.up || !capture.situ || !capture.topk ||
        !capture.weights || !capture.normalized_weights || !capture.scaled_weights ||
        !capture.down || !capture.weighted || !capture.moe_out)
        fail("layer-4 selected-expert FFN graph mapping was not found");
    if (!capture.gate_up_input_exported) fail("gate/up input was not exported during callback");
    for (size_t i = 0; i < 11; ++i)
        if (capture.requests[i] == 0 || capture.requests[i] != capture.observations[i])
            fail("layer-4 expert FFN callback request/observation counts differ");
    const ggml_tensor * down_weights = capture.down->src[0];
    if (!down_weights || down_weights->type != GGML_TYPE_IQ4_NL ||
        down_weights->ne[0] != 1152 || down_weights->ne[1] != 2304 ||
        down_weights->ne[2] != 128 || down_weights->nb[2] != 1492992 ||
        !down_weights->data)
        fail("layer-4 IQ4_NL expert tensor layout differs from the pinned contract");
    std::set<int32_t> selected;
    if (capture.selected_expert_ids.size() != 64) fail("captured selected expert ID count differs");
    for (const int32_t id : capture.selected_expert_ids) {
        if (id < 0 || id >= down_weights->ne[2])
            fail("selected down expert ID out of range: " + std::to_string(id) +
                 " expert_count=" + std::to_string(down_weights->ne[2]));
        selected.insert(id);
    }
    std::ofstream weights(argv[3], std::ios::binary | std::ios::trunc);
    if (!weights) fail("cannot open IQ4_NL expert weight export");
    const uint32_t magic = 0x314e4c49; // "ILN1" in little-endian.
    const uint32_t expert_count = static_cast<uint32_t>(selected.size());
    weights.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    weights.write(reinterpret_cast<const char *>(&expert_count), sizeof(expert_count));
    for (const int32_t id : selected) {
        const uint64_t bytes = down_weights->nb[2];
        weights.write(reinterpret_cast<const char *>(&id), sizeof(id));
        weights.write(reinterpret_cast<const char *>(&bytes), sizeof(bytes));
        const auto * payload = static_cast<const uint8_t *>(down_weights->data) +
            static_cast<uint64_t>(id) * down_weights->nb[2];
        weights.write(reinterpret_cast<const char *>(payload), static_cast<std::streamsize>(bytes));
    }
    weights.close();
    if (!weights) fail("failed writing IQ4_NL expert weight export");
    const ggml_tensor * gate_up_weights = capture.gate_up->src[0];
    if (!gate_up_weights || gate_up_weights->type != GGML_TYPE_IQ2_XXS ||
        gate_up_weights->ne[0] != 2304 || gate_up_weights->ne[1] != 2304 ||
        gate_up_weights->ne[2] != 128 || gate_up_weights->nb[2] != 1368576 ||
        !gate_up_weights->data)
        fail("layer-4 IQ2_XXS expert tensor layout differs from the pinned contract");
    std::ofstream iq2_weights(argv[5], std::ios::binary | std::ios::trunc);
    if (!iq2_weights) fail("cannot open IQ2_XXS expert weight export");
    const uint32_t iq2_magic = 0x32514949; // "IIQ2" in little-endian.
    iq2_weights.write(reinterpret_cast<const char *>(&iq2_magic), sizeof(iq2_magic));
    iq2_weights.write(reinterpret_cast<const char *>(&expert_count), sizeof(expert_count));
    for (const int32_t id : selected) {
        const uint64_t bytes = gate_up_weights->nb[2];
        iq2_weights.write(reinterpret_cast<const char *>(&id), sizeof(id));
        iq2_weights.write(reinterpret_cast<const char *>(&bytes), sizeof(bytes));
        const auto * payload = static_cast<const uint8_t *>(gate_up_weights->data) +
            static_cast<uint64_t>(id) * gate_up_weights->nb[2];
        iq2_weights.write(reinterpret_cast<const char *>(payload), static_cast<std::streamsize>(bytes));
    }
    iq2_weights.close();
    if (!iq2_weights) fail("failed writing IQ2_XXS expert weight export");
    out << "situ_beta\t" << beta << "\nsitu_linear_beta\t" << linear_beta
        << "\nexpert_weights_scale\t" << expert_weights_scale
        << "\ngate_up_weight_name\t" << capture.gate_up->src[0]->name
        << "\ngate_up_weight_type\t" << ggml_type_name(capture.gate_up->src[0]->type)
        << "\ngate_up_weight_type_id\t" << capture.gate_up->src[0]->type
        << "\ngate_up_weight_shape\t" << capture.gate_up->src[0]->ne[0] << ','
        << capture.gate_up->src[0]->ne[1] << ',' << capture.gate_up->src[0]->ne[2] << ','
        << capture.gate_up->src[0]->ne[3]
        << "\ngate_up_weight_bytes\t" << ggml_nbytes(capture.gate_up->src[0])
        << "\ndown_weight_name\t" << capture.down->src[0]->name
        << "\ndown_weight_type\t" << ggml_type_name(capture.down->src[0]->type)
        << "\ndown_weight_type_id\t" << capture.down->src[0]->type
        << "\ndown_weight_shape\t" << capture.down->src[0]->ne[0] << ','
        << capture.down->src[0]->ne[1] << ',' << capture.down->src[0]->ne[2] << ','
        << capture.down->src[0]->ne[3]
        << "\ndown_weight_bytes\t" << ggml_nbytes(capture.down->src[0])
        << "\nselected_expert_count\t" << capture.topk->ne[0]
        << "\ntoken_count\t" << capture.topk->ne[1] << '\n';
    for (size_t i = 0; i < 11; ++i)
        out << "callback_" << i << "_requests\t" << capture.requests[i]
            << "\ncallback_" << i << "_observations\t" << capture.observations[i] << '\n';
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("failed writing MoE FFN capture");
    return 0;
}
