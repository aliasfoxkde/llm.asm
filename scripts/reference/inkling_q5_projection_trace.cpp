/* Capture one real Q5_K projection input/output through pinned llama.cpp. */
#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct ProjectionRecord {
    std::string weight_name;
    std::vector<float> input;
    std::vector<float> output;
    uint64_t input_width = 0;
    uint64_t output_width = 0;
    uint64_t token_count = 0;
    uint32_t weight_type = 0;
    bool indexed = false;
    uint64_t expert_count = 0;
    uint64_t selection_count = 0;
    uint64_t token_slots = 0;
    uint64_t source_token_slots = 0;
    uint64_t captured_token_slot = 0;
    std::vector<int32_t> expert_ids;
};

struct MatrixOpRecord {
    std::string weight_name;
    uint32_t op_id = 0;
    uint32_t weight_type = 0;
    uint32_t input_type = 0;
    uint32_t output_type = 0;
    int64_t weight_ne[4] = {};
    int64_t input_ne[4] = {};
    int64_t output_ne[4] = {};
};

struct ProjectionCapture {
    std::string target;
    std::string error;
    std::vector<ProjectionRecord> records;
    std::vector<MatrixOpRecord> matrix_ops;
    bool all_q5 = false;
    bool all_q4 = false;
    bool all_q6 = false;
    bool all_iq4_nl = false;
    bool all_matmul_metadata = false;
};

static bool eval_callback(ggml_tensor *node, bool ask, void *user_data) {
    auto &capture = *static_cast<ProjectionCapture *>(user_data);
    if (capture.all_matmul_metadata) {
        if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) ||
            !node->src[0] || !node->src[1] || !ask) return false;
        const ggml_tensor *weight = node->src[0];
        const ggml_tensor *input = node->src[1];
        MatrixOpRecord record;
        record.weight_name = weight->name;
        record.op_id = static_cast<uint32_t>(node->op);
        record.weight_type = static_cast<uint32_t>(weight->type);
        record.input_type = static_cast<uint32_t>(input->type);
        record.output_type = static_cast<uint32_t>(node->type);
        for (int i = 0; i < 4; ++i) {
            record.weight_ne[i] = weight->ne[i];
            record.input_ne[i] = input->ne[i];
            record.output_ne[i] = node->ne[i];
        }
        capture.matrix_ops.push_back(std::move(record));
        return false; // metadata is recorded on the scheduler's ask pass; do not force evaluation boundaries
    }
    const bool indexed_iq4 = capture.all_iq4_nl && node->op == GGML_OP_MUL_MAT_ID;
    if ((node->op != GGML_OP_MUL_MAT && !indexed_iq4) || !node->src[0] || !node->src[1]) return false;
    const ggml_tensor *weight = node->src[0];
    if (capture.all_q5 || capture.all_q6 || capture.all_q4 || capture.all_iq4_nl) {
        const auto wanted = capture.all_iq4_nl ? GGML_TYPE_IQ4_NL :
                            capture.all_q4 ? GGML_TYPE_Q4_K :
                            capture.all_q6 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
        if (weight->type != wanted) return false;
    } else if (capture.target != weight->name) {
        return false;
    }
    if (ask) return true;

    const ggml_tensor *input = node->src[1];
    const auto wanted = capture.all_iq4_nl ? GGML_TYPE_IQ4_NL :
                        capture.all_q4 ? GGML_TYPE_Q4_K :
                        capture.all_q6 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
    if (indexed_iq4) {
        const ggml_tensor *ids = node->src[2];
        if (!ids || weight->type != GGML_TYPE_IQ4_NL || weight->ne[2] <= 0 ||
            weight->ne[3] != 1 || input->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(node) ||
            input->ne[0] != weight->ne[0] || input->ne[1] <= 0 || input->ne[2] <= 0 ||
            input->ne[3] != 1 || node->ne[0] != weight->ne[1] ||
            node->ne[1] != ids->ne[0] || node->ne[2] != input->ne[2] || node->ne[3] != 1 ||
            ids->ne[0] != node->ne[1] || ids->ne[1] != input->ne[2] ||
            ids->ne[2] != 1 || ids->ne[3] != 1) {
            capture.error = "selected IQ4_NL MUL_MAT_ID has unexpected type, shape, or strides";
            return true;
        }
        ProjectionRecord record;
        record.indexed = true;
        record.weight_name = weight->name;
        record.weight_type = static_cast<uint32_t>(weight->type);
        record.input_width = static_cast<uint64_t>(input->ne[0]);
        record.output_width = static_cast<uint64_t>(node->ne[0]);
        record.expert_count = static_cast<uint64_t>(weight->ne[2]);
        record.selection_count = static_cast<uint64_t>(ids->ne[0]);
        record.source_token_slots = static_cast<uint64_t>(ids->ne[1]);
        record.captured_token_slot = record.source_token_slots - 1;
        record.token_slots = 1;
        record.token_count = 1;
        record.input.resize(record.input_width * record.selection_count);
        record.output.resize(record.output_width * record.selection_count);
        record.expert_ids.resize(record.selection_count);
        for (uint64_t selection = 0; selection < record.selection_count; ++selection) {
            const uint64_t source_row = record.captured_token_slot * record.selection_count + selection;
            record.expert_ids[selection] = ggml_get_i32_1d(ids, static_cast<int64_t>(source_row));
            for (uint64_t i = 0; i < record.input_width; ++i)
                record.input[selection * record.input_width + i] = ggml_get_f32_1d(
                    input, static_cast<int64_t>(source_row * record.input_width + i));
            for (uint64_t i = 0; i < record.output_width; ++i)
                record.output[selection * record.output_width + i] = ggml_get_f32_1d(
                    node, static_cast<int64_t>(source_row * record.output_width + i));
        }
        capture.records.push_back(std::move(record));
        return true;
    }
    if (weight->type != wanted || input->type != GGML_TYPE_F32 ||
        node->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) ||
        !ggml_is_contiguous(node) || input->ne[0] != weight->ne[0] ||
        input->ne[1] <= 0 || input->ne[2] != 1 || input->ne[3] != 1 ||
        node->ne[0] <= 0 || node->ne[1] != input->ne[1] ||
        node->ne[2] != 1 || node->ne[3] != 1) {
        capture.error = "selected projection has unexpected type, shape, or strides";
        return true;
    }
    ProjectionRecord record;
    record.weight_name = weight->name;
    record.input_width = static_cast<uint64_t>(input->ne[0]);
    record.output_width = static_cast<uint64_t>(node->ne[0]);
    record.token_count = static_cast<uint64_t>(input->ne[1]);
    record.weight_type = static_cast<uint32_t>(weight->type);
    record.input.resize(record.input_width);
    record.output.resize(record.output_width);
    const uint64_t last_token = record.token_count - 1;
    for (uint64_t i = 0; i < record.input_width; ++i)
        record.input[i] = ggml_get_f32_1d(input, static_cast<int64_t>(last_token * record.input_width + i));
    for (uint64_t i = 0; i < record.output_width; ++i)
        record.output[i] = ggml_get_f32_1d(node, static_cast<int64_t>(last_token * record.output_width + i));
    capture.records.push_back(std::move(record));
    return true;
}

static void write_values(std::ofstream &out, const std::vector<float> &values) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << std::hexfloat << values[i];
    }
}

static void fail(const std::string &message) {
    std::cerr << message << '\n';
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc != 5) fail("usage: inkling_q5_projection_trace MODEL.gguf WEIGHT|--all-q4|--all-q5|--all-q6|--all-iq4-nl|--all-matmul PROMPT OUTPUT.tsv");
    const std::string model_path = argv[1];
    const std::string prompt = argv[3];
    const std::string output_path = argv[4];
    ProjectionCapture capture;
    capture.all_q5 = std::string(argv[2]) == "--all-q5";
    capture.all_q4 = std::string(argv[2]) == "--all-q4";
    capture.all_q6 = std::string(argv[2]) == "--all-q6";
    capture.all_iq4_nl = std::string(argv[2]) == "--all-iq4-nl";
    capture.all_matmul_metadata = std::string(argv[2]) == "--all-matmul";
    if (!capture.all_q5 && !capture.all_q4 && !capture.all_q6 && !capture.all_iq4_nl && !capture.all_matmul_metadata) capture.target = argv[2];

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) fail("model load failed");

    auto ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 128;
    ctx_params.n_batch = 16;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;
    ctx_params.cb_eval = eval_callback;
    ctx_params.cb_eval_user_data = &capture;
    struct llama_context *ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) fail("context creation failed");

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(512);
    const int32_t token_count = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    if (token_count <= 0 || token_count > static_cast<int32_t>(ctx_params.n_batch))
        fail("prompt token count is outside the bounded batch");
    tokens.resize(static_cast<size_t>(token_count));
    auto batch = llama_batch_get_one(tokens.data(), token_count);
    if (llama_decode(ctx, batch) != 0) fail("prompt decode failed");
    if (!capture.error.empty()) fail(capture.error);
    if (capture.all_matmul_metadata) {
        if (capture.matrix_ops.empty()) fail("no matrix operations were observed by callback");
    } else if (capture.records.empty()) {
        fail("no target quantized projections were observed by callback");
    }

    std::ofstream out(output_path, std::ios::out | std::ios::trunc);
    if (!out) fail("cannot open capture output");
    if (capture.all_matmul_metadata) {
        out << "format\tinkling-matmul-metadata-v1\n"
            << "prompt\t" << prompt << '\n'
            << "prompt_token_count\t" << token_count << '\n'
            << "last_prompt_token_id\t" << tokens.back() << '\n'
            << "record_count\t" << capture.matrix_ops.size() << '\n';
        for (size_t i = 0; i < capture.matrix_ops.size(); ++i) {
            const auto &record = capture.matrix_ops[i];
            out << "record_start\t" << i << '\n'
                << "weight_name\t" << record.weight_name << '\n'
                << "op_id\t" << record.op_id << '\n'
                << "weight_type\t" << record.weight_type << '\n'
                << "input_type\t" << record.input_type << '\n'
                << "output_type\t" << record.output_type << '\n'
                << "weight_ne\t" << record.weight_ne[0] << ',' << record.weight_ne[1] << ',' << record.weight_ne[2] << ',' << record.weight_ne[3] << '\n'
                << "input_ne\t" << record.input_ne[0] << ',' << record.input_ne[1] << ',' << record.input_ne[2] << ',' << record.input_ne[3] << '\n'
                << "output_ne\t" << record.output_ne[0] << ',' << record.output_ne[1] << ',' << record.output_ne[2] << ',' << record.output_ne[3] << '\n';
        }
        if (!out) fail("failed to write matrix metadata trace");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    const bool all_quant = capture.all_q5 || capture.all_q4 || capture.all_q6 || capture.all_iq4_nl;
    out << "format\t" << (capture.all_q5 ? "inkling-q5-projection-traces-v1" :
                            capture.all_q4 ? "inkling-q4-projection-traces-v1" :
                            capture.all_q6 ? "inkling-q6-projection-traces-v1" :
                            capture.all_iq4_nl ? "inkling-iq4-nl-projection-traces-v1" : "inkling-q5-projection-trace-v1") << '\n'
        << "prompt\t" << prompt << '\n'
        << "prompt_token_count\t" << token_count << '\n'
        << "last_prompt_token_id\t" << tokens.back() << '\n';
    if (all_quant) out << "capture_count\t" << capture.records.size() << '\n';
    for (size_t index = 0; index < capture.records.size(); ++index) {
        const auto &record = capture.records[index];
        if (all_quant) out << "record_start\t" << index << '\n';
        if (record.indexed) {
            out << "weight_name\t" << record.weight_name << '\n'
                << "weight_ggml_type_id\t" << record.weight_type << '\n'
                << "input_width\t" << record.input_width << '\n'
                << "output_width\t" << record.output_width << '\n'
                << "expert_count\t" << record.expert_count << '\n'
                << "selection_count\t" << record.selection_count << '\n'
                << "source_token_slots\t" << record.source_token_slots << '\n'
                << "captured_token_slot\t" << record.captured_token_slot << '\n'
                << "expert_ids\t";
            for (size_t i = 0; i < record.expert_ids.size(); ++i) {
                if (i) out << ',';
                out << record.expert_ids[i];
            }
            out << "\nactivation_hex\t";
            write_values(out, record.input);
            out << "\nprojection_hex\t";
            write_values(out, record.output);
            out << '\n';
            continue;
        }
        out << "weight_name\t" << record.weight_name << '\n'
            << "weight_ggml_type_id\t" << record.weight_type << '\n'
            << "input_width\t" << record.input_width << '\n'
            << "output_width\t" << record.output_width << '\n'
            << "captured_token_count\t" << record.token_count << '\n'
            << "activation_hex\t";
        write_values(out, record.input);
        out << "\nprojection_hex\t";
        write_values(out, record.output);
        out << '\n';
    }
    if (!out) fail("failed to write projection capture");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
