/* Capture the later-pass FFN loop-control arithmetic at source evaluation time. */
#include "llama.h"
#include "ggml.h"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static const char * SLOTS[2] = {"29", "41"};
static const char * ROLES[8] = {
    "mixed_cur", "forget_gate", "gain_gate", "message", "forget_times_cur",
    "cur_minus_forget_cur", "gain_times_message", "control_output"
};
static const char * MIX_ROLES[5] = {
    "normalized_state_stack", "query", "score_node_buffer_after_softmax",
    "probabilities", "mix_output"
};
static const char * PROJECTION_ROLES[2] = {
    "normalized_controller_input", "controller_down_output"
};
static const char * MESSAGE_ROLES[4] = {
    "normalized_message_state_stack", "message_score_output",
    "message_probabilities", "message_mix_output"
};

struct Capture {
    ggml_tensor * ffn_input[2] = {};
    ggml_tensor * norm_callback[2] = {};
    ggml_tensor * targets[2][8] = {};
    ggml_tensor * mix_targets[2][5] = {};
    ggml_tensor * projection_targets[2][2] = {};
    ggml_tensor * message_targets[2][4] = {};
    ggml_tensor * message_stack_targets[2] = {};
    ggml_tensor * message_query_targets[2] = {};
    ggml_tensor * message_raw_state_targets[2][2] = {};
    ggml_tensor * main_raw_state_targets[2][3] = {};
    ggml_tensor * layer5_raw_state_targets[2][3] = {};
    ggml_tensor * layer4_raw_state_targets[2][3] = {};
    ggml_tensor * layer3_raw_state_targets[2][3] = {};
    ggml_tensor * layer2_raw_state_targets[2][3] = {};
    ggml_tensor * layer1_raw_state_targets[2][3] = {};
    ggml_tensor * layer0_raw_state_targets[2][2] = {};
    int message_query_index[2] = {-1, -1};
    size_t norm_asked[2] = {};
    bool seen[2] = {};
    std::ofstream * out = nullptr;
    std::unordered_map<const ggml_tensor *, std::vector<float>> snapshots;
    std::unordered_map<const ggml_tensor *, std::vector<float>> mix_snapshots;
    std::ofstream * projection_out = nullptr;
    std::ofstream * message_out = nullptr;
    std::ofstream * raw_message_out = nullptr;
    std::ofstream * raw_main_mix_out = nullptr;
    std::ofstream * raw_layer5_out = nullptr;
    std::ofstream * raw_layer4_out = nullptr;
    std::ofstream * raw_layer3_out = nullptr;
    std::ofstream * raw_layer2_out = nullptr;
    std::ofstream * raw_layer1_out = nullptr;
    std::ofstream * raw_layer0_out = nullptr;
};

static void fail(const std::string & message) {
    std::cerr << message << '\n';
    std::exit(2);
}

static int slot_index(const ggml_tensor * node, const char * prefix) {
    if (node->name[0] == '\0') return -1;
    for (int i = 0; i < 2; ++i) {
        if (std::string(node->name) == std::string(prefix) + "-" + SLOTS[i]) return i;
    }
    return -1;
}

static bool depends_on(const ggml_tensor * node, const ggml_tensor * target, int depth = 0) {
    if (!node || depth > 64) return false;
    if (node == target) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (depends_on(node->src[i], target, depth + 1)) return true;
    }
    return false;
}

static bool snapshot_candidate(const ggml_tensor * node) {
    return node->type == GGML_TYPE_F32 &&
           ((node->ne[0] == 2304 && node->ne[1] == 8 && node->ne[2] == 1 && node->ne[3] == 1) ||
            (node->ne[0] == 2304 && node->ne[1] == 3 && node->ne[2] == 8 && node->ne[3] == 1) ||
            (node->ne[0] == 2304 && node->ne[1] >= 1 && node->ne[1] <= 16 && node->ne[2] == 8 && node->ne[3] == 1) ||
            (node->ne[0] == 3 && node->ne[1] == 1 && node->ne[2] == 8 && node->ne[3] == 1) ||
            (node->ne[0] == 1 && node->ne[1] == 2304 && node->ne[2] == 8 && node->ne[3] == 1) ||
            (node->ne[0] == 4608 && node->ne[1] == 8 && node->ne[2] == 1 && node->ne[3] == 1) ||
            (node->ne[0] == 64 && node->ne[1] == 8 && node->ne[2] == 1 && node->ne[3] == 1) ||
            (node->ne[0] == 2 && node->ne[1] == 4 && node->ne[2] == 8 && node->ne[3] == 1) ||
            (node->ne[0] == 4 && node->ne[1] == 2304 && node->ne[2] == 8 && node->ne[3] == 1));
}

static void set_targets(Capture & capture, int slot, ggml_tensor * norm) {
    ggml_tensor * output = norm->src[0];
    if (!output || output->op != GGML_OP_ADD || !output->src[0] || !output->src[1])
        fail("later-pass control output is not ADD");
    ggml_tensor * subtract = output->src[0];
    ggml_tensor * gain_product = output->src[1];
    if (subtract->op != GGML_OP_SUB || !subtract->src[0] || !subtract->src[1] ||
        gain_product->op != GGML_OP_MUL || !gain_product->src[0] || !gain_product->src[1])
        fail("control ADD does not contain the expected SUB and gain product");
    ggml_tensor * cur = subtract->src[0];
    ggml_tensor * forget_product = subtract->src[1];
    if (cur->op != GGML_OP_RESHAPE || forget_product->op != GGML_OP_MUL ||
        !forget_product->src[0] || !forget_product->src[1])
        fail("control SUB does not contain mixed state and forget product");
    ggml_tensor * forget = forget_product->src[0];
    ggml_tensor * forget_cur = forget_product->src[1];
    if (forget_cur != cur) {
        if (forget_product->src[1] == cur) fail("unreachable source-order validation failure");
        if (forget_product->src[0] == cur) {
            forget = forget_product->src[1];
            forget_cur = forget_product->src[0];
        } else {
            fail("forget multiplication does not reuse the mixed state");
        }
    }
    ggml_tensor * gain = gain_product->src[0];
    ggml_tensor * message = gain_product->src[1];
    if (gain->op != GGML_OP_UNARY || message->op != GGML_OP_RESHAPE ||
        ggml_get_unary_op(forget) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(gain) != GGML_UNARY_OP_TANH)
        fail("control gates are not the expected tanh outputs");
    if (forget->type != GGML_TYPE_F32 || gain->type != GGML_TYPE_F32 ||
        message->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32)
        fail("control operands must be F32");
    for (ggml_tensor * tensor : {cur, forget, gain, message, forget_product, subtract, gain_product, output}) {
        if (tensor->ne[0] != 2304 || tensor->ne[1] != 8 || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            fail("control tensor shape differs from [2304,8,1,1]");
    }
    if (!capture.ffn_input[slot] || !depends_on(cur, capture.ffn_input[slot]))
        fail("mixed state does not depend on matching slot FFN input");
    capture.targets[slot][0] = cur;
    capture.targets[slot][1] = forget;
    capture.targets[slot][2] = gain;
    capture.targets[slot][3] = message;
    capture.targets[slot][4] = forget_product;
    capture.targets[slot][5] = subtract;
    capture.targets[slot][6] = gain_product;
    capture.targets[slot][7] = output;
    ggml_tensor * mix = cur->src[0];
    if (cur->op != GGML_OP_RESHAPE || !mix || mix->op != GGML_OP_MUL_MAT ||
        !mix->src[0] || !mix->src[1]) fail("mixed state does not wrap the expected weighted-state matmul");
    ggml_tensor * probabilities = mix->src[0];
    if (probabilities->op != GGML_OP_SOFT_MAX || !probabilities->src[0])
        fail("weighted-state matmul does not consume softmax probabilities");
    ggml_tensor * score = probabilities->src[0];
    if (score->op != GGML_OP_MUL_MAT || !score->src[0] || !score->src[1])
        fail("softmax does not consume query scores");
    ggml_tensor * stack = score->src[0];
    ggml_tensor * repeat = score->src[1];
    if (stack->op != GGML_OP_CONCAT || repeat->op != GGML_OP_REPEAT || !repeat->src[0] ||
        repeat->src[0]->name[0] == '\0' || std::string(repeat->src[0]->name) != "blk.11.ffn_res_query.weight")
        fail("later-pass score inputs differ from the expected state stack and learned query");
    if (stack->type != GGML_TYPE_F32 || repeat->src[0]->type != GGML_TYPE_F32 ||
        probabilities->type != GGML_TYPE_F32 || mix->type != GGML_TYPE_F32)
        fail("later-pass mix tensors must be F32");
    capture.mix_targets[slot][0] = stack;
    capture.mix_targets[slot][1] = repeat->src[0];
    capture.mix_targets[slot][2] = score;
    capture.mix_targets[slot][3] = probabilities;
    capture.mix_targets[slot][4] = mix;
    if (stack->op != GGML_OP_CONCAT || stack->ne[1] != 3 ||
        !stack->src[0] || !stack->src[1] ||
        stack->src[0]->op != GGML_OP_CONCAT ||
        stack->src[1]->op != GGML_OP_RMS_NORM ||
        !stack->src[0]->src[0] || !stack->src[0]->src[1] ||
        stack->src[0]->src[0]->op != GGML_OP_RMS_NORM ||
        stack->src[0]->src[1]->op != GGML_OP_RMS_NORM)
        fail("three-state main FFN stack does not match recursive block/current mix ancestry");
    ggml_tensor * main_norm_states[3] = {
        stack->src[0]->src[0], stack->src[0]->src[1], stack->src[1]
    };
    for (int state = 0; state < 3; ++state) {
        ggml_tensor * normalized_state = main_norm_states[state];
        if (!normalized_state->src[0] ||
            normalized_state->src[0]->op != GGML_OP_RESHAPE ||
            !normalized_state->src[0]->src[0])
            fail("main FFN state is not RMSNorm(reshape(raw state))");
        ggml_tensor * raw_state = normalized_state->src[0]->src[0];
        if (raw_state->type != GGML_TYPE_F32 || raw_state->ne[0] != 2304 ||
            raw_state->ne[1] != 8 || raw_state->ne[2] != 1 || raw_state->ne[3] != 1)
            fail("raw main FFN state must be F32 [2304,8,1,1]");
        capture.main_raw_state_targets[slot][state] = raw_state;
    }

    ggml_tensor * layer5_output = capture.main_raw_state_targets[slot][0];
    if (std::string(layer5_output->name) != "l_out-5" ||
        layer5_output->op != GGML_OP_ADD || !layer5_output->src[0] ||
        !layer5_output->src[1])
        fail("layer-5 block state does not match the expected l_out ADD");
    ggml_tensor * layer5_ffn_input = layer5_output->src[0];
    ggml_tensor * layer5_ffn_output = layer5_output->src[1];
    if (std::string(layer5_ffn_input->name) != "ffn_inp-5" ||
        std::string(layer5_ffn_output->name) != "ffn_out-5" ||
        layer5_ffn_input->op != GGML_OP_ADD ||
        !layer5_ffn_input->src[0] || !layer5_ffn_input->src[1] ||
        std::string(layer5_ffn_input->src[0]->name) != "l_out-4" ||
        std::string(layer5_ffn_input->src[1]->name) != "attn_out-5")
        fail("layer-5 FFN residual ancestry differs from pinned source");
    capture.layer5_raw_state_targets[slot][0] = layer5_ffn_input->src[0];
    capture.layer5_raw_state_targets[slot][1] = layer5_ffn_input->src[1];
    capture.layer5_raw_state_targets[slot][2] = layer5_ffn_output;
    for (ggml_tensor * tensor : capture.layer5_raw_state_targets[slot]) {
        if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 2304 ||
            tensor->ne[1] != 8 || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            fail("layer-5 raw operand must be F32 [2304,8,1,1]");
    }

    ggml_tensor * layer4_output = capture.layer5_raw_state_targets[slot][0];
    if (std::string(layer4_output->name) != "l_out-4" ||
        layer4_output->op != GGML_OP_ADD || !layer4_output->src[0] ||
        !layer4_output->src[1])
        fail("layer-4 state does not match the expected l_out ADD");
    ggml_tensor * layer4_ffn_input = layer4_output->src[0];
    ggml_tensor * layer4_ffn_output = layer4_output->src[1];
    if (std::string(layer4_ffn_input->name) != "ffn_inp-4" ||
        std::string(layer4_ffn_output->name) != "ffn_out-4" ||
        layer4_ffn_input->op != GGML_OP_ADD ||
        !layer4_ffn_input->src[0] || !layer4_ffn_input->src[1] ||
        std::string(layer4_ffn_input->src[0]->name) != "l_out-3" ||
        std::string(layer4_ffn_input->src[1]->name) != "attn_out-4")
        fail("layer-4 FFN residual ancestry differs from pinned source");
    capture.layer4_raw_state_targets[slot][0] = layer4_ffn_input->src[0];
    capture.layer4_raw_state_targets[slot][1] = layer4_ffn_input->src[1];
    capture.layer4_raw_state_targets[slot][2] = layer4_ffn_output;
    for (ggml_tensor * tensor : capture.layer4_raw_state_targets[slot]) {
        if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 2304 ||
            tensor->ne[1] != 8 || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            fail("layer-4 raw operand must be F32 [2304,8,1,1]");
    }

    ggml_tensor * layer3_output = capture.layer4_raw_state_targets[slot][0];
    if (std::string(layer3_output->name) != "l_out-3" ||
        layer3_output->op != GGML_OP_ADD || !layer3_output->src[0] ||
        !layer3_output->src[1])
        fail("layer-3 state does not match the expected l_out ADD");
    ggml_tensor * layer3_ffn_input = layer3_output->src[0];
    ggml_tensor * layer3_ffn_output = layer3_output->src[1];
    if (std::string(layer3_ffn_input->name) != "ffn_inp-3" ||
        std::string(layer3_ffn_output->name) != "ffn_out-3" ||
        layer3_ffn_input->op != GGML_OP_ADD ||
        !layer3_ffn_input->src[0] || !layer3_ffn_input->src[1] ||
        std::string(layer3_ffn_input->src[0]->name) != "l_out-2" ||
        std::string(layer3_ffn_input->src[1]->name) != "attn_out-3")
        fail("layer-3 FFN residual ancestry differs from pinned source");
    capture.layer3_raw_state_targets[slot][0] = layer3_ffn_input->src[0];
    capture.layer3_raw_state_targets[slot][1] = layer3_ffn_input->src[1];
    capture.layer3_raw_state_targets[slot][2] = layer3_ffn_output;
    for (ggml_tensor * tensor : capture.layer3_raw_state_targets[slot]) {
        if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 2304 ||
            tensor->ne[1] != 8 || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            fail("layer-3 raw operand must be F32 [2304,8,1,1]");
    }

    ggml_tensor * layer2_output = capture.layer3_raw_state_targets[slot][0];
    if (std::string(layer2_output->name) != "l_out-2" ||
        layer2_output->op != GGML_OP_ADD || !layer2_output->src[0] ||
        !layer2_output->src[1])
        fail("layer-2 state does not match the expected l_out ADD");
    ggml_tensor * layer2_ffn_input = layer2_output->src[0];
    ggml_tensor * layer2_ffn_output = layer2_output->src[1];
    if (std::string(layer2_ffn_input->name) != "ffn_inp-2" ||
        std::string(layer2_ffn_output->name) != "ffn_out-2" ||
        layer2_ffn_input->op != GGML_OP_ADD ||
        !layer2_ffn_input->src[0] || !layer2_ffn_input->src[1] ||
        std::string(layer2_ffn_input->src[0]->name) != "l_out-1" ||
        std::string(layer2_ffn_input->src[1]->name) != "attn_out-2")
        fail("layer-2 FFN residual ancestry differs from pinned source");
    capture.layer2_raw_state_targets[slot][0] = layer2_ffn_input->src[0];
    capture.layer2_raw_state_targets[slot][1] = layer2_ffn_input->src[1];
    capture.layer2_raw_state_targets[slot][2] = layer2_ffn_output;
    for (ggml_tensor * tensor : capture.layer2_raw_state_targets[slot]) {
        if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 2304 ||
            tensor->ne[1] != 8 || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            fail("layer-2 raw operand must be F32 [2304,8,1,1]");
    }

    ggml_tensor * layer1_output = capture.layer2_raw_state_targets[slot][0];
    if (std::string(layer1_output->name) != "l_out-1" ||
        layer1_output->op != GGML_OP_ADD || !layer1_output->src[0] ||
        !layer1_output->src[1])
        fail("layer-1 state does not match the expected l_out ADD");
    ggml_tensor * layer1_ffn_input = layer1_output->src[0];
    ggml_tensor * layer1_ffn_output = layer1_output->src[1];
    if (std::string(layer1_ffn_input->name) != "ffn_inp-1" ||
        std::string(layer1_ffn_output->name) != "ffn_out-1" ||
        layer1_ffn_input->op != GGML_OP_ADD ||
        !layer1_ffn_input->src[0] || !layer1_ffn_input->src[1] ||
        std::string(layer1_ffn_input->src[0]->name) != "l_out-0" ||
        std::string(layer1_ffn_input->src[1]->name) != "attn_out-1")
        fail("layer-1 FFN residual ancestry differs from pinned source");
    capture.layer1_raw_state_targets[slot][0] = layer1_ffn_input->src[0];
    capture.layer1_raw_state_targets[slot][1] = layer1_ffn_input->src[1];
    capture.layer1_raw_state_targets[slot][2] = layer1_ffn_output;
    for (ggml_tensor * tensor : capture.layer1_raw_state_targets[slot]) {
        if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 2304 ||
            tensor->ne[1] != 8 || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            fail("layer-1 raw operand must be F32 [2304,8,1,1]");
    }

    ggml_tensor * layer0_output = capture.layer1_raw_state_targets[slot][0];
    if (std::string(layer0_output->name) != "l_out-0" ||
        layer0_output->op != GGML_OP_ADD || !layer0_output->src[0] ||
        !layer0_output->src[1])
        fail("layer-0 state does not match the expected l_out ADD");
    if (std::string(layer0_output->src[0]->name) != "ffn_inp-0" ||
        std::string(layer0_output->src[1]->name) != "ffn_out-0")
        fail("layer-0 FFN residual operands differ from pinned source");
    capture.layer0_raw_state_targets[slot][0] = layer0_output->src[0];
    capture.layer0_raw_state_targets[slot][1] = layer0_output->src[1];
    for (ggml_tensor * tensor : capture.layer0_raw_state_targets[slot]) {
        if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 2304 ||
            tensor->ne[1] != 8 || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            fail("layer-0 raw operand must be F32 [2304,8,1,1]");
    }

    ggml_tensor * forget_projection = forget->src[0];
    ggml_tensor * gain_projection = gain->src[0];
    if (!forget_projection || !gain_projection ||
        forget_projection->op != GGML_OP_MUL_MAT ||
        gain_projection->op != GGML_OP_MUL_MAT ||
        !forget_projection->src[0] || !gain_projection->src[0] ||
        !forget_projection->src[1] || !gain_projection->src[1] ||
        forget_projection->src[1] != gain_projection->src[1] ||
        forget_projection->src[0]->name[0] == '\0' || gain_projection->src[0]->name[0] == '\0' ||
        std::string(forget_projection->src[0]->name) != "blk.11.loop_ffn_ctrl_forget.weight" ||
        std::string(gain_projection->src[0]->name) != "blk.11.loop_ffn_ctrl_gain.weight")
        fail("forget/gain projections do not share the expected ctrl_down output");
    ggml_tensor * down_output = forget_projection->src[1];
    if (down_output->op != GGML_OP_MUL_MAT || !down_output->src[0] ||
        !down_output->src[1])
        fail("loop ctrl_down is not the expected matrix multiplication");
    ggml_tensor * normalized_input = down_output->src[1];
    ggml_tensor * normalized_concat = normalized_input->src[0];
    ggml_tensor * concat_input = normalized_concat ? normalized_concat->src[0] : nullptr;
    if (down_output->src[0]->name[0] == '\0' ||
        std::string(down_output->src[0]->name) != "blk.11.loop_ffn_ctrl_down.weight" ||
        normalized_input->op != GGML_OP_RESHAPE || !normalized_concat ||
        normalized_concat->op != GGML_OP_RMS_NORM || !concat_input ||
        concat_input->op != GGML_OP_CONCAT || !depends_on(concat_input, cur) ||
        !depends_on(concat_input, message) ||
        normalized_input->type != GGML_TYPE_F32 || down_output->type != GGML_TYPE_F32 ||
        normalized_input->ne[0] != 4608 || normalized_input->ne[1] != 8 ||
        normalized_input->ne[2] != 1 || normalized_input->ne[3] != 1 ||
        down_output->ne[0] != 64 || down_output->ne[1] != 8 ||
        down_output->ne[2] != 1 || down_output->ne[3] != 1)
        fail("loop controller projection input/output shape or type differs");
    capture.projection_targets[slot][0] = normalized_input;
    capture.projection_targets[slot][1] = down_output;

    ggml_tensor * message_view = message;
    if (message_view->op != GGML_OP_RESHAPE || !message_view->src[0] ||
        message_view->src[0]->op != GGML_OP_CONT || !message_view->src[0]->src[0] ||
        message_view->src[0]->src[0]->op != GGML_OP_VIEW ||
        !message_view->src[0]->src[0]->src[0])
        fail("FFN loop message does not preserve the expected view/contiguous ancestry");
    ggml_tensor * message_output = message_view->src[0]->src[0]->src[0];
    if (message_output->op != GGML_OP_MUL_MAT || !message_output->src[0] ||
        !message_output->src[1] || message_output->ne[0] != 4 ||
        message_output->ne[1] != 2304 || message_output->ne[2] != 8 ||
        message_output->ne[3] != 1)
        fail("FFN loop message mix output shape/op differs");
    size_t message_offset = 0;
    std::memcpy(&message_offset,
                message_view->src[0]->src[0]->op_params,
                sizeof(message_offset));
    if (message_offset % sizeof(float) != 0 ||
        message_offset / sizeof(float) >= static_cast<size_t>(message_output->ne[0]))
        fail("FFN loop message query view offset is invalid");
    ggml_tensor * message_probabilities = message_output->src[0];
    if (message_probabilities->op != GGML_OP_SOFT_MAX ||
        !message_probabilities->src[0])
        fail("FFN loop message output lacks a softmax state mix");
    ggml_tensor * message_scores = message_probabilities->src[0];
    if (message_scores->op != GGML_OP_MUL_MAT || !message_scores->src[0] ||
        !message_scores->src[1] || message_scores->src[0]->op != GGML_OP_CONCAT ||
        message_scores->src[0]->type != GGML_TYPE_F32 ||
        message_scores->src[0]->ne[0] != 2304 ||
        message_scores->src[0]->ne[2] != 8 ||
        message_scores->src[0]->ne[3] != 1)
        fail("FFN loop message mix stack dimensions/op differ");
    ggml_tensor * repeated_query = message_scores->src[1];
    if (repeated_query->op != GGML_OP_REPEAT || !repeated_query->src[0] ||
        repeated_query->src[0]->name[0] == '\0' ||
        std::string(repeated_query->src[0]->name) != "blk.11.loop_msg_query.weight" ||
        repeated_query->src[0]->ne[0] != 2304 ||
        repeated_query->src[0]->ne[1] != 4 ||
        repeated_query->src[0]->type != GGML_TYPE_F32)
        fail("FFN loop message query tensor differs from the catalog role");
    capture.message_stack_targets[slot] = message_scores->src[0];
    capture.message_targets[slot][0] = message_scores;
    capture.message_targets[slot][1] = message_probabilities;
    capture.message_targets[slot][2] = message_output;
    capture.message_query_targets[slot] = repeated_query->src[0];
    capture.message_query_index[slot] = static_cast<int>(message_offset / sizeof(float));
    ggml_tensor * message_stack = message_scores->src[0];
    for (int state = 0; state < 2; ++state) {
        ggml_tensor * normalized_state = message_stack->src[state];
        if (!normalized_state || normalized_state->op != GGML_OP_RMS_NORM ||
            !normalized_state->src[0] ||
            normalized_state->src[0]->op != GGML_OP_RESHAPE ||
            !normalized_state->src[0]->src[0])
            fail("loop-message concat child is not RMSNorm(reshape(raw state))");
        ggml_tensor * raw_state = normalized_state->src[0]->src[0];
        if (raw_state->type != GGML_TYPE_F32 || raw_state->ne[0] != 2304 ||
            raw_state->ne[1] != 8 || raw_state->ne[2] != 1 || raw_state->ne[3] != 1)
            fail("raw loop-message state must be contiguous F32 [2304,8,1,1]");
        capture.message_raw_state_targets[slot][state] = raw_state;
    }
    capture.norm_callback[slot] = norm;
}

static const std::vector<float> & saved_values(Capture & capture, const ggml_tensor * tensor) {
    auto found = capture.snapshots.find(tensor);
    if (found == capture.snapshots.end()) fail("missing tensor snapshot at its evaluation callback");
    return found->second;
}

static void emit_tensor(Capture & capture, const char * role, const ggml_tensor * tensor) {
    const auto & values = saved_values(capture, tensor);
    if (values.size() != static_cast<size_t>(ggml_nelements(tensor))) fail("snapshot element count differs");
    *capture.out << "role\t" << role << "\nnode_name\t" << tensor->name
                 << "\nop\t" << ggml_op_name(tensor->op) << "\ntype\t" << ggml_type_name(tensor->type)
                 << "\nunary_op\t" << (tensor->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(tensor)) : "none")
                 << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
                 << "\nvalues_hex\t";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) *capture.out << ',';
        *capture.out << std::hexfloat << values[i];
    }
    *capture.out << std::defaultfloat << '\n';
}

static void emit_mix_tensor(Capture & capture, int slot, size_t role) {
    ggml_tensor * tensor = capture.mix_targets[slot][role];
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data)
        fail(std::string("later-pass mix tensor is not materialized F32: ") + MIX_ROLES[role]);
    *capture.out << "role\t" << MIX_ROLES[role] << "\nnode_name\t" << tensor->name
                 << "\nop\t" << ggml_op_name(tensor->op) << "\ntype\t" << ggml_type_name(tensor->type)
                 << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
                 << "\nvalues_hex\t";
    const ggml_tensor * value_tensor = role == 2 ? capture.mix_targets[slot][3] : tensor;
    const auto saved = capture.mix_snapshots.find(value_tensor);
    if (role != 1 && saved == capture.mix_snapshots.end())
        fail(std::string("missing evaluation-time snapshot for later-pass mix tensor: ") + MIX_ROLES[role]);
    const int64_t count = ggml_nelements(tensor);
    if (role != 1 && saved->second.size() != static_cast<size_t>(count)) fail("mix snapshot count differs");
    for (int64_t i = 0; i < count; ++i) {
        if (i) *capture.out << ',';
        *capture.out << std::hexfloat << (role == 1 ? ggml_get_f32_1d(tensor, i) : saved->second[static_cast<size_t>(i)]);
    }
    *capture.out << std::defaultfloat << '\n';
}

static void emit_projection_tensor(Capture & capture, int slot, size_t role) {
    ggml_tensor * tensor = capture.projection_targets[slot][role];
    auto saved = capture.snapshots.find(tensor);
    if (!tensor || tensor->type != GGML_TYPE_F32 ||
        saved == capture.snapshots.end() ||
        saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
        fail(std::string("missing controller projection snapshot: ") + PROJECTION_ROLES[role]);
    *capture.projection_out << "role\t" << PROJECTION_ROLES[role]
        << "\nnode_name\t" << tensor->name
        << "\nop\t" << ggml_op_name(tensor->op)
        << "\ntype\t" << ggml_type_name(tensor->type)
        << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
        << tensor->ne[2] << ',' << tensor->ne[3] << "\nvalues_hex\t";
    for (size_t index = 0; index < saved->second.size(); ++index) {
        if (index) *capture.projection_out << ',';
        *capture.projection_out << std::hexfloat << saved->second[index];
    }
    *capture.projection_out << std::defaultfloat << '\n';
}

static void emit_message_tensor(Capture & capture, int slot) {
    for (size_t role = 0; role < 4; ++role) {
        ggml_tensor * tensor = role == 0 ? capture.message_stack_targets[slot] : capture.message_targets[slot][role - 1];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || tensor->type != GGML_TYPE_F32 ||
            saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing loop-message snapshot: ") + MESSAGE_ROLES[role]);
        *capture.message_out << "role\t" << MESSAGE_ROLES[role]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nquery_tensor\t" << capture.message_query_targets[slot]->name
            << "\nquery_index\t" << capture.message_query_index[slot]
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.message_out << ',';
            *capture.message_out << std::hexfloat << saved->second[index];
        }
        *capture.message_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_message_states(Capture & capture, int slot) {
    static const char * roles[2] = {"bank_block_raw_state", "bank_out_raw_state"};
    for (size_t state = 0; state < 2; ++state) {
        ggml_tensor * tensor = capture.message_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || tensor->type != GGML_TYPE_F32 ||
            saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing raw loop-message input snapshot: ") + roles[state]);
        *capture.raw_message_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nquery_tensor\t" << capture.message_query_targets[slot]->name
            << "\nquery_index\t" << capture.message_query_index[slot]
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_message_out << ',';
            *capture.raw_message_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_message_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_main_mix_states(Capture & capture, int slot) {
    static const char * roles[3] = {
        "block_last_raw_state", "block_previous_raw_state", "current_raw_state"
    };
    for (size_t state = 0; state < 3; ++state) {
        ggml_tensor * tensor = capture.main_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || tensor->type != GGML_TYPE_F32 ||
            saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing raw main FFN state snapshot: ") + roles[state]);
        *capture.raw_main_mix_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nquery_tensor\tblk.11.ffn_res_query.weight"
            << "\nquery_index\t0\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_main_mix_out << ',';
            *capture.raw_main_mix_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_main_mix_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_layer5_operands(Capture & capture, int slot) {
    static const char * roles[3] = {
        "prior_l_out", "attention_output", "ffn_output"
    };
    ggml_tensor * output = capture.main_raw_state_targets[slot][0];
    ggml_tensor * ffn_input = output->src[0];
    *capture.raw_layer5_out << "role\tlayer5_output_contract"
        << "\nnode_name\t" << output->name
        << "\nop\t" << ggml_op_name(output->op)
        << "\ntype\t" << ggml_type_name(output->type)
        << "\nshape\t" << output->ne[0] << ',' << output->ne[1] << ','
        << output->ne[2] << ',' << output->ne[3]
        << "\nsource0_name\t" << output->src[0]->name
        << "\nsource1_name\t" << output->src[1]->name
        << "\nffn_input_source0_name\t" << ffn_input->src[0]->name
        << "\nffn_input_source1_name\t" << ffn_input->src[1]->name << '\n';
    for (size_t state = 0; state < 3; ++state) {
        ggml_tensor * tensor = capture.layer5_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing layer-5 raw operand snapshot: ") + roles[state]);
        *capture.raw_layer5_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nsource0_name\t" << (tensor->src[0] ? tensor->src[0]->name : "")
            << "\nsource1_name\t" << (tensor->src[1] ? tensor->src[1]->name : "")
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_layer5_out << ',';
            *capture.raw_layer5_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_layer5_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_layer4_operands(Capture & capture, int slot) {
    static const char * roles[3] = {
        "prior_l_out", "attention_output", "ffn_output"
    };
    ggml_tensor * output = capture.layer5_raw_state_targets[slot][0];
    ggml_tensor * ffn_input = output->src[0];
    *capture.raw_layer4_out << "role\tlayer4_output_contract"
        << "\nnode_name\t" << output->name
        << "\nop\t" << ggml_op_name(output->op)
        << "\ntype\t" << ggml_type_name(output->type)
        << "\nshape\t" << output->ne[0] << ',' << output->ne[1] << ','
        << output->ne[2] << ',' << output->ne[3]
        << "\nsource0_name\t" << output->src[0]->name
        << "\nsource1_name\t" << output->src[1]->name
        << "\nffn_input_source0_name\t" << ffn_input->src[0]->name
        << "\nffn_input_source1_name\t" << ffn_input->src[1]->name << '\n';
    for (size_t state = 0; state < 3; ++state) {
        ggml_tensor * tensor = capture.layer4_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing layer-4 raw operand snapshot: ") + roles[state]);
        *capture.raw_layer4_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nsource0_name\t" << (tensor->src[0] ? tensor->src[0]->name : "")
            << "\nsource1_name\t" << (tensor->src[1] ? tensor->src[1]->name : "")
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_layer4_out << ',';
            *capture.raw_layer4_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_layer4_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_layer3_operands(Capture & capture, int slot) {
    static const char * roles[3] = {
        "prior_l_out", "attention_output", "ffn_output"
    };
    ggml_tensor * output = capture.layer4_raw_state_targets[slot][0];
    ggml_tensor * ffn_input = output->src[0];
    *capture.raw_layer3_out << "role\tlayer3_output_contract"
        << "\nnode_name\t" << output->name
        << "\nop\t" << ggml_op_name(output->op)
        << "\ntype\t" << ggml_type_name(output->type)
        << "\nshape\t" << output->ne[0] << ',' << output->ne[1] << ','
        << output->ne[2] << ',' << output->ne[3]
        << "\nsource0_name\t" << output->src[0]->name
        << "\nsource1_name\t" << output->src[1]->name
        << "\nffn_input_source0_name\t" << ffn_input->src[0]->name
        << "\nffn_input_source1_name\t" << ffn_input->src[1]->name << '\n';
    for (size_t state = 0; state < 3; ++state) {
        ggml_tensor * tensor = capture.layer3_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing layer-3 raw operand snapshot: ") + roles[state]);
        *capture.raw_layer3_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nsource0_name\t" << (tensor->src[0] ? tensor->src[0]->name : "")
            << "\nsource1_name\t" << (tensor->src[1] ? tensor->src[1]->name : "")
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_layer3_out << ',';
            *capture.raw_layer3_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_layer3_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_layer2_operands(Capture & capture, int slot) {
    static const char * roles[3] = {
        "prior_l_out", "attention_output", "ffn_output"
    };
    ggml_tensor * output = capture.layer3_raw_state_targets[slot][0];
    ggml_tensor * ffn_input = output->src[0];
    *capture.raw_layer2_out << "role\tlayer2_output_contract"
        << "\nnode_name\t" << output->name
        << "\nop\t" << ggml_op_name(output->op)
        << "\ntype\t" << ggml_type_name(output->type)
        << "\nshape\t" << output->ne[0] << ',' << output->ne[1] << ','
        << output->ne[2] << ',' << output->ne[3]
        << "\nsource0_name\t" << output->src[0]->name
        << "\nsource1_name\t" << output->src[1]->name
        << "\nffn_input_source0_name\t" << ffn_input->src[0]->name
        << "\nffn_input_source1_name\t" << ffn_input->src[1]->name << '\n';
    for (size_t state = 0; state < 3; ++state) {
        ggml_tensor * tensor = capture.layer2_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing layer-2 raw operand snapshot: ") + roles[state]);
        *capture.raw_layer2_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nsource0_name\t" << (tensor->src[0] ? tensor->src[0]->name : "")
            << "\nsource1_name\t" << (tensor->src[1] ? tensor->src[1]->name : "")
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_layer2_out << ',';
            *capture.raw_layer2_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_layer2_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_layer1_operands(Capture & capture, int slot) {
    static const char * roles[3] = {
        "prior_l_out", "attention_output", "ffn_output"
    };
    ggml_tensor * output = capture.layer2_raw_state_targets[slot][0];
    ggml_tensor * ffn_input = output->src[0];
    *capture.raw_layer1_out << "role\tlayer1_output_contract"
        << "\nnode_name\t" << output->name
        << "\nop\t" << ggml_op_name(output->op)
        << "\ntype\t" << ggml_type_name(output->type)
        << "\nshape\t" << output->ne[0] << ',' << output->ne[1] << ','
        << output->ne[2] << ',' << output->ne[3]
        << "\nsource0_name\t" << output->src[0]->name
        << "\nsource1_name\t" << output->src[1]->name
        << "\nffn_input_source0_name\t" << ffn_input->src[0]->name
        << "\nffn_input_source1_name\t" << ffn_input->src[1]->name << '\n';
    for (size_t state = 0; state < 3; ++state) {
        ggml_tensor * tensor = capture.layer1_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing layer-1 raw operand snapshot: ") + roles[state]);
        *capture.raw_layer1_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nsource0_name\t" << (tensor->src[0] ? tensor->src[0]->name : "")
            << "\nsource1_name\t" << (tensor->src[1] ? tensor->src[1]->name : "")
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_layer1_out << ',';
            *capture.raw_layer1_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_layer1_out << std::defaultfloat << '\n';
    }
}

static void emit_raw_layer0_operands(Capture & capture, int slot) {
    static const char * roles[2] = {"ffn_input", "ffn_output"};
    ggml_tensor * output = capture.layer1_raw_state_targets[slot][0];
    *capture.raw_layer0_out << "role\tlayer0_output_contract"
        << "\nnode_name\t" << output->name
        << "\nop\t" << ggml_op_name(output->op)
        << "\ntype\t" << ggml_type_name(output->type)
        << "\nshape\t" << output->ne[0] << ',' << output->ne[1] << ','
        << output->ne[2] << ',' << output->ne[3]
        << "\nsource0_name\t" << output->src[0]->name
        << "\nsource1_name\t" << output->src[1]->name << '\n';
    for (size_t state = 0; state < 2; ++state) {
        ggml_tensor * tensor = capture.layer0_raw_state_targets[slot][state];
        auto saved = capture.snapshots.find(tensor);
        if (!tensor || saved == capture.snapshots.end() ||
            saved->second.size() != static_cast<size_t>(ggml_nelements(tensor)))
            fail(std::string("missing layer-0 raw operand snapshot: ") + roles[state]);
        *capture.raw_layer0_out << "role\t" << roles[state]
            << "\nnode_name\t" << tensor->name
            << "\nop\t" << ggml_op_name(tensor->op)
            << "\ntype\t" << ggml_type_name(tensor->type)
            << "\nshape\t" << tensor->ne[0] << ',' << tensor->ne[1] << ','
            << tensor->ne[2] << ',' << tensor->ne[3]
            << "\nsource0_name\t" << (tensor->src[0] ? tensor->src[0]->name : "")
            << "\nsource1_name\t" << (tensor->src[1] ? tensor->src[1]->name : "")
            << "\nvalues_hex\t";
        for (size_t index = 0; index < saved->second.size(); ++index) {
            if (index) *capture.raw_layer0_out << ',';
            *capture.raw_layer0_out << std::hexfloat << saved->second[index];
        }
        *capture.raw_layer0_out << std::defaultfloat << '\n';
    }
}

static bool callback(ggml_tensor * node, bool ask, void * user_data) {
    auto & capture = *static_cast<Capture *>(user_data);
    const bool candidate = snapshot_candidate(node);
    const int ffn_slot = slot_index(node, "ffn_inp");
    const int norm_slot = slot_index(node, "norm");
    if (ask) {
        if (ffn_slot >= 0) return true;
        for (int slot = 0; slot < 2; ++slot)
            for (size_t role = 0; role < 5; ++role)
                if (node == capture.mix_targets[slot][role] && role != 1 && role != 2) return true;
        for (int slot = 0; slot < 2; ++slot)
            for (size_t role = 0; role < 2; ++role)
                if (node == capture.projection_targets[slot][role]) return true;
        for (int slot = 0; slot < 2; ++slot)
            for (size_t role = 0; role < 3; ++role)
                if (node == capture.message_targets[slot][role]) return true;
        for (int slot = 0; slot < 2; ++slot)
            for (size_t state = 0; state < 2; ++state)
                if (node == capture.message_raw_state_targets[slot][state]) return true;
        for (int slot = 0; slot < 2; ++slot)
            for (size_t state = 0; state < 3; ++state)
                if (node == capture.main_raw_state_targets[slot][state]) return true;
        if (norm_slot >= 0) {
            ++capture.norm_asked[norm_slot];
            if (capture.norm_asked[norm_slot] == 4) set_targets(capture, norm_slot, node);
            return true;
        }
        return candidate;
    }
    if (candidate) {
        std::vector<float> values(static_cast<size_t>(ggml_nelements(node)));
        for (int64_t i = 0; i < ggml_nelements(node); ++i)
            values[static_cast<size_t>(i)] = ggml_get_f32_1d(node, i);
        capture.snapshots[node] = std::move(values);
        if (node->ne[0] != 2304 || node->ne[1] != 8 || node->ne[2] != 1 || node->ne[3] != 1)
            capture.mix_snapshots[node] = capture.snapshots[node];
    }
    for (int slot = 0; slot < 2; ++slot) {
        for (size_t role : {size_t(0), size_t(3), size_t(4)}) {
            if (node == capture.mix_targets[slot][role]) {
                std::vector<float> values(static_cast<size_t>(ggml_nelements(node)));
                for (int64_t i = 0; i < ggml_nelements(node); ++i)
                    values[static_cast<size_t>(i)] = ggml_get_f32_1d(node, i);
                capture.mix_snapshots[node] = std::move(values);
            }
        }
    }
    if (ffn_slot >= 0) {
        capture.ffn_input[ffn_slot] = node;
        return true;
    }
    if (norm_slot >= 0 && node == capture.norm_callback[norm_slot]) {
        if (capture.seen[norm_slot]) fail("duplicate later-pass control capture");
        *capture.out << "visit\t" << SLOTS[norm_slot] << "\nnorm_node\t" << node->name << '\n';
        *capture.out << "score_softmax_data_alias\t"
                     << (capture.mix_targets[norm_slot][2]->data == capture.mix_targets[norm_slot][3]->data ? "true" : "false") << '\n';
        for (size_t i = 0; i < 8; ++i) emit_tensor(capture, ROLES[i], capture.targets[norm_slot][i]);
        for (size_t i = 0; i < 5; ++i) emit_mix_tensor(capture, norm_slot, i);
        *capture.out << "visit_end\n";
        capture.seen[norm_slot] = true;
        if (capture.projection_out) {
            *capture.projection_out << "visit\t" << SLOTS[norm_slot] << '\n';
            for (size_t role = 0; role < 2; ++role)
                emit_projection_tensor(capture, norm_slot, role);
            *capture.projection_out << "visit_end\n";
        }
        if (capture.message_out) {
            *capture.message_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_message_tensor(capture, norm_slot);
            *capture.message_out << "visit_end\n";
        }
        if (capture.raw_message_out) {
            *capture.raw_message_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_message_states(capture, norm_slot);
            *capture.raw_message_out << "visit_end\n";
        }
        if (capture.raw_main_mix_out) {
            *capture.raw_main_mix_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_main_mix_states(capture, norm_slot);
            *capture.raw_main_mix_out << "visit_end\n";
        }
        if (capture.raw_layer5_out) {
            *capture.raw_layer5_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_layer5_operands(capture, norm_slot);
            *capture.raw_layer5_out << "visit_end\n";
        }
        if (capture.raw_layer4_out) {
            *capture.raw_layer4_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_layer4_operands(capture, norm_slot);
            *capture.raw_layer4_out << "visit_end\n";
        }
        if (capture.raw_layer3_out) {
            *capture.raw_layer3_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_layer3_operands(capture, norm_slot);
            *capture.raw_layer3_out << "visit_end\n";
        }
        if (capture.raw_layer2_out) {
            *capture.raw_layer2_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_layer2_operands(capture, norm_slot);
            *capture.raw_layer2_out << "visit_end\n";
        }
        if (capture.raw_layer1_out) {
            *capture.raw_layer1_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_layer1_operands(capture, norm_slot);
            *capture.raw_layer1_out << "visit_end\n";
        }
        if (capture.raw_layer0_out) {
            *capture.raw_layer0_out << "visit\t" << SLOTS[norm_slot] << '\n';
            emit_raw_layer0_operands(capture, norm_slot);
            *capture.raw_layer0_out << "visit_end\n";
        }
        return true;
    }
    return candidate || norm_slot >= 0;
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 13) fail("usage: inkling_ffn_control_capture MODEL.gguf OUTPUT.tsv [PROJECTION.tsv [MESSAGE.tsv [RAW_MESSAGE.tsv [RAW_MAIN_MIX.tsv [RAW_LAYER5.tsv [RAW_LAYER4.tsv [RAW_LAYER3.tsv [RAW_LAYER2.tsv [RAW_LAYER1.tsv [RAW_LAYER0.tsv]]]]]]]]]]");
    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) fail("cannot open control capture output");
    out << "format\tinkling-ffn-control-capture-v2\nsource_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
        << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
    Capture capture;
    capture.out = &out;
    std::ofstream projection_out;
    if (argc >= 4) {
        projection_out.open(argv[3], std::ios::trunc);
        if (!projection_out) fail("cannot open controller projection capture output");
        projection_out << "format\tinkling-ffn-controller-projection-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.projection_out = &projection_out;
    }
    std::ofstream message_out;
    if (argc >= 5) {
        message_out.open(argv[4], std::ios::trunc);
        if (!message_out) fail("cannot open loop message capture output");
        message_out << "format\tinkling-ffn-loop-message-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.message_out = &message_out;
    }
    std::ofstream raw_message_out;
    if (argc >= 6) {
        raw_message_out.open(argv[5], std::ios::trunc);
        if (!raw_message_out) fail("cannot open raw loop-message capture output");
        raw_message_out << "format\tinkling-ffn-loop-message-raw-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_message_out = &raw_message_out;
    }
    std::ofstream raw_main_mix_out;
    if (argc >= 7) {
        raw_main_mix_out.open(argv[6], std::ios::trunc);
        if (!raw_main_mix_out) fail("cannot open raw main FFN mix capture output");
        raw_main_mix_out << "format\tinkling-ffn-main-mix-raw-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_main_mix_out = &raw_main_mix_out;
    }
    std::ofstream raw_layer5_out;
    if (argc >= 8) {
        raw_layer5_out.open(argv[7], std::ios::trunc);
        if (!raw_layer5_out) fail("cannot open raw layer-5 capture output");
        raw_layer5_out << "format\tinkling-ffn-layer5-raw-operands-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_layer5_out = &raw_layer5_out;
    }
    std::ofstream raw_layer4_out;
    if (argc >= 9) {
        raw_layer4_out.open(argv[8], std::ios::trunc);
        if (!raw_layer4_out) fail("cannot open raw layer-4 capture output");
        raw_layer4_out << "format\tinkling-ffn-layer4-raw-operands-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_layer4_out = &raw_layer4_out;
    }
    std::ofstream raw_layer3_out;
    if (argc >= 10) {
        raw_layer3_out.open(argv[9], std::ios::trunc);
        if (!raw_layer3_out) fail("cannot open raw layer-3 capture output");
        raw_layer3_out << "format\tinkling-ffn-layer3-raw-operands-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_layer3_out = &raw_layer3_out;
    }
    std::ofstream raw_layer2_out;
    if (argc >= 11) {
        raw_layer2_out.open(argv[10], std::ios::trunc);
        if (!raw_layer2_out) fail("cannot open raw layer-2 capture output");
        raw_layer2_out << "format\tinkling-ffn-layer2-raw-operands-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_layer2_out = &raw_layer2_out;
    }
    std::ofstream raw_layer1_out;
    if (argc >= 12) {
        raw_layer1_out.open(argv[11], std::ios::trunc);
        if (!raw_layer1_out) fail("cannot open raw layer-1 capture output");
        raw_layer1_out << "format\tinkling-ffn-layer1-raw-operands-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_layer1_out = &raw_layer1_out;
    }
    std::ofstream raw_layer0_out;
    if (argc == 13) {
        raw_layer0_out.open(argv[12], std::ios::trunc);
        if (!raw_layer0_out) fail("cannot open raw layer-0 capture output");
        raw_layer0_out << "format\tinkling-ffn-layer0-raw-operands-v1\n"
            << "source_revision\t171527522610996f5f0acf12334e185156ca8f44\n"
            << "prompt\tWhat is 1 + 1?\nprompt_token_count\t8\nstate_slots\t29,41\n";
        capture.raw_layer0_out = &raw_layer0_out;
    }
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("model load failed");
    auto params = llama_context_default_params();
    params.n_ctx = 128;
    params.n_batch = 16;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.cb_eval = callback;
    params.cb_eval_user_data = &capture;
    auto * context = llama_init_from_model(model, params);
    if (!context) fail("context creation failed");
    auto * vocab = llama_model_get_vocab(model);
    llama_token tokens[32];
    const std::string prompt = "What is 1 + 1?";
    const int count = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens, 32, true, false);
    if (count != 8) fail("prompt token count differs");
    auto batch = llama_batch_get_one(tokens, count);
    if (llama_decode(context, batch) != 0) fail("prompt decode failed");
    for (int slot = 0; slot < 2; ++slot) {
        if (capture.norm_asked[slot] != 4 || !capture.seen[slot]) fail("expected one captured fourth norm callback per target slot");
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!out) fail("control capture write failed");
    if (capture.projection_out && !projection_out) fail("controller projection capture write failed");
    if (capture.message_out && !message_out) fail("loop message capture write failed");
    if (capture.raw_message_out && !raw_message_out) fail("raw loop message capture write failed");
    if (capture.raw_main_mix_out && !raw_main_mix_out) fail("raw main FFN mix capture write failed");
    if (capture.raw_layer5_out && !raw_layer5_out) fail("raw layer-5 capture write failed");
    if (capture.raw_layer4_out && !raw_layer4_out) fail("raw layer-4 capture write failed");
    if (capture.raw_layer3_out && !raw_layer3_out) fail("raw layer-3 capture write failed");
    if (capture.raw_layer2_out && !raw_layer2_out) fail("raw layer-2 capture write failed");
    if (capture.raw_layer1_out && !raw_layer1_out) fail("raw layer-1 capture write failed");
    if (capture.raw_layer0_out && !raw_layer0_out) fail("raw layer-0 capture write failed");
    return 0;
}
