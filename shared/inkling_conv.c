#include "inkling_conv.h"

#include <math.h>
#include <stdint.h>

static int multiply_size(size_t left, size_t right, size_t *result) {
    if (left && right > SIZE_MAX / left) return 0;
    *result = left * right;
    return 1;
}

static int add_size(size_t left, size_t right, size_t *result) {
    if (right > SIZE_MAX - left) return 0;
    *result = left + right;
    return 1;
}

int inkling_conv_slice_init(inkling_conv_slice *slice, inkling_conv_role role,
                            size_t kv_channels, size_t embedding_channels,
                            size_t history_len) {
    size_t offset, count;
    if (!slice || !kv_channels || !embedding_channels || !history_len) return 1;
    switch (role) {
        case INKLING_CONV_ATTN_K:
            offset = 0;
            count = kv_channels;
            break;
        case INKLING_CONV_ATTN_V:
            offset = kv_channels;
            count = kv_channels;
            break;
        case INKLING_CONV_ATTN_POST:
            if (!multiply_size(kv_channels, 2, &offset)) return 2;
            count = embedding_channels;
            break;
        case INKLING_CONV_FFN_POST:
            if (!multiply_size(kv_channels, 2, &offset) ||
                !add_size(offset, embedding_channels, &offset)) return 2;
            count = embedding_channels;
            break;
        default:
            return 1;
    }
    if (count > SIZE_MAX / history_len || offset > SIZE_MAX - count) return 2;
    slice->role = role;
    slice->kv_channels = kv_channels;
    slice->embedding_channels = embedding_channels;
    slice->channel_offset = offset;
    slice->channel_count = count;
    slice->history_len = history_len;
    return 0;
}

static int slice_is_valid(const inkling_conv_slice *slice) {
    inkling_conv_slice expected = {0};
    if (!slice || inkling_conv_slice_init(&expected, slice->role,
            slice->kv_channels, slice->embedding_channels, slice->history_len)) return 0;
    return expected.channel_offset == slice->channel_offset &&
           expected.channel_count == slice->channel_count;
}

int inkling_conv_apply_slice(inkling_r_state *state, size_t slot, size_t row,
                             const inkling_conv_slice *slice, size_t token_count,
                             size_t heads, const float *current,
                             const float *static_kernel, const float *dynamic_taps,
                             float *output) {
    if (!slice_is_valid(slice) || (dynamic_taps && !heads) ||
        (dynamic_taps && slice->role != INKLING_CONV_ATTN_K &&
                         slice->role != INKLING_CONV_ATTN_V) ||
        (!dynamic_taps && heads != 1) ||
        (dynamic_taps && slice->channel_count % heads)) return 1;
    return inkling_conv_apply(state, slot, row, slice->channel_offset,
        slice->channel_count, slice->history_len, token_count, heads,
        current, static_kernel, dynamic_taps, output);
}

int inkling_conv_visit_init(inkling_conv_visit *visit, size_t physical_layers,
                            size_t loop_start, size_t loop_end, size_t passes,
                            size_t physical_layer, size_t pass_index,
                            size_t state_slot, int full_attention,
                            inkling_conv_role role, size_t kv_channels,
                            size_t embedding_channels, size_t history_len) {
    size_t core_width, expected_slot, extra_slots, slot_count;
    if (!visit || !physical_layers || !passes || loop_start > loop_end ||
        loop_end > physical_layers || physical_layer >= physical_layers ||
        (full_attention != 0 && full_attention != 1)) return 1;
    core_width = loop_end - loop_start;
    if (physical_layer < loop_start || physical_layer >= loop_end) {
        if (pass_index != 0) return 1;
        expected_slot = physical_layer;
    } else {
        if (pass_index >= passes) return 1;
        if (pass_index == 0) {
            expected_slot = physical_layer;
        } else {
            if (!multiply_size(pass_index - 1, core_width, &extra_slots) ||
                !add_size(physical_layers, extra_slots, &expected_slot) ||
                !add_size(expected_slot, physical_layer - loop_start, &expected_slot)) return 2;
        }
    }
    if (!multiply_size(passes - 1, core_width, &extra_slots) ||
        !add_size(physical_layers, extra_slots, &slot_count)) return 2;
    if (expected_slot != state_slot || state_slot >= slot_count) return 1;
    visit->physical_layers = physical_layers;
    visit->loop_start = loop_start;
    visit->loop_end = loop_end;
    visit->passes = passes;
    visit->physical_layer = physical_layer;
    visit->pass_index = pass_index;
    visit->state_slot = state_slot;
    visit->full_attention = full_attention;
    if (inkling_conv_slice_init(&visit->slice, role, kv_channels,
            embedding_channels, history_len) != 0) return 1;
    return 0;
}

static int visit_is_valid(const inkling_conv_visit *visit) {
    inkling_conv_visit expected = {0};
    if (!visit || inkling_conv_visit_init(&expected, visit->physical_layers,
            visit->loop_start, visit->loop_end, visit->passes,
            visit->physical_layer, visit->pass_index, visit->state_slot,
            visit->full_attention, visit->slice.role, visit->slice.kv_channels,
            visit->slice.embedding_channels, visit->slice.history_len)) return 0;
    return expected.slice.channel_offset == visit->slice.channel_offset &&
           expected.slice.channel_count == visit->slice.channel_count;
}

int inkling_conv_apply_visit(inkling_r_state *state,
                             const inkling_conv_visit *visit, size_t row,
                             size_t token_count, size_t heads,
                             const float *current, const float *static_kernel,
                             const float *dynamic_taps, float *output) {
    int dynamic_expected;
    if (!visit_is_valid(visit)) return 1;
    dynamic_expected = visit->full_attention &&
        (visit->slice.role == INKLING_CONV_ATTN_K ||
         visit->slice.role == INKLING_CONV_ATTN_V);
    if (dynamic_expected != (dynamic_taps != NULL)) return 1;
    return inkling_conv_apply_slice(state, visit->state_slot, row,
        &visit->slice, token_count, heads, current, static_kernel,
        dynamic_taps, output);
}

int inkling_conv_apply(inkling_r_state *state, size_t slot, size_t row,
                       size_t channel_offset, size_t channels,
                       size_t history_len, size_t token_count,
                       size_t heads, const float *current,
                       const float *static_kernel,
                       const float *dynamic_taps, float *output) {
    float *history;
    size_t conv_width, end, count, current_count, dynamic_count, i, ch, tap;
    float divisor;
    if (!state || !current || !static_kernel || !output || !channels ||
        !history_len || !token_count || !heads || channels % heads ||
        slot >= state->slots || row >= state->rows_per_slot ||
        channel_offset > state->elements_per_slot / history_len ||
        channels > state->elements_per_slot / history_len - channel_offset ||
        history_len == SIZE_MAX) return 1;
    conv_width = history_len + 1;
    if (!multiply_size(token_count, channels, &current_count) ||
        !multiply_size(channels, conv_width, &count) ||
        !multiply_size(token_count, conv_width, &dynamic_count) ||
        !multiply_size(dynamic_count, heads, &dynamic_count) ||
        conv_width > (SIZE_MAX - 1) / (dynamic_taps ? 2 : 1)) return 2;
    history = inkling_r_state_row(state, slot, row);
    if (!history) return 1;
    if (!multiply_size(channel_offset, history_len, &end)) return 2;
    history += end;
    divisor = sqrtf((float)((dynamic_taps ? 2 : 1) * conv_width + 1));

    for (i = 0; i < token_count; ++i) {
        for (ch = 0; ch < channels; ++ch) {
            float static_sum = 0.0f, dynamic_sum = 0.0f;
            for (tap = 0; tap < conv_width; ++tap) {
                float value;
                if (tap < history_len) value = history[ch * history_len + tap];
                else value = current[i * channels + ch];
                static_sum += value * static_kernel[ch * conv_width + tap];
            }
            if (dynamic_taps) {
                size_t head = ch / (channels / heads);
                for (tap = 0; tap < conv_width; ++tap) {
                    size_t source = conv_width - 1 - tap;
                    float value;
                    if (source < history_len) value = history[ch * history_len + source];
                    else value = current[i * channels + ch];
                    dynamic_sum += value * dynamic_taps[(i * heads + head) * conv_width + tap];
                }
            }
            output[i * channels + ch] =
                (current[i * channels + ch] + static_sum + dynamic_sum) / divisor;
        }
        /* For each token, shift its value into the bounded per-channel history. */
        if (history_len > 1) {
            for (ch = 0; ch < channels; ++ch) {
                size_t t;
                for (t = 0; t + 1 < history_len; ++t)
                    history[ch * history_len + t] = history[ch * history_len + t + 1];
                history[ch * history_len + history_len - 1] = current[i * channels + ch];
            }
        } else {
            for (ch = 0; ch < channels; ++ch)
                history[ch] = current[i * channels + ch];
        }
    }
    (void)count;
    (void)current_count;
    (void)dynamic_count;
    return 0;
}
