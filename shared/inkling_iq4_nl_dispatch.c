#include "inkling_iq4_nl_dispatch.h"

#include "inkling_iq4_nl_runtime.h"
#include "inkling_moe_dispatch.h"

#include <limits.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static int mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

int inkling_iq4_nl_dispatch_project_ranges(const int32_t *expert_ids,
    uint64_t expert_count, uint64_t selection_count, uint64_t token_count,
    uint64_t input_width, uint64_t output_width,
    uint64_t weight_tensor_byte_size, uint64_t max_rows_per_range,
    inkling_iq4_nl_expert_range_reader read_expert_rows, void *reader_context,
    const float *activations, float *output,
    uint64_t *active_route_count, uint64_t *inactive_route_count) {
    if (!expert_ids || !read_expert_rows || !activations || !output ||
        !active_route_count || !inactive_route_count || !expert_count ||
        expert_count > INT32_MAX || !selection_count || !token_count ||
        !input_width || input_width % 32 || !output_width || !max_rows_per_range)
        return 1;

    uint64_t slots, input_elements, output_elements, blocks = input_width / 32;
    uint64_t iq4_row_bytes, expert_bytes, expected_weight_bytes, q8_bytes;
    if (!mul_u64(selection_count, token_count, &slots) ||
        !mul_u64(slots, input_width, &input_elements) ||
        !mul_u64(slots, output_width, &output_elements) ||
        !mul_u64(blocks, INKLING_IQ4_NL_BLOCK_BYTES, &iq4_row_bytes) ||
        !mul_u64(output_width, iq4_row_bytes, &expert_bytes) ||
        !mul_u64(expert_count, expert_bytes, &expected_weight_bytes) ||
        expected_weight_bytes != weight_tensor_byte_size || expected_weight_bytes > SIZE_MAX ||
        !mul_u64(blocks, INKLING_Q8_0_BLOCK_BYTES, &q8_bytes) ||
        input_elements > SIZE_MAX / sizeof(float) ||
        output_elements > SIZE_MAX / sizeof(float) ||
        q8_bytes > SIZE_MAX || output_width > SIZE_MAX / sizeof(float) ||
        slots > SIZE_MAX / sizeof(inkling_moe_route)) return 1;

    uint64_t *group_offsets = calloc((size_t)expert_count + 1, sizeof(uint64_t));
    inkling_moe_route *routes = calloc((size_t)slots, sizeof(*routes));
    if (!group_offsets || !routes) {
        free(group_offsets); free(routes);
        return 2;
    }

    uint64_t active = 0, inactive = 0;
    int status = inkling_moe_build_dispatch(expert_ids, expert_count, selection_count,
        token_count, output_width, routes, slots, group_offsets, expert_count + 1,
        &active, &inactive);
    if (status) {
        free(routes); free(group_offsets);
        return 3;
    }
    if (active > SIZE_MAX / q8_bytes || active > SIZE_MAX / output_width / sizeof(float)) {
        free(routes); free(group_offsets);
        return 1;
    }

    uint8_t *q8_activations = active ? malloc((size_t)(active * q8_bytes)) : NULL;
    float *grouped_output = active ? malloc((size_t)(active * output_width * sizeof(float))) : NULL;
    const uint64_t chunk_rows = max_rows_per_range < output_width ? max_rows_per_range : output_width;
    uint64_t chunk_bytes;
    if (!mul_u64(chunk_rows, iq4_row_bytes, &chunk_bytes) || chunk_bytes > SIZE_MAX) {
        free(q8_activations); free(grouped_output); free(routes); free(group_offsets);
        return 1;
    }
    uint8_t *row_payload = malloc((size_t)chunk_bytes);
    float *row_output = malloc((size_t)chunk_rows * sizeof(float));
    if ((active && (!q8_activations || !grouped_output)) || !row_payload || !row_output) {
        free(row_output); free(row_payload); free(grouped_output); free(q8_activations);
        free(routes); free(group_offsets);
        return 2;
    }

    for (uint64_t i = 0; i < active; ++i) {
        const inkling_moe_route *route = &routes[i];
        const float *activation = activations + route->output_slot * input_width;
        status = inkling_iq4_nl_quantize_q8_0(activation, input_width,
            q8_activations + i * q8_bytes, q8_bytes);
        if (status) goto cleanup;
    }

    for (uint64_t expert = 0; expert < expert_count; ++expert) {
        const uint64_t route_begin = group_offsets[expert];
        const uint64_t route_end = group_offsets[expert + 1];
        if (route_begin == route_end) continue;
        for (uint64_t first = 0; first < output_width; first += chunk_rows) {
            const uint64_t count = output_width - first < chunk_rows ? output_width - first : chunk_rows;
            const uint64_t payload_bytes = count * iq4_row_bytes;
            status = read_expert_rows(reader_context, (int32_t)expert, first, count,
                                      row_payload, payload_bytes);
            if (status) goto cleanup;
            const inkling_iq4_nl_tensor_range view = {
                INKLING_GGML_TYPE_IQ4_NL, 2, {input_width, output_width},
                expert_bytes, first, count, payload_bytes, row_payload
            };
            for (uint64_t route_index = route_begin; route_index < route_end; ++route_index) {
                status = inkling_iq4_nl_project_range(&view,
                    q8_activations + route_index * q8_bytes, blocks, row_output);
                if (status) goto cleanup;
                memcpy(grouped_output + route_index * output_width + first, row_output,
                       (size_t)count * sizeof(float));
            }
        }
    }

    status = inkling_moe_scatter_outputs(routes, active, grouped_output,
        selection_count, token_count, output_width, output);
    if (!status) {
        *active_route_count = active;
        *inactive_route_count = inactive;
    }

cleanup:
    free(row_output); free(row_payload); free(grouped_output); free(q8_activations);
    free(routes); free(group_offsets);
    return status ? 4 : 0;
}

typedef struct {
    const uint8_t *payload;
    uint64_t row_bytes;
    uint64_t expert_bytes;
    uint64_t expert_count;
} memory_reader_context;

static int read_memory_rows(void *opaque, int32_t expert_id, uint64_t first_row,
    uint64_t row_count, void *destination, uint64_t destination_capacity) {
    const memory_reader_context *context = opaque;
    const uint64_t row_bytes = context->row_bytes;
    if (expert_id < 0 || (uint64_t)expert_id >= context->expert_count ||
        !row_bytes || first_row > UINT64_MAX / row_bytes || row_count > UINT64_MAX / row_bytes ||
        destination_capacity != row_count * row_bytes) return 1;
    const uint8_t *source = context->payload + (uint64_t)expert_id * context->expert_bytes +
                            first_row * row_bytes;
    memcpy(destination, source, (size_t)destination_capacity);
    return 0;
}

int inkling_iq4_nl_dispatch_project(const int32_t *expert_ids,
    uint64_t expert_count, uint64_t selection_count, uint64_t token_count,
    uint64_t input_width, uint64_t output_width,
    const void *weight_payload, uint64_t weight_payload_size,
    const float *activations, float *output,
    uint64_t *active_route_count, uint64_t *inactive_route_count) {
    uint64_t row_bytes, expert_bytes;
    if (!weight_payload || !input_width || input_width % 32 ||
        !mul_u64(input_width / 32, INKLING_IQ4_NL_BLOCK_BYTES, &row_bytes) ||
        !mul_u64(output_width, row_bytes, &expert_bytes)) return 1;
    memory_reader_context context = {weight_payload, row_bytes, expert_bytes, expert_count};
    return inkling_iq4_nl_dispatch_project_ranges(expert_ids, expert_count,
        selection_count, token_count, input_width, output_width, weight_payload_size,
        output_width, read_memory_rows, &context, activations, output,
        active_route_count, inactive_route_count);
}
